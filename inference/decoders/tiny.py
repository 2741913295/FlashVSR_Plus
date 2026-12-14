from __future__ import annotations

from typing import Any

import torch

from .base import DecodeResult


class TinyDecoder:
    """Adapter around the internal temporal-consistent Tiny Decoder.

    ``serial`` evaluates one frame at a time and ``parallel`` evaluates the
    whole stream chunk. ``auto`` selects between these two executors from
    resolution and available VRAM.
    """

    def __init__(
        self,
        module,
        *,
        parallel: bool = False,
        parallel_mode: str = "auto",
        channels_last: bool = True,
        preallocate_cpu_output: bool = False,
    ):
        if not hasattr(module, "decode_video"):
            raise TypeError("Tiny decoder module must expose decode_video")
        self.module = module
        self.preallocate_cpu_output = preallocate_cpu_output
        self.reuse_segment_output = False
        self._cpu_segment_output = None
        # Ada's BF16 convolution kernels are faster in NHWC/channels-last
        # format. The in-tree TAEHV opts in via ``use_channels_last``; custom
        # decoder factories keep their original layout unless they expose the
        # same flag. This changes only storage/layout, not the graph or math.
        self.channels_last = bool(channels_last)
        if (
            self.channels_last
            and hasattr(module, "use_channels_last")
            and torch.cuda.is_available()
        ):
            try:
                parameter = next(module.parameters())
                if parameter.dtype in (torch.float16, torch.bfloat16):
                    module.to(memory_format=torch.channels_last)
                    module.use_channels_last = True
            except (AttributeError, StopIteration, TypeError, RuntimeError):
                pass
        self.parallel = bool(parallel)
        self.parallel_mode = str(parallel_mode).lower()
        if self.parallel_mode not in {"auto", "serial", "parallel"}:
            raise ValueError("parallel_mode must be 'auto', 'serial', or 'parallel'")
        self.last_execution_mode: str | None = None
        self.last_auto_fallbacks = 0

    def reset(self) -> None:
        if hasattr(self.module, "clean_mem"):
            self.module.clean_mem()

    @staticmethod
    def _decoder_workspace_mib(height: int, width: int) -> float:
        # Calibrated from the 2K/89-frame RTX 4090 run: full temporal parallel
        # decoding requested about 7.5 GiB for one four-latent stream chunk.
        # The estimate only orders the two candidates; auto still has an OOM
        # fallback to serial execution.
        area_ratio = (height * width) / (1536 * 2560)
        return 7680.0 * area_ratio

    def _auto_candidates(
        self,
        lq_video: torch.Tensor,
        device: torch.device,
    ) -> list[tuple[str, bool]]:
        height, width = lq_video.shape[-2:]
        area = height * width
        candidates: list[tuple[str, bool]] = []
        # The full parallel path is useful only for small latent feature maps;
        # on 24-GiB Ada, 1080p and larger inputs are more reliable and faster
        # with the O(1)-workspace serial executor.
        if area <= 1_000_000:
            free_mib = None
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    free_mib = torch.cuda.mem_get_info(device)[0] / 1024**2
                except RuntimeError:
                    pass
            required = self._decoder_workspace_mib(height, width) + 768.0
            if free_mib is None or free_mib >= required:
                candidates.append(("parallel", True))
        # Strict serial is always the final safety net.
        candidates.append(("serial", False))
        return candidates

    def _decode_chunks(
        self,
        latents: torch.Tensor,
        lq_video: Any,
        *,
        device: torch.device,
        dtype: torch.dtype,
        use_parallel: bool,
        first: bool = True,
        force_empty_cache: bool = False,
        kv_staging: Any = None,
    ) -> torch.Tensor:
        # Decode in bounded temporal segments. The decoder still uses its
        # internal four-latent temporal microsteps for correct memory updates.
        latent_chunk_size = 4
        if hasattr(self.module, "decoder"):
            inplace = not torch.is_grad_enabled()
            for layer in self.module.decoder.modules():
                if isinstance(layer, torch.nn.ReLU):
                    layer.inplace = inplace
        buffer = None
        written = 0
        has_lazy_lq = hasattr(lq_video, "to_device")
        for latent_start in range(0, latents.shape[2], latent_chunk_size):
            latent_stop = min(latent_start + latent_chunk_size, latents.shape[2])
            current_latents = latents[:, :, latent_start:latent_stop].to(
                device=device, dtype=dtype
            )
            if first and latent_start == 0:
                frame_start = 0
                frame_count = 4 * (latent_stop - latent_start) - 3
            else:
                frame_start = 4 * latent_start - (3 if first else 0)
                frame_count = 4 * (latent_stop - latent_start)
            if has_lazy_lq:
                current_lq = lq_video.to_device(
                    frame_start, frame_start + frame_count, device, dtype
                )
            else:
                current_lq = lq_video[:, :, frame_start : frame_start + frame_count].to(
                    device=device, dtype=dtype
                )
            decoder_input = current_latents.transpose(1, 2)
            if hasattr(self.module, "pixel_shuffle"):
                decoder_input = torch.cat([self.module.pixel_shuffle(current_lq), decoder_input], dim=2)
                del current_latents, current_lq
                current_latents = current_lq = None
            current = self.module.decode_video(
                decoder_input,
                parallel=use_parallel,
                show_progress_bar=False,
                cond=current_lq,
            )
            del decoder_input
            if current.is_cuda:
                current.mul_(2).sub_(1)
            if buffer is None:
                total = current.shape[1] + 4 * (latents.shape[2] - latent_stop)
                shape = (current.shape[0], total, *current.shape[2:])
                buffer = self._cpu_segment_output if self.reuse_segment_output else None
                if (buffer is None or buffer.dtype != current.dtype or buffer.shape[1] < total
                        or buffer.shape[0] != shape[0] or buffer.shape[2:] != shape[2:]):
                    buffer = current.new_empty(shape, device="cpu")
                if self.reuse_segment_output:
                    self._cpu_segment_output = buffer
                buffer = buffer[:, :total]
            count = current.shape[1]
            dst_slice = buffer.narrow(1, written, count)
            if kv_staging is not None and current.is_cuda:
                kv_staging.copy_to_cpu(current.detach(), dst_slice)
            else:
                dst_slice.copy_(current.detach())
            written += count
            del current_latents, current_lq, current, dst_slice
            if device.type == "cuda" and lq_video.shape[-2] * lq_video.shape[-1] > 4_500_000:
                if force_empty_cache or torch.cuda.memory_reserved(device) > int(18.5 * 1024**3):
                    torch.cuda.empty_cache()
        if written != buffer.shape[1]:
            raise RuntimeError("Incomplete TinyDecoder output")
        return buffer.transpose(1, 2)

    @torch.inference_mode()
    def decode_stream_segment(self, latents, lq_video, *, first: bool = False, kv_staging: Any = None):
        """Decode one contiguous segment while retaining TinyDecoder memory."""
        if first:
            self.reset()
            self.last_auto_fallbacks = 0
        parameter = next(self.module.parameters())
        device, dtype = parameter.device, parameter.dtype
        mode = self.parallel_mode
        if mode == "auto":
            candidates = self._auto_candidates(lq_video, device)
        elif mode == "parallel":
            candidates = [("parallel", True)]
        else:
            candidates = [("serial", False)]
        # Snapshot the incoming history so an OOM retry cannot lose preceding
        # segments or reuse partially updated temporal memory.
        direct = len(candidates) == 1
        saved = self.module.mem if direct else [
            None if x is None else x.detach().cpu().clone() for x in self.module.mem
        ]
        attempts = [(name, parallel, False) for name, parallel in candidates]
        if device.type == "cuda":
            attempts.append((*candidates[-1], True))
        use_staged_mem = direct and kv_staging is not None and device.type == "cuda"
        for index, (name, use_parallel, force_empty_cache) in enumerate(attempts):
            if use_staged_mem:
                self.module.mem = [
                    None if x is None else kv_staging.copy_to_gpu(x, torch.empty_like(x, device=device))
                    for x in saved
                ]
            else:
                self.module.mem = [None if x is None else x.to(device) for x in saved]
            try:
                value = self._decode_chunks(
                    latents, lq_video, device=device, dtype=dtype,
                    use_parallel=use_parallel, first=first,
                    force_empty_cache=force_empty_cache,
                    kv_staging=kv_staging,
                )
            except torch.cuda.OutOfMemoryError:
                self.module.mem = list(saved)
                if index + 1 == len(attempts) or (mode != "auto" and len(attempts) == len(candidates)):
                    raise
                self.last_auto_fallbacks += 1
            else:
                self.last_execution_mode = name
                if use_staged_mem:
                    self.module.mem = [
                        None if x is None else kv_staging.copy_to_cpu(x.detach(), torch.empty_like(x, device="cpu"))
                        for x in self.module.mem
                    ]
                else:
                    self.module.mem = [
                        None if x is None else x.detach().cpu() if direct else x.detach().cpu().clone()
                        for x in self.module.mem
                    ]
                return DecodeResult(value if device.type == "cuda" else value.mul_(2).sub_(1), None)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        raise RuntimeError("Tiny Decoder produced no output")

    def decode(
        self,
        latents: torch.Tensor,
        *,
        lq_video: torch.Tensor | None = None,
        state: Any = None,
        stream: bool = False,
    ) -> DecodeResult:
        del state
        if lq_video is None:
            raise ValueError("Tiny decoder requires the aligned LQ conditioning video")
        try:
            parameter = next(self.module.parameters())
            device, dtype = parameter.device, parameter.dtype
        except (AttributeError, StopIteration):
            device, dtype = latents.device, latents.dtype
        requested_mode = self.parallel_mode
        if requested_mode == "auto" and self.parallel:
            # A legacy explicit parallel=True remains a full-parallel request.
            requested_mode = "parallel"
        if requested_mode == "auto":
            candidates = self._auto_candidates(lq_video, device)
        elif requested_mode == "serial":
            candidates = [("serial", False)]
        else:
            candidates = [("parallel", True)]

        last_error = None
        self.last_auto_fallbacks = 0
        try:
            for mode, use_parallel in candidates:
                self.reset()
                try:
                    value = self._decode_chunks(
                        latents,
                        lq_video,
                        device=device,
                        dtype=dtype,
                        use_parallel=use_parallel,
                    )
                except torch.cuda.OutOfMemoryError as error:
                    last_error = error
                    if requested_mode != "auto" or mode == "serial":
                        raise
                    self.last_auto_fallbacks += 1
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue
                self.last_execution_mode = mode
                # The original Tiny Decoder produces approximately [0,1].
                if device.type != "cuda":
                    value = value.mul(2).sub(1)
                return DecodeResult(value, None)
            if last_error is not None:
                raise last_error
            raise RuntimeError("Tiny Decoder produced no output")
        finally:
            self.reset()
            if device.type == "cuda":
                torch.cuda.empty_cache()
