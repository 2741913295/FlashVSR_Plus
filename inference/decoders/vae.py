from __future__ import annotations

from typing import Any

import torch

from .base import DecodeResult


class VAEDecoder:
    """Adapter for a Wan VAE-like module exposing ``decode``."""

    def __init__(self, module, *, tiled: bool = True, tile_size=(30, 52), tile_stride=(15, 26)):
        if not hasattr(module, "decode"):
            raise TypeError("VAE module must expose decode(latents, ...)")
        self.module = module
        self.tiled = tiled
        self.tile_size = tuple(tile_size)
        self.tile_stride = tuple(tile_stride)
        self._warmup_latents = 4
        self._tail_latents: torch.Tensor | None = None
        self._channels_last_initialized = False

    def reset(self) -> None:
        self._tail_latents = None
        if hasattr(self.module, "clear_cache"):
            self.module.clear_cache()

    def decode(
        self,
        latents: torch.Tensor,
        *,
        lq_video: torch.Tensor | None = None,
        state: Any = None,
        stream: bool = False,
    ) -> DecodeResult:
        del lq_video
        tiled_kwargs = {}
        if self.tiled:
            tiled_kwargs.update(
                tiled=True, tile_size=self.tile_size, tile_stride=self.tile_stride
            )
        if stream and hasattr(self.module, "stream_decode"):
            value = self.module.stream_decode(latents, **tiled_kwargs)
        else:
            attempts = (
                {"device": latents.device, **tiled_kwargs},
                tiled_kwargs,
                {"device": latents.device},
                {},
            )
            last_error = None
            for kwargs in attempts:
                try:
                    value = self.module.decode(latents, **kwargs)
                    break
                except TypeError as error:
                    last_error = error
            else:
                raise TypeError("VAE decode signature is not supported") from last_error
        if isinstance(value, (tuple, list)):
            value = value[0]
        elif hasattr(value, "sample"):
            value = value.sample
        if isinstance(value, torch.Tensor) and value.ndim == 4:
            value = value.unsqueeze(0)
        if not isinstance(value, torch.Tensor) or value.ndim != 5:
            raise TypeError("VAE decode must return [B,C,F,H,W] Tensor")
        next_state = state
        if stream and hasattr(self.module, "stream_state"):
            next_state = self.module.stream_state
        return DecodeResult(value.clamp(-1, 1), next_state)

    def _ensure_channels_last(self) -> None:
        if self._channels_last_initialized:
            return
        if torch.cuda.is_available() and hasattr(self.module, "enable_channels_last"):
            try:
                param = next(self.module.parameters())
                if param.device.type == "cuda" and param.dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    self.module.enable_channels_last()
                    self._channels_last_initialized = True
            except (StopIteration, AttributeError, RuntimeError):
                pass

    def _stream_tile_candidates(
        self,
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Return ordered (tile_size, tile_stride) candidates from VRAM budget."""
        ladder: list[tuple[tuple[int, int], tuple[int, int]]] = [
            ((96, 168), (88, 156)),
            ((80, 144), (68, 128)),
            ((68, 120), (56, 104)),
            (self.tile_size, self.tile_stride),
        ]
        free_gib = None
        if torch.cuda.is_available():
            try:
                param = next(self.module.parameters())
                if param.device.type == "cuda":
                    torch.cuda.empty_cache()
                    free_gib = torch.cuda.mem_get_info(param.device)[0] / 1024**3
            except (StopIteration, AttributeError, RuntimeError):
                pass
        start_idx = 3
        if free_gib is not None:
            if free_gib >= 18.0:
                start_idx = 0
            elif free_gib >= 12.0:
                start_idx = 1
            elif free_gib >= 8.0:
                start_idx = 2
        candidates: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for item in ladder[start_idx:]:
            if item not in candidates:
                candidates.append(item)
        return candidates

    def decode_stream_segment(
        self,
        latents: torch.Tensor,
        lq_video: torch.Tensor | None = None,
        *,
        first: bool = True,
        kv_staging: Any = None,
    ) -> DecodeResult:
        del lq_video, kv_staging
        if not hasattr(self.module, "stream_decode"):
            raise TypeError("Streaming segmented VAE decode requires module.stream_decode()")
        if first or self._tail_latents is None:
            work_latents = latents
            drop_latents = 0
        else:
            tail = self._tail_latents.to(device=latents.device, dtype=latents.dtype)
            work_latents = torch.cat([tail, latents], dim=2)
            drop_latents = int(tail.shape[2])
        self._tail_latents = (
            work_latents[:, :, -self._warmup_latents :].detach().to("cpu")
        )
        self._ensure_channels_last()
        use_cuda_bench = False
        try:
            param = next(self.module.parameters())
            use_cuda_bench = param.device.type == "cuda" and torch.cuda.is_available()
        except (StopIteration, AttributeError):
            pass
        prev_bench = torch.backends.cudnn.benchmark if use_cuda_bench else None
        if use_cuda_bench:
            torch.backends.cudnn.benchmark = True
        try:
            if self.tiled:
                candidates = self._stream_tile_candidates()
                value = None
                for idx, (ts, st) in enumerate(candidates):
                    try:
                        value = self.module.stream_decode(
                            work_latents,
                            tiled=True,
                            tile_size=ts,
                            tile_stride=st,
                            drop_latents=drop_latents,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if hasattr(self.module, "clear_cache"):
                            self.module.clear_cache()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if idx == len(candidates) - 1:
                            raise
            else:
                value = self.module.stream_decode(
                    work_latents,
                    tiled=False,
                    drop_latents=drop_latents,
                )
        finally:
            if prev_bench is not None:
                torch.backends.cudnn.benchmark = prev_bench
        if isinstance(value, (tuple, list)):
            value = value[0]
        elif hasattr(value, "sample"):
            value = value.sample
        if isinstance(value, torch.Tensor) and value.ndim == 4:
            value = value.unsqueeze(0)
        if not isinstance(value, torch.Tensor) or value.ndim != 5:
            raise TypeError("VAE decode_stream_segment must return [B,C,F,H,W] Tensor")
        return DecodeResult(value.clamp(-1, 1), None)
