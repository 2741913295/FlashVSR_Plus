from __future__ import annotations

import torch
import torch.nn.functional as F
from functools import lru_cache


_GAUSSIAN_3X3 = (
    (0.0625, 0.125, 0.0625),
    (0.125, 0.25, 0.125),
    (0.0625, 0.125, 0.0625),
)


@lru_cache(maxsize=8)
def _gaussian(device, dtype):
    with torch.inference_mode(False):
        return torch.tensor(_GAUSSIAN_3X3, device=device, dtype=dtype).view(1, 1, 3, 3)


def _wavelet_blur(value: torch.Tensor, radius: int) -> torch.Tensor:
    channels = value.shape[1]
    kernel = _gaussian(value.device, value.dtype)
    weight = kernel.expand(channels, 1, 3, 3)
    padded = F.pad(value, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(
        padded,
        weight,
        stride=1,
        padding=0,
        dilation=radius,
        groups=channels,
    )


def _wavelet_low_frequency(value: torch.Tensor, levels: int) -> torch.Tensor:
    low = value
    for level in range(levels):
        low = _wavelet_blur(low, 2**level)
    return low


class WaveletColorCorrector:
    """Match generated low-frequency color to LQ while retaining output detail."""

    def __init__(self, *, levels: int = 5, chunk_size: int = 16):
        if levels <= 0:
            raise ValueError("levels must be positive")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.levels = levels
        self.chunk_size = chunk_size

    @torch.no_grad()
    def __call__(self, generated: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if generated.ndim != 5 or reference.ndim != 5:
            raise ValueError("generated and reference must be [B,C,F,H,W]")
        if generated.shape != reference.shape:
            raise ValueError(
                "generated and reference must have identical shapes, got "
                f"{tuple(generated.shape)} and {tuple(reference.shape)}"
            )
        if generated.shape[1] != 3:
            raise ValueError("wavelet color correction requires three RGB channels")

        output_dtype = generated.dtype
        corrected_video = torch.empty_like(generated)
        use_cuda = generated.device.type == "cpu" and torch.cuda.is_available()

        def _process_range(start_idx: int, stop_idx: int, compute_device: torch.device) -> None:
            content = generated[:, :, start_idx:stop_idx].permute(0, 2, 1, 3, 4)
            content = content.reshape(-1, 3, *generated.shape[-2:]).to(
                device=compute_device, dtype=torch.float32
            )
            style = reference[:, :, start_idx:stop_idx].permute(0, 2, 1, 3, 4)
            style = style.reshape(-1, 3, *generated.shape[-2:]).to(
                device=compute_device, dtype=torch.float32
            )
            content_low = _wavelet_low_frequency(content, self.levels)
            style_low = _wavelet_low_frequency(style, self.levels)
            corrected = (content - content_low + style_low).clamp_(-1.0, 1.0)
            corrected = corrected.reshape(
                generated.shape[0], stop_idx - start_idx, 3, *generated.shape[-2:]
            ).permute(0, 2, 1, 3, 4)
            corrected_video[:, :, start_idx:stop_idx] = corrected.to(
                device=generated.device, dtype=output_dtype
            )

        if use_cuda:
            compute_device = torch.device(f"cuda:{torch.cuda.current_device()}")
            step = min(self.chunk_size, 4)
            prev_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
            try:
                for start in range(0, generated.shape[2], step):
                    stop = min(start + step, generated.shape[2])
                    try:
                        _process_range(start, stop, compute_device)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        for fallback_start in range(start, generated.shape[2], self.chunk_size):
                            fallback_stop = min(fallback_start + self.chunk_size, generated.shape[2])
                            _process_range(fallback_start, fallback_stop, generated.device)
                        break
            finally:
                torch.backends.cudnn.allow_tf32 = prev_tf32
        else:
            for start in range(0, generated.shape[2], self.chunk_size):
                stop = min(start + self.chunk_size, generated.shape[2])
                _process_range(start, stop, generated.device)

        return corrected_video

    @torch.no_grad()
    def merge_and_correct(
        self,
        raw_generated: torch.Tensor,
        reference: torch.Tensor,
        *,
        factor: int,
        first: bool,
        mode: str,
        sigma: float,
        frame_limit: int | None = None,
        return_uint8: bool = False,
    ) -> torch.Tensor:
        """Temporally merge raw decoded frames and apply wavelet color correction in one GPU pass."""
        if raw_generated.ndim != 5 or raw_generated.shape[1] != 3:
            raise ValueError(f"Expected [B,3,F,H,W], got {tuple(raw_generated.shape)}")
        if factor <= 1 or mode != "gaussian":
            raise ValueError("merge_and_correct requires factor > 1 and mode='gaussian'")
        raw_frames = raw_generated.shape[2]
        tail_raw = raw_frames - (1 if first else 0)
        if tail_raw % factor:
            raise RuntimeError("decode segment is not aligned to temporal merge groups")
        merged_frames = (1 if first else 0) + tail_raw // factor
        if frame_limit is not None:
            merged_frames = min(merged_frames, max(frame_limit, 0))
        output_dtype = raw_generated.dtype
        if return_uint8:
            corrected_video = torch.empty(
                (raw_generated.shape[0], merged_frames, *raw_generated.shape[-2:], 3),
                device=raw_generated.device,
                dtype=torch.uint8,
            )
        else:
            corrected_video = torch.empty(
                (raw_generated.shape[0], 3, merged_frames, *raw_generated.shape[-2:]),
                device=raw_generated.device,
                dtype=output_dtype,
            )
        if merged_frames == 0:
            return corrected_video
        if reference.shape[2] < merged_frames:
            raise ValueError("reference has fewer frames than merged output")

        def _merge_and_correct_range(start_idx: int, stop_idx: int, compute_device: torch.device) -> None:
            raw_start = 0 if (first and start_idx == 0) else (1 if first else 0) + (start_idx - (1 if first else 0)) * factor
            raw_stop = (1 if first else 0) + (stop_idx - (1 if first else 0)) * factor
            raw_slice = raw_generated[:, :, raw_start:raw_stop].to(device=compute_device, dtype=output_dtype)
            if first and start_idx == 0:
                head = raw_slice[:, :, :1]
                tail = raw_slice[:, :, 1:]
            else:
                head = None
                tail = raw_slice
            if tail.shape[2]:
                tail = tail.reshape(raw_slice.shape[0], 3, -1, factor, *raw_slice.shape[-2:])
                positions = torch.arange(factor, device=compute_device, dtype=torch.float32)
                weights = torch.exp(-0.5 * ((positions - (factor - 1) / 2) / sigma).square())
                weights = weights / weights.sum()
                merged = (tail.float() * weights.view(1, 1, 1, factor, 1, 1)).sum(dim=3).to(output_dtype)
                content_t = merged if head is None else torch.cat((head, merged), dim=2)
            else:
                content_t = head
            del raw_slice, head, tail
            content = content_t.permute(0, 2, 1, 3, 4).reshape(-1, 3, *raw_generated.shape[-2:]).float()
            del content_t
            style = reference[:, :, start_idx:stop_idx].permute(0, 2, 1, 3, 4)
            style = style.reshape(-1, 3, *raw_generated.shape[-2:]).to(device=compute_device, dtype=torch.float32)
            content_low = _wavelet_low_frequency(content, self.levels)
            style_low = _wavelet_low_frequency(style, self.levels)
            corrected = (content - content_low + style_low).clamp_(-1.0, 1.0)
            if return_uint8:
                # Match exact CPU path: BF16 clamp output -> float32 -> +1 * 0.5 clamp * 255 round -> uint8
                frames_u8 = (
                    corrected.to(dtype=output_dtype)
                    .float()
                    .add_(1.0)
                    .mul_(0.5)
                    .clamp_(0.0, 1.0)
                    .mul_(255.0)
                    .round_()
                    .to(dtype=torch.uint8)
                    .permute(0, 2, 3, 1)
                    .reshape(raw_generated.shape[0], stop_idx - start_idx, *raw_generated.shape[-2:], 3)
                    .contiguous()
                )
                corrected_video[:, start_idx:stop_idx] = frames_u8.to(device=raw_generated.device)
            else:
                corrected = corrected.reshape(
                    raw_generated.shape[0], stop_idx - start_idx, 3, *raw_generated.shape[-2:]
                ).permute(0, 2, 1, 3, 4)
                corrected_video[:, :, start_idx:stop_idx] = corrected.to(
                    device=raw_generated.device, dtype=output_dtype
                )

        use_cuda = raw_generated.device.type == "cpu" and torch.cuda.is_available()
        if use_cuda:
            compute_device = torch.device(f"cuda:{torch.cuda.current_device()}")
            step = min(self.chunk_size, 4)
            prev_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
            try:
                for start in range(0, merged_frames, step):
                    stop = min(start + step, merged_frames)
                    try:
                        _merge_and_correct_range(start, stop, compute_device)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        for fallback_start in range(start, merged_frames, self.chunk_size):
                            fallback_stop = min(fallback_start + self.chunk_size, merged_frames)
                            _merge_and_correct_range(fallback_start, fallback_stop, raw_generated.device)
                        break
            finally:
                torch.backends.cudnn.allow_tf32 = prev_tf32
        else:
            for start in range(0, merged_frames, self.chunk_size):
                stop = min(start + self.chunk_size, merged_frames)
                _merge_and_correct_range(start, stop, raw_generated.device)
        return corrected_video
