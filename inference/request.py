from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class InferenceRequest:
    input_path: str | Path | None = None
    lq_video: torch.Tensor | None = None
    output_path: str | Path | None = None
    context: torch.Tensor | None = None
    height: int | None = None
    width: int | None = None
    max_frames: int | None = None
    fps: float | None = None
    resolution_mode: str = "strict"
    crop_box: tuple[int, int, int, int] | None = None

    def validate(self) -> None:
        if (self.input_path is None) == (self.lq_video is None):
            raise ValueError("Provide exactly one of input_path or lq_video")
        if self.lq_video is not None and self.lq_video.ndim != 5:
            raise ValueError("lq_video must be [B,C,F,H,W] or [B,F,C,H,W]")
        if self.lq_video is not None and self.lq_video.shape[0] != 1:
            raise ValueError("inference currently supports exactly one video (batch size 1)")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")
        if (self.height is None) != (self.width is None):
            raise ValueError("height and width must be provided together")
        if self.resolution_mode not in {"strict", "relaxed"}:
            raise ValueError("resolution_mode must be 'strict' or 'relaxed'")
        if self.crop_box is not None:
            if len(self.crop_box) != 4:
                raise ValueError("crop_box must be (top, left, height, width)")
            top, left, crop_h, crop_w = self.crop_box
            if top < 0 or left < 0 or crop_h <= 0 or crop_w <= 0:
                raise ValueError(f"Invalid crop_box: {self.crop_box}")


@dataclass
class InferenceResult:
    video: torch.Tensor | None
    output_path: str | None
    frames: int
    fps: float
    metadata: dict[str, Any] = field(default_factory=dict)
