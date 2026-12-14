"""Inference output serialization helpers."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import subprocess
from typing import Any

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import torch


class FramePostprocessorChain:
    """Run opt-in RGB processors in order before PNG writing and MP4 encoding."""

    def __init__(self, *processors):
        self.processors = processors

    def process_uint8_frames(self, frames: np.ndarray) -> np.ndarray:
        for processor in self.processors:
            frames = processor.process_uint8_frames(frames)
        return frames


def tensor_to_uint8_frame(
    frame: torch.Tensor, *, value_range: str = "neg_one_to_one"
) -> np.ndarray:
    if frame.ndim != 3:
        raise ValueError(f"Expected [C,H,W] or [H,W,C], got {frame.shape}")
    if frame.shape[0] in (1, 3) and frame.shape[-1] not in (1, 3):
        frame = frame.permute(1, 2, 0)
    if frame.shape[-1] == 1:
        frame = frame.repeat(1, 1, 3)
    value = frame.detach().to(device="cpu", dtype=torch.float32, copy=True)
    if value_range == "neg_one_to_one":
        value.add_(1.0).mul_(0.5)
    elif value_range != "zero_to_one":
        raise ValueError(
            f"value_range must be 'neg_one_to_one' or 'zero_to_one', got {value_range!r}"
        )
    value.clamp_(0.0, 1.0).mul_(255.0).round_()
    return value.to(torch.uint8).numpy()


def _write_png_frame(path: Path, rgb_frame: np.ndarray, compression: int) -> None:
    ok = cv2.imwrite(
        str(path),
        cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_PNG_COMPRESSION, compression],
    )
    if not ok:
        raise RuntimeError(f"Could not write PNG frame: {path}")


def tensor_to_uint8_frames(
    video: torch.Tensor, *, value_range: str = "neg_one_to_one"
) -> np.ndarray:
    if video.ndim == 5:
        if video.shape[0] != 1:
            raise ValueError("Pass one video at a time when saving")
        video = video[0]
    if video.ndim != 4:
        raise ValueError(f"Expected [F,C,H,W] or [B,C,F,H,W], got {video.shape}")
    if video.shape[0] in (1, 3) and video.shape[1] not in (1, 3):
        video = video.permute(1, 0, 2, 3)
    if video.shape[1] == 1:
        video = video.repeat(1, 3, 1, 1)
    return np.stack(
        [tensor_to_uint8_frame(frame, value_range=value_range) for frame in video]
    )


class IncrementalVideoWriter:
    """Append bounded CPU tensors to a single encoder session."""

    def __init__(
        self,
        path,
        fps,
        *,
        preset="veryfast",
        png_dir: str | Path | None = None,
        png_compression: int = 1,
        png_workers: int = 4,
        crop_box: tuple[int, int, int, int] | None = None,
        frame_postprocessor: Any = None,
    ):
        self.destination = Path(path)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.crop_box = crop_box
        self.frame_postprocessor = frame_postprocessor
        self.png_dir = Path(png_dir) if png_dir is not None else None
        self.png_compression = int(png_compression)
        self._png_executor: ThreadPoolExecutor | None = None
        self._png_futures: deque[Future] = deque()
        self._png_max_pending = max(2, int(png_workers) * 2)
        if self.png_dir is not None:
            self.png_dir.mkdir(parents=True, exist_ok=True)
            for stale in self.png_dir.glob("*.png"):
                stale.unlink()
            self._png_executor = ThreadPoolExecutor(max_workers=max(1, int(png_workers)))
        self.writer = imageio.get_writer(
            str(self.destination), format="FFMPEG", mode="I", fps=self.fps,
            codec="libx264", pixelformat="yuv420p", macro_block_size=None,
            output_params=["-preset", preset],
        )
        self.frame_count = 0
        self.first_frame = None

    def append(self, video, *, value_range="neg_one_to_one"):
        # Explicitly accept [B,C,F,H,W], avoiding ambiguous short F dimensions.
        if video.ndim != 5 or video.shape[0] != 1:
            raise ValueError("Expected one video [1,C,F,H,W]")
        frames = [
            tensor_to_uint8_frame(tensor_frame, value_range=value_range)
            for tensor_frame in video[0].permute(1, 0, 2, 3)
        ]
        if frames:
            self.append_uint8(np.stack(frames, axis=0))

    def append_uint8(self, frames: torch.Tensor | np.ndarray):
        """Append pre-converted uint8 [1,F,H,W,3] or [F,H,W,3] RGB frames."""
        if isinstance(frames, torch.Tensor):
            if frames.ndim == 5:
                if frames.shape[0] != 1:
                    raise ValueError("Expected one video [1,F,H,W,3]")
                frames = frames[0]
            if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
                raise ValueError(f"Expected uint8 [F,H,W,3], got {tuple(frames.shape)} {frames.dtype}")
            array = frames.detach().cpu().numpy()
        else:
            array = frames
            if array.ndim == 5:
                if array.shape[0] != 1:
                    raise ValueError("Expected one video [1,F,H,W,3]")
                array = array[0]
            if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
                raise ValueError(f"Expected uint8 [F,H,W,3], got {array.shape} {array.dtype}")
        if self.crop_box is not None:
            top, left, height, width = self.crop_box
            array = np.ascontiguousarray(array[:, top : top + height, left : left + width, :])
        if self.frame_postprocessor is not None and len(array):
            array = self.frame_postprocessor.process_uint8_frames(array)
        for frame in array:
            self._append_uint8_frame(np.ascontiguousarray(frame))

    def _append_uint8_frame(self, frame: np.ndarray) -> None:
        if self.first_frame is None:
            self.first_frame = frame
        if self._png_executor is not None and self.png_dir is not None:
            while len(self._png_futures) >= self._png_max_pending:
                self._png_futures.popleft().result()
            png_path = self.png_dir / f"{self.frame_count + 1:06d}.png"
            self._png_futures.append(
                self._png_executor.submit(
                    _write_png_frame, png_path, frame, self.png_compression
                )
            )
        self.writer.append_data(frame)
        self.frame_count += 1

    def close(self):
        png_error: BaseException | None = None
        try:
            while self._png_futures:
                future = self._png_futures.popleft()
                try:
                    future.result()
                except BaseException as exc:
                    if png_error is None:
                        png_error = exc
        finally:
            if self._png_executor is not None:
                self._png_executor.shutdown(wait=True)
                self._png_executor = None
            self.writer.close()
        if png_error is not None:
            raise png_error

    def verify(self):
        destination, fps = self.destination, self.fps
        frame_count, first_frame = self.frame_count, self.first_frame
        if first_frame is None:
            raise RuntimeError("No frames were written")
        height, width = first_frame.shape[:2]
        capture = cv2.VideoCapture(str(destination))
        ok, decoded_bgr = capture.read()
        saved_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        saved_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        saved_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        expected = (frame_count, width, height)
        actual = (saved_frames, saved_width, saved_height)
        if actual != expected:
            raise RuntimeError(
                f"Saved video round-trip mismatch for {destination}: {actual} != {expected}"
            )
        if not ok or decoded_bgr is None:
            raise RuntimeError(f"Could not decode the saved video: {destination}")
        if first_frame is None:
            raise RuntimeError("No frames were written")
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
        color_mae = float(
            np.mean(np.abs(decoded_rgb.astype(np.float32) - first_frame.astype(np.float32)))
        )
        if color_mae > 40.0:
            raise RuntimeError(
                f"Saved video color verification failed for {destination}: MAE={color_mae:.2f}"
            )
        return {
            "path": str(destination),
            "frames": saved_frames,
            "width": width,
            "height": height,
            "fps": fps,
            "codec": "libx264",
            "pixel_format": "yuv420p",
            "first_frame_color_mae": color_mae,
        }


def save_tensor_video(
    video: torch.Tensor,
    path: str | Path,
    fps: float = 16,
    *,
    value_range: str = "neg_one_to_one",
    preset: str = "veryfast",
    png_dir: str | Path | None = None,
    frame_postprocessor: Any = None,
) -> dict[str, Any]:
    """Save an RGB tensor as H.264 and verify the first decoded frame."""
    if video.ndim == 4:
        if video.shape[0] in (1, 3) and video.shape[1] not in (1, 3):
            video = video.permute(1, 0, 2, 3)
        video = video.permute(1, 0, 2, 3).unsqueeze(0)
    writer = IncrementalVideoWriter(
        path,
        fps,
        preset=preset,
        png_dir=png_dir,
        frame_postprocessor=frame_postprocessor,
    )
    try:
        writer.append(video, value_range=value_range)
    finally:
        writer.close()
    return writer.verify()


def mux_source_audio(
    video_path: str | Path,
    source_path: str | Path,
    destination: str | Path,
) -> None:
    """Copy the source audio stream when one exists, otherwise keep video-only."""
    video_path = Path(video_path)
    source_path = Path(source_path)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-i", str(video_path),
        "-i", str(source_path),
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "copy",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(destination),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Could not preserve source audio with ffmpeg: "
            + completed.stderr.splitlines()[-1]
        )
