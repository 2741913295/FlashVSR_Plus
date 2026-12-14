from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from inference.request import InferenceRequest


def _resize_tensor_video(
    value: torch.Tensor,
    height: int,
    width: int,
    *,
    crop_box: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    """Center-crop and resize a [B,C,F,H,W] tensor, optionally edge-padding to (height, width)."""
    if height <= 0 or width <= 0:
        raise ValueError("target height and width must be positive")
    resize_height, resize_width = (
        (crop_box[2], crop_box[3]) if crop_box is not None else (height, width)
    )
    source_height, source_width = value.shape[-2:]
    if (source_height, source_width) != (resize_height, resize_width):
        source_aspect = source_height / source_width
        target_aspect = resize_height / resize_width
        if source_aspect < target_aspect:
            crop_width = max(1, int(source_height / resize_height * resize_width))
            left = max(0, (source_width - crop_width) // 2)
            value = value[..., :, left:left + crop_width]
        else:
            crop_height = max(1, int(source_width / resize_width * resize_height))
            top = max(0, (source_height - crop_height) // 2)
            value = value[..., top:top + crop_height, :]
        batch, channels, frames = value.shape[:3]
        flat = value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, *value.shape[-2:])
        flat = F.interpolate(flat, size=(resize_height, resize_width), mode="bilinear", align_corners=False)
        value = flat.reshape(batch, frames, channels, resize_height, resize_width).permute(0, 2, 1, 3, 4)
    if crop_box is not None and (resize_height != height or resize_width != width):
        pad_top, pad_left, _, _ = crop_box
        pad_bottom = height - resize_height - pad_top
        pad_right = width - resize_width - pad_left
        batch, channels, frames = value.shape[:3]
        flat = value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, resize_height, resize_width)
        flat = F.pad(flat, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
        value = flat.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
    return value


def pil_center_crop_resize(
    frames: np.ndarray,
    target_height: int,
    target_width: int,
    *,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
    crop_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Center crop to the requested aspect ratio and resize with PIL.

    When ``crop_box`` (top, left, content_h, content_w) is provided, resize to
    (content_h, content_w) and edge-pad evenly around the center to
    (target_height, target_width).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected [F,H,W,3] RGB frames, got {frames.shape}")
    if target_height <= 0 or target_width <= 0:
        raise ValueError("target height and width must be positive")

    resize_height, resize_width = (
        (crop_box[2], crop_box[3]) if crop_box is not None else (target_height, target_width)
    )
    pad_top, pad_left = (crop_box[0], crop_box[1]) if crop_box is not None else (0, 0)
    pad_bottom = target_height - resize_height - pad_top
    pad_right = target_width - resize_width - pad_left
    needs_pad = crop_box is not None and (pad_top or pad_bottom or pad_left or pad_right)

    def resize(frame):
        image = Image.fromarray(frame, mode="RGB")
        source_width, source_height = image.size
        if source_width != resize_width or source_height != resize_height:
            source_aspect = source_height / source_width
            target_aspect = resize_height / resize_width
            if source_aspect < target_aspect:
                crop_width = int(source_height / resize_height * resize_width)
                left = (source_width - crop_width) // 2
                image = image.crop((left, 0, left + crop_width, source_height))
            else:
                crop_height = int(source_width / resize_width * resize_height)
                top = (source_height - crop_height) // 2
                image = image.crop((0, top, source_width, top + crop_height))
            image = image.resize((resize_width, resize_height), resample=resample)
        arr = np.asarray(image)
        if needs_pad:
            arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
        return arr

    if len(frames) > 1:
        with ThreadPoolExecutor(max_workers=4) as pool:
            output = list(pool.map(resize, frames))
    else:
        output = list(map(resize, frames))
    return np.ascontiguousarray(np.stack(output))


def load_lq_video(
    request: InferenceRequest,
    *,
    stream: bool = False,
) -> tuple[torch.Tensor, float]:
    request.validate()
    if request.lq_video is not None:
        value = request.lq_video
        if value.shape[1] != 3 and value.shape[2] == 3:
            value = value.permute(0, 2, 1, 3, 4)
        if value.shape[1] != 3:
            raise ValueError("lq_video channel dimension must be 3")
        if request.height is not None:
            value = _resize_tensor_video(
                value.float(), request.height, request.width, crop_box=request.crop_box
            )
        if request.max_frames is not None:
            value = value[:, :, : request.max_frames]
        return value.float(), float(request.fps or 24)

    capture = cv2.VideoCapture(str(Path(request.input_path).expanduser()))
    if not capture.isOpened():
        raise ValueError(f"Could not open input video: {request.input_path}")
    fps = float(request.fps or capture.get(cv2.CAP_PROP_FPS) or 24)
    frames = []
    try:
        while request.max_frames is None or len(frames) < request.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No frames decoded from: {request.input_path}")
    array = np.stack(frames)
    if request.height is not None or request.width is not None:
        if request.height is None or request.width is None:
            raise ValueError("height and width must be provided together")
        array = pil_center_crop_resize(
            array,
            request.height,
            request.width,
            resample=(Image.Resampling.BICUBIC if stream else Image.Resampling.BILINEAR),
            crop_box=request.crop_box,
        )
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).float()
    tensor = tensor.div(127.5).sub(1.0).permute(1, 0, 2, 3).unsqueeze(0)
    return tensor, fps


def get_lq_video_fps(request: InferenceRequest) -> float:
    request.validate()
    if request.lq_video is not None:
        return float(request.fps or 24)
    capture = cv2.VideoCapture(str(Path(request.input_path).expanduser()))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open input video: {request.input_path}")
        return float(request.fps or capture.get(cv2.CAP_PROP_FPS) or 24)
    finally:
        capture.release()


def iter_lq_video(
    request: InferenceRequest, *, chunk_frames: int, stream: bool = True,
    first_chunk_frames: int | None = None,
):
    """Yield bounded ``[1,3,F,H,W]`` CPU windows from a video file.

    Windows are independent ownership units: callers may release each tensor
    before requesting the next one. The final short window is yielded as-is;
    temporal padding remains the runner's responsibility.
    ``first_chunk_frames`` allows the unique first frame plus one full
    look-ahead region to be read before the first decode segment.
    """
    request.validate()
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    if first_chunk_frames is not None and first_chunk_frames <= 0:
        raise ValueError("first_chunk_frames must be positive")
    window_size = first_chunk_frames or chunk_frames
    if request.lq_video is not None:
        value = request.lq_video
        if value.shape[1] != 3 and value.shape[2] == 3:
            value = value.permute(0, 2, 1, 3, 4)
        if value.shape[1] != 3:
            raise ValueError("lq_video channel dimension must be 3")
        value = value[:, :, :request.max_frames] if request.max_frames else value
        if not value.shape[2]:
            raise ValueError("No frames in lq_video")
        start = 0
        while start < value.shape[2]:
            clip = value[:, :, start:start + window_size].float()
            if request.height is not None:
                clip = _resize_tensor_video(
                    clip, request.height, request.width, crop_box=request.crop_box
                )
            yield clip
            start += window_size
            window_size = chunk_frames
        return
    capture = cv2.VideoCapture(str(Path(request.input_path).expanduser()))
    if not capture.isOpened():
        raise ValueError(f"Could not open input video: {request.input_path}")
    count = 0
    batch = []
    try:
        while request.max_frames is None or count < request.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            batch.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(batch) == window_size:
                value = _frames_to_tensor(batch, request, stream=stream)
                batch.clear()
                yield value
                del value
                window_size = chunk_frames
        if batch:
            yield _frames_to_tensor(batch, request, stream=stream)
        if not count:
            raise ValueError(f"No frames decoded from: {request.input_path}")
    finally:
        capture.release()


def _frames_to_tensor(frames, request, *, stream):
    array = np.stack(frames)
    if request.height is not None:
        if request.width is None:
            raise ValueError("height and width must be provided together")
        array = pil_center_crop_resize(
            array, request.height, request.width,
            resample=Image.Resampling.BICUBIC if stream else Image.Resampling.BILINEAR,
            crop_box=request.crop_box,
        )
    return torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0).permute(1, 0, 2, 3).unsqueeze(0)
