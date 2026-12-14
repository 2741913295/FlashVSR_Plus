"""Bounded CUDA filtering of locally coherent 2, 4 and 8 pixel harmonics."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


_COHERENCE_START = .41
_COHERENCE_WIDTH = .22
_NOISE_MULTIPLIER = .95
_MIN_AMPLITUDE = .035
_COHERENT_NOISE_FRACTION = .85
_ESTIMATE_GAIN = 2.


@triton.jit
def _luma(rgb, at):
    return (0.299 * tl.load(rgb + 3*at).to(tl.float32)
            + 0.587 * tl.load(rgb + 3*at + 1).to(tl.float32)
            + 0.114 * tl.load(rgb + 3*at + 2).to(tl.float32))


@triton.jit
def _reflect(at, SIZE: tl.constexpr):
    period: tl.constexpr = max(1, 2 * (SIZE - 1))
    at = at % period
    return tl.minimum(at, period - at)


@triton.jit
def _windowed_luma(rgb, window, tiles, H: tl.constexpr, W: tl.constexpr,
                   NY: tl.constexpr, NX: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    pixel = tl.arange(0, B*B)
    y = _reflect(tile // NX * B + pixel // B, H)
    x = _reflect(tile % NX * B + pixel % B, W)
    tl.store(tiles + tile*B*B + pixel, _luma(rgb, y*W+x) * tl.load(window+pixel))


@triton.jit
def _pattern(patterns, NX: tl.constexpr, x, y, phase):
    return tl.load(patterns + (y * NX + x) * 64 + phase)


@triton.jit
def _render(rgb, patterns, out, H: tl.constexpr, W: tl.constexpr,
            NY: tl.constexpr, NX: tl.constexpr, B: tl.constexpr,
    strength, BLOCK: tl.constexpr):
    at = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    at = tl.minimum(at, H*W-1)
    y, x = at // W, at % W
    # Interpolate envelopes between tile centers, with the phase fixed to
    # the original pixel coordinates. No block output is spliced at a seam.
    ax = tl.maximum(0., tl.minimum(NX-1., (x+0.5)/B-0.5))
    ay = tl.maximum(0., tl.minimum(NY-1., (y+0.5)/B-0.5))
    x0, y0 = ax.to(tl.int32), ay.to(tl.int32)
    x1, y1 = tl.minimum(x0+1, NX-1), tl.minimum(y0+1, NY-1)
    fx, fy = ax-x0, ay-y0
    phase = (y % 8)*8+x % 8
    upper = (1.-fx)*_pattern(patterns, NX, x0, y0, phase) + fx*_pattern(patterns, NX, x1, y0, phase)
    lower = (1.-fx)*_pattern(patterns, NX, x0, y1, phase) + fx*_pattern(patterns, NX, x1, y1, phase)
    periodic = (1.-fy)*upper + fy*lower
    # Probe on both sides of a pixel. A one-pixel grid changes at most a few
    # levels here, whereas a true silhouette attenuates the correction.
    center = _luma(rgb, at)
    left = _luma(rgb, y*W + tl.maximum(x-2, 0))
    right = _luma(rgb, y*W + tl.minimum(x+2, W-1))
    up = _luma(rgb, tl.maximum(y-2, 0)*W+x)
    down = _luma(rgb, tl.minimum(y+2, H-1)*W+x)
    contrast = tl.maximum(tl.maximum(tl.abs(center-left),tl.abs(center-right)),
                          tl.maximum(tl.abs(center-up),tl.abs(center-down)))
    near_x = _luma(rgb, y*W + tl.minimum(x+1, W-1))
    near_y = _luma(rgb, tl.minimum(y+1, H-1)*W+x)
    contrast = tl.maximum(contrast, tl.maximum(tl.abs(center-near_x),tl.abs(center-near_y)))
    activity = tl.maximum(0., tl.minimum(1., contrast / 2.))
    edge = tl.maximum(0., tl.minimum(1., (44.-contrast)/32.))
    dark = tl.maximum(0., tl.minimum(1., tl.maximum((center-9.)/15., (contrast-1.)/4.)))
    change = tl.maximum(-7., tl.minimum(7., -strength * periodic * edge * dark * activity))
    r = tl.load(rgb + 3*at).to(tl.int32)
    g = tl.load(rgb + 3*at+1).to(tl.int32)
    b = tl.load(rgb + 3*at+2).to(tl.int32)
    # A common RGB increment changes BT.601 Y only. Restrict the increment
    # to the available channel headroom, including strongly colored edges.
    delta = tl.extra.cuda.libdevice.rint(change).to(tl.int32)
    delta = tl.minimum(255-tl.maximum(r,tl.maximum(g,b)), tl.maximum(-tl.minimum(r,tl.minimum(g,b)),delta))
    valid = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK) < H*W
    tl.store(out + 3*at, r+delta, valid)
    tl.store(out + 3*at+1, g+delta, valid)
    tl.store(out + 3*at+2, b+delta, valid)


@dataclass(frozen=True)
class _Plan:
    height: int
    width: int
    window: torch.Tensor
    targets: torch.Tensor
    neighbors: torch.Tensor
    inverse_indices: torch.Tensor


class PhaseLockedDeGrid:
    """Apply luminance-only corrections with at most one 4K frame on CUDA."""

    def __init__(self, *, device="cuda:0", strength=1.0, block_size=32):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("PhaseLockedDeGrid requires a CUDA device")
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("Phase degrid strength must be finite and nonnegative")
        if block_size not in (16, 32):
            raise ValueError("Phase degrid blocks must be 16×16 or 32×32")
        self.strength = float(strength)
        self.block_size = block_size
        self.frames_processed = 0
        self.processing_seconds = 0.0
        self._plan_key = None
        self._plan = None

    def _make_plan(self, h, w):
        if self._plan_key == (h,w):
            return self._plan
        b = self.block_size
        hann = torch.hann_window(b, device=self.device, dtype=torch.float32)
        window = (hann[:,None] * hann[None,:]).contiguous()
        # Include same-period and mixed-period axes. For the DC and Nyquist
        # columns the negative-y partner is needed by the real inverse FFT.
        bins = [(y,x) for y in (0,1,2,4,-2,-1) for x in (0,1,2,4) if (y,x)!=(0,0)]
        step = b//8
        row = b//2+1
        def index(y, x):
            if x < 0 or x > b//2:
                y, x = -y, -x
            return (y % b)*row + (x % b)
        offsets = ((-2,-2),(-2,0),(-2,2),(0,-2),(0,2),(2,-2),(2,0),(2,2))
        # On 16×16 blocks a distance of two bins can land on another target.
        # Use odd neighbor offsets there. The default 32×32 path uses ±2
        # to avoid the periodic Hann window's immediate side lobes.
        if b == 16:
            offsets = tuple((dy//2, dx//2) for dy,dx in offsets)
        tensor = lambda a: torch.tensor(a, dtype=torch.int64, device=self.device)
        self._plan = _Plan(triton.cdiv(h,b), triton.cdiv(w,b), window,
                           tensor([index(y*step,x*step) for y,x in bins]),
                           tensor([index(y*step+dy,x*step+dx) for y,x in bins for dy,dx in offsets]),
                           tensor([(y % 8)*5+x for y,x in bins]))
        self._plan_key = (h,w)
        return self._plan

    @torch.inference_mode()
    def process_cuda_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Process contiguous CUDA uint8 HWC RGB data. Returns a separate tensor."""
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != torch.uint8:
            raise ValueError("Expected HWC RGB uint8 frame")
        expected = torch.device("cuda", self.device.index if self.device.index is not None else torch.cuda.current_device())
        if frame.device != expected:
            raise ValueError("Frame must be allocated on the configured CUDA device")
        if self.strength == 0:
            return frame
        h,w,_ = frame.shape
        if not h or not w:
            raise ValueError("Image dimensions must be positive")
        with torch.cuda.device(frame.device):
            return self._process_frame(frame.contiguous(), h, w)

    def _process_frame(self, frame, h, w):
        b = self.block_size
        plan = self._make_plan(h,w)
        ny,nx = plan.height,plan.width
        tiles = torch.empty((ny,nx,b,b), device=frame.device, dtype=torch.float32)
        _windowed_luma[(ny*nx,)](frame,plan.window,tiles,h,w,ny,nx,b)
        fft = torch.fft.rfft2(tiles, dim=(-2,-1)).flatten(2)
        del tiles
        # Scale coefficients by the sum of the periodic Hann window.
        z = fft.index_select(2,plan.targets) * (4.0/(b*b))
        neighbors = fft.index_select(2,plan.neighbors) * (4.0/(b*b))
        floor = neighbors.abs().view(ny,nx,z.shape[-1],8).mean(dim=-1)
        del fft
        fields = torch.stack((z.real,z.imag,z.abs(),floor),dim=0)
        pooled = F.avg_pool2d(fields.permute(0,3,1,2),3,stride=1,padding=1,count_include_pad=False)
        real,imag,amplitude,noise = pooled.permute(0,2,3,1).unbind(0)
        neighbor_components = torch.view_as_real(neighbors).flatten(2).permute(2,0,1).unsqueeze(0)
        neighbor_mean = F.avg_pool2d(neighbor_components,3,stride=1,padding=1,count_include_pad=False)
        neighbor_mean = neighbor_mean[0].permute(1,2,0).view(ny,nx,z.shape[-1],8,2)
        coherent_noise = neighbor_mean.square().sum(dim=-1).sqrt().mean(dim=-1)
        noise = noise.lerp(coherent_noise,_COHERENT_NOISE_FRACTION)
        mean = torch.complex(real,imag)
        magnitude = mean.abs()
        coherence = magnitude / amplitude.clamp_min(1e-6)
        confidence = ((coherence - _COHERENCE_START) / _COHERENCE_WIDTH).clamp(0,1)
        unit = mean / magnitude.clamp_min(1e-6)
        excess = (magnitude - _NOISE_MULTIPLIER * noise - _MIN_AMPLITUDE).clamp_min(0)
        aligned = (z.real*unit.real + z.imag*unit.imag).clamp_min(0)
        correction = unit * torch.minimum(excess * confidence * _ESTIMATE_GAIN, aligned)
        inverse = torch.zeros((ny,nx,40), device=frame.device, dtype=torch.complex64)
        inverse.index_copy_(2,plan.inverse_indices,correction)
        patterns = torch.fft.irfft2(inverse.view(ny,nx,8,5),s=(8,8),norm="forward")
        output = torch.empty_like(frame)
        _render[(triton.cdiv(h*w,256),)](frame,patterns,output,h,w,ny,nx,b,self.strength,256)
        return output

    @torch.inference_mode()
    def process_uint8_frames(self, frames: np.ndarray) -> np.ndarray:
        """Process [F,H,W,3] RGB without stacking multiple frames in VRAM."""
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError("Expected FHWC RGB uint8 frames")
        if not len(frames) or self.strength == 0:
            return frames
        start = time.perf_counter()
        if len(frames) == 1:
            result = self._numpy_frame(frames[0])[None]
        else:
            result = np.empty_like(frames, order="C")
            for index,frame in enumerate(frames):
                result[index] = self._numpy_frame(frame)
        self.frames_processed += len(frames)
        self.processing_seconds += time.perf_counter() - start
        return result

    def _numpy_frame(self, frame):
        contiguous = np.require(frame, requirements=("C", "W"))
        source = torch.from_numpy(contiguous).to(self.device)
        return self.process_cuda_frame(source).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output paths must differ")
    processor = PhaseLockedDeGrid(device=args.device,strength=args.strength)
    if args.input.is_dir():
        files = sorted(
            p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        outputs = [args.output / f"{p.stem}.png" for p in files]
    else:
        files,outputs = [args.input],[args.output]
    if not files or len(set(outputs)) != len(outputs):
        parser.error("no images or ambiguous output names")
    for src,dst in zip(files,outputs):
        bgr = cv2.imread(str(src),cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Could not read {src}")
        rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        clean = processor.process_uint8_frames(rgb[None])[0]
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(dst),cv2.cvtColor(clean,cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {dst}")


if __name__ == "__main__":
    main()
