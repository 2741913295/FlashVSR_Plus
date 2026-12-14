from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class _LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.is_contiguous(memory_format=torch.channels_last):
            return F.layer_norm(
                x.permute(0, 2, 3, 1),
                (x.shape[1],),
                self.weight,
                self.bias,
                self.eps,
            ).permute(0, 3, 1, 2)
        dtype = x.dtype
        x = x.float() if dtype in (torch.float16, torch.bfloat16) else x
        centered = x - x.mean(dim=1, keepdim=True)
        var = centered.square().mean(dim=1, keepdim=True)
        x = centered * torch.rsqrt(var + self.eps)
        return (x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)).to(dtype)


class _SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class _NAFBlock(nn.Module):
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_channel = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1, padding=0, stride=1, groups=1, bias=True),
        )
        self.sg = _SimpleGate()
        ffn_channel = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.norm1 = _LayerNorm2d(c)
        self.norm2 = _LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    """Megvii NAFNet architecture (forward returns inp + ending(x)).

    For NAFNet-QwenVAE-DeGrid, the trained target of forward(inp) is the signed
    correction residual (clean - degraded) for input in [0, 1].
    """

    def __init__(
        self,
        img_channel: int = 3,
        width: int = 32,
        middle_blk_num: int = 12,
        enc_blk_nums: Sequence[int] = (2, 2, 4, 8),
        dec_blk_nums: Sequence[int] = (2, 2, 2, 2),
    ):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1, stride=1, groups=1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[_NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan *= 2

        self.middle_blks = nn.Sequential(*[_NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[_NAFBlock(chan) for _ in range(num)]))

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(inp, (0, mod_pad_w, 0, mod_pad_h), mode="reflect") if (mod_pad_h or mod_pad_w) else inp
        x = self.intro(x)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        x = self.ending(x)
        x = x[:, :, :h, :w]
        return inp + x


def _parse_int_tuple(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if not raw:
        return default
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _tile_starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    stride = max(1, size - overlap)
    starts = list(range(0, length - size + 1, stride))
    last = length - size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _blend_mask(
    height: int,
    width: int,
    *,
    top_bound: bool,
    bottom_bound: bool,
    left_bound: bool,
    right_bound: bool,
    overlap: int,
    device: torch.device,
) -> torch.Tensor:
    v = torch.ones(height, device=device, dtype=torch.float32)
    h = torch.ones(width, device=device, dtype=torch.float32)
    if overlap > 0:
        if not top_bound:
            c = min(overlap, height)
            v[:c] = torch.linspace(1.0 / c, 1.0, c, device=device)
        if not bottom_bound:
            c = min(overlap, height)
            v[-c:] = torch.linspace(1.0, 1.0 / c, c, device=device)
        if not left_bound:
            c = min(overlap, width)
            h[:c] = torch.linspace(1.0 / c, 1.0, c, device=device)
        if not right_bound:
            c = min(overlap, width)
            h[-c:] = torch.linspace(1.0, 1.0 / c, c, device=device)
    return torch.minimum(v[:, None], h[None, :]).view(1, 1, height, width)


class NAFNetDeGrid:
    """Batched, tiled residual NAFNet post-processor for removing Wan2.1/Qwen VAE grids.

    Engineering optimizations:
    - GPU-direct uint8 -> float/bf16 conversion (4x less PCIe upload bandwidth).
    - NHWC channels_last execution for FP16/BF16 CUDA inference.
    - Optional batched tile inference with automatic OOM fallback to one tile.
    - Cached spatial tile blend masks per frame resolution.
    - Segment-level GPU residency: upload model once per segment, offload to CPU once done.
    """

    VALID_MODES = ("full", "dark", "bright")

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype | None = None,
        strength: float = 1.0,
        mode: str = "full",
        tile_size: int = 1024,
        tile_overlap: int = 128,
        tile_batch_size: int = 1,
    ):
        mode = str(mode).lower()
        if mode not in self.VALID_MODES:
            raise ValueError(f"degrid mode must be one of {self.VALID_MODES}; got {mode!r}")
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"DeGrid checkpoint not found: {self.checkpoint_path}")
        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype
        self.strength = float(strength)
        self.mode = mode
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.tile_batch_size = max(1, int(tile_batch_size))
        if not 0 <= self.tile_overlap < self.tile_size:
            raise ValueError("DeGrid tile overlap must be nonnegative and smaller than tile size")

        with safe_open(str(self.checkpoint_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            state_dict = {k: f.get_tensor(k) for k in f.keys()}

        self.model = NAFNet(
            img_channel=int(meta.get("img_channel", 3)),
            width=int(meta.get("width", 32)),
            middle_blk_num=int(meta.get("middle_blk_num", 12)),
            enc_blk_nums=_parse_int_tuple(meta.get("enc_blk_nums"), (2, 2, 4, 8)),
            dec_blk_nums=_parse_int_tuple(meta.get("dec_blk_nums"), (2, 2, 2, 2)),
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self._resident_device = torch.device("cpu")
        self._mask_cache: dict[tuple[int, int], tuple[list[tuple[int, int, int, int, torch.Tensor]], torch.Tensor]] = {}

    def _to_device(self, target: torch.device) -> None:
        if self._resident_device == target:
            return
        if target.type == "cuda":
            self.model.to(device=target, dtype=self.dtype)
            if self.dtype in (torch.float16, torch.bfloat16):
                self.model.to(memory_format=torch.channels_last)
        else:
            self.model.to(device=target, dtype=torch.float32)
        self._resident_device = target

    def offload(self) -> None:
        self._mask_cache.clear()
        self._to_device(torch.device("cpu"))
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_tile_plan(
        self, h: int, w: int
    ) -> tuple[list[tuple[int, int, int, int, torch.Tensor]], torch.Tensor]:
        key = (h, w)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        y_starts = _tile_starts(h, self.tile_size, self.tile_overlap)
        x_starts = _tile_starts(w, self.tile_size, self.tile_overlap)
        plan: list[tuple[int, int, int, int, torch.Tensor]] = []
        wgt = torch.zeros((1, 1, h, w), device=self.device, dtype=torch.float32)
        for top in y_starts:
            bottom = min(top + self.tile_size, h)
            for left in x_starts:
                right = min(left + self.tile_size, w)
                mask = _blend_mask(
                    bottom - top,
                    right - left,
                    top_bound=(top == 0),
                    bottom_bound=(bottom >= h),
                    left_bound=(left == 0),
                    right_bound=(right >= w),
                    overlap=self.tile_overlap,
                    device=self.device,
                )
                wgt[:, :, top:bottom, left:right].add_(mask)
                plan.append((top, bottom, left, right, mask))
        inv_wgt = wgt.clamp_min_(1e-8).reciprocal_()
        self._mask_cache[key] = (plan, inv_wgt)
        return plan, inv_wgt

    def _run_tile_batch(self, tiles: list[torch.Tensor], use_cl: bool) -> list[torch.Tensor]:
        if len(tiles) == 1:
            t = tiles[0]
            if use_cl:
                t = t.contiguous(memory_format=torch.channels_last)
            return [self.model(t).float()]
        batch = torch.cat(tiles, dim=0)
        if use_cl:
            batch = batch.contiguous(memory_format=torch.channels_last)
        try:
            out = self.model(batch).float()
            return list(out.split(1, dim=0))
        except torch.cuda.OutOfMemoryError:
            del batch
        # Retry after the failed forward's traceback releases its activations.
        torch.cuda.empty_cache()
        self.tile_batch_size = 1
        return [self._run_tile_batch([tile], use_cl)[0] for tile in tiles]

    @torch.inference_mode()
    def predict_residual(self, image_01_gpu: torch.Tensor) -> torch.Tensor:
        """Predict signed correction residual for [1, 3, H, W] tensor in [0, 1] on self.device."""
        _, _, h, w = image_01_gpu.shape
        use_cl = self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)

        if h <= self.tile_size and w <= self.tile_size:
            inp = image_01_gpu.to(dtype=self.dtype)
            if use_cl:
                inp = inp.contiguous(memory_format=torch.channels_last)
            return self.model(inp).float()

        plan, inv_wgt = self._get_tile_plan(h, w)
        acc = torch.zeros((1, 3, h, w), device=self.device, dtype=torch.float32)

        # Group tiles of identical shape into mini-batches (all 1024x1024 tiles batch cleanly).
        i = 0
        n = len(plan)
        while i < n:
            top0, bot0, left0, right0, _ = plan[i]
            th, tw = bot0 - top0, right0 - left0
            group_coords = []
            group_tiles = []
            while i < n and len(group_tiles) < self.tile_batch_size:
                top, bot, left, right, mask = plan[i]
                if (bot - top) != th or (right - left) != tw:
                    break
                group_coords.append((top, bot, left, right, mask))
                group_tiles.append(image_01_gpu[:, :, top:bot, left:right].to(dtype=self.dtype))
                i += 1
            outs = self._run_tile_batch(group_tiles, use_cl)
            for (top, bot, left, right, mask), res_tile in zip(group_coords, outs):
                acc[:, :, top:bot, left:right].add_(res_tile.mul_(mask))
            del group_tiles, outs
        return acc.mul_(inv_wgt)

    def _apply_mode(self, residual: torch.Tensor) -> torch.Tensor:
        if self.mode == "dark":
            return residual.clamp_min_(0.0)
        if self.mode == "bright":
            return residual.clamp_max_(0.0)
        return residual

    def _process_one_gpu_resident(self, frame: np.ndarray) -> np.ndarray:
        u8_gpu = torch.from_numpy(np.ascontiguousarray(frame)).to(
            device=self.device, non_blocking=(self.device.type == "cuda")
        )
        inp = u8_gpu.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
        del u8_gpu
        res = self._apply_mode(self.predict_residual(inp))
        cleaned = (
            inp.add_(res, alpha=self.strength)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(dtype=torch.uint8)
        )
        out = cleaned[0].permute(1, 2, 0).contiguous().cpu().numpy()
        del inp, res, cleaned
        return out

    @torch.inference_mode()
    def process_uint8_frames(
        self, frames: np.ndarray, *, offload_after: bool = True
    ) -> np.ndarray:
        """Process a batch of uint8 [F, H, W, 3] RGB frames with single GPU residency."""
        if self.strength == 0.0 or len(frames) == 0:
            return frames
        self._to_device(self.device)
        try:
            out = np.empty_like(frames)
            for idx in range(frames.shape[0]):
                try:
                    out[idx] = self._process_one_gpu_resident(frames[idx])
                except torch.cuda.OutOfMemoryError:
                    if self.tile_size <= 1024:
                        raise
                else:
                    continue
                self._mask_cache.clear()
                torch.cuda.empty_cache()
                self.tile_size = 1024
                self.tile_overlap = min(self.tile_overlap, self.tile_size // 2)
                self.tile_batch_size = 1
                out[idx] = self._process_one_gpu_resident(frames[idx])
            return out
        finally:
            if offload_after:
                self.offload()

    @torch.inference_mode()
    def process_uint8_frame(
        self, frame: np.ndarray, *, offload_after: bool = False
    ) -> np.ndarray:
        """Process a single uint8 [H, W, 3] RGB frame."""
        if self.strength == 0.0:
            return frame
        return self.process_uint8_frames(frame[None, ...], offload_after=offload_after)[0]


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone NAFNet-QwenVAE-DeGrid post-processor for PNG/JPG images or folders."
    )
    parser.add_argument("--input", required=True, help="input image file or directory of PNG/JPG frames")
    parser.add_argument("--output", required=True, help="output image file or directory")
    parser.add_argument(
        "--ckpt",
        default=str(Path(__file__).resolve().parents[2] / "ckpts" / "NAFNet-QwenVAE-DeGrid.safetensors"),
        help="path to NAFNet-QwenVAE-DeGrid.safetensors",
    )
    parser.add_argument("--strength", type=float, default=1.0, help="residual strength (default: 1.0)")
    parser.add_argument("--mode", choices=["full", "dark", "bright"], default="full")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=int, default=128)
    parser.add_argument("--tile-batch", type=int, default=4)
    args = parser.parse_args()

    src = Path(args.input).expanduser()
    dst = Path(args.output).expanduser()
    degrid = NAFNetDeGrid(
        args.ckpt,
        device=args.device,
        dtype={"auto": None, "fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype],
        strength=args.strength,
        mode=args.mode,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        tile_batch_size=args.tile_batch,
    )
    try:
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            for idx, path in enumerate(files, 1):
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cleaned = degrid.process_uint8_frame(rgb, offload_after=False)
                cv2.imwrite(str(dst / path.name), cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR))
                if idx == 1 or idx % 10 == 0 or idx == len(files):
                    print(f"[{idx}/{len(files)}] {path.name}", flush=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {src}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cleaned = degrid.process_uint8_frame(rgb, offload_after=False)
            cv2.imwrite(str(dst), cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR))
            print(f"Saved: {dst}")
    finally:
        degrid.offload()


if __name__ == "__main__":
    _main()
