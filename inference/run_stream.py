from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

import argparse
from datetime import datetime
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import torch

from inference import (
    InferenceRequest,
    build_inference_pipeline,
)
from inference.adaptive import apply_adaptive_memory_policy
from inference.console import print_banner, print_stage
from inference.metrics import MemorySampler, Tee
from inference.presets import INFERENCE_MODES, model_paths_for_mode, stream_config_for_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a FlashVSR+ stream inference checkpoint"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--height", type=int, default=None,
                        help="target output height (multiple of 128; auto-computed from --scale if omitted)")
    parser.add_argument("--width", type=int, default=None,
                        help="target output width (multiple of 128; auto-computed from --scale if omitted)")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="upscale factor used when --height or --width is omitted (default: 2.0)")
    parser.add_argument(
        "--resolution-mode",
        choices=["strict", "relaxed"],
        default="strict",
        help="strict aligns output to 128-multiples; relaxed preserves exact scaled resolution via centered edge-padding and crop",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decode-every", default="auto",
                        help="auto selects resolution-adaptive chunk size (16 for <=260 blocks, 8 for >260); or pass a positive multiple of 4")
    parser.add_argument(
        "--hardware-profile",
        choices=["auto", "generic"],
        default="auto",
        help="backend policy: auto detects installed GPU kernels; generic uses SDPA",
    )
    parser.add_argument(
        "--attn-kernel",
        choices=["auto", "sdpa", "block_sparse", "triton_block_sparse"],
        default="auto",
        help="override the causal/sparse stream attention backend",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=INFERENCE_MODES,
        default="base",
        help="inference preset: turbo uses hybrid-b25; base and v1 disable hybrid routing",
    )
    parser.add_argument(
        "--ckpt-dir",
        default=None,
        help="override the mode checkpoint directory containing dit.safetensors and lq_proj_in.safetensors",
    )
    parser.add_argument(
        "--decoder",
        choices=["tiny", "vae"],
        default="tiny",
        help="decoder backend: tiny (TCDecoder, default) or vae (full Wan2.1_VAE with streaming tiled decode)",
    )
    parser.add_argument(
        "--serial-tiny-decoder",
        action="store_true",
        help="force strict serial TinyDecoder execution",
    )
    parser.add_argument(
        "--tiny-decoder-mode",
        choices=["auto", "serial", "parallel"],
        default="auto",
        help="TinyDecoder mode: auto, serial, or full temporal parallel",
    )
    parser.add_argument(
        "--tiny-decoder-channels-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use channels-last BF16 TinyDecoder convolutions (default: true)",
    )
    parser.add_argument(
        "--cf",
        "--color-correction",
        dest="color_correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable low-frequency color correction (default: enabled)",
    )
    parser.add_argument(
        "--color-correction-levels",
        type=int,
        default=5,
        help="wavelet color-correction levels (default: 5)",
    )
    parser.add_argument(
        "--color-correction-chunk-size",
        type=int,
        default=16,
        help="frames processed per color-correction chunk (default: 16)",
    )
    parser.add_argument(
        "--offload-original-cache",
        action="store_true",
        help="keep original-attention layer KV caches on CPU between stream chunks",
    )
    parser.add_argument(
        "--cache-offload-mode",
        choices=["auto", "never", "always"],
        default="auto",
        help="stream KV policy: auto by resolution/VRAM, or force never/always",
    )
    parser.add_argument(
        "--temporal-compression",
        "--temporal_compression",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="effective temporal compression: 4 is default, 1 disables temporal compression",
    )
    parser.add_argument(
        "--temporal-merge",
        "--temporal_merge",
        choices=["gaussian", "first"],
        default="gaussian",
        help="how repeated decoded frames are collapsed when temporal compression is 1 or 2",
    )
    parser.add_argument(
        "--temporal-gaussian-sigma",
        "--temporal_gaussian_sigma",
        type=float,
        default=1.0,
        help="Gaussian sigma used by --temporal-merge gaussian",
    )
    parser.add_argument(
        "--video-preset",
        choices=[
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
        ],
        default="slow",
        help="x264 encoding preset for output video speed/size tradeoff",
    )
    parser.add_argument(
        "--png-dir",
        default=None,
        help="optional directory to save lossless 8-bit PNG frames alongside MP4",
    )
    parser.add_argument(
        "--stats-json",
        default=None,
        help="optional path to write timing, GPU VRAM, and RAM metrics JSON",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="optional path to duplicate console output to a log file",
    )
    parser.add_argument("--opt6-offload", type=int, choices=(27, 30),
                        help="opt in to bounded 4K Base KV staging and preallocated decoder output")
    parser.add_argument("--profile-stages", action="store_true",
                        help="include detailed stream, decoder, allocator and system timings in --stats-json")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="enable near-lossless fast mode (exp2 BLOCK_N=64 sparse attention, fused RMSNorm, larger 4K FFN slabs)",
    )
    parser.add_argument(
        "--degrid",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="opt in to NAFNet-QwenVAE-DeGrid residual post-processing before writing MP4/PNG",
    )
    parser.add_argument(
        "--degrid-ckpt",
        default=None,
        help="override path to NAFNet-QwenVAE-DeGrid.safetensors (default: ckpts/NAFNet-QwenVAE-DeGrid.safetensors)",
    )
    parser.add_argument(
        "--degrid-strength",
        type=float,
        default=1.0,
        help="DeGrid residual strength multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--degrid-mode",
        choices=["full", "dark", "bright"],
        default="full",
        help="DeGrid residual mode: full (default), dark, or bright",
    )
    parser.add_argument("--degrid-dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--degrid-tile-size", type=int, default=1024)
    parser.add_argument("--phase-degrid", action=argparse.BooleanOptionalAction, default=False,
                        help="apply local phase-locked luminance de-gridding to exported frames")
    parser.add_argument("--phase-degrid-strength", type=float, default=1.0,
                        help="strength for --phase-degrid (default: 1.0)")
    args = parser.parse_args()
    if args.profile_stages and not args.stats_json:
        parser.error("--profile-stages requires --stats-json")
    return args


def _read_video_metadata(input_path: str) -> tuple[int, int, int, float]:
    capture = cv2.VideoCapture(str(Path(input_path).expanduser()))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input video: {input_path}")
        src_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source video dimensions: {src_w}x{src_h}")
    return src_w, src_h, frames, fps


def _resolve_dimensions(
    input_path: str,
    height: int | None,
    width: int | None,
    scale: float,
    resolution_mode: str = "strict",
) -> tuple[int, int, int, int, tuple[int, int, int, int] | None, int, int, int, float]:
    """Resolve source metadata, 128-aligned model canvas, and exact output dimensions."""
    src_w, src_h, frames, fps = _read_video_metadata(input_path)
    if scale <= 0:
        raise ValueError(f"--scale must be positive; got {scale}")
    if resolution_mode == "strict":
        target_h = height if height is not None else max(128, ((round(scale * src_h) + 64) // 128) * 128)
        target_w = width if width is not None else max(128, ((round(scale * src_w) + 64) // 128) * 128)
        return target_h, target_w, target_h, target_w, None, src_w, src_h, frames, fps
    if resolution_mode != "relaxed":
        raise ValueError(f"Unsupported resolution_mode: {resolution_mode!r}")
    target_h = height if height is not None else max(1, round(scale * src_h))
    target_w = width if width is not None else max(1, round(scale * src_w))
    model_h = ((target_h + 127) // 128) * 128
    model_w = ((target_w + 127) // 128) * 128
    pad_h = model_h - target_h
    pad_w = model_w - target_w
    crop_box = (pad_h // 2, pad_w // 2, target_h, target_w) if (pad_h > 0 or pad_w > 0) else None
    return model_h, model_w, target_h, target_w, crop_box, src_w, src_h, frames, fps


def _write_stats(stats_path: Path, record: dict) -> None:
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = stats_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(stats_path)


def main() -> None:
    args = parse_args()
    model_h, model_w, target_h, target_w, crop_box, src_w, src_h, src_frames, src_fps = _resolve_dimensions(
        args.input, args.height, args.width, args.scale, args.resolution_mode
    )
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.stats_json).expanduser().resolve() if args.stats_json else output.parent / "stats.json"
    log_path = Path(args.log_file).expanduser().resolve() if args.log_file else output.parent / "run.log"

    logfile = None
    old_out, old_err = sys.stdout, sys.stderr
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logfile = log_path.open("w", encoding="utf-8", buffering=1)
        sys.stdout = Tee(old_out, logfile)
        sys.stderr = Tee(old_err, logfile)

    try:
        tiny_decoder_mode = (
            "serial" if args.serial_tiny_decoder else args.tiny_decoder_mode
        )
        config = stream_config_for_mode(
            args.mode,
            device=args.device,
            seed=args.seed,
            decoder_kind=args.decoder,
            decode_every=args.decode_every,
            tiny_decoder_mode=tiny_decoder_mode,
            tiny_decoder_channels_last=args.tiny_decoder_channels_last,
            offload_original_cache=args.offload_original_cache,
            cache_offload_mode=args.cache_offload_mode,
            temporal_compression=args.temporal_compression,
            temporal_merge=args.temporal_merge,
            temporal_gaussian_sigma=args.temporal_gaussian_sigma,
            attn_kernel=args.attn_kernel,
            hardware_profile=args.hardware_profile,
            color_correction=args.color_correction,
            color_correction_levels=args.color_correction_levels,
            color_correction_chunk_size=args.color_correction_chunk_size,
            fast_math=args.fast,
        )
        policy = apply_adaptive_memory_policy(
            config,
            height=model_h,
            width=model_w,
            explicit_decode_every=(str(args.decode_every).lower() != "auto"),
            explicit_cache_offload=(args.offload_original_cache or args.cache_offload_mode != "auto"),
        )
        if args.opt6_offload is not None:
            if args.mode != "base" or policy["spatial_blocks"] <= 260 or policy["pin_memory"]:
                raise ValueError("--opt6-offload requires large-canvas Base with pageable KV")
            config.bounded_kv_staging = True
            config.decoder.preallocate_cpu_output = True
            config.stream_cache_offload_layers = tuple(range(args.opt6_offload))
            policy["offload_layers"] = args.opt6_offload
        paths = model_paths_for_mode(root, args.mode, args.ckpt_dir)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; run this command with host GPU access")
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.993, device)
        torch.cuda.reset_peak_memory_stats(device)

        print_banner()
        print_stage("Loading model weights...")
        load_started = time.perf_counter()
        pipeline = build_inference_pipeline(config, paths)
        torch.cuda.synchronize(device)
        model_load_seconds = time.perf_counter() - load_started
        print_stage(f"Model loading complete ({model_load_seconds:.2f}s)", done=True)
        print_stage(
            "Attention mode: TURBO / HYBRID-B25"
            if config.is_hybrid_sliding
            else "Attention mode: BASE"
        )
        degrid_processor = None
        if args.degrid and args.degrid_strength != 0.0:
            from inference.postprocessing import NAFNetDeGrid

            degrid_ckpt = (
                Path(args.degrid_ckpt).expanduser()
                if args.degrid_ckpt
                else root / "ckpts" / "NAFNet-QwenVAE-DeGrid.safetensors"
            )
            degrid_processor = NAFNetDeGrid(
                degrid_ckpt,
                device=config.device,
                dtype={"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.degrid_dtype],
                strength=args.degrid_strength,
                mode=args.degrid_mode,
                tile_size=args.degrid_tile_size,
            )

        phase_degrid_processor = None
        if args.phase_degrid and args.phase_degrid_strength != 0.0:
            from inference.postprocessing import PhaseLockedDeGrid

            phase_degrid_processor = PhaseLockedDeGrid(device=config.device, strength=args.phase_degrid_strength)
        postprocessor = phase_degrid_processor or degrid_processor
        if phase_degrid_processor is not None and degrid_processor is not None:
            from inference.output import FramePostprocessorChain

            postprocessor = FramePostprocessorChain(degrid_processor, phase_degrid_processor)

        res_note = (
            f" · mode={args.resolution_mode}"
            + (f" (canvas={model_w}x{model_h})" if crop_box is not None else "")
            + (" · fast=True" if args.fast else "")
            + (
                f" · degrid={args.degrid_mode}({args.degrid_strength:g})"
                if degrid_processor is not None
                else " · degrid=off"
            )
            + (f" · phase-degrid={args.phase_degrid_strength:g}" if phase_degrid_processor is not None else "")
        )
        print_stage(
            f"Configuration: {args.mode} · {config.attn_kernel} · "
            f"{config.dtype} · {config.device} · decoder={config.decoder.kind} · "
            f"input={src_w}x{src_h} -> output={target_w}x{target_h}{res_note} · "
            f"blocks={policy['spatial_blocks']} · decode_every={policy['decode_every']} · "
            f"offload={policy['offload_layers']} · ffn_chunk={policy['ffn_chunk_tokens']} · "
            f"pin_mem={policy['pin_memory']}"
        )

        record = {
            "input": str(Path(args.input).expanduser().resolve()),
            "output": str(output),
            "png_dir": str(Path(args.png_dir).expanduser().resolve()) if args.png_dir else None,
            "png_bit_depth": 8 if args.png_dir else None,
            "status": "running",
            "mode": args.mode,
            "decoder": config.decoder.kind,
            "resolution_mode": args.resolution_mode,
            "fast_math": bool(args.fast),
            "degrid": degrid_processor is not None,
            "degrid_mode": args.degrid_mode if degrid_processor is not None else None,
            "degrid_strength": args.degrid_strength if degrid_processor is not None else 0.0,
            "degrid_dtype": args.degrid_dtype if degrid_processor is not None else None,
            "degrid_tile_size": args.degrid_tile_size if degrid_processor is not None else None,
            "phase_degrid": phase_degrid_processor is not None,
            "phase_degrid_strength": args.phase_degrid_strength if phase_degrid_processor is not None else 0.0,
            "scale": args.scale,
            "temporal_compression": args.temporal_compression,
            "temporal_merge": args.temporal_merge,
            "color_correction": args.color_correction,
            "video_preset": args.video_preset,
            "attention_kernel": config.attn_kernel,
            "input_width": src_w,
            "input_height": src_h,
            "input_frames": src_frames,
            "input_fps": src_fps,
            "output_width": target_w,
            "output_height": target_h,
            "model_width": model_w,
            "model_height": model_h,
            "crop_box": list(crop_box) if crop_box is not None else None,
            **policy,
            "model_load_seconds": model_load_seconds,
            "started_at": datetime.now().astimezone().isoformat(),
        }

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        trace = None
        if args.profile_stages:
            from inference.performance_trace import PerformanceTrace
            trace = PerformanceTrace(pipeline, device)
            trace.start()
        start_infer = time.perf_counter()
        memory = None
        try:
            print_stage("Running inference...")
            with MemorySampler() as memory:
                result = pipeline.infer(
                    InferenceRequest(
                        input_path=args.input,
                        output_path=output,
                        height=model_h,
                        width=model_w,
                        max_frames=args.max_frames,
                        resolution_mode=args.resolution_mode,
                        crop_box=crop_box,
                    ),
                    progress=lambda message: print_stage(
                        f"{message} (elapsed {time.perf_counter() - start_infer:.2f}s)",
                        done=True,
                    ),
                    video_preset=args.video_preset,
                    png_dir=args.png_dir,
                    frame_postprocessor=postprocessor,
                )
                torch.cuda.synchronize(device)
                infer_seconds = time.perf_counter() - start_infer
                record["output_frames"] = result.frames
                record["inference_total_seconds"] = infer_seconds
                record["status"] = "success"
                if trace is not None:
                    record["runtime_metadata"] = result.metadata
                print_stage(f"Inference complete ({infer_seconds:.2f}s)", done=True)
                print_stage(f"Saved to {result.output_path}", done=True)
        except KeyboardInterrupt:
            record["status"] = "interrupted"
            raise
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = repr(exc)
            traceback.print_exc()
            raise
        finally:
            peak_alloc = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            record["peak_gpu_allocated_bytes"] = peak_alloc
            record["peak_gpu_reserved_bytes"] = peak_reserved
            if memory is not None:
                record["peak_process_working_set_bytes_sampled"] = memory.peak
                if memory.error is not None:
                    record["ram_sampling_error"] = memory.error
            record["finished_at"] = datetime.now().astimezone().isoformat()
            if phase_degrid_processor is not None:
                record["phase_degrid_frames"] = phase_degrid_processor.frames_processed
                record["phase_degrid_seconds"] = phase_degrid_processor.processing_seconds
            if trace is not None:
                try:
                    record["performance_trace"] = trace.finish()
                except Exception:
                    record["profile_error"] = traceback.format_exc()
                    print(record["profile_error"], file=sys.stderr)
            ram_gb = (
                f"{record['peak_process_working_set_bytes_sampled'] / 1024**3:.2f} GB"
                if record.get("peak_process_working_set_bytes_sampled")
                else "N/A"
            )
            print_stage(
                f"Metrics: elapsed={record.get('inference_total_seconds', time.perf_counter() - start_infer):.2f}s · "
                f"GPU={peak_alloc / 1024**3:.2f} GB alloc / {peak_reserved / 1024**3:.2f} GB reserved · "
                f"RAM={ram_gb}",
                done=True,
            )
            if stats_path is not None:
                _write_stats(stats_path, record)
    finally:
        if logfile is not None:
            sys.stdout = old_out
            sys.stderr = old_err
            logfile.close()


if __name__ == "__main__":
    main()
