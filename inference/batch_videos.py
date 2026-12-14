from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

import gc
import json
import msvcrt
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import torch
from inference import InferenceRequest, build_inference_pipeline
from inference.adaptive import apply_adaptive_memory_policy
from inference.loading import ModelPaths
from inference.metrics import MemorySampler, Tee
from inference.presets import model_paths_for_mode, stream_config_for_mode

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(os.environ.get('FLASHVSR_INPUT_DIR', '/path/to/input_video'))
OUTPUT = ROOT / 'outputs'
EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm'}


def dimensions(path, scale=2):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video: {path}')
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
        if w <= 0 or h <= 0:
            raise ValueError(f'Invalid dimensions: {w}x{h}')
        # Nearest valid 128-pixel dimensions to scale times each source dimension.
        return w, h, max(128, ((scale*w + 64)//128)*128), max(128, ((scale*h + 64)//128)*128), frames, fps
    finally:
        cap.release()


def can_retry(stats: Path, source: Path, output: Path) -> bool:
    if output.exists() or not stats.is_file():
        return False
    try:
        previous = json.loads(stats.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(previous, dict) and (
        previous.get('status') == 'failed'
        and previous.get('input') == str(source)
        and previous.get('output') == str(output)
    )


def main():
    target_stems = {'we2_01', 'we2_02', 'we3_s027d_c1122_cmp_v0006', 'test-1080-3s'}
    videos = sorted((p for p in INPUT.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS and p.stem.lower() in target_stems), key=lambda p: p.name.lower())
    stems = [p.stem.casefold() for p in videos]
    if len(stems) != len(set(stems)):
        raise RuntimeError('Input files have duplicate stems; output folders would collide.')
    if not videos:
        print('No matching videos found.')
        return 1
    device = torch.device('cuda:0')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(0.993, device)
    mode = 'base'
    scale = 2
    temporal_compression = 1
    temporal_merge = 'gaussian'
    color_correction = True
    video_preset = 'slow'
    run_tag = (
        f'{mode}_tc{temporal_compression}'
        + (f'_{temporal_merge}' if temporal_merge != 'gaussian' else '')
        + ('_cf' if color_correction else '')
    )
    config = stream_config_for_mode(
        mode,
        device=str(device),
        decode_every=16,
        offload_original_cache=True,
        temporal_compression=temporal_compression,
        temporal_merge=temporal_merge,
        color_correction=color_correction,
    )
    paths = model_paths_for_mode(ROOT, mode)
    if mode == 'v1' and not Path(paths.dit).is_file():
        v1_dir = ROOT / 'ckpts' / 'v1'
        v1_tc = v1_dir / 'TCDecoder.ckpt'
        paths = ModelPaths(
            dit=str(v1_dir / 'diffusion_pytorch_model_streaming_dmd.safetensors'),
            lq_projection=str(v1_dir / 'LQ_proj_in.ckpt'),
            context=paths.context,
            tiny_decoder=str(v1_tc if v1_tc.is_file() else paths.tiny_decoder),
        )
    print(f'Found {len(videos)} videos. Loading model once; mode={mode}; scale=x{scale}; tc={temporal_compression}; cf={color_correction}; preset={video_preset}; attention={config.attn_kernel}', flush=True)
    started = time.perf_counter()
    pipeline = build_inference_pipeline(config, paths)
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started
    print(f'Model loaded in {load_seconds:.2f} s.', flush=True)
    failures = 0
    for index, source in enumerate(videos, 1):
        folder = OUTPUT / run_tag / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f'{source.stem}_{run_tag}.mp4'
        png_dir = folder / 'png'
        log = folder / 'run.log'
        stats = folder / 'stats.json'
        w, h, outw, outh, frames, fps = dimensions(source, scale=scale)
        png_complete = png_dir.is_dir() and sum(1 for _ in png_dir.glob('*.png')) == frames
        if output.is_file() and png_complete:
            print(f'[{index}/{len(videos)}] Skipping {source.name}: mp4 and {frames} png frames already exist.', flush=True)
            continue
        retry = can_retry(stats, source, output)
        if not retry:
            for stale in (output, log, stats):
                stale.unlink(missing_ok=True)
        record = {'input': str(source), 'output': str(output), 'png_dir': str(png_dir), 'png_bit_depth': 8,
                  'status': 'running',
                  'mode': mode, 'scale': scale,
                  'temporal_compression': temporal_compression,
                  'temporal_merge': temporal_merge,
                  'color_correction': color_correction,
                  'video_preset': video_preset,
                  'attention_kernel': config.attn_kernel,
                  'shared_model_load_seconds': load_seconds,
                  'model_load_note': 'Model loaded once for the batch; excluded from per-video total.',
                  'measurement_notes': {'gpu': 'PyTorch peak allocated and reserved bytes, includes resident model; excludes allocations outside PyTorch.',
                      'ram': 'Peak sampled Windows process working set, 0.1 second interval; includes model and excludes child processes.',
                      'timing': 'Wall-clock seconds, synchronized at progress milestones; inference total includes preprocessing, inference, decoding, encoding and audio muxing.'},
                  'started_at': datetime.now().astimezone().isoformat()}
        stages = {}
        try:
            logfile = log.open('a' if retry else 'x', encoding='utf-8', buffering=1)
        except FileExistsError:
            print(f'[{index}/{len(videos)}] Skipping {source.name}: run.log already exists.', flush=True)
            continue
        with logfile:
            if retry:
                logfile.seek(0)
                try:
                    msvcrt.locking(logfile.fileno(), msvcrt.LK_NBLCK, 1)
                except PermissionError:
                    print(f'[{index}/{len(videos)}] Skipping {source.name}: another process holds run.log.', flush=True)
                    continue
                if not can_retry(stats, source, output):
                    print(f'[{index}/{len(videos)}] Skipping {source.name}: previous status has changed.', flush=True)
                    continue
                logfile.seek(0, 2)
            oldout, olderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(oldout, logfile), Tee(olderr, logfile)
            t0 = time.perf_counter()
            last = t0
            memory = None
            gpu_reset = False
            try:
                if retry:
                    print(f'\n--- Retrying failed run at {record["started_at"]} ---')
                print(f'[{index}/{len(videos)}] {source}')
                w, h, outw, outh, frames, fps = dimensions(source, scale=scale)
                policy = apply_adaptive_memory_policy(config, height=outh, width=outw)
                record.update({'input_width': w, 'input_height': h, 'input_frames': frames, 'input_fps': fps,
                               'output_width': outw, 'output_height': outh, **policy})
                print(
                    f'Dimensions: {w}x{h} -> {outw}x{outh} | '
                    f'blocks={policy["spatial_blocks"]} decode_every={policy["decode_every"]} '
                    f'offload={policy["offload_layers"]} ffn_chunk={policy["ffn_chunk_tokens"]} '
                    f'pin_mem={policy["pin_memory"]}'
                )
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                gpu_reset = True
                start_infer = time.perf_counter()
                last = start_infer
                def progress(message):
                    nonlocal last
                    keys = {'Input preprocessing complete': 'preprocessing',
                            'Iterative input ready': 'preprocessing',
                            'DiT stream inference complete': 'dit_inference_including_runner_setup',
                            'TinyDecoder complete': 'tiny_decoder_and_runner_cleanup',
                            'Video saved': 'postprocess_and_video_encode'}
                    if message in keys:
                        torch.cuda.synchronize(device)
                    now = time.perf_counter()
                    print(f'{message} (elapsed {now-start_infer:.2f}s)')
                    if message in keys:
                        stages[keys[message]] = now - last
                        last = now
                with MemorySampler() as memory:
                    result = pipeline.infer(
                        InferenceRequest(input_path=str(source), output_path=str(output), height=outh, width=outw),
                        progress=progress,
                        video_preset=video_preset,
                        png_dir=png_dir,
                    )
                    torch.cuda.synchronize(device)
                    finished = time.perf_counter()
                    stages['audio_mux_and_finalization'] = finished - last
                    record['inference_total_seconds'] = finished - start_infer
                    record['output_frames'] = result.frames
                    del result
                record['status'] = 'success'
                print(f'Finished in {record["inference_total_seconds"]:.2f}s: {output}')
            except Exception as exc:
                failures += 1
                record['status'] = 'failed'
                record['error'] = repr(exc)
                traceback.print_exc()
            finally:
                if memory is not None:
                    record['peak_process_working_set_bytes_sampled'] = memory.peak
                    if memory.error is not None:
                        record['ram_sampling_error'] = memory.error
                        print(f'Warning: RAM sampling was incomplete: {memory.error}', file=sys.stderr)
                if gpu_reset:
                    record['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
                    record['peak_gpu_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
                record['stage_seconds'] = stages
                record['video_task_total_seconds'] = time.perf_counter() - t0
                record['finished_at'] = datetime.now().astimezone().isoformat()
                try:
                    temporary_stats = stats.with_suffix('.json.tmp')
                    temporary_stats.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
                    temporary_stats.replace(stats)
                finally:
                    sys.stdout, sys.stderr = oldout, olderr
                gc.collect()
                torch.cuda.empty_cache()
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())

