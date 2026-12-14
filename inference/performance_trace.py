"""Opt-in, single-inference measurements. All probes forward the original call once."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
from importlib import metadata
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import torch
from imageio.plugins.ffmpeg import FfmpegFormat

from inference import output, pipeline as pipeline_module
from inference.postprocessing import WaveletColorCorrector
from inference.preprocessing import TemporalVideoStream, input as input_module
from inference.runners import stream
from models import attention


class PerformanceTrace:
    def __init__(self, pipeline, device):
        self.pipeline = pipeline
        self.device = device
        self.hooks = ExitStack()
        self.local = threading.local()
        self.ids = count(1)
        self.spans = []
        self.events = []
        self.errors = set()
        self.host_file = None
        self.host_process = None
        self.segment = 0

    def allocator(self):
        keys = ('allocated_bytes.all.current', 'reserved_bytes.all.current',
                'inactive_split_bytes.all.current', 'num_alloc_retries', 'num_ooms',
                'num_device_alloc', 'num_device_free')
        try:
            stats = torch.cuda.memory_stats(self.device)
            return {key: stats[key] for key in keys if key in stats}
        except RuntimeError as exc:
            self.errors.add(f'allocator: {exc}')
            return {}

    def mark_stream(self):
        try:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            return event
        except RuntimeError as exc:
            self.errors.add(f'CUDA event: {exc}')
            return None

    def watch(self, owner, method, stage, *, gpu=False, memory=False, layer=None):
        original = getattr(owner, method)

        @wraps(original)
        def measure(*args, **kwargs):
            parent = getattr(self.local, 'span', None)
            if stage == 'microstep_empty_cache' and (not parent or parent['stage'] != 'tiny_chunk_loop'):
                return original(*args, **kwargs)
            if stage in ('sparse_layout', 'triton_attention') and (not parent or parent['stage'] != 'self_attention'):
                return original(*args, **kwargs)
            row = {'id': next(self.ids), 'parent': parent['id'] if parent else None,
                   'stage': stage, 'thread': threading.current_thread().name}
            if parent:
                row.update({k: parent[k] for k in ('chunk', 'layer', 'segment') if k in parent})
            if layer is not None:
                row['layer'] = layer
            if stage == 'dit':
                row['chunk'] = kwargs['state'].chunk_index + 1
            elif stage == 'tiny_segment':
                self.segment += 1
                row.update(segment=self.segment, latent_count=args[0].shape[2], first=kwargs['first'])
            elif stage == 'tiny_chunk_loop':
                row['steps_started'] = 0
            elif stage == 'decode_video':
                parent['steps_started'] += 1
                row.update(step=parent['steps_started'], latent_count=args[0].shape[1],
                           conditioning_frames=(kwargs['cond'].shape[2] if kwargs['cond'] is not None else None),
                           parallel=kwargs['parallel'])
                print(f"[profile] TinyDecoder segment {row['segment']}, step {row['step']}, "
                      f"{row['latent_count']} latent", flush=True)
            elif stage == 'microstep_empty_cache':
                row['step'] = parent['steps_started']
            elif stage == 'png_worker':
                row['frame_file'] = args[0].name
            self.local.span = row
            self.spans.append(row)
            if memory:
                row['allocator_before'] = self.allocator()
            row['start_s'] = time.perf_counter() - self.origin
            begin_event = self.mark_stream() if gpu else None
            try:
                return original(*args, **kwargs)
            except BaseException as exc:
                row['error_type'] = type(exc).__name__
                raise
            finally:
                if begin_event is not None:
                    end_event = self.mark_stream()
                    if end_event is not None:
                        self.events.append((row, begin_event, end_event))
                row['end_s'] = time.perf_counter() - self.origin
                row['wall_s'] = row['end_s'] - row['start_s']
                if memory:
                    row['allocator_after'] = self.allocator()
                self.local.span = parent

        self.hooks.enter_context(patch.object(owner, method, measure))

    def start(self):
        bundle = self.pipeline.bundle
        self.main_thread = threading.current_thread().name
        try:
            # Existing project telemetry reads cache shapes, devices and memory counters only.
            self.hooks.enter_context(patch.object(self.pipeline.config, 'profile_memory', True))
            self.watch(self.pipeline.runner, '_project_lq_chunk', 'lq_projection', gpu=True)
            self.watch(bundle.denoiser, 'forward_stream', 'dit', gpu=True, memory=True)
            blocks = bundle.denoiser.blocks
            self.detail_layers = sorted({0, len(blocks) // 2, len(blocks) - 1})
            for i, block in enumerate(blocks):
                self.watch(block, 'forward_stream', 'dit_layer', gpu=True, layer=i)
                if i in self.detail_layers:
                    self.watch(block.self_attn, 'forward_stream', 'self_attention', gpu=True)
                    self.watch(block.cross_attn, 'forward', 'cross_attention', gpu=True)
                    self.watch(block.ffn, 'forward', 'ffn_slab', gpu=True)
            self.watch(attention, 'build_stream_sparse_layout', 'sparse_layout', gpu=True)
            if attention.stream_block_sparse_attention is not None:
                self.watch(attention, 'stream_block_sparse_attention', 'triton_attention', gpu=True)
            self.watch(stream, '_offload_dit', 'dit_to_cpu', memory=True)
            self.watch(stream, '_restore_dit', 'dit_to_gpu', memory=True)
            self.watch(bundle.decoder, 'decode_stream_segment', 'tiny_segment', memory=True)
            self.watch(bundle.decoder, '_decode_chunks', 'tiny_chunk_loop', memory=True)
            self.watch(bundle.decoder.module, 'decode_video', 'decode_video', gpu=True, memory=True)
            self.watch(torch.cuda, 'empty_cache', 'microstep_empty_cache', memory=True)
            self.watch(stream, '_merge_segment_groups', 'temporal_merge')
            self.watch(WaveletColorCorrector, '__call__', 'color_correction')
            if hasattr(WaveletColorCorrector, 'merge_and_correct'):
                self.watch(WaveletColorCorrector, 'merge_and_correct', 'color_correction')
            for name in ('ensure', 'window', 'release_before'):
                self.watch(TemporalVideoStream, name, f'input_{name}')
            if hasattr(TemporalVideoStream, 'lazy_window'):
                self.watch(TemporalVideoStream, 'lazy_window', 'input_window')
            self.watch(input_module, '_frames_to_tensor', 'input_convert_resize')
            for name in ('append', 'close', 'verify'):
                self.watch(output.IncrementalVideoWriter, name, f'writer_{name}')
            if hasattr(output.IncrementalVideoWriter, 'append_uint8'):
                self.watch(output.IncrementalVideoWriter, 'append_uint8', 'writer_append')
            self.watch(output, 'tensor_to_uint8_frame', 'to_uint8')
            self.watch(output, '_write_png_frame', 'png_worker')
            self.watch(FfmpegFormat.Writer, '_append_data', 'ffmpeg_submit_frame')
            self.watch(pipeline_module, 'mux_source_audio', 'audio_mux')
            self.origin = time.perf_counter()
            self.epoch = time.time()
            self.start_host_sampler()
        except BaseException:
            self.hooks.close()
            raise

    def start_host_sampler(self):
        if os.name != 'nt':
            self.errors.add('Windows system counters unavailable on this OS')
            return
        props = torch.cuda.get_device_properties(self.device)
        uuid = getattr(props, 'uuid', None)
        target = 'GPU-' + str(uuid).removeprefix('GPU-') if uuid else str(self.device.index or 0)
        script = Path(__file__).with_name('profile_windows.ps1')
        try:
            self.host_file = tempfile.TemporaryFile()
            self.host_process = subprocess.Popen(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-File', str(script),
                 '-InferencePid', str(os.getpid()), '-Gpu', target],
                stdout=self.host_file, stderr=self.host_file, creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            self.errors.add(f'host sampler: {exc}')

    def finish_host_sampler(self, end_s):
        samples = []
        if self.host_process is not None:
            self.host_process.terminate()
            self.host_process.wait()
        if self.host_file is not None:
            with self.host_file as handle:
                handle.seek(0)
                for raw in handle:
                    try:
                        sample = json.loads(raw)
                        sample['start_s'] = sample.pop('unix_ms') / 1000 - self.epoch
                        sample['end_s'] = sample.pop('end_unix_ms') / 1000 - self.epoch
                    except (ValueError, KeyError, UnicodeError):
                        self.errors.add('host sampler incomplete line: ' + raw[:160].decode('utf-8', 'replace').strip())
                        continue
                    if 0 <= sample['start_s'] <= end_s:
                        samples.append(sample)
        if not any('dedicated_bytes' in s for s in samples):
            self.errors.add('no process WDDM readings; see sample errors or sampling interval')
        if not any('gpu_util_pct' in s for s in samples):
            self.errors.add('no nvidia-smi readings; see sample errors or sampling interval')
        return samples

    def finish(self):
        end_s = time.perf_counter() - self.origin
        self.hooks.close()
        samples = self.finish_host_sampler(end_s)
        for row, start, end in self.events:
            try:
                if end.query():
                    row['cuda_stream_s'] = start.elapsed_time(end) / 1000
                else:
                    self.errors.add('some CUDA events were still pending at finalization')
            except RuntimeError as exc:
                self.errors.add(f'CUDA elapsed: {exc}')
        self.events.clear()
        spans = sorted(self.spans, key=lambda row: row['id'])
        children = defaultdict(list)
        for row in spans:
            children[row['parent']].append(row)
        for dit in (s for s in spans if s['stage'] == 'dit'):
            layers = [s for s in children[dit['id']] if s['stage'] == 'dit_layer']
            for current, following in zip(layers, layers[1:]):
                current['host_gap_to_next_layer_s'] = following['start_s'] - current['end_s']
        summary = {}
        for row in spans:
            row['self_wall_s'] = max(0., row['wall_s'] - sum(c['wall_s'] for c in children[row['id']]))
            totals = summary.setdefault(row['stage'], dict(calls=0, wall_sum_s=0., self_wall_sum_s=0., wall_max_s=0.))
            totals['calls'] += 1
            totals['wall_sum_s'] += row['wall_s']
            totals['self_wall_sum_s'] += row['self_wall_s']
            totals['wall_max_s'] = max(totals['wall_max_s'], row['wall_s'])
            if 'cuda_stream_s' in row:
                totals['cuda_stream_sum_s'] = totals.get('cuda_stream_sum_s', 0.) + row['cuda_stream_s']
        microsteps = []
        for loop in (s for s in spans if s['stage'] == 'tiny_chunk_loop'):
            previous = loop['start_s']
            steps = {}
            for call in children[loop['id']]:
                if call['stage'] == 'decode_video':
                    step = {'segment': loop['segment'], 'attempt_span': loop['id'], 'step': call['step'],
                            'decode_span': call['id'], 'decode_host_s': call['wall_s'],
                            'decode_cuda_stream_s': call.get('cuda_stream_s')}
                    steps[call['step']] = (step, call)
                    microsteps.append(step)
                if call['stage'] == 'microstep_empty_cache' and call['step'] in steps:
                    step, decode = steps[call['step']]
                    step.update(start_s=previous, end_s=call['end_s'], total_s=call['end_s'] - previous,
                                prepare_inputs_s=decode['start_s'] - previous,
                                copy_to_cpu_and_release_s=call['start_s'] - decode['end_s'],
                                empty_cache_s=call['wall_s'])
                    previous = call['end_s']
        def sample_peaks(start, end):
            inside = [s for s in samples if start <= s['start_s'] and s['end_s'] <= end]
            peaks = {'samples_fully_inside': len(inside)}
            for key in ('dedicated_bytes', 'shared_bytes', 'rss_bytes', 'device_used_mib',
                        'gpu_util_pct', 'power_w', 'pages_input_per_sec'):
                values = [s[key] for s in inside if key in s]
                if values:
                    peaks['max_' + key] = max(values)
            return peaks

        for row in [s for s in spans if s['stage'] in ('dit', 'tiny_segment')] + microsteps:
            if 'start_s' in row and 'end_s' in row:
                row['sampled_system'] = sample_peaks(row['start_s'], row['end_s'])
        packages = {}
        for name in ('torch', 'triton-windows', 'triton', 'flash-attn'):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        state = getattr(self.pipeline.runner, '_last_state', None)
        return {
            'schema_version': 1, 'config': asdict(self.pipeline.config) | {'profile_memory': True},
            'environment': {'python': sys.executable, 'gpu': torch.cuda.get_device_name(self.device),
                            'cuda_build': torch.version.cuda, 'packages': packages,
                            'pytorch_cuda_alloc_conf': os.getenv('PYTORCH_CUDA_ALLOC_CONF'),
                            'attention_module': getattr(sys.modules.get('flashvsr_attn'), '__file__', None)},
            'measurement_notes': [
                'Times in seconds from probe start. Wall spans nest; self_wall_s excludes measured children on the same thread. Uncovered time includes setup, waits and uninstrumented work.',
                'CUDA events measure intervals on the executing stream including waits, not pure kernel time. Events are read after inference without introducing extra synchronization.',
                'Layers are zero-based, dit chunks are one-based. Built-in KV snapshots use zero-based chunk/layer. Cache sizes/locations are snapshots, not measured PCIe bandwidth.',
                'host_gap_to_next_layer_s includes KV writeback, next-layer preparation, host waits and probe overhead. FFmpeg submission includes pipe backpressure; writer_close includes final encoder/PNG drain.',
                '4K microsteps include preparation after the preceding cache cleanup and output copy/release up to the current cleanup. Intervals include Python overhead and waits. Smaller resolutions can omit per-step empty_cache.',
                'PNG workers overlap the main thread. WDDM dedicated/shared bytes and RSS refer to the Python process; GPU load/power, page-ins and disk rates are system/device-wide. Per-second samples can miss short spikes.',
            ],
            'detailed_attention_ffn_layers': self.detail_layers, 'summary': summary,
            'trace_window_s': end_s, 'sampled_system_peaks': sample_peaks(0, end_s),
            'main_thread_outside_probes_s': end_s - sum(s['wall_s'] for s in children[None]
                                                        if s['thread'] == self.main_thread),
            'timeline': spans, 'decoder_microsteps': microsteps,
            'dit_layer_cache': getattr(state, 'memory_trace', None), 'system_samples': samples,
            'warnings': sorted(self.errors),
        }
