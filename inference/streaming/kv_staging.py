"""Bounded, single-video pageable KV transport on the Windows CUDA runtime."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path

import torch


def cuda_runtime():
    dll = next((Path(torch.__file__).parent / "lib").glob("cudart64_*.dll"))
    runtime = ctypes.WinDLL(str(dll))
    runtime.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    runtime.cudaFreeHost.argtypes = [ctypes.c_void_p]
    return runtime


class PinnedSlot:
    """One exact-size allocation outside PyTorch's power-of-two pinned caching allocator."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.ptr = ctypes.c_void_p()
        self.size = 0
        self.peak = 0

    def views(self, pair):
        a, b = pair
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError("Expected matching K/V tensors")
        size = 2 * a.numel() * a.element_size()
        self.reserve(size)
        storage = (ctypes.c_ubyte * size).from_address(self.ptr.value)
        value = torch.frombuffer(storage, dtype=a.dtype).view(2, *a.shape)
        return value.unbind()

    def reserve(self, size):
        if size and size != self.size:
            self.close()
            err = self.runtime.cudaHostAlloc(ctypes.byref(self.ptr), size, 0)
            if err:
                raise RuntimeError(f"cudaHostAlloc({size}) returned {err}")
            self.size = size
            self.peak = max(self.peak, size)

    def close(self):
        if self.size:
            err = self.runtime.cudaFreeHost(self.ptr)
            if err:
                raise RuntimeError(f"cudaFreeHost returned {err}")
            self.ptr = ctypes.c_void_p()
            self.size = 0


class KVStaging:
    def __init__(self, device):
        self.device = torch.device(device)
        runtime = cuda_runtime()
        self.read_slot = PinnedSlot(runtime)
        self.write_slot = PinnedSlot(runtime)
        self.upload = torch.cuda.Stream(device=self.device)
        self.download = torch.cuda.Stream(device=self.device)
        self.reader = ThreadPoolExecutor(1, thread_name_prefix="kv-prefetch")
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="kv-writeback")
        self.pending_read = self.pending_write = self.upload_done = None
        self.download_done = None
        self.device_pairs = [None, None]
        self.consumed = [None, None]
        self.turn = 0
        self.reuses = 0
        self.weight_mirror = None

    def _transfer_weight(self, src, dst, slot, stream):
        if not slot.size or not src.is_contiguous() or not dst.is_contiguous():
            return dst.copy_(src)
        host_bytes = (ctypes.c_ubyte * slot.size).from_address(slot.ptr.value)
        pinned = torch.frombuffer(host_bytes, dtype=torch.uint8)
        source, target = (v.reshape(-1).view(torch.uint8) for v in (src, dst))
        for start in range(0, source.numel(), slot.size):
            part = source[start:start + slot.size]
            out = target[start:start + slot.size]
            stage = pinned[:part.numel()]
            if src.is_cuda:
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    stage.copy_(part, non_blocking=True)
                    event = stream.record_event()
                event.synchronize()
                out.copy_(stage)
            else:
                stage.copy_(part)
                with torch.cuda.stream(stream):
                    out.copy_(stage, non_blocking=True)
                    event = stream.record_event()
                event.synchronize()
        return dst

    @staticmethod
    def _contiguous_view(tensor: torch.Tensor) -> torch.Tensor | None:
        if tensor.is_contiguous():
            return tensor
        if tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
            view = tensor.permute(0, 2, 3, 1)
            if view.is_contiguous():
                return view
        return None

    def copy_to_cpu(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        if not src.is_cuda or not self.write_slot.size:
            return dst.copy_(src)
        src_view = self._contiguous_view(src)
        dst_view = self._contiguous_view(dst)
        if src_view is None or dst_view is None or src_view.shape != dst_view.shape:
            return dst.copy_(src)
        self._transfer_weight(src_view, dst_view, self.write_slot, self.download)
        return dst

    def copy_to_gpu(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        if src.is_cuda or not dst.is_cuda or not self.read_slot.size:
            return dst.copy_(src)
        src_view = self._contiguous_view(src)
        dst_view = self._contiguous_view(dst)
        if src_view is None or dst_view is None or src_view.shape != dst_view.shape:
            return dst.copy_(src)
        self._transfer_weight(src_view, dst_view, self.read_slot, self.upload)
        return dst

    def offload_weights(self, module):
        # The streaming denoiser is eval-only. Parameters and registered buffers
        # are immutable; runtime LQ caches are plain attributes handled separately.
        mirror = self.weight_mirror
        ready = []
        cursor = iter(mirror) if mirror is not None else None
        def move(value):
            if cursor is not None:
                return next(cursor)
            host = torch.empty_like(value, device="cpu")
            self._transfer_weight(value, host, self.write_slot, self.download)
            ready.append(host)
            return host
        module._apply(move)
        if mirror is None:
            self.weight_mirror = ready

    def restore_weights(self, module):
        module._apply(lambda host: self._transfer_weight(
            host, torch.empty_like(host, device=self.device), self.read_slot, self.upload
        ))

    @torch.inference_mode()
    def _upload(self, source, slot, consumed):
        with torch.cuda.device(self.device), torch.cuda.stream(self.upload):
            if self.upload_done is not None:
                self.upload_done.synchronize()  # Host may now overwrite the single pinned source.
            pinned = self.read_slot.views(source)
            for dst, src in zip(pinned, source):
                dst.copy_(src)
            if consumed is not None:
                self.upload.wait_event(consumed)
            pair = self.device_pairs[slot]
            if pair is None:
                pair = tuple(torch.empty_like(v, device=self.device) for v in pinned)
                self.device_pairs[slot] = pair
            for dst, src in zip(pair, pinned):
                dst.copy_(src, non_blocking=True)
            self.upload_done = self.upload.record_event()
            return pair, self.upload_done

    def prefetch(self, index, source):
        if self.pending_read is not None:
            raise RuntimeError("KV prefetch queue is full")
        slot = self.turn
        self.turn ^= 1
        self.pending_read = (index, slot, self.reader.submit(self._upload, source, slot, self.consumed[slot]))

    def take(self, index):
        key, slot, future = self.pending_read
        if key != index:
            raise RuntimeError("KV prefetch order mismatch")
        pair, ready = future.result()
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(ready)
        for tensor in pair:
            tensor.record_stream(compute)
        self.pending_read = None
        return pair, slot

    def release_read(self, slot):
        self.consumed[slot] = torch.cuda.current_stream(self.device).record_event()

    @staticmethod
    @torch.inference_mode()
    def _store(ready, pinned, host):
        ready.synchronize()
        for dst, src in zip(host, pinned):
            dst.copy_(src)

    def write(self, pair, previous):
        if self.pending_write is not None:
            self.pending_write.result()  # Both DMA and host copy must have finished.
        if previous is not None and all(
            old.device.type == "cpu" and old.shape == new.shape and old.dtype == new.dtype
            for old, new in zip(previous, pair)
        ):
            host = previous
            self.reuses += 1
        else:
            host = tuple(torch.empty_like(v, device="cpu", pin_memory=False) for v in pair)
        pinned = self.write_slot.views(pair)
        compute_done = torch.cuda.current_stream(self.device).record_event()
        with torch.cuda.stream(self.download):
            self.download.wait_event(compute_done)
            for dst, src in zip(pinned, pair):
                dst.copy_(src, non_blocking=True)
                src.record_stream(self.download)
            ready = self.download.record_event()
        self.download_done = ready
        self.pending_write = self.writer.submit(self._store, ready, pinned, host)
        return host

    def drain(self):
        try:
            if self.pending_read is not None:
                self.pending_read[2].result()
            if self.pending_write is not None:
                self.pending_write.result()
        finally:
            self.upload.synchronize()
            self.download.synchronize()
            for event in self.consumed:
                if event is not None:
                    event.synchronize()
            self.device_pairs = [None, None]
            self.consumed = [None, None]
            self.pending_read = self.pending_write = self.upload_done = None
            self.download_done = None

    def close(self):
        try:
            self.drain()
        finally:
            self.reader.shutdown(wait=True)
            self.writer.shutdown(wait=True)
            self.weight_mirror = None
            self.read_slot.close()
            self.write_slot.close()
