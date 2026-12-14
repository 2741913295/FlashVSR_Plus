from __future__ import annotations

from collections.abc import Iterator
from queue import Empty, Queue
from threading import Event, Semaphore, Thread

import torch

from .padding import target_frame_count


class LazyVideoWindow:
    """Bounded CPU window storing unique source frames and an expansion index map."""

    def __init__(self, unique_frames: torch.Tensor, indices: list[int]):
        self.unique_frames = unique_frames
        self.indices = list(indices)

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        b, c, _, h, w = self.unique_frames.shape
        return (b, c, len(self.indices), h, w)

    @property
    def ndim(self) -> int:
        return 5

    @property
    def dtype(self) -> torch.dtype:
        return self.unique_frames.dtype

    @property
    def device(self) -> torch.device:
        return self.unique_frames.device

    def to_device(
        self, start: int, stop: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        sub = self.indices[start:stop]
        if not sub:
            return self.unique_frames[:, :, :0].to(device=device, dtype=dtype)
        lo = min(sub)
        hi = max(sub)
        if lo == hi:
            single = self.unique_frames[:, :, lo : lo + 1].to(device=device, dtype=dtype)
            return single if len(sub) == 1 else single.repeat(1, 1, len(sub), 1, 1)
        gpu_u = self.unique_frames[:, :, lo : hi + 1].to(device=device, dtype=dtype)
        rel = torch.tensor([idx - lo for idx in sub], device=device, dtype=torch.long)
        return torch.index_select(gpu_u, 2, rel)

    def select_first_per_group(
        self, raw_frames: int, factor: int, first: bool
    ) -> torch.Tensor:
        if first:
            positions = [0] + [1 + g * factor for g in range((raw_frames - 1) // factor)]
        else:
            positions = [g * factor for g in range(raw_frames // factor)]
        chosen = [self.indices[p] for p in positions]
        if not chosen:
            return self.unique_frames[:, :, :0]
        if chosen == list(range(chosen[0], chosen[-1] + 1)):
            return self.unique_frames[:, :, chosen[0] : chosen[-1] + 1].contiguous()
        rel = torch.tensor(chosen, dtype=torch.long)
        return torch.index_select(self.unique_frames, 2, rel).contiguous()

    def materialize(self) -> torch.Tensor:
        if not self.indices:
            return self.unique_frames[:, :, :0]
        rel = torch.tensor(self.indices, dtype=torch.long)
        return torch.index_select(self.unique_frames, 2, rel)


def prefetch_chunks(source):
    queue = Queue(maxsize=1)
    room = Semaphore(1)
    stop = Event()

    def produce():
        try:
            while room.acquire():
                if stop.is_set():
                    return
                try:
                    queue.put((True, next(source)))
                except BaseException as exc:
                    queue.put((False, exc))
                    return
        finally:
            close = getattr(source, "close", None)
            if close:
                close()

    thread = Thread(target=produce, name="lq-prefetch")
    thread.start()
    try:
        while True:
            try:
                ok, value = queue.get(timeout=0.1)
            except Empty:
                if not thread.is_alive() and queue.empty():
                    raise RuntimeError("Input producer exited without a result")
                continue
            room.release()
            if ok:
                yield value
            elif isinstance(value, StopIteration):
                return
            else:
                raise value
    finally:
        stop.set()
        room.release()
        thread.join()


class TemporalVideoStream:
    """Expand a source timeline on demand and release consumed LQ frames.

    Only EOF introduces temporal padding. Frame indices refer to the expanded
    model timeline, including its unique first frame.
    """

    def __init__(self, chunks: Iterator[torch.Tensor], compression: int, model_compression: int = 4):
        if compression not in (1, 2, 4) or model_compression % compression:
            raise ValueError("invalid temporal compression")
        self.chunks = prefetch_chunks(iter(chunks))
        self.compression = compression
        self.repeat_factor = model_compression // compression
        self.source_frames = 0
        self.effective_frames = 0
        self.expanded_frames = 0
        self.eof = False
        self.buffer = None
        self.offset = 0
        self.source_offset = 0
        self.last_frame = None
        self.max_buffer_frames = 0

    def _append_source(self, value: torch.Tensor) -> None:
        if not value.shape[2]:
            return
        self.buffer = value.clone() if self.buffer is None else torch.cat((self.buffer, value), dim=2)
        self.max_buffer_frames = max(self.max_buffer_frames, self.buffer.shape[2])

    def ensure(self, stop: int) -> bool:
        while self.expanded_frames < stop and not self.eof:
            try:
                value = next(self.chunks)
            except StopIteration:
                self.eof = True
                if not self.source_frames:
                    raise ValueError("No frames decoded from input video")
                self.effective_frames = target_frame_count(self.source_frames, self.compression)
                missing = (self.effective_frames - self.source_frames) * self.repeat_factor
                self.expanded_frames += missing
                break
            if value.ndim != 5 or value.shape[:2] != (1, 3) or not value.shape[2]:
                raise ValueError("Input chunks must be nonempty [1,3,F,H,W] tensors")
            if self.last_frame is not None and value.shape[-2:] != self.last_frame.shape[-2:]:
                raise ValueError("Input chunk dimensions changed")
            first = self.source_frames == 0
            chunk_src = value.shape[2]
            self.source_frames += chunk_src
            self.last_frame = value[:, :, -1:].clone()
            self._append_source(value)
            self.expanded_frames += (
                1 + (chunk_src - 1) * self.repeat_factor if first else chunk_src * self.repeat_factor
            )
        return self.expanded_frames >= stop

    def window(self, start: int, stop: int) -> torch.Tensor:
        self.ensure(stop)
        if start < self.offset or stop <= start:
            raise ValueError("Requested frames have already been released or window is empty")
        avail_stop = min(stop, self.expanded_frames)
        mapped = [
            0 if t == 0 else 1 + (t - 1) // self.repeat_factor
            for t in range(start, avail_stop)
        ]
        real_indices = [s for s in mapped if s < self.source_frames]
        if real_indices:
            if self.repeat_factor == 1:
                value = self.buffer[
                    :,
                    :,
                    real_indices[0] - self.source_offset : real_indices[-1] - self.source_offset + 1,
                ]
            else:
                rel = torch.tensor(
                    [s - self.source_offset for s in real_indices], dtype=torch.long
                )
                value = torch.index_select(self.buffer, 2, rel)
        else:
            value = self.last_frame[:, :, :0]
        tail_count = (stop - start) - value.shape[2]
        if tail_count > 0:
            tail = self.last_frame.repeat(1, 1, tail_count, 1, 1)
            value = torch.cat((value, tail), dim=2) if value.shape[2] > 0 else tail
        return value

    def lazy_window(self, start: int, stop: int) -> LazyVideoWindow:
        self.ensure(stop)
        if start < self.offset or stop <= start:
            raise ValueError("Requested frames have already been released or window is empty")
        avail_stop = min(stop, self.expanded_frames)
        mapped = [
            0 if t == 0 else 1 + (t - 1) // self.repeat_factor
            for t in range(start, avail_stop)
        ]
        real_indices = [s for s in mapped if s < self.source_frames]
        tail_count = (stop - start) - len(real_indices)
        if real_indices:
            lo = real_indices[0] - self.source_offset
            hi = real_indices[-1] - self.source_offset + 1
            unique = self.buffer[:, :, lo:hi].clone()
            indices = [s - self.source_offset - lo for s in real_indices]
        else:
            unique = self.last_frame[:, :, :0].clone()
            indices = []
        if tail_count > 0:
            if unique.shape[2] == 0:
                unique = self.last_frame.clone()
                tail_idx = 0
            else:
                tail_idx = unique.shape[2] - 1
            indices.extend([tail_idx] * tail_count)
        return LazyVideoWindow(unique, indices)

    def release_before(self, frame: int) -> None:
        frame = min(frame, self.expanded_frames)
        if frame > self.offset:
            self.offset = frame
            min_src = 0 if self.offset == 0 else 1 + (self.offset - 1) // self.repeat_factor
            if self.buffer is not None and min_src > self.source_offset:
                drop = min(min_src - self.source_offset, self.buffer.shape[2])
                self.buffer = None if drop >= self.buffer.shape[2] else self.buffer[:, :, drop:].clone()
                self.source_offset += drop

    def projection_chunks(self, chunk_latents: int, model_compression: int, *, lazy: bool = False):
        index = 0
        stride = chunk_latents * model_compression
        while self.ensure(1 + index * stride):
            start = 0 if index == 0 else 1 + index * stride
            stop = 1 + (index + 1) * stride
            value = self.lazy_window(start, stop) if lazy else self.window(start, stop)
            last = self.eof and self.expanded_frames < stop
            yield index, value, start, last
            index += 1

    def close(self) -> None:
        close = getattr(self.chunks, "close", None)
        if close is not None:
            close()
        self.buffer = None
        self.last_frame = None
