from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes


if sys.platform == "win32":
    class _MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _get_current_process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    _get_current_process.argtypes = []
    _get_current_process.restype = wintypes.HANDLE
    _get_process_memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    _get_process_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_MemoryCounters),
        wintypes.DWORD,
    ]
    _get_process_memory_info.restype = wintypes.BOOL

    def working_set_bytes() -> int:
        counters = _MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not _get_process_memory_info(
            _get_current_process(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.WorkingSetSize
else:
    def working_set_bytes() -> int:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class MemorySampler:
    """Sample process working set size every 0.1s while inside a context."""

    def __enter__(self) -> MemorySampler:
        self.peak: int | None = None
        self.error: str | None = None
        self._sample()
        self.stop_event = threading.Event()

        def _poll() -> None:
            while not self.stop_event.wait(0.1):
                self._sample()

        self.thread = threading.Thread(target=_poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop_event.set()
        self.thread.join()
        self._sample()

    def _sample(self) -> None:
        try:
            value = working_set_bytes()
        except OSError as exc:
            self.error = str(exc)
        else:
            self.peak = max(self.peak or 0, value)


class Tee:
    """Duplicate writes to both console stream and log file."""

    def __init__(self, console, file):
        self.console = console
        self.file = file

    def write(self, s: str) -> int:
        self.console.write(s)
        self.file.write(s)
        self.flush()
        return len(s)

    def flush(self) -> None:
        self.console.flush()
        self.file.flush()

    def isatty(self) -> bool:
        return False
