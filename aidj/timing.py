"""Stage timers and process memory for a measured render. Idle unless a run starts one."""

from __future__ import annotations

import ctypes
import time
from collections.abc import Iterator
from contextlib import contextmanager

STAGES = (
    "decode_or_cache",
    "time_stretch",
    "filters_and_effects",
    "mixing",
    "writing",
)


class Meter:
    """Accumulated stage time, per-play cost, and the process working set."""

    def __init__(self) -> None:
        """Start every stage at zero."""
        self.stages: dict[str, float] = {name: 0.0 for name in STAGES}
        self.plays: list[dict[str, float | str]] = []
        self.peak_bytes = 0
        self.final_bytes = 0

    def add(self, stage: str, seconds: float) -> None:
        """Add ``seconds`` to one stage."""
        self.stages[stage] = self.stages.get(stage, 0.0) + seconds

    def sample_memory(self) -> int:
        """Read the working set and keep the larger of this sample and the OS peak."""
        working, peak = working_set()
        self.final_bytes = working
        self.peak_bytes = max(self.peak_bytes, peak, working)
        return working


_current: Meter | None = None


def current() -> Meter | None:
    """The meter a measured run turned on, or None."""
    return _current


@contextmanager
def recording() -> Iterator[Meter]:
    """Collect stage time until the block ends."""
    global _current
    meter = Meter()
    previous = _current
    _current = meter
    try:
        yield meter
    finally:
        _current = previous


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Add the block's duration to ``name`` when a meter is active."""
    meter = _current
    started = time.perf_counter()
    try:
        yield
    finally:
        if meter is not None:
            meter.add(name, time.perf_counter() - started)


def working_set() -> tuple[int, int]:
    """Current and peak working set in bytes. Both are zero when the OS call fails."""
    counters = _MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = _kernel32.GetCurrentProcess()
    ok = _kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return 0, 0
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def process_cpu_seconds() -> float:
    """Kernel plus user time for this process, in seconds."""
    creation, exit_time, kernel, user = (_FILETIME(), _FILETIME(), _FILETIME(), _FILETIME())
    handle = _kernel32.GetCurrentProcess()
    ok = _kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel),
        ctypes.byref(user),
    )
    if not ok:
        return 0.0
    return _filetime_seconds(kernel) + _filetime_seconds(user)


class _MEMORY_COUNTERS(ctypes.Structure):
    """Windows process memory counters. Sizes follow the pointer width."""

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


class _FILETIME(ctypes.Structure):
    """A Windows time value in 100-nanosecond units."""

    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


def _filetime_seconds(value: _FILETIME) -> float:
    """Convert one FILETIME to seconds."""
    ticks = (int(value.high) << 32) | int(value.low)
    return ticks / 10_000_000.0


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.GetCurrentProcess.restype = ctypes.c_void_p
_kernel32.GetProcessTimes.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(_FILETIME),
    ctypes.POINTER(_FILETIME),
    ctypes.POINTER(_FILETIME),
    ctypes.POINTER(_FILETIME),
]
_kernel32.GetProcessTimes.restype = ctypes.c_int
_kernel32.K32GetProcessMemoryInfo.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(_MEMORY_COUNTERS),
    ctypes.c_ulong,
]
_kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
