"""Sample recent CPU occupancy (macOS mach ticks, Windows GetSystemTimes, Linux /proc/stat)."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

_HOST_CPU_LOAD_INFO = 3  # <mach/host_info.h>: CPU tick counters in user/system/idle/nice order.
_IDLE = 2
_COUNTER_MASK = (1 << 32) - 1
_SAMPLE_INTERVAL = 0.5
_MAX_SAMPLE_AGE = 5.0  # Allow a 3 s CPU retry to use its elapsed window, but discard older baselines.
_Ticks = tuple[int, int, int, int]


@lru_cache(maxsize=1)
def _mach_cpu_api() -> tuple[ctypes.CDLL, int] | None:
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL(None)
        port, integer = ctypes.c_uint32, ctypes.c_int32
        lib.mach_host_self.argtypes = []
        lib.mach_host_self.restype = port
        lib.host_statistics.argtypes = [port, integer, ctypes.POINTER(integer), ctypes.POINTER(port)]
        lib.host_statistics.restype = integer
        lib.mach_port_deallocate.argtypes = [port, port]
        lib.mach_port_deallocate.restype = integer
        return lib, port.in_dll(lib, "mach_task_self_").value
    except (AttributeError, OSError, ValueError):
        return None


class _FILETIME(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


@lru_cache(maxsize=1)
def _windows_system_times():
    if sys.platform != "win32":
        return None
    try:
        func = ctypes.WinDLL("kernel32").GetSystemTimes
        func.argtypes = [ctypes.POINTER(_FILETIME)] * 3
        func.restype = ctypes.c_int
        return func
    except (AttributeError, OSError):
        return None


def windows_ticks_from_filetimes(idle: int, kernel: int, user: int) -> _Ticks:
    """Map GetSystemTimes (100 ns units, kernel includes idle) onto mach's tick order.

    Milliseconds keep a 5 s window far below the sampler's 32-bit wrap check
    even on many-core machines.
    """
    to_ms = 10_000
    return (
        (user // to_ms) & _COUNTER_MASK,
        (max(0, kernel - idle) // to_ms) & _COUNTER_MASK,
        (idle // to_ms) & _COUNTER_MASK,
        0,
    )


def _read_windows_ticks() -> _Ticks | None:
    func = _windows_system_times()
    if func is None:
        return None
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    if not func(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    value = lambda ft: (ft.high << 32) | ft.low  # noqa: E731
    return windows_ticks_from_filetimes(value(idle), value(kernel), value(user))


def linux_ticks_from_proc_stat(line: str) -> _Ticks | None:
    """Map /proc/stat's aggregate ``cpu`` line (USER_HZ jiffies) onto mach's tick order.

    Fields: user nice system idle iowait irq softirq steal [guest guest_nice].
    Guest time is already counted in user and nice. iowait is idle time, and
    stolen time is CPU another tenant used, so it counts as busy like irq.
    """
    fields = line.split()
    if len(fields) < 5 or fields[0] != "cpu" or not all(f.isdigit() for f in fields[1:]):
        return None
    values = [int(f) for f in fields[1:]] + [0] * 8
    user, nice, system, idle, iowait, irq, softirq, steal = values[:8]
    return (
        user & _COUNTER_MASK,
        (system + irq + softirq + steal) & _COUNTER_MASK,
        (idle + iowait) & _COUNTER_MASK,
        nice & _COUNTER_MASK,
    )


def _read_linux_ticks() -> _Ticks | None:
    try:
        with open("/proc/stat", encoding="ascii") as stat_file:
            return linux_ticks_from_proc_stat(stat_file.readline())
    except (OSError, UnicodeDecodeError):
        return None


def _read_host_ticks() -> _Ticks | None:
    if sys.platform == "win32":
        return _read_windows_ticks()
    if sys.platform.startswith("linux"):
        return _read_linux_ticks()
    api = _mach_cpu_api()
    if api is None:
        return None
    lib, task = api
    ticks = (ctypes.c_uint32 * 4)()
    count = ctypes.c_uint32(len(ticks))
    host = lib.mach_host_self()
    if not host:
        return None
    try:
        result = lib.host_statistics(
            host, _HOST_CPU_LOAD_INFO, ctypes.cast(ticks, ctypes.POINTER(ctypes.c_int32)), ctypes.byref(count),
        )
        if result != 0 or count.value != len(ticks):
            return None
        return ticks[0], ticks[1], ticks[2], ticks[3]
    finally:
        lib.mach_port_deallocate(task, host)


@dataclass(frozen=True)
class _Sample:
    ticks: _Ticks
    at: float
    own_cpu: float
    cores: int


class CpuBusySampler:
    """One slice's short, demand-driven estimate of CPU capacity used by other work."""

    def __init__(
        self, *,
        read_ticks: Callable[[], _Ticks | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        process_clock: Callable[[], float] = time.process_time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._read_ticks = read_ticks if read_ticks is not None else _read_host_ticks
        self._clock = clock
        self._process_clock = process_clock
        self._sleep = sleep
        self._previous: _Sample | None = None
        self._fraction: float | None = None

    def _take_sample(self, cores: int) -> _Sample | None:
        ticks = self._read_ticks()
        if ticks is None:
            return None
        return _Sample(ticks, self._clock(), self._process_clock(), cores)

    def sample(self, cores: int, *, deadline: float | None = None) -> float | None:
        cores = max(1, cores)
        now = self._clock()
        if deadline is not None and now >= deadline:
            return None

        previous = self._previous
        if previous is not None and previous.cores == cores:
            age = now - previous.at
            if 0 <= age < _SAMPLE_INTERVAL:
                return self._fraction
            if not 0 <= age <= _MAX_SAMPLE_AGE:
                previous = None
        else:
            previous = None

        if previous is None:
            # Prime at startup or after a stale/reset baseline; don't block on every checkpoint.
            self._previous = self._fraction = None
            previous = self._take_sample(cores)
            if previous is None:
                return None
            delay = _SAMPLE_INTERVAL if deadline is None else min(_SAMPLE_INTERVAL, deadline - self._clock())
            if delay > 0:
                self._sleep(delay)
            if deadline is not None and self._clock() >= deadline:
                return None

        current = self._take_sample(cores)
        self._previous, self._fraction = current, None
        if current is None:
            return None
        # Cumulative 32-bit ticks wrap, but a large modular jump in a few seconds indicates a reset.
        deltas = tuple((after - before) & _COUNTER_MASK for before, after in zip(previous.ticks, current.ticks))
        if any(delta > _COUNTER_MASK // 2 for delta in deltas):
            return None
        elapsed = current.at - previous.at
        total = sum(deltas)
        if elapsed <= 0 or total == 0:
            return None
        busy = (total - deltas[_IDLE]) / total
        own_share = max(0.0, current.own_cpu - previous.own_cpu) / (elapsed * cores)
        self._fraction = max(0.0, busy - own_share)
        return self._fraction
