"""Run this process at low priority, so the apps a person is using always come first.

Every operating system decides which program gets the processor next. Lowering Watch's priority tells it:
"when anything else wants the processor or the disk, serve that first; give Watch what is left over."
Watch then keeps working on a busy computer, only more slowly, instead of stopping, and the person's apps
don't slow down because of it. It doesn't make Watch use less in total; it changes who waits.

- macOS: the background band (what the system uses for Time Machine and Spotlight). It runs on the
  efficiency cores and its disk reads wait behind everyone else's.
- Linux: niceness 19 and the idle scheduling class, so it runs only when the processor would otherwise idle.
- Windows: below-normal priority.

The change covers this process and the helpers it starts (ffmpeg, for one). It never touches other
programs and needs no administrator rights. A process can't always undo it, so it's applied only at the
start of a Watch run, never inside a long-lived process like the server.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional

PRIORITIES = ("low", "normal")

_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


@dataclass(frozen=True)
class PriorityResult:
    requested: str
    lowered: bool
    how: str  # Plain words for a status line.


def _lower_macos() -> str:
    which = getattr(os, "PRIO_DARWIN_PROCESS", None)
    background = getattr(os, "PRIO_DARWIN_BG", None)
    if which is None or background is None:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        return "low priority (niceness 19)"
    os.setpriority(which, 0, background)
    return "low priority (macOS background)"


def _lower_linux() -> str:
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    idle = getattr(os, "SCHED_IDLE", None)
    if idle is not None:
        try:
            os.sched_setscheduler(0, idle, os.sched_param(0))
            return "low priority (niceness 19, idle class)"
        except (OSError, AttributeError):
            pass
    return "low priority (niceness 19)"


def _lower_windows() -> str:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS):
        raise OSError(ctypes.get_last_error(), "SetPriorityClass failed")
    return "low priority (Windows below normal)"


def _default_lowerer(platform: str) -> Callable[[], str]:
    if platform == "darwin":
        return _lower_macos
    if platform.startswith("win"):
        return _lower_windows
    return _lower_linux


def apply_priority(
    requested: str, *, platform: Optional[str] = None, lowerer: Optional[Callable[[], str]] = None,
) -> PriorityResult:
    """Lower this process's priority when `requested` is "low". Never raises: a failure is reported."""
    if requested not in PRIORITIES:
        raise ValueError(f"priority must be one of: {', '.join(PRIORITIES)}")
    if requested == "normal":
        return PriorityResult(requested, False, "normal priority")
    lower = lowerer or _default_lowerer(platform or sys.platform)
    try:
        return PriorityResult(requested, True, lower())
    except (OSError, AttributeError, ValueError) as exc:
        return PriorityResult(requested, False, f"normal priority (couldn't lower it: {exc})")
