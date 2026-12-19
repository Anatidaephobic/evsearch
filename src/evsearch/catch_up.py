"""Catch-up mode: extra Watch runs while a first index still has a backlog.

The regular schedule tops an index up twice a day for 10 minutes, which is right once everything is indexed
but would take days to build a first index of a whole home folder. While a backlog exists, a catch-up run
(`evsearch watch --catch-up`, started every hour by the schedule) does more, as the person chose:

- "overnight" (default): during the overnight hours (01:00 to 07:00 unless changed), run until the hours
  end at normal priority without pausing for busy CPU, and keep the computer awake while it runs.
- "idle": when nobody has touched the keyboard or mouse for 15 minutes, run for up to 55 minutes at low
  priority, and keep the computer awake while it runs.
- "off": no extra runs.

With no backlog a catch-up run ends at once, without loading a model. Battery, Low Power and heat holds
always apply. Nothing here wakes a sleeping computer: the schedule runs while it is awake (on a Mac,
launchd runs a missed hour once it wakes).
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

CATCH_UP_MODES = ("overnight", "idle", "off")
DEFAULT_OVERNIGHT_HOURS = (1, 7)
IDLE_AFTER_SECONDS = 15 * 60.0
IDLE_RUN_MINUTES = 55.0


@dataclass(frozen=True)
class CatchUpPlan:
    run: bool
    reason: str  # Plain words: why it runs or why not.
    max_minutes: float = 0.0
    priority: str = "low"
    pause_when_busy: bool = True
    keep_awake: bool = False


def local_now() -> datetime:
    return datetime.now()


def in_hours(now: datetime, hours: Sequence[int]) -> bool:
    start, end = int(hours[0]), int(hours[1])
    if start == end:
        return False
    return start <= now.hour < end if start < end else (now.hour >= start or now.hour < end)


def _window_end(now: datetime, hours: Sequence[int]) -> datetime:
    end = now.replace(hour=int(hours[1]), minute=0, second=0, microsecond=0)
    return end if end > now else end + timedelta(days=1)


def plan_catch_up(
    mode: str, hours: Sequence[int], now: datetime, backlog: dict[str, Any], idle_seconds: Optional[float],
) -> CatchUpPlan:
    if mode not in CATCH_UP_MODES:
        raise ValueError(f"catch_up must be one of: {', '.join(CATCH_UP_MODES)}")
    if not backlog.get("backlog"):
        return CatchUpPlan(False, "the index is caught up")
    if mode == "off":
        return CatchUpPlan(False, "catch-up is off")
    if mode == "overnight":
        if not in_hours(now, hours):
            return CatchUpPlan(False, f"outside the overnight hours ({int(hours[0]):02d}:00 to {int(hours[1]):02d}:00)")
        minutes = max(1.0, (_window_end(now, hours) - now).total_seconds() / 60.0)
        return CatchUpPlan(True, "catching up overnight", max_minutes=round(minutes, 1), priority="normal",
                           pause_when_busy=False, keep_awake=True)
    if idle_seconds is None:
        return CatchUpPlan(False, "can't tell whether the computer is in use")
    if idle_seconds < IDLE_AFTER_SECONDS:
        return CatchUpPlan(False, "the computer is in use")
    return CatchUpPlan(True, "catching up while the computer is idle", max_minutes=IDLE_RUN_MINUTES,
                       priority="low", pause_when_busy=False, keep_awake=True)


def _same(a: str, b: str) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError):
        return a == b


def read_backlog(db_path: Path, roots: Sequence[Path], scope: str) -> dict[str, Any]:
    """What a first index still has to do, read without locking or loading anything.

    `backlog` is true while a watched folder hasn't finished its first full pass, or files found by
    any pass are still waiting to be indexed.
    """
    files_waiting = folders_waiting = 0
    first_pass_pending: list[str] = []
    seen: list[str] = []
    if db_path.is_file():
        try:
            with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0) as conn:
                rows = conn.execute(
                    "SELECT id, root, generation, reviewed FROM watch_roots WHERE scope = ?", (scope,),
                ).fetchall()
                for root_id, root, generation, reviewed in rows:
                    if not any(_same(root, str(r)) for r in roots):
                        continue
                    seen.append(root)
                    files_waiting += conn.execute(
                        "SELECT count(*) FROM watch_files WHERE root_id = ?", (root_id,)).fetchone()[0]
                    if generation == 1 and not reviewed:
                        first_pass_pending.append(root)
                        folders_waiting += conn.execute(
                            "SELECT count(*) FROM watch_directories WHERE root_id = ? AND status = 'pending'",
                            (root_id,)).fetchone()[0]
        except sqlite3.Error:
            pass
    never_started = [str(r) for r in roots if not any(_same(s, str(r)) for s in seen)]
    return {
        "backlog": bool(files_waiting or first_pass_pending or never_started),
        "files_waiting": files_waiting,
        "folders_waiting": folders_waiting,
        "still_finding_files": bool(first_pass_pending or never_started),
        "folders_not_started": never_started,
    }


def estimate_minutes(backlog: dict[str, Any], files_per_minute: Optional[float]) -> Optional[float]:
    """Minutes of indexing left, when it can be told: only once every file has been found."""
    if not backlog.get("backlog"):
        return 0.0
    if backlog.get("still_finding_files") or not files_per_minute or files_per_minute <= 0:
        return None
    return round(backlog.get("files_waiting", 0) / files_per_minute, 1)


def idle_seconds(telemetry: Optional[Callable[[], dict[str, Any]]] = None) -> Optional[float]:
    """Seconds since the last keyboard or mouse input, or None when it can't be told."""
    if telemetry is not None:
        try:
            value = telemetry().get("hid_idle_seconds")
            if value is not None:
                return float(value)
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True,
                                 text=True, timeout=5).stdout
            for line in out.splitlines():
                if '"HIDIdleTime"' in line:
                    return int(line.rsplit("=", 1)[1].strip()) / 1e9
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return None


@contextmanager
def keep_awake(reason: str = "evsearch is catching up its index") -> Iterator[str]:
    """Keep the computer from sleeping (the screen may still turn off) until the block ends.

    Yields plain words saying how, or why it couldn't.
    """
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        if not kernel32.SetThreadExecutionState(es_continuous | es_system_required):
            yield "couldn't keep the computer awake"
            return
        try:
            yield "keeping the computer awake"
        finally:
            kernel32.SetThreadExecutionState(es_continuous)
        return
    if sys.platform == "darwin":
        command = ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())]
    else:
        command = ["systemd-inhibit", "--what=idle:sleep", "--who=evsearch", f"--why={reason}", "--mode=block",
                   "sleep", "infinity"]
    try:
        helper = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
    except OSError:
        yield "couldn't keep the computer awake"
        return
    try:
        yield "keeping the computer awake"
    finally:
        helper.terminate()
        try:
            helper.wait(timeout=5)
        except subprocess.TimeoutExpired:
            helper.kill()
