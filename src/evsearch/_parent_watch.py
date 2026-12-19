"""Stop `evsearch serve` when the app that started it goes away.

An app that starts the server sets ``EVSEARCH_PARENT_PID`` to its own process id.
If that app quits without stopping the server (it crashed, or was killed), the
server notices within a couple of seconds and exits, so it never lingers.
An environment variable, not a flag, so an app can pass it to older servers too.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Callable, Optional

ENV_VAR = "EVSEARCH_PARENT_PID"


class _Process:
    """A handle on one process that stays valid if its id is reused after it exits."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._handle = None
        if sys.platform == "win32":
            import ctypes

            synchronize = 0x00100000
            self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self._kernel32.OpenProcess.restype = ctypes.c_void_p
            self._handle = self._kernel32.OpenProcess(synchronize, False, pid)

    def alive(self) -> bool:
        if sys.platform == "win32":
            if not self._handle:
                return False
            import ctypes

            wait_object_0 = 0
            return self._kernel32.WaitForSingleObject(ctypes.c_void_p(self._handle), 0) != wait_object_0
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        # Our parent died and we were handed to init/launchd: the id may already be reused.
        return not (os.getppid() != self.pid and self.pid == _original_ppid)


_original_ppid = os.getppid()


def parent_pid_from_env(environ: Optional[dict[str, str]] = None) -> Optional[int]:
    raw = (os.environ if environ is None else environ).get(ENV_VAR, "").strip()
    if not raw.isdigit() or int(raw) <= 1:
        return None
    return int(raw)


def watch(pid: int, on_gone: Callable[[], None], *, interval: float = 1.0) -> threading.Thread:
    """Call ``on_gone`` once, from a daemon thread, after process ``pid`` exits."""
    process = _Process(pid)
    stop = threading.Event()

    def run() -> None:
        while not stop.wait(interval):
            if not process.alive():
                on_gone()
                return

    thread = threading.Thread(target=run, name="evsearch-parent-watch", daemon=True)
    thread.start()
    return thread


def exit_now() -> None:
    print("evsearch: the app that started this server has quit; stopping.", file=sys.stderr, flush=True)
    os._exit(0)
