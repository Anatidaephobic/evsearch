"""Stop a child process together with everything it started.

The speed check, PyTorch's installer and an index update start their own helpers (llama-server
holds graphics memory). Ending only the child would leave those running.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Any


def popen_kwargs() -> dict[str, Any]:
    """Arguments for ``Popen`` so that :func:`stop` can reach the whole family."""
    if sys.platform == "win32":
        # No console window flashing up when the server runs these.
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {"start_new_session": True}


def stop(process: subprocess.Popen, *, force: bool = False) -> None:
    """End ``process`` and its children. ``force`` doesn't ask first (Windows never does)."""
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            done = subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if done.returncode != 0:
                process.kill()
        elif os.getpgid(process.pid) == process.pid:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        else:
            process.kill() if force else process.terminate()
    except (OSError, subprocess.SubprocessError):
        try:
            process.kill()
        except OSError:
            pass
