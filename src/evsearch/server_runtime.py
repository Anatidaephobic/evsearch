"""The runtime speed check (``evsearch tune``) for the launcher's Get started page.

``GET /v1/runtime`` says which runtime this computer uses, in plain words, and whether a check
is going. ``POST /v1/runtime/check`` starts one: ``evsearch tune --json`` in its own process, as
the install script runs it, so the server stays free to answer while it times the graphics card.
The server frees its own copy of the model first and again after, so the next search loads
what the check picked. When the check picks another backend than the one this server imported
(PyTorch in place of llama.cpp, or back), the reply says ``restart_needed``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

from . import runtime_pick


def _popen_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _not_a_mac() -> bool:
    # On a Mac evsearch uses MLX, so there's nothing to pick.
    return sys.platform != "darwin"


def _first_line(text: str, limit: int = 300) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    # The last line of a traceback or message says what went wrong.
    return (lines[-1] if lines else "")[:limit]


class RuntimeCheck:
    """Runs one ``evsearch tune`` child at a time and keeps how the last one ended."""

    def __init__(self, command: list[str], env: Optional[dict[str, str]] = None) -> None:
        self._command = command
        self._env = env
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self.running = False
        self.error: Optional[str] = None

    def start(self, on_exit: Optional[Callable[[], None]] = None) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("The speed check is already going.")
            env = dict(os.environ if self._env is None else self._env)
            env.setdefault("PYTHONUTF8", "1")
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env, creationflags=_popen_flags(),
            )
            self.running = True
            self.error = None
        threading.Thread(target=self._wait, args=(self._process, on_exit), name="evsearch-tune", daemon=True).start()

    def _wait(self, process: subprocess.Popen, on_exit: Optional[Callable[[], None]]) -> None:
        out, err = process.communicate()
        error = None
        if process.returncode != 0:
            error = _first_line(err.decode("utf-8", "replace")) or f"it stopped with code {process.returncode}"
        else:
            try:
                json.loads(out.decode("utf-8", "replace"))
            except ValueError:
                error = "it didn't report a result"
        with self._lock:
            self.running = False
            self.error = error
            self._process = None
        if on_exit is not None:
            on_exit()

    def close(self) -> None:
        with self._lock:
            process = self._process
        if process is not None and process.poll() is None:
            process.kill()


def _where(choice: dict[str, Any]) -> str:
    if choice.get("runtime") == "torch":
        device = str((choice.get("torch") or {}).get("device") or "")
        if device.lower().startswith("cpu"):
            return "the processor"
        return "your graphics card" if device in ("", "cuda", "GPU") else device
    llama = choice.get("llama") or {}
    if llama.get("flavor") == "cpu":
        return "the processor"
    return llama.get("device") or "your graphics card"


def describe(choice: Optional[dict[str, Any]], backend: str) -> dict[str, Any]:
    """The saved pick in words the Get started page can show as they are."""
    if not choice:
        return {"checked": False, "summary": None, "reason": None, "offer": None, "runtime": None}
    runtime = choice.get("runtime") or "llama"
    name = "PyTorch" if runtime == "torch" else "llama.cpp"
    reason = str(choice.get("reason") or "")
    offer = choice.get("offer") or {}
    return {
        "checked": True,
        "runtime": runtime,
        "summary": f"Runs on {_where(choice)} with {name}.",
        "reason": (reason[:1].upper() + reason[1:] + ".") if reason else None,
        "offer": ({"pytorch": True, "gain_percent": offer.get("gain_percent"), "download_gb": offer.get("download_gb")}
                  if offer.get("pytorch") else None),
        "picked_at": choice.get("picked_at"),
    }


def build_runtime_router(
    *,
    check: RuntimeCheck,
    backend: str,
    unload: Callable[[], None],
    watch_busy: Callable[[], bool],
) -> APIRouter:
    """Runtime routes. `backend` is the backend this server imported; `unload` frees its model."""
    router = APIRouter()
    supported = _not_a_mac() and backend in ("llama", "torch")

    def payload() -> dict[str, Any]:
        info = describe(runtime_pick.load_choice() if supported else None, backend)
        forced = bool(os.environ.get("EVSEARCH_BACKEND", "").strip())
        info.update({
            "supported": supported,
            "running": check.running,
            "error": check.error,
            "restart_needed": bool(info["checked"] and not forced and info["runtime"] != backend),
        })
        return info

    @router.get("/v1/runtime")
    def get_runtime() -> dict[str, Any]:
        return payload()

    @router.post("/v1/runtime/check", status_code=202)
    def start_check() -> dict[str, Any]:
        if not supported:
            raise HTTPException(status_code=409, detail="This computer has nothing to check.")
        if check.running:
            raise HTTPException(status_code=409, detail="The speed check is already going.")
        if watch_busy():
            raise HTTPException(status_code=409, detail="Wait for the index update to finish first.")
        # The check loads the model itself, so free this server's copy (and its graphics memory).
        unload()
        try:
            check.start(on_exit=unload)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Couldn't start the check: {exc}") from exc
        return payload()

    return router
