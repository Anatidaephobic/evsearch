"""The runtime speed check (``evsearch tune``) for the launcher's Get started page.

``GET /v1/runtime`` says which runtime this computer uses, in plain words, and whether a check
is going. ``POST /v1/runtime/check`` starts one: ``evsearch tune --json`` in its own process, as
the install script runs it, so the server stays free to answer while it times the graphics card.
The server frees its own copy of the model first and again after, so the next search loads
what the check picked. When the check picks another backend than the one this server imported
(PyTorch in place of llama.cpp, or back), the reply says ``restart_needed``.

The app's setup also uses ``PUT /v1/runtime/engine`` to pick an engine by hand, and
``POST /v1/runtime/pytorch`` to add PyTorch (see :mod:`evsearch.torch_install`), which then
checks again and switches to it.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from fastapi import APIRouter, Body, HTTPException

from . import downloads, proctree, runtime_pick, torch_install
from .activity import Stops


def _not_a_mac() -> bool:
    # On a Mac evsearch uses MLX, so there's nothing to pick.
    return sys.platform != "darwin"


def _first_line(text: str, limit: int = 300) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    # The last line of a traceback or message says what went wrong.
    return (lines[-1] if lines else "")[:limit]


class RuntimeCheck:
    """Runs one ``evsearch tune`` child at a time and keeps how the last one ended.

    ``before`` commands run first, in order, and a failure ends the run: adding PyTorch is that,
    then the check.
    """

    def __init__(self, command: list[str], env: Optional[dict[str, str]] = None,
                 before: Sequence[list[str]] = (), progress_path: Optional[Path] = None) -> None:
        self.progress_path = progress_path
        self._stopping = False
        self.runs = 0  # How many runs have started, to tell one from the next.
        self._step = 0
        self._steps = 1
        self._command = command
        self._before = [list(c) for c in before]
        self._env = env
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._closed = False
        self.running = False
        self.error: Optional[str] = None

    def _launch(self, command: list[str]) -> subprocess.Popen:
        env = dict(os.environ if self._env is None else self._env)
        env.setdefault("PYTHONUTF8", "1")
        if self.progress_path is not None:
            env[downloads.ENV_VAR] = str(self.progress_path)
        return subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, **proctree.popen_kwargs(),
        )

    def start(self, on_exit: Optional[Callable[[], None]] = None,
              before: Optional[Sequence[list[str]]] = None,
              after: Optional[Callable[[], Optional[str]]] = None) -> None:
        """``after`` looks at a successful run and may still report what went wrong."""
        with self._lock:
            if self.running:
                raise RuntimeError("The speed check is already going.")
            steps = [*(self._before if before is None else before), self._command]
            self._forget_progress()
            self._stopping = False
            self._step, self._steps = 0, len(steps)
            self._process = self._launch(steps[0])
            self.running = True
            self.runs += 1
            self.error = None
        threading.Thread(target=self._wait, args=(steps, on_exit, after), name="evsearch-tune", daemon=True).start()

    def _wait(self, steps: list[list[str]], on_exit: Optional[Callable[[], None]],
              after: Optional[Callable[[], Optional[str]]]) -> None:
        error = None
        for index, command in enumerate(steps):
            try:
                if index:
                    with self._lock:
                        if self._closed or self._stopping:
                            break
                        self._step = index
                        self._process = self._launch(command)
                out, err = self._process.communicate()
            except OSError as exc:
                error = str(exc)
                break
            if self._process.returncode != 0:
                error = _first_line(err.decode("utf-8", "replace")) or f"it stopped with code {self._process.returncode}"
                break
        else:
            try:
                json.loads(out.decode("utf-8", "replace"))
            except ValueError:
                error = "it didn't report a result"
        if self._stopping:
            error = None  # Stopped on purpose, which is not a failure.
        elif error is None and after is not None:
            error = after()
        self._forget_progress()
        if on_exit is not None:
            on_exit()
        with self._lock:
            self.running = False
            self.error = error
            self._process = None

    def progress(self) -> Optional[dict[str, Any]]:
        """The download going on in the run, if one is."""
        if self.progress_path is None or not self.running:
            return None
        return downloads.read_progress(self.progress_path) or None

    @property
    def preparing(self) -> bool:
        """Whether the run is still in a ``before`` step (PyTorch being installed)."""
        return self.running and self._step < self._steps - 1

    def _forget_progress(self) -> None:
        if self.progress_path is not None:
            try:
                self.progress_path.parent.mkdir(parents=True, exist_ok=True)
                self.progress_path.unlink(missing_ok=True)
            except OSError:
                pass

    def stop(self) -> bool:
        """End the run and everything it started. False when nothing is running."""
        with self._lock:
            if not self.running or self._process is None:
                return False
            self._stopping = True
            process = self._process
        proctree.stop(process, force=True)
        return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            process = self._process
        if process is not None and process.poll() is None:
            proctree.stop(process, force=True)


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


def describe(choice: Optional[dict[str, Any]], backend: str, picked: Optional[str] = None) -> dict[str, Any]:
    """The saved pick in words the Get started page can show as they are."""
    if not choice:
        return {"checked": False, "summary": None, "reason": None, "offer": None,
                "runtime": None if picked is None else _backend_of(picked)}
    runtime = choice.get("runtime") or "llama"
    reason = str(choice.get("reason") or "")
    offer = choice.get("offer") or {}
    summary = f"Runs on {_where(choice)} with {'PyTorch' if runtime == 'torch' else 'llama.cpp'}."
    if picked is not None and picked != _engine_of(choice):
        runtime = _backend_of(picked)
        summary = f"Runs with {runtime_pick.ENGINES[picked]}."
        reason = "you picked it"
    return {
        "checked": True,
        "runtime": runtime,
        "summary": summary,
        "reason": (reason[:1].upper() + reason[1:] + ".") if reason else None,
        "offer": ({"pytorch": True, "gain_percent": offer.get("gain_percent"), "download_gb": offer.get("download_gb")}
                  if offer.get("pytorch") else None),
        "picked_at": choice.get("picked_at"),
    }


def _backend_of(engine: str) -> str:
    return "torch" if engine == "torch" else "llama"


def _engine_of(choice: Optional[dict[str, Any]]) -> str:
    """The check's own pick as an engine id."""
    choice = choice or {}
    if choice.get("runtime") == "torch":
        return "torch"
    return "llama-cpu" if (choice.get("llama") or {}).get("flavor") == "cpu" else "llama-gpu"


def _engines(choice: Optional[dict[str, Any]], torch_installed: bool, can_install: bool) -> list[dict[str, Any]]:
    """What can be picked by hand here, the check's own pick marked."""
    best = _engine_of(choice) if choice else None
    no_card = bool(choice) and (choice.get("llama") or {}).get("flavor") == "cpu"
    out = []
    for engine, name in runtime_pick.ENGINES.items():
        if engine == "llama-gpu" and no_card:
            continue
        if engine == "torch" and not (torch_installed or can_install):
            continue
        out.append({"id": engine, "name": name, "recommended": engine == best,
                    "installed": torch_installed if engine == "torch" else True})
    return out


def build_runtime_router(
    *,
    check: RuntimeCheck,
    backend: str,
    unload: Callable[[], None],
    watch_busy: Callable[[], bool],
    install: Optional[RuntimeCheck] = None,
    stops: Optional[Stops] = None,
) -> APIRouter:
    """Runtime routes. `backend` is the backend this server imported; `unload` frees its model.

    `install` runs "add PyTorch"; without it that can't be done from here.
    """
    router = APIRouter()
    stops = stops if stops is not None else Stops()
    supported = _not_a_mac() and backend in ("llama", "torch")

    def installing() -> bool:
        return install is not None and install.running

    def payload() -> dict[str, Any]:
        choice = runtime_pick.load_choice() if supported else None
        picked = runtime_pick.load_pick() if supported else None
        info = describe(choice, backend, picked)
        forced = bool(os.environ.get("EVSEARCH_BACKEND", "").strip())
        installed = supported and runtime_pick._torch_installed()
        why = torch_install.why_not(choice) if supported and install is not None else "Not on this computer."
        torch_entry = (choice or {}).get("torch") or {}
        info.update({
            "supported": supported,
            "running": check.running,
            "stopped": supported and not check.running and "check" in stops,
            "error": check.error,
            "restart_needed": bool(info["runtime"] and not forced and info["runtime"] != backend
                                   and not installing()),
            "engine": (picked or (_engine_of(choice) if choice else None)),
            "engines": _engines(choice, installed, why is None) if supported else [],
            # Set once both were timed here; the offer says it for a PyTorch not installed yet.
            "torch_gain_percent": (choice or {}).get("gain_percent")
            if torch_entry.get("passed") and not torch_entry.get("estimated") else None,
            "pytorch": {
                "installed": installed,
                "can_install": not installed and why is None,
                "why_not": None if installed else why,
                "installing": installing(),
                "stopped": not installing() and "pytorch" in stops,
                "error": None if install is None else install.error,
                "download_gb": runtime_pick.PYTORCH_DOWNLOAD_GB,
            },
        })
        return info

    def refuse_while_busy() -> None:
        if not supported:
            raise HTTPException(status_code=409, detail="This computer has nothing to check.")
        if check.running:
            raise HTTPException(status_code=409, detail="The speed check is already going.")
        if installing():
            raise HTTPException(status_code=409, detail="PyTorch is still being added.")
        if watch_busy():
            raise HTTPException(status_code=409, detail="Wait for the index update to finish first.")

    @router.get("/v1/runtime")
    def get_runtime() -> dict[str, Any]:
        return payload()

    @router.post("/v1/runtime/check", status_code=202)
    def start_check() -> dict[str, Any]:
        refuse_while_busy()
        # The check loads the model itself, so free this server's copy (and its graphics memory).
        unload()
        try:
            check.start(on_exit=unload)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Couldn't start the check: {exc}") from exc
        stops.discard("check")
        return payload()

    @router.put("/v1/runtime/engine")
    def put_engine(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        engine = body.get("engine")
        refuse_while_busy()
        if engine is not None and engine not in runtime_pick.ENGINES:
            raise HTTPException(status_code=400, detail="No such engine.")
        if engine == "torch" and not runtime_pick._torch_installed():
            raise HTTPException(status_code=409, detail="PyTorch isn't installed yet.")
        # Picking what the check picked anyway means "keep following the check".
        choice = runtime_pick.load_choice()
        runtime_pick.save_pick(None if choice and engine == _engine_of(choice) else engine)
        unload()
        return payload()

    @router.post("/v1/runtime/pytorch", status_code=202)
    def add_pytorch() -> dict[str, Any]:
        refuse_while_busy()
        why = "Not on this computer." if install is None else torch_install.why_not(runtime_pick.load_choice())
        if why:
            raise HTTPException(status_code=409, detail=why)
        uv = torch_install.find_uv()
        unload()

        def adopt() -> Optional[str]:
            importlib.invalidate_caches()
            entry = (runtime_pick.load_choice() or {}).get("torch") or {}
            if not entry.get("passed"):
                return "PyTorch didn't pass the accuracy check here, so evsearch keeps llama.cpp."
            runtime_pick.save_pick("torch")
            return None

        # Worked out before the marker is set: a half-added one is installed over.
        commands = torch_install.commands(uv)
        torch_install.mark_started()
        try:
            install.start(on_exit=unload, before=commands, after=adopt)
        except (RuntimeError, OSError) as exc:
            raise HTTPException(status_code=500, detail=f"Couldn't start adding PyTorch: {exc}") from exc
        stops.discard("pytorch")
        return payload()

    # For the progress bar's Stop and Resume.
    router.start_check = start_check  # type: ignore[attr-defined]
    router.add_pytorch = add_pytorch  # type: ignore[attr-defined]

    return router
