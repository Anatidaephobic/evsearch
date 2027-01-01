"""HTTP routes for Watch: saved settings, status, a widget summary, and Run Now / Dry Run.

A run started here is an ordinary `evsearch watch --json` child process, the same
command the scheduler runs. It takes the same Watch lock, yields the GPU to this
server's interactive requests through the shared lock file, writes the same run
report, and can't take the server down if it fails. One run at a time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from . import downloads, proctree, watch_settings
from .activity import Job, from_download, item

_STDERR_TAIL_CHARS = 4000
# A run that a safety hold stopped (battery, Low Power, heat, or another Watch run using the index)
# tries again after these waits, then every 30 minutes, for up to a day.
RESUME_BACKOFF_SECONDS: tuple[float, ...] = (60.0, 120.0, 300.0, 600.0, 1800.0)
RESUME_GIVE_UP_SECONDS = 24 * 3600.0
# How long Stop waits for a Watch run to end by itself before ending it outright.
STOP_GRACE_SECONDS = 5.0


class RunRequest(BaseModel):
    dry_run: bool = False


@dataclass
class WatchJob:
    """A Watch slice or dry run started by this server."""

    id: str
    dry_run: bool
    # "running", "waiting" (paused by a hold; tries again by itself at resume_at), "finished",
    # "failed" or "cancelled".
    state: str
    started_at: str
    command: list[str]
    finished_at: Optional[str] = None
    exit_code: Optional[int] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    stderr_tail: str = ""
    attempts: int = 1
    resume_at: Optional[str] = None
    waiting_reason: Optional[str] = None
    gave_up: bool = False
    _process: Optional[subprocess.Popen] = field(default=None, repr=False)
    _cancel_requested: bool = field(default=False, repr=False)
    _first_hold: Optional[float] = field(default=None, repr=False)
    _wake: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dry_run": self.dry_run,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "result": self.result,
            "error": self.error,
            "stderr_tail": self.stderr_tail,
            "attempts": self.attempts,
            "will_resume": self.state == "waiting",
            "resume_at": self.resume_at,
            "waiting_reason": self.waiting_reason,
            "gave_up": self.gave_up,
        }


class WatchJobRunner:
    """Runs one `evsearch watch` child process at a time and keeps the last one's outcome.

    A run that ends because a hold stopped it (battery, Low Power, heat, or another Watch run
    holding the index) waits and tries again by itself, with growing waits, until it gets through,
    is cancelled, the server stops, or a day has passed. The child checks the holds itself before
    loading anything, so a retry while the hold lasts ends at once and costs little.
    """

    def __init__(
        self, env: Optional[dict[str, str]] = None, on_exit: Optional[Callable[[WatchJob, str], None]] = None,
        *, backoff: tuple[float, ...] = RESUME_BACKOFF_SECONDS, give_up_after: float = RESUME_GIVE_UP_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._env = env
        self.on_exit = on_exit
        self._backoff = tuple(backoff) or (60.0,)
        self._give_up_after = give_up_after
        self._clock = clock
        self._lock = threading.Lock()
        self._job: Optional[WatchJob] = None
        self._threads: list[threading.Thread] = []
        self._closing = False
        self.stop_grace_seconds = STOP_GRACE_SECONDS
        # Where a run says how far a download is, when the server wants to know.
        self.progress_path: Optional[Path] = None

    def current(self) -> Optional[WatchJob]:
        with self._lock:
            return self._job

    def is_running(self) -> bool:
        job = self.current()
        return job is not None and job.state == "running"

    def is_waiting(self) -> bool:
        job = self.current()
        return job is not None and job.state == "waiting"

    def _spawn(self, job: WatchJob) -> None:
        # Called with the lock held.
        env = dict(os.environ if self._env is None else self._env)
        env["EVSEARCH_WATCH_TRIGGER"] = "server"
        env.setdefault("PYTHONUTF8", "1")
        if self.progress_path is not None:
            env[downloads.ENV_VAR] = str(self.progress_path)
            try:
                self.progress_path.parent.mkdir(parents=True, exist_ok=True)
                self.progress_path.unlink(missing_ok=True)
            except OSError:
                pass
        job._process = subprocess.Popen(
            job.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, **proctree.popen_kwargs(),
        )
        thread = threading.Thread(target=self._wait, args=(job,), name=f"evsearch-watch-{job.id}", daemon=True)
        self._threads.append(thread)
        thread.start()

    def start(self, command: list[str], *, dry_run: bool) -> WatchJob:
        with self._lock:
            if self._closing:
                raise RuntimeError("The server is stopping.")
            if self._job is not None and self._job.state == "running":
                raise RuntimeError("A Watch run started here is still going.")
            if self._job is not None and self._job.state == "waiting":
                if dry_run:
                    raise RuntimeError("A Watch run started here is waiting to resume; cancel it first.")
                self._job._wake.set()  # Run Now again means try now.
                return self._job
            job = WatchJob(
                id=uuid.uuid4().hex[:12], dry_run=dry_run, state="running",
                started_at=watch_settings._now_iso(), command=list(command),
            )
            self._job = job
            self._spawn(job)
            return job

    def _resume_after(self, job: WatchJob, final: str) -> Optional[float]:
        """Seconds to wait before trying again, or None when the run is over."""
        if job.dry_run or final != "finished" or job._cancel_requested or self._closing:
            return None
        if not (job.result or {}).get("held"):
            return None
        now = self._clock()
        if job._first_hold is None:
            job._first_hold = now
        if now - job._first_hold >= self._give_up_after:
            job.gave_up = True
            job.waiting_reason = watch_settings.plain_hold_reason((job.result or {}).get("hold_reason"))
            return None
        return self._backoff[min(job.attempts - 1, len(self._backoff) - 1)]

    def _wait(self, job: WatchJob) -> None:
        assert job._process is not None
        out, err = job._process.communicate()
        stdout = out.decode("utf-8", errors="replace")
        stderr = err.decode("utf-8", errors="replace")
        result: Optional[dict[str, Any]] = None
        try:
            parsed = json.loads(stdout) if stdout.strip() else None
            result = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            result = None
        with self._lock:
            job.exit_code = job._process.returncode
            job.result = result
            job.stderr_tail = stderr[-_STDERR_TAIL_CHARS:]
            if job._cancel_requested:
                final = "cancelled"
            elif job.exit_code == 0 and result is not None:
                final = "finished"
            else:
                final = "failed"
                lines = [line.strip() for line in stderr.splitlines() if line.strip()]
                job.error = lines[-1] if lines else f"Watch exited with code {job.exit_code}."
            job._process = None
            delay = self._resume_after(job, final)
        if self.on_exit is not None:
            # Runs before the job reads as done, so a client that sees it done also sees the tidy-up.
            try:
                self.on_exit(job, final)
            except Exception as exc:  # A status fix-up must never hide the job's own outcome.
                print(f"Couldn't tidy up after the Watch run: {exc}", file=sys.stderr)
        if delay is None:
            with self._lock:
                job.finished_at = watch_settings._now_iso()
                job.resume_at = None
                job.state = final
            return
        with self._lock:
            job.waiting_reason = watch_settings.plain_hold_reason((result or {}).get("hold_reason"))
            job.resume_at = watch_settings._iso_in(delay)
            job._wake.clear()
            job.state = "waiting"
        job._wake.wait(delay)
        with self._lock:
            if job.state != "waiting":
                return  # Cancelled while it waited.
            if self._closing:
                job.state, job.finished_at, job.resume_at = "cancelled", watch_settings._now_iso(), None
                return
            job.attempts += 1
            job.resume_at = job.waiting_reason = None
            job.exit_code = job.result = None
            job.state = "running"
            try:
                self._spawn(job)
            except OSError as exc:
                job.state, job.error, job.finished_at = "failed", str(exc), watch_settings._now_iso()

    def cancel(self) -> Optional[WatchJob]:
        with self._lock:
            job = self._job
            if job is None:
                return None
            if job.state == "waiting":
                job._cancel_requested = True
                job.state, job.finished_at, job.resume_at = "cancelled", watch_settings._now_iso(), None
                job._wake.set()
                return job
            if job.state != "running" or job._process is None:
                return None
            job._cancel_requested = True
            # Watch slices are resumable: progress so far stays saved and the next run continues.
            process = job._process
            # With its helpers: llama-server would otherwise keep the graphics memory.
            proctree.stop(process)
            # A run deep in native model code, or paging in from swap, can sit on a polite stop
            # for a long time. Stop means stop, so end it outright if it's still going shortly.
            threading.Thread(
                target=self._kill_if_still_running, args=(process,),
                name=f"evsearch-watch-stop-{job.id}", daemon=True,
            ).start()
            return job

    def _kill_if_still_running(self, process: subprocess.Popen) -> None:
        try:
            process.wait(timeout=self.stop_grace_seconds)
        except subprocess.TimeoutExpired:
            proctree.stop(process, force=True)

    def close(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._closing = True
        self.cancel()
        deadline = time.monotonic() + timeout
        for thread in list(self._threads):
            thread.join(max(0.0, deadline - time.monotonic()))
        job = self.current()
        if job is not None and job._process is not None and job._process.poll() is None:
            proctree.stop(job._process, force=True)


def _index_info(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {"db_path": str(db_path), "exists": False}
    from .store_v2 import StoreV2

    with StoreV2(db_path) as store:
        stats = store.stats()
        files = int(store._conn.execute(f"SELECT COUNT(*) FROM files WHERE {watch_settings.REAL_FILES}").fetchone()[0])
    return {
        "db_path": str(db_path),
        "exists": True,
        "model_id": stats["model_id"],
        "dim": stats["dim"],
        "files": files,
        "chunks": stats["chunks"],
        "vectors": stats["vectors"],
    }


def _folder_counts(db_path: Path, folders: tuple[Path, ...]) -> list[dict[str, Any]]:
    from .store_v2 import _is_under_prefix, _normalize_prefix

    counts = {str(folder): 0 for folder in folders}
    prefixes = {str(folder): _normalize_prefix(folder) for folder in folders}
    if db_path.is_file():
        import sqlite3

        with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0) as conn:
            try:
                rows = conn.execute(f"SELECT path FROM files WHERE {watch_settings.REAL_FILES}").fetchall()
            except sqlite3.OperationalError:
                rows = []
        for (path,) in rows:
            for key, prefix in prefixes.items():
                if _is_under_prefix(path, prefix):
                    counts[key] += 1
    from .fs_guards import categories_reached

    return [
        {
            "path": str(folder),
            "exists": folder.is_dir(),
            "files_indexed": counts[str(folder)],
            # The System files / Apps categories this folder runs into, so the app can offer
            # those switches next to the folder instead of as if it indexed the whole disk.
            "reaches": sorted(categories_reached(folder)),
        }
        for folder in folders
    ]


def _left_out(job: Any, report: Optional[dict[str, Any]]) -> dict[str, int]:
    """What the newest run or preview skipped per System files / Apps category."""
    from .fs_guards import left_out_counts

    if job is not None and job.state == "finished" and isinstance(job.result, dict):
        return left_out_counts(job.result.get("discovery_skips"))
    return left_out_counts(((report or {}).get("stats") or {}).get("discovery_skips"))


def build_watch_router(
    *,
    db_path: Callable[[], Path],
    state_dir: Callable[[], Path],
    config_path: Callable[[], Path],
    runner: WatchJobRunner,
    command_prefix: Optional[list[str]] = None,
    before_run: Optional[Callable[[], None]] = None,
    background: Any = None,
    blocked: Optional[Callable[[], Optional[str]]] = None,
) -> APIRouter:
    """Watch routes. `command_prefix` replaces `python -m evsearch.cli` (tests use a stand-in)."""
    router = APIRouter()
    prefix = command_prefix or [sys.executable, "-m", "evsearch.cli"]

    def settle_report(job: WatchJob, final: str) -> None:
        # A run that was stopped or crashed can't write its own final report; close it here so
        # status doesn't show it running until it ages out.
        if job.dry_run or final == "finished":
            return
        report = watch_settings.read_report(db_path())
        if report and report.get("state") == "running" and report.get("trigger") == "server":
            watch_settings.close_report(
                db_path(), report, state=final, error=None if final == "cancelled" else job.error,
            )

    runner.on_exit = settle_report

    def load_config() -> tuple[watch_settings.SavedWatchConfig, bool]:
        try:
            return watch_settings.load_watch_config(config_path())
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def config_payload(config: watch_settings.SavedWatchConfig, saved: bool) -> dict[str, Any]:
        return {
            "path": str(config_path()),
            "saved": saved,
            "config": config.to_dict(),
            "rules": watch_settings.rule_entries(config.folders, config.allow, config.deny),
        }

    def job_problems(job: Optional[WatchJob], problems: list[str]) -> list[str]:
        if job is None or job.dry_run:
            return problems
        if job.state == "waiting":
            # The report's own "paused because" line says the same thing less helpfully.
            problems = [line for line in problems if not line.startswith("The last run paused because")]
            problems.append(
                f"Watch is waiting to resume because {job.waiting_reason}. "
                f"It tries again by itself at {job.resume_at}."
            )
        elif job.state == "failed":
            problems.append(f"The last run started here failed: {job.error}")
        elif job.gave_up:
            problems.append(
                f"The run started here stopped trying after a day because {job.waiting_reason or 'it kept pausing'}."
            )
        return problems

    def running_now(report: Optional[dict[str, Any]]) -> bool:
        return runner.is_running() or bool(report and report.get("state") == "running")

    def build_command(dry_run: bool) -> list[str]:
        db = db_path()
        command = [*prefix, "watch", "--json", "--db", str(db), "--state-dir", str(state_dir())]
        if config_path().is_file():
            command += ["--config", str(config_path())]
        if db.is_file():
            # Match the index's identity, so a run never trips the model/dim compatibility check.
            info = _index_info(db)
            if info.get("model_id"):
                command += ["--model", str(info["model_id"])]
            if info.get("dim"):
                command += ["--dim", str(info["dim"])]
        if dry_run:
            command.append("--dry-run")
        return command

    if background is None:
        from . import background as background_module

        background = background_module

    @router.get("/v1/watch/background")
    def get_background() -> dict[str, Any]:
        return background.status()

    @router.put("/v1/watch/background")
    def put_background(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if not body.get("enabled"):
            return background.disable()
        config, saved = load_config()
        if not config.folders:
            raise HTTPException(status_code=409, detail="Add a folder first.")
        if not saved:
            # The scheduled runs read the saved settings, so keep the folders shown now.
            watch_settings.save_watch_config(config, config_path())
        try:
            return background.enable(config_path=config_path(), db_path=db_path())
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.get("/v1/watch/config")
    def get_config() -> dict[str, Any]:
        return config_payload(*load_config())

    @router.put("/v1/watch/config")
    def put_config(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            config = watch_settings.SavedWatchConfig.from_dict(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        watch_settings.save_watch_config(config, config_path())
        return config_payload(config, True)

    @router.delete("/v1/watch/config")
    def reset_config() -> dict[str, Any]:
        path = config_path()
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return config_payload(watch_settings.SavedWatchConfig.default(), False)

    @router.get("/v1/watch/status")
    def status() -> dict[str, Any]:
        config, saved = load_config()
        db = db_path()
        report = watch_settings.read_report(db)
        job = runner.current()
        return {
            "running": running_now(report),
            "config_path": str(config_path()),
            "config_saved": saved,
            "config": config.to_dict(),
            "rules": watch_settings.rule_entries(config.folders, config.allow, config.deny),
            "index": _index_info(db),
            "folders": _folder_counts(db, config.folders),
            "left_out": _left_out(job, report),
            "last_run": report,
            "job": job.to_dict() if job else None,
            "catch_up": catch_up_progress(report),
            "problems": job_problems(job, watch_settings.report_problems(report)),
        }

    @router.get("/v1/watch/summary")
    def summary() -> dict[str, Any]:
        db = db_path()
        report = watch_settings.read_report(db)
        stats = (report or {}).get("stats") or {}
        job = runner.current()
        problems = job_problems(job, watch_settings.report_problems(report))
        last_run = None
        if report:
            last_run = {
                "state": report.get("state"),
                "trigger": report.get("trigger"),
                "started_at": report.get("started_at"),
                "finished_at": report.get("finished_at"),
                "duration_seconds": report.get("duration_seconds"),
                "files_scanned": stats.get("files_scanned"),
                "chunks_embedded": stats.get("chunks_embedded_pass1"),
                "chunks_backfilled": stats.get("chunks_backfilled_pass2"),
                "files_deleted": stats.get("files_deleted"),
                "files_quarantined": stats.get("files_quarantined"),
                "quarantined_files": stats.get("quarantined_files") or [],
                "audio_waiting_files": stats.get("audio_waiting_files") or 0,
                "missing_audio_tools": stats.get("missing_audio_tools") or [],
                "timed_out": stats.get("timed_out_slice"),
                "held": stats.get("held"),
                "hold_reason": stats.get("hold_reason"),
            }
        if running_now(report):
            state = "running"
        elif runner.is_waiting():
            state = "waiting"
        else:
            state = "idle" if report else "never_run"
        waiting = None
        if job is not None and job.state == "waiting":
            waiting = {"reason": job.waiting_reason, "resume_at": job.resume_at, "attempts": job.attempts}
        return {
            "state": state,
            "files_indexed": watch_settings._files_indexed(db),
            "last_run": last_run,
            "waiting": waiting,
            "catch_up": catch_up_progress(report),
            "problems": problems,
        }

    def catch_up_progress(report: Optional[dict[str, Any]]) -> dict[str, Any]:
        from . import catch_up

        try:
            config, _saved = watch_settings.load_watch_config(config_path())
        except ValueError:
            config = watch_settings.SavedWatchConfig.default()
        backlog = catch_up.read_backlog(db_path(), config.folders, config.scope)
        rate = (report or {}).get("files_per_minute")
        return {
            "mode": config.catch_up,
            "overnight_hours": list(config.overnight_hours),
            **backlog,
            "files_per_minute": rate,
            "estimate_minutes": catch_up.estimate_minutes(backlog, rate),
        }

    @router.post("/v1/watch/run", status_code=202)
    def start_run(req: RunRequest = Body(default_factory=RunRequest)) -> dict[str, Any]:
        if runner.is_running():
            raise HTTPException(status_code=409, detail="A Watch run started here is still going.")
        why = blocked() if blocked is not None else None
        if why and not req.dry_run:
            raise HTTPException(status_code=409, detail=why)
        if not req.dry_run:
            report = watch_settings.read_report(db_path())
            if report and report.get("state") == "running":
                raise HTTPException(status_code=409, detail="Watch is already running (started outside the server).")
            if before_run is not None:
                before_run()
        try:
            job = runner.start(build_command(req.dry_run), dry_run=req.dry_run)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job": job.to_dict()}

    @router.get("/v1/watch/run")
    def get_run() -> dict[str, Any]:
        job = runner.current()
        return {"job": job.to_dict() if job else None}

    @router.post("/v1/watch/run/cancel")
    def cancel_run() -> dict[str, Any]:
        job = runner.cancel()
        if job is None:
            raise HTTPException(status_code=404, detail="No Watch run started here is going or waiting.")
        return {"job": job.to_dict()}

    def update_line() -> Optional[dict[str, Any]]:
        """The update going on, for the progress bar: ours, or a scheduled one."""
        from . import catch_up

        job = runner.current()
        if job is not None and job.dry_run and job.state == "running":
            return None  # A preview changes nothing and is over in seconds.
        if job is not None and job.state == "waiting":
            return item("index", f"Waiting: {job.waiting_reason or 'paused'}")
        db = db_path()
        report = watch_settings.read_report(db)
        if not running_now(report):
            return None
        ours = runner.is_running()
        if ours and runner.progress_path is not None:
            download = downloads.read_progress(runner.progress_path)
            if download and download.get("label"):
                return from_download("index", download, "")
        done = watch_settings._files_indexed(db) or 0
        try:
            config, _saved = watch_settings.load_watch_config(config_path())
        except ValueError:
            config = watch_settings.SavedWatchConfig.default()
        backlog = catch_up.read_backlog(db, config.folders, config.scope)
        # How many there are is only known once every folder has been looked through.
        total = None if backlog["still_finding_files"] else done + backlog["files_waiting"]
        title = "Adding your files to search" if ours else "Updating in the background"
        return item("index", title, done=done, total=total, unit="files")

    def stop_update() -> bool:
        if runner.cancel() is not None:
            return True
        report = watch_settings.read_report(db_path())
        if not (report and report.get("state") == "running"):
            return False
        watch_settings.request_stop(db_path())  # Started elsewhere; it saves its place and ends.
        return True

    def anything_left() -> bool:
        from . import catch_up

        try:
            config, _saved = watch_settings.load_watch_config(config_path())
        except ValueError:
            return False
        return catch_up.read_backlog(db_path(), config.folders, config.scope)["backlog"]

    def which_run() -> Optional[str]:
        # Not by state: ours can end between two looks, and must still count as the same run.
        job = runner.current()
        if job is not None:
            return job.id
        return (watch_settings.read_report(db_path()) or {}).get("started_at")

    # For the progress bar's Stop and Resume (see evsearch.activity).
    router.job = Job("index", running=update_line, stop=stop_update,  # type: ignore[attr-defined]
                     resume=lambda: start_run(RunRequest()), stopped_title="Indexing stopped",
                     waiting=anything_left, run=which_run)
    return router
