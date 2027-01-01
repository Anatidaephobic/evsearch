"""What evsearch is busy with, for the launcher's progress bar, with Stop and Resume.

``GET /v1/activity`` lists the long jobs: the speed check, adding PyTorch, the reranker's
download and index updates, each with how far it is. ``POST /v1/activity/{id}/stop`` stops one,
``/resume`` picks it up again and ``/dismiss`` takes it off the list. What was stopped is
remembered across restarts, so that it can still be resumed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

IDS = ("pytorch", "check", "reranker", "index")


class Stops:
    """The jobs that were stopped by hand and not taken up again."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._ids: set[str] = set()
        if path is not None:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self._ids = {i for i in saved if i in IDS}
            except (OSError, ValueError, TypeError):
                pass

    def __contains__(self, job: str) -> bool:
        with self._lock:
            return job in self._ids

    def add(self, job: str) -> None:
        with self._lock:
            self._ids.add(job)
            self._save()

    def discard(self, job: str) -> None:
        with self._lock:
            if job in self._ids:
                self._ids.discard(job)
                self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(sorted(self._ids)), encoding="utf-8")
        except OSError:
            pass  # Only the Resume button after a restart is lost.


def item(job: str, title: str, *, state: str = "running", done: Optional[int] = None,
         total: Optional[int] = None, unit: Optional[str] = None, can_stop: bool = True) -> dict[str, Any]:
    return {"id": job, "state": state, "title": title, "done": done, "total": total, "unit": unit,
            "can_stop": can_stop and state == "running"}


def from_download(job: str, progress: Optional[dict[str, Any]], otherwise: str) -> dict[str, Any]:
    """A running job's line: its download when it has one, else what it is doing."""
    if progress and progress.get("label"):
        return item(job, str(progress["label"]), done=progress.get("done"), total=progress.get("total"), unit="bytes")
    return item(job, otherwise)


class Job:
    """One kind of long work: how to see it, stop it and start it again.

    ``running`` returns the line to show, or None. ``run`` names the run going on, so that one
    that is still ending after Stop isn't taken for a new one. ``waiting`` says whether anything
    is left to resume once it was stopped.
    """

    def __init__(self, job: str, *, running: Callable[[], Optional[dict[str, Any]]], stop: Callable[[], bool],
                 resume: Callable[[], Any], stopped_title: str,
                 waiting: Callable[[], bool] = lambda: True, run: Callable[[], Any] = lambda: None) -> None:
        self.id = job
        self.running = running
        self.stop = stop
        self.resume = resume
        self.stopped_title = stopped_title
        self.waiting = waiting
        self.run = run


def build_activity_router(*, jobs: list[Job], stops: Stops) -> APIRouter:
    router = APIRouter()
    by_id = {job.id: job for job in jobs}
    ending: dict[str, Any] = {}  # The run that Stop was pressed on, until it has gone.

    def find(job: str) -> Job:
        if job not in by_id:
            raise HTTPException(status_code=404, detail="No such job.")
        return by_id[job]

    def payload() -> dict[str, Any]:
        running: list[dict[str, Any]] = []
        stopped: list[dict[str, Any]] = []
        for job in jobs:
            line = job.running()
            if line is not None:
                if job.id in stops and job.id in ending and ending[job.id] == job.run():
                    line = {**line, "title": "Stopping…", "done": None, "total": None, "unit": None,
                            "can_stop": False}
                else:
                    stops.discard(job.id)  # Started again some other way.
                    ending.pop(job.id, None)
                running.append(line)
                continue
            ending.pop(job.id, None)
            if job.id in stops:
                if job.waiting():
                    stopped.append(item(job.id, job.stopped_title, state="stopped"))
                else:
                    stops.discard(job.id)
        return {"items": running + stopped}

    @router.get("/v1/activity")
    def get_activity() -> dict[str, Any]:
        return payload()

    @router.post("/v1/activity/{job}/stop")
    def stop(job: str) -> dict[str, Any]:
        found = find(job)
        # Marked first: whoever waits for the job must not take its end for success.
        ending[job] = found.run()
        stops.add(job)
        if not found.stop():
            stops.discard(job)
            raise HTTPException(status_code=409, detail="That isn't running, or can't be stopped from here.")
        return payload()

    @router.post("/v1/activity/{job}/resume")
    def resume(job: str) -> dict[str, Any]:
        found = find(job)
        found.resume()  # Raises with the reason when it can't start now.
        ending.pop(job, None)
        stops.discard(job)
        return payload()

    @router.post("/v1/activity/{job}/dismiss")
    def dismiss(job: str) -> dict[str, Any]:
        find(job)
        stops.discard(job)
        return payload()

    return router
