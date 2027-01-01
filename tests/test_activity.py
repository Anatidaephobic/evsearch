"""Weight-free tests for the progress bar's list and its Stop and Resume."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evsearch import downloads, proctree, watch_settings
from evsearch.activity import Job, Stops, build_activity_router, item
from evsearch.server import create_app
from evsearch.server_runtime import RuntimeCheck


def _until(found, seconds=30.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := found():
            return value
        time.sleep(0.05)
    raise AssertionError("it never happened")


def test_what_was_stopped_is_remembered(tmp_path):
    path = tmp_path / "s" / "stopped.json"
    stops = Stops(path)
    stops.add("check")
    stops.add("index")
    stops.discard("check")
    assert "index" in Stops(path) and "check" not in Stops(path)
    path.write_text("not json")
    assert "index" not in Stops(path)


def test_stop_resume_and_dismiss(tmp_path):
    state = {"running": True, "left": True, "resumed": 0}
    stops = Stops()
    app = FastAPI()
    app.include_router(build_activity_router(stops=stops, jobs=[Job(
        "check", running=lambda: item("check", "Timing") if state["running"] else None,
        stop=lambda: state.update(running=False) is None,
        resume=lambda: state.update(resumed=state["resumed"] + 1),
        stopped_title="Speed check stopped", waiting=lambda: state["left"],
    )]))
    client = TestClient(app)
    line = client.get("/v1/activity").json()["items"][0]
    assert (line["state"], line["can_stop"]) == ("running", True)
    line = client.post("/v1/activity/check/stop").json()["items"][0]
    assert (line["state"], line["title"], line["can_stop"]) == ("stopped", "Speed check stopped", False)
    assert client.post("/v1/activity/check/resume").json()["items"] == []
    assert state["resumed"] == 1
    stops.add("check")
    assert client.post("/v1/activity/check/dismiss").json()["items"] == []
    stops.add("check")
    state["left"] = False  # Done some other way: nothing to resume.
    assert client.get("/v1/activity").json()["items"] == []
    assert "check" not in stops
    assert client.post("/v1/activity/nonsense/stop").status_code == 404


def test_stop_ends_what_the_child_started_too(tmp_path):
    alive = tmp_path / "grandchild"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(alive)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    check = RuntimeCheck([sys.executable, "-c", script], progress_path=tmp_path / "p.json")
    check.start()
    pid = int(_until(lambda: alive.is_file() and alive.read_text()))
    assert check.stop()
    _until(lambda: not check.running)
    assert check.error is None  # Stopped on purpose is not a failure.
    assert not check.stop()
    if sys.platform != "win32":
        def gone():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            with open(f"/proc/{pid}/stat") if os.path.exists("/proc") else open(os.devnull) as stat:
                return " Z " in stat.read()  # Ended, waiting to be collected.
        _until(gone, 10)


def test_an_update_shows_its_download_then_stops_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path / "data"))
    script = tmp_path / "watch.py"
    script.write_text(
        "import json, os, time\n"
        "path = os.environ['EVSEARCH_PROGRESS_FILE']\n"
        "open(path, 'w').write(json.dumps({'label': 'Downloading the model', 'done': 3, 'total': 9}))\n"
        "time.sleep(60)\n"
    )
    folder = tmp_path / "files"
    folder.mkdir()
    config = tmp_path / "watch.json"
    watch_settings.save_watch_config(watch_settings.SavedWatchConfig.from_dict({"folders": [str(folder)]}), config)
    app = create_app(idle_timeout=0, db_path=tmp_path / "i.db", watch_state_dir=tmp_path / "s",
                     watch_config_path=config, watch_command_prefix=[sys.executable, str(script)])
    with TestClient(app, base_url="http://127.0.0.1") as client:
        def items():
            return client.get("/v1/activity").json()["items"]

        assert items() == []
        assert client.post("/v1/watch/run").status_code == 202
        line = _until(lambda: [i for i in items() if i["title"] == "Downloading the model"])[0]
        assert (line["id"], line["done"], line["total"], line["unit"]) == ("index", 3, 9, "bytes")
        client.post("/v1/activity/index/stop")
        line = _until(lambda: [i for i in items() if i["state"] == "stopped"])[0]
        assert line["title"] == "Indexing stopped"
        assert client.get("/v1/watch/run").json()["job"]["state"] == "cancelled"
        client.post("/v1/activity/index/resume")
        _until(lambda: [i for i in items() if i["state"] == "running"])
        client.post("/v1/activity/index/stop")
    assert json.loads((tmp_path / "s" / "stopped.json").read_text()) == ["index"]


def test_an_update_started_elsewhere_is_asked_to_stop(tmp_path):
    db = tmp_path / "i.db"
    watch_settings.start_report(db, roots=[tmp_path], scope="personal", max_minutes=10)
    app = create_app(idle_timeout=0, db_path=db, watch_state_dir=tmp_path / "s",
                     watch_config_path=tmp_path / "watch.json")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        line = client.get("/v1/activity").json()["items"][0]
        assert (line["title"], line["can_stop"]) == ("Updating in the background", True)
        assert client.post("/v1/activity/index/stop").status_code == 200
    assert watch_settings.stop_path(db).is_file()


def test_nothing_to_stop_says_so(tmp_path):
    app = create_app(idle_timeout=0, db_path=tmp_path / "i.db", watch_state_dir=tmp_path / "s",
                     watch_config_path=tmp_path / "watch.json")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for job in ("pytorch", "check", "reranker", "index"):
            assert client.post(f"/v1/activity/{job}/stop").status_code == 409
        assert client.get("/v1/activity").json() == {"items": []}


def test_the_reranker_download_stops_and_starts_again(monkeypatch):
    from evsearch import search_rerank

    class Model:
        model_id, backend = "m", "llama"
        downloaded = False

        def is_downloaded(self):
            return self.downloaded

        def unload(self):
            pass

    model = Model()

    def download(name, *, backend=None):
        while not model.downloaded:
            downloads.report("Downloading the reranker", 1, 2)
            downloads._check_stop()
            time.sleep(0.02)

    monkeypatch.setattr(search_rerank, "download_rerank_model", download)
    monkeypatch.setattr(search_rerank, "save_switch", lambda on: None)
    reranker = search_rerank.SearchReranker(model)
    monkeypatch.setattr(reranker, "unsupported_reason", lambda: None)
    assert not reranker.stop_download()
    reranker.set_enabled(True)
    assert _until(lambda: reranker.progress)["done"] == 1
    assert reranker.stop_download()
    reranker.set_enabled(True)  # Resume, while the stopped one is still winding up.
    assert reranker.downloading and reranker.runs == 2
    model.downloaded = True
    _until(lambda: not reranker.downloading)
    assert reranker.error is None and reranker.progress is None
