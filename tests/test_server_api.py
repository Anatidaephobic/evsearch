"""Weight-free tests for the HTTP search, folder-note, thumbnail and Watch endpoints."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evsearch import watch_settings
from evsearch.cli import main
from evsearch.server import create_app
from evsearch.server_watch import WatchJobRunner
from evsearch.store_v2 import ChunkInput, StoreV2
from evsearch.watch_v2 import WatchStats

BASE = "http://127.0.0.1:8174"
DIM = 32


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", str(tmp_path / "interactive.lock"))
    monkeypatch.setenv("EVSEARCH_WATCH_CONFIG", str(tmp_path / "watch_config.json"))


def _basis(idx: int = 0) -> np.ndarray:
    v = np.zeros((DIM,), dtype=np.float32)
    v[idx] = 1.0
    return v


def _near(base: np.ndarray, cos: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=base.shape)
    noise -= np.dot(noise, base) * base
    noise /= np.linalg.norm(noise)
    vec = cos * base + np.sqrt(1.0 - cos * cos) * noise
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _png(path: Path, color=(200, 30, 30), size=(64, 48)) -> Path:
    from PIL import Image

    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _add_file(store, dir_id, path, kind, scope, chunks, ino):
    fid = store.upsert_file(dir_id=dir_id, path=str(path), dev=1, ino=ino, mtime=1.0, size=10, kind=kind, scope=scope)
    store.replace_file_chunks(fid, chunks)


def _seed(db_path: Path, root: Path, model_id: str) -> dict[str, Path]:
    """A small index: background notes, a design doc, a photo, a PDF page and a video frame."""
    q = _basis(0)
    root.mkdir(parents=True, exist_ok=True)
    photo = _png(root / "photo.png")
    paths = {"photo": photo, "design": root / "design.md", "pdf": root / "scan.pdf", "video": root / "clip.mp4",
             "code": root / "app.py"}
    paths["design"].write_text("design notes")
    paths["pdf"].write_bytes(b"%PDF-1.4 placeholder")
    paths["video"].write_bytes(b"not really a video")
    paths["code"].write_text("print('hi')")
    with StoreV2(db_path) as store:
        store.ensure_compatible(model_id, DIM)
        store.set_context(root, "Test library")
        d = store.upsert_directory(str(root), "root", scope="personal")
        for i in range(24):
            key = f"bg_{i}"
            store.upsert_vector(key, _near(q, 0.5 + 0.002 * (i - 12), 100 + i), dtype="float16")
            _add_file(store, d, root / f"bg_{i}.md", "doc", "personal",
                      [ChunkInput(0, key, "text", body=f"filler {i}", preview=f"filler {i}")], 1000 + i)
        store.upsert_vector("design_0", _near(q, 0.90, 1), dtype="float16")
        store.upsert_vector("design_1", _near(q, 0.60, 2), dtype="float16")
        _add_file(store, d, paths["design"], "doc", "personal", [
            ChunkInput(0, "design_0", "text", body="Calibration of hybrid ranking", preview="calibration"),
            ChunkInput(1, "design_1", "text", body="Second section", preview="second"),
        ], 2001)
        store.upsert_vector("photo_0", _near(q, 0.85, 3), dtype="float16")
        _add_file(store, d, photo, "image", "personal",
                  [ChunkInput(0, "photo_0", "image", preview="photo.png")], 2002)
        store.upsert_vector("pdf_3", _near(q, 0.84, 4), dtype="float16")
        _add_file(store, d, paths["pdf"], "pdf", "personal",
                  [ChunkInput(0, "pdf_3", "composite_vision", loc_start=3.0, loc_end=3.0, preview="page 3")], 2003)
        store.upsert_vector("video_0", _near(q, 0.83, 5), dtype="float16")
        _add_file(store, d, paths["video"], "video", "personal",
                  [ChunkInput(0, "video_0", "video", loc_start=2.0, loc_end=3.0, preview="clip.mp4 [2s]")], 2004)
        store.upsert_vector("code_0", _near(q, 0.88, 6), dtype="float16")
        _add_file(store, d, paths["code"], "code", "code",
                  [ChunkInput(0, "code_0", "text", body="print calibration", preview="print")], 2005)
    return paths


class _FakeHelper:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def render_pdf_page(self, path, page, out_dir, *, max_edge=2048):
        self.calls.append((Path(path).name, page))
        return _png(Path(out_dir) / "page.png", color=(10, 10, 200))


@pytest.fixture
def api(tmp_path, monkeypatch):
    calls: list = []
    db = tmp_path / "index_v2.db"
    app = create_app(
        idle_timeout=0, db_path=db, watch_state_dir=tmp_path / "state",
        helper_factory=lambda: _FakeHelper(calls),
    )
    paths = _seed(db, tmp_path / "library", app.state.engine.model_id)
    queries: list = []

    def fake_embed_texts(texts, *, task=None, dim=None, **_kw):
        queries.append((list(texts), task, dim))
        return np.stack([_basis(0)[:dim] for _ in texts])

    monkeypatch.setattr(app.state.engine, "embed_texts", fake_embed_texts)
    with TestClient(app, base_url=BASE) as client:
        yield client, app, paths, queries, calls


def test_each_search_logs_its_timing(api, capsys):
    client, *_ = api
    capsys.readouterr()
    assert client.post("/v1/search", json={"query": "calibration", "min_z": 0}).status_code == 200
    lines = [line for line in capsys.readouterr().err.splitlines() if "search " in line]
    assert len(lines) == 1
    assert re.search(r"\] search \d+ ms · query \d+ ms( · loaded the model first)? · 200$", lines[0]), lines[0]


def test_warm_loads_the_model_in_the_background(api):
    client, _app, _paths, queries, _ = api
    r = client.post("/v1/warm")
    assert r.status_code == 202
    for _ in range(200):
        if queries:
            break
        time.sleep(0.02)
    assert queries and queries[-1][1] == "SearchQuery"


def test_only_local_clients_are_served(tmp_path):
    app = create_app(idle_timeout=0, db_path=tmp_path / "none.db")
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/health").json()["api_version"] == "1"
        assert client.get("/health", headers={"host": "localhost:8174"}).status_code == 200
        assert client.get("/health", headers={"host": "[::1]:8174"}).status_code == 200
        assert client.get("/health", headers={"host": "rebind.example:8174"}).status_code == 403
        assert client.get("/health", headers={"origin": "https://example.com"}).status_code == 403
        # An <img> on another site sends no Origin, only Sec-Fetch-Site.
        for site in ("cross-site", "same-site"):
            r = client.get("/v1/thumbnail", params={"path": "/x.jpg"}, headers={"sec-fetch-site": site})
            assert r.status_code == 403
        # Typing the address in the browser itself is fine.
        assert client.get("/health", headers={"sec-fetch-site": "none"}).status_code == 200
        # A browser can't send JSON as a "simple" cross-site request; text/plain is refused.
        r = client.post("/v1/search", content='{"query": "x"}', headers={"content-type": "text/plain"})
        assert r.status_code == 422
    opened = create_app(idle_timeout=0, db_path=tmp_path / "none.db", allowed_hosts=None,
                        allowed_origins=["http://localhost:3000"])
    with TestClient(opened) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health", headers={"origin": "http://localhost:3000"}).status_code == 200


def test_search_returns_ranked_hits_with_notes_and_thumbnails(api):
    client, app, paths, queries, _ = api
    r = client.post("/v1/search", json={"query": "calibration", "top_k": 5, "min_z": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert queries[-1] == (["calibration"], "SearchQuery", DIM)
    assert body["dim"] == DIM and body["count"] == len(body["hits"]) >= 3
    top = body["hits"][0]
    assert top["file_path"] == str(paths["design"]) and top["rank"] == 1
    assert top["file_name"] == "design.md" and top["folder"] == str(paths["design"].parent)
    assert top["exists"] is True and top["chunk_index"] == 0
    assert top["contexts"][0]["description"] == "Test library"
    assert top["thumbnail"] is None and top["thumbnail_url"] is None
    # The code-scope file stays out of a personal search.
    assert str(paths["code"]) not in {h["file_path"] for h in body["hits"]}
    everything = client.post("/v1/search", json={"query": "calibration", "scope": "all", "top_k": 50, "min_z": 0}).json()
    assert str(paths["code"]) in {h["file_path"] for h in everything["hits"]}


def test_search_images_keeps_only_hits_with_a_picture(api):
    client, _app, paths, _q, _ = api
    body = client.post("/v1/search", json={"query": "a red photo", "with_thumbnail_only": True, "top_k": 10, "min_z": 0}).json()
    kinds = {h["file_path"]: h["thumbnail"] for h in body["hits"]}
    assert kinds == {str(paths["photo"]): "image", str(paths["pdf"]): "pdf_page", str(paths["video"]): "video_frame"}
    assert all(h["thumbnail_url"].startswith("/v1/thumbnail?path=") for h in body["hits"])
    only_pdf = client.post("/v1/search", json={"query": "scan", "formats": ["pdf"], "min_z": 0}).json()
    assert [h["file_path"] for h in only_pdf["hits"]] == [str(paths["pdf"])]
    assert only_pdf["hits"][0]["contexts"]


def test_search_errors(api, tmp_path):
    client, app, _paths, _q, _ = api
    assert client.post("/v1/search", json={}).status_code == 400
    assert client.post("/v1/search", json={"query": "x", "top_k": 101}).status_code == 422
    app.state.db_path = tmp_path / "missing.db"
    r = client.post("/v1/search", json={"query": "x"})
    assert r.status_code == 404 and "No index" in r.json()["detail"]


def test_search_refuses_an_index_built_with_another_model(tmp_path, monkeypatch):
    db = tmp_path / "other.db"
    app = create_app(idle_timeout=0, db_path=db)
    _seed(db, tmp_path / "lib", "someone/another-model")
    with TestClient(app, base_url=BASE) as client:
        r = client.post("/v1/search", json={"query": "calibration"})
    assert r.status_code == 409 and "another-model" in r.json()["detail"]


def test_find_similar_uses_the_stored_vector(api):
    client, _app, paths, queries, _ = api
    asked = len(queries)
    r = client.post("/v1/search/similar", json={"path": str(paths["photo"]), "chunk_index": 0, "top_k": 3})
    assert r.status_code == 200, r.text
    hits = r.json()["hits"]
    assert len(queries) == asked  # no model call
    assert hits and str(paths["photo"]) not in {h["file_path"] for h in hits}
    assert hits[0]["contexts"]
    same = client.post("/v1/search/similar", json={
        "path": str(paths["photo"]), "chunk_index": 0, "top_k": 3, "include_same_file": True}).json()
    assert same["hits"][0]["file_path"] == str(paths["photo"])
    missing = client.post("/v1/search/similar", json={"path": str(paths["photo"]), "chunk_index": 9})
    assert missing.status_code == 404


def test_context_and_folder_notes(api, tmp_path):
    client, _app, paths, _q, _ = api
    ctx = client.get("/v1/context", params={"path": str(paths["design"]), "chunk_index": 0, "window": 1}).json()
    assert ctx["found"] is True and ctx["kind"] == "doc"
    assert [c["chunk_index"] for c in ctx["chunks"]] == [0, 1]
    notes = client.get("/v1/contexts").json()["contexts"]
    assert [n["description"] for n in notes] == ["Test library"]

    folder = tmp_path / "library" / "trips"
    folder.mkdir()
    put = client.put("/v1/contexts", json={"path": str(folder), "description": "  Travel plans "})
    assert put.status_code == 200 and put.json() == {"path_prefix": str(folder.resolve()), "description": "Travel plans"}
    assert len(client.get("/v1/contexts").json()["contexts"]) == 2
    assert client.put("/v1/contexts", json={"path": "relative/dir", "description": "x"}).status_code == 400
    assert client.put("/v1/contexts", json={"path": str(folder), "description": " "}).status_code == 400
    assert client.delete("/v1/contexts", params={"path": str(folder)}).status_code == 200
    assert client.delete("/v1/contexts", params={"path": str(folder)}).status_code == 404


def test_thumbnails_for_photos_and_pdf_pages_only_from_the_index(api, tmp_path):
    from PIL import Image

    client, _app, paths, _q, calls = api
    r = client.get("/v1/thumbnail", params={"path": str(paths["photo"]), "chunk_index": 0, "size": 32})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(r.content)) as img:
        assert max(img.size) == 32
    r = client.get("/v1/thumbnail", params={"path": str(paths["pdf"]), "chunk_index": 0})
    assert r.status_code == 200 and calls == [("scan.pdf", 3)]
    client.get("/v1/thumbnail", params={"path": str(paths["pdf"]), "chunk_index": 0})
    assert len(calls) == 1  # served from the cache

    stray = _png(tmp_path / "not_indexed.png")
    assert client.get("/v1/thumbnail", params={"path": str(stray)}).status_code == 404
    assert client.get("/v1/thumbnail", params={"path": str(paths["design"])}).status_code == 404
    # A file that's gone since indexing.
    paths["photo"].unlink()
    assert client.get("/v1/thumbnail", params={"path": str(paths["photo"]), "size": 64}).status_code == 404


def test_heic_photo_thumbnail_and_unreadable_photo(api, tmp_path):
    from _heic_sample import HEIC_BYTES, HEIC_SIZE
    from PIL import Image

    client, app, paths, _q, _ = api
    root = paths["photo"].parent
    heic = root / "IMG_0001.HEIC"
    heic.write_bytes(HEIC_BYTES)
    broken = root / "broken.jpg"
    broken.write_bytes(b"not a photo")
    with StoreV2(app.state.db_path) as store:
        d = store.upsert_directory(str(root), "root", scope="personal")
        for ino, path in ((3001, heic), (3002, broken)):
            store.upsert_vector(f"k_{ino}", _basis(1), dtype="float16")
            _add_file(store, d, path, "image", "personal", [ChunkInput(0, f"k_{ino}", "image", preview=path.name)], ino)
    r = client.get("/v1/thumbnail", params={"path": str(heic), "size": 48})
    assert r.status_code == 200, r.text
    with Image.open(io.BytesIO(r.content)) as img:
        assert img.format == "JPEG" and max(img.size) == 48
        assert img.size[0] / img.size[1] == pytest.approx(HEIC_SIZE[0] / HEIC_SIZE[1], rel=0.05)
    assert client.get("/v1/thumbnail", params={"path": str(broken)}).status_code == 415


def test_video_frame_thumbnail(api, tmp_path):
    cv2 = pytest.importorskip("cv2")
    client, _app, paths, _q, _ = api
    writer = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build can't write mp4v")
    for i in range(25):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    r = client.get("/v1/thumbnail", params={"path": str(paths["video"]), "chunk_index": 0})
    assert r.status_code == 200, r.text
    assert r.content[:2] == b"\xff\xd8"


# --- Watch settings ----------------------------------------------------------------


def test_watch_config_round_trip_and_validation(api, tmp_path):
    client, app, _paths, _q, _ = api
    first = client.get("/v1/watch/config").json()
    assert first["saved"] is False and len(first["config"]["folders"]) == 1
    assert first["path"] == str(tmp_path / "watch_config.json")

    folder = tmp_path / "library"
    secret = folder / "private"
    hidden = folder / ".notes"
    hidden.mkdir()
    payload = {"folders": [str(folder), str(folder)], "deny": [str(secret)], "allow": [str(hidden), str(tmp_path.parent / "elsewhere")],
               "include": ["apps"], "scope": "personal", "max_minutes": 5, "on_battery": True}
    r = client.put("/v1/watch/config", json=payload)
    assert r.status_code == 200, r.text
    saved = r.json()
    assert saved["saved"] is True
    assert saved["config"]["folders"] == [str(folder)]
    assert saved["config"]["max_minutes"] == 5.0
    statuses = {(e["flag"], Path(e["path"]).name): e["status"] for e in saved["rules"]}
    assert statuses[("deny", "private")] == "missing"
    assert statuses[("allow", ".notes")] == "applies"
    assert statuses[("allow", "elsewhere")] == "outside_roots"
    assert json.loads((tmp_path / "watch_config.json").read_text())["version"] == 1
    assert client.get("/v1/watch/config").json()["config"] == saved["config"]

    for bad in ({"folders": []}, {"folders": ["relative"]}, {"folders": [str(folder)], "scope": "work"},
                {"folders": [str(folder)], "include": ["kernel"]}, {"folders": [str(folder)], "max_minutes": -1},
                {"folders": [str(folder)], "allow": [str(secret)], "deny": [str(secret)]},
                {"folders": [str(folder)], "colour": "blue"}):
        assert client.put("/v1/watch/config", json=bad).status_code == 400, bad

    reset = client.delete("/v1/watch/config").json()
    assert reset["saved"] is False and not (tmp_path / "watch_config.json").exists()


def test_report_marks_a_stale_running_report_interrupted(tmp_path):
    db = tmp_path / "x.db"
    report = watch_settings.start_report(db, roots=[tmp_path], scope="personal", max_minutes=1)
    assert watch_settings.read_report(db)["state"] == "running"
    later = time.time() + 60 + watch_settings.RUNNING_GRACE_SECONDS + 5
    assert watch_settings.read_report(db, now=later)["state"] == "interrupted"
    watch_settings.finish_report(db, report, stats={"files_quarantined": 2, "held": True, "hold_reason": "on battery"})
    done = watch_settings.read_report(db, now=later)
    assert done["state"] == "finished" and done["files_indexed"] is None
    assert watch_settings.report_problems(done) == [
        "The last run paused because on battery.", "2 files couldn't be read and were set aside. They're tried again once they change."]


# --- evsearch watch --config and the run report ----------------------------------------


def _write_config(tmp_path: Path, **extra) -> tuple[Path, Path]:
    folder = tmp_path / "watched"
    folder.mkdir(exist_ok=True)
    (folder / "a.txt").write_text("hello there, some words")
    (folder / "b.md").write_text("# notes\nmore words")
    cfg = tmp_path / "watch_config.json"
    watch_settings.save_watch_config(watch_settings.SavedWatchConfig.from_dict({"folders": [str(folder)], **extra}), cfg)
    return cfg, folder


def test_cli_watch_reads_saved_settings(tmp_path, capsys):
    cfg, folder = _write_config(tmp_path, deny=[str(tmp_path / "watched" / "b.md")], max_minutes=3, scope="code")
    common = ["watch", "--db", str(tmp_path / "i.db"), "--state-dir", str(tmp_path / "s"), "--dry-run", "--json"]
    assert main([*common, "--config", str(cfg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["roots"] == [str(folder)] and out["scope"] == "code" and out["max_minutes"] == 3.0
    assert out["config_path"] == str(cfg)
    assert out["deny"] == [str(folder / "b.md")] and out["files_discovered"] == 1

    other = tmp_path / "other"
    other.mkdir()
    assert main([*common, "--config", str(cfg), "--scope", "personal", str(other)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["roots"] == [str(other)] and out["scope"] == "personal"

    # The bare flag reads the default settings file (EVSEARCH_WATCH_CONFIG in these tests).
    assert main([*common, "--config"]) == 0
    assert json.loads(capsys.readouterr().out)["roots"] == [str(folder)]
    assert main([*common, "--config", str(tmp_path / "nope.json")]) == 2
    assert "No saved Watch settings" in capsys.readouterr().err


def test_cli_watch_setup_carries_the_config_flag(tmp_path, capsys):
    cfg, folder = _write_config(tmp_path)
    assert main(["watch", "--setup", "--dry-run", "--json", "--db", str(tmp_path / "i.db"), "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "--config" in out and str(cfg).replace("\\", "\\\\") in out
    plan = json.loads(out)
    assert plan.get("watch_paths", []) == []


def test_cli_watch_writes_the_run_report(tmp_path, monkeypatch, capsys):
    from evsearch import watch_v2

    cfg, folder = _write_config(tmp_path)
    db = tmp_path / "i.db"
    seen = {}

    def fake_slice(config, **_kw):
        seen["report"] = watch_settings.read_report(db)
        return WatchStats(files_scanned=2, chunks_embedded_pass1=4, phase_order=["text"])

    monkeypatch.setattr(watch_v2, "run_watch_slice", fake_slice)
    monkeypatch.setenv("EVSEARCH_WATCH_TRIGGER", "schedule")
    assert main(["watch", "--json", "--db", str(db), "--state-dir", str(tmp_path / "s"), "--config", str(cfg)]) == 0
    capsys.readouterr()
    assert seen["report"]["state"] == "running" and seen["report"]["trigger"] == "schedule"
    report = watch_settings.read_report(db)
    assert report["state"] == "finished" and report["stats"]["files_scanned"] == 2
    assert report["roots"] == [str(folder)] and report["config_path"] == str(cfg)

    def broken(config, **_kw):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(watch_v2, "run_watch_slice", broken)
    with pytest.raises(RuntimeError):
        main(["watch", "--json", "--db", str(db), "--state-dir", str(tmp_path / "s"), "--config", str(cfg)])
    report = watch_settings.read_report(db)
    assert report["state"] == "failed" and report["error"] == "RuntimeError: disk on fire"
    assert watch_settings.report_problems(report) == ["The last run failed: RuntimeError: disk on fire"]


# --- Watch status and runs over HTTP ------------------------------------------------


def _wait_for_job(client, timeout=180.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get("/v1/watch/run").json()["job"]
        if job and job["state"] != "running":
            return job
        time.sleep(0.2)
    raise AssertionError("Watch job did not finish")


def test_dry_run_through_the_server_uses_the_real_cli(tmp_path):
    cfg, folder = _write_config(tmp_path)
    app = create_app(idle_timeout=0, db_path=tmp_path / "i.db", watch_state_dir=tmp_path / "s",
                     watch_config_path=cfg)
    with TestClient(app, base_url=BASE) as client:
        started = client.post("/v1/watch/run", json={"dry_run": True})
        assert started.status_code == 202 and started.json()["job"]["state"] == "running"
        job = _wait_for_job(client)
        assert job["state"] == "finished", job
        assert job["dry_run"] is True and job["result"]["files_discovered"] == 2
        assert job["result"]["roots"] == [str(folder)]
        # A dry run leaves no index and no run report behind.
        assert not (tmp_path / "i.db").exists()
        assert client.get("/v1/watch/summary").json()["state"] == "never_run"


_FAKE_CLI = textwrap.dedent('''
    import json, sys, time
    from pathlib import Path
    from evsearch import watch_settings

    args = sys.argv[1:]
    Path(args[args.index("--db") + 1] + ".args.json").write_text(json.dumps(args))
    db = Path(args[args.index("--db") + 1])
    mode = Path(sys.argv[0]).with_suffix(".mode").read_text().strip()
    report = watch_settings.start_report(db, roots=[Path("/w")], scope="personal", max_minutes=10)
    if mode == "sleep":
        time.sleep(60)
    if mode == "fail":
        print("Error: the index uses another model", file=sys.stderr)
        sys.exit(2)
    stats = {"files_scanned": 3, "chunks_embedded_pass1": 7, "files_quarantined": 1, "timed_out_slice": False}
    if mode.startswith("held"):
        # "held2" pauses for battery on the first two runs, then gets through; "held" always pauses.
        runs = Path(str(db) + ".runs")
        count = int(runs.read_text()) + 1 if runs.exists() else 1
        runs.write_text(str(count))
        if count <= int(mode[4:] or 10**9):
            stats = {"files_scanned": 0, "chunks_embedded_pass1": 0, "files_quarantined": 0, "held": True,
                     "hold_reason": "thermal=nominal,low_power=False,on_battery=True,cpu_busy_fraction=0.1"}
    watch_settings.finish_report(db, report, stats=stats)
    print(json.dumps(stats))
''')


@pytest.fixture
def fake_watch(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(_FAKE_CLI)
    mode = script.with_suffix(".mode")
    db = tmp_path / "index_v2.db"
    app = create_app(idle_timeout=0, db_path=db, watch_state_dir=tmp_path / "s",
                     watch_command_prefix=[sys.executable, str(script)])
    unloads = []
    app.state.engine.unload = lambda **kw: unloads.append(kw)
    with TestClient(app, base_url=BASE) as client:
        yield client, mode, db, unloads


def test_run_now_status_and_widget_summary(fake_watch, tmp_path):
    client, mode, db, unloads = fake_watch
    mode.write_text("ok")
    summary = client.get("/v1/watch/summary").json()
    catch_up = summary.pop("catch_up")
    assert summary == {"state": "never_run", "files_indexed": None, "last_run": None, "waiting": None, "problems": []}
    assert catch_up["mode"] == "overnight" and catch_up["overnight_hours"] == [1, 7]
    assert catch_up["backlog"] is True and catch_up["still_finding_files"] is True
    assert catch_up["estimate_minutes"] is None and catch_up["files_waiting"] == 0
    assert client.post("/v1/watch/run").status_code == 202
    job = _wait_for_job(client)
    assert job["state"] == "finished" and job["result"]["chunks_embedded_pass1"] == 7
    assert unloads, "the server frees its own weights before a run"
    args = json.loads(Path(str(db) + ".args.json").read_text())
    assert args[:2] == ["watch", "--json"] and "--dry-run" not in args and "--config" not in args

    summary = client.get("/v1/watch/summary").json()
    assert summary["state"] == "idle"
    assert summary["last_run"]["trigger"] == "server" and summary["last_run"]["files_scanned"] == 3
    assert summary["problems"] == ["1 file couldn't be read and was set aside. They're tried again once they change."]

    status = client.get("/v1/watch/status").json()
    assert status["running"] is False and status["last_run"]["state"] == "finished"
    assert status["index"] == {"db_path": str(db.resolve()), "exists": False}
    assert status["job"]["id"] == job["id"]
    assert status["folders"][0]["files_indexed"] == 0


def test_run_now_passes_saved_settings_and_index_identity(fake_watch, tmp_path):
    client, mode, db, _ = fake_watch
    mode.write_text("ok")
    with StoreV2(db) as store:
        store.ensure_compatible("org/model-x", 128)
    folder = tmp_path / "docs"
    folder.mkdir()
    assert client.put("/v1/watch/config", json={"folders": [str(folder)]}).status_code == 200
    client.post("/v1/watch/run", json={"dry_run": False})
    _wait_for_job(client)
    args = json.loads(Path(str(db) + ".args.json").read_text())
    assert args[args.index("--config") + 1] == str(tmp_path / "watch_config.json")
    assert args[args.index("--model") + 1] == "org/model-x" and args[args.index("--dim") + 1] == "128"
    status = client.get("/v1/watch/status").json()
    assert status["config_saved"] is True and status["folders"] == [
        {"path": str(folder), "exists": True, "files_indexed": 0, "reaches": []}]
    assert status["index"]["exists"] is True and status["index"]["files"] == 0


def test_one_run_at_a_time_cancel_and_failure(fake_watch):
    client, mode, db, _ = fake_watch
    mode.write_text("sleep")
    assert client.post("/v1/watch/run").status_code == 202
    deadline = time.monotonic() + 60
    while watch_settings.read_report(db) is None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert client.post("/v1/watch/run").status_code == 409
    assert client.post("/v1/watch/run", json={"dry_run": True}).status_code == 409
    assert client.get("/v1/watch/summary").json()["state"] == "running"
    assert client.post("/v1/watch/run/cancel").status_code == 200
    assert _wait_for_job(client)["state"] == "cancelled"
    assert client.post("/v1/watch/run/cancel").status_code == 404
    # The stopped child couldn't close its report, so the server did.
    report = watch_settings.read_report(db)
    assert report["state"] == "cancelled" and report["finished_at"]
    assert client.get("/v1/watch/summary").json()["state"] == "idle"

    mode.write_text("fail")
    client.post("/v1/watch/run")
    job = _wait_for_job(client)
    assert job["state"] == "failed" and job["error"] == "Error: the index uses another model"
    assert job["exit_code"] == 2
    problems = client.get("/v1/watch/summary").json()["problems"]
    assert "The last run started here failed: Error: the index uses another model" in problems
    report = watch_settings.read_report(db)
    assert report["state"] == "failed" and report["error"] == "Error: the index uses another model"


def test_the_log_names_the_app_that_starts_or_stops_an_update(fake_watch, capsys):
    client, mode, _, _ = fake_watch
    mode.write_text("sleep")
    capsys.readouterr()
    assert client.post("/v1/watch/run", headers={"user-agent": "evsearch-launcher/0.1.0"}).status_code == 202
    assert client.post("/v1/watch/run/cancel", headers={"user-agent": "Raycast/1.0"}).status_code == 200
    _wait_for_job(client)
    err = capsys.readouterr().err
    assert re.search(r"\] start update from evsearch-launcher/0\.1\.0 · 202", err), err
    assert re.search(r"\] stop update from Raycast/1\.0 · 200", err), err


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no polite stop to ignore")
def test_stop_ends_a_run_that_ignores_the_polite_stop(tmp_path):
    runner = WatchJobRunner()
    runner.stop_grace_seconds = 0.3
    ready = tmp_path / "ready"
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').close()\n"
        "time.sleep(60)\n"
    )
    runner.start([sys.executable, "-c", script, str(ready)], dry_run=False)
    deadline = time.monotonic() + 30
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready.exists()
    t0 = time.monotonic()
    assert runner.cancel() is not None
    while runner.current().state == "running" and time.monotonic() - t0 < 20:
        time.sleep(0.02)
    assert runner.current().state == "cancelled"
    assert time.monotonic() - t0 < 10


def _wait_for_state(client, state, timeout=60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get("/v1/watch/run").json()["job"]
        if job and job["state"] == state:
            return job
        time.sleep(0.05)
    raise AssertionError(f"Watch job never reached {state}")


def test_a_held_server_run_waits_and_resumes_by_itself(fake_watch):
    client, mode, db, _ = fake_watch
    client.app.state.watch_runner._backoff = (0.3, 0.3)
    mode.write_text("held2")
    assert client.post("/v1/watch/run").status_code == 202
    waiting = _wait_for_state(client, "waiting")
    assert waiting["will_resume"] is True and waiting["resume_at"]
    assert waiting["waiting_reason"] == "the computer is on battery"
    summary = client.get("/v1/watch/summary").json()
    if summary["state"] == "waiting":  # It may already be on its next try.
        assert summary["waiting"]["reason"] == "the computer is on battery"
        assert any(line.startswith("Watch is waiting to resume because the computer is on battery.")
                   for line in summary["problems"])
    job = _wait_for_state(client, "finished")
    assert job["attempts"] == 3 and job["result"]["chunks_embedded_pass1"] == 7
    assert job["will_resume"] is False and job["resume_at"] is None and job["gave_up"] is False
    summary = client.get("/v1/watch/summary").json()
    assert summary["state"] == "idle" and summary["waiting"] is None


def test_a_waiting_run_can_be_cancelled_resumed_now_and_stops_with_the_server(fake_watch, tmp_path):
    client, mode, db, _ = fake_watch
    runner = client.app.state.watch_runner
    runner._backoff = (3600.0,)
    mode.write_text("held")
    client.post("/v1/watch/run")
    first = _wait_for_state(client, "waiting")
    # Only one run at a time: a dry run waits its turn, Run Now means try again now.
    assert client.post("/v1/watch/run", json={"dry_run": True}).status_code == 409
    again = client.post("/v1/watch/run")
    assert again.status_code == 202 and again.json()["job"]["id"] == first["id"]
    deadline = time.monotonic() + 60
    while client.get("/v1/watch/run").json()["job"]["attempts"] < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    _wait_for_state(client, "waiting")
    cancelled = client.post("/v1/watch/run/cancel").json()["job"]
    assert cancelled["state"] == "cancelled" and cancelled["resume_at"] is None
    assert client.post("/v1/watch/run/cancel").status_code == 404
    assert client.get("/v1/watch/summary").json()["state"] == "idle"

    # A run still waiting when the server stops ends with it.
    script = tmp_path / "fake_cli.py"
    app = create_app(idle_timeout=0, db_path=tmp_path / "j.db", watch_command_prefix=[sys.executable, str(script)])
    with TestClient(app, base_url=BASE) as other:
        app.state.watch_runner._backoff = (3600.0,)
        other.post("/v1/watch/run")
        _wait_for_state(other, "waiting")
    assert app.state.watch_runner.current().state == "cancelled"


def test_a_held_run_gives_up_after_a_day():
    clock = [0.0]
    runner = WatchJobRunner(backoff=(0.05,), give_up_after=100.0, clock=lambda: clock[0])
    job = runner.start([sys.executable, "-c", (
        "import json; print(json.dumps({'held': True, 'hold_reason': 'thermal=serious,low_power=False,on_battery=False'}))"
    )], dry_run=False)
    deadline = time.monotonic() + 60
    while job.attempts < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    clock[0] = 200.0
    while job.state != "finished" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert job.state == "finished" and job.gave_up and job.waiting_reason == "the computer is too hot"
    runner.close()


def test_server_stops_its_run_on_shutdown(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(_FAKE_CLI)
    script.with_suffix(".mode").write_text("sleep")
    app = create_app(idle_timeout=0, db_path=tmp_path / "i.db", watch_command_prefix=[sys.executable, str(script)])
    with TestClient(app, base_url=BASE) as client:
        client.post("/v1/watch/run")
    job = app.state.watch_runner.current()
    assert job is not None and job.state == "cancelled"


def test_file_counts_skip_folder_summaries(fake_watch, tmp_path):
    """Watch adds a ".folder_gist" row for a folder of pictures; it isn't a file."""
    client, _mode, db, _ = fake_watch
    folder = tmp_path / "pictures"
    folder.mkdir()
    with StoreV2(db) as store:
        store.ensure_compatible("org/model-x", 128)
        d = store.upsert_directory(str(folder), "pictures", scope="personal")
        for i, name in enumerate(["a.png", "b.png"]):
            store.upsert_file(dir_id=d, path=folder / name, dev=1, ino=10 + i, mtime=1.0, size=1, kind="image")
        store.upsert_file(dir_id=d, path=folder / ".folder_gist", dev=-1, ino=-d, mtime=0.0, size=2, kind="folder")
    assert client.put("/v1/watch/config", json={"folders": [str(folder)]}).status_code == 200
    assert client.get("/v1/watch/summary").json()["files_indexed"] == 2
    status = client.get("/v1/watch/status").json()
    assert status["index"]["files"] == 2
    assert status["folders"] == [{"path": str(folder), "exists": True, "files_indexed": 2, "reaches": []}]
    assert status["left_out"] == {"system": 0, "apps": 0}


def _folder_alias(tmp_path: Path, target: Path) -> Path:
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this system can't make a folder link without extra rights")
    return alias


def test_paths_through_a_folder_link_find_the_indexed_file(api, tmp_path):
    """Like /tmp and /private/tmp on macOS: a linked spelling finds the file Watch stored."""
    client, _app, paths, _q, _calls = api
    alias = _folder_alias(tmp_path, tmp_path / "library")
    photo = alias / paths["photo"].name
    r = client.get("/v1/thumbnail", params={"path": str(photo), "chunk_index": 0, "size": 32})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    ctx = client.get("/v1/context", params={"path": str(alias / "design.md"), "chunk_index": 0}).json()
    assert ctx["found"] is True and ctx["path"] == str(paths["design"]) and ctx["chunks"]
    assert ctx["contexts"]  # The folder note is found under the stored spelling.
    similar = client.post("/v1/search/similar", json={"path": str(photo), "chunk_index": 0, "top_k": 3})
    assert similar.status_code == 200 and similar.json()["path"] == str(paths["photo"])
    assert str(paths["photo"]) not in {h["file_path"] for h in similar.json()["hits"]}


def test_path_spellings_still_refuse_files_outside_the_index(api, tmp_path):
    client, _app, paths, _q, _calls = api
    alias = _folder_alias(tmp_path, tmp_path / "library")
    stray = _png(tmp_path / "library" / "stray.png")  # In an indexed folder, but never indexed.
    assert client.get("/v1/thumbnail", params={"path": str(alias / stray.name)}).status_code == 404
    assert client.get("/v1/thumbnail", params={"path": str(stray)}).status_code == 404
    outside = _png(tmp_path / "outside.png")
    link = tmp_path / "library" / "link.png"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("this system can't make a file link without extra rights")
    assert client.get("/v1/thumbnail", params={"path": str(link)}).status_code == 404
    assert client.get("/v1/context", params={"path": str(link), "chunk_index": 0}).json()["found"] is False
    r = client.post("/v1/search/similar", json={"path": str(alias / "link.png"), "chunk_index": 0})
    assert r.status_code == 404


def test_background_updates_save_the_folders_first(api, tmp_path, monkeypatch):
    from evsearch import background

    client, *_ = api
    calls: list = []
    monkeypatch.setattr(background, "status", lambda: {"supported": True, "enabled": False})
    monkeypatch.setattr(background, "enable", lambda **kw: calls.append(kw) or {"supported": True, "enabled": True})
    monkeypatch.setattr(background, "disable", lambda: {"supported": True, "enabled": False})
    assert client.get("/v1/watch/background").json() == {"supported": True, "enabled": False}
    folder = tmp_path / "docs"
    folder.mkdir()
    # Unsaved default folders are saved first, since the scheduled runs read the saved file.
    assert client.put("/v1/watch/background", json={"enabled": True}).json()["enabled"] is True
    assert (tmp_path / "watch_config.json").is_file()
    client.put("/v1/watch/config", json={"folders": [str(folder)]})
    client.put("/v1/watch/background", json={"enabled": True})
    assert calls[-1]["config_path"] == tmp_path / "watch_config.json"
    assert client.put("/v1/watch/background", json={"enabled": False}).json()["enabled"] is False


def test_a_small_index_ranks_everything_unless_asked(api, monkeypatch):
    client, *_ = api
    everything = client.post("/v1/search", json={"query": "calibration", "scope": "all", "min_z": 0}).json()
    default = client.post("/v1/search", json={"query": "calibration", "scope": "all"}).json()
    assert default["count"] == everything["count"] > 0
    # An explicit gate still applies, and a big index keeps the default gate.
    strict = client.post("/v1/search", json={"query": "calibration", "scope": "all", "min_z": 50}).json()
    assert strict["count"] < everything["count"]
    from evsearch import ranking_v2
    monkeypatch.setattr(ranking_v2, "SMALL_INDEX_CHUNKS", 0)
    gated = client.post("/v1/search", json={"query": "calibration", "scope": "all"}).json()
    assert gated["count"] < everything["count"]


def test_no_index_run_while_the_speed_check_goes(api):
    client, app, *_ = api
    app.state.runtime_check.running = True
    try:
        response = client.post("/v1/watch/run", json={})
        assert response.status_code == 409 and "speed check" in response.json()["detail"]
    finally:
        app.state.runtime_check.running = False


def test_no_warm_up_while_the_speed_check_goes(api):
    client, app, _paths, queries, _calls = api
    app.state.runtime_check.running = True
    try:
        client.post("/v1/warm")
        time.sleep(0.3)
        assert queries == []
    finally:
        app.state.runtime_check.running = False
    client.post("/v1/warm")
    deadline = time.monotonic() + 5
    while not queries and time.monotonic() < deadline:
        time.sleep(0.05)
    assert queries and queries[0][0] == ["warm up"]
