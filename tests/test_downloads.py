"""Downloads that stop and carry on, against a small local file server."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evsearch import downloads

DATA = bytes(range(256)) * 16384  # 4 MB
SHA = hashlib.sha256(DATA).hexdigest()


class Files(BaseHTTPRequestHandler):
    ranges = True
    asked: list = []

    def do_GET(self):
        start = 0
        wanted = self.headers.get("range")
        Files.asked.append(wanted)
        if wanted and Files.ranges:
            start = int(wanted.removeprefix("bytes=").rstrip("-"))
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("content-length", str(len(DATA) - start))
        self.end_headers()
        self.wfile.write(DATA[start:])

    def log_message(self, *args):
        pass


@pytest.fixture
def url(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(downloads.ENV_VAR, raising=False)
    Files.ranges, Files.asked = True, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/model.gguf"
    server.shutdown()


def _stopped_halfway(url, dest):
    cancel = threading.Event()
    seen: list = []

    def on_progress(progress):
        seen.append(progress)
        if progress:
            cancel.set()  # Stop after the first report.

    with downloads.reporting(on_progress, cancel), pytest.raises(downloads.Stopped):
        downloads.fetch(url, dest, label="Downloading the model", sha256=SHA, size=len(DATA))
    return seen


def test_a_stopped_download_keeps_what_arrived_and_asks_only_for_the_rest(url, tmp_path):
    dest = tmp_path / "model.gguf"
    seen = _stopped_halfway(url, dest)
    assert not dest.exists()
    assert seen[0] == {"label": "Downloading the model", "done": 0, "total": len(DATA)}
    assert seen[-1] == {}  # Nothing is downloading any more.
    have = (tmp_path / "model.gguf.part").stat().st_size
    assert 0 < have < len(DATA)

    downloads.fetch(url, dest, label="Downloading the model", sha256=SHA, size=len(DATA))
    assert dest.read_bytes() == DATA
    assert Files.asked == [None, f"bytes={have}-"]
    assert not (tmp_path / "model.gguf.part").exists()


def test_a_server_without_ranges_sends_it_all_again(url, tmp_path):
    Files.ranges = False
    (tmp_path / "f.part").write_bytes(DATA[:100])
    downloads.fetch(url, tmp_path / "f", label="x", sha256=SHA, size=len(DATA))
    assert (tmp_path / "f").read_bytes() == DATA


def test_a_damaged_part_is_thrown_away(url, tmp_path):
    (tmp_path / "f.part").write_bytes(b"x" * 100)
    downloads.fetch(url, tmp_path / "f", label="x", sha256=SHA, size=len(DATA))
    assert (tmp_path / "f").read_bytes() == DATA
    assert Files.asked == ["bytes=100-", None]


def test_the_wrong_file_is_refused(url, tmp_path):
    with pytest.raises(RuntimeError, match="checksum"):
        downloads.fetch(url, tmp_path / "f", label="x", sha256="0" * 64, size=len(DATA))
    assert not (tmp_path / "f").exists() and not (tmp_path / "f.part").exists()


def test_a_finished_file_is_not_fetched_again(url, tmp_path):
    (tmp_path / "f").write_bytes(DATA)
    downloads.fetch(url, tmp_path / "f", label="x", sha256=SHA, size=len(DATA))
    assert Files.asked == []


def test_a_child_process_writes_its_progress_to_the_file_it_was_given(url, tmp_path, monkeypatch):
    note = tmp_path / "progress.json"
    monkeypatch.setenv(downloads.ENV_VAR, str(note))
    downloads.report("Downloading llama.cpp", 5, 10)
    assert downloads.read_progress(note) == {"label": "Downloading llama.cpp", "done": 5, "total": 10}
    downloads.fetch(url, tmp_path / "f", label="x", size=len(DATA))
    assert downloads.read_progress(note) == {}


def test_a_librarys_own_download_is_measured_by_its_folder(tmp_path):
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "a").write_bytes(b"12345")
    seen: list = []
    with downloads.reporting(seen.append, threading.Event()), downloads.watching(tmp_path, "Downloading the model"):
        pass
    assert seen == [{"label": "Downloading the model", "done": 5, "total": None}, {}]


def test_a_token_is_not_passed_on_to_another_host():
    import urllib.request

    handler = downloads._Redirects()
    asked = urllib.request.Request("https://hub.example/m", headers={"authorization": "Bearer x", "range": "bytes=5-"})

    def redirect(to):
        return handler.redirect_request(asked, None, 302, "Found", {}, to)

    assert not redirect("https://cdn.example/m").has_header("Authorization")
    assert redirect("https://cdn.example/m").has_header("Range")
    assert redirect("https://hub.example/other").has_header("Authorization")
