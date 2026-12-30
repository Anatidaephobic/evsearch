"""Downloading a model must not send usage data.

A stand-in for the Hugging Face Hub, on localhost, records what a real download sends. The file is
offered through Xet so that hf_xet, which sends its own report after every transfer, runs too.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("hf_xet")

# Anything set on this machine that would switch reporting off (or downloads off) by itself.
_CLEARED = (
    "DISABLE_TELEMETRY",
    "DO_NOT_TRACK",
    "HF_HUB_DISABLE_TELEMETRY",
    "HF_HUB_DISABLE_XET",
    "HF_HUB_OFFLINE",
    "HF_TOKEN",
    "HF_XET_TELEMETRY_ENABLED",
    "TRANSFORMERS_OFFLINE",
)

_DOWNLOAD = """
from huggingface_hub import hf_hub_download
try:
    hf_hub_download("org/model", "weights.bin")
except Exception:
    pass  # the stand-in has no file contents to hand out; the requests are what matter
"""


class _Hub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.server.requests.append((self.path, self.headers.get("User-Agent", "")))
        base = f"http://127.0.0.1:{self.server.server_port}"
        status, headers, body = 404, {}, b""
        if "/resolve/" in self.path:
            status, body = 200, b"hello"
            headers = {
                "X-Repo-Commit": "a" * 40,
                "ETag": f'"{"b" * 64}"',
                "X-Xet-Hash": "c" * 64,
                "X-Xet-Refresh-Route": f"{base}/token",
            }
        elif self.path == "/token":
            expires = int(time.time()) + 3600
            status = 200
            headers = {
                "X-Xet-Cas-Url": base,
                "X-Xet-Access-Token": "token",
                "X-Xet-Token-Expiration": str(expires),
            }
            body = json.dumps({"casUrl": base, "accessToken": "token", "exp": expires}).encode()
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_HEAD = do_POST = _handle


@pytest.fixture
def hub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _download(hub, tmp_path, first_line: str, **env) -> list[tuple[str, str]]:
    clean = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in _CLEARED and not name.upper().endswith("_PROXY")
    }
    clean.update(
        HF_ENDPOINT=f"http://127.0.0.1:{hub.server_port}",
        HF_HOME=str(tmp_path / "hf"),
        HF_XET_CLIENT_RETRY_MAX_ATTEMPTS="1",
        AI_AGENT="test-agent",  # reported to the Hub only when telemetry is on
        **env,
    )
    subprocess.run(
        [sys.executable, "-c", first_line + _DOWNLOAD], env=clean, check=True, timeout=120
    )
    return list(hub.requests)


def test_the_stand_in_sees_reports_without_evsearch(hub, tmp_path):
    # If this stops passing, the libraries report some other way and the test below proves nothing.
    requests = _download(hub, tmp_path, "")
    assert any(path.endswith("/telemetry") for path, _ in requests), requests


@pytest.mark.parametrize("user_setting", [{}, {"HF_HUB_DISABLE_TELEMETRY": "0"}])
def test_evsearch_downloads_send_no_usage_data(hub, tmp_path, user_setting):
    requests = _download(hub, tmp_path, "import evsearch\n", **user_setting)
    paths = [path for path, _ in requests]
    assert any("/reconstructions/" in path for path in paths), paths  # hf_xet did run
    assert not [path for path in paths if "telemetry" in path or "agent" in path], paths
    assert not [agent for _, agent in requests if "agent/" in agent or "torch/" in agent]
