"""Weight-free tests for the runtime speed check routes the Get started page uses."""

from __future__ import annotations

import json
import sys
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evsearch import runtime_pick, server_runtime
from evsearch.server_runtime import RuntimeCheck, build_runtime_router, describe

CHOICE = {
    "version": runtime_pick.CHOICE_VERSION,
    "runtime": "llama",
    "reason": "llama.cpp is the best fit for this computer",
    "llama": {"flavor": "vulkan", "device": "AMD Radeon RX 5500 XT"},
    "offer": {"pytorch": True, "torch": "rocm", "gain_percent": 31, "download_gb": 5.2},
}


@pytest.fixture(autouse=True)
def _data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("EVSEARCH_BACKEND", raising=False)
    monkeypatch.setattr(server_runtime, "_not_a_mac", lambda: True)


def _client(command, *, backend="llama", watch_busy=False):
    unloads: list = []
    check = RuntimeCheck(command)
    app = FastAPI()
    app.include_router(build_runtime_router(
        check=check, backend=backend, unload=lambda: unloads.append(1), watch_busy=lambda: watch_busy,
    ))
    return TestClient(app), check, unloads


def _wait(check, seconds=20.0):
    deadline = time.monotonic() + seconds
    while check.running and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not check.running


def test_describe_says_where_it_runs_in_plain_words():
    info = describe(CHOICE, "llama")
    assert info["summary"] == "Runs on AMD Radeon RX 5500 XT with llama.cpp."
    assert info["reason"] == "Llama.cpp is the best fit for this computer."
    assert info["offer"] == {"pytorch": True, "gain_percent": 31, "download_gb": 5.2}
    cpu = describe({**CHOICE, "llama": {"flavor": "cpu"}, "offer": {"pytorch": False}}, "llama")
    assert cpu["summary"] == "Runs on the processor with llama.cpp." and cpu["offer"] is None
    assert describe(None, "llama")["checked"] is False


def test_not_checked_yet():
    client, *_ = _client([sys.executable, "-c", "pass"])
    body = client.get("/v1/runtime").json()
    assert body["supported"] and not body["checked"] and not body["running"] and body["error"] is None


def test_a_check_runs_tune_and_shows_the_saved_pick():
    # Stands in for `evsearch tune --json`: saves the pick and prints it.
    script = (
        "import json,sys; from evsearch import runtime_pick as r; "
        f"c=json.loads({json.dumps(json.dumps(CHOICE))}); r.save_choice(c); print(json.dumps(c))"
    )
    client, check, unloads = _client([sys.executable, "-c", script])
    started = client.post("/v1/runtime/check")
    assert started.status_code == 202 and started.json()["running"] is True
    assert client.post("/v1/runtime/check").status_code == 409
    _wait(check)
    body = client.get("/v1/runtime").json()
    assert body["checked"] and body["error"] is None and not body["restart_needed"]
    assert body["summary"] == "Runs on AMD Radeon RX 5500 XT with llama.cpp."
    # Freed before the check and after it, so the next search loads what it picked.
    assert len(unloads) == 2


def test_a_failed_check_says_why():
    client, check, _ = _client([sys.executable, "-c", "import sys; print('no Vulkan device', file=sys.stderr); sys.exit(1)"])
    client.post("/v1/runtime/check")
    _wait(check)
    assert client.get("/v1/runtime").json()["error"] == "no Vulkan device"


def test_switching_backend_needs_a_restart():
    runtime_pick.save_choice({**CHOICE, "runtime": "torch", "torch": {"device": "NVIDIA GeForce RTX 2060 SUPER"}})
    client, *_ = _client([sys.executable, "-c", "pass"], backend="llama")
    body = client.get("/v1/runtime").json()
    assert body["restart_needed"] and body["summary"] == "Runs on NVIDIA GeForce RTX 2060 SUPER with PyTorch."


def test_no_check_while_the_index_updates_or_on_a_mac(monkeypatch):
    client, *_ = _client([sys.executable, "-c", "pass"], watch_busy=True)
    assert client.post("/v1/runtime/check").status_code == 409
    client, *_ = _client([sys.executable, "-c", "pass"], backend="mlx")
    assert client.get("/v1/runtime").json()["supported"] is False
    monkeypatch.setattr(server_runtime, "_not_a_mac", lambda: False)
    client, *_ = _client([sys.executable, "-c", "pass"], backend="torch")
    assert client.get("/v1/runtime").json()["supported"] is False
    assert client.post("/v1/runtime/check").status_code == 409
