"""Weight-free tests for picking an engine by hand and adding PyTorch from the app's setup."""

from __future__ import annotations

import json
import sys
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evsearch import engine_common, runtime_pick, server_runtime, torch_install
from evsearch.engine_llama import current_settings
from evsearch.server_runtime import RuntimeCheck, build_runtime_router

CHOICE = {
    "version": runtime_pick.CHOICE_VERSION,
    "runtime": "llama",
    "reason": "llama.cpp is the best fit for this computer",
    "llama": {"flavor": "vulkan", "device": "NVIDIA GeForce RTX 2060 SUPER"},
    "offer": {"pytorch": True, "torch": "cuda", "gain_percent": 31, "download_gb": 5.2},
}
MEASURED = {**CHOICE, "offer": {"pytorch": False}, "gain_percent": 40,
            "torch": {"passed": True, "estimated": False}}


@pytest.fixture(autouse=True)
def _data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("EVSEARCH_BACKEND", raising=False)
    monkeypatch.delenv("EVSEARCH_LLAMA_FLAVOR", raising=False)
    monkeypatch.setattr(server_runtime, "_not_a_mac", lambda: True)
    monkeypatch.setattr(runtime_pick, "_torch_installed", lambda: False)
    monkeypatch.setattr(torch_install, "why_not", lambda choice=None: None)
    monkeypatch.setattr(torch_install, "find_uv", lambda: "uv")


def _client(*, watch_busy=False):
    unloads: list = []
    nothing = [sys.executable, "-c", "print('{}')"]
    check, install = RuntimeCheck(nothing), RuntimeCheck(nothing)
    app = FastAPI()
    app.include_router(build_runtime_router(
        check=check, backend="llama", unload=lambda: unloads.append(1), watch_busy=lambda: watch_busy,
        install=install,
    ))
    return TestClient(app), install


def _wait(job, seconds=30.0):
    deadline = time.monotonic() + seconds
    while job.running and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not job.running


def _saves(choice):
    """A stand-in for the install: saves what `evsearch tune` would after it."""
    script = ("import json; from evsearch import runtime_pick as r; "
              f"r.save_choice(json.loads({json.dumps(json.dumps(choice))}))")
    return [[sys.executable, "-c", script]]


def test_lists_the_engines_with_the_checks_pick_marked():
    runtime_pick.save_choice(CHOICE)
    client, _ = _client()
    body = client.get("/v1/runtime").json()
    assert [(e["id"], e["recommended"], e["installed"]) for e in body["engines"]] == [
        ("llama-gpu", True, True), ("llama-cpu", False, True), ("torch", False, False)]
    assert body["engine"] == "llama-gpu" and body["pytorch"]["can_install"]
    assert body["torch_gain_percent"] is None and body["offer"]["gain_percent"] == 31


def test_no_graphics_card_offers_no_card_engine():
    runtime_pick.save_choice({**CHOICE, "llama": {"flavor": "cpu"}, "offer": {"pytorch": False}})
    client, _ = _client()
    assert [e["id"] for e in client.get("/v1/runtime").json()["engines"]] == ["llama-cpu", "torch"]


def test_a_hand_pick_is_kept_and_used():
    runtime_pick.save_choice(CHOICE)
    client, _ = _client()
    body = client.put("/v1/runtime/engine", json={"engine": "llama-cpu"}).json()
    assert body["engine"] == "llama-cpu" and not body["restart_needed"]
    assert body["summary"] == "Runs with llama.cpp on the processor."
    assert current_settings()["flavor"] == "cpu" and current_settings()["gpu"] is False
    # A later check saves its own result; the pick still wins.
    runtime_pick.save_choice(CHOICE)
    assert current_settings()["flavor"] == "cpu"
    # Picking what the check picked goes back to following it.
    client.put("/v1/runtime/engine", json={"engine": "llama-gpu"})
    assert runtime_pick.load_pick() is None and current_settings()["flavor"] == "vulkan"


def test_a_hand_pick_chooses_the_backend(monkeypatch):
    monkeypatch.setattr(engine_common, "_available", lambda name: name == "torch")
    monkeypatch.setattr(engine_common, "_llama_supported", lambda: True)
    monkeypatch.setattr(sys, "platform", "linux")
    runtime_pick.save_pick("llama-gpu")
    assert engine_common.select_backend() == "llama"
    runtime_pick.save_pick("torch")
    assert engine_common.select_backend() == "torch"


def test_bad_picks_are_refused():
    client, _ = _client()
    assert client.put("/v1/runtime/engine", json={"engine": "magic"}).status_code == 400
    assert client.put("/v1/runtime/engine", json={"engine": "torch"}).status_code == 409
    assert runtime_pick.load_pick() is None
    busy, _ = _client(watch_busy=True)
    assert busy.put("/v1/runtime/engine", json={"engine": "llama-cpu"}).status_code == 409


def test_adding_pytorch_switches_to_it(monkeypatch):
    runtime_pick.save_choice(CHOICE)
    monkeypatch.setattr(torch_install, "commands", lambda uv: _saves(MEASURED))
    client, install = _client()
    started = client.post("/v1/runtime/pytorch")
    assert started.status_code == 202 and started.json()["pytorch"]["installing"]
    _wait(install)
    monkeypatch.setattr(runtime_pick, "_torch_installed", lambda: True)
    body = client.get("/v1/runtime").json()
    assert body["pytorch"]["error"] is None and body["engine"] == "torch"
    assert body["restart_needed"] and body["torch_gain_percent"] == 40


def test_pytorch_that_fails_its_check_is_not_picked(monkeypatch):
    monkeypatch.setattr(torch_install, "commands",
                        lambda uv: _saves({**MEASURED, "torch": {"passed": False, "estimated": False}}))
    client, install = _client()
    client.post("/v1/runtime/pytorch")
    _wait(install)
    assert "accuracy check" in client.get("/v1/runtime").json()["pytorch"]["error"]
    assert runtime_pick.load_pick() is None


def test_a_failed_install_says_why(monkeypatch):
    broken = [[sys.executable, "-c", "raise SystemExit('No space left on device')"]]
    monkeypatch.setattr(torch_install, "commands", lambda uv: broken)
    client, install = _client()
    client.post("/v1/runtime/pytorch")
    _wait(install)
    assert client.get("/v1/runtime").json()["pytorch"]["error"] == "No space left on device"


def test_why_pytorch_cannot_be_added(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(torch_install, "compiled_executable", lambda: "/app/evsearch")
    monkeypatch.setattr(sys, "platform", "linux")
    assert "ready-made download" in torch_install.why_not()
    monkeypatch.setattr(torch_install, "compiled_executable", lambda: None)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(sys, "prefix", "/venv")
    assert "AMD" in torch_install.why_not({"llama": {"device": "AMD Radeon RX 5500 XT"}})
    monkeypatch.setattr(torch_install, "find_uv", lambda: "uv")
    assert torch_install.why_not(CHOICE) is None


def test_the_install_command_only_adds_to_this_python():
    install, check = torch_install.commands("/bin/uv", "/venv/bin/python")
    assert install[:5] == ["/bin/uv", "pip", "install", "--python", "/venv/bin/python"]
    assert "--torch-backend" in install and not {"--upgrade", "--reinstall", "-U"} & set(install)
    assert check[:2] == ["/venv/bin/python", "-c"] and check[2].startswith("import torch, torchvision")


def test_a_pytorch_add_cut_short_is_installed_over_and_not_counted(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path / "data"))
    torch_install.mark_started()
    assert runtime_pick._torch_installed() is False
    install, _ = torch_install.commands("uv", "python")
    assert install.count("--reinstall-package") == 2
    torch_install.mark_done()
    assert "--reinstall-package" not in torch_install.commands("uv", "python")[0]
