"""Reranking inside ordinary search. No weights: the reranker's scoring is stood in for."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evsearch import cli, llama_rerank, llama_runtime, search_rerank
from evsearch.reranker import RerankError
from evsearch.server import create_app
from evsearch.store_v2 import ChunkInput, StoreV2
from test_server_api import BASE, _basis, _seed

QUERY = {"query": "calibration", "min_z": 0, "top_k": 30}


def _score(text: str) -> float:
    """Prefers the background note with the highest number; the design notes come last."""
    return float(text.split()[1]) if text.startswith("filler") else -1.0


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", str(tmp_path / "interactive.lock"))
    db = tmp_path / "index_v2.db"
    app = create_app(idle_timeout=0, db_path=db, watch_state_dir=tmp_path / "state")
    _seed(db, tmp_path / "library", app.state.engine.model_id)
    monkeypatch.setattr(
        app.state.engine, "embed_texts",
        lambda texts, *, task=None, dim=None, **_kw: np.stack([_basis(0)[:dim] for _ in texts]),
    )
    calls: list = []

    def score(query, documents):
        calls.append((query, list(documents)))
        return [_score(d) for d in documents]

    reranker = app.state.reranker
    reranker.backend = "torch"
    monkeypatch.setattr(search_rerank, "_has_torch", lambda: True)
    monkeypatch.setattr(reranker, "is_downloaded", lambda: True)
    monkeypatch.setattr(reranker, "score", score)
    search_rerank.save_switch(True)
    with TestClient(app, base_url=BASE) as client:
        yield client, reranker, calls


def _search(client, **extra):
    response = client.post("/v1/search", json={**QUERY, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_text_passages_change_places_and_everything_else_stays(api):
    client, _, calls = api
    first = _search(client, rerank=False)
    assert first["reranked"] is False and first["rerank_available"] is True and not calls

    body = _search(client)
    assert body["reranked"] is True and body["rerank_available"] is False
    (query, documents), = calls
    assert query == "calibration" and len(documents) > 2
    before, after = first["hits"], body["hits"]
    assert [h["file_path"] for h in after] != [h["file_path"] for h in before]
    assert sorted(h["file_path"] for h in after) == sorted(h["file_path"] for h in before)
    assert [h["rank"] for h in after] == list(range(1, len(after) + 1))
    # "Weak" belongs to the place in the list; the match score still belongs to the file.
    assert [h["weak"] for h in after] == [h["weak"] for h in before]
    assert {h["file_path"]: h["score"] for h in after} == {h["file_path"]: h["score"] for h in before}
    read = [i for i, h in enumerate(after) if "rerank_score" in h]
    assert [after[i]["rerank_score"] for i in read] == sorted((after[i]["rerank_score"] for i in read), reverse=True)
    assert all(i < search_rerank.RERANK_DEPTH and after[i]["centering_bucket"] == "text" for i in read)
    for i, hit in enumerate(before):  # Pictures, video, PDF pages and passages past the 20th keep their places.
        if i not in read:
            assert after[i]["file_path"] == hit["file_path"]


def test_reads_the_best_twenty_even_when_fewer_are_asked_for(api):
    client, _, calls = api
    body = _search(client, top_k=3)
    assert body["count"] == len(body["hits"]) == 3 and body["reranked"]
    assert len(calls[0][1]) > 3


@pytest.mark.parametrize("extra", [
    {"query": "TRX50"},              # A code or ID: the exact match stays first.
    {"modalities": ["image"]},       # Nothing to read.
    {"top_k": 0},
])
def test_searches_that_are_left_alone(api, extra):
    client, _, calls = api
    assert _search(client, **extra)["reranked"] is False and not calls
    assert _search(client, rerank=False, **extra)["rerank_available"] is False


def test_switched_off_or_not_downloaded_keeps_the_first_order(api, monkeypatch):
    client, reranker, calls = api
    search_rerank.save_switch(False)
    body = _search(client)
    assert body["reranked"] is False and _search(client, rerank=False)["rerank_available"] is False
    search_rerank.save_switch(True)
    monkeypatch.setattr(reranker, "is_downloaded", lambda: False)
    assert _search(client)["reranked"] is False and not calls


def test_a_failing_reranker_never_breaks_search_and_rests_a_while(api, monkeypatch):
    client, reranker, _ = api
    first = _search(client, rerank=False)["hits"]
    attempts = []

    def full(query, documents):
        attempts.append(query)
        raise RerankError("The rerank model does not fit in memory")

    monkeypatch.setattr(reranker, "score", full)
    for _ in range(3):
        body = _search(client)
        assert body["reranked"] is False
        assert [h["file_path"] for h in body["hits"]] == [h["file_path"] for h in first]
    assert len(attempts) == 1
    later = time.monotonic() + search_rerank.RETRY_AFTER_SECONDS + 1
    monkeypatch.setattr(search_rerank.time, "monotonic", lambda: later)
    _search(client)
    assert len(attempts) == 2


def test_setup_switch_downloads_once_turned_on(api, monkeypatch):
    client, reranker, _ = api
    here = []
    monkeypatch.setattr(reranker, "is_downloaded", lambda: bool(here))
    monkeypatch.setattr(reranker, "pick_device", lambda: "cuda")
    monkeypatch.setattr(search_rerank, "download_rerank_model", lambda model, **_: here.append(model))
    search_rerank.settings_path().unlink()

    status = client.get("/v1/rerank/setup").json()
    assert status["supported"] and not status["downloaded"] and not status["enabled"] and not here
    client.post("/v1/rerank/setup", json={"enabled": True})
    deadline = time.monotonic() + 10
    while not client.get("/v1/rerank/setup").json()["downloaded"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert here == [reranker.model_id]
    assert client.get("/v1/rerank/setup").json()["enabled"]
    assert client.post("/v1/rerank/setup", json={"enabled": False}).json()["enabled"] is False
    assert client.post("/v1/rerank/setup", json={"enabled": True}).json()["enabled"] and len(here) == 1


def test_setup_says_why_a_computer_cannot(api, monkeypatch):
    client, reranker, _ = api
    reranker.backend = "mlx"
    status = client.get("/v1/rerank/setup").json()
    assert not status["supported"] and status["reason"] == "Not on a Mac yet." and not status["enabled"]
    assert client.post("/v1/rerank/setup", json={"enabled": True}).status_code == 409
    reranker.backend = "torch"
    monkeypatch.setattr(search_rerank, "_has_torch", lambda: False)
    assert "PyTorch" in client.get("/v1/rerank/setup").json()["reason"]
    reranker.backend = "llama"
    monkeypatch.setattr(search_rerank, "_CARD_SECONDS", -1.0)
    monkeypatch.setattr(llama_runtime, "find_server", lambda flavor: Path("llama-server"))
    monkeypatch.setattr(llama_rerank, "card", lambda: None)
    assert "graphics card" in client.get("/v1/rerank/setup").json()["reason"]
    monkeypatch.setattr(llama_rerank, "card", lambda: llama_runtime.Device("Vulkan0", "A card", 8192, 6000))
    status = client.get("/v1/rerank/setup").json()
    assert status["supported"] and status["download_gb"] == 0.6 and status["fit"]["card"] == "A card"
    assert client.get("/v1/rerank/setup?engine=torch").json()["download_gb"] == 1.2
    assert client.get("/v1/rerank/setup?engine=other").status_code == 422


def test_command_line_search_reranks_and_can_be_told_not_to(tmp_path, monkeypatch, capsys):
    db = tmp_path / "v2.db"
    with StoreV2(db) as store:
        for i, name in enumerate(("low.md", "high.md")):
            fid = store.upsert_file(
                dir_id=store.upsert_directory(str(tmp_path), "root", scope="personal"),
                path=str(tmp_path / name), dev=1, ino=i + 1, mtime=1.0, size=10, kind="doc", scope="personal",
            )
            body = "budget " * (3 - i * 2) + f"note {i}"
            store.replace_file_chunks(fid, [ChunkInput(0, None, "text", body=body, preview=body)])

    class Stub:
        def __init__(self, *_args, **_kwargs):
            self.backend = "torch"

        def is_downloaded(self):
            return True

        def score(self, query, documents):
            return [float(d.split()[-1]) for d in documents]

        def unload(self):
            pass

    monkeypatch.setattr("evsearch.reranker.Reranker", Stub)
    monkeypatch.setattr(search_rerank, "_has_torch", lambda: True)
    search_rerank.save_switch(True)
    names = lambda out: [Path(h["file_path"]).name for h in out["hits"]]  # noqa: E731

    assert cli.main(["search", "budget", "--db", str(db), "--no-rerank", "--json"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert plain["reranked"] is False and names(plain) == ["low.md", "high.md"]
    assert cli.main(["search", "budget", "--db", str(db), "--json"]) == 0
    ranked = json.loads(capsys.readouterr().out)
    assert ranked["reranked"] is True and names(ranked) == ["high.md", "low.md"]
    assert [h["rank"] for h in ranked["hits"]] == [1, 2]
    assert cli.main(["search", "budget", "--db", str(db), "-k", "1"]) == 0
    text = capsys.readouterr().out
    assert "reranked" in text and "high.md" in text and "low.md" not in text
