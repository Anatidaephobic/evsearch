"""Reranking on llama.cpp. No weights and no llama-server: a stand-in answers as the server does."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from evsearch import llama_rerank, llama_runtime
from evsearch.engine_common import pinned_revision
from evsearch.reranker import (
    DEFAULT_RERANK_MODEL,
    MAX_INPUT_TOKENS,
    RerankError,
    Reranker,
    RerankUnsupported,
    download_rerank_model,
)


class FakeServer:
    """One token per word; a passage's score is the last word, a number."""

    started: list = []

    def __init__(self, server, model, **kwargs):
        self.kwargs, self.running, self.posts = kwargs, False, []
        FakeServer.started.append(self)

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def post(self, path, body, **_):
        self.posts.append((path, body))
        if path == "/tokenize":
            return {"tokens": body["content"].split()}
        if path == "/detokenize":
            return {"content": " ".join(body["tokens"])}
        rows = [{"index": i, "relevance_score": float((d.split() or ["0"])[-1])} for i, d in enumerate(body["documents"])]
        return {"results": sorted(rows, key=lambda r: -r["relevance_score"])}


@pytest.fixture
def llama(monkeypatch):
    FakeServer.started = []
    monkeypatch.delenv("EVSEARCH_RERANK_DEVICE", raising=False)
    monkeypatch.delenv("EVSEARCH_DEVICE", raising=False)
    monkeypatch.delenv("EVSEARCH_RERANK_MODEL", raising=False)
    monkeypatch.setattr(llama_runtime, "LlamaServer", FakeServer)
    monkeypatch.setattr(llama_rerank, "find_server", lambda: Path("llama-server"))
    monkeypatch.setattr(llama_rerank, "gguf_path", lambda **_: Path("rerank.gguf"))
    monkeypatch.setattr(llama_rerank, "graphics_memory_mib", lambda: 6000)
    return Reranker(backend="llama")


def test_scores_in_the_order_given_without_pytorch(llama, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    assert llama.is_downloaded()
    assert llama.score("query", ["alpha 0.1", "beta 0.9", "gamma 0.5"]) == [0.1, 0.9, 0.5]
    server = FakeServer.started[0]
    assert server.kwargs["gpu"] and "--reranking" in server.kwargs["task_args"]
    assert llama.is_loaded and llama.device == "gpu"
    llama.unload()
    assert not llama.is_loaded and not server.running


def test_a_long_passage_is_cut_to_fit_and_an_empty_one_is_sent_as_a_space(llama):
    llama.score("query", ["7 " * (2 * MAX_INPUT_TOKENS), ""])
    sent = [body for path, body in FakeServer.started[0].posts if path == "/v1/rerank"][0]["documents"]
    assert 0 < len(sent[0].split()) < MAX_INPUT_TOKENS and sent[1] == " "


def test_a_query_that_fills_the_room_is_refused(llama):
    with pytest.raises(ValueError, match="too long"):
        llama.score("word " * MAX_INPUT_TOKENS, ["a 1"])


def test_a_server_that_died_is_started_again(llama):
    llama.score("q", ["a 1"])
    FakeServer.started[0].running = False
    assert llama.score("q", ["a 2"]) == [2.0]
    assert len(FakeServer.started) == 2


def test_a_failing_server_is_dropped_and_said_plainly(llama, monkeypatch):
    llama.score("q", ["a 1"])

    def broken(path, body, **_):
        raise RuntimeError("llama-server error 500")

    monkeypatch.setattr(FakeServer.started[0], "post", broken)
    with pytest.raises(RerankError, match="Keep the embedding order"):
        llama.score("q", ["a 1"])
    assert not llama.is_loaded


@pytest.mark.parametrize("free, message", [(None, "graphics card"), (900, "does not fit")])
def test_no_card_or_no_room(llama, monkeypatch, free, message):
    monkeypatch.setattr(llama_rerank, "graphics_memory_mib", lambda: free)
    with pytest.raises(RerankError, match=message):
        llama.score("q", ["a 1"])
    assert not FakeServer.started


def test_the_processor_only_when_asked(llama, monkeypatch):
    monkeypatch.setattr(llama_rerank, "graphics_memory_mib", lambda: None)
    monkeypatch.setenv("EVSEARCH_RERANK_DEVICE", "cpu")
    assert llama.score("q", ["a 1"]) == [1.0]
    assert FakeServer.started[0].kwargs["gpu"] is False


def test_not_downloaded_and_other_models(llama, monkeypatch, tmp_path):
    monkeypatch.setattr(llama_rerank, "gguf_path", lambda **_: None)
    assert not llama.is_downloaded()
    with pytest.raises(RerankError, match="pull --reranker yuanbao"):
        llama.score("q", ["a 1"])
    with pytest.raises(RerankUnsupported, match="PyTorch"):
        Reranker(str(tmp_path), backend="llama").score("q", ["a 1"])
    with pytest.raises(RerankUnsupported, match="PyTorch"):
        download_rerank_model("ettin", backend="llama")


def test_download_takes_the_pinned_conversion(monkeypatch):
    asked = []
    monkeypatch.setattr(llama_rerank, "download", lambda: asked.append(True) or Path("rerank.gguf"))
    assert download_rerank_model(backend="llama") == Path("rerank.gguf") and asked
    assert len(pinned_revision(llama_rerank.GGUF_REPO)) == 40
    assert Reranker(backend="llama").model_id == DEFAULT_RERANK_MODEL
