"""Local reranking (`/v1/rerank`). Weight-free, on tiny random models, except where marked."""

from __future__ import annotations

import importlib.util
import json
import math
import time

import pytest
from fastapi.testclient import TestClient

from evsearch import engine_common, server
from evsearch import reranker as reranker_mod
from evsearch.reranker import (
    DEFAULT_RERANK_MODEL,
    LIGHT_RERANK_MODEL,
    RerankError,
    Reranker,
    RerankUnsupported,
    resolve_rerank_model,
)

BASE = "http://127.0.0.1:8174"
QUERY = "cat sits on mat"
# More than one batch, of uneven lengths.
DOCS = [" ".join(["cat", "sits", "on", "the", "mat"][: 1 + i % 5] + ["park"] * (i * 3)) for i in range(11)] + [
    "dog runs in the park", "fish swims in the blue sea",
]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in ("EVSEARCH_RERANK_MODEL", "EVSEARCH_RERANK_DEVICE", "EVSEARCH_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", str(tmp_path / "interactive.lock"))
    monkeypatch.setenv("EVSEARCH_WATCH_CONFIG", str(tmp_path / "watch_config.json"))


@pytest.fixture
def cpu(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("EVSEARCH_RERANK_DEVICE", "cpu")


@pytest.fixture(scope="module")
def qwen_dir(tmp_path_factory):
    pytest.importorskip("torch")
    from _tiny_rerank_models import build_tiny_qwen_reranker

    return build_tiny_qwen_reranker(tmp_path_factory.mktemp("qwen"))


@pytest.fixture(scope="module")
def modernbert_dir(tmp_path_factory):
    pytest.importorskip("torch")
    from _tiny_rerank_models import build_tiny_modernbert_reranker

    return build_tiny_modernbert_reranker(tmp_path_factory.mktemp("modernbert"))


def _model_card_scores(path, pairs, max_length=1024):
    """The standalone transformers code from the Yuanbao-Reranker model card."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    system = (
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".'
    )
    instruction = "Given a web search query, retrieve relevant passages that answer the query"
    prefix = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, trust_remote_code=False).eval()
    yes_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("no", add_special_tokens=False)[0]
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    encoded = []
    for query, document in pairs:
        content = f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {document}"
        encoded.append(tokenizer.encode(prefix + content, add_special_tokens=False)[:max_length] + suffix_ids)
    batch = tokenizer.pad({"input_ids": encoded}, padding=True, return_attention_mask=True, return_tensors="pt")
    mask = batch["attention_mask"]
    positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
    with torch.inference_mode():
        logits = model(**batch, position_ids=positions, use_cache=False).logits
    last = torch.arange(mask.shape[1]).expand_as(mask).masked_fill(mask == 0, -1).max(dim=1).values
    selected = logits[torch.arange(len(encoded)), last][:, [yes_id, no_id]].float()
    logprobs = selected.log_softmax(dim=-1).tolist()
    return [math.exp(y) / (math.exp(y) + math.exp(n)) for y, n in logprobs]


def test_model_names(tmp_path):
    assert resolve_rerank_model(None) == DEFAULT_RERANK_MODEL
    assert resolve_rerank_model("Ettin") == LIGHT_RERANK_MODEL
    assert resolve_rerank_model(str(tmp_path)) == str(tmp_path)
    with pytest.raises(ValueError, match="Unknown rerank model"):
        resolve_rerank_model("someone/else")


def test_pull_takes_the_tested_commit_and_only_the_files_it_needs(monkeypatch, tmp_path):
    import huggingface_hub

    asked = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda model_id, **k: asked.update(k) or str(tmp_path))
    for name in ("yuanbao", "ettin"):
        reranker_mod.download_rerank_model(name)
        assert asked["revision"] == engine_common.MODEL_REVISIONS[resolve_rerank_model(name)]
        assert not any("onnx" in p or p.endswith((".py", ".bin")) for p in asked["allow_patterns"])


def test_qwen_scores_match_the_model_card_code(cpu, qwen_dir):
    documents = DOCS + ["red sky " * 900]  # Over the 1024-token cut.
    scores = Reranker(str(qwen_dir), backend="torch").score(QUERY, documents)
    expected = _model_card_scores(qwen_dir, [(QUERY, d) for d in documents])
    assert scores == pytest.approx(expected, abs=1e-5)
    assert all(0 <= s <= 1 for s in scores) and max(scores) - min(scores) > 0.05


def test_modernbert_scores_use_the_saved_head_whatever_the_batch(cpu, modernbert_dir):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    scores = Reranker(str(modernbert_dir), backend="torch").score(QUERY, DOCS)

    tokenizer = AutoTokenizer.from_pretrained(modernbert_dir)
    model = AutoModel.from_pretrained(modernbert_dir, dtype=torch.float32).eval()
    dense = load_file(modernbert_dir / "2_Dense" / "model.safetensors")
    norm = load_file(modernbert_dir / "3_LayerNorm" / "model.safetensors")
    out = load_file(modernbert_dir / "4_Dense" / "model.safetensors")
    f = torch.nn.functional
    expected = []
    for document in DOCS:  # One at a time, so no padding.
        with torch.inference_mode():
            x = model(**tokenizer(QUERY, document, return_tensors="pt")).last_hidden_state[:, 0]
        x = f.gelu(x @ dense["linear.weight"].T)
        x = f.layer_norm(x, (x.shape[-1],), norm["norm.weight"], norm["norm.bias"])
        expected.append(float(x @ out["linear.weight"].T + out["linear.bias"]))
    assert scores == pytest.approx(expected, abs=1e-5)


def test_rerank_orders_best_first_and_cuts_to_top_n(cpu, qwen_dir):
    r = Reranker(str(qwen_dir), backend="torch")
    scores = r.score(QUERY, DOCS)
    ranked = r.rerank(QUERY, DOCS, top_n=4)
    assert [score for _, score in ranked] == sorted(scores, reverse=True)[:4]
    assert all(scores[i] == score for i, score in ranked)
    assert len(r.rerank(QUERY, DOCS)) == len(DOCS)
    with pytest.raises(ValueError, match="too long"):
        r.score("cat " * 1100, DOCS)


def test_needs_a_gpu_unless_the_cpu_is_asked_for(monkeypatch, qwen_dir):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch, "xpu", None, raising=False)
    for shared in (None, "cpu"):  # EVSEARCH_DEVICE=cpu is for embeddings; it doesn't ask for slow reranking.
        if shared:
            monkeypatch.setenv("EVSEARCH_DEVICE", shared)
        r = Reranker(str(qwen_dir), backend="torch")
        with pytest.raises(RerankError, match="needs a GPU") as error:
            r.score(QUERY, DOCS)
        assert error.value.status == 503 and not r.is_loaded


def test_missing_model_says_how_to_get_it_and_downloads_nothing(cpu, monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("went online"))
    for name, alias in ((DEFAULT_RERANK_MODEL, "yuanbao"), (LIGHT_RERANK_MODEL, "ettin")):
        with pytest.raises(RerankError, match=f"evsearch pull --reranker {alias}"):
            Reranker(name, backend="torch").score(QUERY, DOCS)


def test_bad_setting_fails_the_request_not_the_start(monkeypatch):
    monkeypatch.setenv("EVSEARCH_RERANK_MODEL", "yuanbo")
    r = Reranker(backend="torch")
    with pytest.raises(RerankError, match="Unknown rerank model 'yuanbo'"):
        r.score(QUERY, DOCS)


def test_mlx_and_installs_without_pytorch_say_they_cannot(monkeypatch):
    with pytest.raises(RerankUnsupported, match="MLX") as error:
        Reranker(backend="mlx").score(QUERY, DOCS)
    assert error.value.status == 501
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    with pytest.raises(RerankUnsupported, match="needs PyTorch"):
        Reranker(backend="torch").score(QUERY, DOCS)
    # llama.cpp has no Ettin; the default model runs there (test_llama_rerank.py).
    with pytest.raises(RerankUnsupported, match="needs PyTorch"):
        Reranker("ettin", backend="llama").score(QUERY, DOCS)


def test_too_little_memory_is_reported_before_loading(cpu, monkeypatch, qwen_dir):
    pytest.importorskip("psutil")
    monkeypatch.setitem(reranker_mod._NEEDED_BYTES_16BIT, str(qwen_dir), 10**15)
    r = Reranker(str(qwen_dir), backend="torch")
    with pytest.raises(RerankError, match="does not fit in memory"):
        r.score(QUERY, DOCS)
    assert not r.is_loaded


def test_running_out_of_memory_unloads_and_the_next_request_works(cpu, monkeypatch, qwen_dir):
    r = Reranker(str(qwen_dir), backend="torch")

    def out_of_memory(*_args):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    with monkeypatch.context() as patch:
        patch.setattr(r, "_score_yes_no", out_of_memory)
        with pytest.raises(RerankError, match="ran out of memory"):
            r.score(QUERY, DOCS)
    assert not r.is_loaded
    assert len(r.score(QUERY, DOCS)) == len(DOCS)


def test_no_code_from_a_model_folder_runs(cpu, tmp_path):
    from _tiny_rerank_models import build_tiny_qwen_reranker

    model = build_tiny_qwen_reranker(tmp_path / "model")
    marker = tmp_path / "ran"
    (model / "evil.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    config = json.loads((model / "config.json").read_text())
    config["auto_map"] = {"AutoConfig": "evil.Config", "AutoModelForCausalLM": "evil.Model"}
    (model / "config.json").write_text(json.dumps(config))
    Reranker(str(model), backend="torch").score(QUERY, ["cat"])
    assert not marker.exists()


# --- the server route -------------------------------------------------------------


def _app(tmp_path, backend="torch", **kwargs):
    app = server.create_app(db_path=tmp_path / "index.db", watch_state_dir=tmp_path / "state", **kwargs)
    # Only the reranker's idea of the backend: the embedding engine stays this computer's own.
    app.state.reranker.backend = backend
    return app


def test_route_returns_results_best_first(cpu, monkeypatch, tmp_path, qwen_dir):
    app = _app(tmp_path, rerank_model=str(qwen_dir))
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/health").json()["reranker"] == {"model": str(qwen_dir), "loaded": False}
        body = client.post("/v1/rerank", json={"query": QUERY, "documents": DOCS, "top_n": 3}).json()
        assert body["model"] == str(qwen_dir)
        assert len(body["results"]) == 3
        scores = [hit["relevance_score"] for hit in body["results"]]
        assert scores == sorted(scores, reverse=True)
        assert set(body["results"][0]) == {"index", "relevance_score"}
        assert client.get("/health").json()["reranker"]["loaded"]
        client.post("/v1/unload")
        assert not client.get("/health").json()["reranker"]["loaded"]
        client.post("/v1/rerank", json={"query": QUERY, "documents": DOCS})
        assert app.state.reranker.is_loaded
    assert not app.state.reranker.is_loaded  # Released at shutdown.


def test_route_unloads_the_reranker_when_idle(cpu, monkeypatch, tmp_path, qwen_dir):
    monkeypatch.setattr(server, "IDLE_CHECK_SECONDS", 0.05)
    app = _app(tmp_path, rerank_model=str(qwen_dir), idle_timeout=1)
    with TestClient(app, base_url=BASE) as client:
        assert client.post("/v1/rerank", json={"query": QUERY, "documents": DOCS}).status_code == 200
        deadline = time.monotonic() + 10
        while app.state.reranker.is_loaded and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not app.state.reranker.is_loaded


@pytest.mark.parametrize(("payload", "status"), [
    ({"query": "  ", "documents": ["a"]}, 400),
    ({"query": "q", "documents": []}, 400),
    ({"query": "q", "documents": [1, 2]}, 422),
    ({"query": "q", "documents": ["a"], "top_n": 0}, 422),
    ({"query": "q", "documents": ["a"] * 1001}, 422),
    ({"documents": ["a"]}, 422),
])
def test_route_rejects_bad_requests(tmp_path, payload, status):
    with TestClient(_app(tmp_path), base_url=BASE) as client:
        assert client.post("/v1/rerank", json=payload).status_code == status


def test_route_reports_an_unsupported_backend_and_a_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    payload = {"query": QUERY, "documents": DOCS}
    with TestClient(_app(tmp_path, backend="mlx"), base_url=BASE) as client:
        response = client.post("/v1/rerank", json=payload)
        assert response.status_code == 501 and "MLX" in response.json()["detail"]
    if importlib.util.find_spec("torch") is not None:
        monkeypatch.setenv("EVSEARCH_RERANK_DEVICE", "cpu")
        with TestClient(_app(tmp_path), base_url=BASE) as client:
            response = client.post("/v1/rerank", json=payload)
            assert response.status_code == 503 and "pull --reranker" in response.json()["detail"]


def test_embeddings_take_the_memory_back_from_the_reranker(cpu, monkeypatch, tmp_path, qwen_dir):
    import numpy as np

    app = _app(tmp_path, rerank_model=str(qwen_dir))
    calls = []

    def embed_texts(texts, **_kwargs):
        calls.append(app.state.reranker.is_loaded)
        if app.state.reranker.is_loaded:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(app.state.engine, "embed_texts", embed_texts)
    with TestClient(app, base_url=BASE) as client:
        client.post("/v1/rerank", json={"query": QUERY, "documents": DOCS})
        assert client.post("/v1/embeddings", json={"input": "cat"}).status_code == 200
    assert calls == [True, False]


# --- the real models ----------------------------------------------------------------


def _real(model_id, monkeypatch):
    pytest.importorskip("torch")
    if reranker_mod.cached_model_snapshot(model_id) is None:
        pytest.skip(f"{model_id} is not downloaded")
    monkeypatch.setenv("EVSEARCH_RERANK_DEVICE", "cpu")
    return Reranker(model_id, backend="torch")


@pytest.mark.weights
def test_real_yuanbao_matches_its_model_card(monkeypatch):
    r = _real(DEFAULT_RERANK_MODEL, monkeypatch)
    documents = ["Beijing is the capital of China.", "Shanghai is a major financial center.", "北京是中国的首都。"]
    query = "What is the capital of China?"
    scores = r.score(query, documents)
    assert scores == pytest.approx(_model_card_scores(r._model_path(), [(query, d) for d in documents]), abs=0.01)
    assert scores == pytest.approx([0.99, 0.0041, 0.91], abs=0.02)  # Printed on the model card.


@pytest.mark.weights
def test_real_ettin_matches_its_model_card(monkeypatch):
    r = _real(LIGHT_RERANK_MODEL, monkeypatch)
    scores = r.score("Which planet is known as the Red Planet?", [
        "Venus is often called Earth's twin because of its similar size and proximity.",
        "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
        "Jupiter, the largest planet in our solar system, has a prominent red spot.",
        "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    ])
    assert scores == pytest.approx([4.875, 11.625, 7.375, 10.3125], abs=0.25)  # Printed on the model card.
