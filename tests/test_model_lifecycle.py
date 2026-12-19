"""Weight-free lifecycle checks for engine preprocessing and the serving frontends."""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
pytest.importorskip("mlx_vlm", reason="MLX backend test")
from mlx_vlm import embedding_loader, utils as mlx_utils  # noqa: E402

from evsearch import engine as engine_mod, mcp_server, server
from evsearch.engine import EmbeddingEngine


@pytest.fixture
def fake_loader(monkeypatch, tmp_path):
    loader = SimpleNamespace(path=tmp_path / "snapshot-a", events=[])

    def load_tokenizer(_path):
        loader.events.append("tokenizer")
        return object()

    def load_processor(_path, tokenizer):
        loader.events.append("processor")
        return SimpleNamespace(tokenizer=tokenizer)

    def load_weights(_path, *, config, lazy=False):
        loader.events.append("weights")
        if not lazy:
            return SimpleNamespace()
        if config["audio_config"] is not None:
            return SimpleNamespace(audio_tower=SimpleNamespace(parameters=lambda: ()))
        return SimpleNamespace(language_model=SimpleNamespace(layers=[None] * 5, parameters=lambda: ()))

    monkeypatch.setattr(engine_mod, "_patch_embedding_gemma2_processor", lambda: None)
    monkeypatch.setattr(engine_mod, "_install_audio_memory_optimizations", lambda _tower: None)
    monkeypatch.setattr(engine_mod, "resolve_local_model_path", lambda _model_id: loader.path)
    monkeypatch.setattr(engine_mod, "_load_fast_tokenizer", load_tokenizer)
    monkeypatch.setattr(engine_mod, "_load_fast_processor", load_processor)
    monkeypatch.setattr(mlx_utils, "load_config", lambda _path: {"vision_config": {}, "audio_config": {}})
    monkeypatch.setattr(embedding_loader, "load_embedding_model", load_weights)
    monkeypatch.setattr(engine_mod, "gc", SimpleNamespace(collect=lambda: loader.events.append("gc")))
    monkeypatch.setattr(engine_mod, "mx", SimpleNamespace(
        eval=lambda *_args: loader.events.append("eval"),
        clear_cache=lambda: loader.events.append("clear_cache"),
        get_active_memory=lambda: 0,
        get_peak_memory=lambda: 0,
        get_cache_memory=lambda: 0,
        default_device=lambda: "cpu",
    ))
    return loader


@pytest.mark.parametrize(("mode", "events"), [
    ("text", ["tokenizer", "weights"]),
    ("all", ["tokenizer", "processor", "weights"]),
    ("text_probe_only", ["tokenizer", "weights", "eval"]),
    ("audio_only", ["tokenizer", "processor", "weights", "eval"]),
])
def test_preprocessing_is_ready_before_weights_load(fake_loader, mode, events):
    engine = EmbeddingEngine(mode=mode)
    assert engine.active_mode == mode
    assert fake_loader.events == [*events, "gc", "clear_cache"]


def test_retained_preprocessing_is_reused_only_for_the_same_snapshot(fake_loader):
    engine = EmbeddingEngine(mode="vision")
    tokenizer = engine._tokenizer
    processor = engine._processor

    fake_loader.events.clear()
    engine.unload(keep_tokenizer=True)
    engine.load("text")
    engine.ensure_mode("vision")
    assert engine._tokenizer is tokenizer
    assert engine._processor is processor
    assert fake_loader.events == [
        "gc", "clear_cache", "weights", "gc", "clear_cache",
        "gc", "clear_cache", "weights", "gc", "clear_cache",
    ]

    fake_loader.path = fake_loader.path.with_name("snapshot-b")
    fake_loader.events.clear()
    engine.load("text", force_reload=True)
    assert engine._tokenizer is not tokenizer
    assert engine._processor is None
    assert fake_loader.events == ["gc", "clear_cache", "tokenizer", "weights", "gc", "clear_cache"]


def test_failed_weight_load_does_not_publish_new_preprocessing(fake_loader, monkeypatch):
    engine = EmbeddingEngine(mode="vision")
    old_path, tokenizer, processor = engine._model_path, engine._tokenizer, engine._processor
    fake_loader.path = fake_loader.path.with_name("snapshot-b")
    fake_loader.events.clear()

    def fail_to_load(_path, **_kwargs):
        raise RuntimeError("weights unavailable")

    monkeypatch.setattr(embedding_loader, "load_embedding_model", fail_to_load)
    with pytest.raises(RuntimeError, match="weights unavailable"):
        engine.load("vision", force_reload=True)

    assert not engine.is_loaded
    assert engine.active_mode is None
    assert engine._model_path == old_path
    assert engine._tokenizer is tokenizer
    assert engine._processor is processor
    assert fake_loader.events == ["gc", "clear_cache", "tokenizer", "processor"]


def test_http_unload_and_reload_keep_preprocessing_until_shutdown(fake_loader):
    app = server.create_app(mode="vision", preload=True, idle_timeout=0)
    engine = app.state.engine
    tokenizer = engine._tokenizer
    processor = engine._processor

    with TestClient(app, base_url="http://127.0.0.1:8174") as client:
        fake_loader.events.clear()
        response = client.post("/v1/unload")
        assert response.status_code == 200
        assert response.json()["status"] == "unloaded"
        assert response.json()["loaded"] is False
        assert engine.active_mode is None
        assert engine._tokenizer is tokenizer
        assert engine._processor is processor
        assert fake_loader.events == ["gc", "clear_cache"]

        engine.load("vision")
        assert engine._tokenizer is tokenizer
        assert engine._processor is processor
        assert fake_loader.events == ["gc", "clear_cache", "weights", "gc", "clear_cache"]

        fake_loader.events.clear()

    assert not engine.is_loaded
    assert engine._tokenizer is None
    assert engine._processor is None
    assert engine._model_path is None
    assert fake_loader.events == ["gc", "clear_cache"]


def test_http_idle_watcher_keeps_preprocessing(fake_loader, monkeypatch):
    app = server.create_app(mode="vision", preload=True, idle_timeout=1)
    engine = app.state.engine
    tokenizer = engine._tokenizer
    processor = engine._processor
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: engine.last_used_at + 2))

    async def run_watcher():
        tick = asyncio.Event()

        async def wait_for_tick(awaitable, *, timeout):
            # Drive one watcher tick without waiting out the real polling interval.
            awaitable.close()
            await tick.wait()
            tick.clear()
            raise asyncio.TimeoutError

        monkeypatch.setattr(server, "asyncio", SimpleNamespace(
            Event=asyncio.Event,
            create_task=asyncio.create_task,
            wait_for=wait_for_tick,
            TimeoutError=asyncio.TimeoutError,
        ))
        async with app.router.lifespan_context(app):
            fake_loader.events.clear()
            tick.set()
            await asyncio.sleep(0)
            assert not engine.is_loaded
            assert engine._tokenizer is tokenizer
            assert engine._processor is processor
            assert fake_loader.events == ["gc", "clear_cache"]

        assert engine._tokenizer is None
        assert engine._processor is None

    asyncio.run(run_watcher())


@pytest.fixture
def idle_callbacks(monkeypatch):
    callbacks = []

    def timer(_seconds, callback):
        return SimpleNamespace(start=lambda: callbacks.append(callback), cancel=lambda: None)

    monkeypatch.setattr(mcp_server, "threading", SimpleNamespace(Lock=threading.Lock, Timer=timer))
    return callbacks


def test_mcp_idle_reload_reuses_preprocessing_but_switch_and_close_clear_it(fake_loader, idle_callbacks):
    engines = []

    class QueryEngine(EmbeddingEngine):
        def embed_texts(self, _texts, *, task, dim):
            self.ensure_mode("text")
            return np.array([[1.0]], dtype=np.float32)

    def factory(model_id):
        # Preload a multimodal mode to exercise processor retention as well as tokenizer reuse.
        engine = QueryEngine(model_id=model_id, mode="vision")
        engines.append(engine)
        return engine

    embedder = mcp_server._LazyQueryEmbedder(engine_factory=factory)
    try:
        embedder.embed_query("first", model_id="repo/model-a")
        (first,) = engines
        tokenizer = first._tokenizer
        processor = first._processor

        fake_loader.events.clear()
        idle_callbacks[-1]()
        assert not first.is_loaded
        assert first._tokenizer is tokenizer
        assert first._processor is processor
        assert fake_loader.events == ["gc", "clear_cache"]

        embedder.embed_query("again", model_id="repo/model-a")
        assert engines == [first]
        assert first.is_loaded
        assert first._tokenizer is tokenizer
        assert first._processor is processor
        assert fake_loader.events == ["gc", "clear_cache", "weights", "gc", "clear_cache"]

        idle_callbacks[-1]()
        embedder.embed_query("switch", model_id="repo/model-b")
        _, second = engines
        assert first._tokenizer is None
        assert first._processor is None
        assert first._model_path is None
        assert second._tokenizer is not tokenizer
        assert second._processor is not processor
        idle_callbacks[-1]()
    finally:
        embedder.close()

    assert not second.is_loaded
    assert second._tokenizer is None
    assert second._processor is None
    assert second._model_path is None


def test_mcp_idle_timer_accepts_legacy_factory_unload(idle_callbacks):
    class LegacyEngine:
        unload_count = 0

        def embed_texts(self, _texts, *, task, dim):
            return [[1.0]]

        def unload(self):
            self.unload_count += 1

    engine = LegacyEngine()
    embedder = mcp_server._LazyQueryEmbedder(engine_factory=lambda _model_id: engine)
    try:
        embedder.embed_query("first")
        idle_callbacks[-1]()
        assert engine.unload_count == 1
    finally:
        embedder.close()
    assert engine.unload_count == 2
