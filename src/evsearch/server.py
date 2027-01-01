"""On-demand lightweight FastAPI server for EmbeddingGemma 2 (OpenAI + Multimodal API)."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .engine import (
    BACKEND,
    DEFAULT_MODEL_ID,
    NATIVE_DIM,
    EmbeddingEngine,
    ModalityMode,
    MultimodalItem,
)
from .own_model import OwnModelError, engine_for, index_path, is_own, load_choice
from .reranker import RerankError, Reranker, is_out_of_memory
from .runtime_pick import PYTORCH_DOWNLOAD_GB
from .search_rerank import SearchReranker
from .store_v2 import StoreV2
from .watch_v2 import InteractiveGPUGate, default_interactive_lock_path

# Per-request timings, filled in by `embed_query` (which runs in a worker thread with a copy of
# the request's context, so it records into the shared dict rather than setting the variable).
_REQUEST_TIMINGS: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "evsearch_request_timings", default=None,
)

DEFAULT_WATCH_STATE_DIR = Path.home() / ".local" / "share" / "evsearch" / "watch_state"
# Host names a local client uses. Anything else is refused, so a web page can't reach the
# server through a DNS name it points at 127.0.0.1 (DNS rebinding).
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
# Bumped when a route or response shape changes, so clients can check what they talk to.
API_VERSION = "1"
MAX_RERANK_DOCUMENTS = 1000
IDLE_CHECK_SECONDS = 15.0


class OpenAIEmbeddingRequest(BaseModel):
    input: Union[str, list[str], dict[str, Any], list[dict[str, Any]]]
    model: Optional[str] = None
    dimensions: Optional[int] = Field(default=None, ge=1, le=NATIVE_DIM)
    encoding_format: Literal["float", "base64"] = "float"
    task: Optional[str] = None
    titles: Optional[list[Optional[str]]] = None


class MultimodalItemPayload(BaseModel):
    text: Optional[str] = None
    images: list[str] = Field(default_factory=list)
    audio: list[str] = Field(default_factory=list)
    videos: list[str] = Field(default_factory=list)
    task: Optional[str] = None
    title: Optional[str] = None
    with_video_audio: bool = False


class MultimodalEmbeddingRequest(BaseModel):
    items: list[MultimodalItemPayload]
    dimensions: Optional[int] = Field(default=None, ge=1, le=NATIVE_DIM)
    encoding_format: Literal["float", "base64"] = "float"
    max_soft_tokens: Optional[int] = None
    fps: int = Field(default=1, ge=1, le=30)
    max_frames: int = Field(default=32, ge=1, le=128)
    add_timestamps: bool = False


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(max_length=MAX_RERANK_DOCUMENTS)
    top_n: Optional[int] = Field(default=None, ge=1)


class AudioProbeRequest(BaseModel):
    audio: Union[str, list[str]]
    en_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class TextProbeRequest(BaseModel):
    text: Union[str, list[str]]
    en_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


def _encode_vector(vec: np.ndarray, fmt: str) -> Union[list[float], str]:
    arr = np.ascontiguousarray(vec, dtype=np.float32)
    if fmt == "base64":
        return base64.b64encode(arr.tobytes()).decode("ascii")
    return [float(x) for x in arr.tolist()]


def _parse_openai_item(raw: Any, default_task: Optional[str], title: Optional[str]) -> MultimodalItem:
    if isinstance(raw, str):
        return MultimodalItem(text=raw, task=default_task, title=title)
    if isinstance(raw, dict):
        # Support either our MultimodalItem schema or OpenAI content-part lists
        if "content" in raw and isinstance(raw["content"], list):
            texts: list[str] = []
            images: list[str] = []
            audio: list[str] = []
            videos: list[str] = []
            for part in raw["content"]:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and part.get("text"):
                    texts.append(str(part["text"]))
                elif ptype in ("image", "image_url"):
                    img = part.get("image") or part.get("path") or part.get("url")
                    if isinstance(part.get("image_url"), dict):
                        img = part["image_url"].get("url")
                    elif isinstance(part.get("image_url"), str):
                        img = part["image_url"]
                    if img:
                        images.append(str(img))
                        texts.append("<|image|>")
                elif ptype in ("audio", "input_audio"):
                    aud = part.get("audio") or part.get("path") or part.get("url")
                    if aud:
                        audio.append(str(aud))
                        texts.append("<|audio|>")
                elif ptype in ("video", "video_url"):
                    vid = part.get("video") or part.get("path") or part.get("url")
                    if vid:
                        videos.append(str(vid))
                        texts.append("<|video|>")
            return MultimodalItem(
                text=" ".join(texts) if texts else None,
                images=images,
                audio=audio,
                videos=videos,
                task=raw.get("task", default_task),
                title=raw.get("title", title),
                with_video_audio=bool(raw.get("with_video_audio", False)),
            )
        return MultimodalItem(
            text=raw.get("text"),
            images=list(raw.get("images") or ([] if not raw.get("image") else [raw["image"]])),
            audio=list(raw.get("audio") or []),
            videos=list(raw.get("videos") or ([] if not raw.get("video") else [raw["video"]])),
            task=raw.get("task", default_task),
            title=raw.get("title", title),
            with_video_audio=bool(raw.get("with_video_audio", False)),
        )
    raise ValueError(f"Unsupported embedding input type: {type(raw).__name__}")


def _host_name(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def create_app(
    *,
    model_id: Optional[str] = None,
    mode: Optional[ModalityMode] = None,
    preload: bool = False,
    idle_timeout: int = 300,
    auto_upgrade: bool = True,
    gpu_gate: Optional[InteractiveGPUGate] = None,
    db_path: Optional[Path] = None,
    watch_state_dir: Optional[Path] = None,
    watch_config_path: Optional[Path] = None,
    allowed_hosts: Optional[Sequence[str]] = LOOPBACK_HOSTS,
    allowed_origins: Sequence[str] = (),
    watch_command_prefix: Optional[list[str]] = None,
    helper_factory: Optional[Any] = None,
    rerank_model: Optional[str] = None,
) -> FastAPI:
    """Create the FastAPI app for local EmbeddingGemma 2 inference, search and Watch.

    `allowed_hosts` lists the Host names accepted (None accepts any, for a server bound to a
    network address on purpose). Requests that carry an `Origin` header, which browsers add
    and local clients like Raycast don't, are refused unless the origin is in `allowed_origins`.
    """
    from . import watch_settings
    from .engine_common import BACKEND
    from .server_library import build_library_router
    from .server_model import build_model_router
    from .server_runtime import RuntimeCheck, build_runtime_router
    from .server_watch import WatchJobRunner, build_watch_router
    from .activity import Job, Stops, build_activity_router, from_download
    from .activity import item as activity_item
    engine = EmbeddingEngine(
        model_id=model_id or DEFAULT_MODEL_ID,
        mode=mode if preload else None,
        auto_upgrade=auto_upgrade,
    )
    gate = gpu_gate if gpu_gate is not None else InteractiveGPUGate(default_interactive_lock_path())
    # Nothing loads until the first /v1/rerank request.
    reranker = Reranker(rerank_model, backend=BACKEND, load_lock=getattr(engine, "_lock", None))

    def with_room(call: Any, *args: Any, **kwargs: Any) -> Any:
        """Run an embedding call; if it runs out of memory while the reranker is loaded, drop that and retry."""
        try:
            return call(*args, **kwargs)
        except Exception as exc:
            if not (reranker.is_loaded and is_out_of_memory(exc)):
                raise
        reranker.unload()
        return call(*args, **kwargs)

    def free_models() -> None:
        engine.unload(keep_tokenizer=True)
        reranker.unload()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()

        async def idle_watcher() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=IDLE_CHECK_SECONDS)
                except asyncio.TimeoutError:
                    pass
                if (
                    idle_timeout > 0
                    and engine.is_loaded
                    and engine.last_used_at > 0
                    and (time.monotonic() - engine.last_used_at) >= idle_timeout
                ):
                    engine.unload(keep_tokenizer=True)
                if (
                    idle_timeout > 0
                    and reranker.is_loaded
                    and (time.monotonic() - reranker.last_used_at) >= idle_timeout
                ):
                    reranker.unload()

        watcher_task = asyncio.create_task(idle_watcher()) if idle_timeout > 0 else None
        try:
            yield
        finally:
            stop_event.set()
            if watcher_task is not None:
                watcher_task.cancel()
            # A Watch run started here stops with the server; its progress so far stays saved.
            # Called directly: the server is shutting down, so a short wait here blocks nothing.
            watch_runner.close()
            runtime_check.close()
            app.state.pytorch_install.close()
            engine.unload()
            reranker.unload()

    app = FastAPI(
        title="evsearch",
        description="Local multimodal embeddings server powered by EmbeddingGemma 2 (MLX or PyTorch backend)",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.reranker = reranker
    app.state.gpu_gate = gate
    # Without a --db, the index follows the model picked in the launcher (one index each).
    follows_model = db_path is None
    try:
        picked = load_choice() if follows_model else None
    except OwnModelError as exc:
        # Start anyway, so the launcher can put it right. Watch and own-model search still refuse.
        print(exc, file=sys.stderr, flush=True)
        picked = None
    app.state.db_path = Path(db_path or index_path(picked)).expanduser().resolve()
    app.state.watch_state_dir = Path(watch_state_dir or DEFAULT_WATCH_STATE_DIR).expanduser().resolve()
    app.state.watch_config_path = Path(
        watch_config_path or watch_settings.default_watch_config_path()
    ).expanduser().absolute()
    watch_runner = WatchJobRunner()
    app.state.watch_runner = watch_runner
    # Where child processes say how far their downloads are, and what was stopped by hand.
    progress_dir = app.state.watch_state_dir / "progress"
    watch_runner.progress_path = progress_dir / "watch.json"
    stops = Stops(app.state.watch_state_dir / "stopped.json")
    tune_command = [*(watch_command_prefix or [sys.executable, "-m", "evsearch.cli"]), "tune", "--json"]
    runtime_check = RuntimeCheck(tune_command, progress_path=progress_dir / "check.json")
    app.state.runtime_check = runtime_check
    pytorch_install = RuntimeCheck(tune_command, progress_path=progress_dir / "pytorch.json")
    app.state.pytorch_install = pytorch_install

    def engine_busy() -> Optional[str]:
        if runtime_check.running:
            return "Wait for the speed check to finish first."
        return "Wait for PyTorch to be added first." if pytorch_install.running else None
    hosts = None if allowed_hosts is None else frozenset(h.strip("[]").lower() for h in allowed_hosts)
    origins = frozenset(o.rstrip("/").lower() for o in allowed_origins)

    @app.middleware("http")
    async def local_only(request: Request, call_next: Any) -> Any:
        if hosts is not None and _host_name(request.headers.get("host", "")) not in hosts:
            return JSONResponse(status_code=403, content={"detail": "Unknown Host header for a local server."})
        origin = request.headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in origins:
            return JSONResponse(status_code=403, content={"detail": "Requests from web pages are not accepted."})
        # A picture or script tag on a web page sends no Origin header, but browsers mark it
        # with Sec-Fetch-Site. Without this, any site could load /v1/thumbnail as an image and
        # learn which of your files are indexed. Local apps don't send the header.
        if origin is None and request.headers.get("sec-fetch-site", "").lower() in ("cross-site", "same-site"):
            return JSONResponse(status_code=403, content={"detail": "Requests from web pages are not accepted."})
        return await call_next(request)

    @app.middleware("http")
    async def log_timings(request: Request, call_next: Any) -> Any:
        # One line per search, and one per Watch start or stop with the app that asked, so a
        # slow search or an update nobody expected can be traced from the server log.
        path = request.url.path
        searching = path.startswith("/v1/search")
        watch_call = request.method == "POST" and path.startswith("/v1/watch/run")
        if not (searching or watch_call):
            return await call_next(request)
        timings: dict[str, Any] = {}
        token = _REQUEST_TIMINGS.set(timings)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            _REQUEST_TIMINGS.reset(token)
            total_ms = (time.perf_counter() - started) * 1000
            stamp = time.strftime("%H:%M:%S")
            if searching:
                parts = [f"{path.removeprefix('/v1/')} {total_ms:.0f} ms"]
                if "embed_ms" in timings:
                    parts.append(f"query {timings['embed_ms']:.0f} ms")
                    if timings.get("loaded_model"):
                        parts.append("loaded the model first")
                parts.append(str(status))
                print(f"[{stamp}] " + " · ".join(parts), file=sys.stderr, flush=True)
            else:
                agent = (request.headers.get("user-agent") or "unknown app")[:80]
                action = "stop update" if path.endswith("/cancel") else "start update"
                print(f"[{stamp}] {action} from {agent} · {status}", file=sys.stderr, flush=True)

    def embed_query(
        text: Optional[str], *, image: Optional[str] = None, audio: Optional[str] = None,
        video: Optional[str] = None, model_id: Optional[str], dim: Optional[int],
    ) -> np.ndarray:
        """Embed a search query with this server's engine, matching the index's model and dim."""
        from .engine import resolve_model_id

        if is_own(model_id):
            # Your own model runs in its own server, so it needs neither the GPU gate nor this engine.
            own = engine_for(model_id)
            if image or audio or video:
                item = MultimodalItem(
                    text=text, images=[image] if image else [], audio=[audio] if audio else [],
                    videos=[video] if video else [],
                )
                return own.embed_items([item], dim=dim)[0]
            return own.embed_texts([text or ""], dim=dim)[0]
        if model_id and resolve_model_id(model_id) != resolve_model_id(engine.model_id):
            raise HTTPException(
                status_code=409,
                detail=f"The index was built with {model_id}, but this server runs {engine.model_id}. "
                f"Start it with `evsearch serve --model {model_id}`.",
            )
        timings = _REQUEST_TIMINGS.get()
        started = time.perf_counter()
        was_loaded = bool(getattr(engine, "is_loaded", True))
        try:
            with gate.interactive():
                if not (image or audio or video):
                    return with_room(engine.embed_texts, [text or ""], task="SearchQuery", dim=dim)[0]
                item = MultimodalItem(
                    text=text, images=[image] if image else [], audio=[audio] if audio else [],
                    videos=[video] if video else [], task="SearchQuery" if text else None,
                )
                return with_room(engine.embed_items, [item], dim=dim)[0]
        finally:
            if timings is not None:
                timings["embed_ms"] = timings.get("embed_ms", 0.0) + (time.perf_counter() - started) * 1000
                timings["loaded_model"] = timings.get("loaded_model", False) or not was_loaded

    search_reranker = SearchReranker(reranker)
    app.include_router(build_library_router(
        db_path=lambda: app.state.db_path,
        embed_query=embed_query,
        search_reranker=search_reranker,
        gate=gate,
        **({"helper_factory": helper_factory} if helper_factory is not None else {}),
    ))
    watch_router = build_watch_router(
        db_path=lambda: app.state.db_path,
        state_dir=lambda: app.state.watch_state_dir,
        config_path=lambda: app.state.watch_config_path,
        runner=watch_runner,
        command_prefix=watch_command_prefix,
        # Free this server's weights first: the Watch child loads its own copy.
        before_run=free_models,
        blocked=engine_busy,
    )
    app.include_router(watch_router)

    def switch_index(choice: Any) -> Path:
        if follows_model:
            app.state.db_path = index_path(choice).expanduser().resolve()
        engine.unload(keep_tokenizer=True)
        return app.state.db_path

    app.include_router(build_model_router(
        switch_index=switch_index,
        db_path=lambda: app.state.db_path,
        config_path=lambda: app.state.watch_config_path,
        watch_runner=watch_runner,
        busy=engine_busy,
    ))
    runtime_router = build_runtime_router(
        check=runtime_check,
        backend=BACKEND,
        unload=free_models,
        watch_busy=watch_runner.is_running,
        install=pytorch_install,
        stops=stops,
    )
    app.include_router(runtime_router)

    def pytorch_line() -> Optional[dict[str, Any]]:
        if not pytorch_install.running:
            return None
        if pytorch_install.preparing:  # The installer doesn't say how far it is.
            return activity_item("pytorch", f"Adding PyTorch, about {PYTORCH_DOWNLOAD_GB:g} GB")
        return from_download("pytorch", pytorch_install.progress(), "Checking PyTorch")

    def check_line() -> Optional[dict[str, Any]]:
        if not runtime_check.running:
            return None
        return from_download("check", runtime_check.progress(), "Timing your computer")

    def reranker_line() -> Optional[dict[str, Any]]:
        if not search_reranker.downloading:
            return None
        return from_download("reranker", search_reranker.progress, "Downloading the reranker")

    app.include_router(build_activity_router(stops=stops, jobs=[
        Job("pytorch", running=pytorch_line, stop=pytorch_install.stop, resume=runtime_router.add_pytorch,
            stopped_title="Adding PyTorch stopped", run=lambda: pytorch_install.runs),
        Job("check", running=check_line, stop=runtime_check.stop, resume=runtime_router.start_check,
            stopped_title="Speed check stopped", run=lambda: runtime_check.runs),
        Job("reranker", running=reranker_line, stop=search_reranker.stop_download,
            resume=lambda: search_reranker.set_enabled(True), stopped_title="Reranker download stopped",
            waiting=lambda: not reranker.is_downloaded(), run=lambda: search_reranker.runs),
        watch_router.job,
    ]))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        stats = engine.memory_stats()
        stats["status"] = "ok"
        stats["idle_timeout_seconds"] = idle_timeout
        stats["api_version"] = API_VERSION
        stats["db_path"] = str(app.state.db_path)
        stats["reranker"] = {"model": reranker.model_id, "loaded": reranker.is_loaded}
        return stats

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "owned_by": f"local-{BACKEND}",
                    "capabilities": ["text", "code", "image", "audio", "video", "multimodal"],
                    "dimensions": [128, 256, 512, 768],
                }
            ],
        }

    warming = threading.Lock()

    def index_has_vectors() -> bool:
        path = app.state.db_path
        if not path.is_file():
            return False
        with StoreV2(path) as store:
            stats = store.stats()
        # An index from your own model needs nothing loaded here.
        return bool(stats["vectors"]) and not is_own(stats["model_id"])

    def warm_up() -> None:
        try:
            # With nothing indexed, a search doesn't need the model, so don't load it.
            if index_has_vectors():
                with gate.interactive():
                    engine.embed_texts(["warm up"], task="SearchQuery")
        except Exception as exc:  # The search that follows reports any real problem.
            print(f"[{time.strftime('%H:%M:%S')}] warm-up failed: {exc}", file=sys.stderr, flush=True)
        finally:
            warming.release()

    @app.post("/v1/warm", status_code=202)
    async def warm() -> dict[str, Any]:
        """Start loading the model in the background, so a search that follows soon doesn't wait.

        The search window calls this when it opens, because loading after a break takes several
        seconds. It returns at once, and does nothing while an update or the speed check started here is running.
        """
        loaded = bool(getattr(engine, "is_loaded", False))
        if not loaded and not watch_runner.is_running() and not engine_busy() and warming.acquire(blocking=False):
            threading.Thread(target=warm_up, name="evsearch-warm-up", daemon=True).start()
        return {"loaded": loaded}

    @app.post("/v1/unload")
    async def unload_model() -> dict[str, Any]:
        engine.unload(keep_tokenizer=True)
        await asyncio.to_thread(reranker.unload)
        return {"status": "unloaded", **engine.memory_stats()}

    @app.post("/v1/embeddings")
    async def openai_embeddings(req: OpenAIEmbeddingRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_inputs = req.input if isinstance(req.input, list) else [req.input]
        if not raw_inputs:
            raise HTTPException(status_code=400, detail="`input` must not be empty.")

        try:
            with gate.interactive():
                if all(isinstance(x, str) for x in raw_inputs):
                    vecs = await asyncio.to_thread(
                        with_room,
                        engine.embed_texts,
                        raw_inputs,  # type: ignore[arg-type]
                        task=req.task,
                        titles=req.titles,
                        dim=req.dimensions,
                    )
                else:
                    items = [
                        _parse_openai_item(
                            raw,
                            default_task=req.task,
                            title=req.titles[i] if req.titles and i < len(req.titles) else None,
                        )
                        for i, raw in enumerate(raw_inputs)
                    ]
                    vecs = await asyncio.to_thread(
                        with_room,
                        engine.embed_items,
                        items,
                        dim=req.dimensions,
                    )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": _encode_vector(vecs[idx], req.encoding_format),
                }
                for idx in range(vecs.shape[0])
            ],
            "model": req.model or engine.model_id,
            "dimensions": int(vecs.shape[1]),
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    @app.post("/v1/embeddings/multimodal")
    async def multimodal_embeddings(req: MultimodalEmbeddingRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not req.items:
            raise HTTPException(status_code=400, detail="`items` must not be empty.")

        items = [
            MultimodalItem(
                text=it.text,
                images=it.images,
                audio=it.audio,
                videos=it.videos,
                task=it.task,
                title=it.title,
                with_video_audio=it.with_video_audio,
            )
            for it in req.items
        ]
        try:
            with gate.interactive():
                vecs = await asyncio.to_thread(
                    with_room,
                    engine.embed_items,
                    items,
                    dim=req.dimensions,
                    max_soft_tokens=req.max_soft_tokens,
                    fps=req.fps,
                    max_frames=req.max_frames,
                    add_timestamps=req.add_timestamps,
                )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        item_probes = engine.last_item_audio_probes
        item_text_probes = engine.last_item_text_probes
        data_rows: list[dict[str, Any]] = []
        for idx in range(vecs.shape[0]):
            row: dict[str, Any] = {
                "object": "embedding",
                "index": idx,
                "embedding": _encode_vector(vecs[idx], req.encoding_format),
            }
            if idx < len(item_probes) and item_probes[idx]:
                row["audio_probe"] = (
                    item_probes[idx][0].to_dict()
                    if len(item_probes[idx]) == 1
                    else [p.to_dict() for p in item_probes[idx]]
                )
            if idx < len(item_text_probes) and item_text_probes[idx] is not None:
                row["text_probe"] = item_text_probes[idx].to_dict()
            data_rows.append(row)

        return {
            "object": "list",
            "data": data_rows,
            "model": engine.model_id,
            "dimensions": int(vecs.shape[1]),
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/v1/rerank")
    async def rerank(req: RerankRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="`query` must not be empty.")
        if not req.documents:
            raise HTTPException(status_code=400, detail="`documents` must not be empty.")
        try:
            with gate.interactive():
                ranked = await asyncio.to_thread(reranker.rerank, req.query, req.documents, req.top_n)
        except RerankError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "results": [{"index": index, "relevance_score": score} for index, score in ranked],
            "model": reranker.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    @app.post("/v1/audio/probe")
    async def audio_probe(req: AudioProbeRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        sources = req.audio if isinstance(req.audio, list) else [req.audio]
        if not sources:
            raise HTTPException(status_code=400, detail="`audio` must not be empty.")
        try:
            with gate.interactive():
                probes = await asyncio.to_thread(
                    with_room,
                    engine.classify_audio,
                    sources,
                    en_threshold=req.en_threshold,
                )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [{"index": idx, **p.to_dict()} for idx, p in enumerate(probes)],
            "model": engine.model_id,
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/v1/text/probe")
    async def text_probe(req: TextProbeRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        texts = req.text if isinstance(req.text, list) else [req.text]
        if not texts:
            raise HTTPException(status_code=400, detail="`text` must not be empty.")
        try:
            with gate.interactive():
                probes = await asyncio.to_thread(
                    with_room,
                    engine.classify_text,
                    texts,
                    en_threshold=req.en_threshold,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "object": "list",
            "data": [{"index": idx, **p.to_dict()} for idx, p in enumerate(probes)],
            "model": engine.model_id,
            "active_mode": engine.active_mode,
            "elapsed_ms": elapsed_ms,
        }

    return app
