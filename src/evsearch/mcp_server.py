"""Read-only stdio MCP server for EmbeddingGemma 2 v0.2 retrieval."""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

import numpy as np

from .ranking_v2 import default_min_z, search_v2
from .own_model import engine_for, is_own
from .store_v2 import DEFAULT_DB_V2_PATH, StoreV2

MCP_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-03-26",
    "2024-11-05",
)
SERVER_NAME = "evsearch"
SERVER_VERSION = "0.2.0"

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_TOOLS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "name": "search",
        "description": (
            "Search the local evsearch v0.2 multimodal index using calibrated per-bucket "
            "z-scores fused with FTS5 lexical coverage, folder contexts, and source locations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language, code, or exact-ID search query.",
                },
                "modalities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional modality or file-kind filters (e.g. text, image, audio, "
                        "video, composite_vision, folder_gist, code, pdf, screenshot)."
                    ),
                },
                "scope": {
                    "type": ["string", "null"],
                    "enum": ["personal", "code", None],
                    "default": "personal",
                    "description": "Index scope to search ('personal', 'code', or null for all).",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "default": 10,
                    "description": "Maximum number of hits to return (0..100).",
                },
                "group_by_file": {
                    "type": "boolean",
                    "default": True,
                    "description": "Return each file's best-scoring chunk when true, or individual chunks when false.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "get_context",
        "description": (
            "Fetch neighboring chunks [chunk_index - window, chunk_index + window] and "
            "inherited folder context descriptions from SQLite without re-reading large files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Indexed file path returned by `search`.",
                },
                "chunk_index": {
                    "type": "integer",
                    "description": "Target chunk index within the file.",
                },
                "window": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 20,
                    "default": 2,
                    "description": "Number of neighboring chunks before and after `chunk_index` (0..20).",
                },
            },
            "required": ["path", "chunk_index"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
)


def _default_engine_factory(model_id: Optional[str]) -> Any:
    if is_own(model_id):
        return engine_for(model_id)
    from .engine import EmbeddingEngine

    return EmbeddingEngine(model_id=model_id, mode="text")


class _LazyQueryEmbedder:
    """Thread-safe lazy text query embedder with idle auto-unload and stdout suppression."""

    def __init__(
        self,
        *,
        model_id: Optional[str] = None,
        dim: Optional[int] = None,
        idle_timeout: float = 300.0,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        engine_factory: Optional[Callable[[Optional[str]], Any]] = None,
    ) -> None:
        self._model_id = model_id
        self._dim = dim
        self._idle_timeout = max(0.0, float(idle_timeout))
        self._embed_fn = embed_fn
        self._engine_factory = engine_factory or _default_engine_factory

        self._lock = threading.Lock()
        self._engine: Any = None
        self._engine_model_id: Optional[str] = None
        self._timer: Optional[threading.Timer] = None
        self._closed = False

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_timer_locked()
        if self._closed or self._idle_timeout <= 0.0 or self._engine is None:
            return
        timer = threading.Timer(self._idle_timeout, self.unload)
        timer.daemon = True
        timer.start()
        self._timer = timer

    def embed_query(
        self,
        query: str,
        *,
        model_id: Optional[str] = None,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        resolved_model = self._model_id or model_id
        resolved_dim = self._dim if self._dim is not None else dim

        with self._lock:
            if self._closed:
                raise RuntimeError("Query embedder is closed.")
            self._cancel_timer_locked()

            with contextlib.redirect_stdout(sys.stderr):
                if self._embed_fn is not None:
                    vec = np.asarray(self._embed_fn(query), dtype=np.float32).reshape(-1)
                else:
                    if self._engine is None or (
                        resolved_model is not None and self._engine_model_id != resolved_model
                    ):
                        if self._engine is not None:
                            self._engine.unload()
                        self._engine = self._engine_factory(resolved_model)
                        self._engine_model_id = resolved_model
                    mat = self._engine.embed_texts([query], task="SearchQuery", dim=resolved_dim)
                    vec = np.asarray(mat[0], dtype=np.float32).reshape(-1)

            self._schedule_idle_unload_locked()
            return vec

    def unload(self) -> None:
        with self._lock:
            self._cancel_timer_locked()
            if self._engine is not None:
                with contextlib.redirect_stdout(sys.stderr):
                    unload = self._engine.unload
                    try:
                        inspect.signature(unload).bind(keep_tokenizer=True)
                    except (TypeError, ValueError):
                        # Custom engine factories may still provide a no-argument unload().
                        unload()
                    else:
                        unload(keep_tokenizer=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_timer_locked()
            if self._engine is not None:
                with contextlib.redirect_stdout(sys.stderr):
                    self._engine.unload()
                self._engine = None
                self._engine_model_id = None


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": int(code), "message": message}}


def _tool_ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "isError": False,
    }


def _tool_err(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class EvsearchMCPServer:
    """Read-only stdio MCP server exposing `search` and `get_context` over `StoreV2`."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_V2_PATH,
        model_id: Optional[str] = None,
        dim: Optional[int] = None,
        idle_timeout: float = 300.0,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        engine_factory: Optional[Callable[[Optional[str]], Any]] = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self._embedder = _LazyQueryEmbedder(
            model_id=model_id,
            dim=dim,
            idle_timeout=idle_timeout,
            embed_fn=embed_fn,
            engine_factory=engine_factory,
        )

    def close(self) -> None:
        self._embedder.close()

    def _open_existing_store(self) -> StoreV2:
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"Index database does not exist at {self.db_path}. Run `evsearch index` first."
            )
        return StoreV2(self.db_path)

    def _run_search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("`query` must be a non-empty string.")

        modalities = arguments.get("modalities")
        if modalities is not None:
            if not isinstance(modalities, list) or not all(
                isinstance(m, str) and m.strip() for m in modalities
            ):
                raise ValueError("`modalities` must be a list of non-empty strings.")

        scope = arguments.get("scope", "personal")
        if scope is not None and scope not in ("personal", "code"):
            raise ValueError("`scope` must be 'personal', 'code', or null.")

        top_k = arguments.get("top_k", 10)
        if not _is_strict_int(top_k) or top_k < 0 or top_k > 100:
            raise ValueError("`top_k` must be an integer between 0 and 100.")

        group_by_file = arguments.get("group_by_file", True)
        if not isinstance(group_by_file, bool):
            raise ValueError("`group_by_file` must be a boolean.")

        with self._open_existing_store() as store:
            stats = store.stats()
            query_embedding: Optional[np.ndarray] = None
            if int(stats.get("vectors", 0)) > 0:
                meta = store.get_meta()
                db_model = meta.get("model_id")
                db_dim = int(meta["dim"]) if "dim" in meta else None
                query_embedding = self._embedder.embed_query(
                    query,
                    model_id=db_model,
                    dim=db_dim,
                )

            hits = search_v2(
                store,
                query_text=query,
                query_embedding=query_embedding,
                modalities=modalities or None,
                scope=scope,
                top_k=top_k,
                group_by_file=group_by_file,
                min_z=default_min_z(None, int(stats.get("chunks", 0))),
                include_contexts=True,
            )

        return {
            "query": query,
            "scope": scope,
            "count": len(hits),
            "hits": [
                {
                    "file_path": h.file_path,
                    "scope": h.scope,
                    "kind": h.kind,
                    "score": round(h.score, 6),
                    "z": round(h.z, 6),
                    "z_dir": round(h.z_dir, 6),
                    "z_eff": round(h.z_eff, 6),
                    "cov": round(h.cov, 6),
                    "weak": h.weak,
                    "chunk_index": h.chunk_index,
                    "centering_bucket": h.centering_bucket,
                    "loc_start": h.loc_start,
                    "loc_end": h.loc_end,
                    "preview": h.preview,
                    "contexts": [
                        {"path_prefix": prefix, "description": desc}
                        for prefix, desc in h.contexts
                    ],
                    "matched_terms": list(h.matched_terms),
                    "is_lookup": h.is_lookup,
                    "metadata": h.metadata,
                }
                for h in hits
            ],
        }

    def _run_get_context(self, arguments: dict[str, Any]) -> dict[str, Any]:
        path = arguments.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("`path` must be a non-empty string.")

        chunk_index = arguments.get("chunk_index")
        if not _is_strict_int(chunk_index):
            raise ValueError("`chunk_index` must be an integer.")

        window = arguments.get("window", 2)
        if not _is_strict_int(window) or window < 0 or window > 20:
            raise ValueError("`window` must be an integer between 0 and 20.")

        with self._open_existing_store() as store:
            file_rec = store.get_file(path)
            chunks = store.get_neighbor_chunks(path, chunk_index, window=window)
            contexts = store.get_contexts_for_path(path)

        return {
            "path": path,
            "chunk_index": chunk_index,
            "window": window,
            "found": file_rec is not None,
            "scope": file_rec.scope if file_rec is not None else None,
            "kind": file_rec.kind if file_rec is not None else None,
            "contexts": [
                {"path_prefix": prefix, "description": desc}
                for prefix, desc in contexts
            ],
            "chunks": [
                {
                    "chunk_index": c.chunk_index,
                    "chunk_key": c.chunk_key,
                    "centering_bucket": c.centering_bucket,
                    "loc_start": c.loc_start,
                    "loc_end": c.loc_end,
                    "preview": c.preview,
                    "metadata": c.metadata,
                }
                for c in chunks
            ],
        }

    def _handle_tools_call(self, params: Any) -> tuple[Optional[tuple[int, str]], Optional[dict[str, Any]]]:
        if not isinstance(params, dict):
            return (-32602, "Invalid params: expected object."), None
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return (-32602, "Invalid params: missing tool `name`."), None
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return (-32602, "Invalid params: `arguments` must be an object."), None

        try:
            if tool_name == "search":
                return None, _tool_ok(self._run_search(arguments))
            if tool_name == "get_context":
                return None, _tool_ok(self._run_get_context(arguments))
            return None, _tool_err(f"Unknown tool: {tool_name}")
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            return None, _tool_err(str(exc))

    def handle_message(self, raw_line: str) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC 2.0 request/notification line and return a response dict or None."""
        try:
            msg = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return _jsonrpc_error(None, -32700, f"Parse error: {exc}")

        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            req_id = msg.get("id") if isinstance(msg, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

        method = msg.get("method")
        if not isinstance(method, str):
            return _jsonrpc_error(msg.get("id"), -32600, "Invalid Request: missing string `method`.")

        is_notification = "id" not in msg
        req_id = msg.get("id")
        params = msg.get("params")

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None if is_notification else _jsonrpc_result(req_id, {})

        if is_notification:
            return None

        if method == "initialize":
            req_version = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            )
            negotiated = (
                req_version
                if req_version in SUPPORTED_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": list(_TOOLS_SPEC)})

        if method == "tools/call":
            err, result = self._handle_tools_call(params)
            if err is not None:
                return _jsonrpc_error(req_id, err[0], err[1])
            return _jsonrpc_result(req_id, result)

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        *,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> int:
        """Serve newline-delimited JSON-RPC 2.0 MCP requests over stdio until EOF."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        try:
            for raw_line in in_stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                with contextlib.redirect_stdout(sys.stderr):
                    response = self.handle_message(stripped)
                if response is not None:
                    out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                    out_stream.flush()
            return 0
        finally:
            self.close()
