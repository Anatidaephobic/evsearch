"""HTTP routes over the v0.2 index: search, find similar, chunk context, folder notes, thumbnails.

These are the endpoints a thin local client (the Raycast extension, a native app)
needs. They mirror `evsearch search`, `evsearch context` and the stdio MCP tools,
reading the same SQLite index, and they never index or change files.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import stat
import threading
from collections import OrderedDict
from urllib.parse import urlencode
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from .reranker import RerankUnsupported
from .search_rerank import RERANK_DEPTH
from .store_v2 import VALID_CENTERING_BUCKETS, StoreV2

# Hits whose file can be drawn as a picture, by file kind.
_THUMBNAIL_KINDS = {"image": "image", "video": "video_frame", "pdf": "pdf_page"}
_VISUAL_BUCKETS = frozenset({"image", "video", "composite_vision"})
MAX_TOP_K = 100


class SearchRequest(BaseModel):
    query: Optional[str] = Field(default=None, description="Text query; optional when a media query is given.")
    image: Optional[str] = Field(default=None, description="Query by an image file path or URL.")
    audio: Optional[str] = Field(default=None, description="Query by an audio file path or URL.")
    video: Optional[str] = Field(default=None, description="Query by a video file path or URL.")
    modalities: Optional[list[str]] = Field(
        default=None, description="Chunk buckets (text, image, audio, video, composite_vision, folder_gist) "
        "or file kinds (doc, code, pdf, image, video, audio, html).",
    )
    formats: Optional[list[str]] = Field(default=None, description="File kinds or extensions, e.g. pdf, md.")
    scope: Literal["personal", "code", "all"] = "personal"
    top_k: int = Field(default=10, ge=0, le=MAX_TOP_K)
    min_z: Optional[float] = Field(default=None, ge=0.0, description="Semantic gate; 0 turns it off.")
    languages: Optional[list[str]] = None
    roles: Optional[list[str]] = None
    exclude_noise: bool = False
    confident_only: bool = False
    group_by_file: bool = True
    with_thumbnail_only: bool = Field(
        default=False, description="Keep only hits that have a thumbnail (photos, video frames, PDF pages).",
    )
    rerank: bool = Field(
        default=True, description="Re-sort text passages with the reranker, when it is set up. `false` answers "
        "at once with the first order.",
    )


class RerankSetup(BaseModel):
    enabled: bool


class SimilarRequest(BaseModel):
    path: str
    chunk_index: int = Field(ge=0)
    modalities: Optional[list[str]] = None
    scope: Literal["personal", "code", "all"] = "all"
    top_k: int = Field(default=10, ge=0, le=MAX_TOP_K)
    include_same_file: bool = False
    with_thumbnail_only: bool = False


class ContextNote(BaseModel):
    path: str = Field(description="Folder (or file) the note applies to; inherited by everything under it.")
    description: str


def thumbnail_source(kind: str, bucket: Optional[str], loc_start: Optional[float]) -> Optional[str]:
    """How a hit's picture is made: "image", "video_frame", "pdf_page", or None."""
    source = _THUMBNAIL_KINDS.get(kind)
    if source == "image":
        return source
    if source == "video_frame" and bucket == "video" and loc_start is not None:
        return source
    if source == "pdf_page" and bucket in _VISUAL_BUCKETS and loc_start is not None and loc_start >= 1:
        return source
    return None


def _path_spellings(raw: str) -> list[str]:
    """Spellings of `raw` to look up, in order: as given, absolute, then with folder links resolved.

    Watch stores roots fully resolved (/tmp becomes /private/tmp on macOS) and never follows a
    file-name link, so after the exact spelling it tries the parent folders resolved, and only then
    the whole path. A spelling counts only if the index already holds it, so this can't widen what
    the endpoints read.
    """
    spellings = [raw]
    try:
        absolute = os.path.abspath(os.path.expanduser(raw))
        spellings.append(absolute)
        parent, leaf = os.path.split(absolute)
        spellings.append(os.path.join(os.path.realpath(parent), leaf))
        spellings.append(os.path.realpath(absolute))
    except (OSError, ValueError):
        pass
    return list(dict.fromkeys(spellings))


def indexed_file(store: Any, raw: str) -> tuple[str, Any]:
    """The index's own path for `raw` and its record, or (`raw`, None) when it isn't indexed."""
    for spelling in _path_spellings(raw):
        record = store.get_file(spelling)
        if record is not None:
            return str(record.path), record
    return raw, None


def _context_rows(contexts: Any) -> list[dict[str, str]]:
    return [{"path_prefix": prefix, "description": desc} for prefix, desc in contexts]


def _hit_row(rank: int, hit: Any, contexts: Any, weak: bool) -> dict[str, Any]:
    path = Path(hit.file_path)
    source = thumbnail_source(hit.kind, hit.centering_bucket, hit.loc_start)
    return {
        "rank": rank,
        "file_path": hit.file_path,
        "file_name": path.name,
        "folder": str(path.parent),
        "exists": os.path.lexists(hit.file_path),
        "scope": hit.scope,
        "kind": hit.kind,
        "centering_bucket": hit.centering_bucket,
        "score": round(hit.score, 6),
        "z": round(hit.z, 6),
        "z_dir": round(hit.z_dir, 6),
        "z_eff": round(hit.z_eff, 6),
        "cov": round(hit.cov, 6),
        "weak": weak,
        "chunk_index": hit.chunk_index,
        "loc_start": hit.loc_start,
        "loc_end": hit.loc_end,
        "preview": hit.preview,
        "contexts": _context_rows(contexts),
        "matched_terms": list(hit.matched_terms),
        "is_lookup": hit.is_lookup,
        "metadata": hit.metadata,
        "thumbnail": source if hit.chunk_index is not None else None,
        "thumbnail_url": (
            "/v1/thumbnail?" + urlencode({"path": hit.file_path, "chunk_index": hit.chunk_index})
            if source is not None and hit.chunk_index is not None else None
        ),
    }


class _ThumbnailCache:
    """Small in-memory LRU of encoded thumbnails, keyed by file identity and request."""

    def __init__(self, capacity: int = 128) -> None:
        self._capacity = capacity
        self._items: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> Optional[bytes]:
        with self._lock:
            data = self._items.get(key)
            if data is not None:
                self._items.move_to_end(key)
            return data

    def put(self, key: tuple[Any, ...], data: bytes) -> None:
        with self._lock:
            self._items[key] = data
            self._items.move_to_end(key)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)


def _encode_jpeg(image: Any, size: int) -> bytes:
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    image.thumbnail((size, size))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=82)
    return out.getvalue()


def _image_thumbnail(path: Path, size: int) -> bytes:
    from PIL import Image

    from .engine_common import register_heif

    register_heif()  # HEIC/HEIF photos.

    with Image.open(path) as image:
        image.draft("RGB", (size, size))
        return _encode_jpeg(image, size)


def _video_frame_thumbnail(path: Path, seconds: float, size: int) -> bytes:
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"could not open video: {path.name}")
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"could not read a frame at {seconds:g}s")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return _encode_jpeg(Image.fromarray(rgb), size)


def _pdf_page_thumbnail(path: Path, page: int, size: int, helper_factory: Callable[[], Any]) -> bytes:
    from tempfile import TemporaryDirectory

    from PIL import Image

    with helper_factory() as helper, TemporaryDirectory(prefix="evsearch-thumb-") as scratch:
        png = helper.render_pdf_page(path, int(page), Path(scratch), max_edge=max(size, 64))
        with Image.open(png) as image:
            return _encode_jpeg(image, size)


def _default_helper_factory() -> Any:
    from . import watch_v2

    return watch_v2.HelperClient()


def build_library_router(
    *,
    db_path: Callable[[], Path],
    embed_query: Callable[..., np.ndarray],
    helper_factory: Callable[[], Any] = _default_helper_factory,
    search_reranker: Optional[Any] = None,
    gate: Optional[Any] = None,
) -> APIRouter:
    """Routes over the index at `db_path()`; `embed_query` turns a query into a vector."""
    router = APIRouter()
    thumbnails = _ThumbnailCache()

    def open_store() -> StoreV2:
        path = db_path()
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"No index at {path}. Run `evsearch watch` or `evsearch index --deep` first.",
            )
        return StoreV2(path)

    def validate_modalities(values: Optional[list[str]]) -> Optional[list[str]]:
        if values is None:
            return None
        cleaned = [v.strip().lower() for v in values if isinstance(v, str) and v.strip()]
        return cleaned or None

    def rows_for(
        store: StoreV2, hits: list[Any], *, top_k: int, formats: set[str], with_thumbnail_only: bool,
        refetch_contexts: bool, skip: Callable[[Any], bool] = lambda _hit: False,
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        from .ranking_v2 import WEAK_HIT_RATIO

        def keep(hit: Any) -> bool:
            if skip(hit):
                return False
            if formats and not (
                hit.kind.lower() in formats or Path(hit.file_path).suffix.lower().lstrip(".") in formats
            ):
                return False
            if with_thumbnail_only and thumbnail_source(hit.kind, hit.centering_bucket, hit.loc_start) is None:
                return False
            return True

        kept = list(islice((h for h in hits if keep(h)), top_k))
        filtered = len(kept) != len(hits) or refetch_contexts
        top_score = kept[0].score if kept else 0.0
        rows = []
        for rank, hit in enumerate(kept, start=1):
            contexts = store.get_contexts_for_path(hit.file_path) if refetch_contexts else hit.contexts
            weak = (top_score > 0 and hit.score < WEAK_HIT_RATIO * top_score) if filtered else hit.weak
            rows.append(_hit_row(rank, hit, contexts, weak))
        return rows, kept

    def rerank_rows(
        store: StoreV2, query: str, rows: list[dict[str, Any]], hits: list[Any],
    ) -> tuple[list[dict[str, Any]], bool]:
        with gate.interactive() if gate is not None else contextlib.nullcontext():
            order, scores = search_reranker.reorder(store, query, hits)
        # "Weak" goes with the place in the list, so a passage moved up is shown with the strong ones.
        weak = [row["weak"] for row in rows]
        moved = [rows[i] for i in order]
        for position, (row, source) in enumerate(zip(moved, order)):
            row["rank"], row["weak"] = position + 1, weak[position]
            if source in scores:
                row["rerank_score"] = round(scores[source], 6)
        return moved, bool(scores)

    def run_search(req: SearchRequest) -> dict[str, Any]:
        from .ranking_v2 import default_min_z, search_v2

        query_text = (req.query or "").strip() or None
        has_media = bool(req.image or req.audio or req.video)
        if not query_text and not has_media:
            raise ValueError("Give a `query`, or an `image`, `audio` or `video` to search by.")
        modalities = validate_modalities(req.modalities)
        formats = {v.lstrip(".") for v in validate_modalities(req.formats) or []}
        scope = None if req.scope == "all" else req.scope
        query_mode = ("multimodal" if query_text else "media_only") if has_media else "text"
        post_filter = bool(formats) or req.with_thumbnail_only
        # Only a query in words can be reranked.
        may_rerank = bool(
            query_text and not has_media and req.top_k and search_reranker is not None and search_reranker.ready()
        )
        reranking = may_rerank and req.rerank
        # The reranker reads the best 20, also when fewer are asked for.
        keep = max(req.top_k, RERANK_DEPTH) if reranking else req.top_k
        reranked = available = False
        with open_store() as store:
            stats = store.stats()
            q_vec = None
            if stats["vectors"] and req.top_k:
                q_vec = embed_query(
                    query_text, image=req.image, audio=req.audio, video=req.video,
                    model_id=stats["model_id"], dim=stats["dim"],
                )
            elif has_media and not query_text:
                return {"query": req.query, "dim": stats["dim"], "count": 0, "hits": []}
            hits = search_v2(
                store,
                query_text=query_text,
                query_embedding=q_vec,
                query_mode=query_mode,
                modalities=modalities,
                scope=scope,
                # File-level filters run after ranking; rank every file so none is cut off by top_k.
                top_k=stats["files"] if post_filter and req.top_k else keep,
                group_by_file=req.group_by_file,
                min_z=default_min_z(req.min_z, stats["chunks"]),
                languages=validate_modalities(req.languages),
                roles=validate_modalities(req.roles),
                exclude_noise=req.exclude_noise,
                confident_only=req.confident_only,
                include_contexts=not post_filter,
            )
            rows, kept = rows_for(store, hits, top_k=keep, formats=formats,
                                  with_thumbnail_only=req.with_thumbnail_only, refetch_contexts=post_filter)
            if reranking:
                rows, reranked = rerank_rows(store, query_text, rows, kept)
                rows = rows[: req.top_k]
            elif may_rerank:
                available = bool(search_reranker.candidates(kept))
        return {
            "query": req.query, "dim": stats["dim"], "count": len(rows), "hits": rows,
            "reranked": reranked, "rerank_available": available,
        }

    def run_similar(req: SimilarRequest) -> dict[str, Any]:
        from .ranking_v2 import search_v2

        with open_store() as store:
            path, source = indexed_file(store, req.path)
            chunks = store.get_neighbor_chunks(path, req.chunk_index, window=0) if source is not None else []
            if not chunks:
                raise HTTPException(status_code=404, detail="That file and chunk aren't in the index.")
            chunk = chunks[0]
            vectors = store.get_vectors([chunk.chunk_key]) if chunk.chunk_key else {}
            if chunk.chunk_key not in vectors:
                raise HTTPException(
                    status_code=409,
                    detail="That chunk has no vector yet (text-only or still waiting for Watch), so "
                    "there is nothing to compare it with.",
                )
            vec = np.asarray(vectors[chunk.chunk_key], dtype=np.float32).reshape(-1)
            stats = store.stats()
            post_filter = req.with_thumbnail_only or not req.include_same_file
            hits = search_v2(
                store,
                query_embedding=vec,
                query_mode="media_only",
                modalities=validate_modalities(req.modalities),
                scope=None if req.scope == "all" else req.scope,
                top_k=stats["files"] if post_filter and req.top_k else req.top_k,
                group_by_file=True,
                include_contexts=False,
            )
            source_id = source.id
            rows, _ = rows_for(
                store, hits, top_k=req.top_k, formats=set(), with_thumbnail_only=req.with_thumbnail_only,
                refetch_contexts=True,
                skip=(lambda hit: hit.file_id == source_id) if not req.include_same_file else (lambda _hit: False),
            )
        return {"path": path, "chunk_index": req.chunk_index, "count": len(rows), "hits": rows}

    @router.post("/v1/search")
    async def search(req: SearchRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(run_search, req)
        except HTTPException:
            raise
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if search_reranker is not None:
        @router.get("/v1/rerank/setup")
        async def rerank_status(engine: Optional[Literal["llama-gpu", "llama-cpu", "torch"]] = None) -> dict[str, Any]:
            # `engine` is one picked in setup that isn't in use yet.
            return await asyncio.to_thread(search_reranker.status, engine)

        @router.post("/v1/rerank/setup")
        async def rerank_setup(req: RerankSetup) -> dict[str, Any]:
            def apply() -> dict[str, Any]:
                search_reranker.set_enabled(req.enabled)
                if req.enabled:
                    search_reranker.time_when_ready(gate.interactive if gate is not None else None)
                return search_reranker.status()

            try:
                return await asyncio.to_thread(apply)
            except RerankUnsupported as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/v1/search/similar")
    async def similar(req: SimilarRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(run_similar, req)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/v1/context")
    async def chunk_context(
        path: str = Query(min_length=1),
        chunk_index: int = Query(ge=0),
        window: int = Query(default=2, ge=0, le=20),
    ) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            with open_store() as store:
                indexed, file_rec = indexed_file(store, path)
                chunks = store.get_neighbor_chunks(indexed, chunk_index, window=window) if file_rec else []
                contexts = store.get_contexts_for_path(indexed)
            return {
                "path": indexed,
                "chunk_index": chunk_index,
                "window": window,
                "found": file_rec is not None,
                "scope": file_rec.scope if file_rec is not None else None,
                "kind": file_rec.kind if file_rec is not None else None,
                "contexts": _context_rows(contexts),
                "chunks": [
                    {
                        "chunk_index": c.chunk_index,
                        "centering_bucket": c.centering_bucket,
                        "loc_start": c.loc_start,
                        "loc_end": c.loc_end,
                        "preview": c.preview,
                        "metadata": c.metadata,
                    }
                    for c in chunks
                ],
            }

        return await asyncio.to_thread(run)

    @router.get("/v1/contexts")
    async def list_contexts() -> dict[str, Any]:
        path = db_path()
        if not path.is_file():
            return {"contexts": []}

        def run() -> list[tuple[str, str]]:
            with StoreV2(path) as store:
                return store.list_contexts()

        return {"contexts": _context_rows(await asyncio.to_thread(run))}

    def _note_prefix(raw: str) -> Path:
        if not raw.strip():
            raise HTTPException(status_code=400, detail="`path` cannot be blank.")
        expanded = Path(raw.strip()).expanduser()
        if not expanded.is_absolute():
            raise HTTPException(status_code=400, detail="Use a full path for a folder note.")
        return expanded.resolve()

    @router.put("/v1/contexts")
    async def put_context(note: ContextNote) -> dict[str, Any]:
        prefix = _note_prefix(note.path)
        description = note.description.strip()
        if not description:
            raise HTTPException(status_code=400, detail="`description` cannot be blank.")
        target = db_path()

        def run() -> None:
            # Like `evsearch context add`, this may create the index file.
            with StoreV2(target) as store:
                store.set_context(prefix, description)

        await asyncio.to_thread(run)
        return {"path_prefix": str(prefix), "description": description}

    @router.delete("/v1/contexts")
    async def delete_context(path: str = Query(min_length=1)) -> dict[str, Any]:
        prefix = _note_prefix(path)
        target = db_path()
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"No folder note for {prefix}.")

        def run() -> bool:
            with StoreV2(target) as store:
                return store.delete_context(prefix)

        if not await asyncio.to_thread(run):
            raise HTTPException(status_code=404, detail=f"No folder note for {prefix}.")
        return {"removed": str(prefix)}

    @router.get("/v1/thumbnail")
    async def thumbnail(
        path: str = Query(min_length=1),
        chunk_index: int = Query(default=0, ge=0),
        size: int = Query(default=256, ge=32, le=1024),
    ) -> Response:
        def run() -> bytes:
            # Only files that Watch or `index --deep` already took in, so this can't read anything else.
            with open_store() as store:
                # Look up and then read only the index's own spelling of the path.
                indexed, file_rec = indexed_file(store, path)
                chunks = store.get_neighbor_chunks(indexed, chunk_index, window=0) if file_rec else []
            if file_rec is None:
                raise HTTPException(status_code=404, detail="That file isn't in the index.")
            chunk = chunks[0] if chunks else None
            source = thumbnail_source(
                file_rec.kind, chunk.centering_bucket if chunk else None, chunk.loc_start if chunk else None,
            )
            if source is None and file_rec.kind == "image":
                source = "image"
            if source is None:
                raise HTTPException(status_code=404, detail="There's no picture for that hit.")
            try:
                info = os.lstat(indexed)
            except OSError:
                raise HTTPException(status_code=404, detail="The file is no longer there.") from None
            if not stat.S_ISREG(info.st_mode):
                raise HTTPException(status_code=404, detail="That path is no longer a regular file.")
            key = (indexed, info.st_mtime_ns, info.st_size, source, chunk.loc_start if chunk else None, size)
            if (cached := thumbnails.get(key)) is not None:
                return cached
            try:
                if source == "image":
                    data = _image_thumbnail(Path(indexed), size)
                elif source == "video_frame":
                    assert chunk is not None and chunk.loc_start is not None
                    data = _video_frame_thumbnail(Path(indexed), chunk.loc_start, size)
                else:
                    assert chunk is not None and chunk.loc_start is not None
                    data = _pdf_page_thumbnail(Path(indexed), int(chunk.loc_start), size, helper_factory)
            except FileNotFoundError as exc:
                # On macOS a PDF page needs the optional EvsearchHelper app.
                raise HTTPException(status_code=404, detail=f"Can't draw this preview here: {exc}") from exc
            except Exception as exc:
                raise HTTPException(status_code=415, detail=f"Can't draw this preview: {exc}") from exc
            thumbnails.put(key, data)
            return data

        data = await asyncio.to_thread(run)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

    return router


__all__ = [
    "SearchRequest",
    "SimilarRequest",
    "ContextNote",
    "VALID_CENTERING_BUCKETS",
    "build_library_router",
    "thumbnail_source",
]
