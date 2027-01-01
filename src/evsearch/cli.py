"""Command-line interface for the ultralight EmbeddingGemma 2 multimodal engine."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np

from .engine import (
    DEFAULT_MODEL_ID,
    MODEL_ALIASES,
    MRL_DIMS,
    NATIVE_DIM,
    TASK_PROMPTS,
    EmbeddingEngine,
    ModalityMode,
    MultimodalItem,
    resolve_model_id,
)
from .store import DEFAULT_DB_PATH, VectorStore, discover_files, file_sha256
from .own_model import default_db_path, default_model_id, engine_for, is_own, load_choice
from .store_v2 import DEFAULT_DB_V2_PATH, VALID_CENTERING_BUCKETS, StoreV2


def _add_common_model_args(parser: argparse.ArgumentParser, *, indexing: bool = False) -> None:
    model_default = f"Default: {DEFAULT_MODEL_ID}"
    dim_default = f"Default: {NATIVE_DIM}"
    if indexing:
        model_default += " (or existing model for --deep)"
        dim_default += " (existing dimension or 256 for --deep)"
    parser.add_argument(
        "--model",
        default=None if indexing else DEFAULT_MODEL_ID,
        help=f"HF model ID, local path, or alias ({', '.join(MODEL_ALIASES)}). {model_default}",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=None if indexing else NATIVE_DIM,
        help=f"Matryoshka output dimension (recommended: {', '.join(map(str, MRL_DIMS))}). {dim_default}",
    )


def _add_media_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-soft-tokens",
        type=int,
        default=None,
        choices=[70, 140, 280, 560, 1120],
        help="Vision soft-token budget per image/frame (default: 140).",
    )
    parser.add_argument("--fps", type=int, default=1, help="Video sampling FPS (default: 1).")
    parser.add_argument(
        "--max-frames", type=int, default=32, help="Max sampled frames per video (default: 32)."
    )
    parser.add_argument(
        "--add-timestamps",
        action="store_true",
        help="Include frame timestamps when embedding video.",
    )
    parser.add_argument(
        "--with-audio",
        action="store_true",
        help="Also embed the audio track when embedding a video file.",
    )


def _default_watch_root() -> Path:
    """~/Documents, the redirected Documents known folder on Windows, or XDG Documents on Linux."""
    from .watch_settings import default_watch_root

    return default_watch_root()


def _peak_fields(mem: dict[str, Any]) -> dict[str, Any]:
    """Peak memory for JSON output; MLX keeps its historical `mlx_peak_mb` key too."""
    peak = mem.get("peak_mb", mem.get("mlx_peak_mb"))
    fields: dict[str, Any] = {"peak_mb": peak}
    if "mlx_peak_mb" in mem:
        fields["mlx_peak_mb"] = mem["mlx_peak_mb"]
    return fields


def _backend_label() -> str:
    from . import engine_common

    if engine_common.BACKEND == "mlx":
        import mlx.core as mx

        return f"Apple MLX ({mx.default_device()})"
    if engine_common.BACKEND == "llama":
        from .runtime_pick import describe_choice

        return describe_choice()
    from .engine_torch import accelerator_name, pick_device, pick_dtype

    import torch

    try:
        device = pick_device()
        dtype = str(pick_dtype(device)).replace("torch.", "")
    except (RuntimeError, ValueError) as exc:
        return f"PyTorch {torch.__version__} (device error: {exc})"
    name = accelerator_name(device)
    return f"PyTorch {torch.__version__} ({name}, {dtype})"


def _cmd_pull(args: argparse.Namespace) -> int:
    from .engine import resolve_local_model_path

    if args.reranker is not None:
        from .reranker import RerankUnsupported, download_rerank_model, resolve_rerank_model

        t0 = time.perf_counter()
        model_id = resolve_rerank_model(args.reranker or None)
        print(f"Downloading / verifying {model_id} ...", file=sys.stderr)
        from . import engine_common

        try:
            path = download_rerank_model(model_id, backend=engine_common.BACKEND)
        except RerankUnsupported as exc:
            raise SystemExit(str(exc)) from exc
        total_bytes = sum(p.stat().st_size for p in ([path] if path.is_file() else path.rglob("*")) if p.is_file())
        print(json.dumps({
            "model_id": model_id,
            "local_path": str(path),
            "size_mb": round(total_bytes / (1024 * 1024), 2),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }, indent=2))
        return 0

    model_id = resolve_model_id(args.model)
    t0 = time.perf_counter()
    print(f"Downloading / verifying {model_id} ...", file=sys.stderr)
    from . import engine_common

    if engine_common.BACKEND == "llama":
        from .engine_llama import ensure_files

        files = ensure_files()
        sizes = {k: v.stat().st_size for k, v in files.items() if v.is_file()}
        payload = {
            "runtime": "llama.cpp",
            "files": {k: str(v) for k, v in files.items()},
            "size_mb": round(sum(sizes.values()) / (1024 * 1024), 2),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(json.dumps(payload, indent=2))
        return 0
    path = resolve_local_model_path(model_id)
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "model_id": model_id,
                "local_path": str(path),
                "size_mb": round(total_bytes / (1024 * 1024), 2),
                "elapsed_seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )
    return 0


def _index_version(db_path: Path) -> Optional[int]:
    """Recognize an index before invoking either store's schema-creating constructor."""
    if not db_path.exists():
        return None
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
    if {"meta", "files", "chunks", "vectors", "fts", "directories", "contexts"} <= tables:
        return 2
    if {"meta", "items"} <= tables:
        return 1
    if not tables:
        return None
    raise ValueError(f"Not an evsearch index: {db_path}")


def _index_stats(db_path: Path) -> Optional[dict[str, Any]]:
    version = _index_version(db_path)
    if version is None:
        return None
    with (StoreV2 if version == 2 else VectorStore)(db_path) as store:
        return store.stats()


def _cmd_tune(args: argparse.Namespace) -> int:
    from . import runtime_pick

    try:
        choice = runtime_pick.tune(if_needed=args.if_needed, quiet=args.json)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(choice, indent=2))
    else:
        print("\n".join(runtime_pick.summary_lines(choice)))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    model_id = resolve_model_id(args.model)
    from .engine_common import cached_model_snapshot, hf_hub_cache_dir, snapshot_size_bytes

    snapshot = cached_model_snapshot(model_id)
    cached = snapshot is not None
    cached_mb = round(snapshot_size_bytes(snapshot) / (1024 * 1024), 2) if snapshot is not None else 0.0
    from . import engine_common

    if engine_common.BACKEND == "llama":
        from .engine_llama import current_settings
        from .llama_runtime import gguf_file

        cfg = current_settings()
        found = [gguf_file(k, cfg[f"{k}_quant"], download=False) for k in ("model", "mmproj")]
        cached = all(p is not None for p in found)
        cached_mb = round(sum(p.stat().st_size for p in found if p is not None) / (1024 * 1024), 2)

    if args.db is None:
        index_stats = _index_stats(DEFAULT_DB_PATH.resolve())
        index_v2_stats = _index_stats(_default_db().resolve())
    else:
        index_stats = _index_stats(Path(args.db).expanduser().resolve())
        index_v2_stats = index_stats if index_stats and "schema_version" in index_stats else None

    payload = {
        "engine": "evsearch",
        "backend": _backend_label(),
        "platform": f"{platform.system()} {platform.machine()}",
        "ffmpeg": shutil.which("ffmpeg"),
        "default_model": model_id,
        "model_cached": cached,
        "cached_size_mb": cached_mb,
        "hf_cache": str(hf_hub_cache_dir()),
        "model_aliases": MODEL_ALIASES,
        "mrl_dimensions": list(MRL_DIMS),
        "modality_modes_note": (
            "RAM figures are for the MLX 8-bit weights; the PyTorch backend uses bf16 (about 2x) on GPU "
            "or fp32 (about 4x) on CPU."
        ),
        "modality_modes": {
            "text_probe_only": "Early-exit L02 text classifier only (~158 MB RAM in 8-bit)",
            "text": "Text & code only (~280 MB RAM in 8-bit)",
            "vision": "Text + images + video (~620 MB RAM in 8-bit)",
            "audio": "Text + audio (~880 MB RAM in 8-bit)",
            "all": "Full multimodal: text, code, image, video, audio (~1.23 GB RAM in 8-bit)",
        },
        "tasks": sorted(TASK_PROMPTS.keys()),
        "index": index_stats if index_stats is not None else index_v2_stats,
    }
    if index_v2_stats is not None:
        payload["index_v2"] = index_v2_stats
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)

    try:
        has_media = bool(args.image or args.audio or args.video)
        if args.file:
            vecs_list: list[np.ndarray] = []
            meta_list: list[dict[str, Any]] = []
            for fpath in args.file:
                vec, modality, preview = engine.embed_file(
                    fpath,
                    task=args.task,
                    dim=args.dim,
                    max_soft_tokens=args.max_soft_tokens,
                    fps=args.fps,
                    max_frames=args.max_frames,
                    with_audio=args.with_audio,
                )
                vecs_list.append(vec)
                entry: dict[str, Any] = {
                    "file": str(Path(fpath).expanduser().resolve()),
                    "modality": modality,
                    "preview": preview,
                }
                if engine.last_audio_probes:
                    entry["audio_probe"] = (
                        engine.last_audio_probes[0].to_dict()
                        if len(engine.last_audio_probes) == 1
                        else [p.to_dict() for p in engine.last_audio_probes]
                    )
                if engine.last_text_probes:
                    entry["text_probe"] = engine.last_text_probes[0].to_dict()
                meta_list.append(entry)
            vecs = np.vstack(vecs_list)
        elif has_media:
            text_val = " ".join(args.text) if args.text else None
            item = MultimodalItem(
                text=text_val,
                images=args.image or [],
                audio=args.audio or [],
                videos=args.video or [],
                task=args.task,
                title=args.title,
                with_video_audio=args.with_audio,
            )
            vecs = engine.embed_items(
                [item],
                dim=args.dim,
                max_soft_tokens=args.max_soft_tokens,
                fps=args.fps,
                max_frames=args.max_frames,
                add_timestamps=args.add_timestamps,
            )
            item_meta: dict[str, Any] = {"modality": "multimodal" if text_val else item.required_mode()}
            if engine.last_audio_probes:
                item_meta["audio_probe"] = (
                    engine.last_audio_probes[0].to_dict()
                    if len(engine.last_audio_probes) == 1
                    else [p.to_dict() for p in engine.last_audio_probes]
                )
            if engine.last_text_probes:
                item_meta["text_probe"] = engine.last_text_probes[0].to_dict()
            meta_list = [item_meta]
        else:
            texts = list(args.text or [])
            if not texts and not sys.stdin.isatty():
                stdin_text = sys.stdin.read().strip()
                if stdin_text:
                    texts = [stdin_text]
            if not texts:
                print("Error: provide text, --file, --image, --audio, or --video.", file=sys.stderr)
                return 2
            titles = [args.title] * len(texts) if args.title is not None else None
            vecs = engine.embed_texts(texts, task=args.task, titles=titles, dim=args.dim)
            text_probes = engine.last_text_probes
            meta_list = []
            for idx_t, t in enumerate(texts):
                row_meta: dict[str, Any] = {"modality": "text", "chars": len(t)}
                if idx_t < len(text_probes):
                    row_meta["text_probe"] = text_probes[idx_t].to_dict()
                meta_list.append(row_meta)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()

        if args.out:
            out_path = Path(args.out).expanduser()
            np.save(out_path, vecs)
            print(
                json.dumps(
                    {
                        "saved": str(out_path.resolve()),
                        "shape": list(vecs.shape),
                        "dtype": str(vecs.dtype),
                        "model": engine.model_id,
                        "active_mode": engine.active_mode,
                        "elapsed_ms": elapsed_ms,
                        **_peak_fields(mem),
                    },
                    indent=2,
                )
            )
            return 0

        if args.summary:
            output = {
                "model": engine.model_id,
                "active_mode": engine.active_mode,
                "shape": list(vecs.shape),
                "elapsed_ms": elapsed_ms,
                **_peak_fields(mem),
                "norms": [round(float(np.linalg.norm(v)), 6) for v in vecs],
                "preview_first_8": [[round(float(x), 5) for x in v[:8]] for v in vecs],
                "items": meta_list,
            }
        else:
            output = {
                "model": engine.model_id,
                "active_mode": engine.active_mode,
                "dimensions": int(vecs.shape[1]),
                "elapsed_ms": elapsed_ms,
                "embeddings": vecs.tolist(),
                "items": meta_list,
            }
        print(json.dumps(output, indent=2 if args.pretty else None))
        return 0
    finally:
        engine.unload()


def _cmd_similarity(args: argparse.Namespace) -> int:
    queries: list[tuple[str, MultimodalItem]] = []
    for q in args.query or []:
        queries.append((f"text:{q[:40]}", MultimodalItem(text=q, task=args.query_task)))
    for img in args.query_image or []:
        queries.append((f"image:{Path(img).name}", MultimodalItem(images=[img])))
    for aud in args.query_audio or []:
        queries.append((f"audio:{Path(aud).name}", MultimodalItem(audio=[aud])))
    for vid in args.query_video or []:
        queries.append((f"video:{Path(vid).name}", MultimodalItem(videos=[vid], with_video_audio=args.with_audio)))

    candidates: list[tuple[str, MultimodalItem]] = []
    for doc in args.doc or []:
        candidates.append((f"doc:{doc[:40]}", MultimodalItem(text=doc, task=args.doc_task)))
    for img in args.image or []:
        candidates.append((f"image:{Path(img).name}", MultimodalItem(images=[img])))
    for aud in args.audio or []:
        candidates.append((f"audio:{Path(aud).name}", MultimodalItem(audio=[aud])))
    for vid in args.video or []:
        candidates.append((f"video:{Path(vid).name}", MultimodalItem(videos=[vid], with_video_audio=args.with_audio)))

    if not queries or not candidates:
        print("Error: provide at least one query (-q/--query-image/...) and one candidate (-d/--image/--audio/--video).", file=sys.stderr)
        return 2

    engine = EmbeddingEngine(model_id=args.model)
    try:
        t0 = time.perf_counter()
        all_items = [it for _, it in queries] + [it for _, it in candidates]
        vecs = engine.embed_items(
            all_items,
            dim=args.dim,
            max_soft_tokens=args.max_soft_tokens,
            fps=args.fps,
            max_frames=args.max_frames,
            add_timestamps=args.add_timestamps,
        )
        q_vecs = vecs[: len(queries)]
        c_vecs = vecs[len(queries) :]
        matrix = (q_vecs @ c_vecs.T).tolist()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        if args.json:
            print(
                json.dumps(
                    {
                        "model": engine.model_id,
                        "dimensions": args.dim,
                        "active_mode": engine.active_mode,
                        "elapsed_ms": elapsed_ms,
                        "queries": [lbl for lbl, _ in queries],
                        "candidates": [lbl for lbl, _ in candidates],
                        "scores": [[round(s, 4) for s in row] for row in matrix],
                    },
                    indent=2,
                )
            )
            return 0

        print(f"Model: {engine.model_id} | dim={args.dim} | mode={engine.active_mode} | {elapsed_ms} ms\n")
        for qi, (qlbl, _) in enumerate(queries):
            print(f"Query: {qlbl}")
            ranked = sorted(
                [(matrix[qi][ci], clbl) for ci, (clbl, _) in enumerate(candidates)],
                reverse=True,
            )
            for score, clbl in ranked:
                print(f"  {score:+.4f}  {clbl}")
            print()
        return 0
    finally:
        engine.unload()


def _cmd_index(args: argparse.Namespace) -> int:
    default_db = _default_db() if args.deep else DEFAULT_DB_PATH
    db_path = Path(args.db or default_db).expanduser().resolve()
    version = _index_version(db_path)
    if args.deep:
        if version == 1:
            raise ValueError(f"--deep cannot write to the v0.1 index at {db_path}; use a separate --db.")
        return _cmd_index_deep(args, db_path, existing=version == 2)
    if version == 2:
        raise ValueError(f"Use --deep to index into the v0.2 database at {db_path}.")
    if args.scope is not None:
        raise ValueError("--scope requires --deep.")

    dim = args.dim if args.dim is not None else NATIVE_DIM
    mod_filter = (
        {m.strip().lower() for m in args.modalities.split(",") if m.strip()}
        if args.modalities
        else None
    )
    files = discover_files(
        [Path(p) for p in args.paths],
        recursive=not args.no_recursive,
        modalities=mod_filter,
    )
    if not files:
        print("No supported files found.", file=sys.stderr)
        return 1

    model_id = resolve_model_id(args.model)

    # Determine minimal modality mode required for files that actually need embedding
    with VectorStore(db_path) as store:
        store.ensure_compatible(model_id, dim)

        to_embed: list[tuple[Path, str, str]] = []
        skipped = 0
        for path, modality in files:
            digest = file_sha256(path)
            if not args.force and store.get_hash(str(path)) == digest:
                skipped += 1
                continue
            to_embed.append((path, modality, digest))

        if not to_embed:
            print(json.dumps({"indexed": 0, "skipped_unchanged": skipped, **store.stats()}, indent=2))
            return 0

        mods_needed = {m for _, m, _ in to_embed}
        needs_vision = bool(mods_needed & {"image", "video"})
        needs_audio = bool(mods_needed & {"audio"}) or (args.with_audio and "video" in mods_needed)
        if needs_vision and needs_audio:
            initial_mode: ModalityMode = "all"
        elif needs_vision:
            initial_mode = "vision"
        elif needs_audio:
            initial_mode = "audio"
        else:
            initial_mode = "text"

        t0 = time.perf_counter()
        engine = EmbeddingEngine(model_id=model_id, mode=initial_mode)
        indexed = 0
        errors: list[dict[str, str]] = []
        try:
            for i, (path, modality, digest) in enumerate(to_embed, start=1):
                try:
                    vec, detected_mod, preview = engine.embed_file(
                        path,
                        dim=dim,
                        max_soft_tokens=args.max_soft_tokens,
                        fps=args.fps,
                        max_frames=args.max_frames,
                        with_audio=args.with_audio,
                    )
                    file_meta: dict[str, Any] = {
                        "size_bytes": path.stat().st_size,
                        "mtime": path.stat().st_mtime,
                    }
                    if detected_mod in ("text", "code") and engine.last_text_probes:
                        file_meta["text_probe"] = engine.last_text_probes[0].to_dict()
                    if detected_mod in ("audio", "video") and engine.last_audio_probes:
                        file_meta["audio_probe"] = (
                            engine.last_audio_probes[0].to_dict()
                            if len(engine.last_audio_probes) == 1
                            else [p.to_dict() for p in engine.last_audio_probes]
                        )
                    store.upsert(
                        item_id=str(path),
                        embedding=vec,
                        modality=detected_mod,
                        source_path=str(path),
                        title=path.name,
                        preview=preview,
                        sha256=digest,
                        metadata=file_meta,
                        storage_dtype=args.storage_dtype or "float32",
                    )
                    indexed += 1
                    if not args.quiet:
                        print(f"[{i}/{len(to_embed)}] {detected_mod:6s} {path.name}", file=sys.stderr)
                except Exception as exc:
                    errors.append({"file": str(path), "error": str(exc)})
                    print(f"[{i}/{len(to_embed)}] ERROR  {path.name}: {exc}", file=sys.stderr)

            elapsed = round(time.perf_counter() - t0, 2)
            mem = engine.memory_stats()
        finally:
            engine.unload()

        result = {
            "indexed": indexed,
            "skipped_unchanged": skipped,
            "errors": errors,
            "elapsed_seconds": elapsed,
            **_peak_fields(mem),
            **store.stats(),
        }
        print(json.dumps(result, indent=2))
        return 0 if not errors else 1


def _default_db() -> Path:
    """The v0.2 index of the model picked now."""
    return default_db_path(DEFAULT_DB_V2_PATH)


def _index_meta(db_path: Path) -> dict[str, str]:
    """What an index says it was built with, read without creating or changing anything."""
    if not db_path.is_file():
        return {}
    try:
        with contextlib.closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=5.0)) as conn:
            return dict(conn.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.Error:
        return {}  # Watch opens it next and says what is wrong with it.


def _index_dim(asked: Optional[int], model_id: str, meta: dict[str, str]) -> int:
    """The vector length to index with: what was asked, else the index's own, else the model's."""
    if is_own(model_id):
        choice = load_choice()
        native = choice.dim if choice and choice.model_id == model_id else None
        return asked if asked is not None else int(meta.get("dim") or native or 0)
    dim = asked if asked is not None else int(meta.get("dim", "256"))
    if not 0 < dim <= NATIVE_DIM:
        raise ValueError(f"--dim must be between 1 and {NATIVE_DIM}.")
    return dim


def _cmd_index_deep(args: argparse.Namespace, db_path: Path, *, existing: bool) -> int:
    from dataclasses import asdict

    from .watch_v2 import WatchConfig, run_watch_slice

    if (
        args.modalities is not None or args.no_recursive or args.force or args.with_audio
        or args.add_timestamps or args.max_soft_tokens is not None or args.fps != 1
        or args.max_frames != 32 or args.storage_dtype == "float32"
    ):
        raise ValueError(
            "--deep uses the v0.2 recursive, phased indexer with float16 storage; "
            "legacy file selection, force, media and float32 options are not supported."
        )
    roots = tuple(dict.fromkeys(Path(path).expanduser().resolve() for path in args.paths))
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"--deep requires directory roots; not a directory: {root}")

    meta = {}
    if existing:
        with StoreV2(db_path) as store:
            meta = store.get_meta()
    model_id = resolve_model_id(args.model or meta.get("model_id") or default_model_id())
    dim = _index_dim(args.dim, model_id, meta)
    config = WatchConfig(
        roots=roots,
        db_path=db_path,
        state_dir=db_path.with_name(f"{db_path.name}.watch-state"),
        scope=args.scope or "personal",
        model_id=model_id,
        dim=dim,
        max_minutes=0,  # A foreground request is not limited to a scheduled watch slice.
        allow_on_battery=True,
    )
    def report_cpu_wait() -> None:
        print("Deep indexing paused: the computer is busy. It goes on by itself once it's quieter "
              "(Ctrl-C stops; progress is saved).", file=sys.stderr, flush=True)

    stats = run_watch_slice(config, on_cpu_wait=report_cpu_wait)
    with StoreV2(db_path) as store:
        print(json.dumps({**asdict(stats), **store.stats()}, indent=2))
    if stats.held:
        print(f"Deep indexing paused: {stats.hold_reason}. Re-run the command to resume.", file=sys.stderr)
    return 1 if stats.held or stats.files_quarantined else 0


def _csv_filter(value: Optional[str]) -> Optional[list[str]]:
    return [part.strip().lower() for part in (value or "").split(",") if part.strip()] or None


def _embed_search_query(
    args: argparse.Namespace,
    query_text: Optional[str],
    *,
    model_id: str,
    dim: int,
    hybrid: bool = False,
) -> np.ndarray:
    engine = engine_for(model_id) if is_own(model_id) else EmbeddingEngine(model_id=model_id)
    try:
        if not (args.image or args.audio or args.video):
            return engine.embed_texts([query_text or ""], task=args.task or "SearchQuery", dim=dim)[0]

        item = MultimodalItem(
            text=query_text,
            images=[args.image] if args.image else [],
            audio=[args.audio] if args.audio else [],
            videos=[args.video] if args.video else [],
            task=args.task or ("SearchQuery" if hybrid and query_text else None),
            with_video_audio=args.with_audio,
        )
        video_options = {"add_timestamps": True} if hybrid and args.add_timestamps else {}
        return engine.embed_items(
            [item], dim=dim, max_soft_tokens=args.max_soft_tokens,
            fps=args.fps, max_frames=args.max_frames, **video_options,
        )[0]
    finally:
        engine.unload()


def _cmd_search(args: argparse.Namespace) -> int:
    needs_v2 = args.v2 or any(value is not None for value in (args.bucket, args.format, args.scope, args.min_z))
    if args.db is not None:
        db_path = Path(args.db).expanduser().resolve()
    else:
        v2_path = _default_db().resolve()
        db_path = v2_path if needs_v2 or v2_path.exists() else DEFAULT_DB_PATH.resolve()
    version = _index_version(db_path)
    if version is None:
        raise ValueError(f"No index at {db_path}. Run `evsearch index [--deep] <paths>` first.")
    if needs_v2 and version != 2:
        raise ValueError("The requested search options require a v0.2 index (created by `index --deep` or `watch`).")

    query_text = " ".join(args.query)
    if version == 2:
        query_text = query_text.strip()
    if not query_text and not (args.image or args.audio or args.video):
        raise ValueError("provide a query string or --image / --audio / --video.")
    if version == 2:
        return _cmd_search_v2(args, db_path, query_text or None)
    return _cmd_search_v1(args, db_path, query_text or None)


def _cmd_search_v1(args: argparse.Namespace, db_path: Path, query_text: Optional[str]) -> int:
    with VectorStore(db_path) as store:
        meta = store.get_meta()
        model_id = args.model or meta.get("model_id") or DEFAULT_MODEL_ID
        dim = args.dim or int(meta.get("dim", NATIVE_DIM))

        t0 = time.perf_counter()
        q_vec = _embed_search_query(args, query_text, model_id=model_id, dim=dim)
        hits = store.search(
            q_vec,
            top_k=args.top_k,
            modalities=_csv_filter(args.modality),
            languages=_csv_filter(args.lang),
            roles=_csv_filter(args.role),
            exclude_noise=args.exclude_noise,
            confident_only=args.confident_only,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        def _hit_json(rank_idx: int, hit: Any) -> dict[str, Any]:
            row: dict[str, Any] = {
                "rank": rank_idx,
                "score": round(hit.score, 4),
                "modality": hit.modality,
                "title": hit.title,
                "source_path": hit.source_path,
                "preview": hit.preview,
            }
            if "text_probe" in hit.metadata:
                row["text_probe"] = hit.metadata["text_probe"]
            if "audio_probe" in hit.metadata:
                row["audio_probe"] = hit.metadata["audio_probe"]
            return row

        if args.json:
            print(
                json.dumps(
                    {
                        "elapsed_ms": elapsed_ms,
                        "dim": dim,
                        "hits": [_hit_json(idx, h) for idx, h in enumerate(hits, start=1)],
                    },
                    indent=2,
                )
            )
            return 0

        if not hits:
            print("No matching items found.")
            return 0

        print(f"Top {len(hits)} matches ({elapsed_ms} ms, dim={dim}):\n")
        for idx, h in enumerate(hits, start=1):
            tag = h.modality
            tp = h.metadata.get("text_probe")
            ap = h.metadata.get("audio_probe")
            if isinstance(tp, dict):
                parts = [tp.get("label") or "?"]
                if tp.get("content_role"):
                    parts.append(str(tp["content_role"]))
                tag = f"{h.modality} | {', '.join(parts)}"
            elif isinstance(ap, dict) and ap.get("label"):
                tag = f"{h.modality} | {ap['label']}"
            print(f"{idx:2d}. [{h.score:+.4f}] ({tag}) {h.source_path or h.id}")
            if h.preview:
                print(f"    {h.preview[:120]}")
        return 0


def _context_rows(contexts: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"path_prefix": prefix, "description": desc} for prefix, desc in contexts]


def _search_reranker(args: argparse.Namespace, query_text: Optional[str]) -> Any:
    """The reranker for this search, or None: only a query in words, and only once it is set up."""
    if args.no_rerank or not query_text or args.image or args.audio or args.video:
        return None
    from .engine_common import BACKEND
    from .reranker import Reranker
    from .search_rerank import SearchReranker

    search_reranker = SearchReranker(Reranker(backend=BACKEND))
    return search_reranker if search_reranker.ready() else None


def _cmd_search_v2(args: argparse.Namespace, db_path: Path, query_text: Optional[str]) -> int:
    from .ranking_v2 import WEAK_HIT_RATIO, default_min_z, search_v2
    from .search_rerank import RERANK_DEPTH

    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative.")
    if args.min_z is not None and not math.isfinite(args.min_z):
        raise ValueError("--min-z must be finite.")
    buckets = _csv_filter(args.bucket)
    if invalid := set(buckets or ()) - VALID_CENTERING_BUCKETS:
        raise ValueError(f"Unknown --bucket values: {', '.join(sorted(invalid))}.")
    formats = {value.lstrip(".") for value in _csv_filter(args.format) or []}
    scope = None if args.scope == "all" else (args.scope or "personal")
    has_media = bool(args.image or args.audio or args.video)
    query_mode = ("multimodal" if query_text else "media_only") if has_media else "text"
    t0 = time.perf_counter()
    with StoreV2(db_path) as store:
        stats = store.stats()
        dim = args.dim if args.dim is not None else (stats["dim"] or NATIVE_DIM)
        model_id = resolve_model_id(args.model or stats["model_id"])
        q_vec = None
        if stats["vectors"] and args.top_k:
            if stats["dim"] is not None and dim != stats["dim"]:
                raise ValueError(f"Query dim={dim} does not match index dim={stats['dim']}.")
            if stats["model_id"] is not None and model_id != resolve_model_id(stats["model_id"]):
                raise ValueError(f"Query model={model_id!r} does not match index model={stats['model_id']!r}.")
            q_vec = _embed_search_query(args, query_text, model_id=model_id, dim=dim, hybrid=True)

        search_reranker = _search_reranker(args, query_text) if args.top_k else None
        keep = max(args.top_k, RERANK_DEPTH) if search_reranker else args.top_k

        # Formats are file-level filters. Rank all eligible files before narrowing by
        # format so no valid hit is cut off by top-k, without changing calibration.
        hits = search_v2(
            store,
            query_text=query_text,
            query_embedding=q_vec,
            query_mode=query_mode,
            modalities=buckets or _csv_filter(args.modality),
            scope=scope,
            top_k=stats["files"] if formats and args.top_k else keep,
            group_by_file=True,
            min_z=default_min_z(args.min_z, stats["chunks"]),
            languages=_csv_filter(args.lang),
            roles=_csv_filter(args.role),
            exclude_noise=args.exclude_noise,
            confident_only=args.confident_only,
            include_contexts=not formats,
        )
        if formats:
            matching = (
                hit for hit in hits
                if hit.kind.lower() in formats or Path(hit.file_path).suffix.lower().lstrip(".") in formats
            )
            hits = list(islice(matching, keep))

        rows = []
        top_score = hits[0].score if hits else 0.0
        for rank, hit in enumerate(hits, start=1):
            contexts = store.get_contexts_for_path(hit.file_path) if formats else hit.contexts
            weak = top_score > 0 and hit.score < WEAK_HIT_RATIO * top_score if formats else hit.weak
            rows.append({
                "rank": rank,
                "file_path": hit.file_path,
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
            })

        reranked = False
        if search_reranker:
            order, scores = search_reranker.reorder(store, query_text, hits)
            weak = [row["weak"] for row in rows]
            rows = [rows[i] for i in order]
            for position, (row, source) in enumerate(zip(rows, order)):
                row["rank"], row["weak"] = position + 1, weak[position]
                if source in scores:
                    row["rerank_score"] = round(scores[source], 6)
            rows = rows[: args.top_k]
            reranked = bool(scores)
            search_reranker.reranker.unload()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    if args.json:
        print(json.dumps({"elapsed_ms": elapsed_ms, "dim": dim, "reranked": reranked, "hits": rows}, indent=2))
    elif not rows:
        print("No matching items found.")
    else:
        print(f"Top {len(rows)} matches ({elapsed_ms} ms, dim={dim}{', reranked' if reranked else ''}):\n")
        for row in rows:
            locations = ""
            if row["loc_start"] is not None:
                locations = f" [{row['loc_start']:g}]"
                if row["loc_end"] is not None and row["loc_end"] != row["loc_start"]:
                    locations = f" [{row['loc_start']:g}–{row['loc_end']:g}]"
            weak = " (weak)" if row["weak"] else ""
            print(f"{row['rank']:2d}. [{row['score']:+.4f}] ({row['centering_bucket']}) {row['file_path']}{locations}{weak}")
            if row["preview"]:
                print(f"    {row['preview']}")
            for context in row["contexts"]:
                print(f"    Context ({context['path_prefix']}): {context['description']}")
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    db_path = Path(args.db or _default_db()).expanduser().resolve()
    version = _index_version(db_path)
    if version == 1:
        raise ValueError(f"Context annotations require a v0.2 index; use a different --db than {db_path}.")
    action = args.context_command
    if action == "list":
        contexts = []
        if version == 2:
            with StoreV2(db_path) as store:
                contexts = store.list_contexts()
        if args.json:
            print(json.dumps({"contexts": _context_rows(contexts)}, indent=2))
        elif contexts:
            for prefix, desc in contexts:
                print(f"{prefix}\t{desc}")
        else:
            print("No context annotations.")
        return 0

    if not args.path.strip():
        raise ValueError("Context path cannot be blank.")
    prefix = Path(args.path).expanduser().resolve()
    if action == "add":
        description = " ".join(args.description).strip()
        if not description:
            raise ValueError("Context description cannot be blank.")
        with StoreV2(db_path) as store:
            store.set_context(prefix, description)
        print(f"Context saved for {prefix}")
        return 0

    if version == 2:
        with StoreV2(db_path) as store:
            if store.delete_context(prefix):
                print(f"Context removed for {prefix}")
                return 0
    print(f"No context annotation for {prefix}", file=sys.stderr)
    return 1


def _cmd_probe_audio(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)
    try:
        probes = engine.classify_audio(args.audio, en_threshold=args.threshold)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()
    finally:
        engine.unload()

    items = [
        {"audio": str(Path(src).expanduser().resolve()) if Path(src).expanduser().exists() else str(src), **pr.to_dict()}
        for src, pr in zip(args.audio, probes)
    ]
    if args.json:
        print(
            json.dumps(
                {
                    "model": engine.model_id,
                    "elapsed_ms": elapsed_ms,
                    **_peak_fields(mem),
                    "items": items,
                },
                indent=2,
            )
        )
        return 0

    print(f"Audio Probe ({engine.model_id}::audio_tower | {elapsed_ms} ms | peak {_peak_fields(mem)['peak_mb']} MB)\n")
    for row in items:
        gate_str = "EN_ONLY" if row["is_pure_english_speech"] else (
            "HAS_EN" if row["has_english_speech"] else "NO_EN"
        )
        notes = []
        if row["is_silence"]:
            notes.append("silence")
        if row["has_speech"] and not row["language_confident"]:
            notes.append("language unsure")
        if row["has_music"]:
            notes.append("music")
        note_str = f" ({', '.join(notes)})" if notes else ""
        name = Path(row["audio"]).name
        print(
            f"  {row['label']:13s} [{gate_str:7s}] "
            f"p_en={row['p_en_speech']:.3f} p_other={row['p_other_speech']:.3f} p_non={row['p_non_speech']:.3f}"
            f" p_music={row['p_music']:.3f}{note_str}  {name}"
        )
    return 0


def _cmd_probe_text(args: argparse.Namespace) -> int:
    sources: list[tuple[str, str]] = []
    for t in args.text or []:
        sources.append((repr(t[:48]), t))
    for fp in args.file or []:
        p = Path(fp).expanduser().resolve()
        if not p.is_file():
            print(f"Error: file not found: {fp}", file=sys.stderr)
            return 2
        sources.append((p.name, p.read_text(encoding="utf-8", errors="replace")[: args.max_chars]))
    if not sources and not sys.stdin.isatty():
        stdin_text = sys.stdin.read()
        if stdin_text:
            sources.append(("stdin", stdin_text[: args.max_chars]))
    if not sources:
        print("Error: provide text strings, --file paths, or stdin.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    engine = EmbeddingEngine(model_id=args.model)
    try:
        probes = engine.classify_text(
            [txt for _, txt in sources],
            en_threshold=args.threshold,
            mask_social_wrappers=args.mask_social,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        mem = engine.memory_stats()
    finally:
        engine.unload()

    items = [
        {"input": lbl, **pr.to_dict()}
        for (lbl, _), pr in zip(sources, probes, strict=True)
    ]
    if args.json:
        print(
            json.dumps(
                {
                    "model": engine.model_id,
                    "active_mode": mem["active_mode"],
                    "elapsed_ms": elapsed_ms,
                    **_peak_fields(mem),
                    "items": items,
                },
                indent=2,
            )
        )
        return 0

    print(f"Text Probe ({engine.model_id}::L02 | {elapsed_ms} ms | peak {_peak_fields(mem)['peak_mb']} MB)\n")
    for row in items:
        gate_str = "EN_ONLY" if row["is_pure_english_prose"] else (
            "HAS_EN" if row["has_english_prose"] else "NO_EN"
        )
        role_str = row.get("content_role") or "-"
        notes = []
        if row["is_empty"]:
            notes.append("empty")
        if row["has_prose"] and row["label"] not in ("code", "noise") and not row["language_confident"]:
            notes.append("language unsure")
        if row["is_bilingual"]:
            notes.append("bilingual:" + ",".join(row["detected_languages"]))
        if row["has_code"] and row["label"] != "code":
            notes.append("has_code")
        note_str = f" ({', '.join(notes)})" if notes else ""
        print(
            f"  {row['label']:11s} {role_str:11s} [{gate_str:7s}] "
            f"p_en={row['p_en']:.3f} p_other={row['p_other_lang']:.3f} "
            f"p_code={row['p_code']:.3f} p_noise={row['p_noise']:.3f}{note_str}  {row['input']}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import ipaddress

    import uvicorn
    from .reranker import resolve_rerank_model
    from .server import LOOPBACK_HOSTS, create_app

    if args.rerank_model:
        resolve_rerank_model(args.rerank_model)  # A mistyped name stops here, before the server starts.

    windows = sys.platform == "win32"
    if args.pipe and not windows:
        print("--pipe is only for Windows.", file=sys.stderr)
        return 2
    # On Windows the private pipe is the default, and a network port only opens when asked for.
    tcp = not windows or args.host is not None or args.port is not None
    host = args.host or "127.0.0.1"
    port = 8174 if args.port is None else args.port
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        print(f"Warning: --host {host} lets other machines reach this server, including search over "
              "your indexed files. Keep the default 127.0.0.1 unless you mean that.", file=sys.stderr)
    app = create_app(
        model_id=args.model,
        mode=args.mode,
        preload=args.preload,
        idle_timeout=args.idle_timeout,
        auto_upgrade=not args.strict_mode,
        db_path=Path(args.db) if args.db else None,
        watch_state_dir=Path(args.state_dir),
        watch_config_path=Path(args.watch_config) if args.watch_config else None,
        allowed_hosts=LOOPBACK_HOSTS if loopback else None,
        rerank_model=args.rerank_model,
    )
    if not tcp:
        where = "a private pipe that only your account can open"
    else:
        where = f"http://{host}:{port}" + (" and a private pipe" if windows else "")
        if windows:
            print(f"Note: every account on this computer can reach port {port}.", file=sys.stderr)
    print(
        f"Starting evsearch server on {where} "
        f"(model={resolve_model_id(args.model)}, preload={args.preload}, "
        f"idle_timeout={args.idle_timeout}s)",
        file=sys.stderr,
    )
    from . import _parent_watch

    parent = _parent_watch.parent_pid_from_env()
    if parent is not None:
        _parent_watch.watch(parent, _parent_watch.exit_now)
    # A model load or a long request can hold a graceful shutdown open; don't wait on it for long.
    options = {"host": host, "port": port, "log_level": args.log_level, "timeout_graceful_shutdown": 3}
    if windows:
        from . import windows_private

        config = uvicorn.Config(app, loop="asyncio", **options)
        windows_private.run_server(config, windows_private.pipe_name(), tcp=tcp)
    else:
        uvicorn.run(app, **options)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import EvsearchMCPServer

    server = EvsearchMCPServer(
        db_path=args.db or _default_db(),
        model_id=args.model,
        dim=args.dim,
        idle_timeout=args.idle_timeout,
    )
    return server.serve_stdio()


def _system_skip_notice(skips: dict[str, int], include: Iterable[str] | bool) -> str | None:
    """Name skipped OS and app folders, and the flag that lifts each, so exclusion is never silent."""
    from .fs_guards import INCLUDE_CATEGORIES, INCLUDE_REASONS, normalize_include

    chosen = normalize_include((), include_system=include) if isinstance(include, bool) else frozenset(include)
    lines = []
    if sys.platform == "win32":
        what = {"system": "Windows and ProgramData folders", "apps": "Program Files, Store and Steam folders"}
    elif sys.platform.startswith("linux"):
        what = {"system": "Linux system folders (/usr, /etc, /boot, /lib)", "apps": "/opt and /snap"}
    else:
        what = {"system": "macOS system folders (/System, /Library, /usr)",
                "apps": "/Applications and app/framework bundles"}
    for category in INCLUDE_CATEGORIES:
        if category in chosen:
            continue
        counts = {reason: skips[reason] for reason in sorted(INCLUDE_REASONS[category]) if skips.get(reason)}
        if counts:
            detail = ", ".join(f"{reason}={n}" for reason, n in counts.items())
            lines.append(f"Skipped {what[category]} ({detail}). Pass --include {category} to index them.")
    if not lines:
        return None
    return " ".join(lines)


def _allow_note_lines(notes: Iterable[tuple[str, str]]) -> list[str]:
    from .fs_guards import ALLOW_NOTE_TEXT

    return [f"--allow {entry} can't be honoured: {ALLOW_NOTE_TEXT.get(reason, reason)}."
            for entry, reason in dict.fromkeys(notes)]


def _rule_entries(roots: Sequence[Path], allow: Sequence[Path], deny: Sequence[Path]) -> list[dict[str, str]]:
    """Each --allow/--deny entry and whether it can match anything under the watched roots."""
    from .watch_settings import rule_entries

    return rule_entries(roots, allow, deny)


_RULE_STATUS_TEXT = {
    "applies": "",
    "outside_roots": " (not under any watched folder, so it does nothing in this run)",
    "missing": " (doesn't exist yet, so it matches nothing for now)",
}


def _rule_entry_lines(entries: Sequence[dict[str, str]]) -> list[str]:
    return [f"--{e['flag']} {e['path']}{_RULE_STATUS_TEXT[e['status']]}" for e in entries]


def _watch_rule_args(args: argparse.Namespace, config_path: Optional[Path] = None) -> list[str]:
    """The folder-rule flags, to carry into a scheduled Watch command."""
    out: list[str] = ["--config", str(config_path)] if config_path is not None else []
    for category in sorted(set(args.include or ())):
        out += ["--include", category]
    if args.include_system:
        out.append("--include-system")
    if getattr(args, "include_apps", False):
        out.append("--include-apps")
    for flag, paths in (("--allow", args.allow), ("--deny", args.deny)):
        for path in paths or ():
            out += [flag, str(Path(path).expanduser().absolute())]
    return out


def _cmd_watch(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from . import watch_settings
    from .watch_v2 import WatchConfig, preview_watch, run_watch_slice

    config_path: Optional[Path] = None
    saved: Optional[watch_settings.SavedWatchConfig] = None
    if args.config is not None:
        config_path = (Path(args.config).expanduser() if args.config else
                       watch_settings.default_watch_config_path()).absolute()
        saved, exists = watch_settings.load_watch_config(config_path)
        if not exists:
            raise ValueError(f"No saved Watch settings at {config_path}. Save them with `evsearch serve` "
                             "(PUT /v1/watch/config) or leave out --config.")
    explicit_roots = tuple(Path(p).expanduser().absolute() for p in args.paths or ())
    roots = explicit_roots or (saved.folders if saved else (_default_watch_root().absolute(),))
    scope = args.scope or (saved.scope if saved else "personal")
    max_minutes = float(args.max_minutes if args.max_minutes is not None else
                        (saved.max_minutes if saved else 10.0))
    on_battery = bool(args.on_battery or (saved.on_battery if saved else False))
    include = tuple(sorted(set(args.include or ()) | set(saved.include if saved else ())
                           | ({"apps"} if getattr(args, "include_apps", False) else set())))
    cli_allow = tuple(Path(p).expanduser().absolute() for p in args.allow or ())
    cli_deny = tuple(Path(p).expanduser().absolute() for p in args.deny or ())
    allow = tuple(dict.fromkeys((*(saved.allow if saved else ()), *cli_allow)))
    deny = tuple(dict.fromkeys((*(saved.deny if saved else ()), *cli_deny)))
    # A scheduled command that reads --config picks up the saved folders on every run.
    setup_roots = list(explicit_roots) if explicit_roots or saved else list(roots)
    db_path = Path(args.db or _default_db()).expanduser().resolve()
    state_dir = Path(args.state_dir).expanduser().resolve()

    if args.setup and sys.platform == "win32":
        from .windows_platform import build_setup_plan as build_windows_plan
        from .windows_platform import write_task_xml

        plan = build_windows_plan(watch_paths=setup_roots, db_path=db_path,
                                  rule_args=_watch_rule_args(args, config_path))
        if not args.dry_run:
            # Writes the task definition only; registering it is left to the user (see instructions).
            plan["task_xml_written"] = str(write_task_xml(plan))
        if args.json:
            print(json.dumps({k: v for k, v in plan.items() if k not in {"task_xml", "catch_up_task_xml"}}, indent=2, default=str))
        else:
            print(f"evsearch scheduled task plan (dry_run={args.dry_run}): {plan['task_xml_path']}")
            for step in plan["instructions"]:
                print(f"  - {step}")
        return 0

    if args.setup and sys.platform.startswith("linux"):
        from .linux_platform import build_setup_plan as build_linux_plan
        from .linux_platform import write_units

        plan = build_linux_plan(watch_paths=setup_roots, db_path=db_path,
                                rule_args=_watch_rule_args(args, config_path))
        if not args.dry_run:
            # Writes the unit files only; enabling the timer is left to the user (see instructions).
            plan["units_written"] = [str(path) for path in write_units(plan)]
        if args.json:
            print(json.dumps({k: v for k, v in plan.items() if k not in {"service_unit", "timer_unit",
                                                                         "catch_up_service_unit", "catch_up_timer_unit"}},
                             indent=2, default=str))
        else:
            print(f"evsearch systemd user timer plan (dry_run={args.dry_run}): {plan['timer_path']}")
            for step in plan["instructions"]:
                print(f"  - {step}")
        return 0

    if args.setup:
        from .macos_helper import build_setup_plan, compile_helper_app

        plan = build_setup_plan(watch_paths=setup_roots, db_path=db_path,
                                rule_args=_watch_rule_args(args, config_path), preflight_paths=list(roots))
        if not args.dry_run:
            compiled = compile_helper_app(Path(plan["app_dir"]))
            plan["compiled_binary"] = str(compiled)
        if args.json:
            print(json.dumps(plan, indent=2, default=str))
        else:
            print(f"EvsearchHelper setup plan (dry_run={args.dry_run}): app={plan.get('app_dir')}")
        return 0

    from . import catch_up as catch_up_mod
    from .priority import apply_priority

    priority = args.priority or (saved.priority if saved else "low")
    pause_when_busy: Optional[bool] = None
    keep_awake = False
    catch_up_reason: Optional[str] = None
    if args.catch_up:
        mode = saved.catch_up if saved else "overnight"
        hours = saved.overnight_hours if saved else catch_up_mod.DEFAULT_OVERNIGHT_HOURS
        backlog = catch_up_mod.read_backlog(db_path, roots, scope)
        idle = None
        if mode == "idle":
            from .watch_v2 import _default_telemetry

            idle = catch_up_mod.idle_seconds(_default_telemetry)
        plan = catch_up_mod.plan_catch_up(mode, hours, catch_up_mod.local_now(), backlog, idle)
        if not plan.run:
            if args.json:
                print(json.dumps({"catch_up": mode, "ran": False, "reason": plan.reason, "backlog": backlog}))
            else:
                print(f"No catch-up run: {plan.reason}.")
            return 0
        max_minutes, priority = plan.max_minutes, plan.priority
        pause_when_busy, keep_awake, catch_up_reason = plan.pause_when_busy, plan.keep_awake, plan.reason

    priority_words = f"{priority} priority"
    if not args.dry_run:
        applied = apply_priority(priority)
        priority_words = applied.how
        if pause_when_busy is None:
            pause_when_busy = not applied.lowered
        if applied.requested == "low" and not applied.lowered and not args.json:
            print(f"Watch runs at {applied.how}; it pauses while other programs keep the CPU busy.",
                  file=sys.stderr)

    # A dry run leaves the configured index alone, so it only reads what was asked for.
    meta = {} if args.dry_run else _index_meta(db_path)
    model_id = resolve_model_id(args.model or meta.get("model_id") or default_model_id())
    dim = _index_dim(args.dim, model_id, meta)
    config = WatchConfig(
        roots=roots,
        db_path=db_path,
        state_dir=state_dir,
        scope=scope,
        model_id=model_id,
        dim=dim,
        max_minutes=max_minutes,
        pause_when_busy=True if pause_when_busy is None else pause_when_busy,
        priority=priority_words,
        allow_on_battery=on_battery,
        include_system=bool(args.include_system),
        include=include,
        allow=allow,
        deny=deny,
    )

    def discovery(stats):
        return (
            f"roots complete={stats.roots_complete}, partial={stats.roots_partial}, skipped={stats.roots_skipped}, "
            f"queued={stats.discovery_queue_depth}, discovery={stats.discovery_seconds:.1f}s"
        )

    from .fs_guards import normalize_include

    included = normalize_include(config.include, include_system=config.include_system)

    def report_system_skips(stats) -> None:
        for line in _allow_note_lines(stats.allow_notes):
            print(line, file=sys.stderr)
        if notice := _system_skip_notice(stats.discovery_skips, included):
            print(notice, file=sys.stderr)

    if args.dry_run:
        stats = preview_watch(config)
        rule_entries = _rule_entries(roots, config.allow, config.deny)
        if args.json:
            print(json.dumps({
                **asdict(stats),
                "dry_run": True,
                "roots": [str(r) for r in roots],
                "db_path": str(db_path),
                "state_dir": str(state_dir),
                "scope": scope,
                "config_path": str(config_path) if config_path else None,
                "model_id": config.model_id,
                "dim": config.dim,
                "max_minutes": config.max_minutes,
                "priority": priority,
                "allow_on_battery": config.allow_on_battery,
                "include_system": config.include_system,
                "include": sorted(included),
                "allow": [str(p) for p in config.allow],
                "deny": [str(p) for p in config.deny],
                "allow_notes": [{"path": entry, "reason": reason} for entry, reason in stats.allow_notes],
                "rule_entries": rule_entries,
                "files_discovered": stats.files_scanned,
                "skipped_dataless": stats.discovery_skips.get("dataless", 0),
                "skipped_datasets": stats.discovery_skips.get("dataset", 0),
            }, indent=2))
        else:
            print(f"Dry run: {stats.files_scanned} files discovered; {discovery(stats)}, "
                  f"timed_out={stats.timed_out_slice}, skips={stats.discovery_skips}.")
            if rule_entries:
                print("Your folder rules:")
                for line in _rule_entry_lines(rule_entries):
                    print(f"  {line}")
            report_system_skips(stats)
        return 0

    def report_cpu_wait() -> None:
        until = "until it's quieter" if not config.max_minutes else "before the time cap"
        print(f"Watch paused: the computer is busy. Checking again every few seconds {until}.",
              file=sys.stderr, flush=True)

    # A Stop pressed during an earlier run doesn't count against this one.
    stop_file = watch_settings.stop_path(db_path)
    stop_file.unlink(missing_ok=True)
    report = watch_settings.start_report(
        db_path, roots=roots, scope=scope, max_minutes=max_minutes, config_path=config_path,
        trigger="catch_up" if args.catch_up and not os.environ.get("EVSEARCH_WATCH_TRIGGER") else None,
        catch_up=catch_up_reason, priority=priority_words,
    )
    try:
        if keep_awake:
            with catch_up_mod.keep_awake() as awake:
                if not args.json:
                    print(f"Catch-up run: {catch_up_reason}, {awake}, up to {max_minutes:g} minutes.",
                          file=sys.stderr, flush=True)
                stats = run_watch_slice(config, on_cpu_wait=None if args.json else report_cpu_wait,
                                        should_stop=stop_file.exists)
        else:
            stats = run_watch_slice(config, on_cpu_wait=None if args.json else report_cpu_wait,
                                    should_stop=stop_file.exists)
    except BaseException as exc:
        watch_settings.finish_report(db_path, report, error=f"{type(exc).__name__}: {exc}" if str(exc)
                                     else type(exc).__name__)
        raise
    watch_settings.finish_report(db_path, report, stats=asdict(stats))
    if args.json:
        print(json.dumps(asdict(stats), indent=2))
    else:
        if stats.cpu_wait_timed_out:
            print("Watch deferred: the computer stayed busy until the slice deadline. Any progress is saved for the next run.")
        print(
            f"Watch slice finished: phases={stats.phase_order}, scanned={stats.files_scanned}, "
            f"moved={stats.files_moved}, pass1={stats.chunks_embedded_pass1}, "
            f"reused={stats.chunks_reused_dedup}, pass2={stats.chunks_backfilled_pass2}, "
            f"held={stats.held}, timed_out={stats.timed_out_slice}, cpu_wait={stats.cpu_wait_seconds:.1f}s; "
            f"{discovery(stats)}, skips={stats.discovery_skips}"
        )
        report_system_skips(stats)
        if stats.files_quarantined:
            names = ", ".join(Path(path).name for path in stats.quarantined_files[:5])
            more = ", …" if stats.files_quarantined > min(5, len(stats.quarantined_files)) else ""
            print(f"Set aside {stats.files_quarantined} file(s) that couldn't be read: {names}{more}. "
                  "Watch tries them again once they change.")
        if stats.audio_waiting_files:
            print(f"The sound in {stats.audio_waiting_files} audio or video file(s) is waiting for ffmpeg. "
                  f"Install it ({stats.ffmpeg_install_hint}) and the next run indexes it.")
    return 0


def _add_dtype_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dtype", choices=("bf16", "fp32"), default=None,
        help="PyTorch backend precision. Default: bf16 where the GPU supports it, else fp32. "
        "fp32 uses about 35%% more GPU memory; same as EVSEARCH_DTYPE.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evsearch",
        description="Local multimodal embeddings engine powered by EmbeddingGemma 2 "
                    "(Apple MLX on Apple Silicon, PyTorch on Windows and Linux).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pull
    p_pull = sub.add_parser("pull", help="Pre-download EmbeddingGemma 2 weights into local cache.")
    p_pull.add_argument("--model", default=DEFAULT_MODEL_ID, help="Model ID or alias (8bit, bf16, 6bit, ...).")
    p_pull.add_argument("--reranker", nargs="?", const="", default=None, metavar="NAME",
                        help="Download a rerank model instead: yuanbao (default) or ettin.")
    p_pull.set_defaults(func=_cmd_pull)

    # info
    p_info = sub.add_parser("info", help="Show hardware backend, cached model status, and index stats.")
    p_info.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_info.add_argument("--db", help="Report only this SQLite index (default: inspect both default paths).")
    p_info.set_defaults(func=_cmd_info)

    # embed
    p_tune = sub.add_parser("tune", help="Check which runtime is fastest and accurate on this computer, and use it.")
    p_tune.add_argument("--if-needed", action="store_true", help="Only re-check if the computer or library changed.")
    p_tune.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    p_tune.set_defaults(func=_cmd_tune)

    p_embed = sub.add_parser("embed", help="Embed text, code, images, audio, video, or interleaved inputs.")
    _add_dtype_arg(p_embed)
    _add_common_model_args(p_embed)
    _add_media_args(p_embed)
    p_embed.add_argument("text", nargs="*", help="Text or code string(s) to embed.")
    p_embed.add_argument("--task", default=None, help="Task prefix (SearchQuery, Document, CodeRetrieval, ...).")
    p_embed.add_argument("--title", default=None, help="Document title (`title: {title} | text: ...`).")
    p_embed.add_argument("--image", action="append", help="Image path/URL (repeatable for interleaved input).")
    p_embed.add_argument("--audio", action="append", help="Audio path/URL (repeatable).")
    p_embed.add_argument("--video", action="append", help="Video path/URL (repeatable).")
    p_embed.add_argument("--file", action="append", help="Auto-detect and embed local file(s) by extension.")
    p_embed.add_argument("--out", default=None, help="Save resulting embeddings matrix as a .npy file.")
    p_embed.add_argument("--summary", action="store_true", help="Print compact metadata + preview instead of full vector.")
    p_embed.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    p_embed.set_defaults(func=_cmd_embed)

    # similarity
    p_sim = sub.add_parser("similarity", help="Compute cross-modal cosine similarity between queries and candidates.")
    _add_dtype_arg(p_sim)
    _add_common_model_args(p_sim)
    _add_media_args(p_sim)
    p_sim.add_argument("-q", "--query", action="append", help="Text query (repeatable).")
    p_sim.add_argument("--query-image", action="append", help="Image query.")
    p_sim.add_argument("--query-audio", action="append", help="Audio query.")
    p_sim.add_argument("--query-video", action="append", help="Video query.")
    p_sim.add_argument("--query-task", default="SearchQuery", help="Task prefix for text queries (default: SearchQuery).")
    p_sim.add_argument("-d", "--doc", action="append", help="Text candidate document (repeatable).")
    p_sim.add_argument("--doc-task", default="Document", help="Task prefix for text documents (default: Document).")
    p_sim.add_argument("--image", action="append", help="Image candidate.")
    p_sim.add_argument("--audio", action="append", help="Audio candidate.")
    p_sim.add_argument("--video", action="append", help="Video candidate.")
    p_sim.add_argument("--json", action="store_true", help="Emit JSON matrix.")
    p_sim.set_defaults(func=_cmd_similarity)

    # index
    p_idx = sub.add_parser("index", help="Index local files/folders (text, code, image, audio, video) into SQLite.")
    _add_dtype_arg(p_idx)
    _add_common_model_args(p_idx, indexing=True)
    _add_media_args(p_idx)
    p_idx.add_argument("paths", nargs="+", help="Files or directories to index (directories only with --deep).")
    p_idx.add_argument("--deep", action="store_true", help="Use v0.2 structural/FastCDC chunking and phased indexing.")
    p_idx.add_argument("--scope", choices=["personal", "code"], help="Indexing scope for --deep (default: personal).")
    p_idx.add_argument("--db", help=f"SQLite index path (default: {DEFAULT_DB_PATH}; with --deep: {DEFAULT_DB_V2_PATH}).")
    p_idx.add_argument("--modalities", default=None, help="Comma-separated v0.1 filter: text,code,image,audio,video.")
    p_idx.add_argument("--storage-dtype", choices=["float32", "float16"], help="Vector dtype (default: float32 for v0.1; float16 for --deep).")
    p_idx.add_argument("--no-recursive", action="store_true", help="Do not recurse into subdirectories.")
    p_idx.add_argument("--force", action="store_true", help="Re-embed files even if SHA-256 hash is unchanged.")
    p_idx.add_argument("--quiet", action="store_true", help="Suppress per-file progress output.")
    p_idx.set_defaults(func=_cmd_index)

    # search
    p_search = sub.add_parser("search", help="Search a local SQLite index (hybrid lexical and semantic with v0.2).")
    _add_dtype_arg(p_search)
    _add_media_args(p_search)
    p_search.add_argument("query", nargs="*", help="Text search query.")
    p_search.add_argument("--image", default=None, help="Query by image file.")
    p_search.add_argument("--audio", default=None, help="Query by audio file.")
    p_search.add_argument("--video", default=None, help="Query by video file.")
    p_search.add_argument("--db", help="SQLite index path (default: use the v0.2 index if present, otherwise v0.1).")
    p_search.add_argument("--v2", action="store_true", help="Require a v0.2 index instead of falling back to v0.1.")
    p_search.add_argument("--model", default=None, help="Query model ID (defaults to index metadata).")
    p_search.add_argument("--dim", type=int, default=None, help="Query dimension (defaults to index metadata).")
    p_search.add_argument("--task", default=None, help="Task prefix for text query (default: SearchQuery).")
    modality = p_search.add_mutually_exclusive_group()
    modality.add_argument("--modality", help="Filter hits by modality (comma-separated).")
    modality.add_argument("--bucket", help=f"v0.2 chunk buckets (comma-separated): {', '.join(sorted(VALID_CENTERING_BUCKETS))}.")
    p_search.add_argument("--format", help="v0.2 file kinds or extensions (comma-separated, e.g. pdf,md).")
    p_search.add_argument("--scope", choices=["personal", "code", "all"], help="v0.2 search scope (default: personal).")
    p_search.add_argument("--min-z", type=float, help="v0.2 semantic qualification threshold (default: 2.0, or off below 500 indexed pieces; 0 disables the gate).")
    p_search.add_argument("--lang", default=None, help="Filter hits by written/spoken language (comma-separated, e.g. pt,en).")
    p_search.add_argument("--role", default=None, help="Filter text hits by content role (comma-separated, e.g. prose,source_code).")
    p_search.add_argument("--exclude-noise", action="store_true", help="Exclude text noise/empty and audio non_speech/silence hits.")
    p_search.add_argument("--confident-only", action="store_true", help="Require language_confident=True on matched language probes.")
    p_search.add_argument("-k", "--top-k", type=int, default=10, help="Number of results (default: 10).")
    p_search.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_search.add_argument("--no-rerank", action="store_true",
                          help="Keep the first order, even when a rerank model is set up (v0.2).")
    p_search.set_defaults(func=_cmd_search)

    # context
    p_context = sub.add_parser("context", help="Manage v0.2 path-prefix annotations.")
    p_context.add_argument("--db", default=None, help=f"SQLite index path (default: {DEFAULT_DB_V2_PATH}).")
    context_sub = p_context.add_subparsers(dest="context_command", required=True)
    p_add = context_sub.add_parser("add", help="Add or update a path annotation.")
    p_add.add_argument("path", help="Path prefix to annotate (usually a directory).")
    p_add.add_argument("description", nargs="+", help="Description inherited by hits under this path.")
    p_list = context_sub.add_parser("list", help="List all path annotations.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON annotations.")
    p_rm = context_sub.add_parser("rm", help="Remove the annotation for an exact path prefix.")
    p_rm.add_argument("path", help="Path prefix to remove.")
    for action in (p_add, p_list, p_rm):
        action.add_argument("--db", default=argparse.SUPPRESS, help="Override the v0.2 SQLite index path.")
    p_context.set_defaults(func=_cmd_context)

    # probe-audio
    p_probe = sub.add_parser(
        "probe-audio",
        help="Detect spoken languages, speech and music with the bundled audio-tower probe.",
    )
    _add_dtype_arg(p_probe)
    p_probe.add_argument("audio", nargs="+", help="Audio file path(s) or URL(s) to classify.")
    p_probe.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Model ID or alias. Default: {DEFAULT_MODEL_ID}")
    p_probe.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the strict English-only gate threshold (0 to 1).",
    )
    p_probe.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_probe.set_defaults(func=_cmd_probe_audio)

    # probe-text
    p_tprobe = sub.add_parser(
        "probe-text",
        help="Detect written language, code/noise, and content role with the bundled L02 text probes.",
    )
    _add_dtype_arg(p_tprobe)
    p_tprobe.add_argument("text", nargs="*", help="Text string(s) to classify.")
    p_tprobe.add_argument("--file", action="append", help="Local text/code file path(s) to classify.")
    p_tprobe.add_argument("--model", default=DEFAULT_MODEL_ID, help=f"Model ID or alias. Default: {DEFAULT_MODEL_ID}")
    p_tprobe.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the strict English-only gate threshold (0 to 1).",
    )
    p_tprobe.add_argument("--max-chars", type=int, default=8000, help="Max characters read per --file.")
    p_tprobe.add_argument(
        "--mask-social",
        action="store_true",
        help="Ignore RT/@mention/URL/#hashtag tokens during Layer 2 pooling.",
    )
    p_tprobe.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_tprobe.set_defaults(func=_cmd_probe_text)

    # serve
    p_srv = sub.add_parser("serve", help="Start an on-demand OpenAI-compatible + multimodal local HTTP server.")
    _add_dtype_arg(p_srv)
    p_srv.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_srv.add_argument("--host", default=None, help="Network address to listen on (default 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=None,
                       help="Network port (default 8174). On Windows the server only listens on a private pipe "
                            "unless you give --port or --host. Every account on the computer can reach a port.")
    p_srv.add_argument("--pipe", action="store_true",
                       help="Windows: serve the pipe only your account can open. This is the default there.")
    p_srv.add_argument("--mode", choices=["text", "vision", "audio", "all"], default="all", help="Modality profile when --preload is set.")
    p_srv.add_argument("--preload", action="store_true", help="Load weights immediately on startup instead of lazily on first request.")
    p_srv.add_argument("--idle-timeout", type=int, default=300, help="Seconds of inactivity before unloading weights from RAM (0=never). Default: 300.")
    p_srv.add_argument("--strict-mode", action="store_true", help="Disable automatic modality tower upgrade.")
    p_srv.add_argument("--log-level", default="info")
    p_srv.add_argument("--db", default=None, help=f"v0.2 index for search and Watch (default: {DEFAULT_DB_V2_PATH}).")
    p_srv.add_argument("--state-dir", default=str(Path.home() / ".local" / "share" / "evsearch" / "watch_state"),
                       help="Watch quarantine and extraction journal directory, for runs started by the server.")
    p_srv.add_argument("--watch-config", default=None, metavar="PATH",
                       help="Saved Watch settings file (default: ~/.local/share/evsearch/watch_config.json, "
                            "or EVSEARCH_WATCH_CONFIG).")
    p_srv.add_argument("--rerank-model", default=None, metavar="NAME",
                       help="Model for /v1/rerank: yuanbao (default) or ettin; same as EVSEARCH_RERANK_MODEL.")
    p_srv.set_defaults(func=_cmd_serve)

    # mcp
    p_mcp = sub.add_parser("mcp", help="Start a read-only stdio MCP server (search, get_context) over the v0.2 store.")
    _add_dtype_arg(p_mcp)
    p_mcp.add_argument("--db", default=None, help=f"v0.2 SQLite index path (default: {DEFAULT_DB_V2_PATH}).")
    p_mcp.add_argument("--model", default=None, help="Override model ID (defaults to index metadata or default model).")
    p_mcp.add_argument("--dim", type=int, default=None, help="Override dim (defaults to index metadata or native dim).")
    p_mcp.add_argument("--idle-timeout", type=int, default=300, help="Seconds of inactivity before unloading weights from RAM (0=never). Default: 300.")
    p_mcp.set_defaults(func=_cmd_mcp)

    # watch
    default_watch_state = Path.home() / ".local" / "share" / "evsearch" / "watch_state"
    p_watch = sub.add_parser("watch", help="Run a throttled three-phase, two-pass v0.2 background indexing slice.")
    _add_dtype_arg(p_watch)
    p_watch.add_argument("paths", nargs="*", default=[],
                         help="Root directory/directories to scan (default: the saved --config folders, else Documents).")
    p_watch.add_argument("--db", default=None, help=f"v0.2 SQLite index path (default: {DEFAULT_DB_V2_PATH}).")
    p_watch.add_argument("--state-dir", default=str(default_watch_state), help="Quarantine & extraction journal directory.")
    p_watch.add_argument("--scope", choices=["personal", "code"], default=None,
                         help="Indexing scope (default: the saved --config scope, else personal).")
    p_watch.add_argument("--model", default=None, help=f"HF model ID or alias. Default: the index's, else {DEFAULT_MODEL_ID}")
    p_watch.add_argument("--dim", type=int, default=None, help="Matryoshka embedding dimension (default: the index's, else 256).")
    p_watch.add_argument(
        "--max-minutes", type=float, default=None,
        help="Wall-clock cap for this run, CPU waits included (default: the saved --config value, else 10.0). "
             "0 means no cap: run until done, waiting out busy-CPU pauses. Battery, Low Power and heat "
             "still stop a run at once.",
    )
    p_watch.add_argument(
        "--config", nargs="?", const="", default=None, metavar="PATH",
        help="Read folders, folder rules, scope, time cap and battery choice from saved Watch settings "
             "(default file: ~/.local/share/evsearch/watch_config.json, or EVSEARCH_WATCH_CONFIG). Paths given "
             "here replace the saved folders; --allow, --deny and --include add to the saved rules.",
    )
    p_watch.add_argument("--on-battery", action="store_true", help="Allow indexing while running on battery power.")
    p_watch.add_argument(
        "--priority", choices=["low", "normal"], default=None,
        help="low (default, or the saved setting): run at low process priority, so your apps always come "
             "first and Watch keeps going more slowly while they are busy. normal: normal priority, pausing "
             "while other programs keep the CPU nearly full.",
    )
    p_watch.add_argument(
        "--catch-up", action="store_true",
        help="A catch-up run (the schedule starts one every hour): does work only while the index still has a "
             "backlog, as the saved catch_up setting says (overnight, idle or off), and otherwise ends at once.",
    )
    p_watch.add_argument(
        "--include", action="append", choices=["system", "apps"], metavar="{system,apps}",
        help="Index a category of folders skipped by default; repeatable. system: the OS itself "
             "(macOS /System, /Library, /usr; Windows C:\\Windows, ProgramData; Linux /usr, /etc, /boot, /lib). "
             "apps: installed software (macOS /Applications and app bundles; Windows Program Files on any drive, "
             "Store and Steam folders; Linux /opt and /snap).",
    )
    p_watch.add_argument(
        "--include-system", action="store_true",
        help="Same as --include system: the OS's own files only. Apps are separate (--include-apps).",
    )
    p_watch.add_argument(
        "--include-apps", action="store_true", help="Same as --include apps: installed software only.",
    )
    p_watch.add_argument(
        "--allow", action="append", metavar="PATH",
        help="Index this folder or file even where a built-in rule skips it (AppData, ~/Library, another "
             "home, a hidden folder, a secret...). Rules that match inside it still apply. Repeatable.",
    )
    p_watch.add_argument(
        "--deny", action="append", metavar="PATH",
        help="Never index this folder or file. The most specific --allow/--deny entry wins; a tie goes to "
             "--deny. Repeatable.",
    )
    p_watch.add_argument("--setup", action="store_true", help="macOS: generate/compile EvsearchHelper.app and the LaunchAgent. "
                              "Windows: write a Task Scheduler definition and print how to register it. "
                              "Linux: write a systemd user service and timer and print how to enable them.")
    p_watch.add_argument("--dry-run", action="store_true", help="Print plan or scan counts without mutating index or host.")
    p_watch.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_watch.set_defaults(func=_cmd_watch)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "dtype", None):
        # Read by the PyTorch engine, here and in any worker it starts; MLX ignores it.
        os.environ["EVSEARCH_DTYPE"] = args.dtype
    try:
        return int(args.func(args))
    except (ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
