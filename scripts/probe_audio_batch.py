"""Batch classifier for local audio/video files and folders with long-form chunking.

Usage:
  uv run python scripts/probe_audio_batch.py ~/Downloads/voice_notes/ memo.m4a
  uv run python scripts/probe_audio_batch.py --compare-v2 --json /tmp/ood_local.json ~/Recordings
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

from evsearch.audio_probe import V1_PROBE_PATH, V2_PROBE_PATH, V3_PROBE_PATH
from evsearch.engine import DEFAULT_MODEL_ID, EmbeddingEngine

AUDIO_VIDEO_EXTS = {
    ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".webm", ".mp4", ".mov", ".mkv",
}


def resolve_probe_arg(spec: Optional[str]) -> Path:
    if spec is None or spec.lower() == "v3":
        return V3_PROBE_PATH if V3_PROBE_PATH.is_file() else V2_PROBE_PATH
    if spec.lower() == "v2":
        return V2_PROBE_PATH
    if spec.lower() == "v1":
        return V1_PROBE_PATH
    return Path(spec).expanduser().resolve()


def collect_media_files(inputs: list[str]) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            if p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in AUDIO_VIDEO_EXTS:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        files.append(resolved)
        else:
            print(f"Warning: path not found: {raw}", file=sys.stderr)
    return files


def _fmt_row(item: dict[str, Any], compare_v2: bool) -> str:
    name = Path(item["file"]).name
    if len(name) > 28:
        name = name[:25] + "..."
    if "error" in item:
        return f"{name:<28s} | ERROR: {item['error']}"
    pr = item["probe"]
    langs = ",".join(pr["detected_languages"]) or "-"
    conf = "yes" if pr["language_confident"] else ("sil" if pr["is_silence"] else "no")
    mus = f"{pr['p_music']:.2f}" if pr["has_music"] else "-"
    line = (
        f"{name:<28s} | {item['total_seconds']:6.1f}s | {item['active_seconds']:6.1f}s | "
        f"{item['num_chunks']:2d} | {pr['label']:<12s} | {conf:<4s} | "
        f"{langs:<14s} | {mus:<5s} | {pr['p_en_speech']:.3f}"
    )
    if compare_v2 and "v2" in item:
        v2p = item["v2"]["probe"]
        v2_conf = "yes" if v2p["language_confident"] else ("sil" if v2p["is_silence"] else "no")
        if v2p["label"] == pr["label"] and v2_conf == conf:
            diff = "="
        else:
            diff = f"v2:{v2p['label']}({v2_conf})"
        line += f" | {diff}"
    return line


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="Audio/video files or directories to scan recursively")
    ap.add_argument("--probe", default="v3", help="Probe path or alias ('v3', 'v2', 'v1', default: v3)")
    ap.add_argument("--compare-v2", action="store_true", help="Also run v2 side-by-side and show diffs")
    ap.add_argument("--max-minutes", type=float, default=None, help="Optional cap on active audio per file")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID, help="MLX model ID or alias")
    ap.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON results")
    args = ap.parse_args()

    files = collect_media_files(args.paths)
    if not files:
        print("No supported audio/video files found.", file=sys.stderr)
        return 2

    probe_path = resolve_probe_arg(args.probe)
    if not probe_path.is_file():
        print(f"Probe artifact not found: {probe_path}", file=sys.stderr)
        return 2

    max_chunks = max(1, math.ceil(args.max_minutes * 60.0 / 30.0)) if args.max_minutes is not None else None
    engine = EmbeddingEngine(model_id=args.model, probe_path=probe_path)
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    header = (
        f"{'file':<28s} | {'dur':>7s} | {'active':>7s} | {'ch':>2s} | "
        f"{'label':<12s} | {'conf':<4s} | {'langs':<14s} | {'music':<5s} | {'p_en':>5s}"
    )
    if args.compare_v2:
        header += " | v2_diff"
    print(f"Scanning {len(files)} file(s) with {probe_path.name}...\n")
    print(header)
    print("-" * len(header))

    try:
        for path in files:
            try:
                out = engine.classify_long_audio(path, probe_path=probe_path, max_chunks=max_chunks)
                entry: dict[str, Any] = {
                    "file": str(path),
                    "total_seconds": round(out["total_seconds"], 2),
                    "active_seconds": round(out["active_seconds"], 2),
                    "num_chunks": out["num_chunks"],
                    "chunk_labels": out["chunk_labels"],
                    "truncated": out["truncated"],
                    "probe": out["result"].to_dict(),
                }
                if args.compare_v2 and V2_PROBE_PATH.is_file():
                    out_v2 = engine.classify_long_audio(path, probe_path=V2_PROBE_PATH, max_chunks=max_chunks)
                    entry["v2"] = {
                        "chunk_labels": out_v2["chunk_labels"],
                        "probe": out_v2["result"].to_dict(),
                    }
            except Exception as exc:
                entry = {"file": str(path), "error": str(exc)}
            rows.append(entry)
            print(_fmt_row(entry, args.compare_v2), flush=True)
    finally:
        mem = engine.memory_stats()
        engine.unload()

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(f"\nDone {len(rows)} file(s) in {elapsed_s:.2f}s (peak MLX RAM: {mem['mlx_peak_mb']} MB)")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": engine.model_id,
            "probe": str(probe_path),
            "compare_v2": bool(args.compare_v2),
            "elapsed_seconds": elapsed_s,
            "mlx_peak_mb": mem["mlx_peak_mb"],
            "items": rows,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
