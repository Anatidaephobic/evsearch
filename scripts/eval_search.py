"""Measure how often search puts the right file first, with the reranker off and on.

    evsearch pull --reranker            # once
    python scripts/eval_search.py       # the made-up files and questions in scripts/search_eval

To measure your own files, give a folder and a questions file with one JSON object per line,
``{"query": "...", "want": "path/inside/the/folder.md"}``::

    python scripts/eval_search.py --files ~/Documents/notes --queries my-questions.jsonl

It indexes the folder into a new index under ``--work``, so your own index isn't touched, and
searches the way ``evsearch search`` does.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

SAMPLE = Path(__file__).resolve().parent / "search_eval"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_sample(folder: Path) -> None:
    for item in load_jsonl(SAMPLE / "corpus.jsonl"):
        target = folder / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item["text"], encoding="utf-8")


def rank_of(paths: Sequence[str], want: str) -> Optional[int]:
    """Where ``want`` came, counting from 1, or None if it isn't there."""
    return paths.index(want) + 1 if want in paths else None


def summarize(ranks: Sequence[Optional[int]]) -> dict[str, float]:
    n = len(ranks)

    def share(limit: int) -> float:
        return 100.0 * sum(r is not None and r <= limit for r in ranks) / n

    return {
        "n": n,
        "first": share(1),
        "top5": share(5),
        "top20": share(20),
        "mrr": sum(1.0 / r for r in ranks if r) / n,
    }


def build_index(files: Path, db: Path) -> None:
    run = "import sys; from evsearch.cli import main; sys.exit(main())"
    subprocess.run(
        [sys.executable, "-c", run, "index", "--deep", str(files), "--db", str(db), "--quiet"], check=True
    )


def search_all(db: Path, files: Path, queries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from evsearch.engine import EmbeddingEngine
    from evsearch.engine_common import BACKEND
    from evsearch.ranking_v2 import default_min_z, search_v2
    from evsearch.reranker import Reranker
    from evsearch.search_rerank import RERANK_DEPTH, SearchReranker
    from evsearch.store_v2 import StoreV2

    reranker = Reranker(backend=BACKEND)
    if not reranker.is_downloaded():
        raise SystemExit("The rerank model isn't downloaded. Run `evsearch pull --reranker` first.")
    search_reranker = SearchReranker(reranker)

    with StoreV2(db) as store:
        stats = store.stats()
        engine = EmbeddingEngine(model_id=stats["model_id"])

        def first_order(query: str) -> list[Any]:
            vector = engine.embed_texts([query], task="SearchQuery", dim=stats["dim"])[0]
            return search_v2(
                store, query_text=query, query_embedding=vector, query_mode="text", scope=None,
                top_k=RERANK_DEPTH, group_by_file=True, min_z=default_min_z(None, stats["chunks"]),
                include_contexts=False,
            )

        def names(hits: Sequence[Any]) -> list[str]:
            return [Path(hit.file_path).resolve().relative_to(files).as_posix() for hit in hits]

        # Load both models before timing anything.
        search_reranker.reorder(store, "warm up the models", first_order("warm up the models"))
        if search_reranker.error:
            raise SystemExit(f"Reranking can't run here: {search_reranker.error}")

        rows = []
        for number, item in enumerate(queries, 1):
            start = time.perf_counter()
            hits = first_order(item["query"])
            middle = time.perf_counter()
            order, scores = search_reranker.reorder(store, item["query"], hits)
            end = time.perf_counter()
            if search_reranker.error:
                raise SystemExit(f"Reranking failed on {item['query']!r}: {search_reranker.error}")
            rows.append({
                "query": item["query"],
                "group": item.get("group", "all"),
                "want": item["want"],
                "off": rank_of(names(hits), item["want"]),
                "on": rank_of(names([hits[i] for i in order]), item["want"]),
                "reranked": bool(scores),
                "search_ms": 1000 * (middle - start),
                "rerank_ms": 1000 * (end - middle),
            })
            print(f"{number}/{len(queries)}", file=sys.stderr, flush=True)
        info = {"files": stats["files"], "chunks": stats["chunks"], "backend": BACKEND,
                "embedding_model": stats["model_id"], "rerank_model": reranker.model_id,
                "rerank_device": reranker.pick_device()}
    return rows, info


def report(rows: list[dict[str, Any]], info: dict[str, Any]) -> str:
    lines = [
        f"{info['files']} files, {len(rows)} questions, {info['backend']} on {info['rerank_device']}",
        "",
        "| Questions | Count | First: off | First: on | Top 5: off | Top 5: on | In top 20 | MRR: off | MRR: on |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    groups = ["all", *sorted({r["group"] for r in rows} - {"all"})]
    for group in groups:
        chosen = [r for r in rows if group == "all" or r["group"] == group]
        off, on = summarize([r["off"] for r in chosen]), summarize([r["on"] for r in chosen])
        lines.append(
            f"| {group} | {off['n']} | {off['first']:.0f}% | {on['first']:.0f}% | {off['top5']:.0f}% | "
            f"{on['top5']:.0f}% | {off['top20']:.0f}% | {off['mrr']:.3f} | {on['mrr']:.3f} |"
        )
    # A file that wasn't found counts as place 99.
    better = [r for r in rows if (r["on"] or 99) < (r["off"] or 99)]
    worse = [r for r in rows if (r["on"] or 99) > (r["off"] or 99)]
    reranked = [r["rerank_ms"] for r in rows if r["reranked"]]
    lines += [
        "",
        f"Reranking moved the right file up for {len(better)} questions and down for {len(worse)}.",
        f"Median time: search {statistics.median(r['search_ms'] for r in rows):.0f} ms, reranking "
        f"{statistics.median(reranked) if reranked else 0:.0f} ms more ({len(reranked)} questions reranked).",
    ]
    for title, changed in (("Down", worse), ("Up", better)):
        lines += ["", f"{title}:"] + [f"- {r['query']!r}: place {r['off']} -> {r['on']}" for r in changed]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--files", help="Folder to search (default: the made-up sample files).")
    parser.add_argument("--queries", help="Questions, one JSON object per line (default: the sample questions).")
    parser.add_argument("--work", default="search-eval-work", help="Where the index goes (default: %(default)s).")
    parser.add_argument("--output", help="Also save every question's places as JSON.")
    args = parser.parse_args(argv)
    if args.files and not args.queries:
        parser.error("--files needs --queries, with the file each question should find.")

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=work))
    if args.files:
        files = Path(args.files).expanduser().resolve()
    else:
        files = run / "files"
        write_sample(files)
    queries = load_jsonl(Path(args.queries) if args.queries else SAMPLE / "queries.jsonl")
    if not queries:
        parser.error("The questions file is empty.")
    if missing := sorted({q["want"] for q in queries if not (files / q["want"]).is_file()}):
        parser.error(f"These wanted files aren't in {files}: {', '.join(missing)}")

    db = run / "index.sqlite"
    build_index(files, db)
    rows, info = search_all(db, files, queries)
    print(report(rows, info))
    if args.output:
        Path(args.output).write_text(json.dumps({"info": info, "questions": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
