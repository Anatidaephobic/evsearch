"""Ultralight local multimodal vector store backed by SQLite + NumPy."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "evsearch" / "index.db"

TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".csv", ".tsv", ".org", ".log"}
CODE_EXTENSIONS = {
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".rs", ".go", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".kt",
    ".swift", ".m", ".mm", ".sh", ".bash", ".zsh", ".fish", ".sql",
    ".rb", ".php", ".lua", ".zig", ".html", ".css", ".scss",
    ".json", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".heif", ".avif"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build", ".next",
    ".cache", "target", ".DS_Store",
}


def classify_file(path: Path) -> Optional[str]:
    """Return modality string for a supported file path, or None if unsupported."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in TEXT_EXTENSIONS:
        return "text"
    return None


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_files(
    paths: Iterable[Path],
    *,
    recursive: bool = True,
    modalities: Optional[set[str]] = None,
) -> list[tuple[Path, str]]:
    """Collect supported files and their detected modalities from files or directories."""
    found: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    for raw in paths:
        p = raw.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")

        candidates: Iterable[Path]
        if p.is_file():
            candidates = [p]
        elif recursive:
            candidates = p.rglob("*")
        else:
            candidates = p.glob("*")

        for cand in candidates:
            if not cand.is_file():
                continue
            if any(part in IGNORED_DIRS or (part.startswith(".") and part != ".") for part in cand.relative_to(p if p.is_dir() else p.parent).parts):
                continue
            if cand in seen:
                continue
            mod = classify_file(cand)
            if mod is None:
                continue
            if modalities and mod not in modalities:
                continue
            seen.add(cand)
            found.append((cand, mod))

    found.sort(key=lambda item: str(item[0]))
    return found


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    modality: str
    source_path: Optional[str]
    title: Optional[str]
    preview: str
    metadata: dict[str, Any]


class VectorStore:
    """Single-file SQLite + NumPy exact cosine vector index."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY,
                modality TEXT NOT NULL,
                source_path TEXT,
                title TEXT,
                preview TEXT NOT NULL DEFAULT '',
                sha256 TEXT,
                dim INTEGER NOT NULL,
                dtype TEXT NOT NULL DEFAULT 'float32',
                embedding BLOB NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_items_modality ON items(modality);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def get_meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM meta").fetchall()
        return {k: v for k, v in rows}

    def ensure_compatible(self, model_id: str, dim: int) -> None:
        meta = self.get_meta()
        if "dim" in meta and int(meta["dim"]) != dim:
            raise ValueError(
                f"Index at {self.db_path} has dim={meta['dim']}, cannot mix with dim={dim}. "
                "Use the same --dim or a separate --db path."
            )
        if "model_id" in meta and meta["model_id"] != model_id:
            # Warn via metadata update check only if truly incompatible, allow same-family checkpoints?
            # Keep strict by default so cosine spaces stay aligned.
            raise ValueError(
                f"Index at {self.db_path} was built with model={meta['model_id']!r}, "
                f"cannot mix with model={model_id!r}."
            )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('model_id', ?)", (model_id,)
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('dim', ?)", (str(dim),)
        )
        self._conn.commit()

    def get_hash(self, item_id: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT sha256 FROM items WHERE id = ?", (item_id,)
        ).fetchone()
        return row[0] if row else None

    def upsert(
        self,
        *,
        item_id: str,
        embedding: np.ndarray,
        modality: str,
        source_path: Optional[str] = None,
        title: Optional[str] = None,
        preview: str = "",
        sha256: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        storage_dtype: str = "float32",
    ) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        np_dtype = np.float16 if storage_dtype == "float16" else np.float32
        blob = np.ascontiguousarray(vec.astype(np_dtype)).tobytes()

        self._conn.execute(
            """
            INSERT INTO items(
                id, modality, source_path, title, preview, sha256,
                dim, dtype, embedding, metadata_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                modality=excluded.modality,
                source_path=excluded.source_path,
                title=excluded.title,
                preview=excluded.preview,
                sha256=excluded.sha256,
                dim=excluded.dim,
                dtype=excluded.dtype,
                embedding=excluded.embedding,
                metadata_json=excluded.metadata_json,
                updated_at=excluded.updated_at
            """,
            (
                item_id,
                modality,
                source_path,
                title,
                preview,
                sha256,
                int(vec.shape[0]),
                storage_dtype,
                blob,
                json.dumps(metadata or {}, ensure_ascii=False),
                time.time(),
            ),
        )
        self._conn.commit()

    def delete(self, item_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def stats(self) -> dict[str, Any]:
        meta = self.get_meta()
        rows = self._conn.execute(
            "SELECT modality, COUNT(*) FROM items GROUP BY modality ORDER BY modality"
        ).fetchall()
        total = sum(count for _, count in rows)
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "model_id": meta.get("model_id"),
            "dim": int(meta["dim"]) if "dim" in meta else None,
            "total_items": total,
            "by_modality": {mod: count for mod, count in rows},
            "db_size_bytes": size_bytes,
        }

    @staticmethod
    def _matches_probe_filters(
        meta: dict[str, Any],
        *,
        languages: Optional[set[str]] = None,
        roles: Optional[set[str]] = None,
        exclude_noise: bool = False,
        confident_only: bool = False,
    ) -> bool:
        tp_raw = meta.get("text_probe")
        tp: Optional[dict[str, Any]] = tp_raw if isinstance(tp_raw, dict) else None

        ap_raw = meta.get("audio_probe")
        aps: list[dict[str, Any]] = []
        if isinstance(ap_raw, dict):
            aps = [ap_raw]
        elif isinstance(ap_raw, list):
            aps = [p for p in ap_raw if isinstance(p, dict)]

        if exclude_noise:
            if tp is not None and (
                tp.get("label") == "noise"
                or tp.get("content_role") == "noise"
                or bool(tp.get("is_empty"))
            ):
                return False
            if aps and all(
                p.get("label") == "non_speech" or bool(p.get("is_silence"))
                for p in aps
            ):
                return False

        if roles is not None:
            if tp is None:
                return False
            if str(tp.get("content_role") or "").lower() not in roles:
                return False

        def _probe_matches_lang(probe: dict[str, Any], target_langs: set[str]) -> bool:
            prim = str(probe.get("primary_language") or "").lower()
            lbl = str(probe.get("label") or "").lower()
            if confident_only:
                if not probe.get("language_confident"):
                    return False
                return (prim in target_langs) or (lbl in target_langs)
            det = {str(x).lower() for x in (probe.get("detected_languages") or [])}
            return (prim in target_langs) or (lbl in target_langs) or bool(det & target_langs)

        if languages is not None:
            matched = (tp is not None and _probe_matches_lang(tp, languages)) or any(
                _probe_matches_lang(ap, languages) for ap in aps
            )
            if not matched:
                return False
        elif confident_only:
            probes: list[dict[str, Any]] = ([tp] if tp is not None else []) + aps
            if not any(bool(p.get("language_confident")) for p in probes):
                return False

        return True

    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 10,
        modalities: Optional[Iterable[str]] = None,
        languages: Optional[Iterable[str]] = None,
        roles: Optional[Iterable[str]] = None,
        exclude_noise: bool = False,
        confident_only: bool = False,
    ) -> list[SearchHit]:
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        meta = self.get_meta()
        if "dim" in meta and int(meta["dim"]) != q.shape[0]:
            raise ValueError(
                f"Query dim={q.shape[0]} does not match index dim={meta['dim']}."
            )

        if modalities:
            mod_list = list(modalities)
            placeholders = ",".join("?" for _ in mod_list)
            rows = self._conn.execute(
                f"""
                SELECT id, modality, source_path, title, preview, dim, dtype, embedding, metadata_json
                FROM items
                WHERE modality IN ({placeholders})
                """,
                mod_list,
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, modality, source_path, title, preview, dim, dtype, embedding, metadata_json
                FROM items
                """
            ).fetchall()

        if not rows:
            return []

        lang_set = {str(x).strip().lower() for x in languages if str(x).strip()} if languages else None
        if lang_set is not None and not lang_set:
            lang_set = None
        role_set = {str(x).strip().lower() for x in roles if str(x).strip()} if roles else None
        if role_set is not None and not role_set:
            role_set = None

        filtered: list[tuple[Any, dict[str, Any]]] = []
        for row in rows:
            row_meta = json.loads(row[8]) if row[8] else {}
            if (
                lang_set is not None
                or role_set is not None
                or exclude_noise
                or confident_only
            ) and not self._matches_probe_filters(
                row_meta,
                languages=lang_set,
                roles=role_set,
                exclude_noise=exclude_noise,
                confident_only=confident_only,
            ):
                continue
            filtered.append((row, row_meta))

        if not filtered:
            return []

        vectors = []
        for row, _ in filtered:
            np_dtype = np.float16 if row[6] == "float16" else np.float32
            vec = np.frombuffer(row[7], dtype=np_dtype).astype(np.float32, copy=False)
            vectors.append(vec)

        matrix = np.vstack(vectors)
        scores = matrix @ q
        k = min(top_k, len(filtered))
        top_indices = np.argpartition(-scores, k - 1)[:k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        hits: list[SearchHit] = []
        for idx in top_indices:
            row, row_meta = filtered[int(idx)]
            hits.append(
                SearchHit(
                    id=row[0],
                    score=float(scores[int(idx)]),
                    modality=row[1],
                    source_path=row[2],
                    title=row[3],
                    preview=row[4],
                    metadata=row_meta,
                )
            )
        return hits
