"""Normalized v0.2 SQLite store with FTS5, exact scans, and a packed-sign index."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, TypeVar

import numpy as np

from ._watch_state import init_watch_schema

DEFAULT_DB_V2_PATH = Path.home() / ".local" / "share" / "evsearch" / "index_v2.db"
SCHEMA_VERSION = "2"
ONE_BIT_PREFILTER_THRESHOLD = 500_000
ONE_BIT_PREFILTER_CANDIDATES = 500
ONE_BIT_RESERVOIR_SIZE = 2_048
GOLDEN_MIN_COSINE = 0.9995
_SQL_KEY_BATCH_SIZE = 500  # below SQLite's portable bind-variable limit
_BYTE_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
VALID_CENTERING_BUCKETS = frozenset(
    {"text", "image", "audio", "video", "composite_vision", "folder_gist"}
)


@dataclass(frozen=True)
class ChunkInput:
    """Input payload for a single file chunk (optionally paired with a deduplicated vector key)."""

    chunk_index: int
    chunk_key: Optional[str]
    centering_bucket: str
    loc_start: Optional[float] = None
    loc_end: Optional[float] = None
    sets_scale: int = 1
    preview: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    title: str = ""
    rel_path: str = ""
    ocr_text: str = ""
    body: str = ""
    original: str = ""


@dataclass(frozen=True)
class ChunkRecord:
    """Persisted chunk occurrence joined with file metadata."""

    id: int
    file_id: int
    file_path: str
    chunk_index: int
    chunk_key: Optional[str]
    centering_bucket: str
    loc_start: Optional[float]
    loc_end: Optional[float]
    sets_scale: int
    preview: str
    metadata: dict[str, Any]


def sqlite_int(value: int) -> int:
    """Fit a stat field into SQLite's signed 64-bit INTEGER.

    Windows reports 64-bit volume serial numbers (and ReFS 128-bit file ids)
    that can exceed it. Values that fit are unchanged; unsigned 64-bit values
    wrap to their two's-complement form, and wider ones are folded first. Use
    it on both sides when comparing a stat result with a stored dev or ino.
    """
    value = int(value)
    if -(1 << 63) <= value < (1 << 63):
        return value
    while value >= (1 << 64):
        value = (value & ((1 << 64) - 1)) ^ (value >> 64)
    return value - (1 << 64) if value >= (1 << 63) else value


@dataclass(frozen=True)
class FileRecord:
    """Persisted indexed file metadata."""

    id: int
    dir_id: int
    scope: str
    path: str
    dev: int
    ino: int
    mtime: float
    size: int
    sha256: Optional[str]
    kind: str
    backfill_complete: int
    info: dict[str, Any]
    updated_at: float


@dataclass(frozen=True)
class DirectoryRecord:
    """Persisted unique directory entry with optional semantic dir_vec key."""

    id: int
    scope: str
    path: str
    rel_label: str
    chunk_key: Optional[str]


@dataclass(frozen=True)
class ScanHit:
    """Raw cosine score from exact blocked float16 scan."""

    chunk_key: str
    cosine: float


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


_Key = TypeVar("_Key", str, int)


def _key_batches(keys: Sequence[_Key], size: int = _SQL_KEY_BATCH_SIZE) -> Iterator[Sequence[_Key]]:
    for start in range(0, len(keys), size):
        yield keys[start : start + size]


def _sign_row(key: str, vec: np.ndarray) -> tuple[str, int, bytes, bytes]:
    # Untouched padding bits are zero on both sides of the Hamming comparison.
    code = np.packbits(vec >= 0).tobytes()
    priority = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return key, vec.size, code, priority


# Windows paths may use either separator; POSIX names may contain a backslash.
_PATH_SEPS = "/\\" if os.name == "nt" else "/"


def _normalize_prefix(path_prefix: str | Path) -> str:
    raw = str(path_prefix).strip()
    if raw == "/":
        return "/"
    stripped = raw.rstrip(_PATH_SEPS)
    if os.name == "nt" and len(stripped) == 2 and stripped[1] == ":":
        return stripped + "\\"  # Keep a drive root such as C:\ whole.
    return stripped or "/"


def _match_key(path: str) -> str:
    """The form two folder prefixes are compared in: Windows ignores case and separator style."""
    if "\\" in _PATH_SEPS:
        return path.replace("/", "\\").casefold()
    return path


def _is_under_prefix(path: str, prefix: str) -> bool:
    if prefix == "/":
        return True
    path, prefix = _match_key(path), _match_key(prefix)
    if path == prefix:
        return True
    if prefix[-1:] in _PATH_SEPS:
        return path.startswith(prefix)
    return any(path.startswith(prefix + sep) for sep in _PATH_SEPS)


class StoreV2:
    """Normalized v0.2 SQLite store separating `vectors(chunk_key)` from `chunks(file_id, chunk_key)`."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_V2_PATH,
        *,
        one_bit_prefilter_threshold: int = ONE_BIT_PREFILTER_THRESHOLD,
    ) -> None:
        if one_bit_prefilter_threshold < 0:
            raise ValueError("one_bit_prefilter_threshold must be non-negative.")
        self._one_bit_prefilter_threshold = one_bit_prefilter_threshold
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        try:
            if self._conn.execute(
                "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'meta'"
            ).fetchone():
                # Fail before updating schema or using an index with corrupt parity metadata.
                self._read_golden_parity(self.get_meta())
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._init_schema()
        except Exception:
            self._conn.close()
            raise

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS contexts (
                path_prefix TEXT PRIMARY KEY,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vectors (
                chunk_key TEXT PRIMARY KEY,
                dim INTEGER NOT NULL,
                dtype TEXT NOT NULL DEFAULT 'float16',
                embedding BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vector_signs (
                chunk_key TEXT PRIMARY KEY REFERENCES vectors(chunk_key) ON DELETE CASCADE,
                dim INTEGER NOT NULL,
                code BLOB NOT NULL,
                priority BLOB NOT NULL
            ) WITHOUT ROWID;

            CREATE INDEX IF NOT EXISTS idx_vector_signs_priority ON vector_signs(priority);

            CREATE TABLE IF NOT EXISTS directories (
                id INTEGER PRIMARY KEY,
                scope TEXT NOT NULL DEFAULT 'personal',
                path TEXT NOT NULL UNIQUE,
                rel_label TEXT NOT NULL,
                chunk_key TEXT REFERENCES vectors(chunk_key)
            );

            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY,
                dir_id INTEGER NOT NULL REFERENCES directories(id),
                scope TEXT NOT NULL DEFAULT 'personal',
                path TEXT NOT NULL UNIQUE,
                dev INTEGER NOT NULL,
                ino INTEGER NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                sha256 TEXT,
                kind TEXT NOT NULL,
                backfill_complete INTEGER NOT NULL DEFAULT 1,
                info_json TEXT NOT NULL DEFAULT '{}',
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                chunk_key TEXT REFERENCES vectors(chunk_key),
                centering_bucket TEXT NOT NULL,
                loc_start REAL,
                loc_end REAL,
                sets_scale INTEGER NOT NULL DEFAULT 1,
                preview TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
                title, rel_path, ocr_text, body, original UNINDEXED,
                tokenize='porter unicode61'
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_file_idx ON chunks(file_id, chunk_index);
            CREATE INDEX IF NOT EXISTS idx_chunks_key ON chunks(chunk_key);
            CREATE INDEX IF NOT EXISTS idx_chunks_bucket ON chunks(centering_bucket);
            CREATE INDEX IF NOT EXISTS idx_chunks_scale_key_bucket
                ON chunks(chunk_key, centering_bucket) WHERE sets_scale = 1;
            CREATE INDEX IF NOT EXISTS idx_files_dev_ino ON files(dev, ino);
            CREATE INDEX IF NOT EXISTS idx_files_watch_visuals ON files(dir_id, scope, path)
                WHERE kind IN ('image', 'screenshot');
            CREATE INDEX IF NOT EXISTS idx_directories_key ON directories(chunk_key);
            """
        )
        init_watch_schema(self._conn)
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "StoreV2":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Meta & golden-vector parity
    # ------------------------------------------------------------------

    def get_meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM meta").fetchall()
        return {k: v for k, v in rows}

    def set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._write_meta(key, value)

    def _write_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            INSERT INTO meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def _insert_index_identity(self, model_id: str, dim: int) -> None:
        self._conn.executemany(
            "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
            (("model_id", model_id), ("dim", str(dim))),
        )

    def ensure_compatible(self, model_id: str, dim: int) -> None:
        meta = self.get_meta()
        golden = self._read_golden_parity(meta)
        identity = golden[0] if golden is not None else meta
        if "dim" in identity and int(identity["dim"]) != dim:
            raise ValueError(
                f"Index at {self.db_path} has dim={identity['dim']}, cannot mix with dim={dim}. Reindex required."
            )
        if "model_id" in identity and identity["model_id"] != model_id:
            raise ValueError(
                f"Index at {self.db_path} was built with model={identity['model_id']!r}, "
                f"cannot mix with model={model_id!r}. Reindex required."
            )
        with self._conn:
            self._insert_index_identity(model_id, dim)

    def set_golden_parity(
        self,
        vector: np.ndarray,
        *,
        model_id: str,
        runtime_version: str,
        probe_versions: Optional[dict[str, str]] = None,
    ) -> str:
        """Store an L2-normalized reference float32 vector and its SHA-256 digest in `meta`."""
        vec = self._golden_candidate(vector)
        with self._conn:
            return self._write_golden_parity(vec, model_id, runtime_version, probe_versions)

    def _write_golden_parity(
        self, vec: np.ndarray, model_id: str, runtime_version: str, probe_versions: Optional[dict[str, str]]
    ) -> str:
        raw = vec.tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        payload = {
            "model_id": model_id,
            "runtime_version": runtime_version,
            "schema_version": SCHEMA_VERSION,
            "probe_versions": probe_versions or {},
            "dim": vec.size,
            "sha256": digest,
            "vector_b64": base64.b64encode(raw).decode("ascii"),
        }
        serialized = json.dumps(payload, sort_keys=True)
        self._read_golden_parity(self.get_meta() | {"golden_parity": serialized})
        self._write_meta("golden_parity", serialized)
        return digest

    @staticmethod
    def _golden_candidate(vector: np.ndarray) -> np.ndarray:
        cand = _l2_normalize(vector)
        if not np.isfinite(cand).all() or not np.isclose(np.linalg.norm(cand), 1.0):
            raise ValueError("Golden parity requires a finite, nonzero vector.")
        return cand

    def _read_golden_parity(self, meta: dict[str, str]) -> Optional[tuple[dict[str, Any], np.ndarray]]:
        if meta.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError(f"Index at {self.db_path} has an incompatible schema version. Reindex required.")
        if "golden_parity" not in meta:
            return None
        try:
            payload = json.loads(meta["golden_parity"])
            raw = base64.b64decode(payload["vector_b64"], validate=True)
            ref = np.frombuffer(raw, dtype=np.float32)
            if not all(isinstance(payload[k], str) and payload[k] for k in ("model_id", "runtime_version")):
                raise ValueError("Missing model or runtime identity")
            probes = payload.get("probe_versions", {})
            if not isinstance(probes, dict) or not all(isinstance(v, str) for v in probes.values()):
                raise ValueError("Invalid probe versions")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid golden parity metadata at {self.db_path}. Reindex required.") from exc
        if payload.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("Golden parity checksum mismatch. Reindex required.")
        # Original v2 golden payloads did not repeat the schema version or include probes.
        if payload.get("schema_version", "2") != SCHEMA_VERSION:
            raise ValueError("Golden parity schema version mismatch. Reindex required.")
        if payload.get("dim") != ref.size or meta.get("dim", str(ref.size)) != str(ref.size):
            raise ValueError("Golden parity dim metadata mismatch. Reindex required.")
        if meta.get("model_id", payload["model_id"]) != payload["model_id"]:
            raise ValueError("Golden parity model metadata mismatch. Reindex required.")
        if not np.isfinite(ref).all() or not np.isclose(np.linalg.norm(ref), 1.0):
            raise ValueError("Invalid golden parity reference vector. Reindex required.")
        return payload, ref

    @staticmethod
    def _verify_golden_cosine(ref: np.ndarray, cand: np.ndarray, min_cosine: float) -> float:
        if ref.shape != cand.shape:
            raise ValueError(f"Golden parity dim mismatch: expected {ref.size}, got {cand.size}. Reindex required.")
        cosine = float(np.clip(np.dot(ref, cand), -1.0, 1.0))
        if not cosine >= min_cosine:
            raise ValueError(
                f"Golden parity check failed: cosine={cosine:.6f} < min_cosine={min_cosine:.6f}. Reindex required."
            )
        return cosine

    def verify_golden_parity(
        self,
        vector: np.ndarray,
        *,
        min_cosine: float = GOLDEN_MIN_COSINE,
    ) -> float:
        """Verify candidate runtime vector against stored golden reference (`>= min_cosine`)."""
        golden = self._read_golden_parity(self.get_meta())
        if golden is None:
            raise KeyError("No golden_parity entry stored in meta.")
        return self._verify_golden_cosine(golden[1], self._golden_candidate(vector), min_cosine)

    def ensure_golden_parity(
        self,
        vector: np.ndarray,
        *,
        model_id: str,
        runtime_version: str,
        probe_versions: Optional[dict[str, str]] = None,
    ) -> float:
        """At runtime startup, check a fresh embedding of the same fixed golden input.

        Seed only an empty vector index. Runtime upgrades are allowed if the embedding
        still passes against the original reference; model/schema/probe drift requires
        reindexing. Call before indexing or searching with the active runtime.
        """
        if not runtime_version:
            raise ValueError("A runtime_version is required for golden parity.")
        cand = self._golden_candidate(vector)
        # Lock out concurrent index writers between checking emptiness and seeding.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            meta = self.get_meta()
            golden = self._read_golden_parity(meta)
            if meta.get("model_id", model_id) != model_id:
                raise ValueError("Golden parity model mismatch. Reindex required.")
            if meta.get("dim", str(cand.size)) != str(cand.size):
                raise ValueError("Golden parity dim mismatch. Reindex required.")
            if golden is None:
                if self._conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                    raise ValueError("Missing golden parity for an existing vector index. Reindex required.")
                self._insert_index_identity(model_id, cand.size)
                self._write_golden_parity(cand, model_id, runtime_version, probe_versions)
                return 1.0
            payload, ref = golden
            if payload["model_id"] != model_id:
                raise ValueError("Golden parity model mismatch. Reindex required.")
            if payload.get("probe_versions", {}) != (probe_versions or {}):
                raise ValueError("Golden parity probe versions mismatch. Reindex required.")
            return self._verify_golden_cosine(ref, cand, GOLDEN_MIN_COSINE)

    # ------------------------------------------------------------------
    # Hierarchical folder contexts
    # ------------------------------------------------------------------

    def _stored_prefix(self, prefix: str) -> str:
        """An existing row for the same folder spelled another way (Windows case), else ``prefix``."""
        key = _match_key(prefix)
        for stored, _ in self.list_contexts():
            if _match_key(stored) == key:
                return stored
        return prefix

    def set_context(self, path_prefix: str | Path, description: str) -> None:
        prefix = self._stored_prefix(_normalize_prefix(path_prefix))
        self._conn.execute(
            """
            INSERT INTO contexts(path_prefix, description) VALUES (?, ?)
            ON CONFLICT(path_prefix) DO UPDATE SET description = excluded.description
            """,
            (prefix, description),
        )
        self._conn.commit()

    def delete_context(self, path_prefix: str | Path) -> bool:
        prefix = self._stored_prefix(_normalize_prefix(path_prefix))
        cur = self._conn.execute("DELETE FROM contexts WHERE path_prefix = ?", (prefix,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_contexts(self) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT path_prefix, description FROM contexts ORDER BY LENGTH(path_prefix) ASC, path_prefix ASC"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def get_contexts_for_path(self, path: str | Path) -> list[tuple[str, str]]:
        """Return matching ancestor/exact `contexts` ordered shallowest-to-deepest."""
        norm = _normalize_prefix(path)
        matches: list[tuple[str, str]] = []
        for prefix, desc in self.list_contexts():
            if _is_under_prefix(norm, prefix):
                matches.append((prefix, desc))
        return matches

    # ------------------------------------------------------------------
    # Deduplicated vectors
    # ------------------------------------------------------------------

    def has_vector(self, chunk_key: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM vectors WHERE chunk_key = ?", (chunk_key,)
        ).fetchone()
        return row is not None

    def upsert_vector(
        self,
        chunk_key: str,
        embedding: np.ndarray,
        *,
        dtype: str = "float16",
    ) -> bool:
        """Store L2-normalized vector if `chunk_key` is absent. Returns True if inserted."""
        if dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported vector dtype {dtype!r}; expected 'float16' or 'float32'.")
        if self.has_vector(chunk_key):
            return False

        vec = _l2_normalize(embedding)
        meta = self.get_meta()
        if "dim" in meta and int(meta["dim"]) != int(vec.shape[0]):
            raise ValueError(
                f"Vector dim={vec.shape[0]} does not match store dim={meta['dim']}."
            )

        np_dtype = np.float16 if dtype == "float16" else np.float32
        stored = vec.astype(np_dtype)
        with self._conn:
            self._conn.execute(
                "INSERT INTO vectors(chunk_key, dim, dtype, embedding) VALUES (?, ?, ?, ?)",
                (chunk_key, vec.size, dtype, stored.tobytes()),
            )
            self._conn.execute(
                "INSERT INTO vector_signs(chunk_key, dim, code, priority) VALUES (?, ?, ?, ?)",
                _sign_row(chunk_key, stored),
            )
        return True

    # ------------------------------------------------------------------
    # Directories, files, and chunks + FTS5
    # ------------------------------------------------------------------

    def upsert_directory(
        self,
        path: str | Path,
        rel_label: str,
        *,
        scope: str = "personal",
        chunk_key: Optional[str] = None,
    ) -> int:
        norm_path = str(path)
        self._conn.execute(
            """
            INSERT INTO directories(scope, path, rel_label, chunk_key)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                scope = excluded.scope,
                rel_label = excluded.rel_label,
                chunk_key = excluded.chunk_key
            """,
            (scope, norm_path, rel_label, chunk_key),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id FROM directories WHERE path = ?", (norm_path,)
        ).fetchone()
        assert row is not None
        return int(row[0])

    def get_directory(self, dir_id: int) -> Optional[DirectoryRecord]:
        row = self._conn.execute(
            "SELECT id, scope, path, rel_label, chunk_key FROM directories WHERE id = ?",
            (dir_id,),
        ).fetchone()
        if not row:
            return None
        return DirectoryRecord(
            id=int(row[0]),
            scope=row[1],
            path=row[2],
            rel_label=row[3],
            chunk_key=row[4],
        )

    def upsert_file(
        self,
        *,
        dir_id: int,
        path: str | Path,
        dev: int,
        ino: int,
        mtime: float,
        size: int,
        kind: str,
        scope: str = "personal",
        sha256: Optional[str] = None,
        backfill_complete: int = 1,
        info: Optional[dict[str, Any]] = None,
        _commit: bool = True,
    ) -> int:
        norm_path = str(path)
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO files(
                dir_id, scope, path, dev, ino, mtime, size,
                sha256, kind, backfill_complete, info_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                dir_id = excluded.dir_id,
                scope = excluded.scope,
                dev = excluded.dev,
                ino = excluded.ino,
                mtime = excluded.mtime,
                size = excluded.size,
                sha256 = excluded.sha256,
                kind = excluded.kind,
                backfill_complete = excluded.backfill_complete,
                info_json = excluded.info_json,
                updated_at = excluded.updated_at
            """,
            (
                dir_id,
                scope,
                norm_path,
                sqlite_int(dev),
                sqlite_int(ino),
                float(mtime),
                int(size),
                sha256,
                kind,
                int(backfill_complete),
                json.dumps(info or {}, ensure_ascii=False),
                now,
            ),
        )
        if _commit:
            self._conn.commit()
        row = self._conn.execute("SELECT id FROM files WHERE path = ?", (norm_path,)).fetchone()
        assert row is not None
        return int(row[0])

    def get_file(self, path_or_id: str | Path | int) -> Optional[FileRecord]:
        if isinstance(path_or_id, int):
            row = self._conn.execute(
                """
                SELECT id, dir_id, scope, path, dev, ino, mtime, size,
                       sha256, kind, backfill_complete, info_json, updated_at
                FROM files WHERE id = ?
                """,
                (path_or_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT id, dir_id, scope, path, dev, ino, mtime, size,
                       sha256, kind, backfill_complete, info_json, updated_at
                FROM files WHERE path = ?
                """,
                (str(path_or_id),),
            ).fetchone()
        if not row:
            return None
        return FileRecord(
            id=int(row[0]),
            dir_id=int(row[1]),
            scope=row[2],
            path=row[3],
            dev=int(row[4]),
            ino=int(row[5]),
            mtime=float(row[6]),
            size=int(row[7]),
            sha256=row[8],
            kind=row[9],
            backfill_complete=int(row[10]),
            info=json.loads(row[11]) if row[11] else {},
            updated_at=float(row[12]),
        )

    def reconcile_move(
        self,
        dev: int,
        ino: int,
        new_path: str | Path,
        new_dir_id: int,
        *,
        mtime: Optional[float] = None,
        size: Optional[int] = None,
    ) -> Optional[int]:
        """Update `files.path` / `dir_id` by `(dev, ino)` on moves/renames with zero re-embedding."""
        row = self._conn.execute(
            "SELECT id, mtime, size FROM files WHERE dev = ? AND ino = ?",
            (sqlite_int(dev), sqlite_int(ino)),
        ).fetchone()
        if not row:
            return None
        file_id = int(row[0])
        eff_mtime = float(row[1]) if mtime is None else float(mtime)
        eff_size = int(row[2]) if size is None else int(size)
        self._conn.execute(
            """
            UPDATE files
            SET path = ?, dir_id = ?, mtime = ?, size = ?, updated_at = ?
            WHERE id = ?
            """,
            (str(new_path), int(new_dir_id), eff_mtime, eff_size, time.time(), file_id),
        )
        self._conn.commit()
        return file_id

    def replace_file_chunks(
        self,
        file_id: int,
        chunks: Sequence[ChunkInput],
    ) -> list[int]:
        """Atomically replace all chunks and FTS5 entries for `file_id`."""
        with self._conn:
            self._clear_file_chunks(file_id)
            return self._insert_file_chunks(file_id, chunks)

    def _clear_file_chunks(self, file_id: int) -> None:
        self._conn.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)", (file_id,))
        self._conn.execute("DELETE FROM chunks WHERE file_id=?", (file_id,))

    def _insert_file_chunks(self, file_id: int, chunks: Sequence[ChunkInput]) -> list[int]:
        """Insert occurrences in the caller's transaction, without rewriting old chunks."""
        inserted_ids: list[int] = []
        for chunk in chunks:
            if chunk.centering_bucket not in VALID_CENTERING_BUCKETS:
                raise ValueError(
                    f"Invalid centering_bucket {chunk.centering_bucket!r}; "
                    f"expected one of {sorted(VALID_CENTERING_BUCKETS)}."
                )
            cur = self._conn.execute(
                """
                INSERT INTO chunks(
                    file_id, chunk_index, chunk_key, centering_bucket,
                    loc_start, loc_end, sets_scale, preview, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_id,
                    int(chunk.chunk_index),
                    chunk.chunk_key,
                    chunk.centering_bucket,
                    chunk.loc_start,
                    chunk.loc_end,
                    int(chunk.sets_scale),
                    chunk.preview,
                    json.dumps(chunk.metadata, ensure_ascii=False),
                ),
            )
            chunk_id = int(cur.lastrowid)
            self._conn.execute(
                """
                INSERT INTO fts(rowid, title, rel_path, ocr_text, body, original)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    chunk.title,
                    chunk.rel_path,
                    chunk.ocr_text,
                    chunk.body,
                    chunk.original,
                ),
            )
            inserted_ids.append(chunk_id)
        return inserted_ids

    def delete_file(self, path_or_id: str | Path | int) -> bool:
        """Delete a file (cascading chunks) and remove its FTS5 rows."""
        rec = self.get_file(path_or_id)
        if rec is None:
            return False
        with self._conn:
            old_ids = [
                int(r[0])
                for r in self._conn.execute(
                    "SELECT id FROM chunks WHERE file_id = ?", (rec.id,)
                ).fetchall()
            ]
            if old_ids:
                placeholders = ",".join("?" for _ in old_ids)
                self._conn.execute(f"DELETE FROM fts WHERE rowid IN ({placeholders})", old_ids)
            cur = self._conn.execute("DELETE FROM files WHERE id = ?", (rec.id,))
        return cur.rowcount > 0

    def gc_orphan_vectors(self) -> int:
        """Prune unreferenced vector blobs not used by any chunk or directory."""
        cur = self._conn.execute(
            """
            DELETE FROM vectors
            WHERE chunk_key NOT IN (
                SELECT chunk_key FROM chunks WHERE chunk_key IS NOT NULL
                UNION
                SELECT chunk_key FROM directories WHERE chunk_key IS NOT NULL
            )
            """
        )
        self._conn.commit()
        return int(cur.rowcount)

    def get_chunk_texts(self, chunk_ids: Sequence[int]) -> dict[int, str]:
        """The full text of each chunk (its OCR text when it has no body), by chunk id."""
        ids = [int(i) for i in chunk_ids]
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._conn.execute(f"SELECT rowid, body, ocr_text FROM fts WHERE rowid IN ({marks})", ids)
        return {int(rowid): body or ocr or "" for rowid, body, ocr in rows}

    def get_neighbor_chunks(
        self,
        path: str | Path,
        chunk_index: int,
        *,
        window: int = 2,
    ) -> list[ChunkRecord]:
        """Fetch `[chunk_index - window, chunk_index + window]` chunks for `path` ordered by index."""
        lo = chunk_index - max(0, int(window))
        hi = chunk_index + max(0, int(window))
        rows = self._conn.execute(
            """
            SELECT c.id, c.file_id, f.path, c.chunk_index, c.chunk_key,
                   c.centering_bucket, c.loc_start, c.loc_end, c.sets_scale,
                   c.preview, c.metadata_json
            FROM chunks c
            JOIN files f ON f.id = c.file_id
            WHERE f.path = ? AND c.chunk_index BETWEEN ? AND ?
            ORDER BY c.chunk_index ASC
            """,
            (str(path), lo, hi),
        ).fetchall()
        return [
            ChunkRecord(
                id=int(r[0]),
                file_id=int(r[1]),
                file_path=r[2],
                chunk_index=int(r[3]),
                chunk_key=r[4],
                centering_bucket=r[5],
                loc_start=r[6],
                loc_end=r[7],
                sets_scale=int(r[8]),
                preview=r[9],
                metadata=json.loads(r[10]) if r[10] else {},
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Packed shortlist, exact blocked scan & FTS5 lookup
    # ------------------------------------------------------------------

    def _vector_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def uses_one_bit_prefilter(self) -> bool:
        return self._vector_count() > self._one_bit_prefilter_threshold

    def _ensure_vector_signs(self) -> None:
        """Backfill old v2 rows once, without keeping full embeddings in memory."""
        complete = self._conn.execute(
            "SELECT (SELECT COUNT(*) FROM vector_signs) = (SELECT COUNT(*) FROM vectors)"
        ).fetchone()[0]
        if complete:
            return
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            missing = self._conn.execute(
                """
                SELECT v.chunk_key, v.dtype, v.embedding FROM vectors v
                WHERE NOT EXISTS (SELECT 1 FROM vector_signs s WHERE s.chunk_key = v.chunk_key)
                """
            )
            self._conn.executemany(
                "INSERT INTO vector_signs(chunk_key, dim, code, priority) VALUES (?, ?, ?, ?)",
                (_sign_row(key, np.frombuffer(blob, dtype=dtype)) for key, dtype, blob in missing),
            )

    def iter_one_bit_candidates(
        self, query_embedding: np.ndarray, *, batch_size: int = ONE_BIT_PREFILTER_CANDIDATES
    ) -> Iterator[list[str]]:
        """Yield keys in ascending Hamming distance, breaking ties by key.

        Only packed codes are read after backfill. Batches let ranking discard
        ineligible keys before filling the shortlist without scoring their vectors.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        query_code = np.packbits(q >= 0)
        self._ensure_vector_signs()
        rows = self._conn.execute("SELECT chunk_key, dim, code FROM vector_signs ORDER BY chunk_key")
        keys: list[str] = []
        blocks: list[np.ndarray] = []
        while batch := rows.fetchmany(8192):
            codes = []
            for key, dim, code in batch:
                if dim != q.size:
                    raise ValueError(f"Vector {key!r} has dim={dim}, expected query dim={q.size}.")
                keys.append(key)
                codes.append(code)
            packed = np.frombuffer(b"".join(codes), dtype=np.uint8).reshape(len(batch), query_code.size)
            bits = _BYTE_POPCOUNT[np.bitwise_xor(packed, query_code)]
            blocks.append(bits.sum(axis=1, dtype=np.int32))
        if blocks:
            order = np.argsort(np.concatenate(blocks), kind="stable")
            for start in range(0, len(keys), batch_size):
                yield [keys[i] for i in order[start : start + batch_size]]

    def one_bit_calibration_reservoir(self) -> list[tuple[str, str]]:
        """Return a fixed hash-priority sample of up to 2,048 distinct scale-setting vectors.

        A deduplicated vector gets one slot, regardless of the number of copies.
        In the event of conflicting buckets, use the first bucket in lexical order.
        """
        self._ensure_vector_signs()
        return self._conn.execute(
            """
            SELECT s.chunk_key, (
                SELECT c.centering_bucket FROM chunks c
                WHERE c.chunk_key = s.chunk_key AND c.sets_scale = 1
                ORDER BY c.centering_bucket LIMIT 1
            ) AS bucket
            FROM vector_signs s
            WHERE bucket IS NOT NULL
            ORDER BY s.priority, s.chunk_key
            LIMIT ?
            """,
            (ONE_BIT_RESERVOIR_SIZE,),
        ).fetchall()

    def _vector_scan_batches(
        self, block_size: int, chunk_keys: Optional[Sequence[str]]
    ) -> Iterator[list[tuple[str, int, str, bytes]]]:
        if chunk_keys is None:
            cur = self._conn.execute(
                "SELECT chunk_key, dim, dtype, embedding FROM vectors ORDER BY chunk_key ASC"
            )
            while batch := cur.fetchmany(block_size):
                yield batch
        else:
            for keys in _key_batches(list(dict.fromkeys(chunk_keys)), min(block_size, _SQL_KEY_BATCH_SIZE)):
                binds = ",".join("?" for _ in keys)
                yield self._conn.execute(
                    f"SELECT chunk_key, dim, dtype, embedding FROM vectors WHERE chunk_key IN ({binds})",
                    keys,
                ).fetchall()

    def get_vectors(self, chunk_keys: Sequence[str]) -> dict[str, np.ndarray]:
        """Return the stored unit vectors for the given keys, as float32."""
        out: dict[str, np.ndarray] = {}
        for batch in self._vector_scan_batches(_SQL_KEY_BATCH_SIZE, chunk_keys):
            for key, _dim, dtype, blob in batch:
                out[key] = np.frombuffer(blob, dtype=np.float16 if dtype == "float16" else np.float32).astype(
                    np.float32
                )
        return out

    def scan_float16_blocked(
        self,
        query_embedding: np.ndarray,
        *,
        block_size: int = 8192,
        chunk_keys: Optional[Sequence[str]] = None,
    ) -> tuple[list[str], np.ndarray]:
        """Run exact blocked cosine scan over all or the requested stored vectors."""
        q = _l2_normalize(query_embedding)
        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        out_keys: list[str] = []
        score_blocks: list[np.ndarray] = []

        for batch in self._vector_scan_batches(block_size, chunk_keys):

            # Group contiguous float16 rows cleanly; cast float16 -> float32 per block for exact dot.
            f16_rows: list[np.ndarray] = []
            f16_keys: list[str] = []
            f32_rows: list[np.ndarray] = []
            f32_keys: list[str] = []

            for key, dim, dtype, blob in batch:
                if int(dim) != int(q.shape[0]):
                    raise ValueError(
                        f"Vector {key!r} has dim={dim}, expected query dim={q.shape[0]}."
                    )
                if dtype == "float16":
                    f16_keys.append(key)
                    f16_rows.append(np.frombuffer(blob, dtype=np.float16))
                else:
                    f32_keys.append(key)
                    f32_rows.append(np.frombuffer(blob, dtype=np.float32))

            if f16_rows:
                mat16 = np.vstack(f16_rows).astype(np.float32, copy=False)
                out_keys.extend(f16_keys)
                score_blocks.append(mat16 @ q)
            if f32_rows:
                mat32 = np.vstack(f32_rows)
                out_keys.extend(f32_keys)
                score_blocks.append(mat32 @ q)

        if not score_blocks:
            return [], np.empty((0,), dtype=np.float32)
        return out_keys, np.concatenate(score_blocks)

    def search_fts(self, query_text: str, *, limit: int = 50) -> list[tuple[int, float]]:
        """Query FTS5 with Porter stemming and weighted BM25 `(3.0, 1.0, 1.5, 1.0)`."""
        cleaned = query_text.strip()
        if not cleaned:
            return []
        rows = self._conn.execute(
            """
            SELECT rowid, bm25(fts, 3.0, 1.0, 1.5, 1.0) AS rank
            FROM fts
            WHERE fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (cleaned, int(limit)),
        ).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]

    def stats(self) -> dict[str, Any]:
        meta = self.get_meta()
        vec_count = self._vector_count()
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        file_count = int(self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        dir_count = int(self._conn.execute("SELECT COUNT(*) FROM directories").fetchone()[0])
        return {
            "db_path": str(self.db_path),
            "schema_version": meta.get("schema_version"),
            "model_id": meta.get("model_id"),
            "dim": int(meta["dim"]) if "dim" in meta else None,
            "vectors": vec_count,
            "chunks": chunk_count,
            "files": file_count,
            "directories": dir_count,
            "uses_1bit_prefilter": vec_count > self._one_bit_prefilter_threshold,
        }
