"""Unit tests for normalized StoreV2 schema, float16 scan, orphan GC, and parity checks."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from evsearch.store_v2 import (
    ONE_BIT_PREFILTER_THRESHOLD,
    ONE_BIT_RESERVOIR_SIZE,
    ChunkInput,
    StoreV2,
)


def _unit(seed: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,)).astype(np.float32)
    return v / np.linalg.norm(v)


def test_schema_pragmas_and_meta(tmp_path):
    with StoreV2(tmp_path / "v2.db") as store:
        meta = store.get_meta()
        assert meta["schema_version"] == "2"
        fk = store._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        jm = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert fk == 1
        assert str(jm).lower() == "wal"

        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 256)
        with pytest.raises(ValueError, match="dim="):
            store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 128)
        with pytest.raises(ValueError, match="model="):
            store.ensure_compatible("google/embeddinggemma-2", 256)


def test_cross_file_vector_dedup_and_orphan_gc(tmp_path):
    with StoreV2(tmp_path / "dedup.db") as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 32)
        v_shared = _unit(1)
        v_dir = _unit(2)
        v_orphan = _unit(3)

        assert store.upsert_vector("ck_shared", v_shared) is True
        # Duplicate chunk_key is a zero-work no-op returning False.
        assert store.upsert_vector("ck_shared", v_shared) is False
        assert store.upsert_vector("ck_dir", v_dir) is True
        assert store.upsert_vector("ck_orphan", v_orphan) is True

        dir_id = store.upsert_directory("/tmp/docs", "docs", chunk_key="ck_dir")
        f1 = store.upsert_file(
            dir_id=dir_id, path="/tmp/docs/a.md", dev=1, ino=100, mtime=1.0, size=10, kind="doc"
        )
        f2 = store.upsert_file(
            dir_id=dir_id, path="/tmp/docs/b.md", dev=1, ino=101, mtime=1.0, size=10, kind="doc"
        )

        store.replace_file_chunks(
            f1,
            [ChunkInput(chunk_index=0, chunk_key="ck_shared", centering_bucket="text", body="shared text")],
        )
        store.replace_file_chunks(
            f2,
            [ChunkInput(chunk_index=0, chunk_key="ck_shared", centering_bucket="text", body="shared text")],
        )

        # ck_orphan is unreferenced; ck_shared (chunks) and ck_dir (directories) must survive.
        pruned = store.gc_orphan_vectors()
        assert pruned == 1
        assert store.has_vector("ck_orphan") is False
        assert store.has_vector("ck_shared") is True
        assert store.has_vector("ck_dir") is True

        # Deleting one file leaves ck_shared referenced by the second file.
        assert store.delete_file(f1) is True
        assert store.gc_orphan_vectors() == 0
        assert store.has_vector("ck_shared") is True

        # Deleting the second file orphans ck_shared, while ck_dir remains referenced by directory.
        assert store.delete_file("/tmp/docs/b.md") is True
        assert store.search_fts("shared") == []
        assert store.gc_orphan_vectors() == 1
        assert store.has_vector("ck_shared") is False
        assert store.has_vector("ck_dir") is True


def test_float16_blocked_scan_parity(tmp_path):
    with StoreV2(tmp_path / "scan.db") as store:
        dim = 64
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", dim)
        rng = np.random.default_rng(42)
        raw_vecs = rng.normal(size=(50, dim)).astype(np.float32)
        raw_vecs /= np.linalg.norm(raw_vecs, axis=1, keepdims=True)

        expected: dict[str, float] = {}
        q = _unit(99, dim=dim)
        for i in range(50):
            key = f"k_{i:03d}"
            store.upsert_vector(key, raw_vecs[i], dtype="float16")
            expected[key] = float(raw_vecs[i].astype(np.float16).astype(np.float32) @ q)

        keys, scores = store.scan_float16_blocked(q, block_size=7)
        assert len(keys) == 50
        assert scores.dtype == np.float32
        for k, s in zip(keys, scores):
            np.testing.assert_allclose(s, expected[k], atol=1e-6, rtol=1e-5)

        subset_keys, subset_scores = store.scan_float16_blocked(
            q, block_size=2, chunk_keys=["k_005", "k_017", "k_005"]
        )
        assert set(subset_keys) == {"k_005", "k_017"}
        assert len(subset_keys) == 2
        for k, s in zip(subset_keys, subset_scores):
            np.testing.assert_allclose(s, expected[k], atol=1e-6, rtol=1e-5)

        assert ONE_BIT_PREFILTER_THRESHOLD == 500_000
        assert store.stats()["uses_1bit_prefilter"] is False


def test_one_bit_boundary_packing_and_legacy_backfill(tmp_path):
    db_path = tmp_path / "signs.db"
    query = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float32)
    with StoreV2(db_path, one_bit_prefilter_threshold=2) as store:
        store.upsert_vector("z", -query)
        store.upsert_vector("b", query, dtype="float32")
        assert not store.stats()["uses_1bit_prefilter"]
        store.upsert_vector("a", query)
        assert store.stats()["uses_1bit_prefilter"]
        # Simulate a pre-prefilter v2 database.
        store._conn.execute("DROP TABLE vector_signs")
        store._conn.commit()

    for _ in range(2):
        with StoreV2(db_path, one_bit_prefilter_threshold=2) as store:
            assert list(store.iter_one_bit_candidates(query, batch_size=2)) == [["a", "b"], ["z"]]
            keys, _ = store.scan_float16_blocked(query)
            assert set(keys) == {"a", "b", "z"}  # exact API is still exact above the threshold
            signs = dict(store._conn.execute("SELECT chunk_key, code FROM vector_signs"))
            assert signs == {"a": b"\xaa\x80", "b": b"\xaa\x80", "z": b"\x55\x00"}

    with StoreV2(db_path, one_bit_prefilter_threshold=2) as store:
        d = store.upsert_directory("/dir", "dir", chunk_key="a")
        store.upsert_directory("/dir/sub", "sub", chunk_key="b")
        assert store.gc_orphan_vectors() == 1
        assert not store.stats()["uses_1bit_prefilter"]
        assert list(store.iter_one_bit_candidates(query)) == [["a", "b"]]
        assert store.get_directory(d).chunk_key == "a"


def test_one_bit_reservoir_is_bounded_stable_and_scale_only(tmp_path):
    db_path = tmp_path / "reservoir.db"
    n = ONE_BIT_RESERVOIR_SIZE + 100
    vec = _unit(42)
    with StoreV2(db_path, one_bit_prefilter_threshold=1) as store:
        d = store.upsert_directory("/corpus", "corpus")
        fid = store.upsert_file(
            dir_id=d, path="/corpus/main", dev=1, ino=1, mtime=1, size=1, kind="doc"
        )
        for i in range(n):
            store.upsert_vector(f"key{i:04}", vec)
        store.upsert_vector("backfill", vec)
        store.upsert_vector("directory", vec)
        store.upsert_directory("/corpus/sub", "sub", chunk_key="directory")
        chunks = [ChunkInput(i, f"key{i:04}", "text") for i in range(n)]
        chunks += [ChunkInput(n, "backfill", "text", sets_scale=0), ChunkInput(n + 1, "key0000", "text")]
        store.replace_file_chunks(fid, chunks)

        sample = store.one_bit_calibration_reservoir()
        keys = {key for key, _ in sample}
        assert len(sample) == len(keys) == ONE_BIT_RESERVOIR_SIZE
        assert not {"directory", "backfill"} & keys
        assert keys != {f"key{i:04}" for i in range(ONE_BIT_RESERVOIR_SIZE)}

        store.replace_file_chunks(fid, list(reversed(chunks)))
        assert store.one_bit_calibration_reservoir() == sample
        store.replace_file_chunks(fid, [ChunkInput(0, sample[0][0], "image")])
        assert store.one_bit_calibration_reservoir() == [(sample[0][0], "image")]

    with StoreV2(db_path) as store:
        assert store.one_bit_calibration_reservoir() == [(sample[0][0], "image")]


def test_reconcile_move_and_neighbor_chunks(tmp_path):
    with StoreV2(tmp_path / "move.db") as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 16)
        d1 = store.upsert_directory("/tmp/a", "a")
        d2 = store.upsert_directory("/tmp/b", "b")
        for idx in range(5):
            store.upsert_vector(f"ck_{idx}", _unit(10 + idx, dim=16))

        fid = store.upsert_file(
            dir_id=d1, path="/tmp/a/notes.md", dev=7, ino=777, mtime=10.0, size=500, kind="doc"
        )
        store.replace_file_chunks(
            fid,
            [
                ChunkInput(
                    chunk_index=idx,
                    chunk_key=f"ck_{idx}",
                    centering_bucket="text",
                    loc_start=float(idx * 10),
                    loc_end=float(idx * 10 + 9),
                    title="Notes",
                    rel_path="a/notes.md",
                    body=f"paragraph {idx} about running tests",
                    preview=f"para {idx}",
                )
                for idx in range(5)
            ],
        )

        moved_id = store.reconcile_move(7, 777, "/tmp/b/renamed.md", d2)
        assert moved_id == fid
        rec = store.get_file(fid)
        assert rec is not None
        assert rec.path == "/tmp/b/renamed.md"
        assert rec.dir_id == d2

        neighbors = store.get_neighbor_chunks("/tmp/b/renamed.md", 2, window=1)
        assert [c.chunk_index for c in neighbors] == [1, 2, 3]
        assert [c.preview for c in neighbors] == ["para 1", "para 2", "para 3"]


def test_contexts_fts5_and_golden_parity(tmp_path):
    with StoreV2(tmp_path / "ctx.db") as store:
        store.set_context("/Users/dev", "Workspace root")
        store.set_context("/Users/dev/project", "Multimodal embeddings")
        store.set_context("/Users/dev/project-other", "Unrelated")
        matches = store.get_contexts_for_path("/Users/dev/project/src/main.py")
        assert matches == [
            ("/Users/dev", "Workspace root"),
            ("/Users/dev/project", "Multimodal embeddings"),
        ]

        d = store.upsert_directory("/Users/dev/project", "project")
        fid = store.upsert_file(
            dir_id=d, path="/Users/dev/project/readme.md", dev=1, ino=2, mtime=1.0, size=100, kind="doc"
        )
        store.replace_file_chunks(
            fid,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key=None,
                    centering_bucket="text",
                    title="Architecture Guide",
                    rel_path="project/readme.md",
                    body="Running golden parity checks prevents silent drifts.",
                ),
                ChunkInput(
                    chunk_index=1,
                    chunk_key=None,
                    centering_bucket="text",
                    title="Grocery List",
                    rel_path="project/readme.md",
                    body="Apples and bananas only.",
                ),
            ],
        )
        # Porter stemming: "preventing" matches "prevents"
        fts_hits = store.search_fts("preventing")
        assert len(fts_hits) == 1

        ref = _unit(101, dim=32)
        store.set_golden_parity(ref, model_id="mlx-community/embeddinggemma-2-8bit", runtime_version="0.8.1")
        assert store.verify_golden_parity(ref) > 0.99999

        # A v2 payload written before the startup guard is still readable.
        golden = json.loads(store.get_meta()["golden_parity"])
        del golden["schema_version"], golden["probe_versions"]
        store.set_meta("golden_parity", json.dumps(golden))
        assert store.ensure_golden_parity(
            ref, model_id="mlx-community/embeddinggemma-2-8bit", runtime_version="0.8.1"
        ) > 0.99999

        drifted = _unit(202, dim=32)
        with pytest.raises(ValueError, match="Golden parity check failed"):
            store.verify_golden_parity(drifted)

        with pytest.raises(sqlite3.IntegrityError):
            store._conn.execute(
                "INSERT INTO chunks(file_id, chunk_index, chunk_key, centering_bucket) VALUES (?, 0, NULL, 'text')",
                (999999,),
            )


def test_ensure_golden_parity_at_startup(tmp_path):
    db_path = tmp_path / "parity.db"
    ref = _unit(31)
    kwargs = {"model_id": "test-model", "runtime_version": "0.8.1", "probe_versions": {"text": "v1"}}
    with StoreV2(db_path) as store:
        assert store.ensure_golden_parity(ref, **kwargs) == pytest.approx(1.0)
        assert store.get_meta()["model_id"] == kwargs["model_id"]
        with pytest.raises(ValueError, match="Vector dim="):
            store.upsert_vector("bad-dim", ref[:-1])
        store.upsert_vector("indexed", ref)
        original = store.get_meta()["golden_parity"]

    with StoreV2(db_path) as store:
        # Safe runtime upgrades use the original reference, not a rolling baseline.
        assert store.ensure_golden_parity(ref, **(kwargs | {"runtime_version": "0.8.2"})) == pytest.approx(1.0)
        assert store.get_meta()["golden_parity"] == original

        with pytest.raises(ValueError, match=r"(?i)cosine.*reindex"):
            store.ensure_golden_parity(-ref, **kwargs)
        with pytest.raises(ValueError, match=r"(?i)model.*reindex"):
            store.ensure_golden_parity(ref, **(kwargs | {"model_id": "new-model"}))
        with pytest.raises(ValueError, match=r"(?i)probe.*reindex"):
            store.ensure_golden_parity(ref, **(kwargs | {"probe_versions": {"text": "v2"}}))
        with pytest.raises(ValueError, match=r"(?i)dim.*reindex"):
            store.ensure_golden_parity(ref[:-1], **kwargs)
        with pytest.raises(ValueError, match=r"(?i)finite"):
            store.ensure_golden_parity(np.full_like(ref, np.nan), **kwargs)
        assert store.get_meta()["golden_parity"] == original

        golden = json.loads(original)
        store.set_meta("golden_parity", json.dumps(golden | {"sha256": "corrupted"}))

    with pytest.raises(ValueError, match=r"(?i)checksum.*reindex"):
        StoreV2(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE meta SET value = ? WHERE key = 'golden_parity'", (original,))
        conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    with pytest.raises(ValueError, match=r"(?i)schema.*reindex"):
        StoreV2(db_path)


def test_ensure_golden_does_not_bless_a_populated_legacy_index(tmp_path):
    with StoreV2(tmp_path / "legacy.db") as store:
        ref = _unit(32)
        store.upsert_vector("legacy", ref)
        with pytest.raises(ValueError, match=r"(?i)missing.*reindex"):
            store.ensure_golden_parity(ref, model_id="test-model", runtime_version="0.8.1")
        assert "golden_parity" not in store.get_meta()
