"""Weight-free unit and stdio subprocess tests for the read-only evsearch MCP server."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from evsearch.cli import build_parser
from evsearch.mcp_server import (
    MCP_PROTOCOL_VERSION,
    EvsearchMCPServer,
    _LazyQueryEmbedder,
)
from evsearch.store_v2 import DEFAULT_DB_V2_PATH, ChunkInput, StoreV2


def _basis(dim: int = 32, idx: int = 0) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[idx] = 1.0
    return v


def _unit_with_cosine(base: np.ndarray, cos: float, seed: int) -> np.ndarray:
    q = np.asarray(base, dtype=np.float64)
    q /= np.linalg.norm(q)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=q.shape)
    noise -= np.dot(noise, q) * q
    noise /= np.linalg.norm(noise)
    vec = cos * q + np.sqrt(max(0.0, 1.0 - cos * cos)) * noise
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _seed_store(db_path: Path, *, with_vectors: bool = True) -> np.ndarray:
    dim = 32
    q = _basis(dim, 0)
    with StoreV2(db_path) as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", dim)
        store.set_context("/workspace", "Workspace root")
        store.set_context("/workspace/notes", "Project notes and architecture")
        d_notes = store.upsert_directory("/workspace/notes", "notes", scope="personal")
        d_code = store.upsert_directory("/workspace/src", "src", scope="code")

        if with_vectors:
            rng = np.random.default_rng(42)
            offsets = rng.normal(0.0, 0.02, size=24)
            offsets -= float(np.mean(offsets))
            for i, off in enumerate(offsets):
                ck = f"bg_{i}"
                store.upsert_vector(ck, _unit_with_cosine(q, float(0.55 + off), 100 + i), dtype="float16")
                bg_fid = store.upsert_file(
                    dir_id=d_notes,
                    path=f"/workspace/notes/bg_{i}.md",
                    dev=1,
                    ino=1000 + i,
                    mtime=1.0,
                    size=50,
                    kind="doc",
                    scope="personal",
                )
                store.replace_file_chunks(
                    bg_fid,
                    [ChunkInput(chunk_index=0, chunk_key=ck, centering_bucket="text", body=f"filler {i}")],
                )

            store.upsert_vector("ck_target_0", _unit_with_cosine(q, 0.56, 201), dtype="float16")
            store.upsert_vector("ck_target_1", _unit_with_cosine(q, 0.80, 202), dtype="float16")
            store.upsert_vector("ck_target_2", _unit_with_cosine(q, 0.54, 203), dtype="float16")
            store.upsert_vector("ck_code_0", _unit_with_cosine(q, 0.78, 204), dtype="float16")

        f_notes = store.upsert_file(
            dir_id=d_notes,
            path="/workspace/notes/design.md",
            dev=1,
            ino=2001,
            mtime=1.0,
            size=400,
            kind="doc",
            scope="personal",
        )
        store.replace_file_chunks(
            f_notes,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_target_0" if with_vectors else None,
                    centering_bucket="text",
                    loc_start=1.0,
                    loc_end=10.0,
                    title="Design Intro",
                    rel_path="workspace/notes/design.md",
                    preview="intro paragraph",
                    body="Introduction to hybrid ranking.",
                ),
                ChunkInput(
                    chunk_index=1,
                    chunk_key="ck_target_1" if with_vectors else None,
                    centering_bucket="text",
                    loc_start=11.0,
                    loc_end=25.0,
                    title="Z-Score Calibration",
                    rel_path="workspace/notes/design.md",
                    preview="z-score calibration details",
                    body="Per-bucket z-score calibration prevents composite bias.",
                ),
                ChunkInput(
                    chunk_index=2,
                    chunk_key="ck_target_2" if with_vectors else None,
                    centering_bucket="text",
                    loc_start=26.0,
                    loc_end=40.0,
                    title="FTS5 Fusion",
                    rel_path="workspace/notes/design.md",
                    preview="fts5 coverage fusion",
                    body="Coverage weighting pairs exact terms with meaning.",
                ),
            ],
        )

        f_code = store.upsert_file(
            dir_id=d_code,
            path="/workspace/src/app.py",
            dev=1,
            ino=2002,
            mtime=1.0,
            size=120,
            kind="code",
            scope="code",
        )
        store.replace_file_chunks(
            f_code,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_code_0" if with_vectors else None,
                    centering_bucket="text",
                    loc_start=1.0,
                    loc_end=12.0,
                    title="app.py",
                    rel_path="workspace/src/app.py",
                    preview="def run_server():",
                    body="def run_server(): calibration logic",
                )
            ],
        )
    return q


def _call_tool(server: EvsearchMCPServer, name: str, arguments: dict, req_id: int = 1) -> dict:
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    resp = server.handle_message(raw)
    assert resp is not None
    return resp


def test_mcp_protocol_lifecycle_tools_list_and_errors(tmp_path):
    server = EvsearchMCPServer(db_path=tmp_path / "missing.db")
    try:
        # initialize negotiates supported version and falls back for unknown versions
        init_ok = server.handle_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
        )
        assert init_ok["result"]["protocolVersion"] == "2024-11-05"
        assert init_ok["result"]["serverInfo"]["name"] == "evsearch"

        init_fallback = server.handle_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "initialize",
                    "params": {"protocolVersion": "2099-01-01"},
                }
            )
        )
        assert init_fallback["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

        # notifications produce no reply
        assert (
            server.handle_message(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            is None
        )

        ping_resp = server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}))
        assert ping_resp == {"jsonrpc": "2.0", "id": 3, "result": {}}

        tools_resp = server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}})
        )
        tools = {t["name"]: t for t in tools_resp["result"]["tools"]}
        assert set(tools.keys()) == {"search", "get_context"}
        for spec in tools.values():
            assert spec["annotations"]["readOnlyHint"] is True
            assert spec["annotations"]["destructiveHint"] is False
            assert spec["annotations"]["idempotentHint"] is True
            assert spec["annotations"]["openWorldHint"] is False

        # Standard JSON-RPC error codes
        assert server.handle_message("{bad json")["error"]["code"] == -32700
        assert server.handle_message(json.dumps({"id": 5, "method": "ping"}))["error"]["code"] == -32600
        assert (
            server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 6, "method": "nope"}))[
                "error"
            ]["code"]
            == -32601
        )
        assert (
            server.handle_message(
                json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": []})
            )["error"]["code"]
            == -32602
        )

        # Tool errors (unknown tool & invalid bounds/types)
        unknown_tool = _call_tool(server, "write_file", {})
        assert unknown_tool["result"]["isError"] is True
        assert _call_tool(server, "search", {"query": ""})["result"]["isError"] is True
        assert _call_tool(server, "search", {"query": "ok", "top_k": True})["result"]["isError"] is True
        assert _call_tool(server, "search", {"query": "ok", "top_k": 101})["result"]["isError"] is True
        assert _call_tool(server, "search", {"query": "ok", "scope": "invalid"})["result"]["isError"] is True
        assert _call_tool(server, "get_context", {"path": "/a", "chunk_index": True})["result"]["isError"] is True
        assert _call_tool(server, "get_context", {"path": "/a", "chunk_index": 0, "window": 99})["result"]["isError"] is True
    finally:
        server.close()


def test_mcp_search_and_get_context_end_to_end(tmp_path):
    db_path = tmp_path / "index_v2.db"
    q = _seed_store(db_path, with_vectors=True)
    embed_calls: list[str] = []

    def fake_embed(text: str) -> np.ndarray:
        embed_calls.append(text)
        return q

    server = EvsearchMCPServer(db_path=db_path, embed_fn=fake_embed)
    try:
        # 1. search in personal scope returns design.md with contexts & loc_start/loc_end
        resp = _call_tool(
            server,
            "search",
            {"query": "calibration", "scope": "personal", "top_k": 5, "group_by_file": True},
        )
        assert resp["result"]["isError"] is False
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert embed_calls == ["calibration"]
        assert payload["count"] >= 1
        top = payload["hits"][0]
        assert top["file_path"] == "/workspace/notes/design.md"
        assert top["chunk_index"] == 1
        assert (top["loc_start"], top["loc_end"]) == (11.0, 25.0)
        assert top["contexts"] == [
            {"path_prefix": "/workspace", "description": "Workspace root"},
            {"path_prefix": "/workspace/notes", "description": "Project notes and architecture"},
        ]

        # 2. group_by_file=False and scope="code" + modalities filter
        code_resp = _call_tool(
            server,
            "search",
            {
                "query": "calibration",
                "scope": "code",
                "modalities": ["code"],
                "group_by_file": False,
                "top_k": 5,
            },
        )
        code_payload = json.loads(code_resp["result"]["content"][0]["text"])
        assert [h["file_path"] for h in code_payload["hits"]] == ["/workspace/src/app.py"]

        # 3. get_context NEVER invokes embedder and returns [chunk_index - window, chunk_index + window]
        calls_before = len(embed_calls)
        ctx_resp = _call_tool(
            server,
            "get_context",
            {"path": "/workspace/notes/design.md", "chunk_index": 1, "window": 1},
        )
        assert len(embed_calls) == calls_before
        ctx_payload = json.loads(ctx_resp["result"]["content"][0]["text"])
        assert ctx_payload["found"] is True
        assert ctx_payload["scope"] == "personal"
        assert ctx_payload["kind"] == "doc"
        assert [c["chunk_index"] for c in ctx_payload["chunks"]] == [0, 1, 2]
        assert ctx_payload["contexts"][1]["description"] == "Project notes and architecture"

        # 4. unknown path returns found=False cleanly
        missing_ctx = _call_tool(
            server,
            "get_context",
            {"path": "/workspace/notes/nope.md", "chunk_index": 0},
        )
        missing_payload = json.loads(missing_ctx["result"]["content"][0]["text"])
        assert missing_payload["found"] is False
        assert missing_payload["chunks"] == []
    finally:
        server.close()


def test_mcp_fts_only_store_skips_embedder_and_missing_db_not_created(tmp_path):
    # Missing DB must NOT be created on disk
    missing_db = tmp_path / "never_created.db"
    server_missing = EvsearchMCPServer(db_path=missing_db)
    try:
        resp = _call_tool(server_missing, "search", {"query": "calibration"})
        assert resp["result"]["isError"] is True
        assert not missing_db.exists()
    finally:
        server_missing.close()

    # FTS5-only DB (0 vectors) must NEVER call embed_fn
    fts_db = tmp_path / "fts_only.db"
    _seed_store(fts_db, with_vectors=False)
    embed_mock = MagicMock()
    server_fts = EvsearchMCPServer(db_path=fts_db, embed_fn=embed_mock)
    try:
        resp = _call_tool(server_fts, "search", {"query": "calibration", "scope": "personal"})
        assert resp["result"]["isError"] is False
        embed_mock.assert_not_called()
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["hits"][0]["file_path"] == "/workspace/notes/design.md"
    finally:
        server_fts.close()


def test_mcp_stdout_isolation_and_idle_auto_unload(tmp_path, capsys):
    db_path = tmp_path / "iso.db"
    q = _seed_store(db_path, with_vectors=True)

    def noisy_embed(text: str) -> np.ndarray:
        print("noisy progress bar leak that must go to stderr!")
        return q

    server = EvsearchMCPServer(db_path=db_path, embed_fn=noisy_embed)
    stdin_buf = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "calibration"}}}),
                "",
            ]
        )
        + "\n"
    )
    stdout_buf = io.StringIO()
    exit_code = server.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)
    assert exit_code == 0

    out_lines = [line for line in stdout_buf.getvalue().splitlines() if line.strip()]
    assert len(out_lines) == 1
    parsed = json.loads(out_lines[0])
    assert parsed["id"] == 1
    assert parsed["result"]["isError"] is False
    captured = capsys.readouterr()
    assert "noisy progress bar leak" in captured.err
    assert captured.out == ""

    # Idle auto-unload timer invokes engine.unload() after idle_timeout
    mock_engine = MagicMock()
    mock_engine.embed_texts.return_value = np.expand_dims(q, axis=0)
    embedder = _LazyQueryEmbedder(
        idle_timeout=0.05,
        engine_factory=lambda _m: mock_engine,
    )
    vec = embedder.embed_query("calibration")
    assert vec.shape == q.shape
    deadline = time.monotonic() + 2.0
    while mock_engine.unload.call_count == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mock_engine.unload.call_count == 1
    embedder.close()


def test_cli_mcp_parser_and_subprocess_stdio(tmp_path):
    parser = build_parser()
    args = parser.parse_args(["mcp", "--db", str(tmp_path / "x.db"), "--dim", "256", "--idle-timeout", "60"])
    assert args.command == "mcp"
    assert args.dim == 256
    assert args.idle_timeout == 60

    default_args = parser.parse_args(["mcp"])
    assert default_args.db is None  # The index of the model picked in the launcher.
    assert default_args.idle_timeout == 300

    db_path = tmp_path / "subproc.db"
    _seed_store(db_path, with_vectors=False)
    requests = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": MCP_PROTOCOL_VERSION},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "get_context",
                        "arguments": {"path": "/workspace/notes/design.md", "chunk_index": 1, "window": 1},
                    },
                }
            ),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "evsearch.cli", "mcp", "--db", str(db_path)],
        input=requests,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert [msg["id"] for msg in lines] == [1, 2, 3]
    assert [t["name"] for t in lines[1]["result"]["tools"]] == ["search", "get_context"]
    ctx = json.loads(lines[2]["result"]["content"][0]["text"])
    assert ctx["found"] is True
    assert [c["chunk_index"] for c in ctx["chunks"]] == [0, 1, 2]
