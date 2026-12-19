"""Weight-free CLI integration tests: real SQLite and ranking, fake embeddings."""

import json
from pathlib import Path

import numpy as np
import pytest

from evsearch import _watch_cpu, cli, engine, watch_v2
from evsearch.store import VectorStore
from evsearch.store_v2 import ChunkInput, StoreV2


MODEL = "test/embedding-model"
DIM = 4
QUERY_VECTOR = np.array([1, 0, 0, 0], dtype=np.float32)
BACKGROUND_VECTOR = np.array([0, 1, 0, 0], dtype=np.float32)


@pytest.fixture(autouse=True)
def forbid_real_model(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("CLI tests must not construct the real embedding engine")

    monkeypatch.setattr(engine, "EmbeddingEngine", unexpected)
    monkeypatch.setattr(cli, "EmbeddingEngine", unexpected)


@pytest.fixture
def query_calls(monkeypatch):
    calls = []

    class FakeEngine:
        def __init__(self, *, model_id):
            calls.append(("model", model_id))

        def embed_texts(self, texts, *, task, dim):
            calls.append(("text", texts, task, dim))
            return QUERY_VECTOR[None, :]

        def embed_items(self, items, **kwargs):
            calls.append(("items", items, kwargs))
            return QUERY_VECTOR[None, :]

        def unload(self):
            calls.append(("unload",))

    monkeypatch.setattr(cli, "EmbeddingEngine", FakeEngine)
    return calls


def _seed(store, path, *, body, key=None, bucket="text", lang="en", role="prose", scope="personal"):
    parent = path.parent
    directory_id = store.upsert_directory(parent, parent.name, scope=scope)
    file_id = store.upsert_file(
        dir_id=directory_id, path=path, dev=0, ino=0, mtime=0, size=len(body),
        kind="doc", scope=scope,
    )
    store.replace_file_chunks(file_id, [ChunkInput(
        chunk_index=0, chunk_key=key, centering_bucket=bucket, loc_start=2, loc_end=5,
        title=path.stem, rel_path=path.name, body=body, preview=body,
        metadata={"text_probe": {"label": lang, "content_role": role, "language_confident": True}},
    )])


def test_context_round_trip_and_path_boundaries(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "index.db")
    assert cli.main(["context", "list", "--db", db, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"contexts": []}
    assert not Path(db).exists()

    assert cli.main(["context", "--db", db, "add", "./notes/", "Old label"]) == 0
    assert cli.main(["context", "add", "notes", "Research notes", "--db", db]) == 0
    assert cli.main(["context", "add", "notes/sub", "Meeting notes", "--db", db]) == 0
    capsys.readouterr()
    assert cli.main(["context", "list", "--db", db, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["contexts"] == [
        {"path_prefix": str(tmp_path.resolve() / "notes"), "description": "Research notes"},
        {"path_prefix": str(tmp_path.resolve() / "notes/sub"), "description": "Meeting notes"},
    ]
    with StoreV2(db) as store:
        assert len(store.get_contexts_for_path(tmp_path.resolve() / "notes/sub/report.md")) == 2
        assert not store.get_contexts_for_path(tmp_path.resolve() / "notes-old/report.md")

    assert cli.main(["context", "rm", "./notes/", "--db", db]) == 0
    assert cli.main(["context", "rm", "notes", "--db", db]) == 1
    with StoreV2(db) as store:
        assert len(store.list_contexts()) == 1


def test_default_hybrid_search_and_filters(tmp_path, monkeypatch, capsys, query_calls):
    db = tmp_path / "v2.db"
    monkeypatch.setattr(cli, "DEFAULT_DB_V2_PATH", db)
    monkeypatch.setattr(cli, "DEFAULT_DB_PATH", tmp_path / "v1.db")
    notes = tmp_path / "notes"
    with StoreV2(db) as store:
        store.ensure_compatible(MODEL, DIM)
        store.upsert_vector("semantic", QUERY_VECTOR)
        store.upsert_vector("background", BACKGROUND_VECTOR)
        _seed(store, notes / "concept.md", key="semantic", body="An unrelated title with semantic relevance")
        _seed(store, notes / "lexical.md", body="budget", key="background")
        _seed(store, notes / "wrong-format.txt", body="budget", key="background")
        _seed(store, notes / "wrong-lang.md", body="budget", lang="pt")
        _seed(store, notes / "wrong-role.md", body="budget", role="source_code")
        _seed(store, notes / "wrong-bucket.md", body="budget", bucket="composite_vision")
        _seed(store, notes / "wrong-scope.md", body="budget", scope="code")
        store.set_context(notes.resolve(), "Project finance")

    # Top-k is applied after filtering: the higher-scoring Markdown hit must not hide the TXT hit.
    assert cli.main([
        "search", "budget", "--bucket", "text", "--format", ".TXT", "--lang", "en,es",
        "--role", "prose", "--confident-only", "-k", "1", "--json",
    ]) == 0
    hit, = json.loads(capsys.readouterr().out)["hits"]
    assert Path(hit["file_path"]).name == "wrong-format.txt"
    assert hit["weak"] is False

    assert cli.main([
        "search", "budget", "--bucket", "text", "--format", "md", "--lang", "EN",
        "--role", "prose", "--json",
    ]) == 0
    semantic, lexical = json.loads(capsys.readouterr().out)["hits"]
    assert Path(semantic["file_path"]).name == "concept.md"
    assert semantic["z"] > 2 and semantic["cov"] == 0
    assert Path(lexical["file_path"]).name == "lexical.md"
    assert lexical["cov"] == 1
    assert lexical["preview"] == "budget"
    assert (lexical["loc_start"], lexical["loc_end"]) == (2, 5)
    assert lexical["contexts"] == [{"path_prefix": str(notes.resolve()), "description": "Project finance"}]
    assert query_calls == [("model", MODEL), ("text", ["budget"], "SearchQuery", DIM), ("unload",)] * 2

    assert cli.main(["search", "budget", "--scope", "code", "--json"]) == 0
    hit, = json.loads(capsys.readouterr().out)["hits"]
    assert Path(hit["file_path"]).name == "wrong-scope.md"


def test_lexical_only_search_needs_no_embedder(tmp_path, capsys):
    db = tmp_path / "v2.db"
    with StoreV2(db) as store:
        _seed(store, tmp_path / "notes.txt", body="tracking code TRX50")
        store.set_context(tmp_path.resolve(), "Technical manuals")
    assert cli.main(["search", "TRX50", "--db", str(db)]) == 0
    output = capsys.readouterr().out
    assert "notes.txt" in output and "TRX50" in output and "Technical manuals" in output
    assert cli.main(["search", "--image", "example.jpg", "--db", str(db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"] == []


@pytest.mark.parametrize("with_text", [False, True])
def test_v2_media_query_modes(tmp_path, capsys, query_calls, with_text):
    db = tmp_path / "v2.db"
    with StoreV2(db) as store:
        store.ensure_compatible(MODEL, DIM)
        store.upsert_vector("background", BACKGROUND_VECTOR)
        _seed(store, tmp_path / "dense.md", body="background", key="background")
        _seed(store, tmp_path / "fts.md", body="budget")
    argv = ["search", "budget"] if with_text else ["search"]
    assert cli.main([*argv, "--image", "example.jpg", "--db", str(db), "--min-z", "0", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert {Path(hit["file_path"]).name for hit in hits} == (
        {"fts.md", "dense.md"} if with_text else {"dense.md"}
    )
    assert hits[0]["cov"] == int(with_text)
    (item,), kwargs = query_calls[1][1:]
    assert item.images == ["example.jpg"]
    assert item.text == ("budget" if with_text else None)
    assert kwargs["dim"] == DIM
    assert query_calls[-1] == ("unload",)


def test_deep_index_and_info_default_paths(tmp_path, monkeypatch, capsys):
    db = tmp_path / "v2.db"
    legacy_db = tmp_path / "v1.db"
    monkeypatch.setattr(cli, "DEFAULT_DB_V2_PATH", db)
    monkeypatch.setattr(cli, "DEFAULT_DB_PATH", legacy_db)

    class FakePhaseEmbedder:
        def __init__(self, model_id):
            assert model_id == MODEL

        def embed_texts(self, texts, *, dim, task):
            assert dim == DIM and task == "Document"
            return np.tile(QUERY_VECTOR, (len(texts), 1))

        def resident_weights_bytes(self, phase):
            assert phase == "text"
            return 0

        def unload(self):
            pass

    def no_helper():
        raise FileNotFoundError("Test uses the no-helper watch fallback")

    monkeypatch.setattr(watch_v2, "_MLXPhaseEmbedder", FakePhaseEmbedder)
    monkeypatch.setattr(watch_v2, "_default_apply_mlx_caps", lambda *_: None)
    monkeypatch.setattr(watch_v2, "HelperClient", no_helper)
    monkeypatch.setattr(_watch_cpu, "_read_host_ticks", lambda: None)
    root = tmp_path / "docs"
    root.mkdir()
    (root / "guide.md").write_text("# First\nThis is a searchable section.\n\n# Second\nRead the budgeting handbook here.\n")
    assert cli.main(["index", str(root), "--deep", "--scope", "code", "--model", MODEL, "--dim", str(DIM)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == 1 and result["chunks"] == 2
    assert result["phase_order"] == ["text"]
    with StoreV2(db) as store:
        assert store.get_file(root / "guide.md").scope == "code"
        assert store.search_fts("budgeting")
    assert not legacy_db.exists()

    # Reuse index metadata and existing chunks when rerun without model/dim flags.
    assert cli.main(["index", "--deep", str(root), "--scope", "code"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["chunks"] == 2 and result["phase_order"] == []
    assert cli.main(["index", str(root), "--db", str(db)]) == 2

    assert cli.main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["index"]["schema_version"] == "2"
    assert info["index_v2"]["chunks"] == 2
    with VectorStore(legacy_db):
        pass
    assert cli.main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["index"]["total_items"] == 0
    assert info["index_v2"]["files"] == 1


def test_legacy_search_and_no_cross_schema_writes(tmp_path, monkeypatch, capsys, query_calls):
    db = tmp_path / "legacy.db"
    monkeypatch.setattr(cli, "DEFAULT_DB_PATH", db)
    monkeypatch.setattr(cli, "DEFAULT_DB_V2_PATH", tmp_path / "v2.db")
    with VectorStore(db) as store:
        store.ensure_compatible(MODEL, DIM)
        store.upsert(
            item_id="legacy", embedding=QUERY_VECTOR, modality="text",
            title="Legacy", source_path="/legacy.txt", preview="old",
        )

    assert cli.main(["search", "legacy", "--modality", "text", "--json"]) == 0
    hit, = json.loads(capsys.readouterr().out)["hits"]
    assert hit == {"rank": 1, "score": 1.0, "modality": "text", "title": "Legacy", "source_path": "/legacy.txt", "preview": "old"}
    assert cli.main(["context", "add", str(tmp_path), "label", "--db", str(db)]) == 2
    assert cli.main(["index", "--deep", str(tmp_path), "--db", str(db)]) == 2
    assert cli.main(["search", "legacy", "--bucket", "text", "--db", str(db)]) == 2
    with VectorStore(db) as store:
        assert store.stats()["total_items"] == 1
        assert "schema_version" not in store.get_meta()


def test_legacy_index_still_accepts_single_files(tmp_path, monkeypatch, capsys):
    db = tmp_path / "v1.db"
    monkeypatch.setattr(cli, "DEFAULT_DB_PATH", db)
    path = tmp_path / "notes.txt"
    path.write_text("These are some legacy notes.")

    class FakeLegacyEngine:
        last_text_probes = []

        def __init__(self, *, model_id, mode):
            assert model_id == MODEL and mode == "text"

        def embed_file(self, file, *, dim, **kwargs):
            assert file == path.resolve() and dim == DIM
            return QUERY_VECTOR, "text", "legacy notes"

        def memory_stats(self):
            return {"mlx_peak_mb": 0}

        def unload(self):
            pass

    monkeypatch.setattr(cli, "EmbeddingEngine", FakeLegacyEngine)
    assert cli.main(["index", str(path), "--model", MODEL, "--dim", str(DIM)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["indexed"] == result["total_items"] == 1
    assert result["db_path"] == str(db.resolve())
    assert result["errors"] == []


def test_watch_dry_run_reports_system_skips_and_include_system(tmp_path, capsys):
    root = tmp_path / "root"
    (root / "Tool.app" / "Contents").mkdir(parents=True)
    (root / "Tool.app" / "Contents" / "help.md").write_text("Bundled application help text.")
    (root / "note.md").write_text("A personal note about the garden.")
    base = ["watch", str(root), "--dry-run", "--max-minutes", "0",
            "--db", str(tmp_path / "index.db"), "--state-dir", str(tmp_path / "state")]

    assert cli.main(base) == 0
    out = capsys.readouterr()
    assert "Dry run: 1 files discovered" in out.out
    assert "system_package=1" in out.err and "--include apps" in out.err

    # App bundles are apps, not system files: --include-system leaves them out.
    assert cli.main([*base, "--include-system"]) == 0
    out = capsys.readouterr()
    assert "Dry run: 1 files discovered" in out.out

    assert cli.main([*base, "--include-apps"]) == 0
    out = capsys.readouterr()
    assert "Dry run: 2 files discovered" in out.out
    assert "--include apps" not in out.err

    assert cli.main([*base, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["include_system"] is False
    assert report["discovery_skips"]["system_package"] == 1


def test_system_skip_notice_only_names_system_reasons():
    assert cli._system_skip_notice({"dataless": 3, "package": 1}, False) is None
    assert cli._system_skip_notice({"system_tree": 2}, True) is None
    notice = cli._system_skip_notice({"system_tree": 2, "system_package": 1, "app_tree": 3, "dataless": 4}, False)
    assert notice is not None
    assert "system_tree=2" in notice and "--include system" in notice
    assert "app_tree=3, system_package=1" in notice and "--include apps" in notice
    assert "dataless" not in notice


def test_system_skip_notice_names_only_the_categories_still_skipped():
    skips = {"system_tree": 2, "app_tree": 1}
    notice = cli._system_skip_notice(skips, {"apps"})
    assert notice is not None and "--include system" in notice and "--include apps" not in notice
    assert cli._system_skip_notice(skips, {"system", "apps"}) is None


def test_watch_rule_flags_parse_and_reach_the_dry_run(tmp_path, capsys):
    root = tmp_path / "root"
    (root / "Tool.app" / "Contents").mkdir(parents=True)
    (root / "Tool.app" / "Contents" / "help.md").write_text("Bundled application help text.")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "kept.md").write_text("A note in a hidden folder.")
    (root / "drafts").mkdir()
    (root / "drafts" / "skip.md").write_text("A draft the user keeps out.")
    (root / "note.md").write_text("A personal note about the garden.")
    base = ["watch", str(root), "--dry-run", "--max-minutes", "0", "--json",
            "--db", str(tmp_path / "index.db"), "--state-dir", str(tmp_path / "state")]

    assert cli.main(base) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["include"] == [] and report["allow"] == [] and report["deny"] == []
    assert report["files_discovered"] == 2

    assert cli.main([*base, "--include", "apps", "--allow", str(root / ".hidden"),
                     "--deny", str(root / "drafts")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["include"] == ["apps"]
    assert report["allow"] == [str(root / ".hidden")] and report["deny"] == [str(root / "drafts")]
    assert report["discovery_skips"].get("denied") == 1
    assert report["files_discovered"] == 3  # note, help.md, kept.md

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["watch", "--include", "everything"])


def test_watch_dry_run_lists_rules_and_flags_ones_that_match_nothing(tmp_path, capsys):
    root = tmp_path / "Documents"
    (root / "scratch").mkdir(parents=True)
    (root / "scratch" / "x.md").write_text("scratch")
    (root / "note.md").write_text("A note.")
    elsewhere = tmp_path / "AppData" / "Roaming"
    elsewhere.mkdir(parents=True)
    base = ["watch", str(root), "--dry-run", "--max-minutes", "0",
            "--db", str(tmp_path / "index.db"), "--state-dir", str(tmp_path / "state"),
            "--allow", str(elsewhere), "--deny", str(root / "scratch"), "--deny", str(root / "later")]

    assert cli.main(base) == 0
    out = capsys.readouterr().out
    assert "Your folder rules:" in out
    assert f"--allow {elsewhere} (not under any watched folder" in out
    assert f"--deny {root / 'scratch'}\n" in out
    assert f"--deny {root / 'later'} (doesn't exist yet" in out

    assert cli.main([*base, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [e["status"] for e in report["rule_entries"]] == ["outside_roots", "applies", "missing"]

    assert cli.main(base[:9]) == 0
    assert "Your folder rules" not in capsys.readouterr().out


def test_watch_allow_on_the_floor_prints_a_note(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    (root / "note.md").write_text("A personal note.")
    state = root / "state"
    state.mkdir()
    assert cli.main(["watch", str(root), "--dry-run", "--max-minutes", "0", "--allow", str(state),
                     "--db", str(tmp_path / "index.db"), "--state-dir", str(state)]) == 0
    err = capsys.readouterr().err
    assert f"--allow {state}" in err and "can't be honoured" in err
    assert cli.main(["watch", str(root), "--dry-run", "--json", "--max-minutes", "0", "--allow", str(state),
                     "--db", str(tmp_path / "index.db"), "--state-dir", str(state)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["allow_notes"] == [{"path": str(state), "reason": "excluded"}]


def test_watch_setup_carries_the_rule_flags(tmp_path, monkeypatch):
    args = cli.build_parser().parse_args([
        "watch", "--setup", "--include", "system", "--include-system",
        "--allow", str(tmp_path / "a"), "--deny", str(tmp_path / "b"), str(tmp_path),
    ])
    assert cli._watch_rule_args(args) == [
        "--include", "system", "--include-system",
        "--allow", str(tmp_path / "a"), "--deny", str(tmp_path / "b"),
    ]
    from evsearch import windows_platform

    plan = windows_platform.build_setup_plan(
        task_xml_path=tmp_path / "task.xml", watch_paths=[tmp_path], db_path=tmp_path / "i.db",
        rule_args=cli._watch_rule_args(args),
    )
    assert "--allow" in plan["task_xml"] and "--include-system" in plan["task_xml"]
    assert plan["task_xml"].index("--deny") < plan["task_xml"].index(" -- ")


def test_dtype_flag_sets_the_engine_precision(monkeypatch):
    monkeypatch.delenv("EVSEARCH_DTYPE", raising=False)
    parser = cli.build_parser()
    assert parser.parse_args(["search", "x", "--dtype", "fp32"]).dtype == "fp32"
    assert parser.parse_args(["watch"]).dtype is None
    with pytest.raises(SystemExit):
        parser.parse_args(["search", "x", "--dtype", "fp16"])
    args = parser.parse_args(["search", "x", "--dtype", "fp32"])
    monkeypatch.setattr(cli, "build_parser", lambda: type("P", (), {"parse_args": lambda self, argv: args})())
    monkeypatch.setattr(args, "func", lambda a: 0, raising=False)
    assert cli.main(["search", "x", "--dtype", "fp32"]) == 0
    assert cli.os.environ["EVSEARCH_DTYPE"] == "fp32"
