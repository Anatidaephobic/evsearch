"""Windows port: platform-independent pieces, testable on any OS.

The Win32 calls themselves (LockFileEx, GetSystemTimes, GetSystemPowerStatus,
GetVolumeInformationW, Windows.Media.Ocr) only run on Windows; the tests marked
``windows_only`` exercise them there.
"""

from __future__ import annotations

import ntpath
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evsearch import _fsio, _watch_cpu, _watch_dir, engine_common, fs_guards, windows_platform

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
_NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


# --- backend choice -------------------------------------------------------------

def test_select_backend_env_override_and_errors() -> None:
    assert engine_common.select_backend("mlx") == "mlx"
    assert engine_common.select_backend("TORCH") == "torch"
    with pytest.raises(ValueError, match="EVSEARCH_BACKEND"):
        engine_common.select_backend("onnx")


def test_select_backend_prefers_torch_off_apple_silicon(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(engine_common.sys, "platform", "win32")
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path))  # no saved runtime choice
    monkeypatch.setattr(engine_common, "_available", lambda name: True)
    monkeypatch.setattr(engine_common, "_llama_supported", lambda: True)
    assert engine_common.select_backend("") == "torch"
    monkeypatch.setattr(engine_common, "_available", lambda name: name == "mlx")
    assert engine_common.select_backend("") == "llama"
    monkeypatch.setattr(engine_common, "_llama_supported", lambda: False)
    assert engine_common.select_backend("") == "mlx"
    monkeypatch.setattr(engine_common, "_available", lambda name: False)
    with pytest.raises(ImportError, match="PyTorch"):
        engine_common.select_backend("")


def test_select_backend_prefers_mlx_on_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_common.sys, "platform", "darwin")
    monkeypatch.setattr(engine_common.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(engine_common, "_available", lambda name: True)
    assert engine_common.select_backend("") == "mlx"


def test_engine_facade_is_the_selected_backend() -> None:
    from evsearch import engine

    assert engine.__name__ == f"evsearch.engine_{engine_common.BACKEND}"
    assert engine.EmbeddingEngine.BACKEND_NAME in ("Apple MLX", "PyTorch", "llama.cpp")


# --- CPU counters, power and idle -----------------------------------------------

def test_windows_ticks_from_filetimes_matches_mach_order() -> None:
    # 100 ns units; kernel time includes idle time on Windows.
    idle, kernel, user = 30 * 10_000_000, 50 * 10_000_000, 12 * 10_000_000
    assert _watch_cpu.windows_ticks_from_filetimes(idle, kernel, user) == (12_000, 20_000, 30_000, 0)
    huge = (1 << 40) * 10_000
    ticks = _watch_cpu.windows_ticks_from_filetimes(huge, huge, huge)
    assert all(0 <= t <= 0xFFFFFFFF for t in ticks)


def test_power_and_idle_helpers() -> None:
    assert windows_platform.power_from_status(0, 0) == (False, True)
    assert windows_platform.power_from_status(1, 1) == (True, False)
    assert windows_platform.power_from_status(255, 0) == (False, False)  # desktops often report unknown
    assert windows_platform.idle_seconds_from_ticks(5_000, 2_000) == 3.0
    assert windows_platform.idle_seconds_from_ticks(1_000, 0xFFFFFFFF - 999) == 2.0  # 49.7-day wrap


# --- Task Scheduler definition --------------------------------------------------

def test_task_xml_matches_launch_agent_policy() -> None:
    xml = windows_platform.render_task_xml(
        watch_args=[r"C:\venv\Scripts\evsearch.exe", "watch", "--db", r"C:\idx & co\v2.db", "--", r"C:\Users\me\Docs"],
    )
    root = ET.fromstring(xml.replace('encoding="UTF-16"', ""))
    starts = [e.text for e in root.findall(".//t:CalendarTrigger/t:StartBoundary", _NS)]
    assert [s[-8:] for s in starts] == ["02:00:00", "13:00:00"]
    settings = root.find("t:Settings", _NS)
    assert settings.find("t:DisallowStartIfOnBatteries", _NS).text == "true"
    assert settings.find("t:StopIfGoingOnBatteries", _NS).text == "true"
    assert settings.find("t:MultipleInstancesPolicy", _NS).text == "IgnoreNew"
    assert root.find(".//t:RunLevel", _NS).text == "LeastPrivilege"
    args = root.find(".//t:Exec/t:Arguments", _NS).text
    assert args.index("--max-minutes 10") < args.index(" -- ")
    assert '"C:\\idx & co\\v2.db"' in args


def test_task_xml_rejects_other_budgets_and_bad_times() -> None:
    with pytest.raises(ValueError, match="--max-minutes 10"):
        windows_platform.render_task_xml(watch_args=["evsearch", "watch", "--max-minutes", "60"])
    with pytest.raises(ValueError, match="HH:MM"):
        windows_platform.render_task_xml(watch_args=["evsearch", "watch"], times=["25:00"])


def test_setup_plan_never_registers_and_writes_utf16(tmp_path: Path) -> None:
    plan = windows_platform.build_setup_plan(
        task_xml_path=tmp_path / "task.xml", watch_paths=[tmp_path / "docs"], db_path=tmp_path / "v2.db",
    )
    assert any("schtasks /Create" in step for step in plan["instructions"])
    written = windows_platform.write_task_xml(plan)
    assert written.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    assert "<Task" in written.read_text(encoding="utf-16")
    catch_up = Path(plan["catch_up_task_xml_path"])
    assert catch_up.name == "task-catchup.xml" and "--catch-up" in catch_up.read_text(encoding="utf-16")
    assert any(plan["catch_up_task_name"] in step for step in plan["instructions"])


def test_catch_up_task_runs_hourly_on_ac_power_and_sets_its_own_budget() -> None:
    xml = windows_platform.render_task_xml(watch_args=["evsearch", "watch", "--db", "x.db", "--", "C:\\docs"],
                                           catch_up=True)
    assert "<Interval>PT1H</Interval>" in xml and "T00:05:00" in xml
    assert "<DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries>" in xml
    assert "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>" in xml
    assert "<ExecutionTimeLimit>PT8H</ExecutionTimeLimit>" in xml and "<WakeToRun>false</WakeToRun>" in xml
    assert "--catch-up --" in xml and "--max-minutes" not in xml
    with pytest.raises(ValueError, match="own time budget"):
        windows_platform.render_task_xml(watch_args=["evsearch", "watch", "--max-minutes", "10"], catch_up=True)


# --- system folders and cloud placeholders --------------------------------------

def test_windows_system_trees_from_environment() -> None:
    env = {
        "SystemRoot": r"C:\Windows",
        "ProgramFiles": r"C:\Program Files",
        "ProgramFiles(x86)": r"C:\Program Files (x86)",
        "ProgramData": r"C:\ProgramData",
        "SystemDrive": "C:",
    }
    trees = fs_guards.windows_system_trees(env)
    fold = lambda p: ntpath.normpath(p).casefold()  # noqa: E731
    assert fold(r"C:\Windows") in trees["system"]
    assert fold(r"C:\Program Files (x86)") in trees["apps"]
    assert fold(r"C:\Windows.old") in trees["private"]
    assert fold("C:\\") in trees["containers"]


def test_onedrive_placeholder_counts_as_dataless() -> None:
    online_only = SimpleNamespace(st_flags=0, st_file_attributes=0x400000)  # RECALL_ON_DATA_ACCESS
    pinned = SimpleNamespace(st_flags=0, st_file_attributes=0x20)  # ARCHIVE
    assert fs_guards._stat_is_dataless(online_only)
    assert not fs_guards._stat_is_dataless(pinned)


@pytest.mark.parametrize("name", ["$Recycle.Bin", "System Volume Information", "$WINDOWS.~BT"])
def test_windows_private_folder_names_are_skipped(name: str) -> None:
    assert name.lower() in fs_guards._WINDOWS_PRIVATE_NAMES


# --- directory paging by ordinal ------------------------------------------------

def _dir_with(tmp_path: Path, n: int) -> Path:
    d = tmp_path / "many"
    d.mkdir()
    for i in range(n):
        (d / f"f{i:03d}.txt").write_text("x")
    return d


def test_ordinal_paging_resumes_and_detects_changes(tmp_path: Path) -> None:
    d = _dir_with(tmp_path, 25)
    stamp = _watch_dir.directory_stamp(_fsio.lstat(d))
    read = lambda start, proof: _watch_dir.read_ordinal_page(  # noqa: E731
        d, stamp, start, proof, check_volume=lambda p: None, max_names=10,
    )
    first = read(0, None)
    second = read(first.next, first.proof)
    third = read(second.next, second.proof)
    assert (len(first.names), len(second.names), len(third.names)) == (10, 10, 5)
    assert third.eof and not second.eof
    assert sorted(first.names + second.names + third.names) == sorted(os.listdir(d))
    assert read(first.start, first.proof).names == first.names  # replaying the anchor is allowed

    (d / "new.txt").write_text("y")
    with pytest.raises(_watch_dir.ChangedDirectory):
        _watch_dir.read_ordinal_page(d, stamp, first.next, first.proof, check_volume=lambda p: None, max_names=10)


def test_ordinal_paging_refuses_a_stale_anchor(tmp_path: Path) -> None:
    d = _dir_with(tmp_path, 12)
    stamp = _watch_dir.directory_stamp(_fsio.lstat(d))
    page = _watch_dir.read_ordinal_page(d, stamp, 0, None, check_volume=lambda p: None, max_names=5)
    forged = [page.start, page.next, page.eof, "0" * 32]
    with pytest.raises(_watch_dir.ChangedDirectory):
        _watch_dir.read_ordinal_page(d, stamp, page.next, forged, check_volume=lambda p: None, max_names=5)


# --- directory handles and locks --------------------------------------------------

def test_open_dir_refuses_links_and_files(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.txt").write_text("hello")
    with _fsio.opened_dir(real) as ref:
        fd = _fsio.open_at(ref, "a.txt")
        try:
            assert os.read(fd, 5) == b"hello"
        finally:
            os.close(fd)
        assert _fsio.stat_at(ref, "a.txt").st_size == 5
    with pytest.raises(OSError):
        _fsio.open_dir(real / "a.txt")
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need Developer Mode or admin on Windows")
    with pytest.raises(OSError):
        _fsio.open_dir(link)


def test_exclusive_lock_is_exclusive_across_handles(tmp_path: Path) -> None:
    path = tmp_path / "watch.lock"
    a = _fsio.open_lock_file(path, create=True)
    b = _fsio.open_lock_file(path, create=False)
    try:
        _fsio.lock_exclusive(a)
        with pytest.raises(BlockingIOError):
            _fsio.lock_exclusive(b)
        with pytest.raises(BlockingIOError):
            _fsio.lock_shared(b)
        _fsio.unlock(a)
        _fsio.lock_shared(b)
        _fsio.unlock(b)
    finally:
        os.close(a)
        os.close(b)


def test_user_tag_is_filename_safe() -> None:
    tag = _fsio.user_tag()
    assert tag and all(ch.isalnum() or ch in "-_." for ch in tag)


@windows_only
def test_windows_volume_check_accepts_the_system_drive() -> None:
    _watch_dir._windows_require_local_volume(Path(os.environ.get("SystemDrive", "C:") + "\\"))


@windows_only
def test_windows_cpu_ticks_and_telemetry_are_live() -> None:
    assert _watch_cpu._read_host_ticks() is not None
    t = windows_platform.system_telemetry()
    assert t.hid_idle_seconds is None or t.hid_idle_seconds >= 0
    assert isinstance(t.on_battery, bool) and t.num_cores >= 1


# --- Windows helper (PDF via pdfium, HTML via headless Edge) ----------------------

def test_browser_command_disables_network(tmp_path: Path) -> None:
    from evsearch import windows_helper

    cmd = windows_helper.browser_command(
        Path("msedge.exe"), tmp_path / "a.html", tmp_path / "a.png", tmp_path / "profile", height=900,
    )
    joined = " ".join(cmd)
    assert "--headless=new" in cmd
    assert "scriptEnabled=false" not in joined  # makes headless Edge skip the screenshot
    assert "MAP * ~NOTFOUND" in joined
    assert any(a.startswith("--user-data-dir=") for a in cmd)
    assert cmd[-1].startswith("file:")


def test_windows_helper_renders_pdf_pages(tmp_path: Path) -> None:
    pytest.importorskip("pypdfium2")
    from PIL import Image

    from evsearch.windows_helper import WindowsHelperClient

    pdf = tmp_path / "doc.pdf"
    pages = [Image.new("RGB", (612, 792), c) for c in ("white", "lightblue")]
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=72)
    with WindowsHelperClient(ocr=lambda path, level: "") as helper:
        assert helper.ping()
        assert helper.pdf_page_count(pdf) == 2
        out = helper.render_pdf_page(pdf, 2, tmp_path)
    assert out.is_file()
    with Image.open(out) as im:
        assert max(im.size) <= 2048


def test_probe_numpy_paths_match_reference() -> None:
    from evsearch.audio_probe import pool_audio_tower_stats

    x = np.random.default_rng(1).normal(size=(2, 40, 8)).astype(np.float32)
    invalid = np.zeros((2, 40), dtype=bool)
    invalid[1, 25:] = True  # trailing padding
    pooled, lengths = pool_audio_tower_stats(x, invalid)
    assert lengths == [40, 25]
    ref = np.r_[x[1, :25].mean(0), np.sqrt(x[1, :25].var(0) + 1e-6)]
    np.testing.assert_allclose(pooled[1], ref, atol=1e-5)


def test_documents_dir_defaults_to_home_documents_off_windows(monkeypatch, tmp_path):
    from evsearch import windows_platform

    monkeypatch.setattr(windows_platform.sys, "platform", "linux")
    monkeypatch.setattr(windows_platform.Path, "home", classmethod(lambda cls: tmp_path))
    assert windows_platform.documents_dir() == tmp_path / "Documents"
    plan = windows_platform.build_setup_plan(task_xml_path=tmp_path / "t.xml", db_path=tmp_path / "i.db")
    assert str(tmp_path / "Documents") in plan["watch_paths"] or str(tmp_path / "Documents") in str(plan)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows known folders")
def test_documents_dir_resolves_known_folder_on_windows():
    from evsearch import windows_platform

    assert windows_platform.documents_dir().is_absolute()


def test_with_times_replaces_only_the_directory_times(tmp_path: Path) -> None:
    info = os.lstat(tmp_path)
    fresh = _fsio._with_times(info, 1_700_000_000_123_456_789, 1_700_000_001_000_000_000)
    assert (fresh.st_mtime_ns, fresh.st_ctime_ns) == (1_700_000_000_123_456_789, 1_700_000_001_000_000_000)
    assert int(fresh.st_mtime) == fresh[8] == 1_700_000_000
    assert (fresh.st_mode, fresh.st_ino, fresh.st_dev, fresh.st_atime_ns) == (
        info.st_mode, info.st_ino, info.st_dev, info.st_atime_ns,
    )
    assert _fsio.lstat(tmp_path).st_ino == info.st_ino


@pytest.mark.skipif(sys.platform != "win32", reason="Windows directory handles")
def test_windows_directory_stamp_sees_a_new_entry(tmp_path: Path) -> None:
    from evsearch._watch_reconcile import directory_stamp

    d = tmp_path / "d"
    d.mkdir()
    (d / "a.txt").write_text("x")
    before = directory_stamp(_fsio.lstat(d))
    assert directory_stamp(_fsio.fstat_dir(_fsio.open_dir(d))) == before
    (d / "zzz-new.txt").write_text("y")
    after = directory_stamp(_fsio.lstat(d))
    assert after[:2] == before[:2] and after != before


def test_settled_times_wait_out_a_fresh_change(monkeypatch) -> None:
    # A directory changed this instant on NTFS: hand out its times only once a
    # second change could no longer share their clock tick.
    clock = {"now": 10_000_000_000}
    reads = []

    def handle_times(path):
        reads.append(clock["now"])
        return clock["now"] - 1_000_000, clock["now"] - 2_000_000

    monkeypatch.setattr(_fsio, "_handle_times_ns", handle_times)
    monkeypatch.setattr(_fsio.time, "time_ns", lambda: clock["now"])
    monkeypatch.setattr(_fsio.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + int(s * 1e9)))
    _fsio._settled_times_ns("dir")
    assert len(reads) == _fsio._RACY_TRIES + 1  # Each re-read saw yet another fresh change; it gives up.

    reads.clear()
    monkeypatch.setattr(_fsio, "_handle_times_ns", lambda path: (reads.append(1), (1_000, 2_000))[1])
    assert _fsio._settled_times_ns("dir") == (1_000, 2_000)
    assert len(reads) == 1  # Old times need no wait.


def test_hf_hub_cache_dir_follows_huggingface_precedence(monkeypatch, tmp_path: Path) -> None:
    from evsearch.engine_common import hf_hub_cache_dir

    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert hf_hub_cache_dir() == tmp_path / "home" / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert hf_hub_cache_dir() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert hf_hub_cache_dir() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert hf_hub_cache_dir() == tmp_path / "hub"


def test_contexts_match_windows_separators(monkeypatch, tmp_path: Path) -> None:
    from evsearch import store_v2

    monkeypatch.setattr(store_v2, "_PATH_SEPS", "/\\")
    with store_v2.StoreV2(tmp_path / "v2.db") as store:
        store.set_context("C:\\Users\\me\\notes\\", "Research notes")
        assert store.list_contexts() == [("C:\\Users\\me\\notes", "Research notes")]
        assert store.get_contexts_for_path("C:\\Users\\me\\notes\\sub\\a.md") == [
            ("C:\\Users\\me\\notes", "Research notes"),
        ]
        assert store.get_contexts_for_path("C:\\Users\\me\\notes-old\\a.md") == []


def test_contexts_ignore_case_and_slash_style_on_windows(monkeypatch, tmp_path: Path) -> None:
    from evsearch import store_v2

    monkeypatch.setattr(store_v2, "_PATH_SEPS", "/\\")
    with store_v2.StoreV2(tmp_path / "v2.db") as store:
        store.set_context("C:\\Users\\Admin\\Notes", "Research notes")
        expected = [("C:\\Users\\Admin\\Notes", "Research notes")]
        assert store.get_contexts_for_path("c:\\users\\admin\\notes\\a.md") == expected
        assert store.get_contexts_for_path("C:/USERS/admin/notes") == expected
        assert store.get_contexts_for_path("c:\\users\\admin\\notes-old\\a.md") == []
        # The same folder typed another way updates the one row instead of adding a second.
        store.set_context("c:/users/admin/notes", "Updated")
        assert store.list_contexts() == [("C:\\Users\\Admin\\Notes", "Updated")]
        assert store.delete_context("C:\\USERS\\ADMIN\\NOTES")
        assert store.list_contexts() == []


def test_contexts_stay_case_sensitive_on_posix(tmp_path: Path) -> None:
    from evsearch import store_v2

    if "\\" in store_v2._PATH_SEPS:
        pytest.skip("Windows compares folder names without case")
    with store_v2.StoreV2(tmp_path / "v2.db") as store:
        store.set_context("/data/Notes", "Notes")
        assert store.get_contexts_for_path("/data/notes/a.md") == []
        assert store.get_contexts_for_path("/data/Notes/a.md") == [("/data/Notes", "Notes")]


@pytest.mark.symlink_fallback
def test_cached_snapshot_needs_weights_and_size_follows_links(monkeypatch, tmp_path: Path) -> None:
    from evsearch.engine_common import cached_model_snapshot, snapshot_size_bytes

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    repo = tmp_path / "hub" / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc\n", encoding="utf-8")
    snap = repo / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert cached_model_snapshot("org/model") is None  # Config alone is not a downloaded model.

    blobs = repo / "blobs"
    blobs.mkdir()
    (blobs / "weights").write_bytes(b"x" * 4096)
    try:
        (snap / "model.safetensors").symlink_to(blobs / "weights")
    except OSError:  # Windows without symlink rights stores the file in the snapshot.
        (snap / "model.safetensors").write_bytes(b"x" * 4096)
    assert cached_model_snapshot("org/model") == snap
    assert snapshot_size_bytes(snap) == 4096 + 2


def test_pinned_models_use_their_pinned_snapshot(monkeypatch, tmp_path: Path) -> None:
    from evsearch import engine_common

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setitem(engine_common.MODEL_REVISIONS, "org/pinned", "good")
    repo = tmp_path / "hub" / "models--org--pinned"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("newer\n", encoding="utf-8")  # The repo moved on upstream.
    for name in ("good", "newer"):
        snap = repo / "snapshots" / name
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        (snap / "model.safetensors").write_bytes(b"x")
    assert engine_common.cached_model_snapshot("org/pinned") == repo / "snapshots" / "good"
    assert engine_common.pinned_revision("org/other") is None
    real = {k: v for k, v in engine_common.MODEL_REVISIONS.items() if k != "org/pinned"}
    assert real and all(len(v) == 40 and int(v, 16) >= 0 for v in real.values())  # Full commit ids.



def test_stat_ids_wider_than_sqlite_integers_are_stored(tmp_path) -> None:
    """Windows reports 64-bit volume serials (and ReFS 128-bit file ids) above SQLite's range."""
    from evsearch.store_v2 import StoreV2, sqlite_int

    serial = 10974387285115203278  # seen on a GitHub Windows runner's C: drive
    assert sqlite_int(5) == 5 and sqlite_int(-1) == -1
    assert sqlite_int(serial) == serial - (1 << 64)
    assert sqlite_int((1 << 64) - 1) == -1
    wide = (1 << 100) + 7
    assert -(1 << 63) <= sqlite_int(wide) < (1 << 63) and sqlite_int(wide) == sqlite_int(wide)
    store = StoreV2(tmp_path / "index.db")
    try:
        folder = tmp_path / "docs"
        dir_id = store.upsert_directory(folder, "docs")
        store.upsert_file(dir_id=dir_id, path=folder / "a.md", dev=serial, ino=wide, mtime=1.0, size=1,
                          kind="text")
        record = store.get_file(folder / "a.md")
        assert (record.dev, record.ino) == (sqlite_int(serial), sqlite_int(wide))
        assert store.reconcile_move(serial, wide, folder / "b.md", dir_id) == record.id
    finally:
        store.close()
