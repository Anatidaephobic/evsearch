"""Catch-up mode (Kata tjvc) and low process priority (Kata kndz). Nothing here changes the test process's
priority, keeps the computer awake or writes a real schedule: conftest replaces those with recorders."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from evsearch import catch_up, priority, watch_settings
from evsearch.catch_up import plan_catch_up, read_backlog
from evsearch.cli import main
from evsearch.store_v2 import StoreV2


# --- priority -------------------------------------------------------------------------------------------

def test_normal_priority_changes_nothing():
    result = priority.apply_priority("normal", lowerer=lambda: pytest.fail("lowered"))
    assert result == priority.PriorityResult("normal", False, "normal priority")


def test_low_priority_reports_how_or_why_not():
    assert priority.apply_priority("low", lowerer=lambda: "low priority (x)").lowered

    def refuse():
        raise PermissionError("not allowed")

    failed = priority.apply_priority("low", lowerer=refuse)
    assert not failed.lowered and "couldn't lower it" in failed.how
    with pytest.raises(ValueError):
        priority.apply_priority("high")


def test_linux_uses_nice_and_the_idle_class(monkeypatch):
    calls = []
    monkeypatch.setattr(priority.os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(priority.os, "setpriority", lambda *a: calls.append(("nice", a)), raising=False)
    monkeypatch.setattr(priority.os, "SCHED_IDLE", 5, raising=False)
    monkeypatch.setattr(priority.os, "sched_param", lambda n: n, raising=False)
    monkeypatch.setattr(priority.os, "sched_setscheduler", lambda *a: calls.append(("sched", a)), raising=False)
    assert priority._lower_linux() == "low priority (niceness 19, idle class)"
    assert calls == [("nice", (0, 0, 19)), ("sched", (0, 5, 0))]


def test_macos_uses_the_background_band(monkeypatch):
    calls = []
    monkeypatch.setattr(priority.os, "PRIO_DARWIN_PROCESS", 4, raising=False)
    monkeypatch.setattr(priority.os, "PRIO_DARWIN_BG", 0x1000, raising=False)
    monkeypatch.setattr(priority.os, "setpriority", lambda *a: calls.append(a), raising=False)
    assert priority._lower_macos() == "low priority (macOS background)"
    assert calls == [(4, 0, 0x1000)]


# --- the catch-up decision ---------------------------------------------------------------------------------

BACKLOG = {"backlog": True, "files_waiting": 500, "folders_waiting": 10, "still_finding_files": True}


@pytest.mark.parametrize("hour, runs", [(0, False), (1, True), (6, True), (7, False), (13, False)])
def test_overnight_runs_only_in_the_overnight_hours(hour, runs):
    plan = plan_catch_up("overnight", (1, 7), datetime(2026, 12, 14, hour, 5), BACKLOG, None)
    assert plan.run is runs
    if runs:
        assert plan.priority == "normal" and not plan.pause_when_busy and plan.keep_awake
        assert plan.max_minutes == (7 - hour) * 60 - 5  # Until the overnight hours end.


def test_overnight_hours_can_wrap_past_midnight():
    plan = plan_catch_up("overnight", (23, 6), datetime(2026, 12, 14, 23, 30), BACKLOG, None)
    assert plan.run and plan.max_minutes == 6.5 * 60
    assert not plan_catch_up("overnight", (23, 6), datetime(2026, 12, 14, 12, 0), BACKLOG, None).run


def test_idle_mode_waits_for_an_idle_computer():
    now = datetime(2026, 12, 14, 15, 0)
    assert plan_catch_up("idle", (1, 7), now, BACKLOG, 60.0).reason == "the computer is in use"
    assert plan_catch_up("idle", (1, 7), now, BACKLOG, None).reason == "can't tell whether the computer is in use"
    plan = plan_catch_up("idle", (1, 7), now, BACKLOG, 20 * 60.0)
    assert plan.run and plan.priority == "low" and plan.max_minutes == 55 and plan.keep_awake


def test_no_catch_up_without_a_backlog_or_when_off():
    night = datetime(2026, 12, 14, 2, 0)
    assert plan_catch_up("overnight", (1, 7), night, {"backlog": False}, None).reason == "the index is caught up"
    assert plan_catch_up("off", (1, 7), night, BACKLOG, None).reason == "catch-up is off"


def test_backlog_follows_the_first_pass_and_the_queue(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    db = tmp_path / "index.db"
    assert read_backlog(db, [root], "personal")["folders_not_started"] == [str(root)]
    with StoreV2(db) as store:
        store.ensure_compatible("m", 8)
        from evsearch._watch_state import WatchState

        WatchState(store).begin(str(root), "personal")
    first = read_backlog(db, [root], "personal")
    assert first["backlog"] and first["still_finding_files"] and first["folders_waiting"] == 1
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE watch_roots SET reviewed = 1, state = 'complete'")
        conn.execute("DELETE FROM watch_directories")
    assert read_backlog(db, [root], "personal") == {
        "backlog": False, "files_waiting": 0, "folders_waiting": 0, "still_finding_files": False,
        "folders_not_started": []}
    assert catch_up.estimate_minutes({"backlog": True, "files_waiting": 300, "still_finding_files": False}, 20) == 15
    assert catch_up.estimate_minutes(first, 20) is None


# --- settings and the CLI ----------------------------------------------------------------------------------

def test_saved_settings_take_priority_and_catch_up(tmp_path):
    folder = str(tmp_path)  # A full path on every system ("/x" is not one on Windows).
    config = watch_settings.SavedWatchConfig.from_dict({"folders": [folder]})
    assert (config.priority, config.catch_up, config.overnight_hours) == ("low", "overnight", (1, 7))
    chosen = watch_settings.SavedWatchConfig.from_dict(
        {"folders": [folder], "priority": "normal", "catch_up": "idle", "overnight_hours": [22, 6]})
    assert chosen.to_dict()["overnight_hours"] == [22, 6] and chosen.to_dict()["catch_up"] == "idle"
    for bad in ({"priority": "high"}, {"catch_up": "always"}, {"overnight_hours": [3, 3]},
                {"overnight_hours": [1, 24]}, {"overnight_hours": "1-7"}):
        with pytest.raises(ValueError):
            watch_settings.SavedWatchConfig.from_dict({"folders": [folder], **bad})


def _save(tmp_path: Path, **extra) -> tuple[Path, Path]:
    folder = tmp_path / "docs"
    folder.mkdir(exist_ok=True)
    config = tmp_path / "watch.json"
    config.write_text(json.dumps({"folders": [str(folder)], **extra}))
    return folder, config


def test_catch_up_run_ends_at_once_outside_the_hours(tmp_path, monkeypatch, capsys,
                                                    _no_real_priority_or_keep_awake):
    _, config = _save(tmp_path)
    monkeypatch.setattr(catch_up, "local_now", lambda: datetime(2026, 12, 14, 15, 0))
    db = tmp_path / "index.db"
    assert main(["watch", "--catch-up", "--json", "--config", str(config), "--db", str(db),
                 "--state-dir", str(tmp_path / "s")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ran"] is False and out["reason"].startswith("outside the overnight hours")
    assert not db.exists() and not watch_settings.report_path(db).exists()
    assert _no_real_priority_or_keep_awake == {"lowered": 0, "keep_awake": 0}


def test_overnight_catch_up_runs_at_normal_priority_and_keeps_the_computer_awake(
        tmp_path, monkeypatch, capsys, _no_real_priority_or_keep_awake):
    _, config = _save(tmp_path)
    monkeypatch.setattr(catch_up, "local_now", lambda: datetime(2026, 12, 14, 5, 30))
    seen = {}

    def fake_slice(cfg, **_kw):
        from evsearch.watch_v2 import WatchStats

        seen.update(max_minutes=cfg.max_minutes, pause=cfg.pause_when_busy, priority=cfg.priority)
        return WatchStats(priority=cfg.priority)

    monkeypatch.setattr("evsearch.watch_v2.run_watch_slice", fake_slice)
    db = tmp_path / "index.db"
    assert main(["watch", "--catch-up", "--json", "--config", str(config), "--db", str(db),
                 "--state-dir", str(tmp_path / "s")]) == 0
    assert seen == {"max_minutes": 90.0, "pause": False, "priority": "normal priority"}
    assert _no_real_priority_or_keep_awake == {"lowered": 0, "keep_awake": 1}
    report = watch_settings.read_report(db)
    assert report["trigger"] == "catch_up" and report["catch_up"] == "catching up overnight"


def test_a_regular_run_lowers_its_priority_and_stops_pausing_for_busy_cpu(
        tmp_path, monkeypatch, _no_real_priority_or_keep_awake):
    _, config = _save(tmp_path)
    seen = []

    def fake_slice(cfg, **_kw):
        from evsearch.watch_v2 import WatchStats

        seen.append((cfg.pause_when_busy, cfg.priority))
        return WatchStats()

    monkeypatch.setattr("evsearch.watch_v2.run_watch_slice", fake_slice)
    args = ["watch", "--json", "--config", str(config), "--db", str(tmp_path / "i.db"), "--state-dir", str(tmp_path / "s")]
    assert main(args) == 0
    assert main([*args, "--priority", "normal"]) == 0
    assert seen == [(False, "low priority (test)"), (True, "normal priority")]
    assert _no_real_priority_or_keep_awake["lowered"] == 1
    _, config = _save(tmp_path, priority="normal")
    assert main(args) == 0 and seen[-1] == (True, "normal priority")
