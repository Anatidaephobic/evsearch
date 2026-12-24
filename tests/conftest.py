"""Shared pytest setup."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


def pytest_configure(config) -> None:
    # Windows puts the system temp folder under %LOCALAPPDATA%, which Watch never
    # indexes (like ~/Library on macOS), so tests that index tmp_path would find
    # nothing. It also can't live elsewhere under C:\Users: tests that pass their
    # own home would see the real profile as another user's home. Use a folder at
    # the root of the system drive instead, or EVSEARCH_TEST_TMP if set.
    if sys.platform != "win32" or config.option.basetemp:
        return
    base = os.environ.get("EVSEARCH_TEST_TMP")
    if base:
        root = Path(base)
    else:
        from evsearch._fsio import user_tag

        root = Path((os.environ.get("SystemDrive") or "C:") + "\\") / "evsearch-pytest" / user_tag()
    # pytest empties basetemp at the start of each run, so use a folder only it owns.
    # It creates only the last folder itself, so make the ones above it first.
    root.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(root / "basetemp")



@pytest.fixture(autouse=True)
def _audio_tools_present(monkeypatch):
    """Watch tests fake the ffmpeg decoders, so they don't need ffmpeg installed (macOS and Windows CI
    don't have it). Tests of the missing-ffmpeg case patch this back."""
    from evsearch import watch_v2

    monkeypatch.setattr(watch_v2, "missing_audio_tools", lambda: [])


@pytest.fixture(autouse=True)
def _no_real_priority_or_keep_awake(monkeypatch):
    """CLI tests run `evsearch watch` in the test process. Never lower its priority (that can't be undone)
    or start caffeinate/systemd-inhibit; record what would have happened instead."""
    from contextlib import contextmanager

    from evsearch import catch_up, priority

    calls = {"lowered": 0, "keep_awake": 0}

    def fake_lowerer(_platform):
        def lower():
            calls["lowered"] += 1
            return "low priority (test)"
        return lower

    @contextmanager
    def fake_keep_awake(reason="test"):
        calls["keep_awake"] += 1
        yield "keeping the computer awake (test)"

    monkeypatch.setattr(priority, "_default_lowerer", fake_lowerer)
    monkeypatch.setattr(catch_up, "keep_awake", fake_keep_awake)
    return calls

@pytest.fixture(autouse=True)
def _search_reranking_off(monkeypatch, tmp_path_factory):
    """Search tests never load a real reranker, even where one is downloaded, and never touch your own switch."""
    from evsearch import search_rerank

    switch = tmp_path_factory.mktemp("rerank") / "rerank.json"
    switch.write_text('{"enabled": false}', encoding="utf-8")
    monkeypatch.setattr(search_rerank, "settings_path", lambda: switch)


_ERROR_PRIVILEGE_NOT_HELD = 1314


@pytest.fixture(autouse=True)
def _skip_without_symlink_rights(request, monkeypatch):
    """Windows lets a user make symlinks only with Developer Mode on or as admin. Without that, a test
    that needs a symlink is skipped instead of failing. Tests marked symlink_fallback handle it themselves."""
    if sys.platform != "win32" or request.node.get_closest_marker("symlink_fallback"):
        return
    real_symlink = os.symlink

    def symlink(src, dst, target_is_directory=False, *, dir_fd=None):
        try:
            real_symlink(src, dst, target_is_directory, dir_fd=dir_fd)
        except OSError as exc:
            if getattr(exc, "winerror", None) == _ERROR_PRIVILEGE_NOT_HELD and not _called_from_pytest():
                pytest.skip("symlinks need Developer Mode or admin on Windows")
            raise

    monkeypatch.setattr(os, "symlink", symlink)


def _called_from_pytest() -> bool:
    """pytest's tmp_path makes a "current" symlink and ignores failure; let it see the real error."""
    frame = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__") in ("pathlib", "pathlib._local", "pathlib._abc"):
        frame = frame.f_back
    return frame is not None and str(frame.f_globals.get("__name__", "")).startswith("_pytest")
