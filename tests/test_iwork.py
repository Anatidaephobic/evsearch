"""Weight-free iWork format, import and filesystem safety regressions."""

import os
import plistlib
import stat
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from evsearch import _iwork, chunking_v2, fs_guards

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Watch iWork support uses macOS")

_LEGACY = b'<?xml version="1.0"?><key:presentation xmlns:key="http://developer.apple.com/namespaces/keynote2"/>'
_IWA = b"\x00\x05\x00\x00\x03\x08\x01\x12\x00"
_PROPERTIES = plistlib.dumps({
    "fileFormatVersion": "1.5.0", "documentUUID": "12345678-1234-1234-1234-123456789012",
})


def _make_archive(path, *, legacy=False, extra=None):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        if legacy:
            archive.writestr("index.apxl", _LEGACY)
        else:
            archive.writestr("Index/Document.iwa", _IWA)
            archive.writestr("Metadata/Properties.plist", _PROPERTIES)
            if path.suffix.lower() == ".key":
                archive.writestr("Index/Slide1.iwa", _IWA)
        if extra is not None:
            archive.writestr(*extra)
    return path


def _matches(path):
    return _iwork.is_iwork_archive(path, info=path.lstat(), parent_info=path.parent.lstat())


@pytest.mark.parametrize("name,legacy", [("Slides.KEY", False), ("Legacy.key", True),
                                        ("Report.pages", False), ("Budget.numbers", False)])
def test_recognizes_only_guarded_iwork_archives(tmp_path, name, legacy):
    path = _make_archive(tmp_path / name, legacy=legacy)
    assert _matches(path)
    assert fs_guards.WatchEligibility(tmp_path).check(path, probe_iwork=True)[0] is None


@pytest.mark.parametrize("case", ["private", "random_zip", "fake_iwa", "fake_apxl", "non_keynote_iwa", "prefixed"])
def test_extension_does_not_admit_non_iwork_keys(tmp_path, case):
    path = tmp_path / "candidate.key"
    if case == "private":
        path.write_bytes(b"-----BEGIN PRIVATE KEY-----\nplaceholder, not a key\n-----END PRIVATE KEY-----\n")
    elif case == "random_zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("readme.txt", "ordinary ZIP")
    elif case == "fake_iwa":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Index/Document.iwa", b"not framed IWA")
            archive.writestr("Index/Slide1.iwa", _IWA)
            archive.writestr("Metadata/Properties.plist", _PROPERTIES)
    elif case == "fake_apxl":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("index.apxl", '<key:presentation xmlns:key="urn:not-apple"/>')
    elif case == "non_keynote_iwa":
        other = _make_archive(tmp_path / "other.pages")
        other.rename(path)
    else:
        _make_archive(path)
        path.write_bytes(b"arbitrary prefix\n" + path.read_bytes())
    assert not _matches(path)
    assert fs_guards.WatchEligibility(tmp_path).check(path, probe_iwork=True)[0] == "path_rule"


@pytest.mark.parametrize("member", ["../outside", "/absolute", "Index\\redirect", "Index/Document.iwa", "symlink"])
def test_unsafe_members_fail_closed(tmp_path, member):
    if member == "symlink":
        info = zipfile.ZipInfo("Index/redirect")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
    else:
        info = member
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate name:.*", category=UserWarning)
        path = _make_archive(tmp_path / "Slides.key", extra=(info, b"data"))
    assert not _matches(path)


def test_privacy_and_filesystem_guards_run_before_format_probe(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    root.mkdir()
    private = root / "marked"
    private.mkdir()
    (private / ".noindex").touch()
    generated = root / "gen" / "schemas"
    generated.mkdir(parents=True)
    package = root / "Package.key"
    package.mkdir()
    for path in (private / "Hidden.key", generated / "Generated.key", root / ".env.key", root / "Cloud.key"):
        _make_archive(path)
    alias = root / "Link.key"
    alias.symlink_to(private / "Hidden.key")
    original_dataless = fs_guards.is_dataless
    monkeypatch.setattr(fs_guards, "is_dataless", lambda path: Path(path).name == "Cloud.key" or original_dataless(path))

    def refuse(*_args, **_kwargs):
        pytest.fail("ineligible path must not reach ZIP signature probe")

    monkeypatch.setattr(_iwork, "is_iwork_archive", refuse)
    policy = fs_guards.WatchEligibility(root)
    assert {path: policy.check(path, probe_iwork=True)[0] for path in (
        private / "Hidden.key", generated / "Generated.key", root / ".env.key", root / "Cloud.key", alias, package,
    )} == {
        private / "Hidden.key": "noindex", generated / "Generated.key": "path_rule", root / ".env.key": "path_rule",
        root / "Cloud.key": "dataless", alias: "symlink", package: "package",
    }


def test_unreadable_archive_is_not_reported_as_a_privacy_exclusion(tmp_path, monkeypatch):
    source = _make_archive(tmp_path / "Slides.key")

    def unreadable(*_args, **_kwargs):
        raise PermissionError("synthetic metadata read failure")

    monkeypatch.setattr(_iwork, "is_iwork_archive", unreadable)
    assert fs_guards.WatchEligibility(tmp_path).check(source, probe_iwork=True)[0] == "unreadable"


def test_extract_does_not_launch_importer_for_non_document(tmp_path, monkeypatch):
    path = tmp_path / "private.key"
    path.write_bytes(b"-----BEGIN PRIVATE KEY-----\nplaceholder, not a key\n")

    def refuse(*_args, **_kwargs):
        pytest.fail("non-iWork input must never reach the importer")

    monkeypatch.setattr(subprocess, "run", refuse)
    with pytest.raises(ValueError):
        _iwork.extract_text(path)


def test_stale_metadata_cannot_authorize_a_replaced_archive(tmp_path):
    source = _make_archive(tmp_path / "Slides.key")
    old_info = source.lstat()
    replacement = _make_archive(tmp_path / "New.key")
    replacement.replace(source)
    assert not _iwork.is_iwork_archive(source, info=old_info)


def test_text_chunker_needs_verified_iwork_and_keeps_other_exclusions():
    text = "We're discussing material from the verified slides."
    options = {"model_id": "fixture", "dim": 32}
    assert not chunking_v2.chunk_text(text, "Slides.KEY", **options)
    result = chunking_v2.chunk_text(text, "Slides.KEY", verified_iwork=True, **options)
    assert result[0].formatted_text == f"title: Slides.KEY | text: {text}"
    assert not chunking_v2.chunk_text(text, "gen/schemas/Slides.KEY", verified_iwork=True, **options)
    assert not chunking_v2.chunk_text(text, ".env.key", verified_iwork=True, **options)


@pytest.mark.parametrize("wrong_type", [False, True])
def test_native_import_uses_private_verified_snapshot_and_only_iwork_text(tmp_path, monkeypatch, wrong_type):
    source = _make_archive(tmp_path / "Original.KEY", legacy=True)
    source_bytes = source.read_bytes()
    staged_files = []

    def fake_run(argv, **kwargs):
        assert list(argv[:3]) == ["/usr/bin/mdimport", "-t", "-o"]
        output, staged = map(Path, argv[3:])
        assert output.parent == staged.parent and staged.parent != source.parent
        assert not staged.parent.stat().st_mode & 0o077
        assert staged.suffix.lower() == ".key" and staged.read_bytes() == source_bytes
        assert kwargs["timeout"] == 3
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        output.write_bytes(plistlib.dumps({
            "kMDItemContentType": "public.plain-text" if wrong_type else "com.apple.iwork.keynote.sffkey",
            "kMDItemTextContent": "Visible presentation body",
            "kMDItemAuthors": ["Don't index unrelated attributes"],
        }))
        staged_files.extend((output, staged))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    if wrong_type:
        with pytest.raises(ValueError):
            _iwork.extract_text(source, timeout=3)
    else:
        assert _iwork.extract_text(source, timeout=3) == "Visible presentation body"
    assert len(staged_files) == 2 and all(not path.parent.exists() for path in staged_files)
    assert source.read_bytes() == source_bytes


def test_import_timeout_does_not_leave_a_copy(tmp_path, monkeypatch):
    source = _make_archive(tmp_path / "Slides.key")
    staged_files = []

    def fake_run(argv, **kwargs):
        staged_files.append(Path(argv[-1]))
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises((TimeoutError, subprocess.TimeoutExpired)):
        _iwork.extract_text(source, timeout=0.25)
    assert len(staged_files) == 1 and not staged_files[0].parent.exists()
