"""Verify the native Watch cursor on temporary roots without weights."""

import json
import subprocess
import sys

import pytest

from evsearch._watch_dir import ChangedDirectory, read_page
from evsearch._watch_reconcile import directory_stamp

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="native directory backend")


def test_wide_directory_resume_in_a_new_process(tmp_path):
    root = tmp_path / "wide"
    root.mkdir()
    expected = {f"file-{i:05d}-caf\N{LATIN SMALL LETTER E WITH ACUTE}.md" for i in range(900)}
    for name in expected:
        (root / name).touch()
    stamp = directory_stamp(root.lstat())
    page = read_page(root, stamp, 0, None)
    assert 0 < len(page.names) < len(expected) and not page.eof
    code = '''
import json, sys
from pathlib import Path
from evsearch._watch_dir import read_page
root, stamp, anchor = json.loads(sys.argv[1])
names = []
for _ in range(10_000):
    page = read_page(Path(root), stamp, anchor[1], anchor)
    names.extend(page.names)
    anchor = page.proof
    if page.eof:
        break
else:
    raise AssertionError("no EOF")
print(json.dumps(names))
'''
    result = subprocess.run(
        [sys.executable, "-c", code, json.dumps([str(root), stamp, page.proof])],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    seen = page.names + json.loads(result.stdout)
    assert len(seen) == len(expected)
    # APFS can normalize Unicode names; compare them with independent scandir/iterdir results.
    assert set(seen) == {p.name for p in root.iterdir()}
    (root / "new.txt").touch()
    with pytest.raises(ChangedDirectory):
        read_page(root, stamp, page.next, page.proof)
