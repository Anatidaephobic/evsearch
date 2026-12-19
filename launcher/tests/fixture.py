"""Build what the launcher's live-server tests run against: a tiny random-weight model, a small
folder of files indexed with it, and saved Watch settings. Prints a JSON description on the last line.

Run with the repo's Python environment:  python launcher/tests/fixture.py OUT_DIR
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))

from _tiny_torch_model import build_tiny_checkpoint  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = build_tiny_checkpoint(out / "tiny-model")

    root = out / "files"
    for sub in ("notes", "pictures", "code"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "notes" / "sync-notes.md").write_text(
        "# Sync service\n\nThe client sends changes to the sync queue, a worker applies them to the store.\n" * 3,
        encoding="utf-8",
    )
    (root / "notes" / "groceries.txt").write_text("milk eggs bread coffee and the cat food\n", encoding="utf-8")
    (root / "notes" / "hola.txt").write_text("hola gracias el perro un gato\n", encoding="utf-8")
    (root / "code" / "queue.py").write_text(
        "def drain(queue):\n    \"\"\"Apply every change in the sync queue.\"\"\"\n    for change in queue:\n"
        "        change.apply()\n",
        encoding="utf-8",
    )

    from PIL import Image, ImageDraw

    whiteboard = Image.new("RGB", (320, 220), (245, 245, 240))
    draw = ImageDraw.Draw(whiteboard)
    for box, colour in (((20, 20, 120, 70), (40, 90, 200)), ((180, 20, 300, 70), (200, 50, 50)),
                        ((100, 140, 220, 200), (40, 150, 80))):
        draw.rectangle(box, outline=colour, width=4)
    draw.line((120, 45, 180, 45), fill=(30, 30, 30), width=3)
    draw.line((240, 70, 160, 140), fill=(30, 30, 30), width=3)
    whiteboard.save(root / "pictures" / "whiteboard.jpg")
    Image.new("RGB", (96, 64), (200, 40, 40)).save(root / "pictures" / "red.png")
    Image.new("RGB", (64, 96), (40, 40, 200)).save(root / "pictures" / "blue.jpg")

    db = out / "index_v2.db"
    env = {
        **os.environ,
        "EVSEARCH_BACKEND": "torch",
        "EVSEARCH_DEVICE": "cpu",
        "EVSEARCH_DTYPE": "fp32",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    subprocess.run(
        [sys.executable, "-m", "evsearch.cli", "index", "--deep", str(root), "--db", str(db),
         "--model", str(model), "--quiet"],
        check=True, env=env, stdout=sys.stderr,
    )

    config = out / "watch_config.json"
    config.write_text(json.dumps({
        "version": 1, "folders": [str(root)], "allow": [], "deny": [str(root / "notes" / "secret")],
        "include": [], "scope": "personal", "max_minutes": 1, "on_battery": True,
    }), encoding="utf-8")

    print(json.dumps({
        "model": str(model), "db": str(db), "root": str(root), "config": str(config),
        "state_dir": str(out / "watch_state"),
    }))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
