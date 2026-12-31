"""Add PyTorch to this install from the app, the way the install scripts do.

``uv pip install --torch-backend auto`` picks the build for this computer's graphics card and only
adds packages, so it can run while the server is up. It can't work in the compiled download (there
is no Python to install into) or for AMD cards on Windows, which need AMD's own build and another
Python version: ``install.ps1`` does that one.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from ._compiled import compiled_executable

# The same floors as the ``torch`` extra in pyproject.toml.
REQUIREMENTS = ("torch>=2.6", "torchvision>=0.21")


def find_uv() -> Optional[str]:
    """uv from PATH, else where its installer puts it (an app started from a menu has a short PATH)."""
    found = shutil.which("uv")
    if found:
        return found
    name = "uv.exe" if sys.platform == "win32" else "uv"
    home = Path.home()
    places = [home / ".local" / "bin", home / ".cargo" / "bin"]
    if local := os.environ.get("LOCALAPPDATA"):
        places.append(Path(local) / "Programs" / "uv")
    return next((str(p / name) for p in places if (p / name).is_file()), None)


def _amd(choice: Optional[dict[str, Any]]) -> bool:
    choice = choice or {}
    if (choice.get("offer") or {}).get("torch") == "rocm":
        return True
    device = str((choice.get("llama") or {}).get("device") or "").lower()
    return "radeon" in device or "amd" in device


def why_not(choice: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Why PyTorch can't be added from the app here, in words to show. None when it can."""
    if sys.platform == "darwin":
        return "On a Mac evsearch uses MLX."
    if compiled_executable():
        return "The ready-made download can't add PyTorch. The install script can."
    if sys.prefix == sys.base_prefix:
        return "Run the evsearch installer again to add it."
    if sys.platform == "win32" and _amd(choice):
        return "For an AMD card on Windows, run the evsearch installer again to add it."
    if find_uv() is None:
        return "Run the evsearch installer again to add it."
    return None


def commands(uv: str, python: str = sys.executable) -> list[list[str]]:
    """Install it, then make sure it imports."""
    return [
        [uv, "pip", "install", "--python", python, "--torch-backend", "auto", *REQUIREMENTS],
        [python, "-c", "import torch, torchvision"],
    ]
