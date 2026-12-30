"""Build the engine as a program that needs no Python: ``dist/engine/evsearch[.exe]``.

Run it with the Python of an environment that has evsearch (not an editable install) and
PyInstaller. It builds the llama.cpp backend on Windows and Linux and MLX on Apple Silicon.
PyTorch is left out; the install scripts still offer it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def arguments(platform: str = sys.platform) -> list[str]:
    args = [
        "--noconfirm", "--clean", "--onedir", "--console", "--name", "evsearch",
        "--collect-data", "evsearch", "--collect-submodules", "evsearch",
        "--collect-submodules", "keyring", "--copy-metadata", "keyring",
        # Version numbers are read at run time, to know when an index needs redoing.
        "--copy-metadata", "evsearch", "--copy-metadata", "transformers",
        # Never PyTorch, even if the build environment has it: several gigabytes.
        "--exclude-module", "torch", "--exclude-module", "torchvision",
    ]
    if platform == "darwin":
        args += ["--collect-all", "mlx", "--collect-all", "mlx_vlm", "--copy-metadata", "mlx-vlm",
                 # mlx-vlm reads sound files with these, imported only once a file is opened.
                 "--collect-all", "mlx_audio", "--collect-all", "miniaudio", "--hidden-import", "_cffi_backend"]
    else:
        args += ["--collect-data", "rapidocr_onnxruntime"]
    if platform == "win32":
        args += ["--collect-all", "winrt"]
    return args


def main() -> int:
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", *arguments(),
         "--distpath", str(ROOT / "dist" / "pyinstaller"), "--workpath", str(ROOT / "build" / "pyinstaller"),
         "--specpath", str(ROOT / "build"), str(ROOT / "packaging" / "entry.py")],
        check=True, cwd=ROOT,
    )
    engine = ROOT / "dist" / "engine"
    shutil.rmtree(engine, ignore_errors=True)
    shutil.move(ROOT / "dist" / "pyinstaller" / "evsearch", engine)
    print(engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
