"""In-process Windows stand-in for the native macOS helper (EvsearchHelper.app).

The PDF, OCR and HTML work is shared with Linux in :mod:`evsearch.portable_helper`.
Windows adds:

* OCR: Windows' built-in ``Windows.Media.Ocr`` through the ``winrt`` packages
  when installed, then RapidOCR, then a ``tesseract`` on PATH. With none, OCR
  returns an empty string so files are indexed without OCR text.
* HTML: Microsoft Edge (always present on Windows 10/11), else Chrome.
* Telemetry: :mod:`evsearch.windows_platform`.

Nothing is imported or launched until the client is used.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import portable_helper
from .macos_helper import SystemTelemetry
from .portable_helper import (  # noqa: F401 - re-exported for existing callers
    InProcessHelperClient,
    OcrChain,
    browser_command,
    rapidocr_engine,
    tesseract_engine,
)


def _program_files() -> list[Path]:
    keys = ("ProgramFiles(x86)", "ProgramFiles", "ProgramW6432", "LOCALAPPDATA")
    return [Path(value) for key in keys if (value := os.environ.get(key))]


def find_browser() -> Path | None:
    """Locate Microsoft Edge (always present on Windows 10/11), else Chrome."""
    candidates = []
    for base in _program_files():
        candidates.append(base / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        candidates.append(base / "Google" / "Chrome" / "Application" / "chrome.exe")
    return portable_helper.find_browser(candidates, ("msedge", "chrome", "chromium", "google-chrome"))


def winrt_engine() -> Callable[[Path, str], str]:
    import asyncio

    from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore[import-not-found]
    from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]
    from winrt.windows.storage import FileAccessMode, StorageFile  # type: ignore[import-not-found]

    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("no Windows OCR language installed")

    async def recognize(path: Path) -> str:
        file = await StorageFile.get_file_from_path_async(str(path))
        stream = await file.open_async(FileAccessMode.READ)
        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        result = await engine.recognize_async(bitmap)
        return "\n".join(line.text for line in result.lines)

    return lambda path, level: asyncio.run(recognize(path))


class WindowsOcr(OcrChain):
    """Windows.Media.Ocr, then RapidOCR, then tesseract."""

    def __init__(self) -> None:
        super().__init__((
            ("windows.media.ocr", winrt_engine),
            ("rapidocr", rapidocr_engine),
            ("tesseract", tesseract_engine),
        ))


class WindowsHelperClient(InProcessHelperClient):
    """Drop-in for ``HelperClient`` on Windows; work runs in this process."""

    platform_name = "Windows"
    browser_hint = "Microsoft Edge or Chrome"

    def _default_ocr(self) -> Callable[[Path, str], str]:
        return WindowsOcr()

    def _default_telemetry(self) -> SystemTelemetry:
        from .windows_platform import system_telemetry

        return system_telemetry()

    def _find_browser(self) -> Path | None:
        return find_browser()

    def _popen_flags(self) -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

    def __enter__(self) -> WindowsHelperClient:
        super().__enter__()
        return self


def default_helper_client() -> Any:
    """The platform's native helper client (not yet entered)."""
    if sys.platform == "win32":
        return WindowsHelperClient()
    if sys.platform.startswith("linux"):
        from .linux_helper import LinuxHelperClient

        return LinuxHelperClient()
    from .macos_helper import HelperClient

    return HelperClient()
