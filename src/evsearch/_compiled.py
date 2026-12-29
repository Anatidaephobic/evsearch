"""The compiled app: one program that carries its own Python, with no `evsearch` script beside it."""

from __future__ import annotations

import sys
from typing import Optional


def compiled_executable() -> Optional[str]:
    """This program's path when it is the compiled engine, else None.

    Scheduled Watch runs must start this copy, not whichever `evsearch` is on PATH.
    """
    return sys.executable if getattr(sys, "frozen", False) else None
