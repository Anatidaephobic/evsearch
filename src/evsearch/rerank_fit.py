"""Is the reranker worth turning on here? One verdict, in words the launcher shows as they are.

Setup and Settings show what :func:`judge` says: whether this computer's graphics card can run the
reranker, about how long it adds to a search, and whether there is memory for it at the moment.

How long comes from one of two places. Before the model is downloaded it is worked out from the
speed check (``evsearch tune``), which times the embedding model on the same card, and is called an
estimate. Once the reranker has run here, its own times take over. They are kept per card and
runtime in ``rerank-speed.json``, next to the switch.
"""

from __future__ import annotations

import json
import re
import statistics
import threading
from pathlib import Path
from typing import Any, Optional

# Search shows its first order at once and the reranked one this much later. Up to 3 seconds
# people are still reading the list; an RTX 2060 SUPER takes 1.3 to 1.8. After 10 seconds most
# have opened something, and the launcher leaves a list alone once it's in use.
RECOMMENDED_SECONDS = 3.0
TOO_SLOW_SECONDS = 10.0

# (texts a second in the speed check, seconds a reranked search took) on an RTX 2060 SUPER.
_MEASURED = {"llama": (17.0, 1.5), "torch": (23.7, 0.9)}
# Slower computers fall behind further at reranking than at embedding: on a 4-core processor, 1.43
# texts a second went with 34 s. The curve through that and the card above has this power.
_POWER = 1.26

# What search's own model takes on the card. With the reranker's 1.5 GB that is the 3 GB measured
# with both loaded.
SEARCH_MIB = 1572
# What the desktop keeps for itself, so a card needs this much more than the models.
_DESKTOP_MIB = 300

_KEEP = 9  # searches remembered for the median
_ENOUGH = 3  # searches that outweigh the timing made right after the download


def friendly_name(name: str) -> str:
    """ "Intel(R) UHD Graphics 630 (CFL GT2)" as "Intel UHD Graphics 630"."""
    name = re.sub(r"\((?:R|TM|C)\)", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s*\([^()]*\)\s*$", "", name)
    return " ".join(name.split())


def estimate(choice: Optional[dict[str, Any]], backend: str, card_name: str) -> Optional[float]:
    """Seconds a reranked search would take on this card, going by the speed check's text speed.

    None when that check didn't run on this card with this runtime.
    """
    choice = choice or {}
    timed = choice.get(backend) or {}
    if backend == "llama":
        if timed.get("flavor") == "cpu" or timed.get("device") != card_name:
            return None
    elif card_name not in [d.get("name") for d in (choice.get("fingerprint") or {}).get("devices") or []]:
        return None
    speed = (timed.get("speeds") or {}).get("text")
    if not isinstance(speed, (int, float)) or speed <= 0:
        return None
    at_speed, seconds = _MEASURED[backend]
    return seconds * (at_speed / speed) ** _POWER


class Timings:
    """How long reranking really took here, per runtime and card."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def seconds(self, key: str) -> Optional[float]:
        row = self._read().get(key)
        if not isinstance(row, dict):
            return None
        number = lambda v: isinstance(v, (int, float)) and v > 0  # noqa: E731
        searches = [v for v in row.get("searches") or [] if number(v)]
        if len(searches) >= _ENOUGH or (searches and not number(row.get("first"))):
            return float(statistics.median(searches))
        return float(row["first"]) if number(row.get("first")) else None

    def add(self, key: str, seconds: float, *, search: bool) -> None:
        """Remember one timing: a real search's, or the one made after the download."""
        with self._lock:
            data = self._read()
            row = data.get(key) if isinstance(data.get(key), dict) else {}
            if search:
                row["searches"] = [*(row.get("searches") or []), round(seconds, 3)][-_KEEP:]
            else:
                row["first"] = round(seconds, 3)
            data[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".tmp")
            partial.write_text(json.dumps(data), encoding="utf-8")
            partial.replace(self.path)


def _fit(verdict: str, title: str, detail: str, **facts: Any) -> dict[str, Any]:
    return {"verdict": verdict, "title": title, "detail": detail, "card": None, "seconds": None,
            "estimated": False, **facts}


def cannot(reason: str) -> dict[str, Any]:
    return _fit("no", "Can't run here", reason)


def checking() -> dict[str, Any]:
    return _fit("checking", "Timing your computer…",
                "You'll see here how fast it would be. You can also turn it on later, in Settings.")


def too_small(card: Any, needed_mib: int) -> Optional[str]:
    """Why this card can never hold the reranker beside search's own model, or None."""
    if card.total_mib is None or card.total_mib >= needed_mib + _DESKTOP_MIB:
        return None
    return (f"Your {friendly_name(card.description)} has {_gb(card.total_mib)} GB of memory. "
            f"Search and the reranker need about {_gb(needed_mib)} GB together.")


def judge(card: Optional[Any], seconds: Optional[float], *, estimated: bool,
          needed_mib: Optional[int] = None) -> dict[str, Any]:
    """The verdict for a computer that can run the reranker.

    ``needed_mib`` is the free memory it still has to find; None once it's loaded.
    """
    if card is None:
        return _fit("unknown", "Not checked yet",
                    "It needs a graphics card. evsearch looks for one before it downloads the model.")
    name = friendly_name(card.description)
    facts = {"card": name, "seconds": None if seconds is None else round(seconds, 2), "estimated": estimated}
    if needed_mib is not None and card.free_mib is not None and card.free_mib < needed_mib:
        then = f" Results then reorder in {_time(seconds, estimated)}." if seconds is not None else ""
        return _fit("short", "Short on memory right now",
                    f"Needs about {_gb(needed_mib)} GB free on your {name}, which has {_gb(card.free_mib)} GB. "
                    f"Closing a game or another app can help.{then}", **facts)
    if seconds is None:
        slow = " Built-in graphics tend to be slow at this." if card.integrated else ""
        return _fit("unknown", "Not timed yet", f"Your {name} can run it, but how fast isn't known yet.{slow}", **facts)
    # Say "later": nobody waits this long for their results, only for the better order.
    said = (f"Results show at once and reorder {_time(seconds, estimated)} later on your {name} "
            f"({'estimated' if estimated else 'timed here'}).")
    if seconds <= RECOMMENDED_SECONDS:
        return _fit("recommended", "Recommended", said, **facts)
    if seconds <= TOO_SLOW_SECONDS:
        return _fit("slow", "Works, but slow", said, **facts)
    return _fit("too_slow", "Too slow to help", said, **facts)


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f}".removesuffix(".0")


def _time(seconds: float, estimated: bool) -> str:
    if seconds < 0.95:
        return "under a second"
    if seconds >= 55:
        return "about a minute" if seconds < 75 else "over a minute"
    if seconds >= 9.75:
        return f"about {seconds:.0f} seconds"
    # An estimate isn't worth more than half seconds.
    value = f"{round(seconds * 2) / 2 if estimated else seconds:.1f}".removesuffix(".0")
    return f"about {value} second{'' if value == '1' else 's'}"
