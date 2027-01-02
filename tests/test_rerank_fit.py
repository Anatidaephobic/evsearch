"""Whether the reranker is worth it on a computer: the verdict, the estimate and the real timings."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import pytest

from evsearch import llama_rerank, rerank_fit, runtime_pick, search_rerank
from evsearch import llama_runtime as lr
from evsearch.reranker import Reranker, RerankNoRoom, RerankUnsupported

RTX = "NVIDIA GeForce RTX 2060 SUPER"
UHD = "Intel(R) UHD Graphics 630 (CFL GT2)"


def _card(name=RTX, total=8192, free=7000, integrated=False):
    return lr.Device("Vulkan0", name, total, free, integrated)


def _choice(device=RTX, text=17.0, flavor="vulkan", torch=None):
    return {"version": runtime_pick.CHOICE_VERSION, "runtime": "llama",
            "fingerprint": {"devices": [{"name": device}]},
            "llama": {"flavor": flavor, "device": device, "speeds": {"text": text}},
            "torch": None if torch is None else {"speeds": {"text": torch}}}


@pytest.fixture
def computer(monkeypatch, tmp_path):
    """A computer whose card, speed check and download state a test can set."""
    state = {"card": _card(), "choice": _choice(), "here": False, "llama": True}
    monkeypatch.setattr(lr, "find_server", lambda flavor: Path("llama-server") if state["llama"] else None)
    monkeypatch.setattr(llama_rerank, "card", lambda: state["card"])
    monkeypatch.setattr(llama_rerank, "flavor", lambda: (state["choice"] or {}).get("llama", {}).get("flavor", "vulkan"))
    monkeypatch.setattr(runtime_pick, "load_choice", lambda: state["choice"])
    monkeypatch.setattr(runtime_pick, "load_pick", lambda: None)
    monkeypatch.setattr(search_rerank, "_own_embedding_model", lambda: False)
    monkeypatch.setattr(search_rerank, "_CARD_SECONDS", -1.0)
    monkeypatch.delenv("EVSEARCH_RERANK_DEVICE", raising=False)
    monkeypatch.delenv("EVSEARCH_DEVICE", raising=False)
    monkeypatch.delenv("EVSEARCH_RERANK_MODEL", raising=False)
    monkeypatch.setattr(Reranker, "is_downloaded", lambda self: state["here"])
    state["reranker"] = search_rerank.SearchReranker(Reranker(backend="llama"))
    return state


def _fit(state, engine=None):
    return state["reranker"].status(engine)["fit"]


def test_a_fast_card_is_recommended_with_an_estimate(computer):
    status = computer["reranker"].status()
    assert status["supported"] and status["reason"] is None
    fit = status["fit"]
    assert (fit["verdict"], fit["card"], fit["estimated"]) == ("recommended", RTX, True)
    assert fit["detail"] == f"Results show at once and reorder about 1.5 seconds later on your {RTX} (estimated)."


@pytest.mark.parametrize("speed, verdict", [(5.1, "slow"), (2.0, "too_slow")])
def test_slow_cards_are_told_apart(computer, speed, verdict):
    computer["card"] = _card(UHD, total=16000, free=12000, integrated=True)
    computer["choice"] = _choice(UHD, text=speed)
    fit = _fit(computer)
    assert fit["verdict"] == verdict and "Intel UHD Graphics 630" in fit["detail"]


def test_the_estimate_passes_through_both_measured_computers():
    assert rerank_fit.estimate(_choice(text=17.0), "llama", RTX) == pytest.approx(1.5)
    assert rerank_fit.estimate(_choice(text=1.43), "llama", RTX) == pytest.approx(34, abs=1)


def test_a_card_that_was_not_timed_gets_no_speed(computer):
    computer["choice"] = _choice("Some other card")  # The card was changed since.
    fit = _fit(computer)
    assert fit["verdict"] == "unknown" and fit["seconds"] is None and RTX in fit["detail"]
    computer["card"] = _card(UHD, integrated=True)
    assert "Built-in graphics" in _fit(computer)["detail"]


def test_says_so_while_the_speed_check_runs(computer):
    computer["reranker"].checking = lambda: True
    computer["llama"], computer["card"], computer["choice"] = False, None, None  # Not downloaded yet.
    assert _fit(computer)["verdict"] == "checking"
    # The check fills the card, which isn't a shortage worth a word.
    computer.update(llama=True, card=_card(free=200), choice=_choice())
    assert _fit(computer)["verdict"] == "recommended"


def test_the_answer_follows_the_card_found_later(computer):
    computer["llama"], computer["card"], computer["choice"] = False, None, None
    assert _fit(computer)["verdict"] == "unknown"  # Before llama.cpp is here there's no telling.
    computer["llama"] = True
    status = computer["reranker"].status()
    assert not status["supported"] and "graphics card" in status["reason"]
    assert status["fit"]["verdict"] == "no" and status["fit"]["detail"] == status["reason"]


def test_memory_short_for_now_differs_from_a_small_card(computer):
    computer["card"] = _card(free=614)
    status = computer["reranker"].status()
    assert status["supported"] and status["fit"]["verdict"] == "short"
    assert "which has 0.6 GB" in status["fit"]["detail"] and "about 1.5 seconds" in status["fit"]["detail"]
    computer["card"] = _card("NVIDIA GeForce GT 1030", total=2048, free=1900)
    status = computer["reranker"].status()
    assert not status["supported"] and "has 2 GB of memory" in status["reason"]
    with pytest.raises(RerankUnsupported):
        computer["reranker"].set_enabled(True)


def test_search_models_already_on_the_card_need_no_more_room(computer, monkeypatch):
    computer["card"] = _card(free=2000)
    assert _fit(computer)["verdict"] == "short"
    computer["reranker"].search_loaded = lambda: True
    assert _fit(computer)["verdict"] == "recommended"
    computer["reranker"].search_loaded = lambda: False
    monkeypatch.setattr(search_rerank, "_own_embedding_model", lambda: True)
    assert _fit(computer)["verdict"] == "recommended"


def test_search_on_the_processor(computer):
    computer["choice"] = _choice("CPU", flavor="cpu")
    assert "short of memory during the speed check" in computer["reranker"].status()["reason"]
    assert "You picked the processor" in computer["reranker"].status("llama-cpu")["reason"]


def test_an_engine_picked_in_setup_gets_its_own_answer(computer):
    computer["choice"] = _choice(torch=23.7)
    status = computer["reranker"].status("torch")
    assert status["supported"] and status["download_gb"] == 1.2
    assert status["fit"]["verdict"] == "recommended" and status["fit"]["seconds"] == pytest.approx(0.9, abs=0.01)
    assert computer["reranker"].status("llama-gpu")["download_gb"] == 0.6
    computer["card"] = None
    assert not computer["reranker"].status("torch")["supported"]


def _when_timed(search):
    deadline = time.monotonic() + 10
    while search.timing and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not search.timing


def test_a_real_timing_takes_over_after_the_download(computer, monkeypatch):
    search = computer["reranker"]
    computer["here"] = True
    search_rerank.save_switch(True)
    asked, quiet = [], []

    def score(query, documents):
        asked.append(len(documents))
        if len(documents) == 20:
            assert quiet == ["in"]
            time.sleep(0.05)
        return [0.5] * len(documents)

    @contextlib.contextmanager
    def hold():
        quiet.append("in")
        yield
        quiet.append("out")

    monkeypatch.setattr(search.reranker, "score", score)
    search.time_when_ready(hold)
    _when_timed(search)
    assert asked == [2, 20] and quiet == ["in", "out"]  # Loading it isn't timed.
    fit = _fit(computer)
    assert not fit["estimated"] and fit["detail"] == (
        f"Results show at once and reorder under a second later on your {RTX} (timed here).")
    search.time_when_ready(hold)
    _when_timed(search)
    assert len(asked) == 2  # Once is enough.


def test_no_room_for_the_timing_is_not_an_error(computer, monkeypatch):
    search = computer["reranker"]
    computer["here"] = True
    search_rerank.save_switch(True)
    monkeypatch.setattr(search.reranker, "score", lambda *_: (_ for _ in ()).throw(RerankNoRoom("no room")))
    search.time_when_ready()
    _when_timed(search)
    status = search.status()
    assert status["error"] is None and status["fit"]["estimated"]
    computer["card"] = _card(free=300)
    assert _fit(computer)["verdict"] == "short"


def test_own_times_outweigh_the_first_one(tmp_path):
    timings = rerank_fit.Timings(tmp_path / "speed.json")
    assert timings.seconds("llama:card") is None
    timings.add("llama:card", 9.0, search=False)
    timings.add("llama:card", 1.0, search=True)
    timings.add("llama:card", 2.0, search=True)
    assert timings.seconds("llama:card") == 9.0
    timings.add("llama:card", 30.0, search=True)  # One search during a game.
    assert timings.seconds("llama:card") == 2.0 and timings.seconds("torch:card") is None
    for _ in range(20):
        timings.add("llama:card", 1.5, search=True)
    assert len(json.loads((tmp_path / "speed.json").read_text())["llama:card"]["searches"]) == 9
    (tmp_path / "speed.json").write_text("not json")
    assert timings.seconds("llama:card") is None


def test_a_card_that_has_run_it_is_not_too_small(computer):
    computer["card"] = _card(total=3072, free=3000)
    assert not computer["reranker"].status()["supported"]
    computer["reranker"]._timings().add(f"llama:{RTX}", 2.0, search=False)
    assert computer["reranker"].status()["supported"]


def test_the_download_looks_for_a_card_first(computer, monkeypatch):
    fetched = []
    monkeypatch.setattr(lr, "ensure_server", lambda *_, **__: Path("llama-server"))
    monkeypatch.setattr(llama_rerank, "graphics_memory_mib", lambda: None)
    monkeypatch.setattr(search_rerank.rerank_model, "download_rerank_model", lambda *a, **k: fetched.append(a))
    with pytest.raises(RerankUnsupported):
        search_rerank.download_rerank_model(computer["reranker"].reranker.model_id, backend="llama")
    assert not fetched
    monkeypatch.setattr(llama_rerank, "graphics_memory_mib", lambda: 6000)
    search_rerank.download_rerank_model(computer["reranker"].reranker.model_id, backend="llama")
    assert len(fetched) == 1


def test_times_in_words():
    assert [rerank_fit._time(s, True) for s in (0.4, 1.1, 1.3, 4.6, 12.4, 60, 90)] == [
        "under a second", "about 1 second", "about 1.5 seconds", "about 4.5 seconds", "about 12 seconds",
        "about a minute", "over a minute"]
    assert rerank_fit._time(1.34, False) == "about 1.3 seconds"


def test_built_in_graphics_are_told_apart_and_passed_over(monkeypatch):
    class Proc:
        returncode = 0
        stderr = ("0.00.1 D ggml_vulkan: 0 = Intel(R) UHD Graphics 630 (Intel Corporation) | uma: 1 | rebar: 0 | fp16: 1\n"
                  "0.00.2 D ggml_vulkan: 1 = NVIDIA GeForce RTX 2060 SUPER (NVIDIA) | uma: 0 | rebar: 0 | fp16: 1\n")
        stdout = ("Available devices:\n  Vulkan0: Intel(R) UHD Graphics 630 (16000 MiB, 15000 MiB free)\n"
                  "  Vulkan1: NVIDIA GeForce RTX 2060 SUPER (8192 MiB, 7000 MiB free)\n")

    monkeypatch.setattr(lr.subprocess, "run", lambda *a, **k: Proc())
    devices = lr.list_devices(Path("llama-server"))
    assert [d.integrated for d in devices] == [True, False]
    assert lr.main_card(devices).description == RTX
    assert lr.main_card(devices[:1]).integrated and lr.main_card([]) is None
