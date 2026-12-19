"""Deterministic tests for the short CPU-headroom sample used by Watch."""

import pytest

from evsearch._watch_cpu import CpuBusySampler


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.process = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def process_time(self):
        return self.process

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _sampler(clock, ticks):
    readings = iter(ticks)
    return CpuBusySampler(
        read_ticks=lambda: next(readings), clock=clock.monotonic,
        process_clock=clock.process_time, sleep=clock.sleep,
    )


def test_measures_busy_fraction_and_caches_through_rapid_checks():
    clock = _Clock()
    cpu = _sampler(clock, [(10, 10, 10, 10), (25, 20, 80, 15), (70, 60, 85, 25)])
    assert cpu.sample(8) == pytest.approx(0.30)  # User + system + nice; not just user.
    assert cpu.sample(8) == pytest.approx(0.30)  # No new read or sleep on a rapid checkpoint.
    assert clock.sleeps == [0.5]
    clock.now += 3.0
    assert cpu.sample(8) == pytest.approx(0.95)
    assert clock.sleeps == [0.5]


def test_excludes_own_cpu_time_without_underflow():
    clock = _Clock()
    cpu = _sampler(clock, [(0, 0, 0, 0), (0, 0, 100, 0), (20, 10, 170, 0), (40, 20, 240, 0)])
    assert cpu.sample(8) == 0.0
    clock.now += 1.0
    clock.process += 0.8  # Watch used 10% of capacity (0.8 of 8 possible CPU seconds).
    assert cpu.sample(8) == pytest.approx(0.20)
    clock.now += 1.0
    clock.process += 3.0
    assert cpu.sample(8) == 0.0


def test_rebases_after_a_long_gap_or_core_count_change():
    clock = _Clock()
    cpu = _sampler(clock, [
        (0, 0, 0, 0), (20, 0, 80, 0),
        (900, 0, 100, 0), (925, 0, 175, 0),
        (2000, 0, 180, 0), (2030, 0, 250, 0),
    ])
    assert cpu.sample(8) == pytest.approx(0.20)
    clock.now += 6.0
    assert cpu.sample(8) == pytest.approx(0.25)
    assert cpu.sample(4) == pytest.approx(0.30)
    assert clock.sleeps == [0.5, 0.5, 0.5]


def test_counter_wrap_is_valid_but_missing_or_reset_counters_are_not():
    clock = _Clock()
    cpu = _sampler(clock, [
        (0xFFFF_FFFF, 0, 50, 0), (3, 0, 66, 0),
        (2, 0, 5, 0), None,
    ])
    assert cpu.sample(8) == pytest.approx(0.20)
    clock.now += 1.0
    assert cpu.sample(8) is None
    clock.now += 1.0
    assert cpu.sample(8) is None


def test_initial_sample_does_not_sleep_past_deadline():
    clock = _Clock()
    cpu = _sampler(clock, [(0, 0, 0, 0)])
    assert cpu.sample(8, deadline=0.125) is None
    assert clock.sleeps == [0.125]


def test_no_native_counter_means_no_cpu_sample_or_sleep():
    clock = _Clock()
    cpu = _sampler(clock, [None])
    assert cpu.sample(8) is None
    assert not clock.sleeps
