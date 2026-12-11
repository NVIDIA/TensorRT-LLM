# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pace_idle's park gate, replayed against its plain bookkeeping (CPU only).

A pace that follows a busy one and sees rings only counts them; the decay of
the average gap waits for the next quiet pace, the first whose gate reads it.
One seeded ring sequence through the tree's pace and through the plain
bookkeeping, where every pace folds its rings into the average at once, must
park or sleep alike at every pace.
"""

import contextlib
import random
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module

pytestmark = pytest.mark.cpu_only

_SLEEP = coordinator_module._PACE_IDLE_SECONDS
_PARK_GAP = coordinator_module._PARK_GAP_S
_GAP_CAP = coordinator_module._GAP_CAP_S
_QUIET = coordinator_module._QUIET_PARK_PACES
# Durations on a 2**-20 s grid: the fake clock then subtracts exactly, so the pace
# measures a park's length as the script gives it, as the plain bookkeeping takes it.
_TICK = 2.0**-20


def _ticks(seconds: float) -> float:
    return round(seconds / _TICK) * _TICK


class _Plain:
    """The gate's bookkeeping without the busy fast path."""

    def __init__(self) -> None:
        self.counted = 0
        self.quiet = _QUIET
        self.gap = 0.0

    def parks(self) -> bool:
        return bool(self.quiet) and (self.gap >= _PARK_GAP or self.quiet >= _QUIET)

    def count(self, rings: int, paced: float) -> None:
        if rings == self.counted:
            self.quiet += 1
            return
        spell = self.quiet * _SLEEP + paced
        if spell < _PARK_GAP / 2:
            self.gap *= 0.875
        else:
            self.gap += (min(spell / (rings - self.counted), _GAP_CAP) - self.gap) * 0.125
        self.counted = rings
        self.quiet = 0


def _sequence(seed: int = 7, paces: int = 20000) -> list:
    """Per pace: the rings that arrive during it, and how long a park would last.

    Spells alternate between scenario d's regimes: rings every pace (about
    1,000/s), every few paces (about 50/s, often a park), none for a while, and
    single rings after long parks.
    """
    rng = random.Random(seed)
    out = []
    while len(out) < paces:
        regime = rng.choice(["busy", "sparse", "quiet", "lone"])
        for _ in range(rng.randint(1, 200)):
            if regime == "busy":
                out.append((rng.choice([1, 1, 1, 2, 3, 0]), _ticks(0.001)))
            elif regime == "sparse":
                out.append((1 if rng.random() < 0.2 else 0, _ticks(rng.uniform(0.002, 0.03))))
            elif regime == "quiet":
                out.append((0, _ticks(rng.uniform(0.2, 1.0))))
            else:
                out.append((1, _ticks(rng.uniform(0.005, 0.05))))
    return out[:paces]


def test_the_busy_fast_path_parks_and_sleeps_as_the_plain_bookkeeping(monkeypatch):
    script = _sequence()
    state = {"rings": 0, "now": 0.0, "pace": 0, "parked": None}

    def arrive(seconds):
        rings, _ = script[state["pace"]]
        state["rings"] += rings
        state["now"] += _ticks(seconds)

    def sleep(seconds):
        state["parked"] = False
        arrive(seconds)

    def wait(since, timeout, owner):
        state["parked"] = True
        arrive(script[state["pace"]][1])
        return True

    monkeypatch.setattr(
        coordinator_module,
        "TRANSFER_PROGRESS",
        SimpleNamespace(rings=lambda: state["rings"], wait=wait),
    )
    monkeypatch.setattr(
        coordinator_module, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: state["now"])
    )
    c = object.__new__(coordinator_module.DisaggTransferCoordinator)
    c._progress_seen = c._progress_counted = 0
    c._progress_quiet_paces = _QUIET
    c._progress_gap = 0.0
    c._progress_decays = 0
    c._pause_hang_detector = contextlib.nullcontext
    c._idle_wait_timeout = lambda: (False, None)
    c._pacing_owner = object()

    plain = _Plain()
    plain_rings = 0
    fast = parks = 0
    for pace, (rings, park_s) in enumerate(script):
        state["pace"] = pace
        want = plain.parks()
        busy_after_busy = c._progress_quiet_paces == 0
        c._pace_on_progress()
        assert state["parked"] is want, (
            f"pace {pace}: the tree parked={state['parked']}, plain {want}"
        )
        plain_rings += rings
        plain.count(plain_rings, park_s if want else _SLEEP)
        fast += busy_after_busy and rings > 0
        parks += want
        assert (c._progress_counted, c._progress_quiet_paces) == (plain.counted, plain.quiet)
        assert c._progress_gap * 0.875**c._progress_decays == pytest.approx(plain.gap, rel=1e-9)
    # The sequence exercises both paths: many busy paces after busy ones, and parks.
    assert fast > 2000 and parks > 500
