# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB window checkpoints and of the windows short of a decision's rows.

A window lasts the forwards the previous window's rows per forward need for ``rows_per_expert``
rows per expert. A window sized on a light batch (the tail of a burst) would outlast the next full
batch, so it gets checkpoints and closes at the first one with a decision's rows. A steady batch
below the largest calibrated bucket keeps its windows uncut.

These tests run the decider alone; test_adaptive_eplb_runtime.py runs the same windows on two
ranks."""

import copy
import dataclasses
from collections import deque

import numpy as np
import pytest

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import ExpertGeometry, TimeModel

pytestmark = pytest.mark.cpu_only

E, R, LOCAL, L = 8, 2, 6, 2
GEOMETRY = ExpertGeometry(E, R * LOCAL, R)
HOME = GEOMETRY.home_layout()
ROWS = 512  # rows_per_expert's default
TARGET = ROWS * E  # rows of a layer a decision is taken on
MODEL = TimeModel(1.0, 1.0, 1.0, 0.5, 1.0, 128)
# A rank's rows per expert per forward (expert 0 four times as many): the full batch, a steady
# batch below it, the tail of a draining batch.
FULL, PART, TAIL = 64, 16, 1
# One calibrated bucket of a GPU's rows per forward, 4 x the full batch's: never filled.
BUCKETED = dataclasses.replace(MODEL, scales=((4 * FULL * (E + 3), 1.0, 1.0, 0.0, False),))


def per_forward(per_expert: float) -> float:
    return R * per_expert * (E + 3)


def needed(per_expert: float) -> int:
    return rt.window_forwards(per_forward(per_expert), E, ROWS)


def even_split(rows, layout, geometry, model=None) -> np.ndarray:
    copies = np.bincount(layout[layout >= 0], minlength=geometry.num_experts)
    return np.where(layout >= 0, 1.0 / copies[np.maximum(layout, 0)], 0.0)


@pytest.fixture(autouse=True)
def shares(monkeypatch):
    monkeypatch.setattr(rt, "solve_shares", even_split)


# --------------------------------------------------------------------------- the decision process


def make_decider(model=MODEL) -> rt._Decider:
    stats = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    homes = np.tile(HOME, (L, 1))
    return rt._Decider(rt.DecisionConfig(GEOMETRY, model, homes, 0, 1, ROWS, copy_ms=0.01), stats)


def close(decider, window, per_expert, forwards) -> tuple:
    """Close ``window`` of ``forwards`` forwards at ``per_expert``; return its update and the
    schedule of the next one."""
    stats = decider.stats
    rows = np.full(E, float(per_expert))
    rows[0] *= 4.0
    stats[:, : L * E] = np.tile(rows * forwards, L)
    stats[:, L * E : L * (E + 1)] = forwards
    stats[:, L * (E + 1) : L * (E + 2)] = window - 1
    totals = L * (E + 2) + rt.FIELDS.index("remaining")
    stats[:, totals : totals + 3] = [24000.0, 240.0, 720.0]
    update = decider.decide(window)
    schedule = decider.schedule(
        window, np.array([[10 * window + 9, len(update.moved), 0.01, 0]] * R)
    )
    return update, schedule


def test_a_checkpoint_closes_on_the_recent_rows_first_then_the_windows():
    row = lambda w, wf, r, rf: [w, wf, r, rf]  # noqa: E731 - one rank's CHECK row
    half = TARGET / 2
    assert rt.checkpoint_verdict(np.array([row(half, 3, half, 1)] * R), TARGET) == "recent"
    assert rt.checkpoint_verdict(np.array([row(half, 3, half / 2, 1)] * R), TARGET) == "window"
    assert rt.checkpoint_verdict(np.array([row(half - 1, 3, 1, 1)] * R), TARGET) is None
    # A rank that counted no forward of some layer since the previous checkpoint: not the recent rows.
    rows = np.array([row(half, 3, half, 0), row(half, 3, half, 1)])
    assert rt.checkpoint_verdict(rows, TARGET) == "window"
    assert len(rt.CHECK) == len(rt.ROW)  # shutdown's zero rows complete either all-gather


@pytest.mark.parametrize(
    "model, per_expert", [(MODEL, FULL), (BUCKETED, PART)], ids=["full", "below-largest-bucket"]
)
def test_a_steady_batch_window_has_no_checkpoint(model, per_expert):
    """A steady batch, full or below a calibrated bucket it never fills, keeps the default windows."""
    decider = make_decider(model)
    window_forwards = 1
    for window in range(6):
        update, schedule = close(decider, window, per_expert, window_forwards)
        window_forwards = schedule[5]
        assert len(schedule) == 6 and window_forwards == needed(per_expert)
        assert update.reason != "sizing" or window == 0


def test_drain_tail_window_checkpoints_at_full_batch_length():
    decider = make_decider()
    _, schedule = close(decider, 0, FULL, 1)
    _, schedule = close(decider, 1, FULL, schedule[5])
    _, schedule = close(decider, 2, TAIL, schedule[5])
    forwards, (every, target) = schedule[5], schedule[6]
    assert forwards == needed(TAIL) > 100 and every == needed(FULL) and target == TARGET
    # A checkpoint that closed it decides at its own call: rows since the window opened.
    _, schedule = close(decider, 3, FULL, every)
    assert decider.awaiting_copy == {} and len(schedule) == 6 and schedule[5] == needed(FULL)


def test_drain_ending_before_apply_changes_nothing():
    """A window on the last requests of a batch, which end before an update would apply, must not
    put layers back to the home layout: it is short of a decision's rows, so the replicas stay."""
    model = dataclasses.replace(MODEL, replica_us=1.0)  # a replica costs: home wins on a tail

    def drain(steps_left: float) -> tuple:
        decider = make_decider(model)
        lags, opened, forwards = [], 0, 1
        for window in range(3):
            _, schedule = close(decider, window, FULL, forwards)
            lags.append(schedule[3] - (opened + forwards))  # its close to its apply
            opened, forwards = schedule[2], schedule[5]
        before = decider.layout.copy(), decider.shares.copy()
        # The batch's last requests: a tenth of them, 3 tokens accepted per step.
        stats = decider.stats
        rows = np.full(E, float(TAIL))
        rows[0] *= 4.0
        stats[:, : L * E] = np.tile(rows * forwards, L)
        stats[:, L * E : L * (E + 1)] = forwards
        stats[:, L * (E + 1) : L * (E + 2)] = 2
        totals = L * (E + 2) + rt.FIELDS.index("remaining")
        stats[:, totals : totals + 3] = [steps_left * 3.0 * 24.0, 24.0, 72.0]
        return decider.decide(3), before, decider, sorted(lags)[(len(lags) - 1) // 2]

    lag = drain(1.0)[3]
    assert lag > 1
    # More steps left than an update takes to apply: the window is short of the rows of a decision, so
    # it is no sample. It installs and refreshes nothing, and it retires the replicas only once holding
    # them has cost more than getting them back (test_a_short_window_retires_by_the_rent_to_buy_price).
    update, before, decider, _ = drain(4.0 * lag)
    assert update.empty and update.reason == "no_payback"
    assert (decider.layout == before[0]).all() and (decider.shares == before[1]).all()
    assert (before[0] != decider.config.home_layouts).any()
    # As many or fewer: the batch ends before the update would apply, so nothing changes.
    for steps_left in (lag, lag / 2.0):
        update, before, decider, _ = drain(steps_left)
        assert update.empty and update.reason == "no_payback"
        assert (decider.layout == before[0]).all() and (decider.shares == before[1]).all()


def test_a_retirement_waits_out_a_drain_that_ends_before_it_applies():
    """Windows of the full batch's rows, now even, retire the replicas (they cost and no longer gain)
    however few steps the requests have left while the batch holds. A shrinking batch retires them
    only with more steps left than an update takes to apply (its lag): at the lag or below, the
    batch ends before the retirement would apply, and nothing changes."""
    decider = make_decider(dataclasses.replace(MODEL, replica_us=1.0))
    forwards = 1
    for window in range(3):
        _, schedule = close(decider, window, FULL, forwards)
        forwards = schedule[5]
    home = decider.config.home_layouts
    assert (decider.layout != home).any()
    lag = decider.apply_lags.lower_median()
    assert lag is not None and lag > 1

    def even(decider, window, requests, steps_left):
        stats = decider.stats
        stats[:, : L * E] = FULL * forwards
        stats[:, L * E : L * (E + 1)] = forwards
        stats[:, L * (E + 1) : L * (E + 2)] = window - 1
        totals = L * (E + 2) + rt.FIELDS.index("remaining")
        stats[:, totals : totals + 3] = [steps_left * 3.0 * requests, requests, 3.0 * requests]
        return decider.decide(window)

    # The first even window: the replicas still gain on the window before, so they stay.
    assert even(decider, 3, 240.0, 1e3).empty
    decider.schedule(3, np.array([[39, 0, 0.01, 0]] * R))
    for requests, steps_left, retires in [
        (240.0, lag / 2.0, True),  # the batch holds: it retires whatever steps are left
        (120.0, 1.25 * lag, True),  # it shrinks, with more steps left than the lag
        (120.0, lag, False),
        (120.0, lag / 2.0, False),
    ]:
        trial = copy.deepcopy(decider)
        layout = trial.layout.copy()
        update = even(trial, 4, requests, steps_left)
        case = (requests, steps_left)
        assert update.moved == [] and not update.copy_items, case
        if retires:
            assert sorted(update.tables) == [0, 1] and (trial.layout == home).all(), case
        else:
            assert update.empty and update.reason == "no_payback", case
            assert (trial.layout == layout).all(), case


def sized_window(decider, index, per_expert, requests, forwards, steps_left=33.0) -> tuple:
    """Close ``index`` of ``forwards`` forwards at ``per_expert`` rows per expert (expert 0 four times
    as many) of ``requests`` requests, ``steps_left`` steps left each; return its update and the schedule
    of the next window."""
    stats = decider.stats
    rows = np.full(E, float(per_expert))
    rows[0] *= 4.0
    stats[:, : L * E] = np.tile(rows * forwards, L)
    stats[:, L * E : L * (E + 1)] = forwards
    stats[:, L * (E + 1) : L * (E + 2)] = index - 1
    totals = L * (E + 2) + rt.FIELDS.index("remaining")
    stats[:, totals : totals + 3] = [steps_left * 3.0 * requests, requests, 3.0 * requests]
    update = decider.decide(index)
    moved = np.array([[10 * index + 9, len(update.moved), 0.01, 0]] * R)
    return update, decider.schedule(index, moved)


def installed_on_the_full_batch(model=None) -> tuple:
    """A decider whose layers hold replicas after three windows of the full batch: it, and the forwards
    of its next window."""
    decider = make_decider(dataclasses.replace(MODEL, replica_us=1.0) if model is None else model)
    forwards = 1
    for index in range(3):
        _, schedule = sized_window(decider, index, FULL, 240.0, forwards)
        forwards = schedule[5]
    assert (decider.layout != decider.config.home_layouts).any()
    return decider, forwards


def test_a_window_short_of_the_rows_of_a_decision_is_no_sample():
    decider, forwards = installed_on_the_full_batch()
    assert [window for window, *_ in decider.kept] == [1, 2]
    layout, shares = decider.layout.copy(), decider.shares.copy()
    # A window of the same forwards on a tenth of the rows: short of rows_per_expert rows of an expert.
    update, schedule = sized_window(decider, 3, TAIL, 24.0, forwards)
    assert update.empty and update.reason == "no_payback"
    assert (decider.layout == layout).all() and (decider.shares == shares).all()
    assert [window for window, *_ in decider.kept] == [1, 2], (
        "not kept as the sample of a later window"
    )
    # The next window, of the rows it was sized for, is kept as ever.
    _, schedule = sized_window(decider, 4, FULL, 240.0, schedule[5])
    assert [window for window, *_ in decider.kept] == [2, 4]


def test_a_short_window_retires_by_the_rent_to_buy_price():
    decider, forwards = installed_on_the_full_batch()
    home = decider.config.home_layouts
    # Windows of a tenth of the rows keep the replicas at first: getting them back would cost more
    # than holding them has so far; the window that has held them for long enough retires them.
    reasons, retired = [], None
    for index in range(3, 12):
        update, schedule = sized_window(decider, index, TAIL, 24.0, forwards, 1e5)
        forwards = schedule[5]
        reasons.append(update.reason)
        if update.tables:
            retired = index
            break
    assert (
        retired is not None and retired > 3 and reasons[:-1] == ["no_payback"] * (len(reasons) - 1)
    )
    assert (decider.layout == home).all()
    # The same windows with a batch that grows keep them however long they last: its low load is over.
    decider, forwards = installed_on_the_full_batch()
    for index in range(3, retired):
        _, schedule = sized_window(decider, index, TAIL, 24.0, forwards, 1e5)
        forwards = schedule[5]
    layout = decider.layout.copy()
    update, _ = sized_window(decider, retired, TAIL, 48.0, forwards, 1e5)
    assert update.empty and (decider.layout == layout).all() and (layout != home).any()


def test_full_windows_are_not_short_when_requests_change():
    """Windows that hold a decision's rows decide as usual however the batch's requests change."""
    decider = make_decider()
    forwards, seen = 1, []
    batches = [(PART, 100.0), (PART, 100.0), (FULL, 240.0), (FULL, 200.0), (FULL, 240.0)]
    batches += [(FULL, 120.0), (FULL, 240.0), (FULL, 180.0)]
    for index, (per_expert, requests) in enumerate(batches):
        update, schedule = sized_window(decider, index, per_expert, requests, forwards)
        forwards = schedule[5]
        seen.append(update.reason)
    assert seen == ["sizing", "install"] + ["no_payback"] * 6


def test_the_records_of_the_owed_all_gathers_stay_bounded():
    """The main thread records the kind of every all-gather it posts and drops those the worker
    completed: at one in flight, a long run keeps one record, and a checkpoint's reservation of
    its decision's statistics all-gather counts as owed until the worker completes it."""
    runtime = object.__new__(rt.AdaptiveRuntime)
    runtime._owed, runtime._reserved = deque(), None
    runtime.gathers_posted = runtime._gathers_run = 0
    for n in range(20000):
        kind = "row" if n % 3 else "stats"
        runtime.gathers_posted += 1
        runtime._owe(kind)
        assert runtime.owed_gathers() == (n + 1, ((n, kind),)) and len(runtime._owed) == 1
        if kind == "row":  # a CHECK whose verdict decides: its worker reserves the statistics
            runtime._reserved = (n + 1, "stats")
            assert runtime.owed_gathers() == (n + 2, ((n, "row"), (n + 1, "stats")))
        runtime._gathers_run += 1
    assert runtime.owed_gathers()[1] == ((20000, "stats"),)  # the last reservation
    runtime._gathers_run += 1
    assert runtime.owed_gathers() == (20000, ())
