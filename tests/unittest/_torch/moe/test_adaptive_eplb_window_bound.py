# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB window checkpoints and of the windows short of a decision's rows.

A window lasts the forwards the previous window's rows per forward need for ``rows_per_expert``
rows per expert. A window sized on a light batch (the tail of a burst) would outlast the next full
batch, so it gets checkpoints and closes at the first one with a decision's rows. Until a window has
had a decision's rows, the largest calibrated bucket stands in for the most rows a window counted (a
server's first forward may hold only its first requests). A steady batch below the largest calibrated
bucket keeps its windows uncut.

These tests run the decider alone; test_adaptive_eplb_runtime.py runs the same windows on two
ranks."""

import copy
import dataclasses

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
# One calibrated bucket the full batch fills.
FILLED = dataclasses.replace(MODEL, scales=((FULL * (E + 3), 1.0, 1.0, 0.0, False),))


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
    # Nor the window's when that rank counted none in the whole window either: no decision.
    rows = np.array([row(half, 0, half, 0), row(half, 3, half, 1)])
    assert rt.checkpoint_verdict(rows, TARGET) is None
    assert len(rt.CHECK) == len(rt.ROW)  # shutdown's zero rows complete either all-gather


def test_full_batch_window_has_no_checkpoint():
    decider = make_decider()
    window_forwards = 1
    for window in range(6):
        _, schedule = close(decider, window, FULL, window_forwards)
        window_forwards = schedule[5]
        assert len(schedule) == 6, "no checkpoints: the stock schedule"
        assert window_forwards == needed(FULL)


def test_steady_batch_below_max_bucket_checks_only_first_window():
    """The largest calibrated bucket (4 x the batch the service runs) stands in for the most rows a
    window counted only until a window has a decision's rows: a steady batch that never fills it
    keeps the stock windows, and only the window its first forward sized has checkpoints."""
    decider = make_decider(BUCKETED)
    window_forwards = 1
    for window in range(6):
        update, schedule = close(decider, window, PART, window_forwards)
        window_forwards = schedule[5]
        assert window_forwards == needed(PART)
        assert update.reason != "sizing" or window == 0
        if window == 0:
            assert schedule[6] == (needed(4 * FULL), TARGET)
        else:
            assert len(schedule) == 6, "no checkpoints once a window had a decision's rows"


def test_first_window_of_few_rows_checkpoints_at_largest_bucket():
    """A server's first forward of a few requests sizes the next window for hundreds of forwards:
    it checkpoints at the forwards a full largest bucket needs. Once a window has a decision's rows
    the counted rows alone set checkpoints, and without a calibrated bucket they always do."""
    decider = make_decider(FILLED)
    _, schedule = close(decider, 0, TAIL, 1)
    assert schedule[5] == needed(TAIL) > 100 and schedule[6] == (needed(FULL), TARGET)
    # A checkpoint closed it on the batch's rows.
    _, schedule = close(decider, 1, FULL, needed(FULL))
    assert len(schedule) == 6 and schedule[5] == needed(FULL)
    decider = make_decider()
    _, schedule = close(decider, 0, TAIL, 1)
    assert len(schedule) == 6 and schedule[5] == needed(TAIL)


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

    # A full sample window spanning two calibrated buckets weights ``self.full`` by ``buckets``,
    # not by ``primary_bucket`` alone (5/8 * 0.2 + 3/8 * 1.8 == 0.8 > primary scale 0.2).
    def retire_steps(b1_scale: float, full_hist: dict[float, int]) -> int:
        tm = dataclasses.replace(
            MODEL,
            scales=(
                (96.0, 0.2, 1.0, 0.0, False, 128, True, 1.0),
                (192.0, b1_scale, 1.0, 0.0, False, 128, True, 1.0),
                (704.0, 1.8, 1.0, 0.0, False, 128, True, 1.0),
            ),
            launch_rows=((0.0, 128.0), (128.0, 256.0), (256.0, 1024.0)),
        )
        d = make_decider(tm)
        at = L * (E + 2) + rt.FIELDS.index("launch_open")
        totals = L * (E + 2) + rt.FIELDS.index("remaining")

        def step_window(w: int, per_exp: float, reqs: float, fwds: int, left: float, hist: dict):
            rows = np.full(E, float(per_exp))
            rows[0] *= 4.0
            d.stats.fill(0.0)
            d.stats[:, : L * E] = np.tile(rows * fwds, L)
            d.stats[:, L * E : L * (E + 1)] = fwds
            d.stats[:, L * (E + 1) : L * (E + 2)] = w - 1
            d.stats[:, totals : totals + 3] = [left * 3.0 * reqs, reqs, 3.0 * reqs]
            packed = (d.open_call, fwds, fwds, *rt.AdaptiveRuntime._launch_range(hist))
            d.stats[:, at : at + len(packed)] = packed
            close_call = d.open_call + fwds
            upd = d.decide(w)
            sched = d.schedule(w, np.array([[close_call + 5, len(upd.moved), 0.01, 0]] * R))
            return upd, sched

        for w in range(4):
            w_hist = {192.0: 1} if w == 0 else full_hist
            step_window(w, FULL, 240.0, sum(w_hist.values()), 33.0, w_hist)
        assert (d.layout != home).any() and d.full is not None
        for step in range(1, 30):
            upd, _ = step_window(3 + step, TAIL, 24.0, 40, 1e5, {96.0: 40})
            if upd.tables:
                assert (d.layout == home).all()
                return step
        raise AssertionError("did not retire")

    low_only = retire_steps(0.2, {192.0: 8})
    weighted_ref = retire_steps(0.8, {192.0: 8})
    mixed_full = retire_steps(0.2, {192.0: 5, 704.0: 3})
    assert 1 < low_only < weighted_ref < mixed_full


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


def test_dep4_speculative_burst_outlasts_cold_start_checkpoints():
    """Regression (#4714 PM-2): on DEP4 (384 experts, 400 slots, 4 ranks) with DSpark (max_draft_len
    5, up to 6 tokens/step) and max_batch_size 64 (9,216 routed rows/forward, 22 forwards per
    window), an early bs=1 forward (36 launch rows, 256-token kernel) closes window 0 as ``sizing``
    and opens window 1 with ``checkpoint_every=22`` while ``_window_launch`` keeps ``fewest=36``.
    Interleaved prefill calls make checkpoint 1 (22 calls) count on. Under a 256-token burst with
    unpadded graphs (33 buckets ``[1..32, 64]``), fast requests finish by step 43, leaving
    checkpoint 2 short of ``recent_rows >= target`` so ``checkpoint_verdict`` falls back to
    ``window`` (``launch=(36, 2304)``, ``mixed_buckets``), and draining steps across ``[1..32]``
    stay ``mixed_buckets`` (0 installs). A 1024-token burst with padded graphs (11 buckets) keeps
    the full batch through checkpoint 2 (``recent``, ``launch=(2304, 2304)``) and installs."""
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import launch_kernel_rows
    from tensorrt_llm.llmapi.llm_args import CudaGraphConfig

    dep4 = ExpertGeometry(384, 400, 4)
    top_k, tokens_per_req, target = 6, 6, float(ROWS * dep4.num_experts)

    def run_burst(
        max_tokens: int, enable_padding: bool, with_counts: bool = False
    ) -> tuple[list[str], int, bool]:
        cfg = CudaGraphConfig(max_batch_size=64, enable_padding=enable_padding)
        decode_tokens = [b * tokens_per_req for b in cfg.batch_sizes]
        identity = dict(
            top_k=top_k,
            launch_ladder=[256, 1024, 4096],
            launch_buckets={str(t): (256 if t <= 256 else 1024) for t in decode_tokens},
        )
        scales = tuple(
            (float(t * top_k), 0.01, 150.0, 0.0, False, 256, True) for t in decode_tokens
        )
        launches = launch_kernel_rows(identity, decode_tokens)
        tm = dataclasses.replace(
            TimeModel(150.0, 256.0, 1.0, 128.0, 0.01, 256), scales=scales, launch_rows=launches
        )
        stats = np.zeros(
            (dep4.ep_size, rt.window_stats_size(L, dep4.num_experts)), dtype=np.float32
        )
        homes = np.tile(dep4.home_layout(), (L, 1))
        decider = rt._Decider(rt.DecisionConfig(dep4, tm, homes, 0, 4, ROWS, copy_ms=0.08), stats)
        skew = np.ones(dep4.num_experts)
        skew[:6] = 12.0
        skew /= skew.sum()

        def fill(
            window: int,
            forwards: int,
            rows_per_fwd: float,
            launch: tuple[float, float],
            left: float,
            hist: dict[float, int] | None = None,
        ) -> None:
            per_rank = skew * (rows_per_fwd / dep4.ep_size) * forwards
            stats.fill(0.0)
            stats[:, : L * dep4.num_experts] = np.tile(per_rank, L)
            stats[:, L * dep4.num_experts : L * (dep4.num_experts + 1)] = forwards
            stats[:, L * (dep4.num_experts + 1) : L * (dep4.num_experts + 2)] = window - 1
            totals = L * (dep4.num_experts + 2) + rt.FIELDS.index("remaining")
            reqs = 64.0
            stats[:, totals : totals + 3] = [left * 4.5 * reqs, reqs, 4.5 * reqs]
            at = L * (dep4.num_experts + 2) + rt.FIELDS.index("launch_rows_min")
            if with_counts and hist is not None:
                stats[:, at - 3 : at] = [decider.open_call, forwards, forwards]
                packed = rt.AdaptiveRuntime._launch_range(hist)
                stats[:, at : at + len(packed)] = packed
            else:
                stats[:, at : at + 2] = launch

        # Window 0: early 1-request decode forward (36 launch rows) before full prefill finishes.
        fill(0, 1, 144.0, (36.0, 36.0), max_tokens / 4.5, {36.0: 1})
        u0 = decider.decide(0)
        s0 = decider.schedule(0, np.array([[2, 0, 0.01, 0]] * dep4.ep_size))
        assert u0.reason == "sizing" and s0[6] == (22, target)

        # Window 1 checkpoint 1 (calls=22): 1 bs=1 step + 3 context steps + 18 full bs=64 steps.
        cp1_rows = (144.0 + 18.0 * 9216.0) / dep4.ep_size
        check1 = np.array([[cp1_rows, 19.0, cp1_rows, 19.0]] * dep4.ep_size)
        assert rt.checkpoint_verdict(check1, target) is None

        # Checkpoint 2 (calls=44): fastest requests (6 tok/step) exit at max_tokens // 6 steps
        # (22 decode steps ran by checkpoint 1: window 0, its apply gap, and checkpoint 1's 19).
        full_steps = max_tokens // tokens_per_req
        steady_in_cp2 = min(22, max(0, full_steps - 22))
        drain_in_cp2 = 22 - steady_in_cp2
        cp2_recent_total = steady_in_cp2 * 9216.0 + drain_in_cp2 * (40.0 * 4 * 36.0)
        cp2_recent = cp2_recent_total / dep4.ep_size
        check2 = np.array([[cp1_rows + cp2_recent, 41.0, cp2_recent, 22.0]] * dep4.ep_size)
        verdict = rt.checkpoint_verdict(check2, target)
        assert verdict == ("recent" if max_tokens >= 1024 else "window")
        cp2_launch = (2304.0, 2304.0) if verdict == "recent" else (36.0, 2304.0)
        cp2_hist = {2304.0: 22} if verdict == "recent" else {36.0: 1, 2304.0: 40}
        steps_left = max(1.0, (max_tokens - 44 * 4.5) / 4.5)
        fill(1, 22 if verdict == "recent" else 41, 9216.0, cp2_launch, steps_left, cp2_hist)
        u1 = decider.decide(1, calls=44)
        decider.schedule(1, np.array([[46, len(u1.moved), 0.08, 0]] * dep4.ep_size))
        reasons = [u0.reason, u1.reason]

        # Tail window across 25 -> 24 requests (150 vs 144 tokens, both on the 256-token kernel):
        # unpadded [1..32, 64] splits them into two buckets; padded [.., 24, 32, ..] pads 25 to 32.
        tail_launch = (144.0 * top_k, (32.0 if enable_padding else 25.0) * tokens_per_req * top_k)
        if not enable_padding:
            fill(
                2, 22, 24.5 * 4 * 36.0, tail_launch, 15.0, {tail_launch[0]: 11, tail_launch[1]: 11}
            )
            reasons.append(decider.decide(2).reason)
        else:
            # 58..64 requests all pad to the 64-request graph (2304 launch rows).
            fill(2, 22, 60.0 * 4 * 36.0, (2304.0, 2304.0), 120.0, {2304.0: 22})
            reasons.append(decider.decide(2).reason)
        installed = (decider.layout != homes).any()
        return reasons, len(decode_tokens), bool(installed)

    # Range-only stats without forward counts still reject cross-bucket spans as mixed_buckets.
    neg_reasons, neg_buckets, neg_installed = run_burst(max_tokens=256, enable_padding=False)
    assert neg_buckets == 33 and not neg_installed
    assert neg_reasons == ["sizing", "mixed_buckets", "mixed_buckets"]

    # With per-forward counts (C3), the 33-bucket unpadded burst is priced instead of mixed_buckets.
    c3_reasons, _, _ = run_burst(max_tokens=256, enable_padding=False, with_counts=True)
    assert c3_reasons == ["sizing", "no_payback", "no_payback"]

    # Fix: 1024-token burst + padded 11 buckets installs at checkpoint 2 and holds across 57..64.
    pos_reasons, pos_buckets, pos_installed = run_burst(max_tokens=1024, enable_padding=True)
    assert pos_buckets == 11 and pos_installed
    assert pos_reasons[0] == "sizing" and pos_reasons[1] == "install"
    assert pos_reasons[2] != "mixed_buckets"


def test_integration_adaptive_eplb_burst_and_calibration_order():
    """The GSM8K adaptive-EPLB harness sizes its burst for speculative decoding, enables CUDA-graph
    padding for balanced runs, validates the cached calibration before the burst and status checks,
    and requires an installed replica layout only on wide-EP runs (>=64 rows/expert)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    source = (root / "tests/integration/defs/accuracy/test_llm_api_pytorch.py").read_text()
    tree = ast.parse(source)
    assigns = {
        node.targets[0].id: ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    assert assigns.get("_ADAPTIVE_EPLB_BURST_TOKENS") == "4 * GSM8K.MAX_OUTPUT_LEN"
    helper = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_gsm8k_dep4_megamoe_cutedsl"
    )
    body_src = ast.unparse(helper)
    assert "enable_padding=load_balancer is not None" in body_src
    assert "require_install=ep_size >= 16" in body_src
    calls = [
        ast.unparse(node.func)
        for node in sorted(
            (
                n
                for n in ast.walk(helper)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            ),
            key=lambda n: (n.lineno, n.col_offset),
        )
    ]
    assert calls.index("_assert_adaptive_eplb_calibration_cached") < calls.index(
        "_adaptive_eplb_decode_burst"
    )
    assert calls.index("_adaptive_eplb_decode_burst") < calls.index(
        "_assert_adaptive_eplb_installed"
    )

    kimi_path = (
        root
        / "tests/integration/defs/accuracy/modeling_v2/kimi_k31"
        / "kimi_k31_pro_nvfp4__sm_107__dep16/test_accuracy.py"
    )
    kimi_calls = [
        node
        for node in ast.walk(ast.parse(kimi_path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_assert_adaptive_eplb_installed"
    ]
    assert len(kimi_calls) == 1 and not kimi_calls[0].keywords


def test_assert_adaptive_eplb_installed_light_vs_wide_load():
    """Light-load natural GSM8K runs (<=32 rows/expert) verify every DP rank keeps the balancer on
    with completed windows and decisions even when ``no_payback`` installs 0 replicas; wide-EP runs
    additionally require ``installs > 0``."""
    import ast
    from pathlib import Path
    from typing import Any

    path = (
        Path(__file__).resolve().parents[4]
        / "tests/integration/defs/accuracy/test_llm_api_pytorch.py"
    )
    fn_node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_assert_adaptive_eplb_installed"
    )
    module = ast.fix_missing_locations(ast.Module(body=[fn_node], type_ignores=[]))
    ns: dict[str, Any] = {}
    exec(compile(module, str(path), "exec"), ns)  # noqa: S102 - the repository's own source
    check = ns["_assert_adaptive_eplb_installed"]

    def make_stats(ranks: int = 4, **overrides: dict[str, int]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [{"attentionDpRank": 0}]
        for r in range(ranks):
            sample = {
                "enabled": 1,
                "windows": 15,
                "decisions": 15,
                "installs": 0,
                "decisionReason": 3,
            }
            sample.update(overrides.get(str(r), {}))
            rows.append({"attentionDpRank": r, "moeLoadBalancerStats": sample})
        rows.append({"attentionDpRank": 1})
        return rows

    # Light-load natural GSM8K (require_install=False by default): no_payback (installs=0) passes
    # when all ranks remain enabled and complete windows and decisions.
    no_payback_stats = make_stats()
    check("dspark_dep4", no_payback_stats, 4)

    # Negative control: wide-EP (require_install=True) rejects 0 installs.
    with pytest.raises(AssertionError, match=r"no layout installed \(rank 0\)"):
        check("wide_ep16", no_payback_stats, 4, require_install=True)

    # Wide-EP passes once every rank installed a replica layout, and fails if one rank did not.
    installed_stats = make_stats(**{str(r): {"installs": 2} for r in range(4)})
    check("wide_ep16", installed_stats, 4, require_install=True)
    with pytest.raises(AssertionError, match=r"no layout installed \(rank 2\)"):
        check(
            "wide_ep16",
            make_stats(**{str(r): {"installs": 0 if r == 2 else 2} for r in range(4)}),
            4,
            require_install=True,
        )

    # Negative controls on runtime health invariants (enforced even when require_install=False).
    with pytest.raises(AssertionError, match=r"attention DP ranks \[3\]"):
        check("dspark_dep4", make_stats(ranks=3), 4)
    with pytest.raises(AssertionError, match=r"adaptive EPLB is not on \(rank 2\)"):
        check("dspark_dep4", make_stats(**{"2": {"enabled": 0, "installs": 1}}), 4)
    with pytest.raises(AssertionError, match=r"no statistics window closed \(rank 1\)"):
        check("dspark_dep4", make_stats(**{"1": {"windows": 0}}), 4)
    with pytest.raises(AssertionError, match=r"no balancer decision recorded \(rank 3\)"):
        check("dspark_dep4", make_stats(**{"3": {"decisions": 0}}), 4)


def test_copy_apply_lag_reduces_fresh_copy_payback_horizon():
    """#23712 Pricing #1: fresh-slot copies only earn gains after their apply lag (from windows
    that planned a copy), while zero-copy windows do not dilute ``copy_lags`` and retiring to
    ``home`` needs no copy."""
    stats = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    homes = np.tile(HOME, (L, 1))
    decider = rt._Decider(rt.DecisionConfig(GEOMETRY, MODEL, homes, 0, 1, ROWS, copy_ms=5.0), stats)

    # Window 0: sizing (0 copies) does not enter copy_lags; Window 1: install records copy_lag=6.
    def shift_window(
        d: rt._Decider, idx: int, live: int, fwds: int, left: float, hot: int = 0
    ) -> rt.LayoutUpdate:
        rows = np.full(E, float(FULL))
        rows[hot] *= 4.0
        d.stats.fill(0.0)
        d.stats[:, : L * E] = np.tile(rows * fwds, L)
        d.stats[:, L * E : L * (E + 1)] = fwds
        d.stats[:, L * (E + 1) : L * (E + 2)] = live
        totals = L * (E + 2) + rt.FIELDS.index("remaining")
        d.stats[:, totals : totals + 3] = [left * 3.0 * 240.0, 240.0, 3.0 * 240.0]
        return d.decide(idx)

    u0 = shift_window(decider, 0, -1, 1, 200.0, hot=0)
    s0 = decider.schedule(0, np.array([[9, 0, 0.0, 0]] * R))
    assert u0.reason == "sizing" and decider.copy_lags.total == 0
    u1 = shift_window(decider, 1, 0, s0[5], 200.0, hot=0)
    s1 = decider.schedule(1, np.array([[19, len(u1.moved), 5.0, 0]] * R))
    assert u1.reason == "install" and decider.copy_lags.total == 1
    assert decider.copy_lags.lower_median() == 6.0

    # Prime hot=4 into decider.kept via zero-copy windows without diluting copy_lags.
    for w, live in ((2, 1), (3, 2)):
        assert shift_window(decider, w, live, s1[5], 1.0, hot=4).moved == []
        decider.schedule(w, np.array([[10 * w + 9, 0, 0.0, 0]] * R))
    assert decider.copy_lags.total == 1

    # At 18 steps left, fresh copy repays without copy_lag (18 > ~15) but NOT after subtracting 6.
    trial_mid = copy.deepcopy(decider)
    assert shift_window(trial_mid, 4, 2, s1[5], 18.0, hot=4).moved == []

    # Same 18-step horizon with shorter measured copy lag (1 call via schedule()) DOES install.
    stats_fast = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    trial_fast = rt._Decider(
        rt.DecisionConfig(GEOMETRY, MODEL, homes, 0, 1, ROWS, copy_ms=5.0), stats_fast
    )
    shift_window(trial_fast, 0, -1, 1, 200.0, hot=0)
    s0_fast = trial_fast.schedule(0, np.array([[9, 0, 0.0, 0]] * R))
    u1_fast = shift_window(trial_fast, 1, 0, s0_fast[5], 200.0, hot=0)
    close1_fast = trial_fast.open_call + s0_fast[5]
    s1_fast = trial_fast.schedule(1, np.array([[close1_fast, len(u1_fast.moved), 5.0, 0]] * R))
    assert trial_fast.copy_lags.lower_median() == 1.0
    for w, live in ((2, 1), (3, 2)):
        assert shift_window(trial_fast, w, live, s1_fast[5], 1.0, hot=4).moved == []
        trial_fast.schedule(w, np.array([[10 * w + 9, 0, 0.0, 0]] * R))
    u_fast = shift_window(trial_fast, 4, 2, s1_fast[5], 18.0, hot=4)
    assert u_fast.reason == "install" and u_fast.moved == [0, 1]

    # At 25 steps left (25 - 6 = 19 > ~15), fresh copy repays even after waiting copy_lag.
    trial_above = copy.deepcopy(decider)
    u_above = shift_window(trial_above, 4, 2, s1[5], 25.0, hot=4)
    assert u_above.reason == "install" and u_above.moved == [0, 1]


def test_attention_tp_records_full_launch_bucket_and_reason_codes():
    """#23712 Pricing #5 & C4: under attention TP (no cross-rank token counts), counted pure-decode
    forwards record the backend's largest launch bucket times top-k, pricing on the kernel actually
    launched; REASONS keeps indices 0..8 and appends ``no_kernel_calibration``."""
    from types import SimpleNamespace

    import torch

    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import (
        AdaptiveMoeLoadBalancer,
        launch_kernel_rows,
    )
    from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

    assert rt.REASONS[:9] == (
        "no_rows",
        "sizing",
        "untrusted_calibration",
        "no_payback",
        "shares_only",
        "install",
        "rollback",
        "beyond_calibration",
        "mixed_buckets",
    )
    assert rt.REASONS[9] == "no_kernel_calibration"

    cfg = MoeAdaptiveLoadBalancerConfig(num_slots=R * LOCAL)
    cfg.setup(ep_rank=0, ep_size=R)
    bal = AdaptiveMoeLoadBalancer(
        ep_rank=0,
        ep_size=R,
        config=cfg,
        mapping=SimpleNamespace(enable_attention_dp=False),
    )
    layer = bal.add_layer(E, 6, LOCAL)
    layer.prepare_device_state(torch.int32, "cpu")
    bal._full_launch_tokens = 1024
    launched: list[float] = []
    bal.runtime = SimpleNamespace(
        observe_step=lambda reqs: None,
        observe_launch=launched.append,
        wants_request_progress=False,
        failure=None,
    )
    bal.observe_scheduled_batch(8, True, False, lambda a, b: (0, 0, 0))
    bal.observe_step_contexts([0, 0], tokens=None)  # Attention TP: full bucket 1024 * 6
    bal.observe_scheduled_batch(8, True, False, lambda a, b: (0, 0, 0))
    bal.observe_step_contexts([0, 0], tokens=[32, 16])  # Explicit ADP tokens still take max(tokens)
    assert launched == [1024 * 6, 32 * 6]

    # Calibrated on 32 tokens (256-token kernel, scale 1.0) and 512 tokens (1024-token kernel, scale 4.0):
    # Attention TP's 1024-token launch prices on the 1024-token kernel (scale 4.0), not 32-token's 1.0.
    identity = dict(top_k=6, launch_ladder=[256, 1024], launch_buckets={"32": 256, "512": 1024})
    kernels = launch_kernel_rows(identity, [32, 512])
    tm = dataclasses.replace(
        MODEL,
        scales=(
            (192.0, 1.0, 1.0, 0.0, False, 128, True),
            (3072.0, 4.0, 1.0, 0.0, False, 128, True),
        ),
        launch_rows=kernels,
    )
    decider = make_decider(tm)
    decider.next_forwards = 8
    rows = np.full(E, float(FULL))
    rows[0] *= 4.0
    decider.stats[:, : L * E] = np.tile(rows * 8, L)
    decider.stats[:, L * E : L * (E + 1)] = 8
    decider.stats[:, L * (E + 1) : L * (E + 2)] = -1
    totals = L * (E + 2) + rt.FIELDS.index("remaining")
    decider.stats[:, totals : totals + 3] = [24000.0, 240.0, 720.0]
    at = L * (E + 2) + rt.FIELDS.index("launch_rows_min")
    decider.stats[:, at - 3 : at] = [decider.open_call, 8, 8]
    packed = rt.AdaptiveRuntime._launch_range({float(launched[0]): 8})
    decider.stats[:, at : at + len(packed)] = packed
    upd = decider.decide(0)
    assert upd.reason == "install" and decider.evaluations.model.scale == 4.0

    bal.observe_scheduled_batch(8, True, False, lambda a, b: (0, 0, 0))
    bal.observe_step_contexts(None, execution_tokens=1025)
    split = make_decider(tm)
    split.next_forwards = 8
    split.stats[:] = decider.stats
    split.stats[:, at:] = 0.0
    packed = rt.AdaptiveRuntime._launch_range({launched[0]: 7, launched[-1]: 1})
    split.stats[:, at : at + len(packed)] = packed
    assert split.decide(0).reason == "beyond_calibration"

    # C4: launch in an uncalibrated kernel gap returns no_kernel_calibration, not untrusted_calibration.
    gap_tm = dataclasses.replace(tm, launch_rows=((0.0, 1536.0), (3072.0, 6144.0)))
    gap_dec = make_decider(gap_tm)
    gap_dec.next_forwards = 8
    gap_dec.stats[:] = decider.stats
    gap_packed = rt.AdaptiveRuntime._launch_range({2048.0: 8})
    gap_dec.stats[:, at:] = 0.0
    gap_dec.stats[:, at : at + len(gap_packed)] = gap_packed
    assert gap_dec.decide(0).reason == "no_kernel_calibration"
