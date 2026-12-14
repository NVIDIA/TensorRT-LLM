# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB decision windows and step-time checks after applying a plan."""

import copy
import dataclasses

import numpy as np
import pytest

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
    ExpertGeometry,
    TimeModel,
    build_route_tables,
)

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

    root = Path(__file__).resolve().parents[6]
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
        Path(__file__).resolve().parents[6]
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


# Step-time checks


STEP = {name: L * (E + 2) + i for i, name in enumerate(rt.FIELDS)}


def decider(z: float = 3.0) -> rt._Decider:
    stats = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    homes = np.tile(HOME, (L, 1))
    # 64 rows per expert, not the default 512: the fixtures' windows hold 400 rows of a layer, short of the rows
    # of a decision at 512 x E, and a window short of them is no sample and decides nothing but a return home.
    config = rt.DecisionConfig(GEOMETRY, MODEL, homes, 0, 1, 64, copy_ms=0.5, step_z=z)
    d = rt._Decider(config, stats)
    d.next_forwards = 8
    return d


def window(d: rt._Decider, number: int, live: int, steps=None, hot=(0, 1)) -> rt.LayoutUpdate:
    """Window ``number``: 400 rows of the ``hot`` experts and 1 of the others per rank over 8
    forwards, the route tables of window ``live`` applied, and every rank's StepTimes.summary
    ``steps`` (a list: one per rank); then the copies of its update ran (call 10 + 20 * number)."""
    stats = d.stats
    stats[:] = 0
    stats[:, : L * E] = np.tile(np.where(np.isin(np.arange(E), hot), 400.0, 1.0), L)
    stats[:, L * E : L * (E + 1)] = 8
    stats[:, L * (E + 1) : L * (E + 2)] = live
    stats[:, STEP["remaining"] : STEP["remaining"] + 3] = [1e5, 4, 8]
    stats[:, STEP["applied"]] = -1
    names = ("epoch", "base_ms", "post_ms", "compared", "base", "post")
    for rank, summary in enumerate(steps if isinstance(steps, list) else [steps] * R):
        for name, value in zip(names + ("spread_ms",), summary or (-1, 0, 0, 0, 0, 0, 0)):
            stats[rank, STEP[f"step_{name}"]] = value
    update = d.decide(number)
    moved = len(update.moved)
    d.schedule(number, np.array([[10 + 20 * number, moved, 1.0 * moved, 0]] * R))
    return update


def slow(epoch: int, ms: float, n: int = 20, base: int = 20, spread: float = 0.1) -> tuple:
    """A summary of ``base`` steps before the apply and ``n`` after it, those ``ms`` slower."""
    return (epoch, 40.0, 40.0 + ms, min(n, base), base, n, spread)


def bound(n: int = 20, base: int = 20, spread: float = 0.1, z: float = 3.0) -> float:
    """``z`` SEs of the comparison of such a summary."""
    return z * rt.STEP_QUANTILE_SE * spread * np.sqrt(1.0 / min(n, base) + 1.0 / n)


def home_table() -> np.ndarray:
    return np.array(build_route_tables(HOME, None, E, R * LOCAL).packed(), dtype=np.int32)


def test_steps_after_an_install_slower_than_before_put_the_layouts_back_and_recover() -> None:
    slower_ms = 735.6805
    d = decider()
    install = window(d, 0, -1)
    assert install.moved == [0, 1] and install.gain_ms > 0.0 and not install.keep_baseline
    first = window(d, 1, 0, slow(0, slower_ms, n=10))  # slower once: the next look decides
    assert first.step_check[0] == "slower" and first.reason != "rollback" and d.check is not None
    back = window(d, 2, 0, slow(0, slower_ms))
    assert back.reason == "rollback" and back.moved == [] and not back.copy_items
    assert sorted(back.tables) == [0, 1]
    assert all((table == home_table()).all() for table in back.tables.values())
    assert (d.layout == HOME).all() and back.gain_ms == pytest.approx(slower_ms)
    assert back.step_check[0] == "rollback" and back.step_check[1] == pytest.approx(slower_ms)
    (penalty,) = d.penalties.values()
    # Physical cap: even a 735.68 ms host stall caps at 2x mean predicted gain per layer.
    assert penalty == pytest.approx(install.gain_ms)
    # A short window (below rows_per_expert * E) neither installs nor decays the penalty.
    d.stats[:] = 0
    d.stats[:, : L * E] = 1.0
    d.stats[:, L * E : L * (E + 1)] = 1
    d.stats[:, L * (E + 1) : L * (E + 2)] = 2
    d.stats[:, STEP["remaining"] : STEP["remaining"] + 3] = [1e5, 4, 8]
    d.stats[:, STEP["applied"]] = -1
    short_upd = d.decide(3)
    d.schedule(3, np.array([[70, 0, 0.0, 0]] * R))
    assert short_upd.reason == "no_payback" and list(d.penalties.values()) == [
        pytest.approx(penalty)
    ]
    # Full windows bar immediate thrashing for two windows while decaying 0.5x, then recover on the third.
    for w, expected_p in ((4, 0.5 * penalty), (5, 0.25 * penalty)):
        update = window(d, w, 2, (2, 40.5, 40.5, 20, 20, 20, 0.1))
        assert update.tables == {} and update.reason == "no_payback" and d.check is None
        assert list(d.penalties.values()) == [pytest.approx(expected_p)]
    recovered = window(d, 6, 2, (2, 40.5, 40.5, 20, 20, 20, 0.1))
    assert recovered.reason == "install" and recovered.moved == [0, 1]
    for w in range(7, 20):
        window(d, w, 6, (6, 40.5, 40.5, 20, 20, 20, 0.1))
        if not d.penalties:
            break
    assert d.penalties == {}


def test_mixed_three_bucket_rollback_bars_reinstall_and_retry_uses_unpenalized_miss():
    scales = (
        (64.0, 1.0, 1.0, 0.0, False, 128, True),
        (128.0, 1.0, 1.0, 0.0, False, 128, True),
        (256.0, 1.0, 1.0, 0.0, False, 128, True),
    )
    tm = TimeModel(
        1.0,
        1.0,
        1.0,
        0.5,
        1.0,
        128,
        scales=scales,
        launch_rows=((0.0, 64.0), (64.0, 128.0), (128.0, 256.0)),
    )
    stats = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    cfg = rt.DecisionConfig(GEOMETRY, tm, np.tile(HOME, (L, 1)), 0, 1, 64, copy_ms=0.5, step_z=3.0)
    d = rt._Decider(cfg, stats)
    d.next_forwards = 9
    at = STEP["launch_open"]

    def mixed_win(number: int, live: int, steps=None) -> rt.LayoutUpdate:
        stats[:] = 0
        stats[:, : L * E] = np.tile(np.where(np.isin(np.arange(E), (0, 1)), 450.0, 1.0), L)
        stats[:, L * E : L * (E + 1)] = 9
        stats[:, L * (E + 1) : L * (E + 2)] = live
        stats[:, STEP["remaining"] : STEP["remaining"] + 3] = [1e5, 4, 8]
        stats[:, STEP["applied"]] = -1
        hist = rt.AdaptiveRuntime._launch_range({64.0: 3, 128.0: 3, 256.0: 3})
        packed = (d.open_call, 9, 9, *hist)
        stats[:, at : at + len(packed)] = packed
        names = ("epoch", "base_ms", "post_ms", "compared", "base", "post")
        for rank, summary in enumerate(steps if isinstance(steps, list) else [steps] * R):
            for name, value in zip(names + ("spread_ms",), summary or (-1, 0, 0, 0, 0, 0, 0)):
                stats[rank, STEP[f"step_{name}"]] = value
        upd = d.decide(number)
        moved = len(upd.moved)
        d.schedule(number, np.array([[10 + 20 * number, moved, 1.0 * moved, 0]] * R))
        return upd

    install = mixed_win(0, -1)
    assert install.reason == "install" and install.moved == [0, 1]
    assert mixed_win(1, 0, slow(0, 0.2, n=10)).step_check[0] == "slower"
    back = mixed_win(2, 0, slow(0, 0.2))
    assert back.reason == "rollback" and (d.layout == HOME).all()
    first_penalty = d.penalties[(2, "install")]
    # Identical 3-bucket window immediately after rollback must NOT reinstall.
    assert mixed_win(3, 2, (2, 40.2, 40.2, 20, 20, 20, 0.1)).reason == "no_payback"
    assert mixed_win(4, 2, (2, 40.2, 40.2, 20, 20, 20, 0.1)).reason == "no_payback"
    retry = mixed_win(5, 2, (2, 40.2, 40.2, 20, 20, 20, 0.1))
    assert retry.reason == "install" and retry.gain_ms < install.gain_ms
    # Retry fails with the same slowdown: penalty uses unpenalized prediction, not discounted twice.
    assert mixed_win(6, 5, slow(5, 0.2, n=10)).step_check[0] == "slower"
    back2 = mixed_win(7, 5, slow(5, 0.2))
    assert back2.reason == "rollback"
    assert d.penalties[(2, "install")] == pytest.approx(first_penalty)


def test_an_update_that_installs_one_layer_and_retires_another_checks_both_kinds():
    """A rollback of such an update prices both later installs and later retirements at its bucket
    (penalty), not the installs alone."""
    d = decider()
    replica = HOME.copy()
    replica[np.flatnonzero(HOME < 0)[0]] = 0
    d.layout[0] = replica  # layer 0 holds a replica of expert 0
    before = d.layout.copy(), d.shares.copy()
    d.layout[0], d.layout[1] = HOME, replica  # layer 0 drops it, layer 1 copies one
    update = rt.LayoutUpdate(window=0, moved=[1], tables={0: home_table(), 1: home_table()})
    d.watch(update, before, 0)
    assert d.check.kinds == {(0, "install"), (0, "retire")}
    assert sorted(d.check.restore) == [0, 1]


def test_steps_no_slower_keep_the_install_and_end_the_check():
    d = decider()
    window(d, 0, -1)
    for ms in (-0.5, -0.1):  # faster; or as fast as predicted within the noise, resolved to it
        kept = window(d, 1, 0, slow(0, ms))
        assert kept.reason != "rollback" and kept.step_check[0] == "kept" and d.check is None
        assert not d.penalties and (d.layout != HOME).any()
        d = decider()
        window(d, 0, -1)


def test_slower_once_then_not_keeps_the_install():
    d = decider()
    window(d, 0, -1)
    assert window(d, 1, 0, slow(0, 0.5, n=10)).step_check[0] == "slower"
    kept = window(d, 2, 0, slow(0, -0.2))  # a stall or the end of a batch: one look only
    assert kept.step_check[0] == "kept" and d.check is None and (d.layout != HOME).any()


def test_a_check_waits_for_steps_to_compare_and_ends_when_none_come():
    d = decider()
    window(d, 0, -1)
    assert window(d, 1, 0, slow(0, 0.5, n=2)).step_check is None and d.check is not None
    assert window(d, 2, 0, slow(0, 0.5, n=2)).step_check is None and d.check is None  # stalled
    assert (d.layout != HOME).any()


def test_the_steps_of_tables_not_yet_applied_everywhere_wait():
    d = decider()
    window(d, 0, -1)
    assert window(d, 1, 0, slow(-1, 0.5)).step_check is None and d.check is not None


def test_one_rank_still_on_the_old_tables_holds_the_verdict():
    d = decider()
    window(d, 0, -1)
    # EP rank 1 has not timed the applied tables yet: the check waits, whatever rank 0 timed.
    assert window(d, 1, 0, [slow(0, 0.5), slow(-1, 0.5)]).step_check is None
    assert d.check is not None
    # Both ranks on them: the same timing data gives a verdict.
    assert window(d, 2, 0, [slow(0, 0.5), slow(0, 0.5)]).step_check is not None


def test_later_changes_join_the_check_and_keep_its_baseline():
    d = decider()
    window(d, 0, -1)
    # Window 1: GPU 1's experts hot, the install moves on while the check has no steps yet.
    moved = window(d, 1, 0, slow(0, 0.0, n=0), hot=(4, 5))  # no steps after the apply yet
    assert moved.moved == [0, 1] and moved.keep_baseline and d.check.windows == [0, 1]
    assert window(d, 2, 1, slow(1, 0.6, n=10), hot=(4, 5)).step_check[0] == "slower"
    back = window(d, 3, 1, slow(1, 0.6))
    assert back.reason == "rollback" and (d.layout == HOME).all()


def off_home_gpu(f: float):
    """``solve_shares`` that leaves ``f`` of the rows of each expert with a copy on both GPUs on
    GPU 0's copy (the rest on GPU 1's), and splits the others evenly."""

    def solve(rows, layout, geometry, model=None) -> np.ndarray:
        shares = even_split(rows, layout, geometry)
        gpu = np.arange(len(layout)) // geometry.local_slots
        for expert in np.flatnonzero(np.bincount(layout[layout >= 0]) == 2):
            copies = np.flatnonzero(layout == expert)
            if len(set(gpu[copies])) == 2:
                shares[copies] = np.where(gpu[copies] == 0, f, 1.0 - f)
        return shares

    return solve


def test_a_share_only_publish_restarts_the_steps_the_check_compares(monkeypatch):
    """New tables that move no layer (new shares only) restart the steps after the apply, as a
    change does, and keep the check's baseline: the steps seen before them count, and the next
    look, with fewer steps than the last, is a fresh look rather than a stall that keeps the
    install."""
    d = decider()
    install = window(d, 0, -1)
    assert window(d, 1, 0, slow(0, 0.5, n=10)).step_check[0] == "slower"
    check = d.check
    assert check.seen == 10
    # Window 2's decision solves the shares of the installed layouts again: GPU 0 holds both
    # copies of expert 1, so expert 0's rows gain on GPU 1's copy. Rank 1 has not timed the
    # applied tables yet, so the check gives no verdict in this window.
    layout = d.layout.copy()
    monkeypatch.setattr(rt, "solve_shares", off_home_gpu(0.25))
    share_only = window(d, 2, 0, [slow(0, 0.5, n=12), None])
    monkeypatch.setattr(rt, "solve_shares", even_split)
    assert share_only.reason == "shares_only" and share_only.step_check is None
    assert share_only.moved == [] and not share_only.copy_items and (d.layout == layout).all()
    assert sorted(share_only.tables) == sorted(install.tables) == [0, 1]
    for layer, table in share_only.tables.items():
        assert not np.array_equal(table, install.tables[layer]), layer
    assert share_only.keep_baseline and d.tables_window == 2 and d.check is check
    assert (check.seen, check.counted, check.windows) == (-1, 10, [0])
    # 8 steps after the publish, still slower: the second look in a row that misses rolls back.
    back = window(d, 3, 2, slow(2, 0.5, n=8))
    assert back.reason == "rollback" and back.step_check[0] == "rollback"
    assert (d.layout == HOME).all()


def test_no_check_without_a_step_z():
    d = decider(0.0)
    window(d, 0, -1)
    update = window(d, 1, 0, slow(0, 5.0))
    assert update.reason != "rollback" and d.check is None


def test_step_times_compare_the_steps_of_one_batch_before_and_after_an_apply():
    steps, now = rt.StepTimes(), 0.0
    for key, ms in [(3, 9.0)] * 3 + [(4, 10.0)] * 4 + [(None, 1.0)] + [(4, 10.0)] * 4:
        now += ms / 1e3
        steps.call(now, key)
    # The batch of 3 requests ended: only the steps of 4 count; a step of no steady batch (None)
    # breaks a pair of calls, not the batch.
    assert sorted(steps.post) == [4] and len(steps.post[4]) == 6
    steps.applied(7, keep_baseline=False)
    steps.paused = True
    steps.call(now + 0.05, 4)
    steps.call(now + 0.06, 4)  # an install's copies run: no step counts
    steps.applied(8, keep_baseline=True)  # a later change of the same check keeps the baseline
    now += 0.1
    for _ in range(4):
        now += 0.011
        steps.call(now, 4)
    epoch, base, post, compared, n_base, n_post, spread = steps.summary()
    assert (epoch, n_base, n_post) == (8.0, 6, 3)
    # The base's segment (calls 5-7 and 10-12, halves 5 calls apart) has a trend (flat), carried
    # from its centre (call 8.5) to the post steps' (call 17): the base counts as fewer steps.
    assert compared == pytest.approx(1.0 / (1.0 / 6 + 8.5**2 / (5.0**2 / (1 / 3 + 1 / 3))))
    steps.call(now + 0.01, 5)  # another batch: nothing to compare until it has steps both sides
    assert steps.summary()[3:6] == (0, 0, 0)
    assert base == pytest.approx(10.0) and post == pytest.approx(11.0)
    assert spread == pytest.approx(0.0)


def drifting(steps, now, n, start, slope, jitter=0.0, key=4):
    """``n`` steps of ``key`` requests from ``start`` ms, ``slope`` ms slower each, and
    +-``jitter`` in turn."""
    for i in range(n):
        now += (start + slope * i + (jitter if i % 2 else -jitter)) / 1e3
        steps.call(now, key)
    return now


def test_a_batch_whose_steps_drift_compares_along_its_trend():
    for change in (0.0, 0.5):  # none, or the apply makes every step 0.5 ms slower
        steps, now = rt.StepTimes(), 0.0
        # As KV caches grow: 0.4 ms slower in 40 steps.
        now = drifting(steps, now, 41, 40.0, 0.01, jitter=0.05)
        steps.applied(0, keep_baseline=False)
        now = drifting(steps, now, 41, 40.42 + change, 0.01, jitter=0.05)
        _, base, post, compared, n_base, n_post, spread = steps.summary()
        assert (n_base, n_post) == (40, 40) and compared > 3
        # The steps after are 0.4 ms slower than before by the drift alone: not by the layout.
        assert post - base == pytest.approx(change, abs=0.03)
        # The jitter's spread, not the drift's.
        assert spread == pytest.approx(rt.STEP_SPREAD * 0.05, rel=0.3)


def test_a_step_change_within_the_post_steps_is_not_the_applys():
    def z_slower(at):  # the comparison's slower in its SEs, the steps 0.5 ms slower ``at`` steps on
        steps, now = rt.StepTimes(), 0.0
        now = drifting(steps, now, 41, 40.0, 0.0, jitter=0.05)
        steps.applied(0, keep_baseline=False)
        now = drifting(steps, now, at + 1, 40.0, 0.0, jitter=0.05)
        drifting(steps, now, 40 - at, 40.5, 0.0, jitter=0.05)
        _, base, post, compared, _, n_post, spread = steps.summary()
        se = rt.STEP_QUANTILE_SE * spread * np.sqrt(1.0 / compared + 1.0 / n_post)
        return (post - base) / se

    assert z_slower(0) > 3.0  # at the apply: the layout's
    assert z_slower(8) < 3.0  # most post steps are slower, but from a step change of their own


def test_steps_short_of_the_predicted_gain_roll_back_and_bar_the_shortfall():
    d = decider()
    install = window(d, 0, -1)
    gain = install.gain_ms
    assert gain > bound(spread=0.05) > 0.02  # the install claims more than the noise resolves
    # As fast as before (within the noise): not slower, but short of the predicted gain.
    first = window(d, 1, 0, slow(0, 0.02, n=10, spread=0.05))
    assert first.step_check[0] == "below" and first.reason != "rollback" and d.check is not None
    back = window(d, 2, 0, slow(0, 0.02, spread=0.05))
    assert back.reason == "rollback" and back.step_check[0] == "short" and (d.layout == HOME).all()
    (penalty,) = d.penalties.values()
    assert penalty == pytest.approx((gain + 0.02) / 2, rel=1e-4)  # its miss, as a slowdown's


def test_a_gain_short_of_the_prediction_keeps_the_install_and_prices_the_shortfall():
    d = decider()
    install = window(d, 0, -1)
    kept = window(d, 1, 0, slow(0, -0.05, spread=0.02))  # 0.05 faster, resolved, short of the gain
    assert kept.step_check[0] == "kept_short" and kept.reason != "rollback" and d.check is None
    assert (d.layout != HOME).any()
    (penalty,) = d.penalties.values()
    assert penalty == pytest.approx((install.gain_ms - 0.05 - bound(spread=0.02)) / 2, rel=1e-3)


def test_a_check_ends_after_as_many_steps_as_its_baseline_across_its_changes():
    d = decider()
    window(d, 0, -1)
    wide = 0.4  # a spread at which neither look resolves the predicted gains
    assert window(d, 1, 0, slow(0, 0.0, n=10, spread=wide), hot=(4, 5)).step_check is None
    assert d.check is not None and d.check.windows == [0, 1]
    # 10 steps after the first change and 12 after the second: as many as its 20 base steps.
    ended = window(d, 2, 1, slow(1, 0.0, n=12, spread=wide), hot=(4, 5))
    assert ended.step_check[0] == "kept" and d.check is None
