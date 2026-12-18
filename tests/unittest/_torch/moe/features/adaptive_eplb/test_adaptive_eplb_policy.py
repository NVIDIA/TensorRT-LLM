# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB placement policy and route tables."""

import importlib.util
import itertools
import math
import pathlib
import random
import unittest
from dataclasses import replace

import numpy as np
import pytest

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
    CostGrowth,
    EvaluationScheduler,
    ExpertGeometry,
    TimeModel,
    active_slots,
    agreed_timings,
    build_route_tables,
    choose_layers_to_install,
    evaluate_gains,
    evaluate_window_gains,
    fixed_install_ms,
    plan_layout,
    price_window_launches,
    slot_rows,
    solve_shares,
)

pytestmark = pytest.mark.cpu_only

GEOMETRY = ExpertGeometry(num_experts=16, num_slots=24, ep_size=4)
MODEL = TimeModel(
    per_active_slot_us=4.645,
    per_extra_tile_us=2.0588531830700743,
    per_row_us=0.008615490581896095,
    hot_slot_extra_tile_us=1.019131452343683,
    scale=0.901323556551518,
    tile_rows=256,
)
# 8 experts on 4 GPUs of 4 slots: expert e is homed on slot 4 * (e // 2) + e % 2, slots 2-3 of
# every GPU are free in the home layout.
SMALL = ExpertGeometry(num_experts=8, num_slots=16, ep_size=4)


def even_shares(layout: np.ndarray) -> np.ndarray:
    """``[L, num_slots]`` shares that split every expert's rows evenly over its copies."""
    shares = np.zeros(layout.shape)
    for row, out in zip(layout, shares):
        active = row >= 0
        out[active] = 1.0 / np.bincount(row[active])[row[active]]
    return shares


# ------------------------------------------------------------------------------------------------
# Time model
# ------------------------------------------------------------------------------------------------


def test_home_layout_and_slot_rows():
    home = [0, 1, 2, 3, -1, -1, 4, 5, 6, 7, -1, -1, 8, 9, 10, 11, -1, -1, 12, 13, 14, 15, -1, -1]
    assert GEOMETRY.home_layout().tolist() == home
    assert MODEL.slope_us == MODEL.scale * (MODEL.per_extra_tile_us / 256 + MODEL.per_row_us)
    layout = np.array(
        [[0, 1, 2, 3, 0, -1, 4, 5, 6, 7, 0, 4, 8, 9, 10, 11, -1, -1, 12, 13, 14, 15, -1, -1]]
    )
    load = np.arange(16, dtype=np.float64)[None, :] * 30.0
    rows = slot_rows(load, layout, even_shares(layout))
    assert rows[0, 5] == 0.0
    assert rows[0, 6] == pytest.approx(4 * 30.0 * 0.5)
    assert rows.sum() == pytest.approx(load.sum())


def test_balanced_time_is_the_floor():
    load = np.array([[600.0] * 16, [50.0] * 8 + [1150.0] * 8])
    layout = np.stack([GEOMETRY.home_layout()] * 2)
    at_home = MODEL.layer_time_us(slot_rows(load, layout, even_shares(layout)), GEOMETRY.ep_size)
    balanced = MODEL.balanced_time_us(load, GEOMETRY)
    assert at_home[0] == balanced[0]
    assert at_home[1] > balanced[1]
    # One layer, 2 GPUs x 2 slots, rows [[300, 0], [10, 20]]: GPU 0 has F=1 slot with rows, Lt=1
    # extra tile, R=300 rows and a hottest slot of H=1 extra tile; GPU 1 has F=2, Lt=0, R=30, H=0.
    one, two = MODEL, np.array([[300.0, 0.0, 10.0, 20.0]])
    gpu0 = one.scale * (
        one.per_active_slot_us * 1
        + one.per_extra_tile_us * 1
        + one.per_row_us * 300
        + one.hot_slot_extra_tile_us * 1
    )
    gpu1 = one.scale * (one.per_active_slot_us * 2 + one.per_row_us * 30)
    assert gpu0 > gpu1
    assert one.layer_time_us(two, 2)[0] == pytest.approx(max(gpu0, gpu1), rel=1e-12)


# ------------------------------------------------------------------------------------------------
# Layout planner
# ------------------------------------------------------------------------------------------------


def _layout(geometry: ExpertGeometry, replicas: dict[int, int] | list) -> np.ndarray:
    layout = geometry.home_layout()
    for slot, expert in dict(replicas).items():
        layout[slot] = expert
    return layout


def _plan(load, current=None, total=None, geometry=SMALL):
    home = geometry.home_layout()
    return plan_layout(
        np.asarray(load, dtype=np.float64),
        geometry,
        home,
        home if current is None else current,
        active_slots(geometry) if total is None else total,
    )


def _check_one_install(plan, geometry: ExpertGeometry, current: np.ndarray) -> None:
    home = geometry.home_layout()
    homes = home >= 0
    assert (plan.layout[homes] == home[homes]).all()
    replica = ~homes & (plan.layout >= 0)
    assert ((plan.layout[replica] == current[replica]) | (current[replica] < 0)).all()
    for expert, row in enumerate(plan.expert_slots):
        assert list(row) == sorted(row)
        assert (plan.layout[list(row)] == expert).all()
    assert sum(len(row) for row in plan.expert_slots) == int((plan.layout >= 0).sum())


def test_first_plan_fills_the_budget_from_the_homes():
    # The budget keeps half the free slots of every GPU free.
    assert active_slots(ExpertGeometry(num_experts=384, num_slots=512, ep_size=32)) == 448
    assert active_slots(SMALL) == 12
    assert active_slots(ExpertGeometry(num_experts=8, num_slots=20, ep_size=4)) == 16
    assert active_slots(ExpertGeometry(num_experts=8, num_slots=8, ep_size=4)) == 8
    rng = np.random.default_rng(7)
    for _ in range(20):
        load = rng.gamma(0.5, 100.0, SMALL.num_experts)
        plan = _plan(load)
        _check_one_install(plan, SMALL, SMALL.home_layout())
        copies = [len(row) for row in plan.expert_slots]
        assert sum(copies) == active_slots(SMALL)
        # Every GPU, not only all of them together, keeps its free slots for the next install.
        replicas = ((plan.layout >= 0) & (SMALL.home_layout() < 0)).reshape(SMALL.ep_size, -1)
        spare = SMALL.local_slots - SMALL.local_experts
        assert replicas.sum(1).max() <= -(-spare // 2), replicas.sum(1).tolist()
        hot_first = np.argsort(-load, kind="stable")
        assert all(copies[a] >= copies[b] for a, b in zip(hot_first, hot_first[1:]))


def test_one_replica_goes_to_the_hottest_expert_and_ties_to_the_larger_id():
    plan = _plan([1.0, 2.0, 1.0, 9.0, 1.0, 1.0, 9.0, 1.0], total=SMALL.num_experts + 1)
    assert [len(row) for row in plan.expert_slots] == [1, 1, 1, 1, 1, 1, 2, 1]
    # Rows that one float32 cannot tell apart are no tie: the planner ranks the float64 rows that
    # the share solver and the gains use.
    plan = _plan([1.0, 1.0, 1.0, 10.0000001, 1.0, 1.0, 10.0, 1.0], total=SMALL.num_experts + 1)
    assert len(plan.expert_slots[3]) == 2 and len(plan.expert_slots[6]) == 1


def test_replica_goes_to_the_least_loaded_gpu_and_ties_to_the_lower_gpu():
    plan = _plan([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0], total=9)
    assert plan.layout.tolist() == _layout(SMALL, {2: 7}).tolist()
    plan = _plan([5.0, 5.0, 1.0, 1.0, 3.0, 3.0, 1.0, 10.0], total=9)
    assert plan.layout.tolist() == _layout(SMALL, {6: 7}).tolist()
    # Every GPU with room holds the expert: a second copy on a GPU.
    plan = _plan([100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert plan.expert_slots[0] == (0, 2, 6, 10, 14)
    assert plan.layout.tolist() == _layout(SMALL, {2: 0, 6: 0, 10: 0, 14: 0}).tolist()


def test_installed_replicas_keep_their_slots():
    current = _layout(SMALL, {7: 7})
    plan = _plan([5.0, 5.0, 1.0, 1.0, 3.0, 3.0, 1.0, 10.0], current=current, total=9)
    assert plan.layout.tolist() == current.tolist()  # on the same GPU
    # GPU 1's free slots both hold replicas, of experts 0 and 4; the plan wants a replica of expert
    # 6 there and finds no free slot, so GPU 1 keeps expert 0's replica (rows per copy tie with
    # expert 4's, smaller id). Every GPU takes one replica, its share; GPU 3, the only GPU with
    # room left, already holds expert 7 and takes its second copy.
    current = _layout(SMALL, {6: 0, 7: 4})
    plan = _plan([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 8.0, 8.0], current=current)
    assert plan.layout.tolist() == _layout(SMALL, {2: 6, 6: 0, 10: 7, 14: 7}).tolist()
    _check_one_install(plan, SMALL, current)


def test_a_kept_replica_keeps_its_slot_when_the_proposal_places_it_elsewhere():
    """At the spare-slot boundary: GPU 0 holds replicas of experts 3 and 4 in slots 3 and 4, and the
    next proposal keeps expert 3 there (in another slot) and adds expert 5. Expert 3 stays in slot
    3 and expert 5 takes the free slot 5, instead of expert 3 counting as a new replica with no
    free slot and losing its copy to expert 4's."""
    geometry = ExpertGeometry(num_experts=6, num_slots=12, ep_size=2)
    first = _plan([0.0, 1.0, 0.0, 2.0, 2.0, 0.0], geometry=geometry)
    assert first.layout[3:6].tolist() == [3, 4, -1]
    second = _plan([2.0, 1.0, 3.0, 3.0, 2.0, 5.0], current=first.layout, geometry=geometry)
    _check_one_install(second, geometry, first.layout)
    assert second.layout[3:6].tolist() == [3, -1, 5]


def test_a_plan_leaves_every_gpu_free_slots_for_the_next_install():
    """A GPU holds at most ceil(spare / 2) replicas, its share of active_slots, so the replicas of
    the next window's hot experts find free slots on every GPU."""
    first = _plan([100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.0])
    replicas = (first.layout >= 0) & (SMALL.home_layout() < 0)
    assert replicas.reshape(SMALL.ep_size, -1).sum(1).tolist() == [1, 1, 1, 1]
    second = _plan([100.0, 100.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], current=first.layout)
    _check_one_install(second, SMALL, first.layout)
    assert [len(second.expert_slots[e]) for e in (0, 1)] == [3, 3]


def test_random_installed_layouts_are_reached_in_one_install():
    geometry = ExpertGeometry(num_experts=48, num_slots=64, ep_size=4)
    home = geometry.home_layout()
    free = np.flatnonzero(home < 0)
    rng = np.random.default_rng(11)
    for _ in range(30):
        current = home.copy()
        taken = rng.choice(free, size=rng.integers(0, len(free) + 1), replace=False)
        current[taken] = rng.integers(0, geometry.num_experts, size=len(taken))
        load = rng.gamma(0.3, 50.0, geometry.num_experts)
        plan = _plan(load, current=current, geometry=geometry)
        _check_one_install(plan, geometry, current)
        assert sum(len(row) for row in plan.expert_slots) <= active_slots(geometry)
        again = _plan(load.tolist(), current=current.tolist(), geometry=geometry)
        assert again.expert_slots == plan.expert_slots


# ------------------------------------------------------------------------------------------------
# Install decisions
# ------------------------------------------------------------------------------------------------


def _gains(load, current, new, new_shares=None):
    current, new, load = np.atleast_2d(current), np.atleast_2d(new), np.atleast_2d(load)
    shares = even_shares(new) if new_shares is None else np.atleast_2d(new_shares)
    return evaluate_gains(load, current, even_shares(current), new, shares, MODEL, GEOMETRY)


def _times(load, layout, shares) -> float:
    rows = slot_rows(np.atleast_2d(load), np.atleast_2d(layout), np.atleast_2d(shares))
    return float(MODEL.layer_time_us(rows, GEOMETRY.ep_size)[0])


def test_evaluate_gains_replica_of_hot_expert_pays():
    home = GEOMETRY.home_layout()
    load = np.full(16, 100.0)
    load[0] = 2000.0
    replicated = home.copy()
    replicated[[4, 10]] = 0  # free slots on GPUs 0 and 1
    gains = _gains(np.stack([load, load]), np.stack([home, home]), np.stack([replicated, home]))
    assert gains.shape == (2,) and gains[0] > 0 and gains[1] == 0.0
    t_cur = _times(load, home, even_shares(home[None])[0])
    assert gains[0] == pytest.approx(
        (t_cur - _times(load, replicated, even_shares(replicated[None])[0])) / 1e3
    )
    # The new layout is priced at its own shares: an install applies them together.
    solved = even_shares(replicated[None])[0]
    solved[[0, 4, 10]] = [0.3, 0.2, 0.5]
    t_solved = _times(load, replicated, solved)
    assert _gains(load, home, replicated, solved)[0] == pytest.approx((t_cur - t_solved) / 1e3)
    empty = np.zeros((0, GEOMETRY.num_slots), dtype=np.int64)
    assert _gains(np.zeros((0, 16)), empty, empty).shape == (0,)
    a, b = np.stack([home, replicated]), np.stack([replicated, home])  # a replica pays route_us
    args = (np.stack([load] * 2), a, even_shares(a), b, even_shares(b))
    got = evaluate_gains(*args, replace(MODEL, route_us=7.0), GEOMETRY)
    assert got == pytest.approx([gains[0] - 7e-3, 7e-3 - gains[0]])


def test_choose_layers_to_install():
    gains = {1: 0.05, 2: 0.02, 3: 0.001, 4: 0.03}
    assert choose_layers_to_install(gains, 100.0, dict.fromkeys(gains, 0.5)) == [1, 4, 2]
    assert choose_layers_to_install(gains, None, dict.fromkeys(gains, 0.5)) == []
    assert choose_layers_to_install({1: 0.05, 2: 0.05}, 100.0, {1: 4.9, 2: 4.9}) == [1, 2]
    assert choose_layers_to_install({1: 0.05, 2: 0.05}, 100.0, {1: 5.0, 2: 5.0}) == []
    assert choose_layers_to_install({1: 0.06, 2: 0.05}, 100.0, {1: 6.5, 2: 4.0}) == [2]


def test_group_readings_copy_and_apply():
    rank0 = [(10, 2, 1.0), (20, 3, 2.0), (30, 1, 0.5)]
    rank1 = [(10, 2, 1.5), (20, 3, 1.0)]
    common = agreed_timings([rank0, rank1])
    assert common == [(10, 2, 1.5), (20, 3, 2.0)]
    assert fixed_install_ms([(10, 2, 1.0), (20, 2, 1.2)]) is None
    assert fixed_install_ms([(10, 2, 3.0), (20, 4, 5.0)]) == pytest.approx(1.0)
    assert fixed_install_ms([(10, 2, 0.2), (20, 4, 1.0)]) == 0.0
    with pytest.raises(ValueError):
        agreed_timings([rank0, [(10, 3, 1.0)]])


def test_evaluation_scheduler_cost_growth_and_plan():
    tracker = EvaluationScheduler(MODEL, GEOMETRY)
    layers = [3, 5]
    layout = np.stack([GEOMETRY.home_layout()] * 2)
    shares = even_shares(layout)
    flat = np.full((2, 16), 100.0)
    skew = flat.copy()
    skew[:, 0] = 1000.0
    assert tracker.read_cost([], flat[:0], layout[:0], shares[:0], 5) is None
    assert tracker.read_cost(layers, flat, layout, shares, 10) == CostGrowth(None, 0, 0)
    first = tracker.read_cost(layers, skew, layout, shares, 30)
    balanced = MODEL.balanced_time_us(skew, GEOMETRY)
    cost = (MODEL.layer_time_us(slot_rows(skew, layout, shares), 4) - balanced).sum() / 1e3
    assert (first.layers, first.interval) == (2, 20) and first.rate == pytest.approx(cost / 20)
    # The same shape at twice the rows is no drift of the configuration's cost.
    assert tracker.read_cost(layers, skew * 2.0, layout, shares, 40) == CostGrowth(0.0, 2, 10)
    no_rate = tracker.plan(31, 29, 4, [], [], CostGrowth(None, 0, 0), None)
    assert (no_rate.interval, no_rate.open_after) == (7, 1)
    growth = CostGrowth(1e-4, 1, 1)
    plan = tracker.plan(31, 29, 4, [2.0, 0.5, 1.0], [(1, 2, 3.0), (2, 4, 5.0)], growth, None)
    # sqrt(2 * fixed / rate) calls: the median copy 1.0 ms and the install intercept 1.0 ms.
    assert (plan.interval, plan.open_after) == (200, 194)
    # A falling cost keeps the last rising rate; the steps left cap the interval.
    capped = tracker.plan(31, 29, 4, [1.0], [], CostGrowth(-1.0, 1, 1), 50.5)
    assert (capped.interval, capped.open_after) == (51, 45)
    kept = tracker.plan(31, 29, 4, [1.0], [], CostGrowth(-1.0, 1, 1), None)
    assert kept.interval == math.ceil(math.sqrt(2 * 1.0 / 1e-4))
    # No layer read this window: the interval stays at its floor whatever was learnt before.
    unread = tracker.plan(31, 29, 4, [1.0], [], None, None)
    assert unread.interval == 7
    # An even number of snapshot times: their median is the mean of the middle two.
    even = tracker.plan(31, 29, 4, [1.0, 3.0], [], CostGrowth(1e-4, 1, 1), None)
    assert even.interval == math.ceil(math.sqrt(2 * 2.0 / 1e-4))


def test_rate_floor_follows_the_reading_interval():
    tracker = EvaluationScheduler(MODEL, GEOMETRY)
    per_call = 3 * MODEL.slope_us / 1e3
    assert tracker.min_resolvable_rate(3, 1) == per_call
    assert tracker.min_resolvable_rate(3, 20) == per_call / 20
    # Between the floor of one call and that of the reading's 20 calls: resolved.
    resolved = tracker.plan(10, 10, 2, [1.0], [], CostGrowth(per_call / 2, 3, 20), None)
    assert resolved.interval == math.ceil(math.sqrt(2 * 1.0 / (per_call / 2)))
    # Below the floor of the reading's interval: the last resolved rate stays.
    kept = tracker.plan(20, 20, 2, [1.0], [], CostGrowth(per_call / 40, 3, 20), None)
    assert kept.interval == resolved.interval
    # A negative rate reading is no rate at all (a tracker that has learnt nothing yet).
    fresh = EvaluationScheduler(MODEL, GEOMETRY)
    assert fresh.plan(5, 5, 2, [1.0], [], CostGrowth(-0.5, 1, 1), None).interval == 3


def test_a_step_takes_the_costs_of_the_bucket_it_pads_to():
    buckets = ((40.0, 0.8, 5.0, 1.5, True), (160.0, 1.1, 0.0, 2.0, False))
    at = [TimeModel(1.0, 2.0, 3.0, 4.0, 1.0, 8, buckets).at(r) for r in (1, 40, 41, 160, 1e6)]
    want = [buckets[0][1:]] * 2 + [buckets[1][1:]] * 3
    assert [(m.scale, m.per_active_slot_us, m.route_us, m.time_shares) for m in at] == want
    assert at[2].scales == () and at[2].at(1.0).scale == 1.1
    # A bucket of its own tile rows prices a tile at them: a tile costs its rows.
    own = TimeModel(1.0, 2.0, 3.0, 4.0, 1.0, 8, ((40.0, 0.8, 5.0, 1.5, True, 16),)).at(1)
    assert (own.tile_rows, own.per_extra_tile_us, own.hot_slot_extra_tile_us) == (16, 4.0, 8.0)
    assert (
        own.trusted
        and not TimeModel(1, 2, 3, 4, 1, 8, ((40, 1, 5, 0, True, 8, False),)).at(1).trusted
    )


@pytest.mark.parametrize(
    ("launches", "bounds", "launch_rows", "second_trusted", "want_reason", "want_buckets"),
    [
        (
            [(40.0, 6.0), (160.0, 2.0)],
            (40.0, 160.0),
            ((0.0, 64.0), (64.0, 256.0)),
            True,
            None,
            [0, 1],
        ),
        (
            [(72.0, 4.0)],
            (72.0, 72.0),
            ((0.0, 64.0), (96.0, 256.0)),
            True,
            "no_kernel_calibration",
            [],
        ),
        (
            [(40.0, 3.0), (160.0, 1.0)],
            (40.0, 160.0),
            ((0.0, 64.0), (64.0, 256.0)),
            False,
            "untrusted_calibration",
            [],
        ),
        (
            [(300.0, 2.0)],
            (300.0, 300.0),
            ((0.0, 64.0), (64.0, 256.0)),
            True,
            "beyond_calibration",
            [],
        ),
        ([], (40.0, 160.0), ((0.0, 64.0), (64.0, 256.0)), True, "mixed_buckets", []),
        ([(40.0, 4.0)], (40.0, 40.0), ((0.0, 64.0), (64.0, 256.0)), True, None, [0]),
        ([(256.0, 4.0)], (256.0, 256.0), ((0.0, 64.0), (64.0, 256.0)), True, None, [1]),
    ],
)
def test_price_window_launches_and_weighted_gains(
    launches, bounds, launch_rows, second_trusted, want_reason, want_buckets
):
    """Per-forward launch counts weight calibrated buckets when all active buckets are trusted,
    distinguish an uncalibrated kernel from a failed hold-out check, and price a full-bucket launch
    (attention TP) on the bucket calibrated on that kernel."""
    scales = (
        (40.0, 1.0, 5.0, 0.0, False, 256, True),
        (160.0, 3.0, 5.0, 0.0, False, 256, second_trusted),
    )
    model = replace(MODEL, scales=scales, launch_rows=launch_rows)
    pricing = price_window_launches(launches, bounds, 40.0, model)
    assert pricing.reason == want_reason
    assert [b for b, *_ in pricing.buckets] == want_buckets
    if want_reason is not None:
        return
    home = GEOMETRY.home_layout()[None]
    replicated = home.copy()
    replicated[0, [4, 10]] = 0
    load = np.full((1, 16), 80.0)
    load[0, 0] = 1600.0
    sh_h, sh_r = even_shares(home), even_shares(replicated)
    got = evaluate_window_gains(load, home, sh_h, replicated, sh_r, pricing.buckets, GEOMETRY)
    if len(want_buckets) == 1:
        (b_idx,) = want_buckets
        assert pricing.buckets[0][2] == 1.0 and pricing.primary_bucket == b_idx
        assert pricing.primary_scale == 1.0
        ref = evaluate_gains(
            load, home, sh_h, replicated, sh_r, model.bucket_model(b_idx), GEOMETRY
        )
        assert got.tobytes() == ref.tobytes()
    else:
        assert [w for _, _, w, *_ in pricing.buckets] == pytest.approx([0.75, 0.25])
        assert [s for *_, s in pricing.buckets] == pytest.approx([40.0 / 70.0, 160.0 / 70.0])
        assert pricing.primary_bucket == 0 and pricing.primary_scale == pytest.approx(40.0 / 70.0)
        g0 = evaluate_gains(
            load * (40.0 / 70.0), home, sh_h, replicated, sh_r, model.bucket_model(0), GEOMETRY
        )
        g1 = evaluate_gains(
            load * (160.0 / 70.0), home, sh_h, replicated, sh_r, model.bucket_model(1), GEOMETRY
        )
        assert got == pytest.approx(0.75 * g0 + 0.25 * g1)


def test_mixed_bucket_load_scaling_prevents_sign_reversal_and_unhinted_picks_trusted_fit():
    ep32 = ExpertGeometry(384, 512, 32)
    home = ep32.home_layout()[None]
    plan = plan_layout(np.r_[80.0, np.full(383, 4.0)], ep32, home[0], home[0], 385)
    rep = plan.layout[None]
    sh_h, sh_r = even_shares(home), even_shares(rep)
    tm = TimeModel(
        per_active_slot_us=3.0,
        per_extra_tile_us=3.0,
        per_row_us=0.0,
        hot_slot_extra_tile_us=2.0,
        scale=1.0,
        tile_rows=64,
        scales=(
            (32.0, 1.0, 3.0, 0.25, False, 64, True),
            (128.0, 1.0, 3.0, 0.25, False, 64, True),
        ),
        launch_rows=((0.0, 64.0), (64.0, 256.0)),
    )
    load_4 = np.r_[40.0, np.full(383, 2.0)][None]
    load_12 = 3.0 * load_4
    load_mean = 0.5 * (load_4 + load_12)
    g4 = evaluate_gains(load_4, home, sh_h, rep, sh_r, tm.bucket_model(0), ep32)[0] * 1e3
    g12 = evaluate_gains(load_12, home, sh_h, rep, sh_r, tm.bucket_model(1), ep32)[0] * 1e3
    assert (g4, g12) == pytest.approx((-3.25, 1.75))
    pricing = price_window_launches([(32.0, 10.0), (96.0, 10.0)], (32.0, 96.0), 64.0, tm)
    got_us = evaluate_window_gains(load_mean, home, sh_h, rep, sh_r, pricing.buckets, ep32)[0] * 1e3
    assert got_us == pytest.approx(-0.75)

    # Unhinted Attention TP on a shared 256-token rung (1536 max rows): selects fit by actual rows.
    tp_tm = replace(
        tm,
        scales=(
            (96.0, 1.0, 3.0, 0.0, False, 64, True),
            (768.0, 2.0, 3.0, 0.0, False, 64, False),
        ),
        launch_rows=((0.0, 1536.0), (0.0, 1536.0)),
    )
    ok_16 = price_window_launches([(1536.0, 8.0)], (1536.0, 1536.0), 96.0, tp_tm, unhinted=True)
    assert ok_16.reason is None and ok_16.primary_bucket == 0
    bad_128 = price_window_launches([(1536.0, 8.0)], (1536.0, 1536.0), 768.0, tp_tm, unhinted=True)
    assert bad_128.reason == "untrusted_calibration"
    split = price_window_launches([(1536.0, 8.0)], (1536.0, 1536.0), 3072.0, tp_tm, unhinted=True)
    assert split.reason == "beyond_calibration"


# ------ Share solver (was test_adaptive_eplb_shares.py) -------------------------------------------


def _random_case(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A home layout with every free slot holding a random expert, and lognormal rows."""
    layout = GEOMETRY.home_layout()
    free = np.flatnonzero(layout < 0)
    layout[free] = rng.integers(0, GEOMETRY.num_experts, size=free.size)
    rows = rng.lognormal(mean=math.log(rng.choice([8.0, 64.0, 512.0])), sigma=1.0, size=16)
    rows[rng.random(16) < 0.15] = 0.0
    return rows, layout


def _gpu_rows(rows, layout, shares, geometry=GEOMETRY) -> np.ndarray:
    """Rows of every GPU: the sum of the rows of its slots."""
    per_slot = slot_rows(rows[None], layout[None], shares[None])[0]
    return per_slot.reshape(geometry.ep_size, -1).sum(1)


@pytest.mark.parametrize("seed", range(40))
def test_shares_split_every_expert_and_beat_even_shares(seed):
    rows, layout = _random_case(np.random.default_rng(seed))
    shares = solve_shares(rows, layout, GEOMETRY)
    assert shares.shape == (24,) and shares.dtype == np.float64
    assert np.all(np.isfinite(shares)) and np.all(shares >= 0.0)
    assert np.all(shares[layout < 0] == 0.0)
    for expert in range(GEOMETRY.num_experts):
        own = shares[layout == expert]
        assert math.fsum(own) == pytest.approx(1.0, abs=1e-9)
        if own.size == 1:
            assert own[0] == 1.0
    even = even_shares(layout[None])[0]
    assert _gpu_rows(rows, layout, shares).max() <= _gpu_rows(rows, layout, even).max() * (1 + 1e-9)


def test_a_free_slot_gets_no_share():
    """A layout with one replica and free slots left (``_random_case`` fills every free slot)."""
    layout = GEOMETRY.home_layout()
    free = np.flatnonzero(layout < 0)
    layout[free[0]] = 0  # a replica of the hot expert 0
    rows = np.full(16, 64.0)
    rows[0] = 512.0
    shares = solve_shares(rows, layout, GEOMETRY)
    assert shares[free[1]] == 0.0 and np.all(shares[layout < 0] == 0.0)
    assert math.fsum(shares[layout == 0]) == pytest.approx(1.0, abs=1e-9)


def test_shares_of_a_large_finite_load_stay_finite():
    """The solver takes any finite load: the shares of rows near the float64 range are a fraction
    of each expert's rows, normalized before any product with them (which would overflow)."""
    geometry = ExpertGeometry(num_experts=2, num_slots=4, ep_size=2)
    layout = np.array([0, 1, 0, -1])
    shares = solve_shares(np.array([1e200, 1e200]), layout, geometry)
    assert np.all(np.isfinite(shares)) and np.all(shares >= 0.0)
    assert math.fsum(shares[layout == 0]) == pytest.approx(1.0, abs=1e-9)
    assert shares[1] == 1.0 and shares[3] == 0.0


@pytest.mark.parametrize("seed", range(20))
def test_shares_reach_the_grid_optimum(seed):
    """Brute force over shares in steps of 1/16 of every replicated expert of a small layer."""
    geometry = ExpertGeometry(num_experts=4, num_slots=6, ep_size=2)
    rng = np.random.default_rng(seed)
    layout = geometry.home_layout()
    free = np.flatnonzero(layout < 0)
    layout[free] = rng.integers(0, geometry.num_experts, size=free.size)
    rows = rng.lognormal(mean=math.log(100.0), sigma=1.0, size=4)
    replicated = [np.flatnonzero(layout == e) for e in range(4) if np.sum(layout == e) > 1]
    splits = [
        [c for c in itertools.product(range(17), repeat=slots.size) if sum(c) == 16]
        for slots in replicated
    ]
    best = math.inf
    for choice in itertools.product(*splits):
        shares = even_shares(layout[None])[0]
        for slots, split in zip(replicated, choice):
            shares[slots] = np.array(split) / 16.0
        best = min(best, _gpu_rows(rows, layout, shares, geometry).max())
    solved = solve_shares(rows, layout, geometry)
    # The solver's bisection stops at a share error of about 1e-9, so a relative 1e-8.
    assert _gpu_rows(rows, layout, solved, geometry).max() <= best * (1 + 1e-8)


def test_shares_balance_the_gpus_of_a_hot_expert_and_are_deterministic():
    layout = GEOMETRY.home_layout()
    layout[10] = 0  # a copy of expert 0 (home GPU 0) on GPU 1
    rows = np.full(16, 40.0)
    rows[0] = 3000.0
    gpu = _gpu_rows(rows, layout, solve_shares(rows, layout, GEOMETRY))
    # GPUs 0 and 1 carry 3000 + 3 x 40 + 4 x 40 rows between them, split evenly.
    assert gpu[0] == pytest.approx(1640.0, rel=1e-8) and gpu[1] == pytest.approx(1640.0, rel=1e-8)
    rows, layout = _random_case(np.random.default_rng(7))
    rows_copy, layout_copy = rows.copy(), layout.copy()
    first = solve_shares(rows, layout, GEOMETRY)
    second = solve_shares(rows, layout, GEOMETRY)
    assert first.tobytes() == second.tobytes()
    assert np.array_equal(rows, rows_copy) and np.array_equal(layout, layout_copy)


def test_time_shares_stop_a_replica_whose_read_outweighs_its_rows():
    layout = GEOMETRY.home_layout()
    layout[10] = 0  # a copy of expert 0 (home GPU 0) on GPU 1
    rows = np.full(16, 40.0)
    rows[0] = 100.0  # by rows GPU 1 takes some; by time its copy's read costs more than they do
    by_rows = solve_shares(rows, layout, GEOMETRY, replace(MODEL, time_shares=False))
    assert by_rows.tobytes() == solve_shares(rows, layout, GEOMETRY).tobytes() and by_rows[10] > 0
    by_time = solve_shares(rows, layout, GEOMETRY, replace(MODEL, time_shares=True))
    assert by_time[layout == 0].tolist() == [1.0, 0.0]


def test_shares_refuse_invalid_inputs():
    rows, layout = _random_case(np.random.default_rng(3))
    rows[0] = 5.0
    solve_shares(rows, layout, GEOMETRY)

    def put(array, where, value):
        changed = array.copy()
        changed[where] = value
        return changed

    invalid = [
        (rows[:-1], layout),
        (rows, layout.astype(np.float64)),
        (put(rows, 3, math.nan), layout),
    ]
    invalid += [(put(rows, 3, math.inf), layout), (rows, put(layout, 5, -2))]
    # The last: expert 0 has rows but no slot.
    invalid += [(rows, put(layout, 5, GEOMETRY.num_experts)), (rows, put(layout, layout == 0, -1))]
    for bad_rows, bad_layout in invalid:
        with pytest.raises(ValueError):
            solve_shares(bad_rows, bad_layout, GEOMETRY)
    with pytest.raises(RuntimeError, match="divide evenly"):
        solve_shares(rows, layout[:-1], GEOMETRY)
    with pytest.raises(ValueError, match="costs"):
        solve_shares(rows, layout, GEOMETRY, replace(MODEL, per_row_us=-1.0, time_shares=True))


# Router route tables


_SPEC = importlib.util.spec_from_file_location(
    "router_route",
    pathlib.Path(__file__).resolve().parents[2] / "adaptive_eplb_router_reference.py",
)
rr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rr)

Q32 = 1 << 32
MAX = Q32 - 1


def build_tables(expert_slots, shares, num_experts, num_slots):
    """policy.build_route_tables over the layout ``expert_slots`` give."""
    layout = [-1] * num_slots
    for expert, copies in enumerate(expert_slots):
        for slot in copies:
            layout[slot] = expert
    return build_route_tables(layout, shares, num_experts, num_slots)


def random_layout(rng, num_experts=24, ep=4, local=8, zero_one=0.3):
    """A layout with every expert at home and replicas on free slots; shares with 0/1 copies."""
    per = num_experts // ep
    num_slots = ep * local
    expert_slots = [[(e // per) * local + e % per] for e in range(num_experts)]
    free = [s for s in range(num_slots) if s % local >= per]
    rng.shuffle(free)
    for s in free[: len(free) // 2]:
        expert_slots[rng.randrange(num_experts)].append(s)
    shares = [0.0] * num_slots
    for copies in expert_slots:
        if len(copies) > 1 and rng.random() < zero_one:
            hot = rng.randrange(len(copies))
            for k, s in enumerate(copies):
                shares[s] = 1.0 if k == hot else 0.0
        else:
            for s in copies:
                shares[s] = rng.random()
    return expert_slots, shares, num_experts, num_slots


class RouterRouteTest(unittest.TestCase):
    def test_copy_shares_are_the_q32_shares_and_honor_zero_and_one(self):
        rng = random.Random(7)
        for _ in range(200):
            expert_slots, shares, e, s = random_layout(rng)
            counts, starts, slots, cumulative = build_tables(expert_slots, shares, e, s)
            for x in range(e):
                c, st = counts[x], starts[x]
                cum = cumulative[st : st + c]
                widths = rr.copy_shares(c, cum)
                self.assertEqual(sum(widths), Q32)
                weights = [shares[slots[st + k]] for k in range(c)]
                for k in range(c):
                    # Every point of a copy's range goes to it, the neighbours' to them.
                    lo = sum(widths[:k])
                    if widths[k]:
                        self.assertEqual(rr.copy_of(lo, c, cum), k)
                        self.assertEqual(rr.copy_of(lo + widths[k] - 1, c, cum), k)
                    if weights[k] == 0.0 and sum(weights) > 0:
                        self.assertEqual(widths[k], 0, "a share of 0 takes no point")
                    if weights[k] == 1.0 and sum(weights) == 1.0:
                        self.assertEqual(widths[k], Q32, "a share of 1 takes every point")
                        for p in (0, MAX, rng.randrange(Q32)):
                            self.assertEqual(rr.copy_of(p, c, cum), k)

    def test_an_exact_fractional_bound_splits_the_points_at_it(self):
        """Shares 1 and 3: the first copy's bound is exactly 2^30, the point just below it takes the
        first copy and the point at it the second; a bound of 2^32 - 1 keeps even the last point."""
        cum = build_tables([[0, 1]], [1.0, 3.0], 1, 2)[3]
        self.assertEqual(cum[0], 1 << 30)
        self.assertEqual(rr.copy_of((1 << 30) - 1, 2, cum), 0)
        self.assertEqual(rr.copy_of(1 << 30, 2, cum), 1)
        tiny = build_tables([[0, 1]], [1.0, Q32 - 1], 1, 2)[3]
        self.assertEqual(tiny[0], 1)
        self.assertEqual(rr.copy_of(0, 2, tiny), 0)
        self.assertEqual(rr.copy_of(1, 2, tiny), 1)
        full = build_tables([[0, 1]], [1.0, 0.0], 1, 2)[3]
        self.assertEqual(full[0], MAX)
        self.assertEqual(rr.copy_of(MAX, 2, full), 0)

    def test_realized_split_error_is_bounded(self):
        """(c): rows of each copy against its share over random tokens of one rank's bucket."""
        rng = random.Random(5)
        for tokens in (8, 32, 64, 128, 256):
            errors = []
            for _ in range(300):
                copies = rng.randrange(2, 5)
                weights = [rng.random() for _ in range(copies)]
                if rng.random() < 0.3:
                    weights = [1.0 if k == 0 else 0.0 for k in range(copies)]
                expert_slots = [list(range(copies))]
                shares = weights + [0.0] * 4
                cum = build_tables(expert_slots, shares, 1, copies + 4)[3][:copies]
                picks = sorted(rng.sample(range(tokens), rng.randrange(1, tokens + 1)))
                ep_rank = rng.randrange(32)
                got = [0] * copies
                for t in picks:
                    got[rr.copy_of(rr.point(0, t, ep_rank), copies, cum)] += 1
                total = sum(weights)
                for k in range(copies):
                    errors.append(abs(got[k] - len(picks) * weights[k] / total))
                    if weights[k] == 0.0:
                        self.assertEqual(got[k], 0)
            # A copy is off its share by at most a few rows at every bucket size.
            self.assertLessEqual(max(errors), max(4.0, 0.2 * tokens), tokens)
