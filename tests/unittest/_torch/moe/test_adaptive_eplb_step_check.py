# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the check of the step times after an apply against its predicted gain: its rollback,
what it bars, and the batch's own trend it compares along."""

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
MODEL = TimeModel(1.0, 1.0, 1.0, 0.5, 1.0, 128)
HOME = GEOMETRY.home_layout()
STEP = {name: L * (E + 2) + i for i, name in enumerate(rt.FIELDS)}


def even_split(rows, layout, geometry, model=None) -> np.ndarray:
    copies = np.bincount(layout[layout >= 0], minlength=geometry.num_experts)
    return np.where(layout >= 0, 1.0 / copies[np.maximum(layout, 0)], 0.0)


@pytest.fixture(autouse=True)
def shares_by_rows(monkeypatch):
    monkeypatch.setattr(rt, "solve_shares", even_split)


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


@pytest.mark.parametrize("slower_ms", [0.5, 735.6805])
def test_steps_after_an_install_slower_than_before_put_the_layouts_back_and_recover(slower_ms):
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
    at = L * (E + 2) + rt.FIELDS.index("launch_rows_min")

    def mixed_win(number: int, live: int, steps=None) -> rt.LayoutUpdate:
        stats[:] = 0
        stats[:, : L * E] = np.tile(np.where(np.isin(np.arange(E), (0, 1)), 450.0, 1.0), L)
        stats[:, L * E : L * (E + 1)] = 9
        stats[:, L * (E + 1) : L * (E + 2)] = live
        stats[:, STEP["remaining"] : STEP["remaining"] + 3] = [1e5, 4, 8]
        stats[:, STEP["applied"]] = -1
        packed = rt.AdaptiveRuntime._launch_range({64.0: 3, 128.0: 3, 256.0: 3})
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
