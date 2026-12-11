# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The live per-rank step timer of the GenSeatADPRouter best fit.

``TLLM_ADP_GEN_ROUTER_PLACE=bestfit`` runs the best fit with the per-rank offsets
of ``RankStepTimer`` (``bf_rank_timer``, fixed slope). The replay digest pins the
decisions of the best fit at its code defaults (order, timer, EWMA weight and
model coefficients); the other tests check the offsets, the timer ring, rank
agreement and the fit gate.
"""

import hashlib
import random

import pytest
from test_adp_gen_seat_router_bestfit import (
    _bf,
    _FakeProbe,
    _ids,
    _item,
    _pre_connector_payload,
    _random_items,
    _random_states,
    _Req,
    _router,
    _state,
)

from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_ROUTER_ENV,
    GEN_ROUTER_PLACE_ENV,
    GenSeatRankState,
    GenSeatRouterConfig,
    GenSeatTail,
    RankStepTimer,
    parse_gen_seat_router_config,
    rank_offsets,
)

pytestmark = pytest.mark.cpu_only


# --------------------------------------------------------------------------
# The default best fit on a replay
# --------------------------------------------------------------------------
#: blake2b of ``_bestfit_replay_digest``: the decisions of the best fit at the
#: ``GenSeatRouterConfig`` defaults (joint order, the rank timer, its EWMA weight,
#: the fixed slope and the model coefficients).
_BESTFIT_REPLAY_DIGEST = "6b66b43441ca968d668ee8c7cc371694"


def _bestfit_replay_digest(num_rounds=400, **cfg):
    """Seeded rounds of 16 ranks whose tails carry a rank-timer pair; the digest
    covers the payloads and the decisions (assignments, expected, deferred,
    starvation guard), not the decision hash."""
    rng = random.Random(20261128)
    num_ranks = 16
    probe = _FakeProbe()
    router = _router(
        size=num_ranks,
        probe=probe,
        log_every=0,
        starve_rounds=8,
        cost_a_ms=0.07,
        cost_b_ms_per_mtok=2.82,
        place="bestfit",
        **cfg,
    )
    h = hashlib.blake2b(digest_size=16)
    next_id = 0
    for _ in range(num_rounds):
        items = _random_items(rng, next_id, rng.randint(0, 40), dp_ranks=num_ranks)
        next_id += len(items)
        states = _random_states(rng, num_ranks, probe, mbs=32)
        for s in states:
            timed = rng.random() < 0.9
            us = rng.randint(8_000, 14_000) if timed else 0
            s.tail.profile = [us, rng.randint(0, 3_000_000) if timed else 0]
        payloads = [s.serialize() for s in states]
        states = [GenSeatRankState.deserialize(p) for p in payloads]
        assignments, expected, deferred = router.route_requests(states, items, 32)
        h.update(
            repr(
                (
                    [_pre_connector_payload(p) for p in payloads],
                    _ids(assignments),
                    expected,
                    [d.id for d in deferred],
                    router._guard,
                )
            ).encode()
        )
    return h.hexdigest()


def test_the_default_best_fit_decisions_are_unchanged_on_a_replay():
    cfg = parse_gen_seat_router_config({GEN_ROUTER_ENV: "late3", GEN_ROUTER_PLACE_ENV: "bestfit"})
    assert cfg.bestfit and cfg.bf_rank_timer == 6
    assert _bestfit_replay_digest() == _BESTFIT_REPLAY_DIGEST


# --------------------------------------------------------------------------
# Invariants: rank agreement and the fit gate
# --------------------------------------------------------------------------
def test_timed_best_fit_every_rank_takes_identical_decisions():
    num_ranks = 16
    rng = random.Random(100)
    routers = [
        _bf(rank=r, size=num_ranks, check=True, log_every=0, bf_rank_timer=6)
        for r in range(num_ranks)
    ]
    probe = _FakeProbe()
    next_id = 0
    for _ in range(150):
        items = _random_items(rng, next_id, rng.randint(0, 40), dp_ranks=num_ranks)
        next_id += len(items)
        states = _random_states(
            rng,
            num_ranks,
            probe,
            mbs=32,
            prev_hash=routers[0]._last_hash,
            horizons=1,
        )
        outs = [r.route_requests(states, items, 32) for r in routers]
        ref_assign, ref_expected, ref_deferred = outs[0]
        for assign, expected, deferred in outs[1:]:
            assert _ids(assign) == _ids(ref_assign)
            assert expected == ref_expected
            assert [d.id for d in deferred] == [d.id for d in ref_deferred]
        assert len({r._last_hash for r in routers}) == 1
        placed = [i for v in _ids(ref_assign).values() for i in v]
        assert sorted(placed + [d.id for d in ref_deferred]) == [it.id for it in items]
        assert all(len(ref_assign[r]) + s.num_active_requests <= 32 for r, s in enumerate(states))


def test_timed_best_fit_every_placement_is_a_fit_gate_admission():
    num_ranks = 16
    rng = random.Random(7)
    router = _bf(size=num_ranks, log_every=0, bf_rank_timer=6)
    probe = router.probe
    for rnd in range(150):
        items = _random_items(rng, rnd * 100, rng.randint(1, 30))
        states = _random_states(rng, num_ranks, probe, mbs=24, horizons=1)
        used = [[u + p for u, p in zip(s.tail.used, s.tail.promised)] for s in states]
        count = [s.num_active_requests for s in states]
        assignments, _, deferred = router.route_requests(states, items, 24)
        for r, placed_here in assignments.items():
            for it in placed_here:
                need = list(probe.need(it.request.num_input_tokens))
                assert not states[r].tail.residents_without_cache
                assert count[r] < 24
                assert probe.gate.decide(used[r], need, probe.totals).admit
                used[r] = [u + n for u, n in zip(used[r], need)]
                count[r] += 1


# --------------------------------------------------------------------------
# Live per-rank timer
# --------------------------------------------------------------------------
def _timed_tails(points):
    """One tail per (pre-dispatch ms, KV tokens); ms 0 = no sample."""
    return [
        GenSeatTail(used=[0], total=[1], promised=[0], profile=[int(ms * 1000), int(kv)])
        for ms, kv in points
    ]


def test_rank_offsets_without_kv_spread_are_ms_minus_the_mean():
    # Warm-up samples only: every rank at the same KV, so the slope has no effect.
    cfg = GenSeatRouterConfig(place="bestfit", bf_rank_timer=4)
    off = rank_offsets(cfg, _timed_tails([(10.0, 0), (10.3, 0), (9.9, 0), (9.8, 0)]))
    assert off == pytest.approx([0.0, 0.3, -0.1, -0.2], abs=1e-6)


def test_rank_offsets_need_enough_timed_ranks_and_are_clipped():
    cfg = GenSeatRouterConfig(place="bestfit", bf_rank_timer=4)
    few = rank_offsets(cfg, _timed_tails([(10, 0), (11, 0), (0, 0), (0, 0), (0, 0)]))
    assert few == [0, 0, 0, 0, 0]
    big = rank_offsets(cfg, _timed_tails([(10, 0), (10, 0), (10, 0), (10, 0), (30, 0)]))
    # Mean 14 ms: rank 4's +16 and the others' -4 are clipped to +-2 ms.
    assert big == pytest.approx([-2.0, -2.0, -2.0, -2.0, 2.0])
    off = rank_offsets(
        GenSeatRouterConfig(place="bestfit", bf_rank_timer=0), _timed_tails([(10, 0)] * 5)
    )
    assert off == [0.0] * 5


def test_rank_timer_pair_rides_the_profile_and_is_checked():
    router = _bf(size=2, bf_rank_timer=4)
    # No timer armed (no model): the rank publishes [0, 0].
    assert router.create_rank_state([], []).tail.profile == [0, 0]
    t = _FakeProbe().totals
    bad = [_state(r, [0] * 3, t) for r in range(2)]
    with pytest.raises(ValueError, match="rank timer"):
        router.route_requests(bad, [_item(1, 10)], 16)
    good = [_state(r, [0] * 3, t, profile=[0, 0]) for r in range(2)]
    a, _, _ = router.route_requests(good, [_item(1, 10)], 16)
    assert sum(len(v) for v in a.values()) == 1


def test_rank_timer_offsets_steer_placement():
    t = _FakeProbe().totals
    router = _bf(size=4, bf_rank_timer=4)
    # Equal counts and KV; rank 1 times 0.5 ms slower than the others.
    states = [
        _state(
            r,
            [0] * 3,
            t,
            count=4,
            kv=1_000_000,
            profile=[int((10 + 0.5 * (r == 1)) * 1000), 1_000_000],
        )
        for r in range(4)
    ]
    for k in range(4):
        a, _, _ = router.route_requests(states, [_item(k, 50_000)], 16)
        assert 1 not in [r for r, v in a.items() if v]


class _Ring(RankStepTimer):
    """A RankStepTimer with its ring filled by the test instead of the kernels."""

    def __init__(self, scales, depth=4):
        import numpy as np

        super().__init__(len(scales), ring=depth)
        self.scales = list(scales)
        self._ring_np = np.zeros(depth * (2 * len(scales) + 1), dtype=np.int64)

    def put(self, seq, stamps):
        width = 2 * len(self.scales) + 1
        e = (seq % self.depth) * width
        self._ring_np[e + 1 : e + width] = stamps
        self._ring_np[e] = seq


def test_rank_timer_drain_reads_committed_steps_in_order_once():
    ring = _Ring([2.0, 3.0], depth=4)
    assert ring.drain_ms() == []
    # Windows of 1.0 ms and 0.5 ms (ns stamps), scaled by 2 and 3: 3.5 ms per step.
    ring.put(1, [0, 1_000_000, 5_000_000, 5_500_000])
    ring.put(2, [0, 2_000_000, 0, 1_000_000])
    assert ring.drain_ms() == pytest.approx([3.5, 7.0])
    assert ring.drain_ms() == []
    for seq in range(3, 9):  # wraps the 4-entry ring: only the 4 newest survive
        ring.put(seq, [0, seq * 1_000_000, 0, 0])
    assert ring.drain_ms() == pytest.approx([2.0 * s for s in range(5, 9)])


def test_rank_timer_release_drops_only_its_own_probes():
    """The final executor re-arms a model the KV-estimation executor armed; a probe that is not
    a timer's stays."""
    from dataclasses import dataclass
    from types import SimpleNamespace
    from typing import Callable, Optional

    @dataclass
    class _Dep:
        probe: Optional[Callable[[str], None]] = None

    def _own(name):
        return None

    _own._gen_router_rank_step_timer = True

    def _other(name):
        return None

    layers = [
        SimpleNamespace(feed_forward=SimpleNamespace(_dep=_Dep(p)))
        for p in (None, _own, _other, _own)
    ]
    assert RankStepTimer.release(layers) == 2
    assert [layer.feed_forward._dep.probe for layer in layers] == [None, None, _other, None]
    assert RankStepTimer.release(layers) == 0


# --------------------------------------------------------------------------
# Fixed slope of the timer fit
# --------------------------------------------------------------------------
def test_rank_offsets_with_the_true_fixed_slope_keep_the_whole_offset():
    cfg = GenSeatRouterConfig(place="bestfit", bf_rank_timer=4, bf_rank_timer_slope=2.5)
    kv = [4.6e6, 5.0e6, 4.8e6, 5.2e6, 4.9e6, 5.1e6]
    ms = [20 + 2.5 * k / 1e6 for k in kv]
    ms[2] += 0.4
    off = rank_offsets(cfg, _timed_tails(zip(ms, kv)))
    gap = off[2] - sum(off[x] for x in range(6) if x != 2) / 5
    assert gap == pytest.approx(0.4, abs=1e-3)


def test_fixed_slope_sees_a_slow_rank_the_steered_fit_hides():
    """The best fit has moved KV off the slow rank: KV and time now disagree; the fixed
    slope still sees the slow rank's whole residual."""
    kx = 2.5
    kv = [5.0e6] * 16
    kv[7] -= 0.12e6
    ms = [20 + kx * k / 1e6 for k in kv]
    ms[7] += 0.4
    tails = _timed_tails(zip(ms, kv))
    fixed = rank_offsets(
        GenSeatRouterConfig(place="bestfit", bf_rank_timer=4, bf_rank_timer_slope=kx), tails
    )
    true_resid = 0.4 * 15 / 16
    assert fixed[7] == pytest.approx(true_resid, abs=1e-3)


def test_rank_timer_drops_warmup_and_idle_steps():
    router = _bf(size=2, bf_rank_timer=4)
    ring = _Ring([1.0], depth=8)
    router.rank_timer = ring
    # Warmup / graph capture: drained by the first round and dropped.
    ring.put(1, [0, 30_000_000])
    assert router._rank_timer_pair(1_000_000, num_decoding=3) == [0, 0]
    # An idle rank (no decoding request): dropped.
    ring.put(2, [0, 20_000_000])
    assert router._rank_timer_pair(0, num_decoding=0) == [0, 0]
    # A decode step: the first sample sets the EWMAs.
    ring.put(3, [0, 9_000_000])
    assert router._rank_timer_pair(2_000_000, num_decoding=4) == [9000, 2_000_000]


def test_rank_timer_fits_time_against_the_kv_the_step_attends():
    router = _bf(size=2, bf_rank_timer=4)
    ring = _Ring([1.0], depth=8)
    router.rank_timer = ring
    reqs = [
        _Req(1, 300_000, "init"),  # placed, KV not yet received
        _Req(2, 200_000, "transfer"),  # KV arriving
        _Req(3, 100_000, "decode", num_tokens=100_500),
        _Req(4, 50_000, "decode", num_tokens=50_200),
        _Req(5, 40_000, "retiring", num_tokens=41_000),  # not in the next step
    ]
    ring.put(1, [0, 30_000_000])  # warmup: dropped by the first round
    assert router.create_rank_state(reqs, []).tail.profile == [0, 0]
    ring.put(2, [0, 9_000_000])
    tail = router.create_rank_state(reqs, []).tail
    # The placement still counts every placed request's KV; the timer pair only the
    # KV of the decoding requests, which is what the timed attention reads.
    assert tail.resident_kv_tokens == 300_000 + 200_000 + 100_500 + 50_200 + 41_000
    assert tail.profile == [9000, 100_500 + 50_200]
