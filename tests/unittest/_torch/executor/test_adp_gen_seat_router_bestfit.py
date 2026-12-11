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
"""Best-fit placement of GenSeatADPRouter (TLLM_ADP_GEN_ROUTER_PLACE=bestfit).

Pure-Python model of the KV pools, as in ``test_adp_gen_seat_router.py``: the
knob-off replay digest pins the plain router's decisions, and the best-fit tests check the
placement rule, the rank-timer profile, rank agreement, the fit gate, the caps,
the starvation guard and the failure paths. Unless a test says otherwise the
best fit runs without the rank timer (``bf_rank_timer=0``: no offsets).
"""

import hashlib
import math
import random
from dataclasses import dataclass, fields
from types import SimpleNamespace
from typing import Optional

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.disagg_gen_fit_gate import DisaggGenFitGate
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_ROUTER_ENV,
    GEN_ROUTER_PLACE_ENV,
    GenSeatADPRouter,
    GenSeatRankState,
    GenSeatRouterConfig,
    GenSeatTail,
    RankIterStatsPayload,
    parse_gen_seat_router_config,
)
from tensorrt_llm._torch.retired_env import RetiredEnvError

pytestmark = pytest.mark.cpu_only

GEN_ONLY = "generation_only"


class _FakeProbe:
    """One rank's KV pools: full attention + target SWA + draft SWA pool groups."""

    def __init__(self, totals=(6000, 900, 450), tokens_per_block=32, window=2048, u_hi=0.99):
        self.gate = DisaggGenFitGate(u_hi)
        self.u_hi = u_hi
        self.totals = list(totals)
        self.tpb = tokens_per_block
        self.window = window
        self.extra_tokens = 8
        self.num_pool_groups = len(totals)
        self.used = [0] * len(totals)
        self.inactive = set()
        self.growth_per_resident = (0, 0, 0)

    def need(self, prompt_len):
        blocks = math.ceil((prompt_len + self.extra_tokens) / self.tpb)
        swa = min(blocks, math.ceil(self.window / self.tpb) + 1)
        return (blocks, swa, swa)

    def used_total(self):
        return list(self.used), list(self.totals)

    def is_active(self, request_id):
        return request_id not in self.inactive


def _router(rank=0, size=8, probe=None, **cfg):
    return GenSeatADPRouter(
        dist=SimpleNamespace(tp_rank=rank, tp_size=size, has_cp_helix=False),
        fit_probe=probe or _FakeProbe(),
        config=GenSeatRouterConfig(**cfg),
        generation_only_request_type=GEN_ONLY,
    )


def _bf(rank=0, size=8, probe=None, **cfg):
    cfg.setdefault("place", "bestfit")
    cfg.setdefault("bf_rank_timer", 0)
    return _router(rank=rank, size=size, probe=probe, **cfg)


@dataclass
class _Item:
    id: int
    request: object
    child_req_ids: Optional[list] = None


def _item(req_id, isl, max_tokens=None, dp_rank=None, relax=None):
    sp = None
    if dp_rank is not None:
        sp = SimpleNamespace(attention_dp_rank=dp_rank, attention_dp_relax=relax)
    return _Item(
        req_id,
        SimpleNamespace(
            num_input_tokens=isl,
            request_type=GEN_ONLY,
            py_scheduling_params=sp,
            max_tokens=max_tokens,
        ),
    )


def _state(rank, used, total, count=0, kv=0, promised=None, blocked=0, prev_hash=0, profile=None):
    extra = {"profile": list(profile)} if profile else {}
    return GenSeatRankState(
        rank=rank,
        num_active_requests=count,
        tail=GenSeatTail(
            used=list(used),
            total=list(total),
            promised=list(promised or [0] * len(total)),
            residents_without_cache=blocked,
            resident_kv_tokens=kv,
            prev_decision_hash=prev_hash,
            **extra,
        ),
    )


def _random_states(rng, num_ranks, probe, mbs, prev_hash=0, horizons=0):
    states = []
    for r in range(num_ranks):
        used = [rng.randint(0, int(t * 0.99)) for t in probe.totals]
        promised = [rng.randint(0, int(t * 0.02)) for t in probe.totals]
        count = rng.randint(0, mbs)
        kv = rng.randint(0, 3_000_000)
        profile = []
        n, k = count, kv
        for _ in range(horizons):
            n = rng.randint(0, n)
            k = rng.randint(0, k)
            profile += [n, k]
        states.append(
            _state(
                r,
                used,
                probe.totals,
                count=count,
                kv=kv,
                promised=promised,
                blocked=1 if rng.random() < 0.05 else 0,
                prev_hash=prev_hash,
                profile=profile,
            )
        )
    return states


def _random_items(rng, start_id, n, max_isl=200_000, dp_ranks=0):
    items = []
    for k in range(n):
        isl = int(math.exp(rng.uniform(math.log(500), math.log(max_isl))))
        dp_rank = rng.randrange(dp_ranks) if dp_ranks and rng.random() < 0.1 else None
        relax = rng.choice([True, False]) if dp_rank is not None else None
        max_tokens = rng.choice([None, rng.randint(1, 10_000)])
        items.append(_item(start_id + k, isl, max_tokens=max_tokens, dp_rank=dp_rank, relax=relax))
    return items


def _ids(assignments):
    return {r: [item.id for item in v] for r, v in assignments.items()}


# --------------------------------------------------------------------------
# Knobs
# --------------------------------------------------------------------------
def test_placement_knob_is_off_by_default():
    cfg = parse_gen_seat_router_config({GEN_ROUTER_ENV: "late3"})
    assert cfg.place == "" and not cfg.bestfit
    # The plain router's digest and startup line do not change with the placement knob.
    assert len(cfg.digest_fields()) == 5
    assert "bf_" not in repr(cfg) and "place" not in repr(cfg)


def test_placement_knob_value_is_read_and_fixes_the_best_fit():
    cfg = parse_gen_seat_router_config({GEN_ROUTER_ENV: "late3", GEN_ROUTER_PLACE_ENV: "bestfit"})
    assert cfg.bestfit
    assert (cfg.bf_count_coef, cfg.bf_kv_coef_per_mtok, cfg.bf_own_count_coef) == (
        0.377,
        2.347,
        1.0,
    )
    assert (cfg.bf_rank_timer, cfg.bf_rank_timer_ewma, cfg.bf_rank_timer_slope) == (
        6,
        0.05,
        2.347,
    )
    assert len(cfg.digest_fields()) == 12


@pytest.mark.parametrize("place", ["", "bestfit"])
def test_retired_placement_knobs_raise(place):
    env = {
        GEN_ROUTER_ENV: "late3",
        GEN_ROUTER_PLACE_ENV: place,
        "TLLM_ADP_GEN_ROUTER_BF_ORDER": "size",
        "TLLM_ADP_GEN_ROUTER_BF_HORIZONS": "0,50",
        "TLLM_ADP_GEN_ROUTER_BF_RANK_TIMER": "0",
        "TLLM_ADP_GEN_ROUTER_PLAN": "/nonexistent.json",
    }
    with pytest.raises(RetiredEnvError) as err:
        parse_gen_seat_router_config(env)
    message = str(err.value)
    for name in (
        "TLLM_ADP_GEN_ROUTER_BF_ORDER",
        "TLLM_ADP_GEN_ROUTER_BF_HORIZONS",
        "TLLM_ADP_GEN_ROUTER_BF_RANK_TIMER",
        "TLLM_ADP_GEN_ROUTER_PLAN",
    ):
        assert f"{name} is retired: use TLLM_ADP_GEN_ROUTER_PLACE=bestfit" in message
    # An empty value is unset.
    env = {GEN_ROUTER_ENV: "late3", GEN_ROUTER_PLACE_ENV: place, "TLLM_ADP_GEN_ROUTER_BF_ORDER": ""}
    assert parse_gen_seat_router_config(env) == parse_gen_seat_router_config(
        {GEN_ROUTER_ENV: "late3", GEN_ROUTER_PLACE_ENV: place}
    )


def test_invalid_placement_knob_is_refused():
    with pytest.raises(ValueError):
        parse_gen_seat_router_config({GEN_ROUTER_ENV: "late3", GEN_ROUTER_PLACE_ENV: "worstfit"})


# --------------------------------------------------------------------------
# Knob-off identity on a replay
# --------------------------------------------------------------------------
# blake2b of the replay below, computed with the plain router (no placement knob).
def _pre_connector_payload(payload):
    """``payload`` without the two KV-connector ints ``RankState`` appends after the iter stats.

    Both are 0 here (no connector); the pinned replay digests predate them.
    """
    n = 4 + len(fields(RankIterStatsPayload))
    assert payload[n : n + 2] == [0, 0]
    return payload[:n] + payload[n + 2 :]


_LATE3_REPLAY_DIGEST = "fc636301f1d015ebd736f6c238bb477b"


def _late3_replay_digest(num_rounds=600):
    rng = random.Random(20261122)
    num_ranks = 16
    probe = _FakeProbe()
    router = _router(
        size=num_ranks,
        probe=probe,
        check=True,
        log_every=0,
        starve_rounds=8,
        cost_a_ms=0.07,
        cost_b_ms_per_mtok=2.82,
    )
    h = hashlib.blake2b(digest_size=16)
    next_id = 0
    for _ in range(num_rounds):
        items = _random_items(rng, next_id, rng.randint(0, 40), dp_ranks=num_ranks)
        next_id += len(items)
        states = _random_states(rng, num_ranks, probe, mbs=32, prev_hash=router._last_hash)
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
                    router._last_hash,
                    router._guard,
                )
            ).encode()
        )
    return h.hexdigest()


def test_knob_off_decisions_are_unchanged_on_a_replay():
    assert _late3_replay_digest() == _LATE3_REPLAY_DIGEST


def test_knob_off_payload_is_unchanged():
    tail = GenSeatTail(used=[1, 2], total=[3, 4], promised=[0, 0])
    assert len(tail.serialize()) == 1 + 3 * 2 + GenSeatTail._NUM_SCALARS
    probe = _FakeProbe()
    router = _router(probe=probe)
    assert router.create_rank_state([], []).tail.profile == []


# --------------------------------------------------------------------------
# Rank-timer profile
# --------------------------------------------------------------------------
class _Req(SimpleNamespace):
    def __init__(self, request_id, prompt_len, state, num_tokens=None, max_new=None):
        super().__init__(
            py_request_id=request_id,
            prompt_len=prompt_len,
            py_orig_prompt_len=prompt_len,
            py_max_new_tokens=max_new,
            is_disagg_generation_init_state=state == "init",
            is_disagg_generation_transmission_in_progress=state == "transfer",
            is_generation_in_progress_state=state in ("decode", "retiring"),
            is_generation_to_complete_state=state == "retiring",
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            _num_tokens=num_tokens if num_tokens is not None else prompt_len,
        )

    def get_num_tokens(self, beam):
        return self._num_tokens


def test_profile_round_trips_through_the_allgather_payload():
    state = _state(2, [1, 2, 3], [600, 90, 45], count=3, kv=777, profile=[2, 500, 1, 300])
    assert GenSeatRankState.deserialize(state.serialize()) == state
    bad = state.serialize() + [7]
    with pytest.raises(ValueError):
        GenSeatRankState.deserialize(bad)


def test_profile_length_mismatch_is_refused():
    router = _bf(size=2, bf_rank_timer=6)
    t = _FakeProbe().totals
    states = [_state(0, [0] * 3, t, profile=[0, 0]), _state(1, [0] * 3, t)]
    with pytest.raises(ValueError, match="profile of 0 values, expected 2"):
        router.route_requests(states, [_item(1, 10)], 16)
    with pytest.raises(ValueError, match="profile of 2 values, expected 0"):
        _bf(size=2).route_requests(states, [_item(1, 10)], 16)


# --------------------------------------------------------------------------
# Placement rule
# --------------------------------------------------------------------------
def test_bestfit_keeps_the_busiest_rank_count_low_where_late3_does_not():
    t = _FakeProbe(totals=(100_000, 900, 450)).totals
    probe = _FakeProbe(totals=t)
    states = [
        _state(0, [0] * 3, t, count=10, kv=1_000_000),
        _state(1, [0] * 3, t, count=5, kv=1_200_000),
    ]
    late3 = _router(size=2, probe=probe, cost_a_ms=0.07, cost_b_ms_per_mtok=2.82)
    bf = _bf(size=2, probe=probe)
    assert _ids(late3.route_requests(states, [_item(1, 10_000)], 32)[0]) == {0: [1], 1: []}
    assert _ids(bf.route_requests(states, [_item(1, 10_000)], 32)[0]) == {0: [], 1: [1]}


def test_bestfit_keeps_the_busiest_rank_kv_low():
    t = (100_000, 900, 450)
    probe = _FakeProbe(totals=t)
    states = [
        _state(0, [0] * 3, t, count=6, kv=2_000_000),
        _state(1, [0] * 3, t, count=6, kv=1_000_000),
    ]
    bf = _bf(size=2, probe=probe)
    assert _ids(bf.route_requests(states, [_item(1, 50_000)], 32)[0]) == {0: [], 1: [1]}


def test_joint_matches_request_sizes_to_rank_kv():
    t = (100_000, 900, 450)
    probe = _FakeProbe(totals=t)
    # Rank 0 holds much more KV than rank 1, same count; one small and one large request.
    states = [
        _state(0, [0] * 3, t, count=6, kv=2_000_000),
        _state(1, [0] * 3, t, count=6, kv=1_000_000),
    ]
    items = [_item(1, 400_000), _item(2, 20_000)]
    joint = _bf(size=2, probe=probe).route_requests(states, items, 32)[0]
    # The large one goes to the low-KV rank, the small one to the high-KV rank:
    # max KV after = max(2.02 M, 1.4 M).
    assert _ids(joint) == {0: [2], 1: [1]}


def test_joint_defers_what_no_rank_admits_after_the_others_are_placed():
    probe = _FakeProbe()
    t = probe.totals
    big = probe.need(150_000)[0]
    # One rank with room for exactly one of the two large requests.
    states = [_state(0, [5900 - big, 0, 0], t), _state(1, [5990, 0, 0], t)]
    items = [_item(1, 150_000), _item(2, 150_000), _item(3, 100)]
    assignments, _, deferred = _bf(size=2, probe=probe).route_requests(states, items, 16)
    placed = _ids(assignments)
    assert sorted(placed[0] + placed[1]) in ([1, 3], [2, 3])
    assert len(deferred) == 1 and deferred[0].id in (1, 2)


def test_bestfit_prefers_a_regular_slot_over_a_prefetch_seat():
    t = (100_000, 900, 450)
    probe = _FakeProbe(totals=t)
    states = [_state(0, [0] * 3, t, count=31, kv=0), _state(1, [0] * 3, t, count=20, kv=3_000_000)]
    bf = GenSeatADPRouter(
        dist=SimpleNamespace(tp_rank=0, tp_size=2, has_cp_helix=False),
        fit_probe=probe,
        config=GenSeatRouterConfig(place="bestfit", bf_rank_timer=0),
        seat_extra=2,
        generation_only_request_type=GEN_ONLY,
    )
    # cap 33 for generation-only requests, regular cap 31: rank 0 has only a seat left.
    assert _ids(bf.route_requests(states, [_item(1, 10)], 33)[0]) == {0: [], 1: [1]}


@pytest.mark.parametrize("b", list(range(1, 33)))
def test_bestfit_fill_seats_every_rank_evenly_up_to_the_cap(b):
    # A one-shot fill of 16 * b equal requests, arriving a few per round as from a
    # context filler, ends with exactly b requests on every rank, never above the cap.
    num_ranks = 16
    t = (10_000_000, 90_000, 45_000)
    probe = _FakeProbe(totals=t)
    router = _bf(size=num_ranks, probe=probe, log_every=0)
    count = [0] * num_ranks
    kv = [0] * num_ranks
    used = [[0, 0, 0] for _ in range(num_ranks)]
    rng = random.Random(b)
    pending = [_item(k, 20_000, max_tokens=4096) for k in range(num_ranks * b)]
    while pending:
        n = rng.randint(1, 5)
        items, pending = pending[:n], pending[n:]
        states = [_state(r, used[r], t, count=count[r], kv=kv[r]) for r in range(num_ranks)]
        assignments, _, deferred = router.route_requests(states, items, b)
        assert deferred == []
        for r, v in assignments.items():
            for it in v:
                count[r] += 1
                kv[r] += it.request.num_input_tokens
                used[r] = [u + x for u, x in zip(used[r], probe.need(it.request.num_input_tokens))]
    assert count == [b] * num_ranks


def test_bestfit_fill_balances_a_long_tailed_mix_better_than_late3():
    # A long-tailed prompt mix, one-shot fill of 16 x 26 requests.
    num_ranks, b = 16, 26
    rng = random.Random(7)
    isls = [
        int(min(900_000, math.exp(rng.gauss(math.log(110_000), 0.9)))) for _ in range(num_ranks * b)
    ]
    t = (400_000, 90_000, 45_000)

    def fill(router):
        probe = router.probe
        count = [0] * num_ranks
        kv = [0] * num_ranks
        used = [[0, 0, 0] for _ in range(num_ranks)]
        for k, isl in enumerate(isls):
            states = [_state(r, used[r], t, count=count[r], kv=kv[r]) for r in range(num_ranks)]
            assignments, _, _ = router.route_requests(states, [_item(k, isl)], 32)
            for r, v in assignments.items():
                for it in v:
                    count[r] += 1
                    kv[r] += isl
                    used[r] = [u + x for u, x in zip(used[r], probe.need(isl))]
        return count, kv

    def lockstep_ms(count, kv):
        mb, mk = sum(count) / num_ranks, sum(kv) / num_ranks / 1e6
        cfg = GenSeatRouterConfig()
        return cfg.bf_count_coef * (max(count) - mb) + cfg.bf_kv_coef_per_mtok * (
            max(kv) / 1e6 - mk
        )

    c3, k3 = fill(
        _router(size=num_ranks, probe=_FakeProbe(totals=t), cost_a_ms=0.07, cost_b_ms_per_mtok=2.82)
    )
    cb, kb = fill(_bf(size=num_ranks, probe=_FakeProbe(totals=t)))
    assert sum(c3) == sum(cb) == num_ranks * b
    assert max(cb) - min(cb) <= max(c3) - min(c3)
    assert lockstep_ms(cb, kb) < lockstep_ms(c3, k3)


# --------------------------------------------------------------------------
# Invariants: rank agreement, fit gate, caps, deferral order, checker
# --------------------------------------------------------------------------
@pytest.mark.parametrize("num_ranks", [8, 16])
def test_bestfit_every_rank_takes_identical_decisions(num_ranks):
    rng = random.Random(num_ranks * 10 + 1)
    routers = [_bf(rank=r, size=num_ranks, check=True, log_every=0) for r in range(num_ranks)]
    probe = _FakeProbe()
    next_id = 0
    for _ in range(200):
        items = _random_items(rng, next_id, rng.randint(0, 40), dp_ranks=num_ranks)
        next_id += len(items)
        states = _random_states(
            rng,
            num_ranks,
            probe,
            mbs=32,
            prev_hash=routers[0]._last_hash,
        )
        outs = [r.route_requests(states, items, 32) for r in routers]
        ref_assign, ref_expected, ref_deferred = outs[0]
        for assign, expected, deferred in outs[1:]:
            assert _ids(assign) == _ids(ref_assign)
            assert expected == ref_expected
            assert [d.id for d in deferred] == [d.id for d in ref_deferred]
        assert len({r._last_hash for r in routers}) == 1
        placed = [i for v in _ids(ref_assign).values() for i in v]
        assert len(placed) == len(set(placed))
        assert sorted(placed + [d.id for d in ref_deferred]) == [it.id for it in items]
        order = {it.id: k for k, it in enumerate(items)}
        assert [order[d.id] for d in ref_deferred] == sorted(order[d.id] for d in ref_deferred)
        assert all(len(ref_assign[r]) + s.num_active_requests <= 32 for r, s in enumerate(states))


def test_bestfit_every_placement_is_a_fit_gate_admission():
    # Each rank's assignment list is in its placement order, and a placement only
    # depends on that rank's state, so every rank is replayed on its own; a
    # deferred request must have no admitting rank at the end of the round
    # (placements only shrink eligibility).
    num_ranks = 16
    rng = random.Random(5)
    router = _bf(size=num_ranks, log_every=0)
    probe = router.probe
    for rnd in range(200):
        items = _random_items(rng, rnd * 100, rng.randint(1, 30))
        states = _random_states(rng, num_ranks, probe, mbs=24)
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
        if router._guard is None:
            for it in deferred:
                need = list(probe.need(it.request.num_input_tokens))
                assert not [
                    r
                    for r in range(num_ranks)
                    if not states[r].tail.residents_without_cache
                    and count[r] < 24
                    and probe.gate.decide(used[r], need, probe.totals).admit
                ]


def test_bestfit_decision_hash_covers_its_knobs():
    t = _FakeProbe().totals
    hashes = []
    for cfg in (
        dict(),
        dict(place="bestfit", bf_rank_timer=0),
        dict(place="bestfit", bf_rank_timer=0, bf_count_coef=0.5),
        dict(place="bestfit"),
        dict(place="bestfit", bf_rank_timer_slope=1.0),
    ):
        router = _router(size=1, check=True, **cfg)
        prof = [0, 0] if cfg.get("place") and cfg.get("bf_rank_timer", 6) else []
        router.route_requests([_state(0, [0] * 3, t, profile=prof)], [_item(1, 10)], 16)
        hashes.append(router._last_hash)
    assert len(set(hashes)) == len(hashes)


def test_bestfit_starvation_is_bounded_by_a_reserved_rank():
    # A large request that fits nowhere is passed by later small ones; after
    # starve_rounds the guard reserves a rank for it, as with the plain key.
    probe = _FakeProbe()
    k = 5
    router = _bf(size=2, probe=probe, starve_rounds=k, log_every=0)
    t = probe.totals
    big = _item(0, 120_000)
    big_need = probe.need(120_000)[0]
    used = [5960 - big_need, 5950 - big_need]
    guard_rank = None
    next_id = 1
    for _ in range(40):
        states = [_state(r, [used[r], 0, 0], t) for r in range(2)]
        small = _item(next_id, 500)
        next_id += 1
        assignments, _, _ = router.route_requests(states, [big, small], 16)
        ids = _ids(assignments)
        if 0 in ids[0] + ids[1]:
            assert guard_rank is not None and 0 in ids[guard_rank]
            break
        if guard_rank is None and router._guard is not None:
            guard_rank = router._guard[1]
            assert router._bypassed[0] == k
        elif guard_rank is not None:
            assert ids[guard_rank] == []
            used[guard_rank] -= 400
    else:
        pytest.fail("the starved request was never placed")
    assert router._guard is None


def test_bestfit_benchmark_fill_still_places_what_fits_nowhere():
    probe = _FakeProbe()
    router = _bf(size=2, probe=probe)
    router.place_unfit = True
    t = probe.totals
    states = [_state(0, [5990, 0, 0], t, count=1), _state(1, [5980, 0, 0], t, count=1)]
    assignments, _, deferred = router.route_requests(states, [_item(1, 50_000)], 16)
    assert deferred == [] and _ids(assignments) == {0: [], 1: [1]}
    assert router.stats.unfit_placed == 1


def test_bestfit_explicit_rank_strict_and_relaxed():
    probe = _FakeProbe()
    router = _bf(size=2, probe=probe)
    t = probe.totals
    states = [_state(0, [5990, 0, 0], t), _state(1, [0, 0, 0], t)]
    items = [_item(1, 50_000, dp_rank=0, relax=False), _item(2, 50_000, dp_rank=0, relax=True)]
    assignments, _, deferred = router.route_requests(states, items, 16)
    assert _ids(assignments) == {0: [], 1: [2]}
    assert [d.id for d in deferred] == [1]
