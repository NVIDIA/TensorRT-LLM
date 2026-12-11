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
"""GenSeatADPRouter (TLLM_ADP_GEN_ROUTER=late3) and its executor plumbing.

The router tests run on a pure-Python model of the KV pools (``_FakeProbe``):
three pool groups shaped like a generation server's (full attention, the target's
sliding window, the shared draft KV's sliding window) and the real
``DisaggGenFitGate`` predicate. The executor tests at the end need the real
``PyExecutor`` module and are skipped where it cannot be imported.
"""

import hashlib
import math
import random
from collections import deque
from dataclasses import dataclass, fields
from types import MethodType, SimpleNamespace
from typing import Optional

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.disagg_gen_fit_gate import DisaggGenFitGate
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_ROUTER_CHECK_ENV,
    GEN_ROUTER_ENV,
    GEN_ROUTER_STARVE_ROUNDS_ENV,
    GEN_ROUTER_WINDOW_ENV,
    ADPRouter,
    DefaultADPRouter,
    GenSeatADPRouter,
    GenSeatRankState,
    GenSeatRouterConfig,
    GenSeatTail,
    RankIterStatsPayload,
    RankState,
    parse_gen_seat_router_config,
)

pytestmark = pytest.mark.cpu_only

GEN_ONLY = "generation_only"
CONTEXT = "context_and_generation"


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------
class _FakeProbe:
    """KV pools of one rank: full attention + target SWA + draft SWA pool groups."""

    def __init__(
        self,
        totals=(6000, 900, 450),
        tokens_per_block=32,
        window=2048,
        extra_tokens=8,
        u_hi=0.99,
        growth_tokens=0,
    ):
        self.gate = DisaggGenFitGate(u_hi)
        self.u_hi = u_hi
        self.totals = list(totals)
        self.tpb = tokens_per_block
        self.window = window
        self.extra_tokens = extra_tokens
        self.num_pool_groups = len(totals)
        self.used = [0] * len(totals)
        self.inactive = set()
        self.growth_per_resident = (
            (math.ceil(growth_tokens / tokens_per_block), 0, 0) if growth_tokens else (0, 0, 0)
        )

    def need(self, prompt_len):
        blocks = math.ceil((prompt_len + self.extra_tokens) / self.tpb)
        swa = min(blocks, math.ceil(self.window / self.tpb) + 1)
        return (blocks, swa, swa)

    def used_total(self):
        return list(self.used), list(self.totals)

    def is_active(self, request_id):
        return request_id not in self.inactive


def _dist(rank=0, size=8):
    return SimpleNamespace(tp_rank=rank, tp_size=size, has_cp_helix=False)


def _router(rank=0, size=8, probe=None, seat_extra=0, **cfg):
    return GenSeatADPRouter(
        dist=_dist(rank, size),
        fit_probe=probe or _FakeProbe(),
        config=GenSeatRouterConfig(**cfg),
        seat_extra=seat_extra,
        generation_only_request_type=GEN_ONLY,
    )


@dataclass
class _Item:
    id: int
    request: object
    child_req_ids: Optional[list] = None


def _item(req_id, isl, request_type=GEN_ONLY, dp_rank=None, relax=None):
    sp = None
    if dp_rank is not None:
        sp = SimpleNamespace(attention_dp_rank=dp_rank, attention_dp_relax=relax)
    return _Item(
        req_id,
        SimpleNamespace(num_input_tokens=isl, request_type=request_type, py_scheduling_params=sp),
    )


def _state(rank, used, total, count=0, promised=None, kv=0, blocked=0, prev_hash=0, decoding=0):
    return GenSeatRankState(
        rank=rank,
        num_active_requests=count,
        tail=GenSeatTail(
            used=list(used),
            total=list(total),
            promised=list(promised or [0] * len(total)),
            residents_without_cache=blocked,
            num_decoding=decoding,
            resident_kv_tokens=kv,
            prev_decision_hash=prev_hash,
        ),
    )


def _random_states(rng, num_ranks, probe, mbs, prev_hash=0):
    states = []
    for r in range(num_ranks):
        used = [rng.randint(0, int(t * 0.99)) for t in probe.totals]
        promised = [rng.randint(0, int(t * 0.02)) for t in probe.totals]
        states.append(
            _state(
                r,
                used,
                probe.totals,
                count=rng.randint(0, mbs),
                promised=promised,
                kv=rng.randint(0, 3_000_000),
                blocked=1 if rng.random() < 0.05 else 0,
                prev_hash=prev_hash,
                decoding=rng.randint(0, mbs),
            )
        )
    return states


def _random_items(rng, start_id, n, max_isl=200_000):
    items = []
    for k in range(n):
        isl = int(math.exp(rng.uniform(math.log(500), math.log(max_isl))))
        items.append(_item(start_id + k, isl))
    return items


def _ids(assignments):
    return {r: [item.id for item in v] for r, v in assignments.items()}


# --------------------------------------------------------------------------
# Knobs
# --------------------------------------------------------------------------
def test_router_is_off_unless_named():
    assert parse_gen_seat_router_config({}) is None
    assert parse_gen_seat_router_config({GEN_ROUTER_ENV: " "}) is None
    assert parse_gen_seat_router_config({GEN_ROUTER_ENV: "late3"}) == GenSeatRouterConfig()


@pytest.mark.parametrize(
    "env",
    [
        {GEN_ROUTER_ENV: "late2"},
        {GEN_ROUTER_ENV: "late3", GEN_ROUTER_WINDOW_ENV: "0"},
        {GEN_ROUTER_ENV: "late3", GEN_ROUTER_STARVE_ROUNDS_ENV: "x"},
        {GEN_ROUTER_ENV: "late3", "TLLM_ADP_GEN_ROUTER_COST_A_MS": "-1"},
        {GEN_ROUTER_ENV: "late3", "TLLM_ADP_GEN_ROUTER_COST_B_MS_PER_MTOK": "nan"},
    ],
)
def test_invalid_knobs_are_refused(env):
    with pytest.raises(ValueError):
        parse_gen_seat_router_config(env)


def test_knob_values_are_read():
    cfg = parse_gen_seat_router_config(
        {
            GEN_ROUTER_ENV: "late3",
            GEN_ROUTER_WINDOW_ENV: "8",
            GEN_ROUTER_STARVE_ROUNDS_ENV: "5",
            "TLLM_ADP_GEN_ROUTER_COST_A_MS": "0.2",
            "TLLM_ADP_GEN_ROUTER_COST_B_MS_PER_MTOK": "4",
            "TLLM_ADP_GEN_ROUTER_GROWTH_TOKENS": "0",
            GEN_ROUTER_CHECK_ENV: "1",
            "TLLM_ADP_GEN_ROUTER_LOG_EVERY": "0",
        }
    )
    assert cfg == GenSeatRouterConfig(
        window=8,
        starve_rounds=5,
        cost_a_ms=0.2,
        cost_b_ms_per_mtok=4.0,
        growth_tokens=0,
        check=True,
        log_every=0,
    )


def test_factory_without_the_knob_keeps_the_default_router(monkeypatch):
    monkeypatch.delenv(GEN_ROUTER_ENV, raising=False)
    router = ADPRouter.create(dist=_dist(), has_seq_slot_headroom=False)
    assert type(router) is DefaultADPRouter
    assert router.defers_requests is False


def test_factory_refuses_the_router_without_the_fit_gate(monkeypatch):
    monkeypatch.setenv(GEN_ROUTER_ENV, "late3")
    with pytest.raises(ValueError, match="TLLM_KV_DISAGG_GEN_FIT_GATE"):
        ADPRouter.create(
            dist=_dist(),
            has_seq_slot_headroom=False,
            kv_cache_manager=SimpleNamespace(disagg_gen_fit_gate=None),
        )


def test_factory_ignores_the_router_without_attention_dp(monkeypatch):
    monkeypatch.setenv(GEN_ROUTER_ENV, "late3")
    router = ADPRouter.create(
        dist=_dist(),
        has_seq_slot_headroom=False,
        kv_cache_manager=SimpleNamespace(disagg_gen_fit_gate=None),
        enable_attention_dp=False,
    )
    assert type(router) is DefaultADPRouter


# --------------------------------------------------------------------------
# Rank-state transport
# --------------------------------------------------------------------------
def test_tail_round_trips_through_the_allgather_payload():
    state = _state(3, [10, 2, 1], [600, 90, 45], count=4, promised=[5, 1, 0], kv=12345)
    state.iter_stats = RankIterStatsPayload(has_iter_stats=1, iter_stats_iter=7, num_gen_requests=4)
    state.tail.prev_decision_hash = (1 << 62) + 5
    payload = state.serialize()
    assert payload[: len(RankState.serialize(state))] == RankState.serialize(state)
    assert GenSeatRankState.deserialize(payload) == state
    # The base parser refuses the longer payload; the gather uses the local state's class.
    with pytest.raises(ValueError):
        RankState.deserialize(payload)


def test_gather_parses_with_the_local_state_class():
    probe = _FakeProbe()
    probe.used = [100, 20, 10]
    router = _router(rank=1, size=2, probe=probe)
    sent = []

    def allgather(obj):
        sent.append(obj)
        return [obj, obj]

    router.dist.tp_allgather = allgather
    states = router.gather_all_rank_states([])
    assert all(isinstance(s, GenSeatRankState) for s in states)
    assert states[0].tail.used == [100, 20, 10]
    assert states[0].tail.total == probe.totals


def test_default_router_payload_is_unchanged():
    router = DefaultADPRouter(dist=SimpleNamespace(tp_rank=2, has_cp_helix=False))
    req = SimpleNamespace(py_orig_prompt_len=7, state=LlmRequestState.GENERATION_IN_PROGRESS)
    seen = []

    def allgather(obj):
        seen.append(obj)
        return [obj]

    router.dist.tp_allgather = allgather
    states = router.gather_all_rank_states([req, req])
    # The last two ints: no KV-connector transfers, no connector poll failure.
    assert seen == [[2, 2, 14, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    assert type(states[0]) is RankState


# --------------------------------------------------------------------------
# Local snapshot
# --------------------------------------------------------------------------
class _Req(SimpleNamespace):
    def __init__(self, request_id, prompt_len, state, num_tokens=None):
        super().__init__(
            py_request_id=request_id,
            prompt_len=prompt_len,
            py_orig_prompt_len=prompt_len,
            is_disagg_generation_init_state=state == "init",
            is_disagg_generation_transmission_in_progress=state == "transfer",
            is_generation_in_progress_state=state in ("decode", "retiring"),
            is_generation_to_complete_state=state == "retiring",
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            _num_tokens=num_tokens if num_tokens is not None else prompt_len,
        )

    def get_num_tokens(self, beam):
        return self._num_tokens


def test_rank_state_reports_pending_inits_growth_and_suspended_residents():
    probe = _FakeProbe(growth_tokens=64)
    probe.used = [5920, 10, 10]
    router = _router(probe=probe)
    reqs = [
        _Req(1, 1000, "init"),  # no cache yet: promised
        _Req(2, 2000, "init"),  # has its cache already: in used
        _Req(3, 3000, "transfer"),
        _Req(4, 4000, "decode", num_tokens=4100),
        _Req(5, 5000, "decode", num_tokens=5050),  # suspended
    ]
    probe.inactive = {1, 5}
    tail = router.create_rank_state(reqs, []).tail
    growth = probe.growth_per_resident
    need = probe.need(1000)
    assert tail.promised == [need[g] + 2 * growth[g] for g in range(3)]
    assert tail.residents_without_cache == 1
    assert tail.num_decoding == 2
    assert tail.num_in_transfer == 3
    assert tail.resident_kv_tokens == 1000 + 2000 + 3000 + 4100 + 5050
    # 5920 + 32 FA pages exceeds U_hi 0.99 of 6000: the gate would refuse request 1.
    assert tail.num_fit_refused_pending == 1


# --------------------------------------------------------------------------
# Placement rule
# --------------------------------------------------------------------------
def test_a_request_goes_only_where_the_fit_gate_admits_it():
    probe = _FakeProbe()
    router = _router(size=3, probe=probe)
    totals = probe.totals
    states = [
        _state(0, [5900, 10, 10], totals),  # full-attention group too full
        _state(1, [100, 10, 445], totals),  # draft window group too full
        _state(2, [3000, 400, 200], totals, kv=10**6),
    ]
    assignments, expected, deferred = router.route_requests(states, [_item(1, 9000)], 16)
    assert _ids(assignments) == {0: [], 1: [], 2: [1]}
    assert deferred == []
    assert expected == 1


def test_promised_pages_count_against_the_fit():
    probe = _FakeProbe()
    router = _router(size=2, probe=probe)
    t = probe.totals
    need = probe.need(60_000)[0]
    states = [
        _state(0, [5940 - need, 0, 0], t, promised=[1, 0, 0]),
        _state(1, [5940 - need, 0, 0], t),
    ]
    assignments, _, deferred = router.route_requests(states, [_item(1, 60_000)], 16)
    assert _ids(assignments) == {0: [], 1: [1]}


def test_pages_placed_earlier_in_the_round_count_against_the_fit():
    probe = _FakeProbe()
    router = _router(size=1, probe=probe)
    items = [_item(1, 100_000), _item(2, 100_000), _item(3, 1_000)]
    assignments, _, deferred = router.route_requests(
        [_state(0, [2000, 0, 0], probe.totals)], items, 16
    )
    # 3,126 FA pages each: the second one would end above U_hi; the small one passes it.
    assert _ids(assignments) == {0: [1, 3]}
    assert [d.id for d in deferred] == [2]


def test_cost_prefers_the_rank_with_less_kv_then_fewer_requests_then_lower_id():
    router = _router(size=3)
    t = _FakeProbe().totals
    states = [
        _state(0, [0, 0, 0], t, count=2, kv=900_000),
        _state(1, [0, 0, 0], t, count=2, kv=100_000),
        _state(2, [0, 0, 0], t, count=2, kv=100_000),
    ]
    assignments, _, _ = router.route_requests(states, [_item(1, 50_000)], 16)
    assert _ids(assignments)[1] == [1]


def test_cap_and_seats_apply_by_request_type():
    router = _router(size=1, seat_extra=2)
    t = _FakeProbe().totals
    items = [_item(1, 100, request_type=CONTEXT), _item(2, 100), _item(3, 100), _item(4, 100)]
    assignments, expected, deferred = router.route_requests(
        [_state(0, [0, 0, 0], t, count=4)], items, 6
    )
    # Regular cap 4 is full: only generation-only requests take the two seats.
    assert _ids(assignments) == {0: [2, 3]}
    assert [d.id for d in deferred] == [1, 4]
    assert expected == 6


def test_a_rank_with_a_suspended_resident_gets_nothing():
    router = _router(size=2)
    t = _FakeProbe().totals
    states = [_state(0, [0, 0, 0], t, blocked=1), _state(1, [5000, 0, 0], t, kv=10**7)]
    assignments, _, _ = router.route_requests(states, [_item(1, 100)], 16)
    assert _ids(assignments) == {0: [], 1: [1]}


def test_a_request_that_never_fits_is_passed_through():
    probe = _FakeProbe()
    router = _router(size=2, probe=probe)
    t = probe.totals
    states = [_state(0, [10, 0, 0], t), _state(1, [10, 0, 0], t)]
    huge = _item(1, 6000 * 32 + 1)
    assert probe.gate.decide(
        [10, 0, 0], list(probe.need(huge.request.num_input_tokens)), t
    ).never_fits
    assignments, _, deferred = router.route_requests(states, [huge], 16)
    assert deferred == []
    assert sum(len(v) for v in assignments.values()) == 1


def test_benchmark_fill_places_what_fits_nowhere_closest_to_fitting():
    """In a generation-only benchmark fill nothing frees KV, so nothing is deferred."""
    probe = _FakeProbe()
    t = probe.totals
    states = [_state(0, [5990, 0, 0], t), _state(1, [5960, 0, 0], t)]
    items = [_item(1, 3200), _item(2, 3200, dp_rank=0, relax=False)]
    router = _router(size=2, probe=probe)
    assignments, _, deferred = router.route_requests(states, items, 16)
    assert [it.id for it in deferred] == [1, 2]
    fill = _router(size=2, probe=probe)
    fill.place_unfit = True
    assignments, _, deferred = fill.route_requests(states, items, 16)
    assert deferred == []
    # The relaxed request goes where it comes closest to fitting; the strict one
    # keeps its rank.
    assert _ids(assignments) == {0: [2], 1: [1]}
    assert fill.stats.unfit_placed == 2
    # The fill flag is part of every rank's decision hash.
    a = _router(size=2, probe=probe, check=True)
    b = _router(size=2, probe=probe, check=True)
    b.place_unfit = True
    fitting = [_state(0, [0, 0, 0], t), _state(1, [0, 0, 0], t)]
    a.route_requests(fitting, [_item(3, 100)], 16)
    b.route_requests(fitting, [_item(3, 100)], 16)
    assert a._last_hash != b._last_hash


def test_explicit_rank_strict_and_relaxed():
    router = _router(size=2)
    t = _FakeProbe().totals
    states = [_state(0, [5990, 0, 0], t), _state(1, [0, 0, 0], t)]
    items = [_item(1, 10_000, dp_rank=0, relax=False), _item(2, 10_000, dp_rank=0, relax=True)]
    assignments, _, deferred = router.route_requests(states, items, 16)
    assert _ids(assignments) == {0: [], 1: [2]}
    assert [d.id for d in deferred] == [1]


def test_window_bounds_the_examined_requests():
    router = _router(size=1, window=2)
    t = _FakeProbe().totals
    items = [_item(k, 100) for k in range(5)]
    assignments, _, deferred = router.route_requests([_state(0, [0, 0, 0], t)], items, 16)
    assert _ids(assignments) == {0: [0, 1]}
    assert [d.id for d in deferred] == [2, 3, 4]


# --------------------------------------------------------------------------
# Determinism, invariants, checker
# --------------------------------------------------------------------------
@pytest.mark.parametrize("num_ranks", [8, 16])
def test_every_rank_takes_identical_decisions(num_ranks):
    rng = random.Random(num_ranks)
    routers = [_router(rank=r, size=num_ranks, check=True, log_every=0) for r in range(num_ranks)]
    probe = _FakeProbe()
    next_id = 0
    for _ in range(200):
        items = _random_items(rng, next_id, rng.randint(0, 40))
        next_id += len(items)
        prev = routers[0]._last_hash
        states = _random_states(rng, num_ranks, probe, mbs=24, prev_hash=prev)
        outs = [r.route_requests(states, items, 24) for r in routers]
        ref_assign, ref_expected, ref_deferred = outs[0]
        for assign, expected, deferred in outs[1:]:
            assert _ids(assign) == _ids(ref_assign)
            assert expected == ref_expected
            assert [d.id for d in deferred] == [d.id for d in ref_deferred]
        assert len({r._last_hash for r in routers}) == 1
        # Every popped request is placed on exactly one rank or deferred, in order.
        placed = [i for v in _ids(ref_assign).values() for i in v]
        assert len(placed) == len(set(placed))
        assert sorted(placed + [d.id for d in ref_deferred]) == [it.id for it in items]
        order = {it.id: k for k, it in enumerate(items)}
        assert [order[d.id] for d in ref_deferred] == sorted(order[d.id] for d in ref_deferred)
        assert all(len(ref_assign[r]) + s.num_active_requests <= 24 for r, s in enumerate(states))


@pytest.mark.parametrize("num_ranks", [8, 16])
def test_every_placement_is_a_fit_gate_admission(num_ranks):
    rng = random.Random(100 + num_ranks)
    router = _router(size=num_ranks, log_every=0)
    probe = router.probe
    for rnd in range(200):
        items = _random_items(rng, rnd * 100, rng.randint(1, 30))
        states = _random_states(rng, num_ranks, probe, mbs=24)
        used = [[u + p for u, p in zip(s.tail.used, s.tail.promised)] for s in states]
        assignments, _, deferred = router.route_requests(states, items, 24)
        rank_of = {it.id: r for r, v in assignments.items() for it in v}
        count = [s.num_active_requests for s in states]
        for it in items:
            need = list(probe.need(it.request.num_input_tokens))
            admits = [
                r
                for r in range(num_ranks)
                if not states[r].tail.residents_without_cache
                and count[r] < 24
                and probe.gate.decide(used[r], need, probe.totals).admit
            ]
            if it.id in rank_of:
                r = rank_of[it.id]
                assert r in admits
                used[r] = [u + n for u, n in zip(used[r], need)]
                count[r] += 1
            elif router._guard is None:
                # Deferred only when no rank admits it (no guard reservation in play).
                assert not admits


def test_checker_raises_on_diverged_decisions():
    router = _router(size=2, check=True)
    t = _FakeProbe().totals
    router.route_requests([_state(0, [0] * 3, t), _state(1, [0] * 3, t)], [_item(1, 10)], 16)
    good = router._last_hash
    router.route_requests(
        [_state(0, [0] * 3, t, prev_hash=good), _state(1, [0] * 3, t, prev_hash=good)], [], 16
    )
    with pytest.raises(RuntimeError, match="different routing decisions"):
        router.route_requests(
            [_state(0, [0] * 3, t, prev_hash=1), _state(1, [0] * 3, t, prev_hash=2)], [], 16
        )


def test_decision_hash_covers_the_knobs():
    t = _FakeProbe().totals
    hashes = []
    for cost_a in (0.16, 0.17):
        router = _router(size=1, check=True, cost_a_ms=cost_a)
        router.route_requests([_state(0, [0] * 3, t)], [_item(1, 10)], 16)
        hashes.append(router._last_hash)
    assert hashes[0] != hashes[1]


# --------------------------------------------------------------------------
# Deferral and starvation
# --------------------------------------------------------------------------
def test_deferred_requests_return_to_the_queue_head_in_order():
    router = _router(size=1)
    t = _FakeProbe().totals
    queue = deque(_item(k, 100_000 if k % 2 == 0 else 100) for k in range(8))
    popped = [queue.popleft() for _ in range(6)]
    _, _, deferred = router.route_requests([_state(0, [2000, 0, 0], t)], popped, 16)
    queue.extendleft(reversed(deferred))  # WaitingQueue.prepend_requests keeps this order
    assert [it.id for it in queue] == [2, 4, 6, 7]


def test_starvation_is_bounded_by_a_reserved_rank():
    probe = _FakeProbe()
    k = 5
    router = _router(size=2, probe=probe, starve_rounds=k, log_every=0)
    t = probe.totals
    big = _item(0, 120_000)  # 3,751 FA pages
    big_need = probe.need(120_000)[0]
    used = [5960 - big_need, 5950 - big_need]  # fits on neither; rank 1 has the most room
    bypasses = 0
    guard_rank = None
    next_id = 1
    for rnd in range(40):
        states = [_state(r, [used[r], 0, 0], t) for r in range(2)]
        small = _item(next_id, 500)
        next_id += 1
        assignments, _, deferred = router.route_requests(states, [big, small], 16)
        ids = _ids(assignments)
        if 0 in ids[0] + ids[1]:
            assert guard_rank is not None and 0 in ids[guard_rank]
            break
        if guard_rank is None and router._guard is not None:
            guard_rank = router._guard[1]
            assert guard_rank == 1
            assert router._bypassed[0] == k
        elif guard_rank is not None:
            # Nothing new goes to the reserved rank while the big request waits.
            assert ids[guard_rank] == []
            used[guard_rank] -= 400  # its residents finish
        if small.id in ids[0] + ids[1]:
            bypasses += 1
    else:
        pytest.fail("the starved request was never placed")
    assert bypasses >= k
    assert router.stats.guard_activations == 1
    assert router._guard is None
    assert 0 not in router._bypassed


# --------------------------------------------------------------------------
# Knob-off identity of the default router on a 10k-item replay
# --------------------------------------------------------------------------
# blake2b of the replay below, computed with adp_router.py as it was before
# GenSeatADPRouter existed.
def _pre_connector_payload(payload):
    """``payload`` without the two KV-connector ints ``RankState`` appends after the iter stats.

    Both are 0 here (no connector); the pinned replay digests predate them.
    """
    n = 4 + len(fields(RankIterStatsPayload))
    assert payload[n : n + 2] == [0, 0]
    return payload[:n] + payload[n + 2 :]


_DEFAULT_ROUTER_REPLAY_DIGEST = "ae50bc3f5f27dc5ec8231e018e016944"


def _default_router_replay_digest(num_items=10_000):
    rng = random.Random(20261114)
    num_ranks = 8
    router = DefaultADPRouter(dist=SimpleNamespace(tp_rank=0, has_cp_helix=False))
    h = hashlib.blake2b(digest_size=16)
    next_id = 0
    while next_id < num_items:
        n = rng.randint(0, 40)
        items = []
        for k in range(n):
            dp_rank = rng.randrange(num_ranks) if rng.random() < 0.1 else None
            relax = rng.choice([None, True, False]) if dp_rank is not None else None
            items.append(_item(next_id + k, rng.randint(1, 200_000), dp_rank=dp_rank, relax=relax))
        next_id += n
        states = [
            RankState(
                rank=r,
                num_active_requests=rng.randint(0, 24),
                num_active_tokens=rng.randint(0, 3_000_000),
            )
            for r in range(num_ranks)
        ]
        payloads = [s.serialize() for s in states]
        states = [RankState.deserialize(p) for p in payloads]
        assignments, expected = router.route_requests(states, items, 24)
        h.update(
            repr(
                ([_pre_connector_payload(p) for p in payloads], _ids(assignments), expected)
            ).encode()
        )
    return h.hexdigest()


def test_default_router_decisions_are_unchanged_on_a_10k_replay():
    assert _default_router_replay_digest() == _DEFAULT_ROUTER_REPLAY_DIGEST


# --------------------------------------------------------------------------
# Executor plumbing (needs the real PyExecutor module)
# --------------------------------------------------------------------------
@pytest.fixture
def executor_module(monkeypatch):
    module = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    monkeypatch.setattr(module, "merge_requests", lambda reqs, **kwargs: list(reqs))
    return module


class _Queue:
    def __init__(self, items):
        self.items = deque(items)

    def prepend_requests(self, items):
        self.items.extendleft(reversed(list(items)))


def _fetch_executor(module, router, queue, cap, mbs, pop_limit=64):
    ex = object.__new__(module.PyExecutor)
    ex.enable_attention_dp = True
    ex.enable_iter_perf_stats = True
    ex.dist = SimpleNamespace(rank=0, tp_rank=0, tp_size=2, cp_config=None, cp_rank=0, cp_size=1)
    ex.adp_router = router
    ex.max_num_active_requests = mbs
    ex._adp_rank_request_cap = cap
    ex.num_fetch_requests = 0
    ex.num_fetch_requests_cur_rank = 0
    ex.expected_num_active_requests = 0
    ex._enable_non_overlap_adp_forward_intent = True
    ex._adp_iter_stats = SimpleNamespace(
        next_payload=lambda: None, finalize=lambda states, is_rank0: []
    )
    ex.stamped = []
    ex._fetch_and_enqueue_requests = MethodType(lambda self, q, n: None, ex)

    def pop(self, q, total, all_ranks):
        return [q.items.popleft() for _ in range(min(pop_limit, len(q.items)))]

    ex._pop_from_waiting_queue = MethodType(pop, ex)
    ex._update_new_active_requests_queue_latency = MethodType(
        lambda self, reqs: self.stamped.extend(r.id for r in reqs), ex
    )
    ex._should_exclude_last_generation_logits = MethodType(lambda self: False, ex)
    return ex


class _DeferringRouter:
    """Places even ids on rank 0, odd ids on rank 1, defers every id divisible by 3."""

    needs_prefix_matches = False
    defers_requests = True

    def __init__(self):
        self.caps = []
        self._released = set()

    def gather_all_rank_states(self, active_requests, iter_stats_payload=None):
        return [RankState(rank=0), RankState(rank=1)]

    def route_requests(self, states, new_requests, cap):
        self.caps.append(cap)
        out = {0: [], 1: []}
        deferred = []
        for it in new_requests:
            if it.id % 3 == 0 and it.id not in self._released:
                deferred.append(it)
                self._released.add(it.id)
            else:
                out[it.id % 2].append(it)
        return out, max(len(v) for v in out.values()), deferred


def test_executor_requeues_deferred_and_counts_only_placed(executor_module):
    router = _DeferringRouter()
    queue = _Queue([_item(k, 10) for k in range(1, 8)])
    ex = _fetch_executor(executor_module, router, queue, cap=6, mbs=4, pop_limit=4)
    mine = ex._fetch_new_requests(queue, [])
    # Popped 1-4; 3 deferred back to the head; rank 0 keeps 2 and 4.
    assert [it.id for it in mine] == [2, 4]
    assert [it.id for it in queue.items] == [3, 5, 6, 7]
    assert ex.num_fetch_requests == 3
    assert sorted(ex.stamped) == [1, 2, 4]
    assert router.caps == [6]


def test_executor_knob_off_counts_every_popped_request(executor_module):
    queue = _Queue([_item(k, 100 + k) for k in range(10_000)])
    router = DefaultADPRouter(dist=SimpleNamespace(tp_rank=0, has_cp_helix=False))
    router.gather_all_rank_states = lambda active, iter_stats_payload=None: [
        RankState(rank=0),
        RankState(rank=1),
    ]
    ex = _fetch_executor(executor_module, router, queue, cap=24, mbs=24, pop_limit=37)
    popped = 0
    while queue.items:
        before = len(queue.items)
        ex._fetch_new_requests(queue, [])
        popped += before - len(queue.items)
        assert ex.num_fetch_requests == popped
    assert len(ex.stamped) == 10_000


@pytest.mark.parametrize(
    "benchmark, fill_phase, expected",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_executor_places_unfit_only_in_the_benchmark_fill(
    executor_module, benchmark, fill_phase, expected
):
    router = _DeferringRouter()
    queue = _Queue([_item(k, 10) for k in range(1, 4)])
    ex = _fetch_executor(executor_module, router, queue, cap=6, mbs=4, pop_limit=4)
    ex.is_benchmark_disagg = benchmark
    ex._benchmark_fill_phase_active = fill_phase
    ex._fetch_new_requests(queue, [])
    assert router.place_unfit is expected


def test_route_cap_counts_seats_only_for_generation_only_batches(executor_module):
    ex = object.__new__(executor_module.PyExecutor)
    ex.max_num_active_requests = 4
    ex._adp_rank_request_cap = 6
    ex.adp_router = SimpleNamespace(defers_requests=False)
    gen = executor_module.RequestType.REQUEST_TYPE_GENERATION_ONLY
    gen_items = [_Item(1, SimpleNamespace(request_type=gen))]
    mixed = gen_items + [_Item(2, SimpleNamespace(request_type=None))]
    assert executor_module._adp_route_cap(ex) == 6
    assert executor_module._adp_route_cap(ex, gen_items) == 6
    assert executor_module._adp_route_cap(ex, mixed) == 4
    del ex._adp_rank_request_cap
    assert executor_module._adp_route_cap(ex, gen_items) == 4


# --------------------------------------------------------------------------
# The real C++ KV cache manager: router decision vs fit-gate decision
# --------------------------------------------------------------------------
def test_router_decisions_match_the_fit_gate_on_the_cpp_manager():
    """On 200 random (prompt, draft length, pool state) cases the router places a request
    only where the fit gate admits it (equal decisions at the largest draft length), and
    the pages it charges are never fewer than the generation-init resize takes."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU and the C++ KV cache manager")
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KVCacheManagerV2FitProbe
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BatchDesc,
        BufferConfig,
        DataRole,
        GpuCacheTierConfig,
        KVCacheDesc,
        KVCacheManager,
        KVCacheManagerConfig,
        LayerId,
        _introspection,
    )

    tpb, window, extra, max_draft = 16, 64, 4, 7
    layers = [
        AttentionLayerConfig(
            layer_id=LayerId(i),
            buffers=[
                BufferConfig(role=DataRole("key"), size=8192),
                BufferConfig(role=DataRole("value"), size=8192),
            ],
            sliding_window_size=window if i % 2 == 0 else None,
        )
        for i in range(4)
    ]
    manager = KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=tpb, cache_tiers=[GpuCacheTierConfig(quota=64 << 20)], layers=layers
        )
    )
    gate = DisaggGenFitGate(0.95, log_every_passes=0)
    shim = SimpleNamespace(
        disagg_gen_fit_gate=gate,
        impl=manager,
        tokens_per_block=tpb,
        _kv_alloc_extra_tokens=extra,
        _get_storage_statistics=manager.get_storage_statistics,
        is_request_active=lambda request_id: True,
    )
    probe = KVCacheManagerV2FitProbe(shim, max_total_draft_tokens=max_draft, growth_tokens=0)
    grown = KVCacheManagerV2FitProbe(shim, max_total_draft_tokens=max_draft, growth_tokens=64)
    # The growth reserve is the core's own page count for a long resident growing by 64
    # tokens: at least 64 / tokens_per_block full-attention pages (the core also pre-allocates
    # the sliding-window pages of the grown capacity).
    ref = 1 << 17
    grow_desc = KVCacheDesc(capacity=ref + 64, history_length=ref, prompt_length=ref)
    base_desc = KVCacheDesc(capacity=ref, history_length=ref, prompt_length=ref)
    direct = [
        g - b
        for g, b in zip(
            _introspection.compute_slots_for_batch(manager, BatchDesc([grow_desc]), tpb),
            _introspection.compute_slots_for_batch(manager, BatchDesc([base_desc]), tpb),
        )
    ]
    assert list(grown.growth_per_resident) == direct
    assert max(direct) >= math.ceil(64 / tpb)
    assert probe.growth_per_resident == (0,) * probe.num_pool_groups
    router = _router(rank=0, size=1, probe=probe, log_every=0)
    stream = torch.cuda.Stream()
    rng = random.Random(7)

    def gate_need(prompt_len, draft):
        desc = KVCacheDesc(
            capacity=prompt_len + draft + extra, history_length=prompt_len, prompt_length=prompt_len
        )
        return list(_introspection.compute_slots_for_batch(manager, BatchDesc([desc]), tpb))

    def new_cache(prompt_len, capacity):
        kv_cache = manager.create_kv_cache(None, None, expected_prompt_length=prompt_len)
        kv_cache.enable_swa_scratch_reuse = False
        if not kv_cache.resume(stream.cuda_stream) or not kv_cache.resize(capacity, prompt_len):
            kv_cache.close()
            return None
        return kv_cache

    try:
        agree = disagree_at_max = 0
        for case in range(200):
            fillers = []
            target_util = rng.uniform(0.0, 0.97)
            while True:
                used, total = probe.used_total()
                if max(u / t for u, t in zip(used, total)) >= target_util:
                    break
                filler_len = rng.randint(16, 2_000)
                filler = new_cache(filler_len, filler_len + extra)
                if filler is None:
                    break
                fillers.append(filler)
            prompt_len = rng.randint(1, 4_000)
            draft = max_draft if case % 2 == 0 else rng.randint(0, max_draft)
            used, total = probe.used_total()
            state = _state(0, used, total)
            assignments, _, _ = router.route_requests([state], [_item(case, prompt_len)], 64)
            routed = bool(assignments[0])
            need = gate_need(prompt_len, draft)
            gate_admits = gate.decide(used, need, total).admit
            assert all(p >= n for p, n in zip(probe.need(prompt_len), need))
            if routed:
                assert gate_admits, (case, prompt_len, draft, used, total)
            if draft == max_draft:
                disagree_at_max += routed != gate_admits
            agree += routed == gate_admits
            cache = new_cache(prompt_len, prompt_len + draft + extra)
            if cache is not None:
                after, _ = probe.used_total()
                charged = [a - u for a, u in zip(after, used)]
                assert all(p >= c for p, c in zip(probe.need(prompt_len), charged))
                cache.close()
            for filler in fillers:
                filler.close()
        stream.synchronize()
        assert disagree_at_max == 0
        assert agree >= 180
    finally:
        manager.shutdown()
