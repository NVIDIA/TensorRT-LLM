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
"""Attention-DP decode deferral (scheduler/adp_decode_defer.py): the planner, the rotation of held
requests, the decode-work fields of the rank-state wire and the router wiring."""

import random
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.adp_decode_defer import (
    DecodeDeferPolicy,
    DecodeStepCostModel,
    plan_decode_deferral,
)
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ADPRouter, DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only

MODEL = DecodeStepCostModel()


def _step_eq(n, kv, held, model=MODEL):
    """Throughput-equivalent step: the held requests' lost progress charged at the step rate."""
    nn = [a - h for a, h in zip(n, held)]
    kk = [k - (k / a if a else 0.0) * h for k, a, h in zip(kv, n, held)]
    total, k = sum(n), sum(held)
    return (model.fixed_us + model.step_us(nn, kk)) * total / (total - k) - model.fixed_us


def test_balanced_fleet_or_single_rank_holds_nothing():
    assert plan_decode_deferral([10] * 32, [1_800_000] * 32, MODEL) == [0] * 32
    assert plan_decode_deferral([10], [1_000_000], MODEL) == [0]


def test_unique_largest_rank_holds_one_and_shortens_the_step():
    n = [10] * 32
    kv = [1_800_000] * 32
    n[5], kv[5] = 11, 1_980_000
    held = plan_decode_deferral(n, kv, MODEL)
    assert held == [1 if r == 5 else 0 for r in range(32)]
    assert _step_eq(n, kv, held) < MODEL.step_us(n, kv)
    # A large break-even factor blocks the small saving.
    assert plan_decode_deferral(n, kv, DecodeStepCostModel(break_even_factor=1e6)) == [0] * 32


def test_greedy_never_raises_the_throughput_equivalent_step():
    rng = random.Random(7)
    for _ in range(500):
        nr = rng.choice([16, 32])
        n = [rng.randint(6, 14) for _ in range(nr)]
        kv = [sum(int(rng.lognormvariate(11.8, 0.8)) for _ in range(c)) for c in n]
        held = plan_decode_deferral(n, kv, MODEL)
        assert all(0 <= h <= MODEL.max_per_rank for h in held)
        assert all(h < c or c == 0 for h, c in zip(held, n))
        assert _step_eq(n, kv, held) <= MODEL.step_us(n, kv) + 1e-6


@pytest.mark.parametrize("world,armed", [(32, True), (8, False)])
def test_arming(world, armed):
    assert (DecodeDeferPolicy.for_rank(rank=0, world=world) is not None) == armed
    assert DecodeDeferPolicy.for_rank(rank=0, world=world, pipeline_parallel=True) is None


def _req(rid, prompt=1000):
    return SimpleNamespace(py_request_id=rid, py_orig_prompt_len=prompt)


def _pass(policy, reqs, want):
    """One scheduler pass as the router and the scheduler run it: prepare, a planned count, select."""
    policy.prepare(reqs)
    policy._pending = want
    return policy.select(reqs)


def test_select_holds_only_prepared_requests_once_per_plan():
    p = DecodeDeferPolicy(rank=0, world=32, model=MODEL)
    reqs = [_req(i, prompt=1000 + i) for i in range(4)]
    assert p.select(reqs) == set()
    assert _pass(p, reqs, 1) == {3}
    assert p.select(reqs) == set()
    # A plan without this pass's preparation holds nothing.
    p._pending = 1
    assert p.select(reqs) == set()


def test_select_rotates_never_holds_every_candidate():
    p = DecodeDeferPolicy(rank=0, world=32, model=MODEL, min_gap_iters=2)
    reqs = [_req(i, prompt=1000 + i) for i in range(4)]
    held = [next(iter(_pass(p, reqs, 1))) for _ in range(8)]
    # Never-held requests first, longest prompt first; then the one held longest ago.
    assert held == [3, 2, 1, 0, 3, 2, 1, 0]
    many = DecodeDeferPolicy(rank=0, world=32, model=DecodeStepCostModel(max_per_rank=5))
    assert len(_pass(many, [_req(1), _req(2), _req(3)], 5)) == 2
    assert _pass(many, [_req(1)], 1) == set()


def test_force_holds_on_every_rank():
    p = DecodeDeferPolicy(rank=2, world=4, model=MODEL, force=1)
    assert p.plan([3, 1, 5, 0], [0, 0, 0, 0]) == [1, 0, 1, 0]
    assert p._pending == 1


def test_decode_work_rides_the_rank_state_only_when_asked():
    state = RankState(rank=3, num_active_requests=4, num_active_tokens=99)
    state.num_decode_requests, state.num_decode_tokens = 3, 77
    state.num_decode_holdable, state.num_decode_hold_tokens = 1, 20
    plain = state.serialize()
    assert RankState.deserialize(plain).num_decode_requests == 0
    wire = state.serialize(include_decode_work=True)
    assert wire[:-4] == plain and wire[-4:] == [3, 77, 1, 20]
    assert RankState.deserialize(wire, include_decode_work=True) == state
    with pytest.raises(ValueError):
        RankState.deserialize([1, 2, 3, 4], include_decode_work=True)


def _dist(rank, world):
    dist = MagicMock()
    dist.tp_rank = rank
    dist.tp_size = world
    dist.has_cp_helix = False
    dist.pp_size = 1
    return dist


def test_rank_state_counts_generation_requests_only():
    router = DefaultADPRouter(dist=_dist(0, 32), kv_balanced_admission=True, decode_defer=True)
    reqs = [
        Mock(state=LlmRequestState.GENERATION_IN_PROGRESS, py_orig_prompt_len=100, py_request_id=0),
        Mock(
            state=LlmRequestState.DISAGG_GENERATION_INIT, py_orig_prompt_len=1000, py_request_id=1
        ),
        Mock(state=LlmRequestState.GENERATION_IN_PROGRESS, py_orig_prompt_len=30, py_request_id=2),
        Mock(
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            py_orig_prompt_len=5,
            py_request_id=3,
            is_attention_dp_dummy=True,
        ),
    ]
    state = router._build_local_rank_state(reqs, None, None, 0)
    assert (state.num_decode_requests, state.num_decode_tokens) == (2, 130)


@pytest.mark.parametrize(
    "world,kv_balanced,armed", [(32, True, True), (8, True, False), (32, False, False)]
)
def test_router_arms_on_large_generation_workers_of_an_opted_in_model(world, kv_balanced, armed):
    router = DefaultADPRouter(
        dist=_dist(0, world), kv_balanced_admission=kv_balanced, decode_defer=True
    )
    assert (router.decode_defer is not None) == armed


def test_model_without_the_hook_gets_no_deferral():
    """KV-balanced admission alone (a model that does not set RuntimeHooks.adp_decode_defer) defers nothing
    and keeps main's admission plan (no step-cost score)."""
    adp_config = AttentionDpConfig(enable_kv_balanced_admission=True)
    router = ADPRouter.create(
        dist=_dist(0, 32), has_seq_slot_headroom=False, attention_dp_config=adp_config
    )
    assert isinstance(router, DefaultADPRouter)
    assert router.kv_balanced_admission
    assert router.decode_defer is None
    assert router.admission_score_tokens is None
    assert router.rank_state_payload_width(False) == len(RankState(rank=0).serialize(False))
    opted_in = ADPRouter.create(
        dist=_dist(0, 32),
        has_seq_slot_headroom=False,
        attention_dp_config=adp_config,
        decode_defer=True,
    )
    assert opted_in.decode_defer is not None
    assert opted_in.admission_score_tokens is not None


def test_router_gathers_decode_work_and_plans():
    world = 32
    router = DefaultADPRouter(dist=_dist(5, world), kv_balanced_admission=True, decode_defer=True)
    active = [
        Mock(
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            py_orig_prompt_len=198_000,
            py_request_id=i,
        )
        for i in range(11)
    ]
    others = []
    for r in range(world):
        s = RankState(rank=r, num_active_requests=10, num_active_tokens=1_800_000)
        s.num_decode_requests, s.num_decode_tokens = 10, 1_800_000
        s.num_decode_holdable, s.num_decode_hold_tokens = 1, 180_000
        others.append(s)
    sent = {}

    def allgather(local):
        sent["local"] = local
        mine = RankState.deserialize(local, include_decode_work=True)
        return [
            (mine if r == 5 else others[r]).serialize(include_decode_work=True)
            for r in range(world)
        ]

    # Until the startup agreement turns the int64 form on, the router keeps main's int64 rank-state all-gather.
    router.dist.tp_allgather_int64.side_effect = lambda local: np.asarray(
        allgather(local), dtype=np.int64
    )
    states = router.gather_all_rank_states(active)
    assert sent["local"][-4:] == [11, 11 * 198_000, 1, 198_000]
    assert states[5].num_decode_requests == 11
    assert router.decode_defer._pending == 1
