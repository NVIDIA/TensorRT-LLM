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
"""Attention-DP context step balance (scheduler/adp_ctx_balance.py) and its executor side
(PyExecutor._balance_adp_ctx_step), plus the context-work placement engagement."""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.adp_ctx_balance import (
    ContextChunk,
    ContextStepCostModel,
    plan_context_trim,
    rank_context_cost_us,
)
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

pytestmark = pytest.mark.cpu_only

MODEL = ContextStepCostModel(
    local_us_per_token=6.7, attn_us_per_token_prefix=2.0e-5, max_trim_fraction=0.5
)
BLOCK = 128


def _chunk(tokens, prefix, trimmable=True):
    return ContextChunk(tokens=tokens, prefix=prefix, trimmable=trimmable, align=BLOCK)


# A heavy rank (a long conversation's middle chunk after 400K) against a light one (fresh prompts).
HEAVY = [_chunk(4096, 120_000, trimmable=False), _chunk(8192, 400_000)]
LIGHT = [_chunk(8192, 0, trimmable=False), _chunk(8192, 0, trimmable=False)]


def _costs(*rank_chunks):
    return [rank_context_cost_us(MODEL, chunks) for chunks in rank_chunks]


def test_cost_model_rejects_invalid_settings():
    with pytest.raises(ValueError):
        ContextStepCostModel(local_us_per_token=1.0, attn_us_per_token_prefix=0.0, token_grain=0)
    with pytest.raises(ValueError):
        ContextStepCostModel(
            local_us_per_token=1.0, attn_us_per_token_prefix=0.0, max_trim_fraction=1.0
        )


def test_only_the_heaviest_rank_trims_its_tail_chunk_toward_the_lighter_rank():
    costs = _costs(HEAVY, LIGHT)
    assert plan_context_trim(MODEL, costs, 1, LIGHT) == [c.tokens for c in LIGHT]
    plan = plan_context_trim(MODEL, costs, 0, HEAVY)
    assert plan[0] == HEAVY[0].tokens  # not trimmable
    assert 0 < plan[1] < HEAVY[1].tokens
    assert (HEAVY[1].prefix + plan[1]) % BLOCK == 0
    after = rank_context_cost_us(MODEL, [_chunk(t, c.prefix) for t, c in zip(plan, HEAVY)])
    # It reaches the lighter rank's cost, overshooting by less than one block of the tail chunk.
    one_block = MODEL.chunk_cost_us(BLOCK, HEAVY[1].prefix + plan[1])
    assert costs[1] - one_block <= after <= costs[1]


def test_balanced_steps_and_ranks_without_backlog_are_left_alone():
    same = [_chunk(8192, 100_000), _chunk(8192, 100_000)]
    assert plan_context_trim(MODEL, _costs(same, same), 0, same) == [8192, 8192]
    costs = _costs(HEAVY, LIGHT)
    assert plan_context_trim(MODEL, [costs[0], 0], 0, HEAVY) == [c.tokens for c in HEAVY]
    assert plan_context_trim(MODEL, costs, 0, HEAVY, rank_has_backlog=[True, False]) == [
        c.tokens for c in HEAVY
    ]


# ---- executor side ----


def _req(rid, chunk, position, *, first=False, last=False, **extra):
    prompt_len = position + chunk + (0 if last else 4 * BLOCK)
    fields = dict(
        py_request_id=rid,
        context_chunk_size=chunk,
        context_remaining_length=prompt_len - position,
        context_current_position=position,
        prompt_len=prompt_len,
        is_first_context_chunk=first,
        is_last_context_chunk=last,
        is_dummy=False,
        is_disagg_generation_init_state=False,
        is_context_init_state=True,
        py_ced_replay=None,
        py_multimodal_data=None,
    )
    fields.update(extra)
    return SimpleNamespace(**fields)


class _Dist:
    def __init__(self, rank, peer_rows):
        self.tp_rank = rank
        self.peer_rows = peer_rows
        self.calls = []

    def tp_allgather_int64(self, values):
        self.calls.append(list(values))
        rows = list(self.peer_rows)
        rows.insert(self.tp_rank, list(values))
        return np.asarray(rows, dtype=np.int64)


def _executor(rank, peer_rows, active):
    executor = object.__new__(PyExecutor)
    executor._adp_ctx_step_cost = ContextStepCostModel(
        local_us_per_token=6.7, attn_us_per_token_prefix=2.0e-5
    )
    executor.dist = _Dist(rank, peer_rows)
    executor.scheduler = SimpleNamespace(
        chunk_unit_size=BLOCK, context_prefix_estimate=lambda req: req.context_current_position
    )
    executor.kv_cache_manager = SimpleNamespace(tokens_per_block=BLOCK)
    executor.active_requests = active
    return executor


def _heavy_batch():
    return [_req(1, 4096, 120_000, first=True, last=True), _req(2, 8192, 400_000)]


def _batch_cost(reqs):
    model = ContextStepCostModel(local_us_per_token=6.7, attn_us_per_token_prefix=2.0e-5)
    chunks = [ContextChunk(r.context_chunk_size, r.context_current_position) for r in reqs]
    return rank_context_cost_us(model, chunks)


def test_heaviest_rank_shortens_its_started_middle_chunk_after_one_allgather():
    batch = _heavy_batch()
    light = _batch_cost([_req(9, 8192, 0, first=True, last=True)] * 2)
    executor = _executor(0, [[light, 0, 1]], active=list(batch))
    executor._balance_adp_ctx_step(batch, [])
    assert executor.dist.calls == [[_batch_cost(_heavy_batch()), 0, 1]]
    assert batch[0].context_chunk_size == 4096  # first and last chunk: left alone
    assert 0 < batch[1].context_chunk_size < 8192
    assert (400_000 + batch[1].context_chunk_size) % BLOCK == 0


@pytest.mark.parametrize(
    "peer_row",
    [
        [1, 1, 1],  # a peer runs generation work
        [0, 0, 1],  # a peer has no context work in the step
        [1, 0, 0],  # a peer has no context work after the step
    ],
)
def test_steps_that_cannot_balance_are_left_alone(peer_row):
    batch = _heavy_batch()
    executor = _executor(0, [peer_row], active=list(batch))
    executor._balance_adp_ctx_step(batch, [])
    assert len(executor.dist.calls) == 1
    assert [r.context_chunk_size for r in batch] == [4096, 8192]


@pytest.mark.parametrize(
    "extra",
    [
        dict(is_dummy=True),
        dict(is_disagg_generation_init_state=True),
        dict(py_multimodal_data={"image": 1}),
        dict(is_first_context_chunk=True),
        dict(is_last_context_chunk=True),
    ],
)
def test_requests_that_pin_their_chunk_are_not_trimmable(extra):
    executor = _executor(0, [], active=[])
    assert executor._adp_ctx_chunk(_req(1, 8192, 400_000), BLOCK).trimmable
    assert not executor._adp_ctx_chunk(_req(1, 8192, 400_000, **extra), BLOCK).trimmable


def _resolver(**overrides):
    executor = object.__new__(PyExecutor)
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.chunk_unit_size = BLOCK
    fields = dict(
        enable_attention_dp=True,
        dist=SimpleNamespace(tp_size=2, pp_size=1, cp_size=1, tp_rank=0),
        _is_kv_manager_v2=True,
        scheduler=scheduler,
        attention_dp_enable_balance=False,
    )
    fields.update(overrides)
    for key, value in fields.items():
        setattr(executor, key, value)
    return executor


def test_the_balance_engages_only_on_a_chunked_v2_attention_dp_executor():
    assert _resolver()._resolve_adp_ctx_step_cost(MODEL) is MODEL
    assert _resolver()._resolve_adp_ctx_step_cost(None) is None
    assert _resolver(enable_attention_dp=False)._resolve_adp_ctx_step_cost(MODEL) is None
    pipelined = SimpleNamespace(tp_size=2, pp_size=2, cp_size=1, tp_rank=0)
    assert _resolver(dist=pipelined)._resolve_adp_ctx_step_cost(MODEL) is None
    assert _resolver(_is_kv_manager_v2=False)._resolve_adp_ctx_step_cost(MODEL) is None
    assert _resolver(attention_dp_enable_balance=True)._resolve_adp_ctx_step_cost(MODEL) is None


def test_scheduler_prefix_estimate_uses_the_store_probe_for_a_first_chunk():
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler._store_probes = {7: 96_000, 8: None}
    assert scheduler.context_prefix_estimate(_req(7, 4096, 50_000)) == 50_000
    probed = _req(7, 4096, 2_048, first=True)
    probed.prompt_len = 100_000
    assert scheduler.context_prefix_estimate(probed) == 96_000
    assert scheduler.context_prefix_estimate(_req(8, 4096, 2_048, first=True)) == 2_048


@pytest.mark.parametrize(
    "executor_kwargs, router_kwargs, requested, want",
    [
        ({}, {}, True, True),
        ({}, {}, False, False),
        ({"enable_attention_dp": False}, {}, True, False),
        ({}, {"kv_balanced_admission": True}, True, False),
    ],
)
def test_context_work_routing_engagement(executor_kwargs, router_kwargs, requested, want):
    router = DefaultADPRouter(
        SimpleNamespace(tp_rank=0, tp_size=2, pp_size=1, has_cp_helix=False), **router_kwargs
    )
    fields = dict(
        enable_attention_dp=True,
        dist=SimpleNamespace(tp_size=2, tp_rank=0, has_cp_helix=False),
        adp_router=router,
    )
    fields.update(executor_kwargs)
    executor = SimpleNamespace(**fields)
    assert PyExecutor._adp_ctx_work_route_engaged(executor, requested) is want
