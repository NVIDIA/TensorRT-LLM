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
"""A landed pool load's request is priced by what is left to compute (TRTLLM_KV_POOL), on CPU.

The V2 scheduler memoizes a first chunk's uncached-prompt estimate (shortest-prefill-first's; the started bound's
without it). The executor's ``estimate_pass_ctx_fill`` takes it at the request's first sight, before the pass's gate
for the directory's answers -- the pool's estimate is 0 then -- and the request is bound and parked in that same pass,
so it never waits in the context state and the memo (the whole prompt) survives the load. Landed with most of its
prompt loaded, it would sort as a cold prompt: a multi-chunk start held by the started-context bound until the
aged-first rescue (a landed request could be held exactly TRTLLM_SCHED_CTX_AGED_FIRST_PASSES passes).

What matters: with the pool on, a landed request's estimate is retaken (it computes in the next pass, as a one-chunk
first chunk); a restart retakes it too and prices the whole prompt (no prefix it will not load); with the pool off
nothing is forgotten and every scheduling decision is the same as without this
code (mainline keeps its memo).
"""

import sys
from types import SimpleNamespace

import pytest
from test_scheduler_v2_bind_prefetch import LOADING, chunks, land, penv, req, setup  # noqa: F401
from test_scheduler_v2_equal_cost import GLM, env  # noqa: F401

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

pytestmark = pytest.mark.cpu_only

PROMPT, LOADED = (
    20000,
    18000,
)  # most of the prompt comes from the pool: 2,000 tokens left to compute
COLD = 20000  # a cold prompt that has started: the started-context bound (1) is full


@pytest.fixture
def pool_stubs(monkeypatch):
    """The kv_pool modules the scheduler's pool hooks import, as empty pools (no context or generation pool here)."""
    import tensorrt_llm._torch.pyexecutor.kv_pool as kv_pool_package

    ctx_side = SimpleNamespace(active=lambda: None, gates_holding=lambda: 0)
    gen_side = SimpleNamespace(active=lambda: None)
    for name, module in (("ctx_side", ctx_side), ("gen_side", gen_side)):
        monkeypatch.setitem(sys.modules, f"tensorrt_llm._torch.pyexecutor.kv_pool.{name}", module)
        monkeypatch.setattr(kv_pool_package, name, module, raising=False)


def world(penv, monkeypatch, pool_on):  # noqa: F811
    if pool_on:
        monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    else:
        monkeypatch.delenv("TRTLLM_KV_POOL", raising=False)
    penv.apply(
        GLM
    )  # equal-cost chunking with its dynamic budget: the executor's estimate_pass_ctx_fill runs
    penv.setenv("TLLM_V2_CTX_COST_DYNAMIC", "1")
    t = setup(
        penv,
        {},
        bound=1,
        TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1,
        TRTLLM_SCHED_CONNECTOR_AWARE_ESTIMATE=1,
        TRTLLM_SCHED_STARTED_CTX_SHARE=0.25,
        TRTLLM_SCHED_CTX_AGED_FIRST=1,
        TRTLLM_SCHED_CTX_AGED_FIRST_PASSES=3,
    )
    assert t.s._kv_pool_gate is pool_on and t.s.ctx_cost_dynamic is True
    t.holding = set()
    # The local radix probe: nothing for a request without a cache; None (nothing to probe) once it holds its claim.
    t.mgr.probe_context_reuse.side_effect = lambda r: None if r.py_request_id in t.holding else 0
    return t


def first_sight_then_landed(t):
    """C has started (the bound is full); A is seen while its directory answer is still out (the pool's estimate is
    0), bound and parked in the pass its answer arrived in, and lands with LOADED tokens loaded."""
    c = req(t, 1, COLD)
    t.s.schedule_request([c], set())
    c.context_current_position, c.is_first_context_chunk = 4096, False  # its first chunk ran
    a = req(t, 2, PROMPT, offer=0)
    t.s.estimate_pass_ctx_fill([c, a])  # the executor's, before the pass: A's answer is not in yet
    t.conn.offers[2] = t.reuse[2] = LOADED  # the answer came within the gate's wait
    t.s.schedule_request([c, a], set())
    assert a.state_value == LOADING  # bound and parked in this pass
    t.holding.add(2)
    land(t, a)
    a.context_current_position = LOADED  # the load placed the prefix
    return c, a


@pytest.mark.parametrize("pool_on", [False, True])
def test_a_landed_pool_request_computes_in_the_next_pass_only_with_the_pool(
    penv,  # noqa: F811  (pytest fixture)
    monkeypatch,
    pool_stubs,
    pool_on,
):
    t = world(penv, monkeypatch, pool_on)
    c, a = first_sight_then_landed(t)
    t.s.estimate_pass_ctx_fill([c, a])
    out = t.s.schedule_request([c, a], set())
    if pool_on:
        # Priced by what is left (PROMPT - LOADED): a one-chunk first chunk, ahead of the started context.
        assert t.s._uncached_prompt_tokens(a) == PROMPT - LOADED
        assert chunks(out).get(2) == PROMPT - LOADED
    else:
        # Mainline keeps the first-sight memo (the whole prompt): a multi-chunk start, held by the full bound.
        assert t.s._uncached_prompt_tokens(a) == PROMPT
        assert 2 not in chunks(out)


def test_ablation_without_the_forget_a_landed_request_stays_a_cold_prompt(
    penv,  # noqa: F811  (pytest fixture)
    monkeypatch,
    pool_stubs,
):
    """The pool on but the landed-request forget a no-op (what the scheduler did before): the first-sight memo, the
    whole prompt, holds the landed request out of the pass behind the full started-context bound."""
    monkeypatch.setattr(sv2.KVCacheV2Scheduler, "_kv_pool_forget_landed", lambda self, active: None)
    t = world(penv, monkeypatch, True)
    c, a = first_sight_then_landed(t)
    t.s.estimate_pass_ctx_fill([c, a])
    out = t.s.schedule_request([c, a], set())
    assert t.s._uncached_prompt_tokens(a) == PROMPT and 2 not in chunks(out)


def test_a_restart_prices_the_whole_prompt_again(penv, monkeypatch, pool_stubs):  # noqa: F811
    """The opposite error: a request restarting from its prompt (a bad verdict, a failed load) is offered nothing, so
    its retaken estimate is the whole prompt -- it never sorts small and then needs a long prefill."""
    t = world(penv, monkeypatch, True)
    c, a = first_sight_then_landed(t)
    t.s.schedule_request([c, a], set())
    assert t.s._uncached_prompt_tokens(a) == PROMPT - LOADED
    # The executor's restart: resources freed, rewound, no connector offer, then the scheduler forgets.
    t.holding.discard(2)
    a.context_current_position, a.is_first_context_chunk = 0, True
    t.conn.offers[2] = 0
    t.s.forget_pool_context_estimate(2)
    assert t.s._uncached_prompt_tokens(a) == PROMPT


def run_passes(t):
    """A fixed sequence on the scheduler: C starts, A is first seen with its answer out, parks, lands, then passes until
    it computes, then a restart's forget; the decisions of every pass."""
    log = []
    c, a = first_sight_then_landed(t)
    for _ in range(5):
        t.s.estimate_pass_ctx_fill([c, a])
        out = t.s.schedule_request([c, a], set())
        log.append(sorted(chunks(out).items()))
        for r in out.context_requests:
            r.context_current_position += r.context_chunk_size
            r.is_first_context_chunk = False
    t.s.forget_pool_context_estimate(2)
    log.append(dict(t.s._shortest_prefill_first._uncached_estimate))
    return log


def test_with_the_pool_off_every_decision_is_mainlines(penv, monkeypatch, pool_stubs):  # noqa: F811
    """With TRTLLM_KV_POOL off the scheduler never forgets an estimate -- the same
    decisions pass for pass as with this change's two calls made no-ops."""

    def forbidden(self, request_id):
        raise AssertionError("an estimate forgotten with the pool off")

    monkeypatch.setattr(sv2.ShortestPrefillFirstOrder, "forget", forbidden)
    with_change = run_passes(world(penv, monkeypatch, False))
    monkeypatch.setattr(sv2.KVCacheV2Scheduler, "_kv_pool_forget_landed", lambda self, active: None)
    monkeypatch.setattr(
        sv2.KVCacheV2Scheduler, "forget_pool_context_estimate", lambda self, request_id: None
    )
    without = run_passes(world(penv, monkeypatch, False))
    assert with_change == without
