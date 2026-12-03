# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler context opt-ins: preemption victims, context fill, store-aware ranking and
the disaggregated generation prefetch forward batch."""

import itertools

import pytest
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    DISAGG_CTX_TRANS_IN_PROGRESS,
    DISAGG_GEN_TRANS_IN_PROGRESS,
    GEN_TO_COMPLETE,
    ids,
    make_ctx_request,
    make_disagg_request,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import ContextSchedulingPolicy

pytestmark = pytest.mark.cpu_only

SRPT = ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST
STEP = 16384
UNIT = 128
CAP = 8192
LONG = 800_000
ENV = (
    "TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS",
    "TLLM_V2_CTX_ONLY_PREEMPTION",
    "TLLM_CTX_SHORTEST_FIRST_STORE_AWARE",
    "TLLM_CTX_REQUEST_CHUNK_CAP",
    "TLLM_CTX_CHUNK_CAP_ELIGIBLE_SHARE",
    "TRTLLM_DISABLE_CTX_FILL",
    "TLLM_STORE_LEASE_TOUCH",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def _set_env(monkeypatch, **env):
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))


# ---- context preemption ----


def _started(request_id, position, context_only=None):
    """A started context request that has computed ``position`` prompt tokens."""
    req = make_ctx_request(request_id, 100, is_first_context_chunk=False)
    req.context_current_position = position
    req.prepopulated_prompt_len = 0
    if context_only is not None:
        req.is_context_only_request = context_only
    return req


def _preemptable():
    """A manager with GPU as the last cache level whose request 0 is out of pages."""
    return make_kv_cache_manager(
        resize_context_fn=lambda req, n: req.py_request_id != 0, has_cache_tier_below_gpu=False
    )


def _victims(mgr):
    return [c.args[0].py_request_id for c in mgr.preempt_request.call_args_list]


@pytest.mark.parametrize(("raw", "expected"), [("1", 2), ("", 3)])
def test_least_progress_victim_only_when_opted_in(monkeypatch, raw, expected):
    """Opted in: the least progressed started request; default: the newest one."""
    monkeypatch.setenv("TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS", raw)
    mgr = _preemptable()
    sched = make_scheduler(mgr, max_num_tokens=1000)
    reqs = [make_ctx_request(0, 100), _started(1, 4000), _started(2, 512), _started(3, 2048)]

    out = sched.schedule_request(reqs, set())

    assert _victims(mgr) == [expected]
    assert ids(out.recompute_paused_requests) == [expected]
    assert ids(out.context_requests) == []


@pytest.mark.parametrize(
    "protect", [None, "kv_being_sent", "open_transfer", "scheduled_last_pass", "inflight"]
)
def test_context_only_preemption_never_frees_pages_still_in_use(monkeypatch, protect):
    """Opted in, a started context-only request is preempted, unless its pages may still be read:
    its KV is being sent, a pipelined chunk's transfer is open, or its chunk may still run."""
    _set_env(monkeypatch, TLLM_V2_CTX_ONLY_PREEMPTION=1, TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS=1)
    mgr = _preemptable()
    sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False)
    requester = make_ctx_request(0, 100)
    requester.is_context_only_request = True
    victim = _started(1, 128, context_only=True)
    inflight = set()
    if protect == "kv_being_sent":
        victim.state_value = DISAGG_CTX_TRANS_IN_PROGRESS
        victim.is_context_init_state = False
    elif protect == "open_transfer":
        sched.set_transfer_probe(lambda req: req.py_request_id == 1)
    elif protect == "scheduled_last_pass":
        sched._ctx_scheduled_last = frozenset({1})
    elif protect == "inflight":
        inflight.add(victim.request_id)

    out = sched.schedule_request([requester, victim], inflight)

    if protect is None:
        assert _victims(mgr) == [1]
        assert ids(out.recompute_paused_requests) == [1]
    else:
        mgr.preempt_request.assert_not_called()


# ---- context fill and store-aware ranking ----


def _store_sched(monkeypatch, store_tokens, tokens_per_block=128, **env):
    _set_env(
        monkeypatch, TLLM_CTX_REQUEST_CHUNK_CAP=CAP, TLLM_CTX_SHORTEST_FIRST_STORE_AWARE=1, **env
    )
    mgr = make_kv_cache_manager(enable_block_reuse=True, tokens_per_block=tokens_per_block)
    mgr.probe_context_reuse.side_effect = lambda req: 0
    mgr.probe_connector_prefix.side_effect = lambda req, n: store_tokens.get(req.py_request_id, 0)
    mgr.connector_loads_prefix_async.return_value = True
    sched = make_scheduler(
        mgr, max_num_tokens=STEP, ctx_chunk_config=(None, UNIT), context_scheduling_policy=SRPT
    )
    return sched, mgr


def _req(request_id, length):
    req = make_ctx_request(request_id, length)
    req.py_connector_allocation_reported = False
    return req


def test_a_stored_prefix_ranks_ahead_and_never_covers_the_last_token(monkeypatch):
    sched, _ = _store_sched(monkeypatch, {1: 399_000, 2: 10_000}, tokens_per_block=64)
    cold, warm = make_ctx_request(0, 100_000), make_ctx_request(1, 400_000)
    assert ids(sched._order_ctx_shortest_first([cold, warm])) == [1, 0]
    assert sched._uncached_tokens(warm) == 1000
    assert sched._uncached_tokens(make_ctx_request(2, 10_000)) == 1


def test_a_store_served_first_chunk_is_charged_one_unit(monkeypatch):
    """An asynchronously served first chunk is charged one chunk unit, so the step budget left
    goes to the other context requests."""
    sched, _ = _store_sched(monkeypatch, {0: 399_000})
    warm, a, b = _req(0, 400_000), _req(1, LONG), _req(2, LONG)
    out = sched.schedule_request([a, b, warm], set())
    assert ids(out.context_requests) == [0, 1, 2]
    assert warm.context_chunk_size == UNIT


# ---- disaggregated generation prefetch: the forward batch ----


def _gen(request_id, state_value, **flags):
    req = make_gen_request(request_id)
    req.state_value = state_value
    req.is_generation_in_progress_state = False
    for name, value in flags.items():
        setattr(req, name, value)
    return req


def test_prefetch_forward_batch_never_exceeds_max_batch_size():
    """With max_batch_size + N requests held, receiving or landed ones never widen the batch."""
    mbs, prefetch = 2, 1
    makers = [
        make_gen_request,
        lambda i: _gen(i, GEN_TO_COMPLETE, is_generation_to_complete_state=True),
        lambda i: _gen(i, DISAGG_GEN_TRANS_IN_PROGRESS),
        lambda i: _gen(i, LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value),
        make_disagg_request,
    ]
    for combo in itertools.product(range(len(makers)), repeat=mbs + prefetch):
        reqs = [makers[k](i) for i, k in enumerate(combo)]
        sched = make_scheduler(make_kv_cache_manager(), max_batch_size=mbs, max_num_tokens=120)
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) + len(out.generation_requests) <= mbs, combo
