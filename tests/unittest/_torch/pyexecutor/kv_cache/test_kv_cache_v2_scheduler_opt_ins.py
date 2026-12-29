# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler context opt-ins: preemption victims, context fill, store-aware ranking and
the disaggregated generation prefetch forward batch."""

import itertools
from types import SimpleNamespace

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
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _StoreLeaseTouch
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
    "TLLM_CTX_SRPT_STORE_AWARE",
    "TLLM_CTX_REQUEST_CHUNK_CAP",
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


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("opted_in", [True, False])
def test_a_failed_prepare_preempts_on_the_first_attempt(monkeypatch, opted_in, chunked):
    """Without the retry gate, the failed prepare itself frees a started context-only victim and
    ends the pass, for full and chunked context alike; not opted in, nothing is preempted."""
    if opted_in:
        _set_env(monkeypatch, TLLM_V2_CTX_ONLY_PREEMPTION=1)
    mgr = make_kv_cache_manager(
        prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 0,
        has_cache_tier_below_gpu=False,
    )
    extra = {"ctx_chunk_config": (None, 128)} if chunked else {}
    sched = make_scheduler(mgr, max_num_tokens=1000, enable_recompute_pause=False, **extra)
    requester = make_ctx_request(0, 100)
    requester.is_context_only_request = True

    reqs = [requester, _started(1, 128, context_only=True), make_ctx_request(2, 100)]
    out = sched.schedule_request(reqs, set())

    assert _victims(mgr) == ([1] if opted_in else [])
    assert ids(out.recompute_paused_requests) == ([1] if opted_in else [])
    # A preempting failure stops the pass, so request 2 does not take the freed pages; a chunked
    # failure that does not preempt skips only the failed request.
    assert sorted(ids(out.context_requests)) == ([1, 2] if chunked and not opted_in else [])


@pytest.mark.parametrize(("opted_in", "held"), [(True, False), (False, False), (True, True)])
def test_a_failed_prepare_preempts_on_a_context_worker(monkeypatch, opted_in, held):
    """A context-only first chunk whose prepare fails frees pages, or every slot can wait. The
    retry gate replays the failure without a prepare call, and the replay preempts too, unless
    completion admission holds the request back, as an attempt would."""
    if opted_in:
        _set_env(monkeypatch, TLLM_V2_CTX_ONLY_PREEMPTION=1)
    mgr = make_kv_cache_manager(
        prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 0,
        has_cache_tier_below_gpu=False,
    )
    mgr.impl.cache_tier_list = [0]  # the gate needs page counts
    mgr.impl.get_storage_statistics.return_value = [SimpleNamespace(available=0, evictable=0)]
    sched = make_scheduler(
        mgr,
        max_num_tokens=1000,
        enable_recompute_pause=False,
        ctx_chunk_config=(None, 128),
        ctx_oop_retry_gate=True,
    )
    requester = make_ctx_request(0, 100)
    requester.is_context_only_request = True
    reqs = [requester, _started(1, 128, context_only=True)]

    def prepares():
        return sum(c.args[0] is requester for c in mgr.prepare_context.call_args_list)

    sched.set_transfer_probe(lambda req: True)  # pass 1: the only victim is protected
    sched.schedule_request(reqs, set())
    assert (_victims(mgr), prepares(), sched._oop_gate_fail[0][3]) == ([], 1, "prepare")

    sched.set_transfer_probe(lambda req: False)  # pass 2: same page counts, a victim is free
    sched._ctx_scheduled_last = frozenset()
    mgr.completion_admission_blocked.side_effect = lambda req: held and req is requester
    out = sched.schedule_request(reqs, set())
    preempts = opted_in and not held
    assert prepares() == 1  # a replay
    assert _victims(mgr) == ([1] if preempts else [])
    # A replay that preempts ends the pass (STOP); otherwise it skips the request.
    assert ids(out.context_requests) == ([] if preempts else [1])
    assert (0 in sched._oop_gate_fail) is not preempts


@pytest.mark.parametrize(("configured", "expected"), [(None, 120.0), (30.0, 30.0)])
def test_srpt_max_wait_seconds_come_from_the_scheduler_config(configured, expected):
    sched = make_scheduler(
        make_kv_cache_manager(),
        context_scheduling_policy=SRPT,
        srpt_aging=True,
        srpt_max_wait_s=configured,
    )
    assert sched._ctx_srpt_max_wait_s == expected


# ---- context fill and store-aware ranking ----


def _store_sched(monkeypatch, store_tokens, tokens_per_block=128, **env):
    _set_env(monkeypatch, TLLM_CTX_REQUEST_CHUNK_CAP=CAP, TLLM_CTX_SRPT_STORE_AWARE=1, **env)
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


def test_a_store_served_first_chunk_keeps_its_unshrunk_allocation(monkeypatch):
    """Only the budget charge shrinks: the first chunk still allocates the pages of the chunk it
    was charged down from, so the connector can resize into its async hit after scheduling even
    when the other requests take the rest of the step."""
    sched, mgr = _store_sched(monkeypatch, {0: 399_000})
    warm, a, b = _req(0, 400_000), _req(1, LONG), _req(2, LONG)
    sched.schedule_request([a, b, warm], set())
    allocated = [c.args[1] for c in mgr.resize_context.call_args_list if c.args[0] is warm]
    assert warm.context_chunk_size == UNIT
    assert allocated and max(allocated) == CAP


def test_a_starved_share_ignores_the_store_estimate(monkeypatch):
    """A starved request whose store offers all but its last token still ranks by the store
    estimate, but its guaranteed share is sized from its local prefix, so it gets a runnable
    chunk instead of a single token a fresh arrival could crowd out."""
    unit, step = 32, 128
    _set_env(monkeypatch, TLLM_CTX_SRPT_STORE_AWARE=1)
    mgr = make_kv_cache_manager(enable_block_reuse=True, tokens_per_block=unit)
    mgr.probe_context_reuse.side_effect = lambda req: 0
    mgr.probe_connector_prefix.side_effect = lambda req, n: {0: step - 1}.get(req.py_request_id, 0)
    mgr.connector_loads_prefix_async.return_value = True
    sched = make_scheduler(
        mgr,
        max_num_tokens=step,
        ctx_chunk_config=(None, unit),
        context_scheduling_policy=SRPT,
        context_starvation_iterations=1,
    )
    old, fresh = _req(0, step), _req(1, step - 1)
    assert sched._uncached_tokens(old) == 1
    shares = sched._starved_ctx_shares([old], SimpleNamespace(remaining_tokens=step))
    assert shares == [unit]
    assert sched._uncached_tokens(fresh) == step - 1


@pytest.mark.parametrize(("renewed", "kept"), [(None, None), (399_998, 399_000)])
def test_a_lease_renewal_that_cannot_confirm_the_prefix_drops_its_estimate(
    monkeypatch, renewed, kept
):
    """A renewal probe that cannot answer (None) leaves no stale store estimate behind, so
    ranking and fill fall back to the local cache; an answer that still covers the ranked
    prefix keeps it."""
    sched, mgr = _store_sched(monkeypatch, {0: 399_000})
    mgr.kv_connector_manager = SimpleNamespace(capacity_only=False, enable_attention_dp=True)
    warm = _req(0, 400_000)
    assert sched._uncached_tokens(warm) == 1000
    sched._lease_touch = _StoreLeaseTouch(clock=lambda: 100.0)
    sched._lease_touch.last[0] = 0.0
    mgr.probe_connector_prefix.side_effect = lambda req, n: renewed

    sched._lease_touch_pass([warm], [])

    assert sched._store_probes[0] == kept
    assert sched._uncached_tokens(warm) == (400_000 if kept is None else 1000)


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
        if all(k == 0 for k in combo):
            # Only decoding requests: the batch is full, not merely bounded.
            assert len(out.generation_requests) == mbs, combo
