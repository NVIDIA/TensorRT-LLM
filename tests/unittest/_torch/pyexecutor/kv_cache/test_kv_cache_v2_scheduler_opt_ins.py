# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler context opt-ins: preemption victims, context fill, store-aware ranking, the
disaggregated generation prefetch forward batch and the out-of-pages context retry gate."""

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
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    _OOP_GATE_MAX_SKIP,
    ScheduleAction,
    _StoreLeaseTouch,
)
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
    "TRTLLM_CTX_OOP_RETRY_GATE",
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


# ---- out-of-pages context retry gate ----

# The (free, evictable) pages of each pool group when the first chunk fails, per cache level.
GPU_PAGES = [(2, 6), (0, 4)]
HOST_PAGES = [(4, 0), (4, 0)]


class _PageCounts:
    """Storage statistics stand-in: the (free, evictable) pages of each pool group per cache level,
    GPU first. Its available count holds both, as the native count does."""

    cache_tier_list = ("gpu", "host")

    def __init__(self):
        self.levels = [list(GPU_PAGES), list(HOST_PAGES)]
        self.reads = 0

    def get_storage_statistics(self, cache_level):
        self.reads += 1
        return [
            SimpleNamespace(free=free, evictable=evictable, available=free + evictable)
            for free, evictable in self.levels[cache_level]
        ]


def _gate_scheduler(gate=True):
    """A chunked scheduler whose first chunks fail to prepare, as with a full KV cache."""
    mgr = make_kv_cache_manager(prepare_context_fn=lambda req: False)
    mgr.impl = _PageCounts()
    sched = make_scheduler(
        mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64), ctx_oop_retry_gate=gate
    )
    return sched, mgr


def _fail_first_chunk(sched, req):
    """Record a first chunk that failed to prepare, as a scheduling pass does."""
    assert sched._oop_gate_track
    sched._oop_gate_fail_kind = "prepare"
    sched._oop_gate_record(req, True, ScheduleAction.SKIP)


def _replays(sched, req, passes=1):
    """After *passes* more passes, whether the gate replays the failure instead of an attempt."""
    sched._oop_gate_iter += passes
    sched._oop_gate_begin_phase2([req])
    budget = SimpleNamespace(remaining_tokens=None)
    return sched._oop_gate_check(req, budget, lambda _: False) is ScheduleAction.SKIP


@pytest.mark.parametrize(
    ("gpu", "host"),
    [
        (GPU_PAGES, [(9, 0), (4, 0)]),
        ([(3, 5), (0, 4)], [(3, 1), (4, 0)]),
        ([(0, 8), (0, 4)], HOST_PAGES),
    ],
    ids=["host_pages_freed", "gpu_page_offloaded_to_host", "gpu_free_pages_turned_evictable"],
)
def test_oop_gate_replays_without_more_gpu_room(gpu, host):
    """A lower cache level's rise gives the first chunk no GPU room, and neither do pages that only
    move between free and evictable. The gate keeps replaying the failure."""
    sched, mgr = _gate_scheduler()
    req = make_ctx_request(0, 500)
    _fail_first_chunk(sched, req)
    mgr.impl.levels = [gpu, host]
    assert _replays(sched, req)


@pytest.mark.parametrize(
    "gpu",
    [[(3, 6), (0, 4)], [(2, 7), (0, 4)], [(2, 6), (1, 4)]],
    ids=["gpu_page_freed", "gpu_page_turned_reusable", "second_pool_group"],
)
def test_oop_gate_attempts_once_gpu_room_rises(gpu):
    """More free or evictable GPU pages in any pool group end the replay, so the next pass
    attempts."""
    sched, mgr = _gate_scheduler()
    req = make_ctx_request(0, 500)
    _fail_first_chunk(sched, req)
    mgr.impl.levels[0] = gpu
    assert not _replays(sched, req)


def test_oop_gate_pass_cap_still_ends_the_replay():
    """Without more GPU room, the replay still ends after the request's pass cap."""
    sched, mgr = _gate_scheduler()
    req = make_ctx_request(5, 500)
    cap = _OOP_GATE_MAX_SKIP + 5 % _OOP_GATE_MAX_SKIP
    _fail_first_chunk(sched, req)
    mgr.impl.levels[1] = [(9, 0), (4, 0)]
    assert _replays(sched, req, passes=cap - 1)
    assert not _replays(sched, req)


@pytest.mark.parametrize(("gate", "env"), [(None, None), (True, "0")], ids=["default", "env_off"])
def test_oop_gate_off_prepares_every_pass(monkeypatch, gate, env):
    """Off by default, or turned off over a model opt-in, the gate reads no page counts, and every
    pass prepares the first chunk again."""
    if env is not None:
        monkeypatch.setenv("TRTLLM_CTX_OOP_RETRY_GATE", env)
    sched, mgr = _gate_scheduler(gate)
    req = make_ctx_request(0, 500)
    sched.schedule_request([req], set())
    per_pass = mgr.prepare_context.call_count
    sched.schedule_request([req], set())
    sched.schedule_request([req], set())
    assert not sched._oop_gate_track
    assert per_pass > 0
    assert mgr.prepare_context.call_count == 3 * per_pass
    assert mgr.impl.reads == 0


@pytest.mark.parametrize(("gate", "env"), [(True, None), (None, "1")], ids=["opt_in", "env_on"])
def test_oop_gate_skips_preparation_until_gpu_room_rises(monkeypatch, gate, env):
    """With the gate on, a first chunk that failed to prepare waits while only host pages free up.
    It prepares again once GPU room rises."""
    if env is not None:
        monkeypatch.setenv("TRTLLM_CTX_OOP_RETRY_GATE", env)
    sched, mgr = _gate_scheduler(gate)
    req = make_ctx_request(0, 500)
    sched.schedule_request([req], set())
    assert sched._oop_gate_track
    assert mgr.prepare_context.call_count == 1
    mgr.impl.levels[1] = [(9, 0), (4, 0)]
    sched.schedule_request([req], set())
    assert mgr.prepare_context.call_count == 1
    mgr.impl.levels[0] = [(3, 6), (0, 4)]
    sched.schedule_request([req], set())
    assert mgr.prepare_context.call_count == 2
