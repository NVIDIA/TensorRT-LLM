# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheV2Scheduler context opt-ins: preemption victims, context fill, store-aware ranking and
the disaggregated generation prefetch forward batch."""

import itertools
from types import SimpleNamespace
from unittest.mock import Mock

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
    _StoreLeaseTouch,
)
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextSchedulingPolicy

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
    "TLLM_CTX_SRPT_MAX_WAIT_PASSES",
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


def test_a_failed_prepare_never_reports_a_ledger_shortfall_under_guaranteed_no_evict(monkeypatch):
    """GUARANTEED_NO_EVICT gives nothing up, and a prepare can fail before the completion ledger
    admitted the request, so the failure neither preempts nor reports a ledger shortfall."""
    _set_env(monkeypatch, TLLM_V2_CTX_ONLY_PREEMPTION=1)
    mgr = make_kv_cache_manager(
        prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id != 0,
        has_cache_tier_below_gpu=False,
    )
    sched = make_scheduler(
        mgr,
        max_num_tokens=1000,
        enable_recompute_pause=False,
        scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
    )
    monkeypatch.setattr(sched, "_report_completion_shortfall", report := Mock())
    requester = make_ctx_request(0, 100)
    requester.is_context_only_request = True

    sched.schedule_request([requester, _started(1, 128, context_only=True)], set())

    assert _victims(mgr) == [] and not report.called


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
    # The failed prepare left a retry entry for the requester; nothing was preempted.
    assert (_victims(mgr), prepares(), 0 in sched._oop_gate_fail) == ([], 1, True)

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


@pytest.mark.parametrize(
    ("aging", "configured", "warns"),
    [(False, 30.0, True), (True, 30.0, False), (False, None, False)],
)
def test_an_ignored_srpt_max_wait_is_reported(monkeypatch, aging, configured, warns):
    warning = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger.warning", warning
    )
    sched = make_scheduler(
        make_kv_cache_manager(),
        context_scheduling_policy=SRPT,
        srpt_aging=aging,
        srpt_max_wait_s=configured,
    )
    assert sched._ctx_srpt_max_wait_s == (30.0 if aging else 0.0)
    assert any("context_srpt_max_wait_s" in c.args[0] for c in warning.call_args_list) is warns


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


def test_prefetch_reserves_pages_and_waits_for_more_free_blocks() -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=3)
    sched.set_prefetch_batch_size(2)
    requests = [
        make_gen_request(0),
        make_gen_request(1),
        _gen(2, DISAGG_GEN_TRANS_IN_PROGRESS),
        make_disagg_request(3, prompt_len=512),
        make_disagg_request(4, prompt_len=128),
    ]
    manager.num_free_gpu_blocks.side_effect = [5, 1, 5, 6, 4, 4, 2]
    for expected_reads in (2, 3):
        out = sched.schedule_request(requests, set())
        assert ids(out.generation_requests) == [0, 1]
        assert not out.fitting_disagg_gen_init_requests
        assert manager.num_free_gpu_blocks.call_count == expected_reads
    manager.prepare_disagg_gen_init.assert_called_once_with(requests[3])
    requests[3].set_prepopulated_prompt_len.assert_called_once_with(0, manager.tokens_per_block)
    out = sched.schedule_request(requests, set())
    assert ids(out.fitting_disagg_gen_init_requests) == [3, 4]


def test_prefetch_retries_growth_without_more_free_blocks() -> None:
    manager = make_kv_cache_manager()
    manager.prefetch_growth_fits.side_effect = [False, False, True]
    sched = make_scheduler(manager, max_batch_size=4)
    sched.set_prefetch_batch_size(4)
    running = [make_gen_request(i) for i in range(4)]
    waiting = [make_disagg_request(i) for i in range(4, 8)]
    requests = [*running, *waiting]
    for step in range(_OOP_GATE_MAX_SKIP + 1):
        out = sched.schedule_request(requests, set())
        assert not out.fitting_disagg_gen_init_requests
        attempts = 1 if step < _OOP_GATE_MAX_SKIP else 2
        assert manager.prepare_disagg_gen_init.call_count == attempts
        assert manager.num_free_gpu_blocks.call_count == step + 1 + attempts
    assert manager.prepare_disagg_gen_init.call_args.args[0] is waiting[0]
    # The next request can start immediately when the head leaves.
    out = sched.schedule_request([*running, waiting[1]], set())
    assert ids(out.fitting_disagg_gen_init_requests) == [5]


def test_prefetch_skip_preserves_earlier_admissions_and_later_decodes() -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=2)
    sched.set_prefetch_batch_size(2)
    manager.num_free_gpu_blocks.side_effect = [8, 5, 5, 1]
    waiting = [make_disagg_request(i) for i in range(2, 5)]
    out = sched.schedule_request([make_gen_request(0), *waiting, make_gen_request(1)], set())
    assert ids(out.fitting_disagg_gen_init_requests) == [2]
    assert ids(out.generation_requests) == [0, 1]
    assert manager.prepare_disagg_gen_init.call_count == 2
    waiting[1].set_prepopulated_prompt_len.assert_called_once_with(0, manager.tokens_per_block)


def test_prefetch_stops_after_failed_preparation_for_this_pass_only() -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=2)
    sched.set_prefetch_batch_size(2)
    first, second = make_disagg_request(2), make_disagg_request(3)
    requests = [make_gen_request(0), make_gen_request(1), first, second]
    manager.prepare_disagg_gen_init.side_effect = [False]
    assert not sched.schedule_request(requests, set()).fitting_disagg_gen_init_requests
    manager.prepare_disagg_gen_init.assert_called_once_with(first)
    second.set_prepopulated_prompt_len.assert_not_called()
    manager.prepare_disagg_gen_init.side_effect = [True, True]
    assert ids(sched.schedule_request(requests, set()).fitting_disagg_gen_init_requests) == [2, 3]


def test_oldest_receive_takes_the_next_regular_seat_under_continuous_arrivals() -> None:
    # Three decodes, a landed receive and a retiring request leave 106 blocks.
    # The oldest needs 104. Only the younger receives leave four blocks free.
    free = 106

    def prepare(req: Mock) -> bool:
        nonlocal free
        if req.prompt_len > free:
            return False
        free -= req.prompt_len
        manager.kv_cache_map[req.py_request_id] = SimpleNamespace(num_blocks=req.prompt_len)
        return True

    def release(req: Mock) -> None:
        nonlocal free
        free += manager.kv_cache_map.pop(req.py_request_id).num_blocks

    manager = make_kv_cache_manager(tokens_per_block=1, prepare_disagg_gen_init_fn=prepare)
    manager.free_resources.side_effect = release
    manager.num_free_gpu_blocks.side_effect = lambda: free
    sched = make_scheduler(manager, max_batch_size=4)
    sched.set_prefetch_batch_size(4)
    running = [make_gen_request(i) for i in range(3)]
    retiring = _gen(3, GEN_TO_COMPLETE, is_generation_to_complete_state=True)
    landed = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
    oldest = make_disagg_request(5, prompt_len=104)
    first, second = make_disagg_request(6), make_disagg_request(7)
    full = [*running, retiring, _gen(4, landed), oldest]
    out = sched.schedule_request([*full, first, second], set())
    assert not out.fitting_disagg_gen_init_requests
    manager.prepare_disagg_gen_init.assert_called_once_with(oldest)
    # A regular seat does not require the prefetch reserve or a higher free block count.
    out = sched.schedule_request(
        [*running, retiring, oldest, first, second, make_disagg_request(8)], set()
    )
    assert ids(out.fitting_disagg_gen_init_requests) == [5]


def test_adp_padding_keeps_the_last_regular_receive_seat() -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=2)
    sched.set_prefetch_batch_size(2)
    dummy = make_gen_request(2)
    dummy.is_attention_dp_dummy = True
    manager.num_free_gpu_blocks.side_effect = [3, 1]
    requests = [_gen(0, DISAGG_GEN_TRANS_IN_PROGRESS), make_disagg_request(1), dummy]
    out = sched.schedule_request(requests, set())
    assert ids(out.generation_requests) == [2]
    assert ids(out.fitting_disagg_gen_init_requests) == [1]
    manager.num_free_gpu_blocks.assert_not_called()


def test_prefetch_keeps_running_decodes_before_received_requests() -> None:
    sched = make_scheduler(make_kv_cache_manager(), max_batch_size=3)
    sched.set_prefetch_batch_size(2)
    received = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
    out = sched.schedule_request([_gen(0, received), _gen(1, received), make_gen_request(2)], set())
    assert ids(out.generation_requests) == [2, 0]


def _gpu_only_manager(free: int) -> Mock:
    def allocate(blocks: int) -> bool:
        nonlocal free
        if blocks > free:
            return False
        free -= blocks
        return True

    manager = make_kv_cache_manager(
        has_cache_tier_below_gpu=False,
        tokens_per_block=UNIT,
        prepare_disagg_gen_init_fn=lambda req: allocate(req.prompt_len // UNIT),
    )
    manager.num_free_gpu_blocks.side_effect = lambda: free
    manager.try_allocate_generation.side_effect = (
        lambda req: req.get_num_tokens() % UNIT != 0 or allocate(1)
    )
    return manager


def test_landed_receive_grows_before_a_new_receive() -> None:
    # The first forward needs one block. The new receive would take all four.
    manager = _gpu_only_manager(4)
    sched = make_scheduler(manager, max_batch_size=4, enable_recompute_pause=False)
    sched.set_prefetch_batch_size(4)
    landed = _gen(0, LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value)
    landed.get_num_tokens.return_value = 60 * UNIT
    new = make_disagg_request(1, prompt_len=4 * UNIT)

    out = sched.schedule_request([landed, new], set())
    assert ids(out.generation_requests) == [0]
    assert not out.fitting_disagg_gen_init_requests
    assert manager.num_free_gpu_blocks() == 3


@pytest.mark.parametrize("regular", [1, 2, 3])
def test_failed_regular_receive_cannot_lend_its_seat_to_prefetch(regular: int) -> None:
    # The first prompt cannot fit. Each remaining regular prompt takes two blocks.
    # The first surplus prompt would consume all the blocks that the decodes need.
    manager = _gpu_only_manager(10)
    sched = make_scheduler(manager, max_batch_size=4, enable_recompute_pause=False)
    sched.set_prefetch_batch_size(4)
    running = [make_gen_request(i) for i in range(4 - regular)]
    sizes = [15, *([2] * (regular - 1)), 10 - 2 * (regular - 1), 1]
    for req in running:
        req.get_num_tokens.return_value = 5 * UNIT - 1
    waiting = [make_disagg_request(i, prompt_len=n * UNIT) for i, n in enumerate(sizes, 4)]
    out = sched.schedule_request([*running, *waiting], set())
    assert ids(out.fitting_disagg_gen_init_requests) == ids(waiting[1:regular])
    assert manager.prepare_disagg_gen_init.call_count == regular

    # Every running decode crosses a block boundary on the next pass.
    for req in running:
        req.get_num_tokens.return_value = 5 * UNIT
    out = sched.schedule_request(running, set())
    assert ids(out.generation_requests) == ids(running)


def test_prefetch_retries_failed_preparation_without_more_gpu_space() -> None:
    manager = make_kv_cache_manager()
    manager.prepare_disagg_gen_init.side_effect = [False, True]
    sched = make_scheduler(manager, max_batch_size=1)
    sched.set_prefetch_batch_size(1)
    requests = [make_gen_request(0), make_disagg_request(1)]
    assert not sched.schedule_request(requests, set()).fitting_disagg_gen_init_requests
    assert ids(sched.schedule_request(requests, set()).fitting_disagg_gen_init_requests) == [1]


def test_prefetch_clears_allocation_floor_when_blocker_leaves() -> None:
    manager = make_kv_cache_manager()
    manager.prefetch_growth_fits.side_effect = [False, True]
    sched = make_scheduler(manager, max_batch_size=1)
    sched.set_prefetch_batch_size(1)
    manager.num_free_gpu_blocks.return_value = 4
    running = make_gen_request(0)
    first = sched.schedule_request([running, make_disagg_request(1)], set())
    assert not first.fitting_disagg_gen_init_requests
    sched.schedule_request([running], set())
    # A new request can reuse the ID after the rejected request leaves.
    second = sched.schedule_request([running, make_disagg_request(1)], set())
    assert ids(second.fitting_disagg_gen_init_requests) == [1]


@pytest.mark.parametrize(
    "batch,prepared,remote_tail",
    [(1, False, None), (2, False, None), (1, True, 256), (1, True, None)],
)
def test_prefetch_releases_matched_prefix_on_rejection(
    batch: int, prepared: bool, remote_tail: int | None
) -> None:
    manager = make_kv_cache_manager(tokens_per_block=128, has_cache_tier_below_gpu=False)
    sched = make_scheduler(manager, max_batch_size=batch, enable_recompute_pause=False)
    sched.set_prefetch_batch_size(batch)
    candidate = make_disagg_request(1, prompt_len=512 if prepared else 640)
    candidate.py_csa2_remote_tail_start = remote_tail

    def match(req: Mock) -> bool:
        manager.kv_cache_map[req.py_request_id] = Mock(num_blocks=2)
        req.context_current_position = 256
        return prepared

    manager.prepare_disagg_gen_init.side_effect = match
    manager.free_resources.side_effect = lambda req: manager.kv_cache_map.pop(req.py_request_id)
    manager.num_free_gpu_blocks.side_effect = [4, 1]
    manager.prefetch_growth_fits.return_value = False
    requests = [make_gen_request(0), candidate]
    out = sched.schedule_request(requests, set())
    assert ids(out.generation_requests) == [0]
    assert not out.fitting_disagg_gen_init_requests
    manager.free_resources.assert_called_once_with(candidate)
    assert candidate.py_request_id not in manager.kv_cache_map
    assert candidate.context_current_position == 0
    candidate.set_prepopulated_prompt_len.assert_called_once_with(0, 128)
    if prepared:
        manager.prefetch_growth_fits.assert_called_once_with(requests, 1)


def test_one_regular_seat_only_exempts_the_first_receive() -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=2)
    sched.set_prefetch_batch_size(2)
    manager.num_free_gpu_blocks.side_effect = [5, 1]
    first, second = make_disagg_request(1), make_disagg_request(2)
    out = sched.schedule_request([make_gen_request(0), first, second], set())
    assert ids(out.fitting_disagg_gen_init_requests) == [1]
    second.set_prepopulated_prompt_len.assert_called_once_with(0, manager.tokens_per_block)


@pytest.mark.parametrize(
    "state",
    [None, DISAGG_GEN_TRANS_IN_PROGRESS, LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value],
)
def test_receives_hold_a_seat_before_the_first_decode(state: int | None) -> None:
    manager = make_kv_cache_manager()
    sched = make_scheduler(manager, max_batch_size=2)
    sched.set_prefetch_batch_size(2)
    manager.num_free_gpu_blocks.side_effect = [5, 1]
    candidate = make_disagg_request(2)
    requests = [make_gen_request(0), candidate]
    if state is not None:
        requests.insert(1, _gen(1, state))
    out = sched.schedule_request(requests, set())
    if state is None:
        assert ids(out.fitting_disagg_gen_init_requests) == [2]
        candidate.set_prepopulated_prompt_len.assert_not_called()
    else:
        assert not out.fitting_disagg_gen_init_requests
        candidate.set_prepopulated_prompt_len.assert_called_once_with(0, manager.tokens_per_block)
