# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind-time pool prefetch (TRTLLM_SCHED_BIND_PREFETCH) in the SERVED construction.

A served run logged 'bind-time pool prefetch on' on all 16 ranks and then, after the first minute,
started 0 / landed 0 / deferred 0 / nothing to load 0 every 60 s: no first chunk ever reached the prefetch's candidate
list, while the stand-in and real-manager scheduler tests engaged. This test builds what serving builds and records,
for every request the prefetch pass sees for the first time, which candidate condition it fails.

Eight attention-DP ranks run in lockstep in eight threads, one real KVCacheManagerV2 and one real KVCacheV2Scheduler
each, with the served prefill scheduler environment (dynamic equal-cost budget all-gathered across the ranks,
shortest-prefill-first, started-context bound, aged-first, prefill-decode interval, connector-aware estimate, page
budget on a GPU-only pool) and a prefix-reserving connector that serves asynchronous prefix loads (the manager-side
contract of KvCacheConnectorManager, as test_kv_connector_v2_prefix_real_manager.py's FakeConnectorManager, plus the
executor-side take of the chunks that wait on a load). Requests arrive in waves into the shared waiting queue and are
bound through the real PyExecutor._fetch_new_requests with late binding (TLLM_ADP_CTX_LATE_BIND=5, route by remaining
work) and the real DefaultADPRouter, as served. Each rank runs the served iteration order: fetch -> fill estimate
all-gather -> schedule_request(active, the previous batch's ids in flight) -> _can_queue -> _kv_connector_start_batch ->
_can_queue -> the forward computes the chunks left. Loads land after LOAD_STEPS iterations.

It requires the engagement counter (prefetches started) > 0 and prints the candidate-filter census. Allocates real KV
cache pools.
"""

import threading
import types
from collections import Counter

import numpy as np
import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue, ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

R, MNT, UNIT, BATCH, TPB = 8, 8192, 32, 24, 32
PROMPT, OFFER = (
    4_096,
    2_048,
)  # every arriving prompt: 2,048 tokens served asynchronously from the pool
# as served: the global layers' window (max_seq_len) is longer than one chunk, so the
MAX_SEQ = 131_072
# page budget has a prompt-length pool group (a window <= MNT would disengage it)
LOAD_STEPS = 2  # a load lands this many iterations after it starts
STEPS = 10
WAVES = {0: 24, 1: 16, 3: 16, 5: 16}  # arrivals into the shared queue at these iterations
SERVED_ENV = {  # the served prefill scheduler environment
    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST": "1",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES": "8",
    "TRTLLM_SCHED_MAX_STARTED_CTX": "6",
    "TRTLLM_SCHED_STARTED_CTX_SHARE": "0.25",
    "TLLM_V2_CTX_COST_KV_OFFSET": "105000",
    "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD": "66000",
    "TLLM_V2_CTX_COST_DYNAMIC": "1",
    "TRTLLM_SCHED_CTX_AGED_FIRST": "1",
    "TRTLLM_SCHED_CTX_AGED_FIRST_PASSES": "3",
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL": "7",
    # opt-in on this branch (unset = the stock behaviour)
    "TRTLLM_SCHED_CTX_PAGE_BUDGET": "1",
    "TRTLLM_ADP_PAD_RESERVE": "1",
    "TLLM_VETO_DRAIN_ITERS": "4",
    "TRTLLM_SCHED_CONNECTOR_AWARE_ESTIMATE": "1",
    "TRTLLM_SCHED_BIND_PREFETCH": "1",
    "TLLM_ADP_CTX_LATE_BIND": "5",
    "TLLM_ADP_ROUTE_BY_REMAINING": "1",
    "TLLM_ADP_ROUTE_COST_K": "92000",
}
CONTEXT_INIT = LlmRequestState.CONTEXT_INIT


class _Group:
    """The TP group of the eight rank threads: every all-gather is a lockstep exchange."""

    def __init__(self, n):
        self.n, self.slots, self.barrier = n, [None] * n, threading.Barrier(n, timeout=120)

    def gather(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out


class _Dist:
    has_cp_helix, cp_config, cp_rank, cp_size = False, {}, 0, 1

    def __init__(self, group, rank):
        self.group, self.rank, self.tp_rank, self.tp_size = group, rank, rank, group.n

    def tp_allgather_int64(self, values):
        return np.asarray(self.group.gather(self.rank, [int(v) for v in values]), dtype=np.int64)

    def tp_allgather(self, value):
        return self.group.gather(self.rank, value)


class _Connector:
    """A prefix-reserving connector with asynchronous loads: the manager-side contract of KvCacheConnectorManager (as
    test_kv_connector_v2_prefix_real_manager.FakeConnectorManager) and its executor-side take of the chunks that wait
    on a load (take_scheduled_requests_pending_load). Owner-local (attention DP)."""

    capacity_only = False
    enable_attention_dp = True

    def __init__(self):
        self.prefix_reservations_enabled = (
            False  # the executor enables it after the scheduler is built (as served)
        )
        self.reservations, self.reservation_requests = {}, {}
        self.next_id = 1
        self.accepted = {}  # request id -> [reservation, request, iteration started or None]
        self.landed = set()
        self.worker = types.SimpleNamespace(start_load_kv=lambda stream: None)
        self.step = 0

    # -- manager side --
    def _offer(self, request, local_end):
        return max(0, min(OFFER, int(request.prompt_len) - 1) - int(local_end))

    def estimate_prefix_tokens(self, request, local_end):
        return 0 if request.py_request_id in self.landed else self._offer(request, local_end)

    def reserve_prefix(self, request, local_end):
        if request.request_id in self.reservations:
            return self.reservations[request.request_id]
        if request.py_request_id in self.landed:
            return None
        n = self._offer(request, local_end) // TPB * TPB
        if n <= 0:
            return None
        res = types.SimpleNamespace(
            reservation_id=self.next_id,
            request_id=request.request_id,
            start=local_end,
            end=local_end + n,
            is_async=True,
        )
        self.next_id += 1
        self.reservations[request.request_id] = res
        self.reservation_requests[request.request_id] = request
        return res

    def get_prefix_reservation(self, request):
        return self.reservations.get(request.request_id)

    def trim_prefix_reservation(self, request, start, end):
        res = self.reservations[request.request_id]
        res.start, res.end = start, end
        return res

    def release_prefix_reservation(self, request):
        self.reservations.pop(request.request_id, None)
        self.reservation_requests.pop(request.request_id, None)

    def pending_prefix_requests(self):
        return list(self.reservation_requests.values())

    def accept_prefix_load(self, request, start, end, block_ids_by_layer_group):
        res = self.reservations.pop(request.request_id)
        self.reservation_requests.pop(request.request_id)
        self.accepted[request.py_request_id] = [res, request, None]
        request.py_num_connector_matched_tokens = end - start

    def release_unstarted_prefix_loads(self, request):
        entry = self.accepted.get(request.py_request_id)
        if entry is not None and entry[2] is None:
            del self.accepted[request.py_request_id]

    def has_pending_load(self, request):
        return request.py_request_id in self.accepted

    def num_async_prefix_loads(self):
        return len(self.accepted)

    def park_early_prefix_load(self, request):
        if request.py_request_id not in self.accepted:
            return False
        request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        return True

    def query_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def commit_new_matched_tokens(self, request, num_tokens, load_kv_async):
        request.py_num_connector_matched_tokens = num_tokens

    def should_add_sequence(self, request):
        return True

    def reset_request_state(self, request):
        pass

    def update_state_after_alloc(self, request, block_ids, by_layer_group=None):
        pass

    def build_scheduler_output(self, scheduled_batch, kv_cache_manager):
        pass

    # -- executor side --
    def take_scheduled_requests_pending_load(self, batch):
        for key in ("context_requests_chunking", "context_requests_last_chunk"):
            setattr(
                batch, key, [r for r in getattr(batch, key) if r.py_request_id not in self.accepted]
            )

    def handle_metadata(self):
        pass

    def mark_prefix_loads_dispatched(self):
        for entry in self.accepted.values():
            if entry[2] is None:
                entry[2] = self.step

    def land(self):
        """Loads started LOAD_STEPS iterations ago land: the request is an ordinary first chunk again, its prefix in."""
        for rid, (res, req, started) in list(self.accepted.items()):
            if started is not None and self.step - started >= LOAD_STEPS:
                del self.accepted[rid]
                self.landed.add(rid)
                req.state = CONTEXT_INIT


def _manager(connector, vswa):
    # vswa: the served layout -- sliding-window layers (window 2,048) next to full-attention layers, two pool groups
    window = {"max_attention_window": [2048, MAX_SEQ]} if vswa else {}
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=131_072,
            enable_block_reuse=True,
            host_cache_size=0,
            enable_partial_reuse=False,
            **window,
        ),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=TPB,
        max_seq_len=MAX_SEQ,
        max_batch_size=BATCH,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
        kv_connector_manager=connector,
    )


def _request(rid):
    return LlmRequest(
        request_id=rid,
        max_new_tokens=4,
        input_tokens=[(rid * 7919 + t) % 32000 for t in range(PROMPT)],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _executor(rank, group, mgr, connector):
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = True
    ex.dist = _Dist(group, rank)
    ex.kv_connector_manager = connector
    ex.kv_cache_manager = mgr
    ex._pending_adp_dummy_request = None
    ex.iter_counter = 0
    # the fetch glue of the served executor for late binding (as test_py_executor_late_bind builds it)
    ex.adp_router = DefaultADPRouter(dist=ex.dist)
    ex.enable_iter_perf_stats = False
    ex.max_num_active_requests = BATCH
    ex.is_benchmark_disagg = False
    ex._mm_encoder_item_scheduling_enabled = False
    ex.num_fetch_requests = ex.num_fetch_requests_cur_rank = 0
    ex._adp_light_broadcast = False
    ex._enable_non_overlap_adp_forward_intent = True
    ex.should_exclude_last_generation_logits = False
    ex._fast_request_build = False
    ex._fetch_and_enqueue_requests = lambda waiting_queue, total_num_live_requests: None
    ex._init_ctx_late_bind()
    assert ex._ctx_late_bind == 5
    ex.waiting_queue = FCFSWaitingQueue()
    return ex


def _census(sched, log):
    """Wrap the prefetch pass: for each request seen the first time, the first candidate condition it fails."""
    run = sched._run_bind_prefetch
    seen = set()

    def wrapped(active_requests, inflight_request_ids):
        ctx_state = sched._context_init_state_value
        for r in active_requests:
            rid = r.py_request_id
            if rid in seen or rid in sched._prefetch_tracked:
                continue
            seen.add(rid)
            if r.state_value != ctx_state:
                why = f"state {LlmRequestState(r.state_value).name}"
            elif not r.is_first_context_chunk:
                why = "not first chunk"
            elif r.request_id in inflight_request_ids:
                why = "in flight"
            elif sched._holds_ctx_allocation(r):
                why = "holds an allocation (kv_cache_map)"
            else:
                why = "candidate"
            log[why] += 1
        return run(active_requests, inflight_request_ids)

    sched._run_bind_prefetch = wrapped

    # where a candidate is deferred: the page budget's answer and the claim / allocation of each try
    pb, prep, alloc = (
        sched._ctx_page_budget_start,
        sched._prepare_context_pair,
        sched._try_allocate_context,
    )
    state = {"in": False}

    def wrapped_run(active_requests, inflight_request_ids, _w=wrapped):
        state["in"] = True
        try:
            return _w(active_requests, inflight_request_ids)
        finally:
            state["in"] = False

    sched._run_bind_prefetch = wrapped_run

    def pb_w(*a, **k):
        out = pb(*a, **k)
        if state["in"]:
            log[
                "page_left None"
                if out[0] is None
                else ("page_left <= 0" if out[0] <= 0 else "page_left > 0")
            ] += 1
        return out

    def prep_w(r):
        ok = prep(r)
        if state["in"]:
            log[f"claim {'ok' if ok else 'refused'}"] += 1
        return ok

    def alloc_w(r, n):
        ok = alloc(r, n)
        if state["in"]:
            log[f"allocate {'ok' if ok else 'refused'}"] += 1
        return ok

    sched._ctx_page_budget_start, sched._prepare_context_pair, sched._try_allocate_context = (
        pb_w,
        prep_w,
        alloc_w,
    )


def _rank_loop(rank, ex, sched, mgr, active, errors, device):
    try:
        torch.cuda.set_device(
            device
        )  # the manager's CUDA events need the device's context current in this thread
        conn = ex.kv_connector_manager
        inflight = set()
        for step in range(STEPS):
            ex.iter_counter = conn.step = step
            conn.land()
            first = sum(n for s, n in WAVES.items() if s < step)
            ex.waiting_queue.add_requests(
                [
                    RequestQueueItem(5000 + i, _request(5000 + i))
                    for i in range(first, first + WAVES.get(step, 0))
                ]
            )
            active.extend(PyExecutor._fetch_new_requests(ex, ex.waiting_queue, active))
            # PyExecutor._schedule: the dynamic equal-cost budget, then the pass (overlap loop: the previous batch is in
            # flight)
            sched.set_pass_cost_budget(
                ex.dist.tp_allgather(list(sched.estimate_pass_ctx_fill(active)))
            )
            out = sched.schedule_request(list(active), set(inflight))
            batch = ScheduledRequests()
            for r in out.context_requests:
                batch.append_context_request(r)
            PyExecutor._can_queue(ex, batch)
            PyExecutor._kv_connector_start_batch(ex, batch)
            PyExecutor._can_queue(ex, batch)
            inflight = {r.py_request_id for r in batch.context_requests}
            for r in batch.context_requests:  # the forward computed these chunks
                r.move_to_next_context_chunk()
                if r.context_remaining_length == 0:
                    mgr.free_resources(r)
                    active.remove(r)
    except BaseException as exc:  # noqa: BLE001 - reported by the main thread
        errors.append((rank, exc))
        ex.dist.group.barrier.abort()


@pytest.fixture(params=[False, True], ids=["full_attention", "served_vswa_and_cap"])
def served(monkeypatch, request):
    import os

    for key in list(os.environ):
        if key.startswith(("TLLM_V2_", "TRTLLM_SCHED_", "TLLM_ADP_")):
            monkeypatch.delenv(key)
    for key, value in SERVED_ENV.items():
        monkeypatch.setenv(key, value)
    vswa = request.param
    if vswa:  # the rest of the served prefill router environment
        monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    monkeypatch.setattr(
        pe, "merge_requests", lambda reqs, **kwargs: [item.request for item in reqs]
    )
    torch.cuda.init()
    conns = [_Connector() for _ in range(R)]
    managers = [_manager(c, vswa) for c in conns]
    yield managers, conns
    for mgr in managers:
        mgr.shutdown()
    torch.cuda.empty_cache()


def test_bind_prefetch_engages_in_the_served_construction(served):
    managers, conns = served
    group = _Group(R)
    ranks, census = [], Counter()
    for rank, (mgr, conn) in enumerate(zip(managers, conns)):
        sched = KVCacheV2Scheduler(
            max_batch_size=BATCH,
            max_num_tokens=MNT,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, UNIT),
            enable_prefix_aware_scheduling=True,
            enable_recompute_pause=False,
        )
        assert sched._bind_prefetch is True, "the prefetch armed (its INFO line)"
        conn.prefix_reservations_enabled = True  # as served: after the scheduler is built
        sched._lockstep_log_s = 1e18  # keep the counters for the assertions
        _census(sched, census)
        ex = _executor(rank, group, mgr, conn)
        ranks.append((ex, sched, mgr, []))
    errors = []
    device = torch.cuda.current_device()
    threads = [
        threading.Thread(target=_rank_loop, args=(rank, ex, sched, mgr, active, errors, device))
        for rank, (ex, sched, mgr, active) in enumerate(ranks)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=600)
    assert not errors, errors
    stats = Counter()
    for _, sched, _, _ in ranks:
        stats.update(sched._prefetch_stats)
    print("candidate-filter census (first sight of each request):", dict(census))
    print(
        "prefetch counters (all ranks):",
        {k: (round(v, 2) if isinstance(v, float) else v) for k, v in stats.items()},
    )
    assert stats["started"] > 0, (dict(census), dict(stats))
