# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context head-split plan in the SERVED construction.

Stub tests have passed before while serving did not engage. This test does not use
a stub scheduler or stub manager. Eight attention-DP ranks run in lockstep in eight threads, one real KVCacheManagerV2
and one real KVCacheV2Scheduler each, with the served prefill scheduler environment (dynamic equal-cost budget gathered
across the ranks, shortest-prefill-first, started-context bound, aged-first, prefill-decode interval). Each rank runs
the executor methods of the served overlap loop, in its order, on the scheduler's real output:

  schedule -> _can_queue -> _kv_connector_start_batch (the KV connector takes out the chunks that wait on an
  asynchronous prefix load; a rank left empty forwards a generation dummy, the pending-load pad) -> _can_queue ->
  _forward_step

The all-gathers go through a lockstep group of the eight threads. The model's forward records the plan its sink holds
and the batch it runs. The workload is the served shape in miniature: one rank prefills a 40,960-token prompt in
8,192-token chunks (its depth grows each step), the others run 4,096-token prompts, and one rank's prompt waits on a
prefix load for its first steps.

It shows: plans are built on the deep rank's steps and engage on realistic steps; every rank's sink holds the identical
plan (digest) every step; each split chunk is the owner's forwarded chunk at forward time (same request, prefix and new
length); a chunk that waits on a load and a rank that forwards a dummy never own a split; the 60-s engagement line
reports the plans. Run twice: requests placed on their ranks directly, and with late binding as served
(TLLM_ADP_CTX_LATE_BIND=5, TLLM_ADP_ROUTE_BY_REMAINING=1, K 92000): the shallow requests wait in the shared FCFS queue
(every rank holds the same queue), arrive in three waves (steps 0, 1 and 3, so some are bound mid-run), and the real
PyExecutor._fetch_new_requests with the real DefaultADPRouter binds them through the rank-state all-gather. Not covered:
the Mooncake connector itself (the executor-side take that removes loading chunks is a stand-in with the real connector
manager's semantics) and the light broadcast (off here; it changes delivery, not placement). Allocates real KV cache
pools."""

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
from tensorrt_llm._torch.pyexecutor.head_split_plan import plan_digest
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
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

R, MNT, UNIT, BATCH = 8, 8192, 32, 24
DEEP_PROMPT, SHALLOW_PROMPT = 40_960, 4_096
LOADING_STEPS = 3
SERVED_ENV = {  # the served prefill scheduler environment that needs no Mooncake connector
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
}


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


class _Sink:
    """The model's sink: the kernel takes a pure context call; 512 MiB receive cap."""

    num_kv_heads = 16
    rx_cap, stg_cap, o_cap = 512 << 20, 1536 << 20, 128 << 20

    def share_kv_bytes(self, new_len, prefix_len):
        return 2 * -(-(prefix_len + new_len) // 32) * 4096

    def o_bytes(self, new_len):
        return -(-(new_len * 2048) // 4096) * 4096

    def __init__(self):
        self.plan = None

    def fuse_takes(self, q_lens, kv_lens, pure_context):
        return bool(pure_context) and len(q_lens) == len(kv_lens) and sum(q_lens) > 0

    def rx_bytes(self, new_len, prefix_len):
        return 256 * (prefix_len + new_len) + 1024 * new_len

    def set_plan(self, plan):
        self.plan = plan


GEN_SINK = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split.sink"
)


HS_PKG = GEN_SINK.rsplit(".", 1)[0]
FUSE_ROUTE = HS_PKG.rsplit(".", 1)[0] + ".context_fuse_fmha.route"


def _served_ratio(q_lens, kv_lens):
    """The FUSE ratio install() hands the sink, at the served kernel configuration (the arguments below)."""
    import importlib

    return importlib.import_module(FUSE_ROUTE).fuse_ratio(
        tuple(q_lens), tuple(kv_lens), 152, 32, 103
    )


def _real_sink(rank):
    """The dep8 target's own sink (ctx_head_split), as its install builds it: fuse_takes = FUSE eligibility
    (head_split.fuse_eligible: a split owner's call is forced onto FUSE) and fuse_ratio = the route's ratio at
    the served GB300 kernel (the harness has no attention layers, so the route's runtime refusal is not consulted)."""
    import importlib

    mod = importlib.import_module(GEN_SINK)
    sink = mod.HeadSplitSink(
        rank, R, importlib.import_module(HS_PKG).fuse_eligible, fuse_ratio=_served_ratio
    )
    sink.seen_role = []
    set_plan = sink.set_plan

    def record(plan):  # keep the model-side contract (refusals, roles) observable
        set_plan(plan)
        sink.seen_role.append(sink.role)
        sink.plan = plan if sink.role is not None else None

    sink.set_plan = record
    return sink


class _Connector:
    """Executor-side stand-in with the real KvCacheConnectorManager.take_scheduled_requests_pending_load semantics: a
    context request whose prefix loads asynchronously leaves both context lists before the forward."""

    capacity_only = False

    def __init__(self):
        self.loading = set()
        self.worker = types.SimpleNamespace(start_load_kv=lambda stream: None)

    def take_scheduled_requests_pending_load(self, batch):
        for key in ("context_requests_chunking", "context_requests_last_chunk"):
            setattr(
                batch, key, [r for r in getattr(batch, key) if r.py_request_id not in self.loading]
            )

    def handle_metadata(self):
        pass

    def mark_prefix_loads_dispatched(self):
        pass


class _Engine:
    """The model engine: records, per forward, the plan the sink holds and the context chunks it runs."""

    route_capture = None
    is_warmup = False

    def __init__(self, sink):
        self.sink, self.seen = sink, []

    def forward(
        self, scheduled, resource_manager, new_tensors_device, cache_indirection_buffer=None
    ):
        chunks = [
            (r.py_request_id, int(r.context_current_position), int(r.context_chunk_size))
            for r in scheduled.context_requests
            if not getattr(r, "is_dummy", False)
        ]
        pure = not scheduled.generation_requests
        self.seen.append((self.sink.plan, chunks, pure))
        return {}


def _manager():
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=65_536, enable_block_reuse=False, host_cache_size=0
        ),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=DEEP_PROMPT + 64,
        max_batch_size=BATCH,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
    )


def _request(rid, prompt):
    return LlmRequest(
        request_id=rid,
        max_new_tokens=4,
        input_tokens=[(rid * 7919 + t) % 32000 for t in range(prompt)],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _executor(rank, group, mgr, real_sink=False):
    ex = object.__new__(PyExecutor)
    sink = _real_sink(rank) if real_sink else _Sink()
    ex.enable_attention_dp = True
    ex.dist = _Dist(group, rank)
    ex._head_split, ex._head_split_rows, ex._head_split_step, ex._head_split_logged = (
        sink,
        None,
        0,
        0,
    )
    ex._head_split_stats, ex._head_split_report_t = Counter(), 0.0
    ex.kv_connector_manager = _Connector()
    ex.kv_cache_manager = mgr
    ex._pending_adp_dummy_request = None
    ex.model_engine = _Engine(sink)
    ex.iter_counter = 0
    # is_warmup: the property reads False when never set (setting it would touch the draft engine)
    ex._iter_adp_dummy_ctx_tokens = ex._iter_adp_dummy_gen_tokens = 0
    ex.sampler = types.SimpleNamespace(get_cache_indirection=lambda: None)
    ex.execution_stream = torch.cuda.Stream()
    ex.resource_manager = None
    for name in (
        "_maybe_record_hang_diagnostic_phase",
        "_attach_encoder_output_to_execution_stream",
        "_mark_cross_kv_projection_consumed",
        "_kv_connector_wait_for_save",
    ):
        setattr(ex, name, lambda *a, **k: None)
    ex._compute_adp_dummy_tokens = lambda batch: (0, 0)

    def _raise(msg):
        raise AssertionError(f"forward failed: {msg}")

    ex._handle_errors = _raise
    return ex


WAVES = {
    0: 24,
    1: 16,
    3: 16,
}  # late binding: shallow requests entering the shared queue at these steps


def _late_bind(ex, monkeypatch):
    """The fetch glue of the served executor for late binding (as test_py_executor_late_bind builds it)."""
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


def _rank_loop(rank, ex, sched, mgr, active, steps, errors):
    """The served overlap loop's order for one rank, `steps` times."""
    try:
        for step in range(steps):
            ex.iter_counter = step
            if getattr(ex, "waiting_queue", None) is not None:
                # this step's arrivals (identical on every rank), then the real late-binding fetch
                first = sum(n for s, n in WAVES.items() if s < step)
                ex.waiting_queue.add_requests(
                    [
                        RequestQueueItem(5000 + i, _request(5000 + i, SHALLOW_PROMPT))
                        for i in range(first, first + WAVES.get(step, 0))
                    ]
                )
                bound = PyExecutor._fetch_new_requests(ex, ex.waiting_queue, active)
                active.extend(bound)
                if (
                    step < LOADING_STEPS
                    and ex.kv_connector_manager.loading is not None
                    and rank == R - 1
                ):
                    ex.kv_connector_manager.loading |= {r.py_request_id for r in bound}
                ex.bound_log.append([r.py_request_id for r in bound])
            # the dynamic equal-cost budget: every rank's fill estimate, all-gathered (PyExecutor._schedule)
            sched.set_pass_cost_budget(
                ex.dist.tp_allgather(list(sched.estimate_pass_ctx_fill(active)))
            )
            out = sched.schedule_request(list(active), set())
            batch = ScheduledRequests()
            for r in out.context_requests:
                batch.append_context_request(r)
            PyExecutor._can_queue(ex, batch)
            PyExecutor._kv_connector_start_batch(ex, batch)
            if (
                batch.batch_size == 0
            ):  # every chunk of this rank waits on a load: the pending-load pad
                batch.append_generation_request(
                    types.SimpleNamespace(is_dummy=True, py_request_id=-(rank + 1), draft_tokens=[])
                )
            can_queue, _ = PyExecutor._can_queue(ex, batch)
            assert can_queue, (rank, step)
            assert PyExecutor._forward_step(ex, batch) is not None
            for r in batch.context_requests:  # the forward computed these chunks
                r.move_to_next_context_chunk()
                if r.context_remaining_length == 0:
                    mgr.free_resources(r)
                    active.remove(r)
            if step + 1 == LOADING_STEPS:
                ex.kv_connector_manager.loading.clear()  # its prefix load lands
    except BaseException as exc:  # noqa: BLE001 - reported by the main thread
        errors.append((rank, exc))
        ex.dist.group.barrier.abort()


@pytest.fixture(
    params=[(False, False), (True, False), (True, True)],
    ids=["placed", "late_bind", "late_bind_real_sink"],
)
def served(monkeypatch, request):
    import os

    for key in list(os.environ):
        if key.startswith(("TLLM_V2_", "TRTLLM_SCHED_", "TLLM_ADP_")):
            monkeypatch.delenv(key)
    for key, value in SERVED_ENV.items():
        monkeypatch.setenv(key, value)
    late, real = request.param
    if real:
        pytest.importorskip(
            GEN_SINK, reason="the dep8 target's head-split sink is not in this tree"
        )
    if late:
        for key, value in {
            "TLLM_ADP_CTX_LATE_BIND": "5",
            "TLLM_ADP_ROUTE_BY_REMAINING": "1",
            "TLLM_ADP_ROUTE_COST_K": "92000",
        }.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(
            pe, "merge_requests", lambda reqs, **kwargs: [item.request for item in reqs]
        )
    torch.cuda.init()
    managers = [_manager() for _ in range(R)]
    yield managers, late, real
    for mgr in managers:
        mgr.shutdown()
    torch.cuda.empty_cache()


def test_the_plan_engages_in_the_served_construction(served, monkeypatch):
    served, late, real = served
    infos = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(msg))
    import time as _time

    clock = [0.0]
    # only the executor module's clock (the engagement line); the scheduler and threading keep the real one
    monkeypatch.setattr(
        pe,
        "time",
        types.SimpleNamespace(
            **{
                **{k: getattr(_time, k) for k in dir(_time) if not k.startswith("_")},
                "monotonic": lambda: clock[0],
            }
        ),
    )
    group = _Group(R)
    ranks = []
    for rank, mgr in enumerate(served):
        sched = KVCacheV2Scheduler(
            max_batch_size=BATCH,
            max_num_tokens=MNT,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, UNIT),
            enable_prefix_aware_scheduling=True,
            enable_recompute_pause=False,
        )
        if rank == 0:
            active = [_request(1000, DEEP_PROMPT)]  # bound before the run (it started earlier)
        elif late:
            active = []  # its work arrives through late binding
        else:
            active = [_request(1000 * rank + i, SHALLOW_PROMPT) for i in range(10)]
        ex = _executor(rank, group, mgr, real_sink=real)
        ex.bound_log = []
        if late:
            _late_bind(ex, monkeypatch)
        if rank == R - 1:
            ex.kv_connector_manager.loading = {
                r.py_request_id for r in active
            }  # its prompts wait on a prefix load
        ranks.append((ex, sched, mgr, active))
    steps = DEEP_PROMPT // MNT
    errors = []
    threads = [
        threading.Thread(target=_rank_loop, args=(rank, ex, sched, mgr, active, steps, errors))
        for rank, (ex, sched, mgr, active) in enumerate(ranks)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=600)
    assert not errors, errors
    seen = [ex.model_engine.seen for ex, *_ in ranks]
    assert all(len(s) == steps for s in seen), [len(s) for s in seen]

    for step in range(
        steps
    ):  # the record (pytest -s): per step, the deep rank's chunk and the plan
        p = seen[0][step][0]
        print(
            f"step {step}: rank 0 chunks {seen[0][step][1]}; plan "
            + (
                "none"
                if p is None
                else f"owners {[c.owner_rank for c in p.chunks]} shares "
                f"{[(s.owner_rank, s.helper_rank, s.first_kv_head) for s in p.shares]} digest {p.digest}"
            )
        )
    plans_built = 0
    for step in range(steps):
        plans = [s[step][0] for s in seen]
        # identical on every rank (the digest the model checks), or None on every rank
        assert len({None if p is None else (p.step, p.digest) for p in plans}) == 1, (step, plans)
        plan = plans[0]
        if plan is None:
            continue
        plans_built += 1
        assert plan.digest == plan_digest(plan.step, plan.chunks, plan.shares)
        for c in plan.chunks:
            owner_chunks, owner_pure = seen[c.owner_rank][step][1], seen[c.owner_rank][step][2]
            # the split chunk is the owner's forwarded chunk at forward time
            assert (c.req_id, c.prefix_len, c.new_len) in owner_chunks, (step, c, owner_chunks)
            assert owner_pure, "a rank forwarding a dummy never owns a split"
            assert c.owner_rank != R - 1 or step >= LOADING_STEPS, (
                "a chunk waiting on a load never splits"
            )
        for s in plan.shares:
            assert s.helper_rank != s.owner_rank
    # the deep rank's chunks reach depth; from the second chunk on (prefix >= 8 k) every step splits
    deep_steps = [step for step in range(steps) if any(d >= MNT for _, d, _ in seen[0][step][1])]
    assert deep_steps and all(seen[0][step][0] is not None for step in deep_steps), deep_steps
    assert all(c.owner_rank == 0 for step in deep_steps for c in seen[0][step][0].chunks)
    # while its prompts load, the last rank forwards only the pending-load pad and helps
    assert all(
        seen[R - 1][step][1] == [] and not seen[R - 1][step][2] for step in range(LOADING_STEPS)
    )
    assert any(
        s.helper_rank == R - 1
        for step in deep_steps
        if step < LOADING_STEPS
        for s in seen[0][step][0].shares
    )
    if late:
        bound = [ex.bound_log for ex, *_ in ranks]
        # every rank saw the same queue and made the same placement: each request bound to exactly one rank
        ids = [rid for log in bound for step_ids in log for rid in step_ids]
        assert len(ids) == len(set(ids)) and ids, bound
        assert any(bound[r][step] for r in range(R) for step in range(1, steps)), (
            "some requests bind mid-run"
        )
        print(
            "late binding, ids bound per rank per step:", [[len(x) for x in log] for log in bound]
        )
    if real:
        # the model's sink accepted every plan (no refusal of any kind) and derived a role on every rank
        sinks = [ex._head_split for ex, *_ in ranks]
        assert all(not sk.refusals for sk in sinks), [dict(sk.refusals) for sk in sinks]
        # (c): every split chunk is worth splitting and its owner's row carried the call's served FUSE ratio
        for step in range(steps):
            plan = seen[0][step][0]
            for c in [] if plan is None else plan.chunks:
                assert c.new_len > 1024 and c.prefix_len > 0, (step, c)
                call = seen[c.owner_rank][step][1]
                ratio = _served_ratio(
                    tuple(n for _, _, n in call), tuple(d + n for _, d, n in call)
                )
                assert ratio > 0
        # the deep rank's first chunk (prefix 0) is above the mean but fresh: it never splits (FUSE ratio >= 1.16 there)
        assert seen[0][0][0] is None and seen[0][0][1][0][1] == 0, seen[0][0]
        for step in deep_steps:
            roles = [sk.seen_role[step] for sk in sinks]
            assert all(r is not None for r in roles)
            assert roles[0].chunk is not None and roles[0].kept_heads == 16 - 2 * len(
                roles[0].outgoing
            )
            assert sorted(i.owner for r in roles[1:] for i in r.incoming) == [0] * len(
                roles[0].outgoing
            )
    # the engagement line (rank 0, every 60 s)
    clock[0] = 61.0
    ex0 = ranks[0][0]
    PyExecutor._note_head_split(
        ex0, [[-1, 0, 0, 0, 0, 0, 16, 512 << 20, 1536 << 20, 128 << 20]] * R, None
    )
    line = [m for m in infos if m.startswith("context head split over")]
    assert (
        line and f"plans built {plans_built}," in line[-1] and plans_built >= len(deep_steps) >= 3
    ), line
