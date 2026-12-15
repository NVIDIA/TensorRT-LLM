# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context late scheduling (late_schedule.py, RuntimeHooks.ctx_late_schedule_margin_ms).

Device-free stand-ins: a stand-in executor exposes the calls the late loop makes and records them; a thread plays
the GPU stream (work runs in order, an event completes when the work queued before it has), so the trigger waits on
real event queries; two ranks run the loop on two threads, their collectives meeting at a barrier that checks they
call the same collective in the same order.
"""

import contextlib
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import late_schedule
from tensorrt_llm._torch.pyexecutor.late_schedule import LateScheduler, StepPredictor

pytestmark = pytest.mark.cpu_only

State = late_schedule.LlmRequestState


# ---- stand-ins ----------------------------------------------------------------------------------------------------


class FakeGpu:
    """One stream: work items run in order on a thread."""

    def __init__(self):
        self.q = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            item()

    def launch(self, seconds: float) -> None:
        self.q.put(lambda: time.sleep(seconds))

    def drain(self) -> None:
        done = threading.Event()
        self.q.put(done.set)
        assert done.wait(10)

    def stop(self) -> None:
        self.q.put(None)
        self.thread.join(10)


class FakeEvent:
    """A CUDA event on FakeGpu: done when the work queued before its record has run."""

    def __init__(self, gpu: FakeGpu):
        self.gpu = gpu
        self.done = threading.Event()
        self.done.set()
        self.t = None

    def record(self) -> None:
        done = threading.Event()
        self.done = done

        def mark():
            self.t = time.monotonic()
            done.set()

        self.gpu.q.put(mark)

    def query(self) -> bool:
        return self.done.is_set()

    def synchronize(self) -> None:
        assert self.done.wait(10)

    def elapsed_time(self, end: "FakeEvent") -> float:
        return (end.t - self.t) * 1e3


class FakeComm:
    """Collectives of several ranks on threads: each call waits for every rank and checks they all made the same."""

    def __init__(self, ranks: int):
        self.ranks = ranks
        self.lock = threading.Lock()
        self.slots = {}
        self.barrier = threading.Barrier(ranks, timeout=20)

    def collective(self, rank: int, seq: int, name: str, value=None) -> list:
        with self.lock:
            self.slots.setdefault(seq, {})[rank] = (name, value)
        self.barrier.wait()
        slot = self.slots[seq]
        names = {n for n, _ in slot.values()}
        assert names == {name}, f"collective #{seq}: ranks called {sorted(names)}"
        return [slot[r][1] for r in range(self.ranks)]


class Req:
    def __init__(self, rid, tokens=0, ctx_only=True, dummy=False):
        self.py_request_id = rid
        self.parent_request_id = rid
        self.is_child = False
        self.is_attention_dp_dummy = dummy
        self.context_chunk_size = tokens
        self.context_remaining_length = tokens
        self.is_context_only_request = ctx_only
        self.state = State.CONTEXT_INIT

    def will_complete_next_iteration(self) -> bool:
        return self.is_context_only_request

    def set_exclude_last_generation_logits(self, value: bool) -> None:
        pass

    def __repr__(self):
        return f"Req({self.py_request_id})"


class Batch:
    def __init__(self, bid, ctx=(), gen=()):
        self.bid = bid
        self.context_requests = list(ctx)
        self.generation_requests = list(gen)
        self.encoder_requests = []
        self.paused_requests = []

    def all_requests(self):
        return self.context_requests + self.generation_requests

    @property
    def batch_size(self):
        return len(self.all_requests())


_NOOPS = (
    "_maybe_rebalance_kv_pools",
    "_release_unused_connector_reservations",
    "_terminate_recompute_paused_requests",
    "_pause_recompute_paused_requests",
    "_prepare_disagg_gen_transmission_complete",
    "_handle_first_token_response",
    "_handle_dynamic_draft_len",
    "_maybe_record_hang_diagnostic_phase",
    "_run_encoder_step",
    "_collect_scheduled_batch_stats",
    "_commit_kv_cache_stats",
    "_submit_encoder_step",
    "_prime_dwdp",
    "_maybe_prefetch_next_iter_mm_encoders",
    "_handle_guided_decoder_errors",
    "_update_v2_context_resources",
    "_handle_nonfinite_logits",
    "_handle_capturable_guided_decoder_errors",
    "_merge_pending_transfer_responses",
    "_adp_clear_packed_sync_state",
    "_kv_connector_terminate_requests",
    "_process_close_out_iter_stats",
    "_maybe_emit_quiescent_stats",
    "_kv_connector_drain_shutdown",
)


class FakeExecutor:
    """The executor surface the late loop calls; records (event, batch id, detail, time) in ``log``."""

    def __init__(self, plan, gpu, gpu_s=0.0, rank=0, comm=None, vetoes=(), on_schedule=None):
        self.plan = list(plan)
        self.gpu = gpu
        self.gpu_s = gpu_s
        self.comm = comm
        self.vetoes = set(vetoes)
        self.on_schedule = on_schedule
        self.seq = 0
        self.log = []
        self.collectives = []
        self.dist = SimpleNamespace(
            rank=rank, pp_size=1, cp_size=1, tp_size=comm.ranks if comm else 1, world_size=1
        )
        self.active_requests = []
        self.canceled_req_ids = []
        self.iter_counter = 0
        self.num_scheduled_requests = 0
        self.num_dummy_requests = 0
        self.num_unscheduled_requests = 0
        self._pending_num_new_active_requests = 0
        self._late_schedule_armed = False
        self._late_schedule_votes = None
        self._late_schedule_no_block = False
        self._event_loop_completed = False
        self._is_kv_manager_v2 = True
        self._kv_connector_moves_kv = False
        self.gather_all_responses = False
        self.kv_cache_transceiver = object()
        self.kv_connector_manager = None
        self.enable_attention_dp = True
        self.enable_kv_cache_events = False
        self.enable_iter_perf_stats = False
        self.is_warmup = False
        self.is_shutdown = False
        self.is_benchmark_disagg = False
        self.speculation_gate = None
        self.hang_detector = SimpleNamespace(checkpoint=lambda: None)
        self.perf_manager = SimpleNamespace(
            create_timing_events=lambda: (None, None, None),
            record_perf_events=lambda *a: contextlib.nullcontext(
                SimpleNamespace(start_time=0.0, end_time=0.0)
            ),
            enabled=False,
            compute_batch_gpu_times=lambda requests: None,
            release_forward_timing_events=lambda *a: None,
        )
        self.model_engine = SimpleNamespace(
            attn_metadata=None, kv_cache_dtype_byte_size=None, spec_metadata=None
        )
        self.resource_manager = SimpleNamespace(
            prepare_resources=lambda batch: self._note("prepare", batch),
            update_resources=lambda batch, *a, **k: self._note(
                "update_resources", batch, [r.py_request_id for r in batch.generation_requests]
            ),
            resource_managers={},
        )
        self.disagg = SimpleNamespace(
            handle_errors_synced=lambda: False,
            reap_context_sends=lambda n: None,
            handle_timeouts_synced=lambda: self._collective("timeouts"),
            check_transfer_timeouts=lambda **k: None,
            pace_idle=lambda: self._note("pace_idle"),
        )

    def __getattr__(self, name):
        if name in _NOOPS:
            return lambda *a, **k: None
        raise AttributeError(name)

    # -- recording
    def _note(self, event, batch=None, detail=None):
        bid = batch.bid if isinstance(batch, Batch) else batch
        self.log.append((event, bid, detail, time.monotonic()))

    def _collective(self, name, value=None):
        self.collectives.append(name)
        seq, self.seq = self.seq, self.seq + 1
        if self.comm is None:
            return [value]
        return self.comm.collective(self.dist.rank, seq, name, value)

    def first(self, event, bid):
        return next(i for i, e in enumerate(self.log) if e[0] == event and e[1] == bid)

    def time_of(self, event, bid):
        return self.log[self.first(event, bid)][3]

    # -- the loop's calls
    def _can_pause_for_rebalance(self):
        return False

    def _prepare_and_schedule_batch(self):
        self._note(
            "schedule",
            self.plan[0].bid if self.plan else None,
            ([r.py_request_id for r in self.active_requests], self._late_schedule_no_block),
        )
        self._collective("fetch")
        if not self.plan:
            return None, None
        batch = self.plan.pop(0)
        known = {id(r) for r in self.active_requests}
        self.active_requests.extend(r for r in batch.all_requests() if id(r) not in known)
        self.num_scheduled_requests = batch.batch_size
        if self.on_schedule is not None:
            self.on_schedule(self, batch)
        return batch, None

    def _check_benchmark_disagg_gate(self, batch, can_forward):
        return can_forward, False

    def _can_queue(self, batch):
        columns = (
            late_schedule.local_vote(batch, self.canceled_req_ids)
            if self._late_schedule_armed
            else []
        )
        rows = self._collective("vote", [batch.batch_size] + columns)
        if columns:
            self._late_schedule_votes = ([r[1] for r in rows], [r[2] for r in rows])
        can_queue = all(r[0] > 0 for r in rows)
        return can_queue, batch.batch_size > 0

    def _kv_connector_start_batch(self, batch):
        if batch.bid in self.vetoes:
            return False, False
        return True, True

    def _revert_unexecuted_alloc(self, batch):
        self._note("revert", batch)

    def _finalize_adp_dummy_allocation(self, can_queue):
        self._note("finalize", None, can_queue)
        if not can_queue:
            self.active_requests[:] = [
                r for r in self.active_requests if not r.is_attention_dp_dummy
            ]

    def _step_scope(self, batch):
        return contextlib.nullcontext()

    def _forward_step(self, batch):
        self._note("forward", batch)
        self.gpu.launch(self.gpu_s)
        return {"logits": None}

    def _capturable_guided_batch_id(self):
        return None

    def _sample_async(self, batch, outputs):
        return SimpleNamespace(bid=batch.bid)

    def _wait_for_model_engine_input_copy(self):
        pass

    def _update_request_states(self, batch):
        self._note("request_states", batch)
        self.active_requests[:] = [r for r in self.active_requests if not r.is_attention_dp_dummy]
        for req in batch.context_requests:
            req.context_remaining_length -= req.context_chunk_size
            if req.context_remaining_length == 0:
                req.state = State.GENERATION_IN_PROGRESS

    def _update_requests(self, sample_state, resource_manager):
        self.gpu.drain()
        self._note("update_requests", sample_state.bid)

    def _update_v2_generation_resources(self, batch):
        self._note("v2_generation", batch, [r.py_request_id for r in batch.generation_requests])

    def _send_kv_async(self, requests):
        self._note("send_kv", None, [r.py_request_id for r in requests])

    def _handle_canceled_requests(self):
        self._note("cancel", None, list(self.canceled_req_ids))
        self.canceled_req_ids.clear()

    def _handle_responses(self):
        self._note("responses", None, [r.py_request_id for r in self.active_requests])
        self._collective("responses")
        finished = [
            r
            for r in self.active_requests
            if r.state in (State.GENERATION_TO_COMPLETE, State.GENERATION_IN_PROGRESS)
            and r.context_remaining_length == 0
            and not r.is_attention_dp_dummy
        ]
        self.active_requests[:] = [
            r for r in self.active_requests if r not in finished and not r.is_attention_dp_dummy
        ]
        return finished

    def _enqueue_responses(self, responses):
        self._collective("responses")

    def _flush_pending_transfer_responses(self):
        self._collective("flush")

    def _flush_iter_stats_synced(self):
        self._collective("iter_stats")


def _run(ex, gpu, margin_ms=50.0):
    scheduler = LateScheduler(ex, margin_ms, event_factory=lambda: FakeEvent(gpu))
    try:
        scheduler.run(lambda: None)
    finally:
        gpu.stop()
    return scheduler


def _ctx_batches(n, tokens=4096, start=0):
    return [Batch(i, ctx=[Req(100 + i, tokens)]) for i in range(start, start + n)]


# ---- ordering -----------------------------------------------------------------------------------------------------


def test_late_iterations_run_the_next_front_during_the_forward_and_responses_before_the_next_launch():
    gpu = FakeGpu()
    ex = FakeExecutor(_ctx_batches(5), gpu, gpu_s=0.25)
    scheduler = _run(ex, gpu, margin_ms=50.0)

    assert ex._event_loop_completed and not ex._late_schedule_armed
    assert scheduler.stats.total_late == 5 and scheduler.stats.total_stock == 0
    for m in range(4):
        order = [
            ex.first("forward", m),
            ex.first("request_states", m),
            ex.first("schedule", m + 1),
            ex.first("update_requests", m),
            ex.first("forward", m + 1),
        ]
        assert order == sorted(order), (m, order)
        # The next front sees batch m's request retired and never blocks on the request queue.
        active, no_block = ex.log[ex.first("schedule", m + 1)][2]
        assert 100 + m not in active and no_block
    # Without history the front starts at once; with it, the trigger holds it until shortly before the GPU step ends.
    assert ex.time_of("schedule", 1) - ex.time_of("forward", 0) < 0.1
    for m in (2, 3):
        lead = ex.time_of("schedule", m + 1) - ex.time_of("forward", m)
        assert 0.1 < lead < 0.25, (m, lead)
        assert ex.time_of("schedule", m + 1) < ex.time_of("update_requests", m)
    assert scheduler.stats.waited >= 2
    # One tail per iteration: the iteration counter keeps the non-overlap values.
    assert ex.iter_counter == 5


def test_an_ineligible_iteration_runs_in_the_non_overlap_order():
    gpu = FakeGpu()
    plan = (
        _ctx_batches(1)
        + [Batch(1, ctx=[Req(101, 4096, ctx_only=False)])]
        + _ctx_batches(1, start=2)
    )
    ex = FakeExecutor(plan, gpu)
    scheduler = _run(ex, gpu)

    assert scheduler.stats.total_late == 2 and scheduler.stats.total_stock == 1
    # Batch 1 (not context-only): its responses precede the next schedule.
    assert ex.first("update_requests", 1) < ex.first("schedule", 2)
    # Batch 0 (late): the next schedule precedes its sampler sync.
    assert ex.first("schedule", 1) < ex.first("update_requests", 0)


def test_two_ranks_make_the_same_collectives_when_one_rank_votes_against_the_late_order():
    comm = FakeComm(2)
    plans = [
        _ctx_batches(4),
        _ctx_batches(1)
        + [Batch(1, ctx=[Req(201, 2048)], gen=[Req(202)])]
        + _ctx_batches(2, start=2),
    ]
    gpus = [FakeGpu(), FakeGpu()]
    executors = [FakeExecutor(plans[r], gpus[r], gpu_s=0.05, rank=r, comm=comm) for r in range(2)]
    errors = []
    schedulers = [None, None]

    def rank_main(r):
        try:
            schedulers[r] = _run(executors[r], gpus[r])
        except BaseException as e:  # noqa: BLE001 - reported by the main thread
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert all(not t.is_alive() for t in threads)
    assert executors[0].collectives == executors[1].collectives
    for ex, scheduler in zip(executors, schedulers):
        # Iteration 1 holds a generation request on rank 1: both ranks run it in the non-overlap order.
        assert scheduler.stats.total_stock == 1 and scheduler.stats.total_late == 3
        assert ex.first("update_requests", 1) < ex.first("schedule", 2)
        assert ex.first("schedule", 1) < ex.first("update_requests", 0)


# ---- rollback and guards --------------------------------------------------------------------------------------------


def test_a_fleet_veto_of_the_next_batch_rolls_it_back_and_runs_an_idle_pass():
    gpu = FakeGpu()
    dummy = Req(-1, dummy=True)
    plan = [
        Batch(0, ctx=[Req(100, 4096)]),
        Batch(1, ctx=[Req(101, 4096)], gen=[dummy]),
        Batch(2, ctx=[Req(102, 4096)]),
    ]
    ex = FakeExecutor(plan, gpu, vetoes={1})
    _run(ex, gpu)

    events = [(e[0], e[1], e[2]) for e in ex.log]
    revert = events.index(("revert", 1, None))
    rollback = events.index(("finalize", None, False))
    # Batch 1 is decided and rolled back during forward 0, before batch 0's responses.
    assert ex.first("schedule", 1) < revert < rollback < ex.first("update_requests", 0)
    assert not any(e[0] == "forward" and e[1] == 1 for e in ex.log)
    assert [e[0] for e in ex.log].count("pace_idle") == 1
    assert dummy not in ex.active_requests
    assert ex.iter_counter == 3


def test_back_runs_without_the_next_batchs_pad_dummy_and_with_its_cancellations_deferred():
    gpu = FakeGpu()
    dummy0, dummy1 = Req(-1, dummy=True), Req(-2, dummy=True)
    req0, req1 = Req(100, 4096), Req(101, 4096)
    plan = [Batch(0, ctx=[req0], gen=[dummy0]), Batch(1, ctx=[req1], gen=[dummy1])]

    def on_schedule(ex, batch):
        if batch.bid == 1:  # a cancellation of batch 1's request arrives with its fetch
            ex.canceled_req_ids.append(101)

    ex = FakeExecutor(plan, gpu, on_schedule=on_schedule)
    seen = {}
    original = ex._handle_responses

    def handle_responses():
        if "back0" not in seen:
            seen["back0"] = (
                [r.py_request_id for r in ex.active_requests],
                list(ex.canceled_req_ids),
            )
        return original()

    ex._handle_responses = handle_responses
    sched = LateScheduler(ex, 50.0, event_factory=lambda: FakeEvent(gpu))
    ex._late_schedule_armed = True
    rec0 = sched.front()
    assert sched.late_ok(rec0)
    sched.launch(rec0)
    sched.post_launch(rec0)
    assert rec0.retired == [req0]
    nxt = sched.front_ahead(rec0.retired)
    # The front saw batch 0's request retired; it comes back in its place, ahead of what the front added.
    assert ex.log[ex.first("schedule", 1)][2][0] == []
    assert ex.active_requests == [req0, req1, dummy1]
    hidden = sched.hide_pad_dummies()
    deferred = sched.defer_cancels(nxt)
    assert hidden == [dummy1] and deferred == [101] and ex.canceled_req_ids == []
    finished = sched.back(rec0, late=True)
    ex.canceled_req_ids.extend(deferred)
    ex.active_requests.extend(hidden)
    gpu.stop()

    assert finished == [req0]
    # back(0) saw neither batch 1's dummy nor its cancellation.
    assert seen["back0"] == ([100, 101], [])
    # Batch 0's retired dummy is out of the KV send and the resource updates.
    assert ex.log[ex.first("send_kv", None)][2] == [100]
    assert ex.log[ex.first("v2_generation", 0)][2] == []
    assert ex.log[ex.first("update_resources", 0)][2] == []
    assert rec0.scheduled_batch.generation_requests == [dummy0]
    # Afterwards the dummy and the cancellation are back; batch 1 is not late-eligible (pending cancellation).
    assert ex.active_requests == [req1, dummy1] and ex.canceled_req_ids == [101]
    assert not sched.late_ok(nxt)


def test_a_failed_forward_keeps_the_late_order_and_enters_the_response_gather_empty():
    gpu = FakeGpu()
    ex = FakeExecutor(_ctx_batches(2), gpu)
    ex._forward_step = lambda batch: ex._note("forward", batch)
    _run(ex, gpu)

    # No sampler state: no request-state update, an empty response gather, the next front still during the step.
    assert not any(e[0] in ("request_states", "update_requests") for e in ex.log)
    assert ex.collectives.count("responses") == 2
    assert ex.iter_counter == 2


# ---- pieces -------------------------------------------------------------------------------------------------------


def test_the_step_predictor_leads_by_the_front_the_margin_and_the_error():
    pred = StepPredictor(alpha=0.5)
    assert pred.lead_s(4096, 60.0) is None
    pred.observe_step(4096, 100.0)
    assert pred.lead_s(4096, 60.0) is None  # no front measured yet
    pred.observe_front(10.0)
    step_s, lead_s = pred.lead_s(4096, 60.0, margin_fraction=0.04)
    assert step_s == pytest.approx(0.1) and lead_s == pytest.approx((10.0 + 60.0 + 4.0) / 1e3)
    pred.observe_step(4000, 140.0)  # same bucket: EWMA and error
    step_s, lead_s = pred.lead_s(4096, 60.0, margin_fraction=0.0)
    assert step_s == pytest.approx(0.12) and lead_s == pytest.approx((10.0 + 60.0 + 20.0) / 1e3)
    assert pred.lead_s(16385, 60.0) is None  # another bucket


def test_the_local_vote_counts_tokens_and_admits_only_finishing_context_only_requests():
    dummy = Req(-1, dummy=True)
    assert late_schedule.local_vote(Batch(0, ctx=[Req(1, 300), Req(2, 200)], gen=[dummy])) == [
        500,
        1,
    ]
    assert late_schedule.local_vote(Batch(0, ctx=[Req(1, 300, ctx_only=False)])) == [300, 0]
    assert late_schedule.local_vote(Batch(0, ctx=[Req(1, 300)], gen=[Req(2)])) == [301, 0]
    assert late_schedule.local_vote(Batch(0, ctx=[Req(1, 300)]), canceled_req_ids=[1]) == [300, 0]


def _declinable_executor(**overrides):
    ex = SimpleNamespace(
        dist=SimpleNamespace(pp_size=1, cp_size=1, rank=0),
        disable_overlap_scheduler=True,
        kv_cache_transceiver=SimpleNamespace(),
        drafter=None,
        draft_model_engine=None,
        model_engine=SimpleNamespace(is_spec_decode=False),
        guided_decoder=None,
    )
    for name, value in overrides.items():
        setattr(ex, name, value)
    return ex


@pytest.mark.parametrize(
    "overrides, declined",
    [
        ({}, False),
        ({"disable_overlap_scheduler": False}, True),
        ({"kv_cache_transceiver": None}, True),
        ({"drafter": object()}, True),
        ({"guided_decoder": object()}, True),
        ({"_packed_sync_enabled": True}, True),
        ({"_enable_remote_tail_adp": True}, True),
        ({"dist": SimpleNamespace(pp_size=1, cp_size=2, rank=0)}, True),
    ],
)
def test_late_scheduling_is_declined_where_it_cannot_run(overrides, declined):
    reason = late_schedule.decline_reason(_declinable_executor(**overrides))
    assert (reason is not None) is declined


# ---- the executor's side ------------------------------------------------------------------------------------------


def test_the_attention_dp_vote_carries_the_late_columns_while_the_loop_runs():
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    gathered = []

    def allgather(values):
        gathered.append(list(values))
        peer = [values[0], 700, 0][: len(values)]
        return np.array([list(values), peer], dtype=np.int64)

    executor = object.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(cuda_graph_runner=None)
    executor.enable_attention_dp = True
    executor.dist = SimpleNamespace(
        tp_size=2, cp_size=1, tp_rank=0, tp_cp_allgather_int64=allgather
    )
    executor.canceled_req_ids = []
    batch = Batch(0, ctx=[Req(1, 300)])

    assert executor._can_queue(batch) == (True, True)
    assert gathered[-1] == [1] and executor._late_schedule_votes is None

    executor._late_schedule_armed = True
    assert executor._can_queue(batch) == (True, True)
    assert gathered[-1] == [1, 300, 1]
    assert executor._late_schedule_votes == ([300, 700], [1, 0])


def test_the_late_loop_falls_back_to_the_non_overlap_loop_where_declined():
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(pp_size=1, cp_size=1, rank=0)
    executor.disable_overlap_scheduler = False
    executor._executor_loop = Mock()

    executor._executor_loop_late_schedule()

    executor._executor_loop.assert_called_once_with()
