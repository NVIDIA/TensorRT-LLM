# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Late scheduling for disaggregated context workers (RuntimeHooks.ctx_late_schedule_margin_ms).

The non-overlap executor loop runs, per iteration m::

    front(m)  fetch, schedule, _can_queue, prepare_resources, KV connector metadata and start_batch
    launch(m) forward and sampling
    back(m)   sampler sync, KV send, cancellations, responses, update_resources
    tail(m)   timeouts, response flush, iteration stats

so the GPU idles through back(m), tail(m) and front(m+1). The overlap loop hides front(m+1) but decides batch m+1 a
whole step early and emits batch m's responses only after batch m+1's launch. Late scheduling keeps the non-overlap
forward, sampling and response code and moves only front(m+1): it runs right after launch(m), while forward m is on
the GPU, started as late as the predicted end of forward m allows (the trigger). back(m) then emits batch m's
responses, and launch(m+1) follows::

    launch(m) -> post_launch(m) -> trigger wait -> front(m+1) -> back(m) -> tail(m) -> launch(m+1)

post_launch(m) is what the overlap loop does right after a launch: wait for the input copy, advance the context
chunks (_update_request_states), mark context-only requests whose context ended GENERATION_TO_COMPLETE (so the next
schedule does not take them) and update the V2 context KV.

Guards while back(m) runs after front(m+1):
  * batch m's retired requests are out of ``active_requests`` during front(m+1), so the attention-DP rank states,
    the router and the pad-dummy decision see the requests the non-overlap order sees;
  * batch m+1's attention-DP pad dummy is hidden from ``active_requests`` during back(m) (``_handle_responses``
    terminates every pad dummy it sees) and put back at the end of the list afterwards;
  * cancellations of requests already in batch m+1 wait for a later iteration (they would be freed before batch m+1
    launches);
  * batch m's retired pad dummy is left out of the KV send and the resource updates (its id may already name batch
    m+1's dummy);
  * ``iter_counter``, the iteration-log counters and the new-request count keep the non-overlap values.

A fleet that does not queue batch m+1 (``_can_queue`` or the KV connector's start vote) reverts it in front(m+1), as
the non-overlap loop does: its allocations are reverted and the attention-DP pad dummy is rolled back
(``_finalize_adp_dummy_allocation(False)``). The next iteration is then an idle pass.

Late-eligible (identical on every rank, since front and back both hold collectives): every rank's batch holds only
context-only requests that finish with their first token (plus attention-DP dummies) and no request with a pending
cancellation. Two int64 columns ride on ``_can_queue``'s attention-DP vote; without attention DP the TP ranks hold
identical batches. Other iterations, warmup and shutdown run in the non-overlap order.

Trigger: after post_launch(m) the executor thread sleeps until ``t_launch(m) + T_pred - (front_pred + margin)``,
polling the step-end CUDA event (it wakes at once when the GPU is done). T_pred is the EWMA of the measured GPU step
(CUDA events around forward and sampling) per bucket of the fleet's largest per-rank token count; front_pred is the
EWMA of the measured front duration; margin is the model's ``ctx_late_schedule_margin_ms`` plus
``MARGIN_FRACTION`` of T_pred plus the EWMA of the prediction error. Without history it does not wait.

Numerics: a batch runs the non-overlap forward and sampling code, so a given batch computes exactly as before; batch
composition can differ only through arrival timing.
"""

import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from .llm_request import LlmRequestState
from .resource_manager import ResourceManagerType

# Part of the predicted GPU step added to the trigger's margin.
MARGIN_FRACTION = 0.04
# Weight of a new sample in the step, front and error EWMAs.
EWMA_ALPHA = 0.2
# Seconds between two summary lines.
LOG_INTERVAL_S = 60.0
# Upper bounds of the token buckets the GPU step is predicted per (the last bucket is open).
TOKEN_BUCKETS = (1024, 2048, 4096, 8192, 12288, 16384)

_COUNTERS = ("num_scheduled_requests", "num_dummy_requests", "num_unscheduled_requests")
SHUTDOWN = "shutdown"
RETRY = "retry"


def bucket_of(tokens: int) -> int:
    for i, bound in enumerate(TOKEN_BUCKETS):
        if tokens <= bound:
            return i
    return len(TOKEN_BUCKETS)


class StepPredictor:
    """EWMA of the GPU step (ms) and of its absolute error per token bucket, and of the front duration (ms)."""

    def __init__(self, alpha: float = EWMA_ALPHA):
        self.alpha = alpha
        self.step = {}
        self.err = {}
        self.front: Optional[float] = None

    def observe_step(self, tokens: int, ms: float) -> None:
        b = bucket_of(tokens)
        prev = self.step.get(b)
        if prev is None:
            self.step[b] = ms
            self.err[b] = 0.0
            return
        a = self.alpha
        self.err[b] = (1 - a) * self.err[b] + a * abs(ms - prev)
        self.step[b] = (1 - a) * prev + a * ms

    def observe_front(self, ms: float) -> None:
        self.front = ms if self.front is None else (1 - self.alpha) * self.front + self.alpha * ms

    def lead_s(
        self, tokens: int, margin_ms: float, margin_fraction: float = MARGIN_FRACTION
    ) -> Optional[Tuple[float, float]]:
        """(predicted step s, how long before its end the front must start s), or None without history."""
        b = bucket_of(tokens)
        step = self.step.get(b)
        if step is None or self.front is None:
            return None
        lead = self.front + margin_ms + margin_fraction * step + self.err.get(b, 0.0)
        return step / 1e3, lead / 1e3


@dataclass
class LateIteration:
    """One scheduled iteration, from its front to its tail."""

    scheduled_batch: Any
    iter_stats: Any
    can_queue: bool
    counters: Tuple[int, int, int]
    # (scheduled tokens, late-eligible) of every rank, from _can_queue's vote; None without attention DP.
    votes: Optional[Tuple[List[int], List[int]]] = None
    new_active: int = 0
    iter_start_time: float = 0.0
    max_tokens: int = 0
    sample_state: Any = None
    guided_batch_id: Optional[int] = None
    scheduled_batch_stats: Any = None
    gpu_forward_start: Any = None
    gpu_forward_end: Any = None
    gpu_forward_events_from_perf_pool: bool = False
    ev_start: Any = None
    ev_end: Any = None
    t_launch: float = 0.0
    # Context-only requests whose context ended in this batch (late order only).
    retired: Optional[list] = None


class _Stats:
    def __init__(self):
        self.reset()
        self.t_last = time.monotonic()
        self.total_late = 0
        self.total_stock = 0

    def reset(self) -> None:
        self.late = self.stock = self.idle = 0
        self.wait_s = self.front_s = self.err_s = 0.0
        self.waited = self.n_err = 0
        self.front_after_gpu = 0
        self.dummies_hidden = self.cancels_deferred = self.retired_hidden = 0
        # GPU gap between a step's end (sampling done) and the next step's start, by the order of the earlier step.
        self.gap_late_s = self.gap_stock_s = 0.0
        self.n_gap_late = self.n_gap_stock = 0


def decline_reason(ex) -> Optional[str]:
    """Why the late loop cannot run on this executor (None: it can). Configuration only, so every rank decides alike."""
    if ex.dist.pp_size > 1:
        return "pipeline parallelism"
    if getattr(ex.dist, "cp_size", 1) > 1:
        return "context parallelism"
    if not ex.disable_overlap_scheduler:
        return "the overlap scheduler is on"
    if ex.kv_cache_transceiver is None:
        return "no KV cache transceiver (not a disaggregated worker)"
    if ex.drafter is not None or getattr(ex, "draft_model_engine", None) is not None:
        return "a drafter"
    if getattr(getattr(ex, "model_engine", None), "is_spec_decode", False):
        return "speculative decoding in the model"
    if ex.guided_decoder is not None:
        return "a guided decoder"
    if getattr(ex, "is_encoder_decoder", False) or getattr(
        ex, "_mm_encoder_item_scheduling_enabled", False
    ):
        return "encoder work"
    if getattr(ex, "_resource_governor_enabled", False):
        return "the resource governor"
    if getattr(ex, "_enable_remote_tail_adp", False):
        return "conditional attention DP"
    if getattr(ex, "_packed_sync_enabled", False):
        return "the packed loop-head exchange"
    if (
        getattr(ex, "dwdp_manager", None) is not None
        or getattr(ex, "dense_dwdp_manager", None) is not None
    ):
        return "DWDP"
    if getattr(ex, "is_benchmark_disagg", False):
        return "the generation-only benchmark fill gate"
    if getattr(ex.kv_cache_transceiver, "pipeline_transfer_enabled", False) is True:
        return "pipelined KV transfer"
    return None


def local_vote(scheduled_batch, canceled_req_ids=None) -> List[int]:
    """[scheduled tokens, late-eligible] of this rank's batch, added to _can_queue's attention-DP vote.

    Not eligible: a generation request, a context request that is not context-only or will not finish with its first
    token, encoder work, or a request whose cancellation is pending (its batch then runs in the non-overlap order, so
    the cancellation lands before the next schedule instead of waiting chunk after chunk).
    """
    tokens = 0
    ok = 1
    if scheduled_batch.encoder_requests:
        ok = 0
    canceled = set(canceled_req_ids) if canceled_req_ids else ()
    for req in scheduled_batch.context_requests:
        if req.is_attention_dp_dummy:
            continue
        tokens += req.context_chunk_size
        if not (req.is_context_only_request and req.will_complete_next_iteration()):
            ok = 0
        if canceled and (req.parent_request_id if req.is_child else req.py_request_id) in canceled:
            ok = 0
    for req in scheduled_batch.generation_requests:
        if req.is_attention_dp_dummy:
            continue
        ok = 0
        tokens += 1
    return [int(tokens), int(ok)]


def retire_finished_context(scheduled_batch) -> list:
    """Mark context-only requests whose context just ended GENERATION_TO_COMPLETE, out of the next schedule.

    Runs after _update_request_states, which (overlap scheduler off) leaves them GENERATION_IN_PROGRESS; this is what
    _update_request_states does for them with the overlap scheduler on. Returns the requests it moved.
    """
    moved = []
    for req in scheduled_batch.context_requests:
        if req.is_attention_dp_dummy or req.state != LlmRequestState.GENERATION_IN_PROGRESS:
            continue
        if req.context_remaining_length == 0 and req.will_complete_next_iteration():
            req.set_exclude_last_generation_logits(False)
            req.state = LlmRequestState.GENERATION_TO_COMPLETE
            moved.append(req)
    return moved


def _without(requests: list, gone: list) -> list:
    ids = {id(r) for r in gone}
    return [r for r in requests if id(r) not in ids]


def _merge_back(before: list, now: list, gone: list) -> list:
    """Survivors and the requests set aside, in their original order, then what was added meanwhile."""
    alive = {id(r) for r in now}
    set_aside = {id(r) for r in gone}
    known = {id(r) for r in before}
    return [r for r in before if id(r) in alive or id(r) in set_aside] + [
        r for r in now if id(r) not in known
    ]


class LateScheduler:
    """The non-overlap executor loop with the next iteration's front during the forward (module docstring)."""

    def __init__(
        self,
        ex,
        margin_ms: float,
        event_factory: Optional[Callable[[], Any]] = None,
    ):
        self.ex = ex
        self.margin_ms = float(margin_ms)
        self.can_forward = not ex.is_benchmark_disagg
        self.pred = StepPredictor()
        self.stats = _Stats()
        make = event_factory or (lambda: torch.cuda.Event(enable_timing=True))
        # Two iterations' events can be live at once (batch m and batch m+1); four pairs leave slack.
        self._events = [(make(), make()) for _ in range(4)]
        self._next_event = 0
        self.prev: Optional[Tuple[LateIteration, bool]] = (
            None  # (iteration, late) launched just before
        )

    def _event_pair(self):
        pair = self._events[self._next_event % len(self._events)]
        self._next_event += 1
        return pair

    # -- phases (each is _executor_loop's code, same calls in the same order) ------------------------------------------

    def front(self):
        """The loop head up to the forward. Returns a LateIteration, SHUTDOWN or RETRY."""
        ex = self.ex
        if ex._is_kv_manager_v2 and ex._can_pause_for_rebalance():
            ex._maybe_rebalance_kv_pools()
        flush_transfer_errors = ex.disagg.handle_errors_synced()
        if flush_transfer_errors and (
            not ex.gather_all_responses or ex.dist.tp_size == ex.dist.world_size
        ):
            ex._flush_pending_transfer_responses()
        ex._late_schedule_votes = None
        scheduled_batch, iter_stats = ex._prepare_and_schedule_batch()
        if scheduled_batch is None:
            return SHUTDOWN
        self.can_forward, should_retry = ex._check_benchmark_disagg_gate(
            scheduled_batch, self.can_forward
        )
        if should_retry:
            ex._release_unused_connector_reservations()
            if ex._is_kv_manager_v2:
                ex._revert_unexecuted_alloc(scheduled_batch)
                ex._terminate_recompute_paused_requests(scheduled_batch)
                ex._pause_recompute_paused_requests(scheduled_batch)
            ex._finalize_adp_dummy_allocation(False)
            ex._flush_pending_transfer_responses()
            return RETRY
        if ex._is_kv_manager_v2:
            ex._terminate_recompute_paused_requests(scheduled_batch)
            ex._pause_recompute_paused_requests(scheduled_batch)
        else:
            ex._terminate_requests(scheduled_batch.paused_requests)
            ex._pause_requests(scheduled_batch.paused_requests)
        can_queue, _ = ex._can_queue(scheduled_batch)
        ex._release_unused_connector_reservations(scheduled_batch if can_queue else None)
        if can_queue:
            ex._prepare_disagg_gen_transmission_complete(scheduled_batch)
            if ex.kv_cache_transceiver:
                ex._handle_first_token_response(scheduled_batch)
            ex._handle_dynamic_draft_len(scheduled_batch)
            ex._maybe_record_hang_diagnostic_phase("preparing_resources", scheduled_batch)
            ex.resource_manager.prepare_resources(scheduled_batch)
        if ex._kv_connector_moves_kv:
            ex.kv_connector_manager.handle_metadata()
        if can_queue:
            can_queue, _ = ex._kv_connector_start_batch(scheduled_batch)
        elif ex._kv_connector_moves_kv:
            can_queue, _ = ex._can_queue(scheduled_batch)
        if not can_queue:
            ex._revert_unexecuted_alloc(scheduled_batch)
        ex._finalize_adp_dummy_allocation(can_queue)
        if not can_queue and scheduled_batch.encoder_requests:
            ex._run_encoder_step(scheduled_batch.encoder_requests)
        rec = LateIteration(
            scheduled_batch=scheduled_batch,
            iter_stats=iter_stats,
            can_queue=can_queue,
            counters=tuple(getattr(ex, n) for n in _COUNTERS),
            votes=ex._late_schedule_votes,
        )
        ex._late_schedule_votes = None
        return rec

    def late_ok(self, rec: LateIteration) -> bool:
        """Run iteration rec in the late order? Every input is the same on every rank."""
        ex = self.ex
        if rec.votes is None:
            tokens, ok = local_vote(rec.scheduled_batch, ex.canceled_req_ids)
            rec.votes = ([tokens], [ok])
        tokens, oks = rec.votes
        rec.max_tokens = max(tokens) if tokens else 0
        if ex.is_warmup or ex.is_shutdown:
            return False
        return bool(oks) and all(oks)

    def launch(self, rec: LateIteration) -> None:
        """The loop from the scheduled-batch stats through the forward, the sampling and the perf timing."""
        ex = self.ex
        scheduled_batch = rec.scheduled_batch
        rec.scheduled_batch_stats = (
            ex._collect_scheduled_batch_stats(scheduled_batch)
            if rec.iter_stats is not None
            else None
        )
        ex._commit_kv_cache_stats(scheduled_batch)
        gpu_forward_start, gpu_forward_end, gpu_sample_end = ex.perf_manager.create_timing_events()
        if rec.iter_stats is not None and gpu_forward_start is None:
            gpu_forward_start, gpu_forward_end = ex.perf_manager.borrow_forward_timing_events()
            rec.gpu_forward_events_from_perf_pool = True
        rec.gpu_forward_start, rec.gpu_forward_end = gpu_forward_start, gpu_forward_end
        ev_start, ev_end = self._event_pair()
        ev_start.record()
        rec.t_launch = time.monotonic()
        sample_state = None
        sample_timing = None
        with ex._step_scope(scheduled_batch):
            if scheduled_batch.encoder_requests:
                ex._submit_encoder_step(scheduled_batch.encoder_requests)
            with ex.perf_manager.record_perf_events(
                gpu_forward_start, gpu_forward_end
            ) as fwd_timing:
                ex._prime_dwdp()
                batch_outputs = ex._forward_step(scheduled_batch)
                rec.guided_batch_id = ex._capturable_guided_batch_id()
            # None: _forward_step hit an exception and _handle_errors already failed the affected requests.
            if batch_outputs is not None:
                ex._maybe_prefetch_next_iter_mm_encoders(scheduled_batch)
                with ex.perf_manager.record_perf_events(None, gpu_sample_end) as sample_timing:
                    sample_state = ex._sample_async(scheduled_batch, batch_outputs)
        ev_end.record()
        rec.ev_start, rec.ev_end = ev_start, ev_end
        if batch_outputs is not None:
            if ex.perf_manager.enabled:
                ex.perf_manager.save_timing_to_requests(
                    scheduled_batch.all_requests(),
                    gpu_forward_start,
                    gpu_forward_end,
                    gpu_sample_end,
                    fwd_timing.start_time,
                    fwd_timing.end_time,
                    sample_timing.start_time,
                    sample_timing.end_time,
                )
            ex._handle_guided_decoder_errors(scheduled_batch, None)
            if not ex.is_warmup:
                spec_resource_mgr = ex.resource_manager.resource_managers.get(
                    ResourceManagerType.SPEC_RESOURCE_MANAGER
                )
                if spec_resource_mgr is not None and hasattr(spec_resource_mgr, "process_and_save"):
                    spec_resource_mgr.process_and_save(
                        scheduled_batch, ex.model_engine.spec_metadata
                    )
        rec.sample_state = sample_state

    def post_launch(self, rec: LateIteration) -> None:
        """What the overlap loop does right after a launch, so the next schedule sees batch m's progress."""
        ex = self.ex
        scheduled_batch = rec.scheduled_batch
        rec.retired = []
        if rec.sample_state is None:
            return
        # _update_request_states can terminate the pad dummy (frees V2 pages, writes host page indices): wait until
        # the forward's input preparation has consumed the host buffers, as the overlap loop does.
        ex._wait_for_model_engine_input_copy()
        ex._update_request_states(scheduled_batch)
        rec.retired = retire_finished_context(scheduled_batch)
        if ex._is_kv_manager_v2 and scheduled_batch.context_requests:
            ex._update_v2_context_resources(scheduled_batch)

    def trigger_wait(self, rec: LateIteration) -> None:
        """Sleep until front(m+1) must start for it to end with forward m, or until the GPU ends it."""
        lead = self.pred.lead_s(rec.max_tokens, self.margin_ms)
        if lead is None:
            return
        step_s, lead_s = lead
        wake = rec.t_launch + step_s - lead_s
        t0 = time.monotonic()
        if wake <= t0:
            return
        ev = rec.ev_end
        while True:
            now = time.monotonic()
            if now >= wake or ev.query():
                break
            time.sleep(min(wake - now, 0.002))
        self.stats.wait_s += time.monotonic() - t0
        self.stats.waited += 1

    def front_ahead(self, retired: Optional[list]):
        """front(m+1) while forward m runs, with the non-overlap values of iter_counter and the per-iteration counters.

        The requests batch m retired (context done, response still to come in back(m)) are out of active_requests
        for the duration, as the non-overlap order has them by then: the attention-DP rank states, the router's
        admission counts and the pad-dummy decision see the same requests (no pad-dummy step for a retiring request).
        """
        ex = self.ex
        saved = tuple(getattr(ex, n) for n in _COUNTERS)
        pending_new = ex._pending_num_new_active_requests
        before = None
        if retired:
            before = list(ex.active_requests)
            ex.active_requests[:] = _without(before, retired)
            self.stats.retired_hidden += len(retired)
        ex.iter_counter += 1
        # Never block on the request queue here: with only retiring requests live the fleet looks idle, and blocking
        # would hold back(m)'s responses, which are what the clients wait for.
        ex._late_schedule_no_block = True
        t0 = time.monotonic()
        try:
            nxt = self.front()
        finally:
            ex._late_schedule_no_block = False
            ex.iter_counter -= 1
            if before is not None:
                ex.active_requests[:] = _merge_back(before, list(ex.active_requests), retired)
        self.pred.observe_front((time.monotonic() - t0) * 1e3)
        self.stats.front_s += time.monotonic() - t0
        for n, v in zip(_COUNTERS, saved):
            setattr(ex, n, v)
        new_active = ex._pending_num_new_active_requests - pending_new
        ex._pending_num_new_active_requests = pending_new
        if isinstance(nxt, LateIteration):
            nxt.new_active = new_active
        else:
            ex._pending_num_new_active_requests += new_active
        return nxt

    def hide_pad_dummies(self) -> list:
        ex = self.ex
        hidden = [r for r in ex.active_requests if r.is_attention_dp_dummy]
        if hidden:
            ex.active_requests[:] = [r for r in ex.active_requests if not r.is_attention_dp_dummy]
        return hidden

    def defer_cancels(self, nxt) -> list:
        ex = self.ex
        if not ex.canceled_req_ids or not isinstance(nxt, LateIteration):
            return []
        in_next = {
            (r.parent_request_id if r.is_child else r.py_request_id)
            for r in nxt.scheduled_batch.all_requests()
            if not r.is_attention_dp_dummy
        }
        deferred = [i for i in ex.canceled_req_ids if i in in_next]
        if deferred:
            ex.canceled_req_ids[:] = [i for i in ex.canceled_req_ids if i not in in_next]
        return deferred

    def _update_resources(self, scheduled_batch, late: bool, update: Callable[[], None]) -> None:
        """Run a resource update of batch m, without its retired pad dummy in the late order."""
        if late and any(r.is_attention_dp_dummy for r in scheduled_batch.generation_requests):
            saved = scheduled_batch.generation_requests
            scheduled_batch.generation_requests = [r for r in saved if not r.is_attention_dp_dummy]
            try:
                update()
            finally:
                scheduled_batch.generation_requests = saved
        else:
            update()

    def back(self, rec: LateIteration, late: bool) -> list:
        """The loop from _update_request_states through update_resources. Returns the finished requests."""
        ex = self.ex
        scheduled_batch = rec.scheduled_batch
        sample_state = rec.sample_state
        if sample_state is None:
            # Healthy attention-DP peers still enter the _handle_responses gather; enter it with no responses.
            ex._enqueue_responses([])
            return []
        if not late:
            ex._update_request_states(scheduled_batch)
        ex._update_requests(sample_state, ex.resource_manager)
        if ex.speculation_gate is not None:
            ex._update_batch_acceptance_rate(
                scheduled_batch, sample_state, iteration_id=ex.iter_counter
            )
        if ex._is_kv_manager_v2:
            if not late:
                ex._update_v2_context_resources(scheduled_batch)
            self._update_resources(
                scheduled_batch,
                late,
                lambda: ex._update_v2_generation_resources(scheduled_batch),
            )
        requests = scheduled_batch.all_requests()
        if late:
            # Batch m's pad dummy retired in post_launch; its id may now name batch m+1's dummy.
            requests = [r for r in requests if not r.is_attention_dp_dummy]
        ex._send_kv_async(requests)
        ex._handle_nonfinite_logits(sample_state)
        ex._handle_capturable_guided_decoder_errors(scheduled_batch, rec.guided_batch_id)
        ex._merge_pending_transfer_responses()
        ex._handle_canceled_requests()
        finished_requests = ex._handle_responses()
        ex.disagg.reap_context_sends(0)
        ex.perf_manager.compute_batch_gpu_times(scheduled_batch.all_requests())
        attn_metadata = ex.model_engine.attn_metadata
        kv_cache_dtype_byte_size = ex.model_engine.kv_cache_dtype_byte_size
        self._update_resources(
            scheduled_batch,
            late,
            lambda: ex.resource_manager.update_resources(
                scheduled_batch,
                attn_metadata,
                kv_cache_dtype_byte_size,
                skip_kv_cache_manager=ex._is_kv_manager_v2,
            ),
        )
        return finished_requests

    def tail(self, rec: LateIteration, finished_requests: list) -> None:
        """The loop tail (runs whether or not the batch was queued)."""
        ex = self.ex
        ex.disagg.handle_timeouts_synced()
        ex._adp_clear_packed_sync_state()
        ex.disagg.check_transfer_timeouts(only_with_context_sends=True)
        if not ex.enable_attention_dp:
            ex._kv_connector_terminate_requests()
        ex._flush_pending_transfer_responses()
        if ex.enable_kv_cache_events:
            ex._add_kv_cache_events()
        if ex.enable_iter_perf_stats and rec.sample_state is not None:
            from .py_executor import BatchState  # py_executor imports this module

            iter_stats = ex._take_pending_new_active_requests(rec.iter_stats)
            ex._process_iter_stats(
                finished_requests,
                ex.active_requests,
                BatchState(
                    scheduled_requests=rec.scheduled_batch,
                    sample_state=rec.sample_state,
                    iter_stats=iter_stats,
                    iter_id=ex.iter_counter,
                    iter_start_time=rec.iter_start_time,
                    scheduled_batch_stats=rec.scheduled_batch_stats,
                    gpu_forward_start_event=rec.gpu_forward_start,
                    gpu_forward_end_event=rec.gpu_forward_end,
                    gpu_forward_events_from_perf_pool=rec.gpu_forward_events_from_perf_pool,
                ),
            )
        elif rec.gpu_forward_events_from_perf_pool:
            ex.perf_manager.release_forward_timing_events(
                rec.gpu_forward_start, rec.gpu_forward_end
            )
        if rec.sample_state is None:
            ex._process_close_out_iter_stats(rec.iter_stats, rec.iter_start_time)
        if not rec.can_queue:
            ex._maybe_emit_quiescent_stats(engine_idle=False)
        ex._flush_iter_stats_synced()
        if not rec.can_queue:
            ex.disagg.pace_idle()
        ex.iter_counter += 1

    def observe_step(self, rec: LateIteration, late: bool) -> None:
        """After back(rec) synced: the GPU step of rec for the trigger's predictor, and the GPU gap before it."""
        if rec.ev_end is None or rec.sample_state is None:
            return
        try:
            rec.ev_end.synchronize()
            ms = rec.ev_start.elapsed_time(rec.ev_end)
        except RuntimeError:
            return
        prev, self.prev = self.prev, (rec, late)
        if prev is not None:
            try:
                gap = prev[0].ev_end.elapsed_time(rec.ev_start) / 1e3
            except RuntimeError:
                gap = None
            if gap is not None and gap >= 0:
                if prev[1]:
                    self.stats.gap_late_s += gap
                    self.stats.n_gap_late += 1
                else:
                    self.stats.gap_stock_s += gap
                    self.stats.n_gap_stock += 1
        predicted = self.pred.step.get(bucket_of(rec.max_tokens))
        if predicted is not None:
            self.stats.err_s += abs(ms - predicted) / 1e3
            self.stats.n_err += 1
        self.pred.observe_step(rec.max_tokens, ms)

    def maybe_log(self) -> None:
        s = self.stats
        now = time.monotonic()
        if now - s.t_last < LOG_INTERVAL_S:
            return
        s.t_last = now
        n = max(1, s.late)
        steps = {
            (TOKEN_BUCKETS[b] if b < len(TOKEN_BUCKETS) else "inf"): round(v, 1)
            for b, v in self.pred.step.items()
        }
        logger.info(
            f"Context late scheduling rank={self.ex.dist.rank} iter={self.ex.iter_counter} late={s.late} "
            f"stock={s.stock} idle={s.idle} (total late={s.total_late} stock={s.total_stock}) "
            f"wait_ms={1e3 * s.wait_s / n:.1f} waited={s.waited} front_ms={1e3 * s.front_s / n:.1f} "
            f"front_after_gpu={s.front_after_gpu} step_err_ms={1e3 * s.err_s / max(1, s.n_err):.1f} "
            f"dummies_hidden={s.dummies_hidden} cancels_deferred={s.cancels_deferred} "
            f"retired_hidden={s.retired_hidden} "
            f"gap_ms_after_late={1e3 * s.gap_late_s / max(1, s.n_gap_late):.1f} "
            f"gap_ms_after_stock={1e3 * s.gap_stock_s / max(1, s.n_gap_stock):.1f} "
            f"(n {s.n_gap_late}/{s.n_gap_stock}) pred_front_ms={self.pred.front or 0:.1f} "
            f"pred_step_ms={steps}"
        )
        s.reset()

    # -- the loop -----------------------------------------------------------------------------------------------------

    def run(self, profile_step: Callable[[], None]) -> None:
        """_executor_loop with late scheduling (caller: PyExecutor._executor_loop_late_schedule, in its profiler
        scope)."""
        ex = self.ex
        ex._late_schedule_votes = None
        ex._late_schedule_armed = True
        logger.info(
            f"Context late scheduling armed on rank {ex.dist.rank}: the next iteration's front runs during the "
            f"forward, the responses before the next launch; margin={self.margin_ms}ms+{MARGIN_FRACTION:.2f} "
            f"attention_dp={int(ex.enable_attention_dp)}; ineligible iterations run in the non-overlap order"
        )
        pending = None
        iter_start_time = time.time()
        try:
            while True:
                ex.hang_detector.checkpoint()
                profile_step()
                if ex.enable_iter_perf_stats:
                    iter_start_time = time.time()
                if pending is None:
                    rec = self.front()
                    if rec is SHUTDOWN:
                        ex._flush_pending_transfer_responses()
                        ex._event_loop_completed = True
                        break
                    if rec is RETRY:
                        continue
                else:
                    rec, pending = pending, None
                    for n, v in zip(_COUNTERS, rec.counters):
                        setattr(ex, n, v)
                    ex._pending_num_new_active_requests += rec.new_active
                rec.iter_start_time = iter_start_time
                if not rec.can_queue:
                    self.stats.idle += 1
                    self.prev = None
                    self.tail(rec, [])
                    self.maybe_log()
                    continue
                late = self.late_ok(rec)
                self.launch(rec)
                if not late:
                    self.stats.stock += 1
                    self.stats.total_stock += 1
                    finished = self.back(rec, late=False)
                    self.observe_step(rec, False)
                    self.tail(rec, finished)
                    self.maybe_log()
                    continue
                self.stats.late += 1
                self.stats.total_late += 1
                self.post_launch(rec)
                self.trigger_wait(rec)
                nxt = self.front_ahead(rec.retired)
                if rec.ev_end.query():
                    self.stats.front_after_gpu += 1
                hidden = self.hide_pad_dummies()
                deferred = self.defer_cancels(nxt)
                self.stats.dummies_hidden += len(hidden)
                self.stats.cancels_deferred += len(deferred)
                try:
                    finished = self.back(rec, late=True)
                    self.observe_step(rec, True)
                    self.tail(rec, finished)
                finally:
                    if deferred:
                        ex.canceled_req_ids.extend(deferred)
                    if hidden:
                        ex.active_requests.extend(hidden)
                self.maybe_log()
                if nxt is SHUTDOWN:
                    # front(m+1) drained the KV connector's transfers before back(m) started batch m's saves.
                    ex._kv_connector_drain_shutdown()
                    ex._flush_pending_transfer_responses()
                    ex._event_loop_completed = True
                    break
                if nxt is not RETRY:
                    pending = nxt
        finally:
            ex._late_schedule_armed = False
