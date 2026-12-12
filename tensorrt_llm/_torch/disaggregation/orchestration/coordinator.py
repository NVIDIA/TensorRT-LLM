# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor-facing entry points for disaggregated KV transfer.

The executor loops call the disagg state machine only through a
``DisaggTransferCoordinator``. This module must not import ``PyExecutor`` or
hold a reference to it: services are injected, executor-owned behavior is
reached through the ``interfaces`` Protocols.
"""

import os
import time
import traceback
from contextlib import nullcontext
from itertools import chain
from typing import TYPE_CHECKING, Callable, ContextManager, Dict, List, Optional, Set, Tuple

from tensorrt_llm._torch.disaggregation import diagnostics as disagg_diagnostics
from tensorrt_llm._torch.disaggregation.base.transfer import get_unique_rid
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    is_disagg_inflight_cancel_enabled,
    is_gen_only_no_context_benchmark,
)
from tensorrt_llm._torch.disaggregation.progress import TRANSFER_PROGRESS, TransferProgress
from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.logger import logger

from .admission import DisaggTransferAdmissionController
from .cancellation import ReceiveCancellation
from .interfaces import ActiveRequestRegistry, ExecutorEffects

if TYPE_CHECKING:
    import torch

    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

_LEGACY_RETIRE_RETRY_INTERVAL = 2
"""Polls to wait between legacy cancel retries on an idle decode worker."""


# How long, in multiples of kv_transfer_timeout_ms, a context send may wait for
# its generation peer to ask for the data before its transfer clock starts
# counting regardless. The peer's request can queue behind a full generation
# batch for a while, but a peer that never asks must stay reclaimable.
_CTX_PEER_WAIT_TIMEOUT_MULTIPLIER = 3

# The fixed idle pacing's sleep.
_PACE_IDLE_SECONDS = 0.001

# Pacing on progress parks only while rings are rare. A wake by a ring costs about
# four fixed-pacing wakes (the ringing thread hands the GIL over, and the eventfd
# is read), and a park always follows one fixed sleep, so a park saves CPU only if
# the next ring is about 5 ms away or more. It parks while recent rings came at
# least _PARK_GAP_S apart on average (over about eight rings, each gap counted up
# to _GAP_CAP_S), or when none came in the last _QUIET_PARK_PACES paces.
_PARK_GAP_S = 0.006
_GAP_CAP_S = 0.024
_QUIET_PARK_PACES = 12

# pace_idle wakes this long after a transfer deadline: the timeout check flags
# a transfer only once its elapsed time exceeds the timeout.
_DEADLINE_SLACK_S = 0.001

# A started receive stays tracked until its request leaves these states.
_RECEIVE_STATES = (
    LlmRequestState.DISAGG_GENERATION_INIT,
    LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
)

_MODEL_IDLE_GEN_STATES = (
    *_RECEIVE_STATES,
    LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
    LlmRequestState.DISAGG_TRANS_ERROR,
)


def uses_async_gen_transfer() -> bool:
    """Whether generation KV transfers can remain in flight across iterations."""
    return (
        not is_gen_only_no_context_benchmark()
        and os.getenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP") != "1"
    )


def paces_on_transfer_progress(
    transceiver, dist, has_kv_connector: bool, group: bool = False, attention_dp: bool = False
) -> bool:
    """Whether pace_idle can wait for transfer progress instead of sleeping 1 ms.

    Every change the idle iteration polls for must then ring ``TRANSFER_PROGRESS``
    or have a deadline. The Python transceiver's threads ring it
    (``rings_transfer_progress``); the C++ transceiver's completions are found
    only by polling. A KV connector's loads and saves ring nothing. The world
    must have one rank: a ring wakes only its own rank, and every pass of a
    multi-rank world starts with collectives, so a woken rank would wait in them
    for ranks still pacing. With ``group``, the multi-rank form instead: the
    group pace (``pyexecutor/pace_group.py``) ends every rank's pace together.
    Its vote must reach every rank. With ``attention_dp`` every rank votes: on
    the loop head's TP allgather when the TP group is the whole world, else, with
    CP, on ``PyExecutor._can_queue``'s batch-size allgather over TP and CP. So TP
    and CP together must make the whole world (pipeline parallelism keeps the
    sleep).
    """
    return (
        transceiver is not None
        and transceiver.rings_transfer_progress is True
        and (dist.world_size > 1 if group else dist.world_size == 1)
        and not (group and attention_dp and dist.tp_size * dist.cp_size != dist.world_size)
        and uses_async_gen_transfer()
        and not has_kv_connector
        and TransferProgress.supported()
    )


def _seconds_until_first(deadlines: List[float], now: float) -> Optional[float]:
    """Seconds from ``now`` until just after the earliest deadline; None without one.

    The timeout checks flag strictly after a deadline, so the wait ends just after it.
    """
    if not deadlines:
        return None
    return max(min(deadlines) - now, 0.0) + _DEADLINE_SLACK_S


def transfer_window_bypass_eligible(transceiver, dist, is_kv_manager_v2: bool) -> bool:
    """Whether this runtime may skip the executor-level transfer window.

    ``max_tokens_in_buffer`` describes the C++ transceiver's physical buffer.
    The asynchronous Python transceiver does not consume it, and with KV cache
    manager V2 and PP1 its generation requests stay bounded by the scheduler's
    inline KV admission, so no second budget is applied. Other configurations
    keep the window.
    """
    return (
        transceiver is not None
        and transceiver.consumes_transfer_buffer is False
        and uses_async_gen_transfer()
        and dist.pp_size == 1
        and is_kv_manager_v2
    )


class DisaggTransferCoordinator:
    """Disagg transfer entry points used by every executor loop variant.

    Several methods perform rank-consensus collectives inside the transceiver
    or over ``dist``; every rank must call them the same number of times per
    iteration. The loops therefore call them unconditionally and rely on the
    coordinator (or ``NoopDisaggCoordinator``) to be a no-op when
    disaggregation is off.
    """

    # Class-level defaults, so a coordinator assembled without ``__init__``
    # keeps the blocking receive fence and the fixed idle pacing.
    _defer_unready_gen_receives = False
    _paces_on_progress = False
    _pause_hang_detector = nullcontext
    # Pacing on progress: the ring count this iteration's polls have seen, the
    # count the last pace saw, how many paces in a row saw no ring (a new
    # coordinator may park at once), and the average gap between rings.
    _progress_seen = 0
    _progress_counted = 0
    _progress_quiet_paces = _QUIET_PARK_PACES
    _progress_gap = 0.0
    _progress_decays = 0
    # The executor's token for the deadlines it registers with the doorbell, which is one per
    # process: its waits see only those (TRANSFER_PROGRESS.wake_by).
    _pacing_owner: object = None
    # Pacing as a group on a multi-rank world (set_pace_group): the group and
    # whether this rank leads it, this pass's verdict (take_pace_votes), the
    # paces so far, and, with attention DP, the ring count of the whole world
    # from the last vote.
    _pace_group = None
    _pace_leader = False
    _pace_verdict = False
    _pace_epoch = 0
    _pace_world_rings: Optional[int] = None
    # Whether this pass freed KV: a transfer's last claim (_end_transfer), a request's resources
    # (forget_request) or a deferred close (note_kv_released).
    _released_kv = False
    # Since take_gen_receive_counters: most deferred receives pending at once, and the wait (s).
    _max_deferred_gen_receives = 0
    _gen_receive_ready_wait_s = 0.0
    _transfer_outcomes: Optional[list[int]] = None

    def __init__(
        self,
        *,
        transceiver,
        transfer_manager,
        kv_cache_manager,
        dist,
        effects: ExecutorEffects,
        registry: ActiveRequestRegistry,
        enable_attention_dp: bool,
        draft_kv_cache_manager=None,
        admission_controller: Optional[DisaggTransferAdmissionController] = None,
        is_kv_manager_v2: bool = False,
        defer_unready_gen_receives: bool = False,
        enable_transfer_metrics: bool = False,
        paces_on_progress: bool = False,
        pause_hang_detector: Optional[Callable[[], ContextManager]] = None,
        pacing_owner: object = None,
    ) -> None:
        self._transfer_outcomes = [0, 0, 0] if enable_transfer_metrics else None
        self._settled_transfer_ids: set[int] = set()
        self._transceiver = transceiver
        self._transfers = transfer_manager
        self._kv_cache_manager = kv_cache_manager
        self._draft_kv_cache_manager = draft_kv_cache_manager
        self._dist = dist
        self._effects = effects
        self._registry = registry
        self._enable_attention_dp = enable_attention_dp
        # Transfer-window budget; None or a disabled controller means no window.
        self._admission_controller = admission_controller
        self._is_kv_manager_v2 = is_kv_manager_v2
        # Context sends that failed after leaving the transfer manager; applied
        # at the next rank-synchronized error pass.
        self._pending_ctx_transfer_failures: Set[int] = set()
        # Timed-out generation requests whose error response waits for the
        # ADP-safe consensus point.
        self._pending_timed_out_requests: List[LlmRequest] = []
        # Retire attempts whose legacy cancel could not yet prove page release;
        # retried only every second poll so an idle decode worker's re-poll
        # loop (pace_idle sleeps ~1 ms) does not hammer transceivers that
        # cannot cancel an already-started receive.
        self._legacy_retire_retry: Dict[int, int] = {}
        self._legacy_retire_poll_index = 0
        self._timed_out_ctx_cancelled_ids: Set[int] = set()
        self._timed_out_gen_cancelled_ids: Set[int] = set()
        # Sends whose claim the reaper already released while another owner,
        # such as a KV connector save, still holds the request in transfer.
        self._released_ctx_send_ids: Set[int] = set()
        # These sends may outlive their logical result. Their cancellation is
        # not a new request failure when the physical reaper later settles them.
        self._context_cancellation_drains: Set[int] = set()
        self._inflight_cancel_unsupported_logged = False
        # When a forward is still in flight at admission, as under the overlap
        # scheduler, an asynchronous receive whose admission readiness event
        # has not completed is published by a later poll instead of blocking
        # the executor thread on that event.
        self._defer_unready_gen_receives = defer_unready_gen_receives
        # Prepared generation requests awaiting publication, in admission
        # order, each with the readiness event its cache admission recorded.
        self._unpublished_gen_receives: Dict[
            int, Tuple[LlmRequest, Optional["torch.cuda.Event"]]
        ] = {}
        # The unpublished receives whose readiness event could not ring the doorbell (ring_after
        # failed): only polling, under the fixed pacing, publishes them.
        self._unrung_gen_receives: Set[int] = set()
        self._unrung_fence_logged = False
        # Intent contains no resources. Existing receive tables remain the sole
        # owners while an unpublished cancellation handoff must be retried.
        self._pending_gen_cancellation_intents: Dict[int, bool] = {}
        self._any_rank_requested_cancel = False
        self._peer_failed_gen_cancellations: Set[int] = set()
        self._retiring_gen_receives: Dict[int, LlmRequest] = {}
        self._gen_termination_requested: Set[int] = set()
        self._fleet_has_retiring_gen_receives = False
        # Prepared gen-init requests whose receive waits for start_deferred_gen_receives.
        self._deferred_gen_receives: List[LlmRequest] = []
        # Only a rank that polls its generation receives alone (a single rank, or attention DP with
        # one pipeline stage) may post the ready ones first: helix CP ranks poll in a CP collective.
        self._post_ready_gen_receives_first = is_kv_manager_v2 and (
            dist.world_size == 1
            or (enable_attention_dp and dist.pp_size == 1 and dist.cp_size == 1)
        )
        # Gen-init requests whose receive was started and not yet finished, by request id.
        self._started_gen_receives: dict[int, LlmRequest] = {}
        # Whether pace_idle waits for TRANSFER_PROGRESS (paces_on_transfer_progress),
        # which the executor turned on; otherwise it sleeps 1 ms.
        self._paces_on_progress = paces_on_progress and TRANSFER_PROGRESS.started
        # A wait for progress may outlast the executor's hang timeout, as a
        # blocking request fetch may; it pauses the hang detector the same way.
        if pause_hang_detector is not None:
            self._pause_hang_detector = pause_hang_detector
        self._pacing_owner = pacing_owner

    @property
    def transfer_outcomes(self) -> Optional[tuple[int, int, int]]:
        """Cumulative whole-request success/error/timeout counts on this rank."""
        counts = self._transfer_outcomes
        return (counts[0], counts[1], counts[2]) if counts is not None else None

    @staticmethod
    def _has_observed_transfer_timeout(request: LlmRequest) -> bool:
        return (
            getattr(request, "py_kv_transfer_timed_out", False) is True
            or getattr(request, "kv_cache_transfer_timed_out", False) is True
            or getattr(request, "py_kv_transfer_committed_cause", None) == "timeout"
        )

    @staticmethod
    def _retired_receive_failed(request: LlmRequest) -> bool:
        return (
            getattr(request, "py_kv_receive_cancel_outcome", None) is ReceiveCancellation.FAILED
            or getattr(request, "py_kv_receive_cancel_disposition", None)
            is ReceiveCancellation.FAILED
        )

    def _record_transfer_outcome(
        self, request: LlmRequest, outcome: str, *, backend_failure: bool = False
    ) -> None:
        """Count each transfer once across output candidates, chunks and repeated polls.

        An overall deadline breach wins over a later completion or cleanup error.
        User cancellation alone is not a transfer failure.
        """
        counts = self._transfer_outcomes
        if counts is None:
            return
        transfer_id = get_unique_rid(request)
        if transfer_id is None or transfer_id in self._settled_transfer_ids:
            return
        canceled_ids = getattr(self._registry, "canceled_request_ids", lambda: ())()
        rid = (
            request.parent_request_id
            if getattr(request, "is_child", False) is True
            else request.py_request_id
        )
        if self._has_observed_transfer_timeout(request):
            outcome = "timeout"
        elif (
            outcome == "error"
            and not backend_failure
            and getattr(request, "py_kv_receive_cancel_outcome", None) is ReceiveCancellation.FAILED
            and getattr(request, "py_kv_transfer_committed_cause", None) is None
        ):
            # A model failure can retire a never-admitted GEN on every rank.
            # Neither retirement nor the later error sweep proves a transfer failed.
            return
        elif rid in canceled_ids and outcome == "error" and not backend_failure:
            if self._retired_receive_failed(request):
                # This retired peer cancellation stays uncharged after the
                # executor consumes the client abort and delivers the error.
                self._settled_transfer_ids.add(transfer_id)
            return
        self._settled_transfer_ids.add(transfer_id)
        counts[("success", "error", "timeout").index(outcome)] += 1

    def set_pace_group(self, group) -> None:
        """Pace together with the other ranks through ``group``, or alone again with None.

        The executor installs the group once every rank has set it up. From
        then on each pass votes (pace_vote, take_pace_votes) and pace_idle
        parks every rank or none.
        """
        self._pace_group = group if TRANSFER_PROGRESS.started else None
        self._pace_leader = self._pace_group is not None and self._pace_group.leader
        if self._pace_group is not None:
            self._paces_on_progress = True

    @property
    def has_pace_group(self) -> bool:
        """Whether a pace group is installed (set_pace_group): idle passes pace as a group."""
        return self._pace_group is not None

    @property
    def _pace_rides_batch_gather(self) -> bool:
        """Whether every rank's pace vote rides ``PyExecutor._can_queue``'s batch-size allgather.

        With attention DP and CP, the loop head's TP allgather reaches only this
        rank's CP slice, while the batch-size allgather spans TP and CP. Every
        rank has the same layout, so every rank votes on the same allgather.
        """
        return self._enable_attention_dp and self._dist.cp_size > 1

    # -- loop head -----------------------------------------------------------

    def _start_loop_head(self) -> None:
        """The top of an executor pass, before its loop-head vote.

        Both loop heads start here: ``handle_errors_synced``, and the packed
        attention-DP exchange through ``local_error_vote``.
        """
        if self._paces_on_progress:
            # What rings from here on, this pass's polls may not have seen, so
            # pace_idle does not wait through it.
            self._progress_seen = TRANSFER_PROGRESS.rings()
        # Only this pass's vote may let the group park.
        self._pace_verdict = False
        self._released_kv = False

    @nvtx_range("handle_errors_synced")
    def handle_errors_synced(self) -> bool:
        """Rank-safe disagg cache error and poison handler.

        Called from the top of every executor iteration. Buffer poison is
        reduced over the full executor world because one poisoned PP/DP rank
        requires the whole distributed executor to stop. ADP TP ranks then
        vote on failed request IDs and fail matching local replicas together;
        otherwise the downstream ``tp_gather`` in ``_enqueue_responses``
        deadlocks or leaves peer replicas running.

        Returns:
            Whether ADP peers must flush buffered responses before an idle
            request fetch. The decision is uniform across the TP group,
            including ranks without a local failed request.
        """
        self._start_loop_head()
        pending_ids = self.take_pending_context_failures()
        pending_requests = (
            [req for req in self._registry.active_requests() if get_unique_rid(req) in pending_ids]
            if pending_ids
            else []
        )
        for request in pending_requests:
            request.state = LlmRequestState.DISAGG_TRANS_ERROR

        if self.inflight_cancel_active():
            local_poisoned = self._transceiver.has_poisoned_transfer_buffer()
            if self._dist.world_size != 1:
                any_poisoned = bool(self._dist.allreduce(int(local_poisoned), op=ReduceOp.MAX))
            else:
                any_poisoned = local_poisoned
            if any_poisoned:
                self._effects.fail_fatal(
                    "Disagg KV cache transfer buffer is poisoned; process restart is required"
                )
                return False

        if not (self._enable_attention_dp and self._dist.world_size != 1):
            if pending_requests:
                self._check_transfer_errors("context requests")
            return False

        local_error_requests = [
            req
            for req in self._registry.active_requests()
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
        ]
        local_vote = {
            "error_ids": [self._vote_id(req) for req in local_error_requests],
            "blocked_ids": [
                self._vote_id(req)
                for req in local_error_requests
                if self._is_error_cleanup_blocked(req)
            ],
        }
        if self._retiring_gen_receives:
            local_vote["retiring_gen_receives"] = True
        pace = self.loop_head_pace_vote()
        if pace is not None:
            local_vote["pace"] = pace
        all_votes = self._dist.tp_allgather(local_vote)
        self._fleet_has_retiring_gen_receives = any(
            vote.get("retiring_gen_receives", False) for vote in all_votes
        )
        self.take_loop_head_pace_votes([vote.get("pace") for vote in all_votes])
        voted_error_ids = {rid for vote in all_votes for rid in vote["error_ids"]}
        blocked_error_ids = {rid for vote in all_votes for rid in vote["blocked_ids"]}
        ready_error_ids = voted_error_ids - blocked_error_ids
        if not ready_error_ids:
            return False
        local_voted_error_requests = [
            req for req in self._registry.active_requests() if self._vote_id(req) in ready_error_ids
        ]
        logger.warning(
            f"Disagg KV cache transfer error: rank={self._dist.rank} "
            f"local_err_count={len(local_error_requests)}, "
            f"voted_err_count={len(voted_error_ids)}, "
            f"blocked_err_count={len(voted_error_ids & blocked_error_ids)}"
        )
        self._fail_transfer_requests("Disagg KV cache transfer error", local_voted_error_requests)
        return True

    @nvtx_range("prepare_context_schedulable")
    def prepare_context_schedulable(self, new_requests: List[LlmRequest]) -> None:
        """Let the transceiver gate generation-first context requests.

        Context-first requests need no peer handshake, but wait for agent
        recovery. Generation-first requests also wait until the peer is ready.
        """
        gen_first_ctx_requests = [
            req
            for req in new_requests
            if req.is_context_only_request
            and (
                req.py_disaggregated_params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
                or getattr(self._transceiver, "can_admit_ctx_requests", True) is False
            )
        ]
        # Always call prepare_context_requests, with new requests or without,
        # so the consensus inside it can promote requests whose peer info has
        # arrived on every rank.
        self._transceiver.prepare_context_requests(gen_first_ctx_requests)

    @nvtx_range("poll_gen_transfers")
    def poll_gen_transfers(self) -> None:
        """Poll receive-side transfers and their timeouts; rank-synchronized."""
        if getattr(self._transceiver, "can_admit_ctx_requests", True) is False:
            # Continue the existing send outcome exchange after the last failed
            # request retires, so recovery can reopen context admission while idle.
            self.reap_context_sends(0)
        if not uses_async_gen_transfer():
            if self._transceiver.reap_sync_receives():
                self._check_transfer_errors("generation requests")
            return
        self._progress_gen_cancellation_intents()
        if self._defer_unready_gen_receives:
            self._publish_ready_gen_receives()
        # Gen-transfer status performs cross-rank consensus internally. Enter
        # it symmetrically; ranks with no ready local future contribute an
        # empty ready set.
        self.reap_gen_receives(0)
        if self.inflight_cancel_active():
            self._cancel_timed_out_gen_transfers()
            self._check_gen_transfer_errors_consensus()
        else:
            self._retire_legacy_timed_out_gen_transfers()

    def _retire_legacy_timed_out_gen_transfers(self) -> None:
        """Progress expired receives without requiring a runnable model batch.

        A successful legacy cancel authorizes memory release; a refused or
        failed cancel must be retried with the request and its KV still held.
        Multi-rank ADP publishes failures at the existing loop-head error vote.
        """
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        if timeout_ms is None:
            return
        canceled_ids = set(self._registry.canceled_request_ids())
        retired = False
        poll_index = self._legacy_retire_poll_index
        self._legacy_retire_poll_index = poll_index + 1
        for request in list(self._registry.active_requests()):
            if not request.is_generation_only_request or self._vote_id(request) in canceled_ids:
                continue
            if request.state == LlmRequestState.DISAGG_TRANS_ERROR:
                continue
            group_failed = (
                getattr(request, "py_kv_receive_cancel_outcome", None) is ReceiveCancellation.FAILED
                and self.supports_group_receive_cancellation
            )
            if not group_failed and request.is_disagg_generation_transmission_in_progress:
                self._flag_transfer_timeout(request, "generation", timeout_ms)
            if (
                not group_failed
                and not request.py_kv_transfer_timed_out
                and request.py_request_id not in self._peer_failed_gen_cancellations
            ):
                continue
            request_id = request.py_request_id
            # A retired group outcome is already shared by every rank; do
            # not delay its error delivery with rank-local legacy retry pacing.
            if not group_failed and poll_index < self._legacy_retire_retry.get(request_id, 0):
                continue
            if self.request_cancellation(request, failed=True):
                # The cancel contract proves no transfer still owns these KV
                # pages. Clear the in-progress state before the error handler
                # checks ownership, so it can terminate instead of parking.
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
                self._legacy_retire_retry.pop(request_id, None)
                retired = True
            else:
                # Legacy transceivers refuse receives that already started;
                # retry later instead of on every idle poll.
                self._legacy_retire_retry[request_id] = poll_index + _LEGACY_RETIRE_RETRY_INTERVAL
        if retired:
            self._check_transfer_errors("generation requests")

    def _describe_transfer_timeout(self, request: LlmRequest) -> str:
        """Get optional native progress only when an existing deadline expires.

        Args:
            request: Request whose executor timeout is being reported.

        Returns:
            Owner and observation-time progress, without changing timeout policy.
        """
        owner = "deadline_owner=executor_request"
        describe = getattr(self._transceiver, "_describe_transfer_timeout", None)
        if not callable(describe):
            return f"{owner} progress_at_observation=unavailable(transceiver)"
        try:
            progress = describe(request)
        except Exception:  # noqa: BLE001 - reporting must not prevent timeout handling
            return f"{owner} progress_at_observation=unavailable(snapshot_failed)"
        return f"{owner} {progress}"

    def _flag_transfer_timeout(
        self,
        request: LlmRequest,
        kind: str,
        timeout_ms: int,
        *,
        current_time: float | None = None,
    ) -> None:
        """Report and flag an expired transfer without restarting its clock.

        Args:
            request: Request checked against its existing transfer start time.
            kind: Context or generation label used in the warning.
            timeout_ms: Existing executor transfer timeout budget.
            current_time: Shared sweep timestamp, or None to sample per request.
        """
        if request.py_kv_transfer_start_time is None:
            return
        if current_time is None:
            current_time = time.monotonic()
        elapsed_ms = (current_time - request.py_kv_transfer_start_time) * 1000
        if elapsed_ms > timeout_ms and not request.py_kv_transfer_timed_out:
            cancel_enabled = self.inflight_cancel_active()
            verb = "Requesting cancellation for" if cancel_enabled else "Observed timeout on"
            logger.warning(
                f"{verb} {kind} request {request.py_request_id} due to KV cache "
                f"transfer timeout: elapsed {elapsed_ms:.0f}ms > "
                f"kv_transfer_timeout_ms={timeout_ms}ms; "
                f"{self._describe_transfer_timeout(request)}"
            )
            if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                with disagg_diagnostics.suppress_diagnostic_errors():
                    disagg_diagnostics.emit_transfer_timeout(
                        "transfer_timeout_observed",
                        request,
                        side="ctx" if kind == "context" else "gen",
                        dist=self._dist,
                        elapsed_ms=elapsed_ms,
                        timeout_ms=timeout_ms,
                        cancellation_requested=cancel_enabled,
                    )
            request.py_kv_transfer_timed_out = True
            self._record_transfer_outcome(request, "timeout")
            if (
                request.is_generation_only_request
                and self.supports_group_receive_cancellation
                and self._transceiver.supports_idle_request_cancellation(request) is True
            ):
                # Preserve the recorded outcome before the next receive poll
                # can expose a late completion to first-token close-out.
                self._pending_gen_cancellation_intents[request.py_request_id] = True

    @nvtx_range("check_transfer_timeouts")
    def check_transfer_timeouts(self, only_with_context_sends: bool = False) -> None:
        """Flag transfers that exceeded ``kv_transfer_timeout_ms``.

        ``only_with_context_sends`` keeps the post-batch call sites gated on an
        in-flight context send, as they were before the extraction.
        """
        if only_with_context_sends and not self._transfers.has_any_inflight_requests():
            return
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        if timeout_ms is None:
            return

        # Context requests start their clock on the last chunk, which is also
        # when they enter the transfer manager, so this covers the whole
        # context side. Nothing is sent before every peer rank has asked for
        # the data, so a send still waiting for that is not flagged, and once
        # the peers have asked, the transfer is measured from that moment
        # rather than charged with their queueing delay.
        for req in self._transfers.requests_in_transfer().values():
            if getattr(req, "is_context_only_request", True) is False:
                # A KV connector save can keep any request here after its
                # disaggregated transfer ended; only a context send has a
                # transfer deadline.
                continue
            now = time.monotonic()
            if self._context_send_awaits_peer(req, now, timeout_ms):
                continue
            peer_ready_time = self._transceiver.context_transfer_peer_ready_time(req)
            if (
                peer_ready_time is not None
                and req.py_kv_transfer_start_time is not None
                and peer_ready_time > req.py_kv_transfer_start_time
            ):
                req.py_kv_transfer_start_time = peer_ready_time
            self._flag_transfer_timeout(req, "context", timeout_ms, current_time=now)
        for req in self._registry.active_requests():
            if req.is_disagg_generation_transmission_in_progress:
                self._flag_transfer_timeout(req, "generation", timeout_ms)

    def _context_send_awaits_peer(self, req: LlmRequest, now: float, timeout_ms: int) -> bool:
        """Whether a context send is still exempt from its transfer timeout.

        The send is posted when the context finishes, but nothing is sent
        until every generation peer rank asks, and under load that request can
        sit in the generation queue for longer than the transfer timeout.
        Expiring then gives up on transfers that never got to run, and the peer
        later finds no data. A peer that never asks must still be reclaimed,
        since this deadline is the only thing that ends such a send, so the
        wait is capped at ``_CTX_PEER_WAIT_TIMEOUT_MULTIPLIER`` times the
        timeout, counted from the send.
        """
        if req.py_kv_transfer_start_time is None:
            return False
        waited_ms = (now - req.py_kv_transfer_start_time) * 1000
        if waited_ms > timeout_ms * _CTX_PEER_WAIT_TIMEOUT_MULTIPLIER:
            return False
        return self._transceiver.context_transfer_is_waiting_for_peer(req)

    # -- scheduling ----------------------------------------------------------

    def admit(self, fitting_gen_init: List[LlmRequest]) -> Tuple[List[LlmRequest], bool]:
        """Select the gen-init requests that may start receiving this iteration.

        Returns ``(admitted, blocked_by_active_transfers)``.
        """
        # gen_only_no_context has no CTX worker and does not transfer data.
        # Real synchronous gen_only transfers still honor the budget to bound
        # the number of blocking transfers started in one executor iteration.
        if is_gen_only_no_context_benchmark():
            return fitting_gen_init, False

        if getattr(self._transceiver, "can_admit_gen_requests", True) is False:
            self.revert_deferred_gen_init(fitting_gen_init, [], reason="agent_recovery")
            return [], True

        if not (self._transfer_window_is_active() and fitting_gen_init):
            return fitting_gen_init, False

        controller = self._admission_controller
        admission_result = controller.select(self._registry.active_requests(), fitting_gen_init)
        if admission_result.deferred_request_count > 0:
            logger.debug(
                "Disagg transfer admission deferred "
                f"{admission_result.deferred_request_count} requests; "
                f"active transfer blocks={admission_result.active_transfer_blocks}, "
                f"admitted transfer blocks={admission_result.admitted_transfer_blocks}, "
                f"budget={controller.max_transfer_blocks}"
            )

        self.revert_deferred_gen_init(
            fitting_gen_init, admission_result.admitted_requests, reason="transfer_window"
        )

        return (
            admission_result.admitted_requests,
            admission_result.is_blocked_by_active_transfers(),
        )

    def revert_deferred_gen_init(
        self,
        candidates: List[LlmRequest],
        admitted: List[LlmRequest],
        reason: str = "pp_reconciliation",
    ) -> None:
        """Release KV allocated for candidates that were not admitted.

        Scheduler V2 allocates KV while evaluating generation-init requests.
        This reconciliation is required both after transfer-window admission
        and when PP or CP ranks reconcile their local candidates.
        """
        if not (self._is_kv_manager_v2 and candidates):
            return

        admitted_request_ids = {request.py_request_id for request in admitted}
        deferred_requests = [
            request for request in candidates if request.py_request_id not in admitted_request_ids
        ]
        if deferred_requests:
            self._effects.revert_ctx_alloc(deferred_requests)
            if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                with disagg_diagnostics.suppress_diagnostic_errors():
                    for request in deferred_requests:
                        disagg_diagnostics.emit_kv_rollback(request, dist=self._dist, reason=reason)

    def _align_gen_requests(self, requests: List[LlmRequest]) -> List[LlmRequest]:
        """Intersect request IDs over the ranks sharing a generation batch."""
        if not self._enable_attention_dp and self._dist.tp_size > 1:
            gather = (
                self._dist.tp_cp_allgather if self._dist.cp_size > 1 else self._dist.tp_allgather
            )
        elif self._dist.cp_size > 1:
            gather = self._dist.cp_allgather
        else:
            return requests
        local_ids = [request.py_request_id for request in requests]
        common_ids = set(local_ids)
        for peer_ids in gather(local_ids, small_payload=True):
            common_ids.intersection_update(peer_ids)
        return [request for request in requests if request.py_request_id in common_ids]

    @nvtx_range("align_gen_admission_across_cp")
    def align_gen_admission_across_cp(self, admitted: List[LlmRequest]) -> List[LlmRequest]:
        """Align GEN admission over CP and, without attention DP, TP as well.

        Every scheduling rank must enter, including ranks admitting nothing:
        receive_gen_init enters transfer-status consensus only with admissions.
        Cancellation or unequal KV capacity can leave local candidates different.
        Deferred V2 candidates return their speculative KV allocation.
        """
        aligned = self._align_gen_requests(admitted)
        reason = (
            "tp_reconciliation"
            if not self._enable_attention_dp and self._dist.tp_size > 1
            else "cp_reconciliation"
        )
        self.revert_deferred_gen_init(admitted, aligned, reason=reason)
        return aligned

    @property
    def requires_gen_cancellation_consensus(self) -> bool:
        """Whether legacy async GEN cancellation must retire a replicated batch together.

        A ``None`` dist covers executors assembled without one (unit-test
        shells); they never run a replicated batch, so no consensus is required.
        """
        return (
            not self._enable_attention_dp
            and self._dist is not None
            and self._dist.pp_size == 1
            and self._dist.world_size > 1
            and self._transceiver.consumes_transfer_buffer is False
            and uses_async_gen_transfer()
            and self._transceiver.supports_idle_request_cancellation() is not True
        )

    def align_gen_cancellation(
        self, ready: List[LlmRequest], active: List[LlmRequest], cancel_ids: List[int]
    ) -> Tuple[List[LlmRequest], Set[int], Set[int]]:
        """Keep GEN cancellations only after every batch rank can retire them.

        Call at a shared cancellation boundary, even when this rank has no
        locally ready request. Physical cancellation may finish before peers;
        retaining the request and cancel ID keeps idle retries reachable.
        """
        if not self.requires_gen_cancellation_consensus:
            return ready, cancel_ids, set()
        gen_active = {
            request.py_request_id: (
                request.parent_request_id if request.is_child else request.py_request_id
            )
            for request in active
            if request.is_generation_only_request and not request.is_finished
        }
        # A request can have left the executor's active list while a receive
        # still owns its destination. Absence from that list alone does not
        # prove that the peer can release the replicated request.
        owned = list(getattr(self._transceiver, "_recv_reqs", {}).values())
        owned.extend(request for request, _ in self._unpublished_gen_receives.values())
        owned.extend(self._retiring_gen_receives.values())
        for request in owned:
            gen_active[request.py_request_id] = (
                request.parent_request_id if request.is_child else request.py_request_id
            )
        gen_ready = {
            request.py_request_id for request in ready if request.is_generation_only_request
        }
        active_clients = [
            request.parent_request_id if request.is_child else request.py_request_id
            for request in active
            if not request.is_finished
        ]
        # Each rank's observed transfer cause for its ready receives: a timeout
        # its executor or session observed, or a session-committed failure. A
        # peer shard can time out or fail while this one completes.
        causes: dict[int, tuple[bool, bool]] = {}
        for request in ready if self._transfer_outcomes is not None else ():
            if not request.is_generation_only_request:
                continue
            timed_out = self._has_observed_transfer_timeout(request)
            failed = getattr(request, "py_kv_transfer_committed_cause", None) == "error"
            if not (timed_out or failed):
                continue
            client = request.parent_request_id if request.is_child else request.py_request_id
            seen_timed_out, seen_failed = causes.get(client, (False, False))
            causes[client] = (seen_timed_out or timed_out, seen_failed or failed)
        payload = (list(cancel_ids), gen_active, list(gen_ready), active_clients, causes)
        gather = self._dist.tp_cp_allgather if self._dist.cp_size > 1 else self._dist.tp_allgather
        group_cancel = self.supports_group_receive_cancellation
        peer_retiring = False
        if group_cancel:
            # A fatal failure can retain a replica without any client abort.
            # Tell every rank to poll, without manufacturing a cancellation ID.
            votes = gather(
                (payload, self._transceiver.has_pending_gen_cancellation_vote()), small_payload=True
            )
            peers = [vote for vote, _ in votes]
            peer_retiring = any(retiring for _, retiring in votes)
        else:
            peers = gather(payload, small_payload=True)
        all_cancel_ids = set().union(*(set(peer[0]) for peer in peers))
        self._any_rank_requested_cancel = bool(all_cancel_ids)
        requests = {
            rid: client for _, active_ids, _, _, _ in peers for rid, client in active_ids.items()
        }
        if group_cancel and (peer_retiring or not all_cancel_ids.isdisjoint(requests.values())):
            # One rank may see the abort first. All peers must re-enter the
            # receive vote, even if they previously agreed to skip idle polls.
            self._transceiver.wake_gen_cancellation_poll()
        all_active_clients = set(requests.values()) | set().union(*(set(peer[3]) for peer in peers))
        complete = {
            client
            for client in all_cancel_ids
            if any(owner == client for owner in requests.values())
            and all(
                rid in set(peer_ready)
                for _, peer_active, peer_ready, _, _ in peers
                for rid, owner in peer_active.items()
                if owner == client
            )
        }
        complete.update(all_cancel_ids - all_active_clients)
        aligned = [
            request
            for request in ready
            if not request.is_generation_only_request
            or (request.parent_request_id if request.is_child else request.py_request_id)
            in complete
        ]
        # Count the group's agreed cause once on every rank, so the counts match
        # those of a receive poll whichever runs first. A timeout wins over a
        # failure; cancellation alone counts nothing.
        for request in aligned:
            if not request.is_generation_only_request:
                continue
            client = request.parent_request_id if request.is_child else request.py_request_id
            peer_causes = [peer[4][client] for peer in peers if client in peer[4]]
            if any(timed_out for timed_out, _ in peer_causes):
                self._record_transfer_outcome(request, "timeout")
            elif any(failed for _, failed in peer_causes):
                self._record_transfer_outcome(request, "error", backend_failure=True)
        propagated = set(cancel_ids) | (all_cancel_ids & set(requests.values()))
        return aligned, propagated, complete

    @property
    def needs_post_poll_gen_cancellation(self) -> bool:
        """Decide whether the executor must apply outcomes after the receive poll.

        Returns:
            True for group-capable receives with no replicated vote, or when
            this iteration's first vote saw a cancel ID on any participant.
        """
        return self.supports_group_receive_cancellation and (
            not self.requires_gen_cancellation_consensus or self._any_rank_requested_cancel
        )

    def _transfer_window_is_active(self) -> bool:
        """Whether the executor-level transfer window bounds admission."""
        controller = self._admission_controller
        return (
            controller is not None
            and controller.enabled()
            and (
                controller.budget_is_explicit
                or not transfer_window_bypass_eligible(
                    self._transceiver, self._dist, self._is_kv_manager_v2
                )
            )
        )

    @nvtx_range("receive_gen_init")
    def receive_gen_init(self, admitted: List[LlmRequest], defer: bool = False) -> None:
        """Prepare executor resources for the admitted gen-init requests, then
        start their KV receive in the configured transfer mode.

        ``defer`` says a forward step is in flight: asynchronous receives that
        wait for KV admission work queued behind it are then posted by
        ``start_deferred_gen_receives``. Their resources are prepared before that
        work finishes, so the executor does not defer with a KV connector.
        """
        if not admitted:
            return
        if defer and self._is_kv_manager_v2 and uses_async_gen_transfer():
            self._effects.prepare_gen_resources(admitted)
            self._emit_admission_diagnostics(admitted)
            self._deferred_gen_receives.extend(admitted)
            self._max_deferred_gen_receives = max(
                self._max_deferred_gen_receives, len(self._deferred_gen_receives)
            )
            return
        defer_unready = self._defer_unready_gen_receives and uses_async_gen_transfer()
        # Take the admission readiness events first, so preparing resources
        # does not block this thread on them; publication polls them instead.
        fences = self._take_receive_fences(admitted) if defer_unready else {}
        if self._paces_on_progress:
            # The poll that publishes a receive, or retires a cancelled one,
            # follows its fence; wake pace_idle when the fence completes.
            for request_id, fence in fences.items():
                try:
                    TRANSFER_PROGRESS.ring_after(fence, self._pacing_owner)
                except Exception as error:
                    # Whatever kept the fence from ringing (no thread left to start its helper),
                    # its receive is published by a poll, which the fixed pacing keeps running.
                    self._unrung_gen_receives.add(request_id)
                    if not self._unrung_fence_logged:
                        self._unrung_fence_logged = True
                        logger.warning(
                            f"KV receive admission: a readiness fence cannot ring the idle "
                            f"pacing ({type(error).__name__}: {error}); its receive is polled "
                            f"on the fixed 1 ms sleep until it is published"
                        )
        if not defer_unready:
            self._wait_gen_receive_ready(admitted)
        self._effects.prepare_gen_resources(admitted)
        self._emit_admission_diagnostics(admitted)
        self._started_gen_receives.update((req.py_request_id, req) for req in admitted)

        # gen_only_no_context has no CTX worker, so mark each request as
        # transmission-complete immediately.
        if is_gen_only_no_context_benchmark():
            for req in admitted:
                req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
            return

        if not uses_async_gen_transfer():
            # Resources have already been prepared for every request in this
            # batch. Drain all synchronous receives even after one fails so no
            # prepared request is left in DISAGG_GENERATION_INIT.
            for req in admitted:
                self._transceiver.request_and_receive_sync(req)
            self._align_sync_receive_failures_across_cp(admitted)
            for req in admitted:
                if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE:
                    self._record_transfer_outcome(req, "success")
                elif req.state == LlmRequestState.DISAGG_TRANS_ERROR:
                    self._record_transfer_outcome(req, "error")
            self._check_transfer_errors("generation requests")
            return

        if not defer_unready:
            self._start_gen_receives(admitted)
            return
        for req in admitted:
            self._unpublished_gen_receives[req.py_request_id] = (
                req,
                fences.get(req.py_request_id),
            )
        # Admission is rank-uniform: report before any rank starts one.
        self._report_deferred_gen_receives()
        self._publish_ready_gen_receives()
        # A request still waiting leaves DISAGG_GENERATION_INIT as well, so
        # every admitted request ends in the same state on every rank and
        # the scheduler does not admit it again.
        for req in admitted:
            if req.py_request_id in self._unpublished_gen_receives:
                req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        self.reap_gen_receives(0)

    def _emit_admission_diagnostics(self, admitted: List[LlmRequest]) -> None:
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED and self._is_kv_manager_v2:
            # Selection and resource preparation are committed; receive
            # publication may still wait for destination readiness.
            for req in admitted:
                disagg_diagnostics.emit_kv_admission_result(
                    req, self._kv_cache_manager, admitted=True, dist=self._dist
                )

    @nvtx_range("start_deferred_gen_receives")
    def start_deferred_gen_receives(self, wait_all: bool = True) -> None:
        """Post the receives deferred by ``receive_gen_init(defer=True)``.

        Must run with ``wait_all`` before the next scheduling pass, which would
        otherwise admit the prepared requests again. Without it a rank that polls
        its receives alone posts only the requests whose admission work is done.
        """
        if not self._deferred_gen_receives:
            return
        deferred, self._deferred_gen_receives = self._deferred_gen_receives, []
        # A request failed since its preparation no longer owns its pages; the
        # status poll still runs, as it would have for the whole batch.
        admitted = [req for req in deferred if req.state == LlmRequestState.DISAGG_GENERATION_INIT]
        if not wait_all and self._post_ready_gen_receives_first:
            ready = [
                req for req in admitted if self._kv_cache_manager.disagg_receive_ready_done(req)
            ]
            if len(ready) != len(admitted):
                ready_ids = {id(req) for req in ready}
                self._deferred_gen_receives = [req for req in admitted if id(req) not in ready_ids]
                if not ready:
                    return
                admitted = ready
        self._wait_gen_receive_ready(admitted)
        self._started_gen_receives.update((req.py_request_id, req) for req in admitted)
        self._start_gen_receives(admitted)

    def _wait_gen_receive_ready(self, requests: List[LlmRequest]) -> None:
        # A remote write does not follow stream order, so it waits for the pages' admission work.
        if self._is_kv_manager_v2:
            start = time.perf_counter()
            self._kv_cache_manager.wait_disagg_receive_ready(requests)
            self._gen_receive_ready_wait_s += time.perf_counter() - start

    def take_gen_receive_counters(self) -> Tuple[int, float]:
        """Return and reset the most deferred receives pending at once and the wait in ms."""
        counters = (self._max_deferred_gen_receives, self._gen_receive_ready_wait_s * 1e3)
        self._max_deferred_gen_receives = len(getattr(self, "_deferred_gen_receives", ()))
        self._gen_receive_ready_wait_s = 0.0
        return counters

    def _start_gen_receives(self, admitted: List[LlmRequest]) -> None:
        for req in admitted:
            self._transceiver.request_and_receive_async(req)
        self._stamp_gen_transfer_start(admitted)
        self.reap_gen_receives(0)

    def _align_sync_receive_failures_across_cp(self, admitted: List[LlmRequest]) -> None:
        """Fail on this CP rank every request whose blocking receive failed on any CP rank.

        This is a CP collective. A blocking receive settles each request on its
        own rank, with no cross-rank consensus like the one ``reap_gen_receives``
        runs on the asynchronous path. If one CP rank fails a request and its
        peer receives it, the peer decodes it alone and the helix all-to-all sees
        different batches. TP ranks are not aligned here: without attention DP a
        request can still fail on one TP rank and survive on another, as it can
        without CP.

        Every CP rank reaches the gather with the same ``admitted`` requests: the
        pp=1 loops align them with ``align_gen_admission_across_cp``, and the PP
        loop broadcasts CP rank 0's schedule to its peers. The exception is the PP
        loop under attention DP with tp_size > 1, where each first-stage rank
        schedules on its own (``PyExecutor._pp_schedule_and_propagate``), so the
        gather is skipped there. KvCacheTransceiverV2 and KVCacheManagerV2 reject
        that layout under helix. The C++ transceiver with KV cache manager V1
        accepts it, so there a sync failure can still split the CP ranks.
        """
        if self._dist.cp_size == 1 or (
            self._enable_attention_dp and self._dist.tp_size > 1 and self._dist.pp_size > 1
        ):
            return
        local_failed_ids = [
            req.py_request_id for req in admitted if req.state == LlmRequestState.DISAGG_TRANS_ERROR
        ]
        local_timeouts = [
            req.py_request_id
            for req in admitted
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
            and (
                getattr(req, "py_kv_transfer_timed_out", False) is True
                or getattr(req, "kv_cache_transfer_timed_out", False) is True
            )
        ]
        outcomes = self._dist.cp_allgather((local_failed_ids, local_timeouts), small_payload=True)
        failed_ids = {rid for peer_failed, _ in outcomes for rid in peer_failed}
        timed_out_ids = {rid for _, peer_timed_out in outcomes for rid in peer_timed_out}
        for req in admitted:
            if req.py_request_id in timed_out_ids:
                req.py_kv_transfer_timed_out = True
        failed_on_a_peer_only = [
            req
            for req in admitted
            if req.py_request_id in failed_ids and req.state != LlmRequestState.DISAGG_TRANS_ERROR
        ]
        if failed_on_a_peer_only:
            logger.warning(
                "Failing generation requests whose KV receive failed on a peer CP rank: "
                f"{[req.py_request_id for req in failed_on_a_peer_only]}"
            )
        for req in failed_on_a_peer_only:
            req.state = LlmRequestState.DISAGG_TRANS_ERROR

    def _take_receive_fences(
        self, requests: List[LlmRequest]
    ) -> Dict[int, Optional["torch.cuda.Event"]]:
        """Take each request's admission readiness event from the cache manager."""
        take = getattr(self._kv_cache_manager, "take_disagg_receive_ready", None)
        if take is None:
            return {}
        return {req.py_request_id: take(req) for req in requests}

    def _publish_ready_gen_receives(self) -> None:
        """Start the asynchronous receive of each waiting request whose
        admission readiness event has completed.

        RDMA cannot observe stream ordering, so a destination is published
        only after the event its admission recorded. The event is polled,
        never waited on, so the next forward's host work stays overlapped with
        the GPU; and it is never re-recorded, since a newer event would also
        cover every later forward.
        """
        published = []
        for request_id, (req, ready) in list(self._unpublished_gen_receives.items()):
            if request_id in self._pending_gen_cancellation_intents:
                continue
            if req.state not in (
                LlmRequestState.DISAGG_GENERATION_INIT,
                LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            ):
                # Failed or finished before publication; nothing to start.
                del self._unpublished_gen_receives[request_id]
                continue
            if ready is not None and not ready.query():
                continue
            del self._unpublished_gen_receives[request_id]
            self._transceiver.request_and_receive_async(req)
            published.append(req)
        self._stamp_gen_transfer_start(published)
        self._report_deferred_gen_receives()

    def _report_deferred_gen_receives(self) -> None:
        """Tell the transceiver how many admitted receives wait for publication.

        Every rank admits the same receives, but each publishes them as its own
        readiness events complete. The transceiver's idle-poll skip must see a
        waiting receive from admission on: if a peer starts it first, the peer
        resumes the status collectives while this rank would still skip them.
        """
        self._transceiver.set_gen_deferred_receives(len(self._unpublished_gen_receives))

    def _stamp_gen_transfer_start(self, requests: List[LlmRequest]) -> None:
        """Start the transfer-timeout clock of each receive now in flight."""
        if self._transceiver.kv_transfer_timeout_ms is None:
            return
        for req in requests:
            if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
                timeout_start = time.monotonic()
                req.py_kv_transfer_start_time = timeout_start
                if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                    with disagg_diagnostics.suppress_diagnostic_errors():
                        disagg_diagnostics.emit_transfer_timeout(
                            "transfer_timeout_started",
                            req,
                            side="gen",
                            dist=self._dist,
                            timeout_ms=self._transceiver.kv_transfer_timeout_ms,
                        )

    def poll_progress_when_idle(self, batch_is_empty: bool = False) -> None:
        """Reap completed context KV transfers so their blocks can be freed.

        ``batch_is_empty`` says the scheduled batch has no request to forward,
        so no post-forward reap runs this iteration.

        With synchronous transfers, a single-rank worker polls only while a
        send is in flight. A multi-rank worker polls only when its batch is
        empty: the status collective's peers share that schedule, and the
        sync receives started before this call are aligned across them and
        finish before it, so every peer enters the collective in the same
        iteration. Retained send sessions (a drained cancelled send waiting
        for the group vote) then retire with no forward step.
        """
        uses_synchronous_gen_transfer = (
            not uses_async_gen_transfer() and not is_gen_only_no_context_benchmark()
        )
        if uses_synchronous_gen_transfer:
            if self._dist.world_size == 1:
                should_poll = (
                    self._transfers.has_any_inflight_requests()
                    # A cancelled partial send is retired only by this reap.
                    or getattr(self._transceiver, "has_open_send_sessions", lambda: False)()
                )
            else:
                should_poll = batch_is_empty
            if not should_poll:
                return

        self.reap_context_sends(0)

    # -- batch execution -----------------------------------------------------

    def completed_gen_receives(self, scheduled_batch: "ScheduledRequests") -> List[LlmRequest]:
        """Generation requests in the batch whose KV receive has completed, in batch order.

        Read-only: the executor prepares batch-level resources for these
        requests while they are still transmission-complete, then calls
        ``try_finish_gen_receive`` for each of them. Only requests with a
        started receive are visited, not the whole batch.
        """
        started = self._started_gen_receives
        completed = set()
        for request_id, req in list(started.items()):
            if req.is_disagg_generation_transmission_complete:
                completed.add(request_id)
            elif req.state not in _RECEIVE_STATES:
                del started[request_id]
        if not completed:
            return []
        return [
            req for req in scheduled_batch.generation_requests if req.py_request_id in completed
        ]

    def try_finish_gen_receive(self, request: LlmRequest) -> bool:
        """Close out a completed KV receive and hand the request to generation.

        Returns False, touching nothing, when the request is no longer
        transmission-complete (batch-level preparation may have failed and
        terminated it). Errors from the transfer side propagate.
        """
        if not request.is_disagg_generation_transmission_complete:
            return False
        if not is_gen_only_no_context_benchmark():
            self._record_transfer_outcome(request, "success")
        self._started_gen_receives.pop(request.py_request_id, None)
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        # commit_blocks_for_reuse requires the position to be at the prompt end.
        request.context_current_position = request.prompt_len
        self._transceiver.commit_blocks_for_reuse(request)
        request.py_kv_transfer_start_time = None
        request.py_kv_transfer_timed_out = False
        return True

    def send_completed_context(self, requests: List[LlmRequest]) -> None:
        """Start async KV sends for finished context-only requests."""
        # Do not send more chunks after an in-flight cancellation.
        cancel_pending_ids = set(self._registry.canceled_request_ids())
        bridge_enabled = getattr(self._transceiver, "_fp4_mla_bridge_enabled", False) is True
        for req in requests:
            if not req.is_context_only_request or req.is_finished_due_to_cancellation:
                continue
            request_id = req.parent_request_id if req.is_child else req.py_request_id
            if request_id in cancel_pending_ids:
                continue
            if self._transceiver.has_retired_send_session(req):
                # The peer registration went away with the session, so no
                # further slice can land.
                continue
            if req.is_context_finished or req.is_finished_due_to_length:
                # Forward is done: release the IndexMapper slot on every KV
                # manager that has one so new requests can reuse it. KV blocks
                # stay allocated for the transfer.
                for manager in (self._kv_cache_manager, self._draft_kv_cache_manager):
                    if hasattr(manager, "release_index_slot"):
                        manager.release_index_slot(req.py_request_id)
                # start_transfer commits the request's blocks to the reuse tree
                # and pins them; it must run before respond_and_send_async
                # sends the final slice and (for the Python transceiver) moves
                # the request toward completion.
                try:
                    self._transfers.start_transfer(req)
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            disagg_diagnostics.emit_request_event(
                                "ctx_send_ready",
                                req,
                                side="ctx",
                                dist=self._dist,
                                prompt_tokens=req.prompt_len,
                                state=req.state.name,
                                source_kv_request_owned=True,
                                source_kv_reuse_pinned=self._transfers.should_store_blocks,
                                timeout_expected=self._transceiver.kv_transfer_timeout_ms
                                is not None,
                            )
                    self._transceiver.respond_and_send_async(req)
                except (IndexError, KeyError, RuntimeError, ValueError) as e:
                    # Fail the request, not the executor loop of this rank. Do
                    # not report it from here: under attention-DP only the
                    # owning rank reaches this branch and the response path
                    # gathers. Mark the error and let the rank-synchronized
                    # error path (handle_errors_synced) report it.
                    logger.error(
                        f"KV cache send failed for context request "
                        f"{req.py_request_id}: {e!r}; failing the request"
                    )
                    req.state = LlmRequestState.DISAGG_TRANS_ERROR
                    if req.py_request_id in self._transfers.requests_in_transfer():
                        # Undo start_transfer(): untrack and unpin.
                        self._end_transfer(req)
                    continue
                # Bridge validation can reject before a transfer session exists.
                # Release the claim right away: there is no physical accessor
                # whose retirement the reap could poll.
                if (
                    bridge_enabled
                    and req.state == LlmRequestState.DISAGG_TRANS_ERROR
                    and not self._transceiver.has_inflight_transfer(req)
                ):
                    self.release_transfer(req)
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            disagg_diagnostics.emit_request_event(
                                "ctx_transfer_settled",
                                req,
                                side="ctx",
                                dist=self._dist,
                                instance=getattr(self._transceiver, "_instance_name", None),
                                outcome="failed",
                                resources_drained=True,
                                dp_rank=getattr(self._dist, "dp_rank", None),
                            )
                    continue
                if self._transceiver.kv_transfer_timeout_ms is not None:
                    timeout_start = time.monotonic()
                    req.py_kv_transfer_start_time = timeout_start
                    if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                        with disagg_diagnostics.suppress_diagnostic_errors():
                            disagg_diagnostics.emit_transfer_timeout(
                                "transfer_timeout_started",
                                req,
                                side="ctx",
                                dist=self._dist,
                                timeout_ms=self._transceiver.kv_transfer_timeout_ms,
                            )
            elif (
                self._transceiver.pipeline_transfer_enabled
                and req.state != LlmRequestState.GENERATION_COMPLETE
            ):
                # Intermediate chunk of a pipelined transfer. GENERATION_COMPLETE
                # means an error path already failed and freed this request, so
                # its chunk bounds are unset.
                self._transceiver.respond_and_send_async(req)

    @nvtx_range("reap_context_sends")
    def reap_context_sends(self, at_least: int = 0) -> None:
        """Poll send-side transfers and release settled requests."""
        ctx_status = self._transceiver.check_context_transfer_status(at_least)
        failed_req_ids = set(ctx_status.error_request_ids)
        succeeded_ids = set(ctx_status.completed_request_ids)
        cancelled_ids = set(getattr(ctx_status, "cancelled_request_ids", ()))
        backend_failed_ids = set(getattr(ctx_status, "backend_failed_request_ids", ()))
        completed_req_ids = succeeded_ids | failed_req_ids | cancelled_ids
        failed_req_ids -= self._context_cancellation_drains

        requests_in_transfer = self._transfers.requests_in_transfer()
        untracked_cancelled = cancelled_ids - requests_in_transfer.keys()
        if self._transfer_outcomes is not None and untracked_cancelled:
            # A send cancelled before the transfer manager holds its request,
            # for example by the generation peer, may never reach a local
            # cancellation boundary. Count its agreed cause while it is known.
            for request in self._registry.active_requests():
                if get_unique_rid(request) in untracked_cancelled:
                    self.record_cancelled_transfer_outcome(request)
        for request_id in completed_req_ids:
            if request_id not in requests_in_transfer:
                if request_id in failed_req_ids and request_id not in cancelled_ids:
                    self._pending_ctx_transfer_failures.add(request_id)
                elif request_id not in cancelled_ids:
                    logger.warning(f"Request {request_id} not found in transfer manager")
                continue
            request = requests_in_transfer[request_id]
            if self._has_observed_transfer_timeout(request):
                self._record_transfer_outcome(request, "timeout")
            elif request_id in backend_failed_ids:
                self._record_transfer_outcome(request, "error", backend_failure=True)
            if request_id in cancelled_ids and not request.py_kv_transfer_timed_out:
                # Preserve the terminal cancellation across the later error
                # sweep, which also visits owned sends retired as errors.
                if self._transfer_outcomes is not None:
                    self._settled_transfer_ids.add(request_id)
                request.py_kv_transfer_start_time = None
            if request_id in failed_req_ids:
                self._record_transfer_outcome(
                    request,
                    "error",
                    backend_failure=getattr(request, "kv_cache_transfer_cancelled", False)
                    is not True,
                )
                # Past the context phase: writing the error state here is safe.
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
            elif request_id in succeeded_ids:
                self._record_transfer_outcome(request, "success")
            self._released_ctx_send_ids.add(request_id)
            self.release_transfer(request)

        # Releases above may have changed the set of requests in transfer.
        requests_in_transfer = self._transfers.requests_in_transfer()
        self._released_ctx_send_ids.intersection_update(requests_in_transfer)
        for request_id in list(requests_in_transfer.keys()):
            request = requests_in_transfer[request_id]
            if (
                not request.py_kv_transfer_timed_out
                # A KV connector save can hold a request without a context send.
                or getattr(request, "is_context_only_request", True) is False
                or request_id in completed_req_ids
                or request_id in self._timed_out_ctx_cancelled_ids
                # Only the send's own claim is released here; another owner
                # releases its claim when its work completes.
                or request_id in self._released_ctx_send_ids
            ):
                continue
            if not self.request_cancellation(request):
                continue
            if self.inflight_cancel_active():
                self._timed_out_ctx_cancelled_ids.add(request_id)
                logger.warning(
                    f"Cancelled timed-out context KV transfer for request "
                    f"{request.py_request_id}; waiting for C++ transfer status "
                    "to report final cleanup"
                )
            else:
                # Legacy timeout behavior: a queued transfer that can be
                # cancelled is released from the async manager immediately.
                request.py_kv_transfer_start_time = None
                request.state = LlmRequestState.DISAGG_CONTEXT_COMPLETE
                self._released_ctx_send_ids.add(request_id)
                self.release_transfer(request)

        self._check_transfer_errors("context requests")

    @nvtx_range("reap_gen_receives")
    def reap_gen_receives(self, at_least: int = 0) -> None:
        """Poll receive-side transfers; rank-synchronized inside the transceiver."""
        self._progress_gen_cancellation_intents()
        gen_status = self._transceiver.check_gen_transfer_status(at_least)
        backend_failed_ids = set(getattr(gen_status, "backend_failed_request_ids", ()))
        if self._transfer_outcomes is not None and self._started_gen_receives:
            completed_ids = set(gen_status.completed_request_ids)
            failed_ids = set(gen_status.error_request_ids) | backend_failed_ids
            benchmark = is_gen_only_no_context_benchmark()
            # Native receives can settle through request state without returning an ID.
            for req in self._started_gen_receives.values():
                rid = get_unique_rid(req)
                if rid in self._settled_transfer_ids:
                    continue
                if self._has_observed_transfer_timeout(req):
                    self._record_transfer_outcome(req, "timeout")
                elif rid in failed_ids or getattr(req, "kv_cache_transfer_failed", False) is True:
                    backend_failure = (
                        rid in backend_failed_ids
                        or getattr(req, "kv_cache_transfer_failed", False) is True
                        or getattr(req, "py_kv_receive_cancel_outcome", None)
                        is not ReceiveCancellation.FAILED
                    )
                    self._record_transfer_outcome(req, "error", backend_failure=backend_failure)
                elif rid in completed_ids or (
                    not benchmark and req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
                ):
                    self._record_transfer_outcome(req, "success")
        self._progress_gen_cancellation_intents()
        if gen_status.cancelled_requests:
            user_canceled_ids = set(self._registry.canceled_request_ids())
            for req in gen_status.cancelled_requests:
                if self._has_observed_transfer_timeout(req):
                    self._record_transfer_outcome(req, "timeout")
                elif get_unique_rid(req) in backend_failed_ids:
                    self._record_transfer_outcome(req, "error", backend_failure=True)
                req_id = req.parent_request_id if req.is_child else req.py_request_id
                if (
                    req_id not in user_canceled_ids
                    and req.py_request_id not in self._retiring_gen_receives
                ):
                    self._record_transfer_outcome(req, "error")
                    req.state = LlmRequestState.DISAGG_TRANS_ERROR
        self._retire_cancelled_gen_receives()
        if not self.inflight_cancel_active():
            self._check_transfer_errors("generation requests")

    def _progress_gen_cancellation_intents(self) -> None:
        """Close local admission for peer intent without treating absence as safety.

        The shared receive poll only carries facts. The coordinator still owns
        unpublished fences and hands each one to the normal cancellation owner.
        No collective or resource owner is introduced here.
        """
        wire_intents = (
            self._transceiver.take_receive_cancellation_intents()
            if self.supports_group_receive_cancellation
            else {}
        )
        if not wire_intents and not self._pending_gen_cancellation_intents:
            return
        candidates = {req.py_request_id: req for req in self._registry.active_requests()}
        candidates.update((req.py_request_id, req) for req in self._deferred_gen_receives)
        candidates.update((rid, req) for rid, (req, _) in self._unpublished_gen_receives.items())
        candidates.update(self._retiring_gen_receives)
        # One wire ID can name several sampling candidates. Hand off every
        # local admission, including candidates that have not published KV.
        for request_id, request in candidates.items():
            if not request.is_generation_only_request or request.py_disaggregated_params is None:
                continue
            rid = request.py_disaggregated_params.disagg_request_id
            if type(rid) is not int or rid < 0 or rid not in wire_intents:
                continue
            if request.py_kv_receive_cancel_outcome is not None or (
                request.state not in _MODEL_IDLE_GEN_STATES
                and request_id not in self._retiring_gen_receives
                and request_id not in self._unpublished_gen_receives
            ):
                continue
            failed = wire_intents[rid]
            self._pending_gen_cancellation_intents[request_id] = (
                self._pending_gen_cancellation_intents.get(request_id, False) or failed
            )
            if failed:
                # A peer's prior failure does not start or reset this rank's
                # transfer clock. The normal error retirement path retries it.
                self._peer_failed_gen_cancellations.add(request_id)
        for request_id, failed in list(self._pending_gen_cancellation_intents.items()):
            request = candidates.get(request_id)
            if request is None:
                self._pending_gen_cancellation_intents.pop(request_id, None)
                continue
            self.request_cancellation(request, failed=failed)

    def note_kv_released(self) -> None:
        """Note KV this pass freed outside a request's own release (a deferred close).

        ``pace_idle`` then runs the next pass at once, as after ``forget_request``:
        the KV may fit a request the scheduler, which ran first, could not fit.
        """
        self._released_kv = True

    def _end_transfer(self, request: LlmRequest) -> bool:
        """End one transfer claim on ``request``; True when it was the last.

        The last claim's end unpins the request's KV blocks, which a request
        the scheduler could not fit may need: ``pace_idle`` then runs the next
        pass at once.
        """
        if not self._transfers.end_transfer(request):
            return False
        self._released_kv = True
        return True

    def release_transfer(self, request: LlmRequest) -> None:
        """Release one transfer claim and terminate once the last owner releases.

        The transceiver and the KV connector can both hold a claim on the same
        request; ``AsyncTransferManager`` counts them. A request that is still
        active gets its response created here (the transfer completed before
        the response pass could run) and staged for the rank-synchronized
        flush. Staging the response retires the logical request while any
        remaining transfer claims keep its resources alive. An active failed
        request stays on the synchronized error path; a departed request is
        reclaimed when its final owner releases it.
        """
        if request.py_request_id in self._context_cancellation_drains:
            # The logical response is owned by the executor, or was already
            # delivered before this cancellation. Retirement must not emit it
            # again or replace it with a late transfer error.
            if self._end_transfer(request):
                self._context_cancellation_drains.discard(request.py_request_id)
                if not self._registry.contains(request):
                    self._effects.terminate_request(request)
            return
        transfer_failed = request.state == LlmRequestState.DISAGG_TRANS_ERROR
        if self._registry.contains(request):
            if transfer_failed:
                self._end_transfer(request)
                return
            # Create the response while the state is still TRANS_IN_PROGRESS
            # (required by C++ createResult).
            response = prepare_response(request, publish_metadata=True)
            released = self._end_transfer(request)
            if response or released:
                self._registry.remove(request)
            if response:
                self._effects.stage_transfer_response(
                    request.py_request_id, response, request if released else None
                )
            elif released:
                self._effects.terminate_request(request)
            return
        if self._end_transfer(request):
            # The response pass removed this request, but termination was
            # deferred while a transfer owned its KV blocks. No active-request
            # error pass can reclaim it now, so the last owner must do so.
            self._effects.terminate_request(request)

    # -- timeouts and cancellation -------------------------------------------

    def supports_logical_context_cancellation(self, request: Optional[LlmRequest] = None) -> bool:
        """Check whether logical cancellation can precede context retirement.

        Args:
            request: The request to check, or None for the runtime capability.

        Returns:
            Whether its transceiver provides independent physical ownership.
        """
        supports = getattr(self._transceiver, "supports_logical_context_cancellation", None)
        return callable(supports) and supports(request) is True

    def request_logical_context_cancellation(self, request: LlmRequest) -> bool:
        """Accept a qualified context cancellation without freeing its KV.

        Args:
            request: The exact active or transfer-retained context request.

        Returns:
            Whether local cancellation was accepted, not whether physical
            resources have retired. Exceptions preserve ownership and propagate.
        """
        if not self.supports_logical_context_cancellation(request):
            return False
        if not self._transceiver.request_logical_context_cancellation(request):
            return False
        if request.py_request_id in self._transfers.requests_in_transfer():
            self._context_cancellation_drains.add(request.py_request_id)
        return True

    def inflight_cancel_active(self) -> bool:
        """Whether timed-out transfers are cancelled in flight."""
        if not is_disagg_inflight_cancel_enabled():
            return False
        supports = getattr(self._transceiver, "supports_inflight_request_cancellation", None)
        if callable(supports) and supports() is True:
            return True
        if not self._inflight_cancel_unsupported_logged:
            logger.warning(
                "TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL=1 was requested, but "
                f"{type(self._transceiver).__name__} does not advertise in-flight "
                "request cancellation support. Cancellation and transfer-buffer "
                "quarantine are currently scoped to the C++ NIXL transceiver "
                "with the UCX plugin; using the existing timeout and "
                "cancellation behavior for this transceiver."
            )
            self._inflight_cancel_unsupported_logged = True
        return False

    @property
    def has_retiring_gen_receives(self) -> bool:
        """Return TP-wide retirement under multi-rank ADP, rank-local otherwise."""
        if self._enable_attention_dp and self._dist.world_size != 1:
            return self._fleet_has_retiring_gen_receives
        return self.has_local_retiring_gen_receives

    @property
    def has_local_retiring_gen_receives(self) -> bool:
        """Whether cancelled receives still retain resources on this rank."""
        return bool(self._retiring_gen_receives)

    @property
    def supports_group_receive_cancellation(self) -> bool:
        """Whether receive progress agrees logical outcomes across owned participants."""
        return self._transceiver.supports_group_receive_cancellation() is True

    def _take_deferred_admission_for_cancel(self, request: LlmRequest) -> None:
        """Transfer a prepared candidate's fence without leaving a second publication path."""
        if not self._deferred_gen_receives or not self.supports_group_receive_cancellation:
            return
        if self._transceiver.supports_idle_request_cancellation(request) is not True:
            return
        for index, candidate in enumerate(self._deferred_gen_receives):
            if candidate is request:
                rid = request.py_request_id
                if rid not in self._unpublished_gen_receives:
                    self._unpublished_gen_receives[rid] = (
                        request,
                        self._take_receive_fences([request]).get(rid),
                    )
                del self._deferred_gen_receives[index]
                return

    def cancel_gen_logically(
        self, request: LlmRequest, *, prior_failure: bool = False
    ) -> ReceiveCancellation:
        """Detach a qualified model-idle GEN result from physical retirement.

        Args:
            request: Generation request selected at an executor cancellation boundary.
            prior_failure: An executor-held error that must win over cancellation.

        Returns:
            The logical disposition. CANCELLED permits a cancellation response;
            retained destinations still pass defer_gen_termination before release.
        """
        if not request.is_generation_only_request or request.state not in _MODEL_IDLE_GEN_STATES:
            return ReceiveCancellation.NOT_HANDLED
        self._take_deferred_admission_for_cancel(request)
        pending = self._unpublished_gen_receives.get(request.py_request_id)
        prior_failure = prior_failure or request.py_kv_transfer_timed_out
        if (
            pending is not None
            and self._transceiver.supports_idle_request_cancellation(request) is True
        ):
            self._pending_gen_cancellation_intents[request.py_request_id] = (
                self._pending_gen_cancellation_intents.get(request.py_request_id, False)
                or prior_failure
                or request.state == LlmRequestState.DISAGG_TRANS_ERROR
            )
        try:
            outcome = self._transceiver.cancel_gen_logically(
                request,
                pending[1] if pending else None,
                prior_failure=prior_failure or request.state == LlmRequestState.DISAGG_TRANS_ERROR,
            )
        except RuntimeError as error:
            logger.error(
                f"Logical GEN cancellation failed for request {request.py_request_id}; "
                f"retaining resources and retrying: {error}\n{traceback.format_exc()}"
            )
            return ReceiveCancellation.PENDING
        if outcome is ReceiveCancellation.NOT_HANDLED:
            return outcome
        # The transceiver now owns any unpublished fence. Remove the only
        # publication path before the executor makes the result terminal.
        self._unpublished_gen_receives.pop(request.py_request_id, None)
        self._pending_gen_cancellation_intents.pop(request.py_request_id, None)
        if outcome is not ReceiveCancellation.CANCELLED:
            # PENDING waits for agreement; FAILED keeps the normal error path.
            # Neither permits cancellation to replace the request's outcome.
            return outcome
        if not self.request_cancellation(request):
            self._retiring_gen_receives[request.py_request_id] = request
        return outcome

    def retain_fatal_gen_receive(self, request: LlmRequest) -> None:
        """Keep a model-idle GEN destination rooted after fatal error delivery."""
        if not (
            getattr(request, "is_generation_only_request", False)
            and request.state in _MODEL_IDLE_GEN_STATES
            and self._transceiver.supports_idle_request_cancellation(request) is True
        ):
            return
        request_id = request.py_request_id
        if not uses_async_gen_transfer():
            # The no-context benchmark never publishes a receive or drives a
            # receive vote. Do not create one solely because its model failed.
            if (
                request_id in self._unpublished_gen_receives
                or self._transceiver.has_inflight_transfer(request)
            ):
                self._retiring_gen_receives[request_id] = request
            return
        if not self.supports_group_receive_cancellation:
            # The FP4 bridge latches the local outcome before a published writer
            # or CUDA fence necessarily settles. Do not notify or vote on a
            # rank-local ADP fatal; its existing crash containment owns shutdown.
            if (
                request.py_kv_receive_cancel_disposition is not None
                and self._transceiver.has_inflight_transfer(request)
            ):
                self._retiring_gen_receives[request_id] = request
            return
        if (
            request.state == LlmRequestState.DISAGG_GENERATION_INIT
            and request_id not in self._unpublished_gen_receives
        ):
            # A deferred admission may still have its CUDA fence in the cache manager.
            ready = self._take_receive_fences([request]).get(request_id)
            if ready is not None:
                self._unpublished_gen_receives[request_id] = (request, ready)
        # A locally empty replica still owes a vote until all accessors on its
        # peers settle. A refused fence handoff needs the same retry owner.
        if not self.request_cancellation(request, failed=True):
            self._retiring_gen_receives[request_id] = request

    def defer_gen_termination(self, request: LlmRequest) -> bool:
        """Retain a cancelled destination after its terminal response is published.

        Args:
            request: Request reaching ordinary executor resource termination.

        Returns:
            Whether receive retirement must complete before termination can run.
        """
        if request.py_request_id not in self._retiring_gen_receives:
            return False
        self._gen_termination_requested.add(request.py_request_id)
        return True

    def _retire_cancelled_gen_receives(self) -> None:
        """Release each cancelled receive once, after response delivery and safe evidence."""
        for request_id, request in list(self._retiring_gen_receives.items()):
            if request_id not in self._gen_termination_requested:
                continue
            if not self.request_cancellation(request):
                continue
            del self._retiring_gen_receives[request_id]
            self._gen_termination_requested.remove(request_id)
            self._effects.terminate_request(request)

    def record_cancelled_transfer_outcome(self, request: LlmRequest) -> None:
        """Count a committed transfer timeout or failure before cancellation finishes the request.

        The client still receives a cancellation response. The latch keeps an
        outcome that an earlier poll or cancellation vote already counted from
        being counted again.
        """
        if self._has_observed_transfer_timeout(request):
            self._record_transfer_outcome(request, "timeout")
        elif getattr(request, "py_kv_transfer_committed_cause", None) == "error":
            self._record_transfer_outcome(request, "error", backend_failure=True)

    def request_cancellation(self, request: LlmRequest, *, failed: bool = False) -> bool:
        """Cancel transfers, retaining unpublished fences and resources until safe.

        Transfer a qualified unpublished CUDA fence to the transceiver before
        cancelling. False retains ownership for later progress; True permits
        retirement. An earlier failure remains the request's logical outcome.

        Args:
            request: The exact request whose transfer admission must close.
            failed: Whether the executor already holds an earlier failure.

        Returns:
            Whether physical retirement permits ordinary request termination.
        """
        failed = failed or request.py_kv_transfer_timed_out
        try:
            self._take_deferred_admission_for_cancel(request)
            pending = self._unpublished_gen_receives.get(request.py_request_id)
            if self._transceiver.supports_no_context_gen_cancellation(request) is True:
                # A no-context request never publishes a receive. Do not
                # infer safety from INIT alone: an admission or native owner
                # must not lose its destination as a result of cancellation.
                if pending is not None and pending[1] is not None and not pending[1].query():
                    return False
                if self._is_kv_manager_v2 and not self._kv_cache_manager.disagg_receive_ready_done(
                    request
                ):
                    return False
                if not self._transceiver.cancel_request(request):
                    return False
                self._unpublished_gen_receives.pop(request.py_request_id, None)
                self._pending_gen_cancellation_intents.pop(request.py_request_id, None)
                return True
            if (
                pending is not None
                and self._transceiver.supports_idle_request_cancellation(request) is True
            ):
                self._pending_gen_cancellation_intents[request.py_request_id] = (
                    self._pending_gen_cancellation_intents.get(request.py_request_id, False)
                    or failed
                    or request.state == LlmRequestState.DISAGG_TRANS_ERROR
                )
            if request.is_generation_only_request and (
                self.supports_group_receive_cancellation
                or (
                    pending is not None
                    and self._transceiver.supports_idle_request_cancellation(request) is True
                )
            ):
                outcome = self._transceiver.cancel_gen_logically(
                    request,
                    pending[1] if pending else None,
                    prior_failure=failed or request.state == LlmRequestState.DISAGG_TRANS_ERROR,
                )
                if outcome is not ReceiveCancellation.NOT_HANDLED:
                    # A parked failure still owns its result. Transfer only the
                    # unpublished fence so cancellation closes admission and
                    # starts bounded retirement without replacing that result.
                    self._unpublished_gen_receives.pop(request.py_request_id, None)
                    self._pending_gen_cancellation_intents.pop(request.py_request_id, None)
                elif pending is not None and pending[1] is not None and not pending[1].query():
                    return False
        except RuntimeError as error:
            logger.error(
                f"GEN receive fence hand-off failed for request {request.py_request_id}; "
                f"retaining resources and retrying: {error}\n{traceback.format_exc()}"
            )
            return False
        try:
            retired = self._transceiver.cancel_request(request)
        except Exception as error:
            logger.error(
                f"KV transfer cancellation failed for request "
                f"{request.py_request_id}; will retry: {error}"
            )
            return False

        if (
            retired
            and self._transfer_outcomes is not None
            and self._retired_receive_failed(request)
        ):
            self._record_transfer_outcome(
                request,
                "error",
                backend_failure=getattr(request, "py_kv_transfer_committed_cause", None) == "error",
            )
        return retired

    def fail_timed_out(self, requests: List[LlmRequest]) -> None:
        """Fail generation requests whose transfer timed out.

        Callers pass only requests whose transfer no longer touches their
        blocks, either because ``cancel_request`` returned True or because the
        transfer already finished. Under multi-rank ADP the error response
        enters a collective, so it is deferred to ``handle_timeouts_synced``.
        """
        for req in requests:
            self._record_transfer_outcome(req, "timeout")
            # cancel_request leaves the state in progress. Left as is,
            # PyExecutor._handle_errors would park the failure for a transfer
            # that no longer exists, and _sweep_transfer_held_failures would
            # drop it without a response.
            if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
                req.state = LlmRequestState.DISAGG_TRANS_ERROR
        if self._enable_attention_dp and self._dist.world_size != 1:
            self._pending_timed_out_requests.extend(requests)
            return
        for req in requests:
            self._effects.fail_requests(
                f"Request {req.py_request_id} timed out", [req], charge_budget=False
            )

    def handle_timeouts_synced(self) -> None:
        """ADP-safe drain of the KV-transfer-timeout consensus collective.

        Reached the same number of times on every rank per iteration; non-ADP
        runs failed timeouts inline and the buffer is empty here.
        """
        if not (self._enable_attention_dp and self._dist.world_size != 1):
            return
        timed_out = self._pending_timed_out_requests
        self._pending_timed_out_requests = []
        any_timed_out = bool(self._dist.tp_allgather_int64([bool(timed_out)]).any())
        if any_timed_out:
            self._effects.fail_requests(
                "Request timed out (KV transfer)", timed_out, charge_budget=False
            )

    def take_pending_timed_out(self) -> List[LlmRequest]:
        """Drain the ADP timeout buffer without voting.

        For the packed attention-DP exchange (enable_packed_sync): the
        executor reports ``bool(buffer)`` on its loop-head all-gather and,
        on a positive vote, fails the drained requests through
        ``fail_timed_out_synced`` -- the same action ``handle_timeouts_synced``
        takes after its own collective.
        """
        timed_out = self._pending_timed_out_requests
        self._pending_timed_out_requests = []
        return timed_out

    def fail_timed_out_synced(self, requests: List[LlmRequest]) -> None:
        """Fail requests drained by ``take_pending_timed_out`` after a
        positive rank-wide timeout vote.

        Called on every rank of the vote, with an empty list on ranks that
        had no timeout, exactly as ``handle_timeouts_synced`` does: the error
        path may enter collectives of its own, so it must be reached
        symmetrically.
        """
        self._effects.fail_requests(
            "Request timed out (KV transfer)", requests, charge_budget=False
        )

    def local_error_vote(self) -> Dict[str, List[int]]:
        """This rank's contribution to the ``handle_errors_synced`` vote.

        For the packed attention-DP exchange (enable_packed_sync): runs the
        head of ``handle_errors_synced`` (the pass's start, then context sends
        that failed after leaving the transfer manager are marked
        ``DISAGG_TRANS_ERROR``) and returns the vote ids of the local error
        requests and of those whose cleanup is still blocked. The executor
        ships the two counts on its loop-head all-gather and, on a positive
        vote, runs ``handle_errors_synced`` itself on every rank.
        """
        self._start_loop_head()
        pending_ids = self.take_pending_context_failures()
        if pending_ids:
            for req in self._registry.active_requests():
                if get_unique_rid(req) in pending_ids:
                    req.state = LlmRequestState.DISAGG_TRANS_ERROR
        local_error_requests = [
            req
            for req in self._registry.active_requests()
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
        ]
        return {
            "error_ids": [self._vote_id(req) for req in local_error_requests],
            "blocked_ids": [
                self._vote_id(req)
                for req in local_error_requests
                if self._is_error_cleanup_blocked(req)
            ],
        }

    def take_pending_context_failures(self) -> Set[int]:
        """Drain context sends that failed after leaving the transfer manager."""
        pending = self._pending_ctx_transfer_failures
        self._pending_ctx_transfer_failures = set()
        return pending

    def forget_request(self, request: LlmRequest) -> None:
        """Drop request bookkeeping; retain shared outcome latches until the last alias is freed.

        The executor calls it as it frees the request's resources, its KV among
        them, so ``pace_idle`` runs the next pass at once: that KV may fit a
        request the scheduler, which ran earlier in the pass, could not fit.
        """
        self._released_kv = True
        request_id = request.py_request_id
        if self._transfer_outcomes is not None:
            transfer_id = get_unique_rid(request)
            has_candidates = request.is_child or getattr(request, "child_requests", ())
            if transfer_id in self._settled_transfer_ids and (
                not has_candidates
                or not any(
                    req.py_request_id != request_id and get_unique_rid(req) == transfer_id
                    for req in chain(
                        self._registry.active_requests(), self._retiring_gen_receives.values()
                    )
                )
            ):
                self._settled_transfer_ids.discard(transfer_id)
        self._timed_out_ctx_cancelled_ids.discard(request_id)
        self._timed_out_gen_cancelled_ids.discard(request_id)
        self._released_ctx_send_ids.discard(request_id)
        self._legacy_retire_retry.pop(request_id, None)
        self._context_cancellation_drains.discard(request_id)
        self._unpublished_gen_receives.pop(request_id, None)
        self._unrung_gen_receives.discard(request_id)
        self._pending_gen_cancellation_intents.pop(request_id, None)
        self._peer_failed_gen_cancellations.discard(request_id)
        self._started_gen_receives.pop(request_id, None)

    @nvtx_range("cancel_timed_out_gen_transfers")
    def _cancel_timed_out_gen_transfers(self) -> None:
        """Request cancellation for timed-out generation transfers.

        Rank-synchronized: under attention-DP each TP rank owns a different
        request subset, but the later error responses pass through a TP
        collective, so the decision is based on the TP-wide id union rather
        than a rank-local timeout observation.
        """
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        if timeout_ms is None:
            return

        requests_in_transfer = {
            req.py_request_id: req
            for req in self._registry.active_requests()
            if req.is_disagg_generation_transmission_in_progress
        }
        current_time = time.monotonic()
        for request in requests_in_transfer.values():
            self._flag_transfer_timeout(
                request, "generation", timeout_ms, current_time=current_time
            )

        user_canceled_ids = set(self._registry.canceled_request_ids())
        local_timed_out_ids = sorted(
            request_id
            for request_id, request in requests_in_transfer.items()
            if request.py_kv_transfer_timed_out
            and request_id not in user_canceled_ids
            and request_id not in self._timed_out_gen_cancelled_ids
        )

        if self._dist.tp_size > 1:
            any_timed_out = self._dist.tp_allreduce(int(bool(local_timed_out_ids)), op=ReduceOp.MAX)
        else:
            any_timed_out = int(bool(local_timed_out_ids))
        if not any_timed_out:
            return

        if self._dist.tp_size > 1:
            gathered = self._dist.tp_allgather(local_timed_out_ids)
            timed_out_ids = sorted(set().union(*gathered))
        else:
            timed_out_ids = local_timed_out_ids

        for request_id in timed_out_ids:
            request = requests_in_transfer.get(request_id)
            if request is None:
                continue
            # A peer rank may have crossed the timeout first. Mirror the
            # TP-wide decision locally so a failed cancel attempt keeps
            # retrying even if this rank's wall clock had not yet expired.
            request.py_kv_transfer_timed_out = True
            if request_id in self._timed_out_gen_cancelled_ids:
                continue
            if self.request_cancellation(request, failed=True):
                self._timed_out_gen_cancelled_ids.add(request_id)
                logger.warning(
                    f"Cancelled timed-out generation KV transfer for request "
                    f"{request.py_request_id}; waiting for C++ transfer status "
                    "to report final cleanup"
                )

    @nvtx_range("check_gen_transfer_errors_consensus")
    def _check_gen_transfer_errors_consensus(self) -> None:
        """Flush generation transfer errors through a TP-uniform path."""
        error_requests = [
            req for req in self._requests_in_error_state() if req.is_generation_only_request
        ]
        local_needs_flush = bool(error_requests)
        if self._dist.tp_size > 1:
            any_needs_flush = self._dist.tp_allreduce(int(local_needs_flush), op=ReduceOp.MAX)
        else:
            any_needs_flush = int(local_needs_flush)
        if not any_needs_flush:
            return
        self._fail_transfer_requests(
            "Error in kv cache transfer for generation requests", error_requests
        )

    # -- transfer errors -----------------------------------------------------

    def _fail_transfer_requests(self, message: str, requests: List[LlmRequest]) -> None:
        if self._transfer_outcomes is not None:
            for request in requests:
                self._record_transfer_outcome(
                    request,
                    "error",
                    backend_failure=getattr(request, "py_kv_transfer_committed_cause", None)
                    == "error",
                )
        self._effects.fail_requests(message, requests, charge_budget=False)

    def _check_transfer_errors(self, kind: str) -> None:
        """Fail requests whose transfer errored, rank-locally.

        Under multi-rank ADP this is a no-op: errors are handled by
        ``handle_errors_synced`` at the loop top.
        """
        if self._enable_attention_dp and self._dist.world_size != 1:
            return
        error_requests = self._requests_in_error_state()
        if error_requests:
            self._fail_transfer_requests(f"Error in kv cache transfer for {kind}", error_requests)

    def _requests_in_error_state(self) -> List[LlmRequest]:
        return [
            req
            for req in self._registry.active_requests()
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
            and not self._is_error_cleanup_blocked(req)
        ]

    def _is_error_cleanup_blocked(self, request: LlmRequest) -> bool:
        """Whether cancellation or transfer resources still hold a failed request."""
        if self._vote_id(request) in self._registry.canceled_request_ids():
            return True
        if (
            getattr(request, "is_generation_only_request", False) is True
            and not uses_async_gen_transfer()
        ):
            return self._transceiver.has_inflight_transfer(request)
        return (
            getattr(request, "is_context_only_request", False) is True
            and request.py_request_id in self._transfers.requests_in_transfer()
        )

    @staticmethod
    def _vote_id(request: LlmRequest) -> int:
        return request.parent_request_id if request.is_child else request.py_request_id

    # -- loop tail -----------------------------------------------------------

    def pace_idle(self) -> None:
        """Wait while only a KV transfer's progress can let the loop make progress.

        Call this at the end of an iteration that queued nothing, after the
        pass has drained its ready work, so the pending-transfer check sees the
        state that work left behind. A queued request that the next pass
        fetches is work the loop can do now, so on a single-rank world there is
        no sleep then; the queue is checked last, only while a transfer is
        pending. So is KV this pass freed (a transfer's last claim, a finished
        request's resources or a deferred close): it may fit a request that
        the scheduler, which ran first, could not fit. So is a context send's
        failure that this pass's reap found after the send left the transfer
        manager: the next pass's loop head fails its request, and nothing
        rings for that. On more ranks the next pass starts with a collective,
        which would wait for the ranks still sleeping, so the sleep stays. The
        checks are rank-local; the sleep only paces and never gates a
        collective.
        Logically cancelled receives remain pending while their published
        accesses or unpublished CUDA fences drain.

        With ``paces_on_progress`` the sleep becomes a wait that ends when
        ``TRANSFER_PROGRESS`` rings or at the next deadline, where that costs
        less than the sleep (``_pace_on_progress``). While some pending work
        advances only when polled, it stays the sleep. With a pace group
        (``set_pace_group``) every rank parks or none (``_pace_as_group``).
        """
        group = self._pace_group
        if group is not None:
            self._pace_as_group(group)
            return
        if not self._waiting_on_transfer():
            return
        single_rank = self._dist is None or self._dist.world_size == 1
        if single_rank and (
            self._released_kv
            or self._pending_ctx_transfer_failures
            or self._registry.has_queued_requests()
        ):
            return
        if self._paces_on_progress:
            self._pace_on_progress()
            return
        time.sleep(_PACE_IDLE_SECONDS)

    def _pace_on_progress(self) -> None:
        """Pace until transfer progress, spending no more CPU than the fixed sleep.

        It parks (arms the doorbell, re-checks the count since this iteration's
        snapshot, and waits for a ring or the next deadline) only if the last pace
        saw no ring and rings are rare: ``_PARK_GAP_S`` apart on average, or none
        in ``_QUIET_PARK_PACES`` paces. Otherwise it sleeps 1 ms as the fixed
        pacing does, and rings meanwhile only count. So the loop wakes no more
        often than the fixed pacing, a ring never waits longer than the sleep
        would make it, and the loop parks only where a park costs less than the
        sleeps it replaces. At high ring rates the bookkeeping runs on every
        wake, so a pace that follows a busy one and sees rings only counts them:
        the decay of the average gap waits for the next quiet pace.
        """
        quiet = self._progress_quiet_paces
        paced = _PACE_IDLE_SECONDS
        if quiet and self._gate_open(quiet) and TRANSFER_PROGRESS.rings() == self._progress_seen:
            polled_only, timeout = self._idle_wait_timeout()
            if polled_only:
                time.sleep(_PACE_IDLE_SECONDS)
            else:
                parked_at = time.monotonic()
                with self._pause_hang_detector():
                    TRANSFER_PROGRESS.wait(self._progress_seen, timeout, owner=self._pacing_owner)
                paced = time.monotonic() - parked_at
        else:
            time.sleep(_PACE_IDLE_SECONDS)
        rings = TRANSFER_PROGRESS.rings()
        # The next iteration's head snapshots again; until then, count from here,
        # so a pass that does not take a snapshot cannot skip every later wait.
        self._progress_seen = rings
        self._count_rings(rings, quiet, paced)

    def _gate_open(self, quiet: int) -> bool:
        """Whether rings are rare enough for a park: none in the last pace, and on average
        ``_PARK_GAP_S`` apart or none in ``_QUIET_PARK_PACES`` paces."""
        return bool(quiet) and (self._progress_gap >= _PARK_GAP_S or quiet >= _QUIET_PARK_PACES)

    def _count_rings(self, rings: int, quiet: int, paced: float) -> None:
        """Fold the rings a pace of ``paced`` seconds saw into the gate's state."""
        if not quiet and rings != self._progress_counted:
            # Busy after busy: the gate was closed, so this pace slept, a spell under
            # _PARK_GAP_S / 2 that only decays the average (below). The decays wait
            # for the next quiet pace, the first whose gate reads the average.
            self._progress_counted = rings
            self._progress_decays += 1
            return
        if self._progress_decays:
            self._progress_gap *= 0.875**self._progress_decays
            self._progress_decays = 0
        if rings == self._progress_counted:
            self._progress_quiet_paces = quiet + 1
            return
        # The time since the last pace that saw rings: the quiet paces (each
        # counted as one sleep) and this one.
        spell = quiet * _PACE_IDLE_SECONDS + paced
        if spell < _PARK_GAP_S / 2:
            # Each gap is well under _PARK_GAP_S, and the average only needs to
            # fall below it, so fold them as zero.
            self._progress_gap *= 0.875
        else:
            gap = spell / (rings - self._progress_counted)
            if gap > _GAP_CAP_S:
                gap = _GAP_CAP_S
            self._progress_gap += (gap - self._progress_gap) * 0.125
        self._progress_counted = rings
        self._progress_quiet_paces = 0

    def _waiting_on_transfer(self) -> bool:
        """Whether a KV transfer is pending, which only its progress can let the loop advance."""
        # Context sends are tracked by the transfer manager. Generation receives
        # remain visible through active requests or the retirement registry.
        return (
            bool(self._retiring_gen_receives)
            or self._transfers.has_any_inflight_requests()
            or any(
                req.is_disagg_generation_init_state
                or req.is_disagg_generation_transmission_in_progress
                or (
                    req.state == LlmRequestState.DISAGG_TRANS_ERROR
                    and req.is_generation_only_request
                    and self._transceiver.has_inflight_transfer(req)
                )
                for req in self._registry.active_requests()
            )
        )

    def pace_vote(self) -> Tuple[int, int]:
        """This rank's vote on the group's pace for this pass, and its ring count.

        Bits: 1, a transfer is pending here; 2, the leader's gate is open; 4,
        pending work here advances only when polled, which rules a park out.
        A closed gate on the leader alone means no rank parks, so the leader
        then votes 0 and checks nothing else: at high ring rates this runs on
        every pass. So does a failed link of the leader's group
        (``PaceGroup.link_failed``): a follower's relay end that failed, or a
        go that did not go out whole, so the group keeps the fixed sleep. The
        executor carries the leader's vote on the request count broadcast.
        With attention DP every rank votes, on the loop head's TP allgather or
        the packed loop-head exchange (``loop_head_pace_vote``) or, with CP,
        on the batch-size allgather over TP and CP (``pace_vote_columns``).
        """
        rings = TRANSFER_PROGRESS.rings()
        bits = 0
        if self._pace_leader:
            quiet = self._progress_quiet_paces
            if not quiet or not self._gate_open(quiet) or self._pace_group.link_failed:
                return 0, rings
            bits = 2
        if self._waiting_on_transfer():
            bits |= 1
        if self._polled_only():
            bits |= 4
        return bits, rings

    def take_pace_votes(self, votes: List[Tuple[int, int]]) -> None:
        """Decide this pass's pace from the leader's vote, or every rank's: the same everywhere.

        The group parks when the leader's gate is open, some rank waits on a
        transfer, and no rank has work that only polling advances. Only the
        leader sets the gate bit, so its vote counts wherever the allgather puts
        it. With every rank's vote, the leader's gate counts the whole world's
        rings.
        """
        self._pace_verdict = (
            any(vote[0] & 2 for vote in votes)
            and any(vote[0] & 1 for vote in votes)
            and not any(vote[0] & 4 for vote in votes)
        )
        if len(votes) > 1 and self._pace_leader:
            self._pace_world_rings = sum(vote[1] for vote in votes)

    def loop_head_pace_vote(self) -> Optional[Tuple[int, int]]:
        """This rank's pace vote for the loop head's TP allgather or packed exchange, or None.

        None when the loop head does not carry the vote, and then on every rank: the group is
        installed on every rank or on none, and whether the vote rides the batch-size allgather
        instead depends only on the layout.
        """
        if self._pace_group is None or self._pace_rides_batch_gather:
            return None
        return self.pace_vote()

    def take_loop_head_pace_votes(self, votes: List[Optional[Tuple[int, int]]]) -> None:
        """Decide this pass's pace from the loop head's TP allgather or packed exchange, if it votes."""
        if self._pace_group is None or self._pace_rides_batch_gather:
            return
        self.take_pace_votes([(0, 0) if vote is None else vote for vote in votes])

    def pace_vote_columns(self) -> List[int]:
        """This rank's pace vote as columns of the batch-size allgather, or none.

        ``PyExecutor._can_queue`` appends them to its row with attention DP and
        CP (``_pace_rides_batch_gather``); every rank appends the same number.
        """
        if self._pace_group is None or not self._pace_rides_batch_gather:
            return []
        return list(self.pace_vote())

    def take_pace_vote_columns(self, rows) -> None:
        """Decide this pass's pace from every rank's ``pace_vote_columns``, one row per rank."""
        if self._pace_group is None or not self._pace_rides_batch_gather:
            return
        self.take_pace_votes([(int(row[0]), int(row[1])) for row in rows])

    def _pace_as_group(self, group) -> None:
        """Pace together: every rank parks until the leader's go, or none does.

        A park ends on every rank at once: the leader's wait ends on its own
        rings, on a ring that a follower relays, at its next deadline, or after
        ``PaceGroup`` bounds; then it sends go. A rank whose pending work
        became one that only polling advances since the vote, that holds
        requests the next fetch takes (those behind a control request that
        fired after the vote ring nothing), that freed KV in this pass (it
        may fit a request the scheduler could not), or that holds a context
        send's failure for its next loop head (nothing rings for it), ends the
        park at once.
        Otherwise each rank keeps the fixed pacing: a 1 ms sleep while a
        transfer is pending here. Only the leader's gate decides, so only the
        leader counts rings.
        """
        quiet = self._progress_quiet_paces
        paced = _PACE_IDLE_SECONDS
        if self._pace_verdict:
            self._pace_verdict = False
            self._pace_epoch += 1
            polled_only, timeout = self._idle_wait_timeout()
            if (
                polled_only
                or self._released_kv
                or self._pending_ctx_transfer_failures
                or self._registry.has_queued_requests()
            ):
                timeout = 0.0
            parked_at = time.monotonic()
            with self._pause_hang_detector():
                group.pace(self._pace_epoch, self._progress_seen, timeout)
            paced = time.monotonic() - parked_at
        elif self._waiting_on_transfer():
            time.sleep(_PACE_IDLE_SECONDS)
        else:
            return
        own = TRANSFER_PROGRESS.rings()
        self._progress_seen = own
        if self._pace_leader:
            self._count_rings(
                own if self._pace_world_rings is None else self._pace_world_rings, quiet, paced
            )

    def _holds_drain_cancellations(self) -> bool:
        """Whether the registry holds a cancellation that a pending drain's next fetch may take.

        A registry without the check holds none, as a transceiver without agent recovery
        recovers none.
        """
        holds = getattr(self._registry, "holds_drain_cancellations", None)
        return holds is not None and holds() is True

    def _holds_encoder_steps(self) -> bool:
        """Whether the registry holds an encoder step that waits to be published.

        A registry without the check holds none.
        """
        holds = getattr(self._registry, "holds_encoder_steps", None)
        return holds is not None and holds() is True

    def _polled_only(self) -> bool:
        """Whether some pending work advances only when polled (see _idle_wait_timeout)."""
        return bool(
            self._legacy_retire_retry
            or self._deferred_gen_receives
            or any(rid in self._unpublished_gen_receives for rid in self._unrung_gen_receives)
            or self._pending_gen_cancellation_intents
            or self._peer_failed_gen_cancellations
            or getattr(self._transceiver, "has_pending_agent_recovery", False) is True
            or self._holds_drain_cancellations()
            or self._holds_encoder_steps()
            or any(
                req.py_kv_transfer_timed_out
                for req in self._transfers.requests_in_transfer().values()
            )
            or any(
                req.is_disagg_generation_transmission_in_progress and req.py_kv_transfer_timed_out
                for req in self._registry.active_requests()
            )
        )

    def _idle_wait_timeout(self) -> Tuple[bool, Optional[float]]:
        """Whether only polling advances the pending work, and how long pace_idle may wait.

        Only polling advances a legacy transceiver's refused cancel (retried by
        poll count), a deferred receive (its admission work rings nothing), an
        unpublished receive whose readiness fence could not ring (its helper
        thread could not start), a GEN cancellation that is handed off or
        follows a peer's failure (each poll retries it until its fence and the
        transceiver take it), a
        timed-out transfer (its cancellation is retried each poll), a NIXL
        agent recovery (admission reopens at a poll that finds the rebuilt
        agent, which rings nothing), a cancellation held behind a drain
        control (the drain's next fetch takes it, and nothing rings for it) and
        an encoder step that waits to be published (a later pass's poll
        publishes it once its ready event has completed, and nothing rings for
        that). Otherwise the
        wait lasts until the transceiver's next deadline or the first transfer
        timeout, or for a ring alone without either. Mirrors
        ``check_transfer_timeouts``: a context send that still waits for its peer
        is exempt until the peer-wait cap, and its clock otherwise starts when
        the peer is ready. The wait counts from a clock read after the scan, so
        time the scan took (a descheduled thread's, say) is not waited again.
        """
        if (
            self._legacy_retire_retry
            or self._deferred_gen_receives
            or any(rid in self._unpublished_gen_receives for rid in self._unrung_gen_receives)
            or self._pending_gen_cancellation_intents
            or self._peer_failed_gen_cancellations
            or getattr(self._transceiver, "has_pending_agent_recovery", False) is True
            or self._holds_drain_cancellations()
            or self._holds_encoder_steps()
        ):
            return True, None
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        timeout_s = None if timeout_ms is None else timeout_ms / 1000
        now = time.monotonic()
        deadlines = []
        transceiver_deadline = self._transceiver.next_progress_deadline()
        if transceiver_deadline is not None:
            deadlines.append(transceiver_deadline)
        for req in self._transfers.requests_in_transfer().values():
            if req.py_kv_transfer_timed_out:
                return True, None
            start = req.py_kv_transfer_start_time
            if timeout_s is None or start is None:
                continue
            if self._context_send_awaits_peer(req, now, timeout_ms):
                deadlines.append(start + timeout_s * _CTX_PEER_WAIT_TIMEOUT_MULTIPLIER)
                continue
            peer_ready_time = self._transceiver.context_transfer_peer_ready_time(req)
            if peer_ready_time is not None and peer_ready_time > start:
                start = peer_ready_time
            deadlines.append(start + timeout_s)
        for req in self._registry.active_requests():
            if not req.is_disagg_generation_transmission_in_progress:
                continue
            if req.py_kv_transfer_timed_out:
                return True, None
            if timeout_s is not None and req.py_kv_transfer_start_time is not None:
                deadlines.append(req.py_kv_transfer_start_time + timeout_s)
        return False, _seconds_until_first(deadlines, time.monotonic())


class NoopDisaggCoordinator(DisaggTransferCoordinator):
    """Coordinator used when the executor has no KV cache transceiver.

    A null object: no state, no dependencies, no side effects. The loops call
    every entry point unconditionally, so each one is a no-op here. Transceiver
    enablement is rank-uniform within a collective group, so every rank skips
    the same collectives symmetrically.
    """

    def __init__(self) -> None:
        super().__init__(
            transceiver=None,
            transfer_manager=None,
            kv_cache_manager=None,
            dist=None,
            effects=None,
            registry=None,
            enable_attention_dp=False,
        )

    def handle_errors_synced(self) -> bool:
        return False

    def admit(self, fitting_gen_init: List[LlmRequest]) -> Tuple[List[LlmRequest], bool]:
        return fitting_gen_init, False

    def revert_deferred_gen_init(
        self,
        candidates: List[LlmRequest],
        admitted: List[LlmRequest],
        reason: str = "pp_reconciliation",
    ) -> None:
        return None

    def align_gen_admission_across_cp(self, admitted: List[LlmRequest]) -> List[LlmRequest]:
        return admitted

    @property
    def requires_gen_cancellation_consensus(self) -> bool:
        return False

    def align_gen_cancellation(
        self, ready: List[LlmRequest], active: List[LlmRequest], cancel_ids: List[int]
    ) -> Tuple[List[LlmRequest], Set[int], Set[int]]:
        # Return the caller's object untouched: no consensus means nothing to
        # propagate, and loop-call tests pass non-iterable placeholders.
        return ready, cancel_ids, set()

    def receive_gen_init(self, admitted: List[LlmRequest], defer: bool = False) -> None:
        return None

    def take_gen_receive_counters(self) -> Tuple[int, float]:
        return 0, 0.0

    def start_deferred_gen_receives(self, wait_all: bool = True) -> None:
        return None

    def completed_gen_receives(self, scheduled_batch: "ScheduledRequests") -> List[LlmRequest]:
        return []

    def try_finish_gen_receive(self, request: LlmRequest) -> bool:
        return False

    def prepare_context_schedulable(self, new_requests: List[LlmRequest]) -> None:
        return None

    def poll_gen_transfers(self) -> None:
        return None

    def poll_progress_when_idle(self, batch_is_empty: bool = False) -> None:
        return None

    def check_transfer_timeouts(self, only_with_context_sends: bool = False) -> None:
        return None

    def send_completed_context(self, requests: List[LlmRequest]) -> None:
        return None

    def reap_context_sends(self, at_least: int = 0) -> None:
        return None

    def reap_gen_receives(self, at_least: int = 0) -> None:
        return None

    def release_transfer(self, request: LlmRequest) -> None:
        raise RuntimeError(
            "release_transfer has no transceiver to serve; connector-only "
            "releases are handled by the executor"
        )

    def supports_logical_context_cancellation(self, request: Optional[LlmRequest] = None) -> bool:
        """Return False because this coordinator has no transfer ownership."""
        return False

    def record_cancelled_transfer_outcome(self, request: LlmRequest) -> None:
        return None

    def request_logical_context_cancellation(self, request: LlmRequest) -> bool:
        """Reject logical context cancellation without a transceiver."""
        return False

    def inflight_cancel_active(self) -> bool:
        return False

    @property
    def supports_group_receive_cancellation(self) -> bool:
        return False

    def cancel_gen_logically(
        self, request: LlmRequest, *, prior_failure: bool = False
    ) -> ReceiveCancellation:
        return ReceiveCancellation.NOT_HANDLED

    def retain_fatal_gen_receive(self, request: LlmRequest) -> None:
        return None

    def defer_gen_termination(self, request: LlmRequest) -> bool:
        return False

    def request_cancellation(self, request: LlmRequest, *, failed: bool = False) -> bool:
        return True

    def fail_timed_out(self, requests: List[LlmRequest]) -> None:
        # Without a transceiver no request can time out on a KV transfer.
        return None

    def handle_timeouts_synced(self) -> None:
        return None

    def take_pending_timed_out(self) -> List[LlmRequest]:
        return []

    def fail_timed_out_synced(self, requests: List[LlmRequest]) -> None:
        return None

    def local_error_vote(self) -> Dict[str, List[int]]:
        return {"error_ids": [], "blocked_ids": []}

    def take_pending_context_failures(self) -> Set[int]:
        return set()

    def forget_request(self, request: LlmRequest) -> None:
        return None

    def note_kv_released(self) -> None:
        return None

    def pace_idle(self) -> None:
        return None

    def set_pace_group(self, group) -> None:
        return None

    def pace_vote(self) -> Tuple[int, int]:
        return 0, 0

    def take_pace_votes(self, votes: List[Tuple[int, int]]) -> None:
        return None

    def loop_head_pace_vote(self) -> Optional[Tuple[int, int]]:
        return None

    def take_loop_head_pace_votes(self, votes: List[Optional[Tuple[int, int]]]) -> None:
        return None

    def pace_vote_columns(self) -> List[int]:
        return []

    def take_pace_vote_columns(self, rows) -> None:
        return None
