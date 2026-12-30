# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import datetime
import enum
import queue
import threading
import time
from typing import TYPE_CHECKING, Callable, Iterable, List, Literal, Optional

import numpy as np

from tensorrt_llm.bindings.executor import Request
from tensorrt_llm.disaggregated_params import get_local_request_id

from ..distributed import Distributed
from .llm_request import ExecutorRequest
from .request_utils import get_num_child_requests

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from .request_delivery import ResponseChannel

    _ResultWaiter = tuple[ResponseChannel, ActorHandle]

SHUTDOWN_REQUEST_ID = -1
CONTROL_REQUEST_ID = -2
# Sentinel request ids for profiling control. Rank 0 enqueues these
# items; ``RequestBroadcaster`` copies them to every TP/PP rank so the
# profile window applies on every PyExecutor, not just the leader.
PROFILE_START_REQUEST_ID = -3
PROFILE_STOP_REQUEST_ID = -4
PREFIX_LOAD_COMPLETION_REQUEST_ID = -5
# Rank 0 asks every rank to vote on draining the current benchmark stage.
BENCHMARK_STAGE_VOTE_REQUEST_ID = -6
REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID = -8
CONTEXT_TOKEN_CANCEL_REQUEST_ID = -7
# Shortest wait between two idle_tick calls in get_from_request_queue.
_MIN_IDLE_TICK_WAIT_S = 0.001


class RequestAdmissionState(enum.Enum):
    """Persistent request-admission state across engine sleep and wakeup."""

    RUNNING = "running"
    PARKING = "parking"
    PARKED = "parked"
    WAKING = "waking"
    FAILED = "failed"


@dataclasses.dataclass
class RequestQueueItem:
    id: int
    request: Optional[ExecutorRequest] = None
    _ = dataclasses.KW_ONLY
    child_req_ids: Optional[list] = None
    admission_id: Optional[int] = None
    locality_domain_id: Optional[int] = None
    is_canceled_request: bool = False
    cancel_admission_id: Optional[int] = None
    # A completed frontend result may no longer map its client identity to an
    # engine request. Resolve this only against retained CTX transfers.
    cancel_context_client_id: Optional[int] = None
    cancel_context_token: Optional[str] = None
    # Keep identity on the envelope: raw Python request fields are attached
    # after special-item handling on receiving ranks.
    context_cancellation_token: Optional[str] = None
    # Only meaningful for control requests. True = drain active/waiting
    # queues before firing the action. False = fire at the next scheduler
    # step boundary with in-flight requests still in the engine.
    # See ``PyExecutor.control_action``.
    control_requires_drain: bool = True
    control_id: Optional[str] = None
    control_strict_transfer_drain: bool = False
    control_handler: Optional[str] = None
    # Payload for profile-control items. Populated only when
    # ``is_profile_start_request`` is true; contains the ``output_dir``,
    # ``num_steps``, ``start_step``, and ``activities`` that every rank
    # applies when the broadcast reaches them.
    profile_config: Optional[dict] = None
    finished_prefix_load_ids: Optional[list[int]] = None
    # GEN admission ordering: rank-0 time.monotonic() at enqueue and the
    # original arrival on the same clock.
    admit_arrival: Optional[float] = None
    admit_orig_arrival: Optional[float] = None
    # Waiting-queue passes that left this request queued because its rank was full.
    admission_wait_iters: int = 0
    # The number of input token ids ``request`` carries (without the prefix a prompt-tail
    # transport left out), kept when it travels without them, and those ids on the rank
    # that owns such a request (see RequestBroadcaster).
    num_input_tokens: Optional[int] = None
    prompt_token_ids: Optional[np.ndarray] = None
    # When the broadcast skips prompt IDs, merge_helix_requests uses
    # num_input_tokens to reconstruct this rank's positions and placeholders.
    gen_skip_prompt: bool = False

    def __post_init__(self) -> None:
        # Normalize bound inputs before any queue, ADP, or broadcast handoff.
        if isinstance(self.request, Request):
            self.request = ExecutorRequest.adapt(self.request)

    @property
    def is_shutdown_request(self):
        return self.id == SHUTDOWN_REQUEST_ID

    @property
    def is_normal_request(self):
        return not (self.is_shutdown_request or self.is_canceled_request
                    or self.is_control_request or self.is_profile_start_request
                    or self.is_profile_stop_request
                    or self.is_prefix_load_completion_request
                    or self.is_benchmark_stage_vote_request
                    or self.is_request_id_retirement_vote_request)

    @property
    def is_prefix_load_completion_request(self):
        return self.id == PREFIX_LOAD_COMPLETION_REQUEST_ID

    @property
    def is_control_request(self):
        return self.id == CONTROL_REQUEST_ID

    @property
    def is_profile_start_request(self):
        return self.id == PROFILE_START_REQUEST_ID

    @property
    def is_profile_stop_request(self):
        return self.id == PROFILE_STOP_REQUEST_ID

    @property
    def is_benchmark_stage_vote_request(self):
        return self.id == BENCHMARK_STAGE_VOTE_REQUEST_ID

    @property
    def is_request_id_retirement_vote_request(self):
        return self.id == REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID


class ExecutorRequestQueue:
    """Admit requests and reserve their IDs until all sequences have retired."""

    def __init__(
        self,
        dist: Distributed,
        max_batch_size: int,
        enable_iter_perf_stats: bool,
        batch_wait_timeout_ms: float,
        stamp_admission_times: bool = False,
    ):
        self.dist = dist
        self._stamp_admission_times = None
        if stamp_admission_times:
            # Imported lazily: the scheduler package imports this module.
            from .scheduler.gen_admission_queue import \
                stamp_admission_times as _stamp
            self._stamp_admission_times = _stamp
        self.request_queue: queue.Queue[RequestQueueItem] = queue.Queue()
        self.max_batch_size = max_batch_size
        self.enqueue_lock = threading.Lock()
        self.next_request_id = max_batch_size
        self.enable_iter_perf_stats = enable_iter_perf_stats
        self.start_times = {}
        self._inflight_request_ids: set[int] = set()
        self._dispatched_request_ids: set[int] = set()
        self._remaining_request_ids: dict[int, set[int]] = {}
        self._parent_request_ids: dict[int, int] = {}
        self._next_admission_id = 0
        self._admission_ids: dict[int, tuple[int, int | None]] = {}
        self.active = True
        self.admission_state = RequestAdmissionState.RUNNING
        self._admission_failure_reason: Literal["checkpoint",
                                                "sleep_wakeup"] | None = None
        self._pending_sleep_tags: frozenset[str] = frozenset()
        self._parked_tags: frozenset[str] = frozenset()
        self._pending_wakeup_tags: frozenset[str] = frozenset()
        self._checkpoint_session: Optional[str] = None
        self._checkpoint_validation_token: Optional[str] = None
        self.batch_wait_timeout_ms = batch_wait_timeout_ms
        # Optional predicate: when it returns True on a non-blocking fetch, the
        # batch_wait_timeout_ms wait for more requests is skipped.
        self.skip_batch_wait_when: Optional[Callable[[], bool]] = None

    def close_checkpoint_admission(self, session: str) -> None:
        """Latch public admission independently of memory sleep/wakeup.

        Args:
            session: Nonempty source or restore session owning the gate.

        Raises:
            ValueError: If the session is empty.
            RuntimeError: If another session already owns the gate.
        """
        if not session:
            raise ValueError("Checkpoint session must not be empty.")
        with self.enqueue_lock:
            if self.admission_state is not RequestAdmissionState.RUNNING:
                raise RuntimeError(
                    "Checkpoint requires resident, running memory.")
            if self._checkpoint_session not in (None, session):
                raise RuntimeError("Another checkpoint session owns admission.")
            self._checkpoint_session = session

    def bind_checkpoint_restore(self, source_session: str,
                                restore_session: str) -> None:
        """Replace captured gate ownership with a fresh restore session.

        Args:
            source_session: Session stored in the captured worker.
            restore_session: Fresh destination session supplied outside the image.

        Raises:
            ValueError: If the destination does not have a fresh identity.
            RuntimeError: If the source does not own the closed gate.
        """
        if not restore_session or source_session == restore_session:
            raise ValueError("Restore requires a fresh checkpoint session.")
        with self.enqueue_lock:
            if self._checkpoint_session != source_session:
                raise RuntimeError("Stale checkpoint source session.")
            self._checkpoint_session = restore_session
            self._checkpoint_validation_token = None

    def set_checkpoint_validation(self, session: str,
                                  token: Optional[str]) -> None:
        """Allow one private validation request without opening public admission.

        Args:
            session: Current owner of the closed gate.
            token: Unpredictable one-use token, or None to retire the allowance.

        Raises:
            RuntimeError: If the session does not own the gate.
            ValueError: If an empty token is supplied.
        """
        if token is not None and not token:
            raise ValueError("Validation token must not be empty.")
        with self.enqueue_lock:
            if self._checkpoint_session != session:
                raise RuntimeError("Stale checkpoint validation session.")
            self._checkpoint_validation_token = token

    def open_checkpoint_admission(self, session: str) -> None:
        """Release the gate after its owner has validated the complete cohort.

        Args:
            session: Validated restore session owning the gate.

        Raises:
            RuntimeError: If identity, memory state, or validation is incomplete.
        """
        with self.enqueue_lock:
            if self._checkpoint_session != session:
                raise RuntimeError("Stale checkpoint activation session.")
            if (self.admission_state is not RequestAdmissionState.RUNNING
                    or self._checkpoint_validation_token is not None):
                raise RuntimeError(
                    "Checkpoint activation requires usable memory "
                    "and retired private validation.")
            self._checkpoint_session = None

    def checkpoint_admission_closed(self) -> bool:
        """Return whether a checkpoint session still owns admission."""
        with self.enqueue_lock:
            return self._checkpoint_session is not None

    def fail_checkpoint(self) -> None:
        """Revoke all admission atomically, including during restore rebinding."""
        with self.enqueue_lock:
            self.admission_state = RequestAdmissionState.FAILED
            if self._admission_failure_reason is None:
                self._admission_failure_reason = "checkpoint"
            self._checkpoint_validation_token = None

    def _transition_admission_state(
        self,
        expected: RequestAdmissionState,
        target: RequestAdmissionState,
    ) -> None:
        if self.admission_state is not expected:
            raise RuntimeError(
                "Invalid executor admission transition: "
                f"{self.admission_state.value} -> {target.value}; "
                f"expected {expected.value}")
        self.admission_state = target

    def begin_sleep_transition(self, tags: Iterable[str]) -> None:
        """Close admission before the executor starts draining for sleep."""
        with self.enqueue_lock:
            if self._checkpoint_session is not None:
                raise RuntimeError(
                    "Checkpoint owns the resident memory lifecycle.")
            sleep_tags = frozenset(tags)
            self._transition_admission_state(
                RequestAdmissionState.RUNNING,
                RequestAdmissionState.PARKING,
            )
            self._pending_sleep_tags = sleep_tags

    def complete_sleep_transition(self) -> None:
        """Publish PARKED only after every rank has completed sleep."""
        with self.enqueue_lock:
            self._transition_admission_state(
                RequestAdmissionState.PARKING,
                RequestAdmissionState.PARKED,
            )
            self._parked_tags = self._pending_sleep_tags
            self._pending_sleep_tags = frozenset()

    def abort_sleep_transition(self) -> None:
        """Reopen admission after a recoverable pre-mutation sleep failure."""
        with self.enqueue_lock:
            if self.admission_state is RequestAdmissionState.FAILED:
                return
            self._transition_admission_state(
                RequestAdmissionState.PARKING,
                RequestAdmissionState.RUNNING,
            )
            self._pending_sleep_tags = frozenset()

    def begin_wakeup_transition(self, tags: Iterable[str]) -> None:
        """Keep admission closed while parked resources are restored."""
        with self.enqueue_lock:
            wakeup_tags = frozenset(tags)
            self._transition_admission_state(
                RequestAdmissionState.PARKED,
                RequestAdmissionState.WAKING,
            )
            self._pending_wakeup_tags = wakeup_tags

    def complete_wakeup_transition(self) -> None:
        """Reopen admission only after all originally parked tags are restored."""
        with self.enqueue_lock:
            remaining_tags = self._parked_tags - self._pending_wakeup_tags
            target = RequestAdmissionState.PARKED
            if not remaining_tags:
                target = RequestAdmissionState.RUNNING
            self._transition_admission_state(RequestAdmissionState.WAKING,
                                             target)
            self._parked_tags = remaining_tags
            self._pending_wakeup_tags = frozenset()

    def abort_wakeup_transition(self) -> None:
        """Return to PARKED after a recoverable pre-mutation wakeup failure."""
        with self.enqueue_lock:
            if self.admission_state is RequestAdmissionState.FAILED:
                return
            self._transition_admission_state(
                RequestAdmissionState.WAKING,
                RequestAdmissionState.PARKED,
            )
            self._pending_wakeup_tags = frozenset()

    def fail_sleep_wakeup_transition(self) -> None:
        """Permanently close admission after sleep/wakeup may have mutated state."""
        with self.enqueue_lock:
            self.admission_state = RequestAdmissionState.FAILED
            if self._admission_failure_reason is None:
                self._admission_failure_reason = "sleep_wakeup"

    def get_memory_status(
        self
    ) -> tuple[RequestAdmissionState, frozenset[str],
               Literal["checkpoint", "sleep_wakeup"] | None]:
        """Return admission state, parked tags and the first failure category.

        Returns:
            Atomic memory status, including None before admission fails.
        """
        with self.enqueue_lock:
            return (self.admission_state, self._parked_tags,
                    self._admission_failure_reason)

    def get_admission_state(self) -> RequestAdmissionState:
        with self.enqueue_lock:
            return self.admission_state

    def _generate_child_request_ids(
            self, request: ExecutorRequest,
            reserve_local_id: Callable[[], int]) -> List[int] | None:
        """Stage child IDs using the batch's local allocator."""
        num_children = get_num_child_requests(request)
        return ([reserve_local_id()
                 for _ in range(num_children)] if num_children > 0 else None)

    def _enqueue_impl(
        self,
        requests: Iterable[ExecutorRequest],
        *,
        waiter: "_ResultWaiter | None" = None,
    ) -> list[int]:
        with self.enqueue_lock:
            assert self.active, "PyExecutor has already been shutdown."
            if self.admission_state is not RequestAdmissionState.RUNNING:
                reason = (f" ({self._admission_failure_reason})"
                          if self._admission_failure_reason else "")
                raise RuntimeError(
                    "Cannot enqueue requests while executor admission is "
                    f"{self.admission_state.value}{reason}")
            if self._checkpoint_session is not None:
                requests = list(requests)
                if (len(requests) != 1
                        or self._checkpoint_validation_token is None or getattr(
                            requests[0], "py_checkpoint_validation_token",
                            None) != self._checkpoint_validation_token):
                    raise RuntimeError("Checkpoint lifecycle has closed "
                                       "public request admission.")
                self._checkpoint_validation_token = None
            start_time = time.time()
            requests = list(requests)
            staged_ids: set[int] = set()
            supplied_ids: list[Optional[int]] = []
            for request in requests:
                supplied_id = request.disagg_request_id if request else None
                if supplied_id is not None:
                    if (isinstance(supplied_id, bool)
                            or not isinstance(supplied_id, int)
                            or supplied_id < 0):
                        raise ValueError(
                            "disagg_request_id must be a non-negative integer")
                    if supplied_id == 0:
                        supplied_id = None
                if supplied_id is not None:
                    if (supplied_id in self._inflight_request_ids
                            or supplied_id in staged_ids):
                        raise ValueError("disagg_request_id is already in use")
                    staged_ids.add(supplied_id)
                supplied_ids.append(supplied_id)

            next_request_id = self.next_request_id
            next_admission_id = self._next_admission_id
            staged_start_times = {}
            items = []

            def reserve_local_id() -> int:
                nonlocal next_request_id
                while (next_request_id in self._inflight_request_ids
                       or next_request_id in staged_ids):
                    next_request_id = get_local_request_id(next_request_id)
                request_id = next_request_id
                next_request_id = get_local_request_id(request_id)
                staged_ids.add(request_id)
                return request_id

            for request, supplied_id in zip(requests, supplied_ids):
                req_id = supplied_id if supplied_id is not None else reserve_local_id(
                )
                if self.enable_iter_perf_stats:
                    staged_start_times[req_id] = start_time
                child_req_ids = self._generate_child_request_ids(
                    request, reserve_local_id)
                if self.enable_iter_perf_stats:
                    for child_id in child_req_ids or ():
                        staged_start_times[child_id] = time.time()

                params = getattr(request, "py_disaggregated_params", None)
                item = RequestQueueItem(
                    req_id,
                    request,
                    child_req_ids=child_req_ids,
                    admission_id=next_admission_id,
                    num_input_tokens=request.num_input_tokens,
                    context_cancellation_token=getattr(
                        params, "context_cancellation_token", None))
                next_admission_id += 1
                if self._stamp_admission_times is not None:
                    self._stamp_admission_times(item, time.monotonic())
                items.append(item)

            self.next_request_id = next_request_id
            self._next_admission_id = next_admission_id
            self._inflight_request_ids.update(staged_ids)
            self.start_times.update(staged_start_times)
            for index, item in enumerate(items):
                self._admission_ids[item.id] = (item.admission_id,
                                                item.request.client_id)
                self._remaining_request_ids[item.id] = {
                    item.id, *(item.child_req_ids or ())
                }
                for child_id in item.child_req_ids or ():
                    self._parent_request_ids[child_id] = item.id
                try:
                    if waiter is not None:
                        channel, result_wait_queue = waiter
                        channel.register([item.id], result_wait_queue)
                    self.request_queue.put(item)
                except BaseException:
                    if waiter is not None:
                        waiter[0].release(item.id)
                    for unqueued in items[index:]:
                        self._inflight_request_ids.discard(unqueued.id)
                        self.start_times.pop(unqueued.id, None)
                        self._admission_ids.pop(unqueued.id, None)
                        self._remaining_request_ids.pop(unqueued.id, None)
                        for child_id in unqueued.child_req_ids or ():
                            self._inflight_request_ids.discard(child_id)
                            self.start_times.pop(child_id, None)
                            self._parent_request_ids.pop(child_id, None)
                    raise
        return [item.id for item in items]

    def release_request_id(
            self,
            request_id: int,
            parent_request_id: Optional[int] = None,
            *,
            response_channel: Optional["ResponseChannel"] = None
    ) -> Optional[int]:
        """Retire one sequence ID on the admitting rank after its last use.

        The parent remains reserved until all its children have retired.
        Unknown IDs and repeated retirements for the same admission are ignored.
        Callers must suppress stale retirements after an ID is reused; this
        queue cannot distinguish two admissions by their numeric ID alone.

        Args:
            request_id: ID of the sequence that has finished.
            parent_request_id: Parent ID when retiring a child from another
                rank; omit it for a parent or when this queue knows the child.
            response_channel: Release the parent's route before the final ID
                reservation is removed, while admission still holds the lock.

        Returns:
            The parent ID if its last sequence retired, otherwise None.
        """
        with self.enqueue_lock:
            parent_id = (self._parent_request_ids.get(request_id, request_id)
                         if parent_request_id is None else parent_request_id)
            remaining = self._remaining_request_ids.get(parent_id)
            if remaining is None or request_id not in remaining:
                return
            if len(remaining) == 1 and response_channel is not None:
                response_channel.release(parent_id)
            remaining.remove(request_id)
            if request_id != parent_id:
                self._inflight_request_ids.discard(request_id)
                self._parent_request_ids.pop(request_id, None)
            if not remaining:
                self._remaining_request_ids.pop(parent_id)
                self._inflight_request_ids.discard(parent_id)
                self._dispatched_request_ids.discard(parent_id)
                self._admission_ids.pop(parent_id, None)
                return parent_id

    def release_remaining_request_ids_at_shutdown(self) -> set[int]:
        """Discard outstanding reservations once the executor has stopped.

        Returns:
            IDs whose registered response routes also need to be released.
        """
        with self.enqueue_lock:
            if self.active:
                raise RuntimeError("Cannot release request IDs before shutdown")
            remaining_ids = self._inflight_request_ids.copy()
            self._inflight_request_ids.clear()
            self._dispatched_request_ids.clear()
            self._remaining_request_ids.clear()
            self._parent_request_ids.clear()
            self._admission_ids.clear()
            return remaining_ids

    def enqueue_requests(
        self,
        requests: list[ExecutorRequest],
        *,
        waiter: "_ResultWaiter | None" = None,
    ) -> list[int]:
        """Queue requests and return their ids in order.

        If an insertion fails, earlier requests stay queued and keep their registrations.

        Args:
            requests: Requests to admit.
            waiter: Response channel and Ray result queue for each request.
        """
        return self._enqueue_impl(requests, waiter=waiter)

    def enqueue_request(
        self,
        request: ExecutorRequest,
        *,
        waiter: "_ResultWaiter | None" = None,
    ) -> int:
        """Queue one request and return its id.

        Args:
            request: Request to admit.
            waiter: Response channel and Ray result queue for the request.
        """
        return self._enqueue_impl([request], waiter=waiter)[0]

    def matches_admission(self, request_id: int, admission_id: int) -> bool:
        with self.enqueue_lock:
            owner = self._admission_ids.get(request_id)
            return owner is not None and owner[0] == admission_id

    def enqueue_cancel_request(
            self,
            req_id: int,
            *,
            expected_client_id: int | None = None) -> Optional[int]:
        with self.enqueue_lock:
            if not self._can_enqueue_cancellation():
                return None
            parent_id = self._parent_request_ids.get(req_id, req_id)
            owner = self._admission_ids.get(parent_id)
            if expected_client_id is not None and (owner is None or owner[1]
                                                   != expected_client_id):
                return None
            admission_id = owner[0] if owner is not None else None
            self.request_queue.put(
                RequestQueueItem(req_id,
                                 is_canceled_request=True,
                                 cancel_admission_id=admission_id))
            return admission_id

    def enqueue_context_transfer_cancel(self, client_id: int) -> None:
        """Queue a late CTX cancellation in the client-ID namespace.

        Args:
            client_id: Original frontend identity, not an executor request ID.
        """
        with self.enqueue_lock:
            if not self._can_enqueue_cancellation():
                return
            self.request_queue.put(
                RequestQueueItem(client_id,
                                 is_canceled_request=True,
                                 cancel_context_client_id=client_id))

    def pending_cancellation_ids(self) -> set[int]:
        """Inspect cancellation sentinels without consuming queued requests."""
        with self.request_queue.mutex:
            return {
                item.id
                for item in self.request_queue.queue
                if item.is_canceled_request and item.cancel_context_client_id is
                None and item.cancel_context_token is None
            }

    def has_pending_non_cancellation_requests(self) -> bool:
        """Check for executable work; late cancellation needs no retained KV owner."""
        with self.request_queue.mutex:
            return any(not item.is_canceled_request
                       for item in self.request_queue.queue)

    def enqueue_context_token_cancel(self, token: str) -> bool:
        """Queue cancellation of one authenticated context request instance.

        Args:
            token: The worker-validated, single-use admission identity.

        Returns:
            Whether intent was queued, not whether the worker handled it or
            physical access ended.
        """
        with self.enqueue_lock:
            if not self._can_enqueue_cancellation():
                return False
            self.request_queue.put(
                RequestQueueItem(CONTEXT_TOKEN_CANCEL_REQUEST_ID,
                                 is_canceled_request=True,
                                 cancel_context_token=token))
            return True

    def enqueue_control_request(self,
                                drain: bool = True,
                                control_id: Optional[str] = None,
                                checkpoint_session: Optional[str] = None,
                                *,
                                strict_transfer_drain: bool = False,
                                handler: Optional[str] = None) -> None:
        """Enqueue a control-action sentinel. See ``PyExecutor.control_action``."""
        with self.enqueue_lock:
            if self._checkpoint_session != checkpoint_session:
                raise RuntimeError(
                    "Checkpoint owns the scheduler control boundary.")
            if handler == "forward_hot_reload" and (not self.active
                                                    or self.dist.rank != 0):
                raise RuntimeError(
                    "Cannot enqueue forward hot reload control request on inactive or non-leader queue."
                )
            self.request_queue.put(
                RequestQueueItem(
                    id=CONTROL_REQUEST_ID,
                    control_requires_drain=drain,
                    control_id=control_id,
                    control_strict_transfer_drain=strict_transfer_drain,
                    control_handler=handler,
                ))

    def enqueue_profile_start_request(self, profile_config: dict):
        """Enqueue a profile-start control item that is broadcasted to
        every TP/PP rank via ``RequestBroadcaster`` so all PyExecutor
        instances apply the window in lockstep (not just the leader)."""
        with self.enqueue_lock:
            if self._checkpoint_session is not None:
                raise RuntimeError(
                    "Profiling is unavailable during checkpoint operations.")
            self.request_queue.put(
                RequestQueueItem(id=PROFILE_START_REQUEST_ID,
                                 profile_config=profile_config))

    def enqueue_profile_stop_request(self):
        """Enqueue a profile-stop control item. Broadcasted to every rank."""
        with self.enqueue_lock:
            if self._checkpoint_session is not None:
                raise RuntimeError(
                    "Profiling is unavailable during checkpoint operations.")
            self.request_queue.put(RequestQueueItem(id=PROFILE_STOP_REQUEST_ID))

    def enqueue_benchmark_stage_vote_request(self):
        """Enqueue a stage-drain vote item. Broadcasted to every rank."""
        with self.enqueue_lock:
            self.request_queue.put(
                RequestQueueItem(id=BENCHMARK_STAGE_VOTE_REQUEST_ID))

    def close_admission(self) -> None:
        """Reject new work while the executor drains queued requests."""
        with self.enqueue_lock:
            self.active = False

    def enqueue_shutdown_request(self):
        with self.enqueue_lock:
            self.active = False
            self.request_queue.put(RequestQueueItem(SHUTDOWN_REQUEST_ID))

    def can_enqueue_request(self) -> bool:
        with self.enqueue_lock:
            return (self.active and self.dist.rank == 0
                    and self.admission_state is RequestAdmissionState.RUNNING
                    and self._checkpoint_session is None)

    def can_enqueue_control_request(self) -> bool:
        """Return whether rank zero can enqueue shutdown/control sentinels."""
        with self.enqueue_lock:
            return self.active and self.dist.rank == 0

    def _can_enqueue_cancellation(self) -> bool:
        # The caller holds enqueue_lock, including the enqueue-time recheck.
        return (self.active and self.dist.rank == 0
                and self.admission_state in (RequestAdmissionState.RUNNING,
                                             RequestAdmissionState.PARKING))

    def can_enqueue_cancellation(self) -> bool:
        """Allow cancellation of existing work while admission drains for sleep."""
        with self.enqueue_lock:
            return self._can_enqueue_cancellation()

    def get_from_request_queue(
        self,
        timeout: Optional[datetime.timedelta],
        *,
        wait_for_batch: bool = True,
        wait_for_batch_if_empty: bool = True,
        idle_tick: Optional[Callable[[],
                                     float]] = None) -> List[RequestQueueItem]:
        """Fetch requests from the queue with optional timeout.

        Args:
            timeout: Optional timeout for waiting on queue.
            wait_for_batch: Whether to wait for additional items to fill a batch.
            wait_for_batch_if_empty: Whether to begin batch filling without an initial item.
            idle_tick: Optional callback used while blocked on an empty queue.
                It runs before each wait and returns the seconds until it
                should run again, so the caller can do periodic local work
                (idle heartbeats) without ending the wait. ``timeout`` still
                bounds the whole wait.

        Returns:
            List of RequestQueueItem fetched from the queue.
        """
        items = []
        timeout_secs = timeout.total_seconds() if timeout is not None else None

        try:
            if self.request_queue.empty() and (timeout_secs is None
                                               or timeout_secs > 0):
                # if queue is empty and want to wait, wait
                if idle_tick is None:
                    items.append(self.request_queue.get(timeout=timeout_secs))
                else:
                    items.append(
                        self._get_between_idle_ticks(timeout_secs, idle_tick))
            else:
                # if not empty or don't want to wait, just return all items in queue
                while True:
                    queue_item = self.request_queue.get_nowait()
                    items.append(queue_item)
        except queue.Empty:
            pass

        if (not wait_for_batch or self.batch_wait_timeout_ms == 0
                or (not items and not wait_for_batch_if_empty)):
            return items

        # A non-blocking fetch returns what the queue holds when the caller
        # already has work for its next step.
        if (timeout_secs is not None and timeout_secs <= 0
                and self.skip_batch_wait_when is not None
                and self.skip_batch_wait_when()):
            return items

        if len(items) >= self.max_batch_size:
            return items

        deadline = time.monotonic() + self.batch_wait_timeout_ms / 1000.0
        while len(items) < self.max_batch_size:
            remaining_timeout = deadline - time.monotonic()

            if remaining_timeout <= 0:
                break

            try:
                item = self.request_queue.get(timeout=remaining_timeout)
                items.append(item)
            except queue.Empty:
                break

        return items

    def _get_between_idle_ticks(
            self, timeout_secs: Optional[float],
            idle_tick: Callable[[], float]) -> RequestQueueItem:
        """Block on the queue, running ``idle_tick`` between waits.

        Raises:
            queue.Empty: ``timeout_secs`` elapsed with no item, like get().
        """
        deadline = (None if timeout_secs is None else time.monotonic() +
                    timeout_secs)
        while True:
            # The floor keeps a misbehaving callback from spinning this loop.
            wait = max(idle_tick(), _MIN_IDLE_TICK_WAIT_S)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                wait = min(wait, remaining)
            try:
                return self.request_queue.get(timeout=wait)
            except queue.Empty:
                continue

    def get_request_queue_size(self) -> int:
        return self.request_queue.qsize()

    def mark_dispatched_request_ids(self,
                                    items: List[RequestQueueItem]) -> None:
        """Record admissions accepted for distribution to execution ranks.

        Args:
            items: Intake items accepted before waiting-queue publication.
        """
        with self.enqueue_lock:
            self._dispatched_request_ids.update(
                item.id for item in items if item.is_normal_request
                and item.id in self._remaining_request_ids)

    def has_dispatched_request_ids(self) -> bool:
        """Whether a dispatched admission still owns an ID."""
        with self.enqueue_lock:
            return bool(self._dispatched_request_ids)

    def get_request_queue(self) -> queue.Queue[RequestQueueItem]:
        return self.request_queue

    def calculate_queue_latency(self, request_items: List[RequestQueueItem],
                                now: float) -> float:
        if not self.enable_iter_perf_stats:
            return 0.0

        total_latency = 0.0

        for req_item in request_items:
            # Handle parent request
            if req_item.id in self.start_times:
                total_latency += now - self.start_times.pop(req_item.id)

            # Handle child requests
            if req_item.child_req_ids:
                for child_id in req_item.child_req_ids:
                    if child_id in self.start_times:
                        total_latency += now - self.start_times.pop(child_id)

        return total_latency
