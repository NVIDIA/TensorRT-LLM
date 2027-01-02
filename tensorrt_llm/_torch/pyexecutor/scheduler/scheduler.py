# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request schedulers used by the PyTorch executor."""

import dataclasses
import inspect
from abc import ABC, abstractmethod
from collections import namedtuple
from collections.abc import Hashable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeAlias, TypeVar, cast

import torch

from tensorrt_llm.bindings import internal as tb_internal
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy
from tensorrt_llm.logger import logger

from ...tensor_lru_cache import CacheAcquireResult, TensorLRUCache

# Assuming these imports exist in your environment
from ..llm_request import (
    LlmRequest,
    LlmRequestState,
    MultimodalEncoderRequestState,
    get_mm_context_chunk_start,
    get_mm_items_for_chunk,
    get_mm_pending_items,
    make_mm_encoder_transient_cache_key,
    release_consumed_mm_items,
)

if TYPE_CHECKING:
    from ...disaggregation.orchestration.admission import DisaggTransferAdmissionController
    from ...disaggregation.orchestration.transfer_manager import AsyncTransferManager


RequestList = list[LlmRequest]
PrefixReuseSummary: TypeAlias = tb_internal.batch_manager.PrefixReuseSummary
PrefixSummaryCache: TypeAlias = dict[int, PrefixReuseSummary]
# Radix-tree key returned by `PrefixReuseSummary.first_new_block`. Used only as a
# hashable set element, so the mock KV manager in the unit tests substitutes a
# plain tuple; the alias documents the production type.
BlockKey: TypeAlias = tb_internal.batch_manager.BlockKey
T = TypeVar("T")


def _zero_prefix_reuse_summary() -> PrefixReuseSummary:
    return tb_internal.batch_manager.PrefixReuseSummary()


def _call_with_optional_summary(
    fn: Callable[..., T],
    *args: Any,
    cached_summary: Optional[PrefixReuseSummary] = None,
) -> T:
    """Call ``fn(*args)`` and, if supported, pass ``cached_summary`` as a kwarg.

    The nanobind binding for ``get_remaining_blocks_to_completion`` and
    ``get_needed_blocks_one_step`` accepts ``cached_summary: PrefixReuseSummary | None = None``
    so the C++ side can skip a redundant radix-tree walk. Test mocks may not
    accept this kwarg yet; inspect the callable before passing it so real
    ``TypeError`` exceptions from inside ``fn`` are not hidden.
    """
    if cached_summary is None:
        return fn(*args)

    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, cached_summary=cached_summary)
    if not any(
        param.name == "cached_summary" or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    ):
        return fn(*args)
    return fn(*args, cached_summary=cached_summary)


class SchedulerOutput(
    namedtuple(
        "_SchedulerOutputBase",
        [
            "encoder_requests",
            "context_requests",
            "generation_requests",
            "paused_requests",
            "fitting_disagg_gen_init_requests",
            "num_fitting_requests",
            # Multimodal encoder scheduling outputs.
            "scheduled_mm_encoder_items",
            "recompute_paused_requests",
            "failed_requests",
        ],
    )
):
    """Scheduler result.

    The optional multimodal fields default to ``None``. The V2-only
    ``recompute_paused_requests`` defaults to a fresh empty list so existing
    V1 schedulers can keep constructing the original six-field output.
    ``failed_requests`` carries V2 admission failures for executor cleanup.
    """

    __slots__ = ()

    def __new__(
        cls,
        encoder_requests: RequestList,
        context_requests: RequestList,
        generation_requests: RequestList,
        paused_requests: RequestList,
        fitting_disagg_gen_init_requests: RequestList,
        num_fitting_requests: int,
        scheduled_mm_encoder_items: dict[int, list[int]] | None = None,
        recompute_paused_requests: RequestList | None = None,
        failed_requests: RequestList | None = None,
    ):
        return super(SchedulerOutput, cls).__new__(
            cls,
            encoder_requests,
            context_requests,
            generation_requests,
            paused_requests,
            fitting_disagg_gen_init_requests,
            num_fitting_requests,
            scheduled_mm_encoder_items,
            [] if recompute_paused_requests is None else recompute_paused_requests,
            [] if failed_requests is None else failed_requests,
        )


def is_decoder_context_request_waiting_for_encoder_output(req: LlmRequest) -> bool:
    """Return whether decoder-context scheduling is blocked on encoder output."""
    # The attribute is unset outside encoder-decoder models; read it before the state binding.
    ready_event = getattr(req, "py_encoder_output_ready_event", None)
    if ready_event is None or not req.is_context_init_state:
        return False
    return not ready_event.query()


def drop_decoder_context_requests_waiting_for_encoder_output(
    active_requests: RequestList,
) -> RequestList:
    """Drop ``CONTEXT_INIT`` requests whose encoder output is not ready yet."""
    filtered_requests: RequestList = []
    for req in active_requests:
        if is_decoder_context_request_waiting_for_encoder_output(req):
            logger.debug(
                "Skipping context request %s until encoder output is ready.",
                getattr(req, "py_request_id", req.request_id),
            )
            continue

        filtered_requests.append(req)

    return filtered_requests


def split_encoder_from_decoder_context_requests(
    requests: RequestList,
) -> tuple[RequestList, RequestList]:
    """Split scheduled encoder-init requests from decoder-context requests."""
    encoder_requests: RequestList = []
    context_requests: RequestList = []
    for req in requests:
        if req.is_encoder_init_state:
            encoder_requests.append(req)
        else:
            context_requests.append(req)
    return encoder_requests, context_requests


def _get_lora_task_id(req: LlmRequest):
    # C++ uses std::optional comparison where nullopt < any_value, so
    # requests without LoRA (nullopt) should come first.
    lora_id = getattr(req, "lora_task_id", None)
    if lora_id is None:
        return (0, 0)
    return (1, lora_id)


def _is_midchunk_snapshot_point(req: LlmRequest, point: int) -> bool:
    """Whether the cache manager takes the snapshot at ``point`` inside a context step.

    The cache manager sets ``py_midchunk_snapshot_alignment`` when it can store
    a recurrent-state snapshot at a point inside the step, for the last
    snapshot point and only at that alignment relative to the step start.
    """
    alignment = getattr(req, "py_midchunk_snapshot_alignment", None)
    return (
        isinstance(alignment, int)
        and point < req.prompt_len
        and point == max(req.expect_snapshot_points)
        and (point - req.context_current_position) % alignment == 0
    )


def _is_midchunk_pass_point(req: LlmRequest, point: int) -> bool:
    """Whether a context step may pass the snapshot point ``point``.

    The cache manager sets ``py_midchunk_pass_point`` to a point (not the last
    one) whose snapshot it can take inside a context step. A step holds at
    most one such snapshot.
    """
    alignment = getattr(req, "py_midchunk_snapshot_alignment", None)
    return (
        isinstance(alignment, int)
        and point == getattr(req, "py_midchunk_pass_point", None)
        and point < req.prompt_len
        and (point - req.context_current_position) % alignment == 0
    )


def _get_forced_context_chunk_size(req: LlmRequest) -> int:
    later_points = sorted(
        point for point in req.expect_snapshot_points if point > req.context_current_position
    )
    if not later_points or _is_midchunk_snapshot_point(req, later_points[0]):
        return req.context_remaining_length
    next_point = later_points[0]
    if len(later_points) > 1 and _is_midchunk_pass_point(req, next_point):
        # The snapshot at the next point is taken inside the step, which ends
        # at the following point at the latest.
        next_point = later_points[1]
    next_position = min(next_point, req.prompt_len)
    return max(0, next_position - req.context_current_position)


def _is_forced_context_chunk_boundary(req: LlmRequest, chunk_size: int) -> bool:
    next_position = req.context_current_position + chunk_size
    return next_position >= req.prompt_len or next_position in req.expect_snapshot_points


class RemoteTailPhase(Enum):
    """Fleet-wide GEN admission for remote-tail attention DP."""

    NONE = "none"
    CONTEXT = "context"
    DECODE = "decode"
    MIXED = "mixed"


class ScheduledRequests:
    """Scheduled requests separated into disjoint sets.

    The reason for the separation is that requests are handled differently in different phases.
    For example,
    - encoder requests run on the encoder stack and never enter decoder forward.
    - context requests and generation requests execute different attention kernels.
    - only context requests that are at the last chunk and generation requests sample new tokens.
    """

    encoder_requests: RequestList
    """Requests that are in the encoder phase."""
    context_requests_chunking: RequestList
    """Requests that are in the middle of the context phase."""
    context_requests_last_chunk: RequestList
    """Requests that are in the last chunk of the context phase."""
    generation_requests: RequestList
    """Requests that are in the generation phase."""
    paused_requests: RequestList
    """Requests whose KV cache was suspended without resetting request state."""
    recompute_paused_requests: RequestList
    """Requests that must release resources and restart from context."""
    failed_requests: RequestList
    """Requests that must fail through the executor's request error path."""
    rejected_requests: list[tuple[LlmRequest, str]]
    """Per-request scheduler rejections (request, error message) drained from the scheduler."""
    added_inflight_req_ids: list[int]
    """Request ids this batch inserted into the executor's inflight set.

    Recorded by ``PyExecutor._add_inflight_ids`` so the paired
    ``_remove_inflight_ids`` erases exactly what was added. The batch is trimmed
    between the two calls -- ``ResourceManager.prepare_resources`` shrinks
    over-budget context chunks at its end, which can move a request out of
    ``context_requests_last_chunk`` -- so the ids are no longer derivable from
    the request lists at removal time.
    """
    scheduled_mm_encoder_items: dict[int, list[int]] | None
    """Maps a request id to the prompt-ordered indices of its multimodal items
    selected for encoder execution this iteration (only items whose encoder
    outputs are still missing). ``None`` when no items were scheduled."""
    paused_in_place_ids: frozenset[int]
    """Generation requests paused in place or displaced by a forced resume:
    left out of this batch, but their drafter state must be kept."""

    def __init__(self):
        self.attention_dp_phase: RemoteTailPhase | None = None
        self.is_attention_dp_phase_idle = False
        self.encoder_requests: RequestList = []
        self.context_requests_chunking: RequestList = []
        self.context_requests_last_chunk: RequestList = []
        self.generation_requests: RequestList = []
        self.paused_requests: RequestList = []
        self.recompute_paused_requests: RequestList = []
        self.failed_requests: RequestList = []
        self.rejected_requests: list[tuple[LlmRequest, str]] = []
        self.added_inflight_req_ids: list[int] = []
        # Widths before input preparation advances each request to the next step.
        self.gate_draft_lens: dict[int, int] | None = None
        # Uniform verification width from this batch's completed forward.
        self.gate_verify_draft_len: int = 0
        self.scheduled_mm_encoder_items: dict[int, list[int]] | None = None
        self.paused_in_place_ids: frozenset[int] = frozenset()

    @property
    def is_generation_only(self) -> bool:
        return self.num_context_requests == 0 and all(
            len(req.draft_tokens) == 0 for req in self.generation_requests
        )

    @property
    def can_run_cuda_graph(self) -> bool:
        return (
            self.num_context_requests == 0
            and self.attention_dp_phase is not RemoteTailPhase.CONTEXT
        )

    @property
    def batch_size(self) -> int:
        return self.num_context_requests + len(self.generation_requests)

    @property
    def num_encoder_requests(self) -> int:
        return len(self.encoder_requests)

    @property
    def num_context_requests(self) -> int:
        return len(self.context_requests_chunking) + len(self.context_requests_last_chunk)

    @property
    def num_generation_requests(self) -> int:
        return len(self.generation_requests)

    @property
    def context_requests(self) -> RequestList:
        return self.context_requests_chunking + self.context_requests_last_chunk

    def all_requests(self) -> RequestList:
        return self.context_requests + self.generation_requests

    def append_encoder_request(self, request: LlmRequest) -> None:
        self.encoder_requests.append(request)

    def append_context_request(self, request: LlmRequest) -> None:
        if request.is_last_context_chunk:
            self.context_requests_last_chunk.append(request)
        else:
            self.context_requests_chunking.append(request)

    def append_generation_request(self, request: LlmRequest) -> None:
        self.generation_requests.append(request)

    def reset_context_requests(self, context_requests: RequestList | None = None) -> None:
        context_requests = (
            context_requests if context_requests is not None else self.context_requests
        )
        self.context_requests_chunking = []
        self.context_requests_last_chunk = []
        for req in context_requests:
            self.append_context_request(req)


@dataclass(frozen=True)
class ContextChunk:
    """A proposed prompt window after actual KV reuse and recompute are resolved.

    The bounds are immutable for one scheduling pass. A consumer may shorten
    the request's chunk within this window, but must not extend it or infer
    its start from estimated prefix reuse.
    """

    request: LlmRequest
    start: int
    end: int

    @classmethod
    def from_request(cls, request: LlmRequest) -> "ContextChunk":
        """Snapshot an already prepared request's actual prompt window."""
        start = request.context_current_position
        return cls(request, start, min(request.prompt_len, start + request.context_chunk_size))


class RequestScheduler(ABC):
    @property
    @abstractmethod
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        """Return the half-open state range admitted to a forward batch."""
        raise NotImplementedError

    def is_request_in_schedulable_state(self, request: LlmRequest) -> bool:
        """Return whether request state permits admission to a forward batch."""
        if is_decoder_context_request_waiting_for_encoder_output(request):
            return False
        if request.state in (
            LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
            LlmRequestState.DISAGG_GENERATION_INIT,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        ):
            return False
        schedule_from, schedule_to = self.scheduling_state_range
        return schedule_from.value <= request.state_value < schedule_to.value

    @abstractmethod
    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        """
        :param active_requests: list of active requests, up to maximum number of sequences
        :param inflight_request_ids: set of request ids that are inflight (of all micro batches)
        :return: SchedulerOutput
        """
        # to be aligned with RequestScheduler::scheduleRequests in cpp/tensorrt_llm/batch_manager/requestScheduler.h
        raise NotImplementedError

    @abstractmethod
    def can_schedule(self, requests: RequestList) -> bool:
        """
        Check if current rank can schedule the requests.
        :param requests: list of requests to be scheduled
        :return: True if current rank can schedule the requests, False otherwise
        """
        raise NotImplementedError

    def release_context_admission(self, request: LlmRequest) -> None:
        """Undo the admission of a first-chunk context withheld from the batch.

        Only schedulers that allocate KV cache while scheduling have anything
        to release; the default is a no-op.
        """

    def set_transfer_held_requests(self, requests: RequestList) -> None:
        pass

    def take_lost_kv_requests(self) -> list[tuple[LlmRequest, str]]:
        """Requests the scheduler could not schedule, which the executor must
        fail one by one, with their error messages: requests whose KV pages a
        failed remote cache level took, requests whose completion no longer
        fits the KV cache, or unschedulable small-budget chunked contexts.
        """
        return []

    def set_disagg_transfer_admission_controller(self, controller) -> None:
        """Register the executor's disaggregated KV-transfer window
        (DisaggTransferAdmissionController), when it bounds admission.

        Only schedulers that allocate KV cache while scheduling use it, to skip
        the generation-init requests the window would defer; the default is a
        no-op.
        """

    def set_retiring_gen_receives_probe(self, probe: Callable[[], bool]) -> None:
        """Register a live probe for rank-local receive resources being retired.

        Only schedulers with transfer-aware deadlock detection use it; the
        default is a no-op.

        Args:
            probe: Whether cancelled receives still retain local resources.
        """

    def set_async_transfer_manager(self, mgr) -> None:
        """Register the executor's AsyncTransferManager, which owns the KV
        pages of finished disaggregated sends until they land.

        Only schedulers with transfer-aware deadlock detection use it; the
        default is a no-op.
        """

    @property
    def ctx_demote_uncached_tokens(self) -> int:
        """Long-prefill demotion threshold in uncached tokens; 0 (the default) when off."""
        return 0

    @property
    def uncharged_park_ids(self) -> frozenset[int]:
        """Ids of the context requests that the last pass admitted with a 0-token charge.

        Each one parks for an asynchronous KV connector load and leaves the batch
        before the forward pass. Only the KV cache manager V2 scheduler admits
        such requests; the default has none.
        """
        return frozenset()

    def take_decision_counters(self) -> tuple[int, int, int, int]:
        """Return and reset the holds since the last call: gen-init cap, gen-init transfer budget,
        decoder-tail hold passes, and requests whose final window was held."""
        return (0, 0, 0, 0)

    def set_adp_prefill_hold(self, hold: bool) -> None:
        """Hold Phase 2 context admission for the current scheduling pass."""

    def set_adp_prefill_cap(self, max_tokens: Optional[int]) -> None:
        """Cap Phase 2 context token budget for the current scheduling pass."""


@dataclass
class SerializableSchedulerOutput:
    """
    Serializable version of SchedulerOutput, used for sending schedule result to other ranks.

    Analogous to ScheduledRequests the lists are disjoint sets of request IDs.
    Need this class because LlmRequest is not serializable by pickle.
    """

    encoder_requests: list[int]  # request ids of encoder requests
    context_requests_chunking: list[int]  # request ids of context requests chunking
    context_requests_last_chunk: list[int]  # request ids of context requests last chunk
    generation_requests: list[int]  # request ids of generation requests
    paused_requests: list[int]  # request ids of paused requests
    fitting_disagg_gen_init_requests: list[
        int
    ]  # request ids of fitting disaggregated generation initialization requests
    num_fitting_requests: int  # number of fitting requests
    wait_for_disagg_gen_transfer_progress: bool = False
    # request id -> prompt-ordered indices of its MM items selected for
    # encoder execution this iteration
    scheduled_mm_encoder_items: dict[int, list[int]] | None = None
    recompute_paused_requests: list[int] = dataclasses.field(default_factory=list)
    """Request ids of recompute-paused requests."""
    failed_requests: list[int] = dataclasses.field(default_factory=list)
    """Requests whose resource admission stalled past the scheduler limit."""
    rejected_requests: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    """Per-request scheduler rejections (request_id, error message) from the scheduling rank."""

    @classmethod
    def from_scheduler_result(
        cls,
        scheduled_requests: ScheduledRequests,
        fitting_disagg_gen_init_requests: RequestList,
        num_fitting_requests: int,
        wait_for_disagg_gen_transfer_progress: bool = False,
    ) -> "SerializableSchedulerOutput":
        return cls(
            encoder_requests=[req.request_id for req in scheduled_requests.encoder_requests],
            context_requests_chunking=[
                req.request_id for req in scheduled_requests.context_requests_chunking
            ],
            context_requests_last_chunk=[
                req.request_id for req in scheduled_requests.context_requests_last_chunk
            ],
            generation_requests=[req.request_id for req in scheduled_requests.generation_requests],
            paused_requests=[req.request_id for req in scheduled_requests.paused_requests],
            fitting_disagg_gen_init_requests=[
                req.request_id for req in fitting_disagg_gen_init_requests
            ],
            num_fitting_requests=num_fitting_requests,
            wait_for_disagg_gen_transfer_progress=wait_for_disagg_gen_transfer_progress,
            scheduled_mm_encoder_items=scheduled_requests.scheduled_mm_encoder_items,
            recompute_paused_requests=[
                req.request_id for req in scheduled_requests.recompute_paused_requests
            ],
            failed_requests=[req.request_id for req in scheduled_requests.failed_requests],
            rejected_requests=[
                (req.request_id, msg) for req, msg in scheduled_requests.rejected_requests
            ],
        )

    def to_scheduler_result(
        self, active_requests: RequestList
    ) -> tuple[ScheduledRequests, RequestList, int]:
        id_to_request = {req.request_id: req for req in active_requests}
        scheduled_requests = ScheduledRequests()
        scheduled_requests.encoder_requests = [
            id_to_request[req_id] for req_id in self.encoder_requests
        ]
        scheduled_requests.context_requests_chunking = [
            id_to_request[req_id] for req_id in self.context_requests_chunking
        ]
        scheduled_requests.context_requests_last_chunk = [
            id_to_request[req_id] for req_id in self.context_requests_last_chunk
        ]
        scheduled_requests.generation_requests = [
            id_to_request[req_id] for req_id in self.generation_requests
        ]
        scheduled_requests.paused_requests = [
            id_to_request[req_id] for req_id in self.paused_requests
        ]
        scheduled_requests.scheduled_mm_encoder_items = self.scheduled_mm_encoder_items
        scheduled_requests.recompute_paused_requests = [
            id_to_request[req_id] for req_id in self.recompute_paused_requests
        ]
        scheduled_requests.failed_requests = [
            id_to_request[req_id] for req_id in self.failed_requests
        ]
        scheduled_requests.rejected_requests = [
            (req, msg)
            for req_id, msg in self.rejected_requests
            if (req := id_to_request.get(req_id)) is not None
        ]
        fitting_disagg_gen_init_requests = [
            id_to_request[req_id] for req_id in self.fitting_disagg_gen_init_requests
        ]
        return scheduled_requests, fitting_disagg_gen_init_requests, self.num_fitting_requests


class CapacityScheduler(ABC):
    @abstractmethod
    def schedule_request(
        self, active_requests: RequestList
    ) -> tuple[list[LlmRequest], list[LlmRequest], list[LlmRequest]]:
        """
        :param active_requests: list of active requests, up to maximum number of sequences
        :return: (scheduledRequests, pausedRequests)
        """
        # to be aligned with CapacityScheduler::scheduleRequests in cpp/tensorrt_llm/batch_manager/capacityScheduler.h
        raise NotImplementedError


class BindCapacityScheduler(CapacityScheduler):
    def __init__(
        self,
        max_num_requests: int,
        kv_cache_manager: object | None,
        peft_cache_manager: tb_internal.batch_manager.PeftCacheManager | None,
        scheduler_policy: CapacitySchedulerPolicy = CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        *,
        cross_kv_cache_manager: object | None = None,
        two_step_lookahead: bool = False,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        enable_prefix_aware_scheduling: bool = True,
    ) -> None:
        """C++-bound capacity scheduler wrapper.

        ``cross_kv_cache_manager`` enables encoder-decoder dual-pool
        scheduling.  When provided, callers should also pass
        ``no_schedule_until_state=LlmRequestState.ENCODER_INIT`` so the
        scheduler admits requests already in ``ENCODER_INIT`` for the
        encoder loop.  The C++ ``CapacityScheduler`` already accepts a
        cross manager in its ``__call__`` (legacy enc-dec relies on this);
        the Python wrapper just widens its signature to expose it.
        """
        super(BindCapacityScheduler, self).__init__()
        self.kv_cache_manager = kv_cache_manager
        self.peft_cache_manager = peft_cache_manager
        self.cross_kv_cache_manager = cross_kv_cache_manager

        self.impl = tb_internal.algorithms.CapacityScheduler(
            max_num_requests=max_num_requests,
            capacity_scheduler_policy=scheduler_policy._to_pybind(),
            has_kv_cache_manager=kv_cache_manager is not None,
            two_step_lookahead=two_step_lookahead,
            no_schedule_until_state=no_schedule_until_state,
            no_schedule_after_state=LlmRequestState.GENERATION_COMPLETE,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
        )

    def schedule_request(
        self, active_requests: RequestList
    ) -> tuple[list[LlmRequest], list[LlmRequest], list[LlmRequest]]:
        return self.impl(
            active_requests,
            self.kv_cache_manager,
            self.peft_cache_manager,
            self.cross_kv_cache_manager,
        )


class MicroBatchScheduler(ABC):
    max_num_tokens: Optional[int] = None
    chunk_unit_size: Optional[int] = None
    no_schedule_until_state: LlmRequestState
    no_schedule_after_state: LlmRequestState

    @abstractmethod
    def schedule(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> tuple[list[LlmRequest], list[LlmRequest], list[LlmRequest]]:
        """
        :param active_requests: list of active requests, up to maximum number of sequences
        :param inflight_request_ids: set of request ids that are inflight (of all micro batches)
        :return: (encoderRequests, contextRequests, generationRequests)
        """
        # to be aligned with MicroBatchScheduler::scheduleRequests
        # in cpp/tensorrt_llm/batch_manager/microBatchScheduler.h
        raise NotImplementedError


class BindMicroBatchScheduler(MicroBatchScheduler):
    def __init__(
        self,
        max_batch_size: int,
        max_num_tokens: int = None,
        ctx_chunk_config: Optional[tuple[ContextChunkingPolicy, int]] = None,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        no_schedule_after_state: LlmRequestState = LlmRequestState.GENERATION_TO_COMPLETE,
    ) -> None:
        super(BindMicroBatchScheduler, self).__init__()
        self.max_batch_size = max_batch_size
        self.max_num_tokens = max_num_tokens
        self.ctx_chunk_config = ctx_chunk_config
        self.chunk_unit_size: Optional[int] = (
            ctx_chunk_config[1] if ctx_chunk_config is not None else None
        )
        self.no_schedule_until_state = no_schedule_until_state
        self.no_schedule_after_state = no_schedule_after_state

        ctx_chunk_config_cpp = None
        if ctx_chunk_config is not None:
            _check_forced_chunk_context_limit(
                ctx_chunk_config[0], ctx_chunk_config[1], max_num_tokens
            )
            ctx_chunk_config_cpp = tb_internal.batch_manager.ContextChunkingConfig(
                ctx_chunk_config[0]._to_pybind(), ctx_chunk_config[1]
            )

        self.impl = tb_internal.algorithms.MicroBatchScheduler(
            ctx_chunk_config=ctx_chunk_config_cpp,
            max_context_length=max_num_tokens,
            no_schedule_until_state=no_schedule_until_state,
            no_schedule_after_state=no_schedule_after_state,
        )

    def schedule(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> tuple[list[LlmRequest], list[LlmRequest], list[LlmRequest]]:
        encoder_or_context_requests, generation_requests = self.impl(
            active_requests, inflight_request_ids, self.max_batch_size, self.max_num_tokens
        )
        # Convert from binding type RequestVector to list[LlmRequest],
        # so Python fields on LlmRequest won't be stripped away.
        encoder_requests, context_requests = split_encoder_from_decoder_context_requests(
            list(encoder_or_context_requests)
        )
        return encoder_requests, context_requests, list(generation_requests)


def _filter_unschedulable_chunked_contexts(
    fitting_requests: RequestList,
    inflight_request_ids: set[int],
    micro_batch_scheduler: MicroBatchScheduler,
) -> tuple[RequestList, list[tuple[LlmRequest, str]]]:
    """Drop context requests that cannot advance when max_num_tokens < chunk_unit_size."""
    if not isinstance(micro_batch_scheduler, (BindMicroBatchScheduler, PyMicroBatchScheduler)):
        return fitting_requests, []
    max_num_tokens = micro_batch_scheduler.max_num_tokens
    chunk_unit_size = micro_batch_scheduler.chunk_unit_size
    if (
        max_num_tokens is None
        or chunk_unit_size is None
        or chunk_unit_size <= 0
        or max_num_tokens >= chunk_unit_size
    ):
        return fitting_requests, []

    kept: list[LlmRequest] = []
    rejected: list[tuple[LlmRequest, str]] = []
    for req in fitting_requests:
        if req.request_id not in inflight_request_ids and req.is_context_init_state:
            compute_cost = _context_compute_tokens(req, req.context_remaining_length)
            if compute_cost > max_num_tokens:
                error_msg = (
                    f"Chunked context request {req.request_id} requires {compute_cost} "
                    f"uncached tokens, which exceeds max_num_tokens ({max_num_tokens}) while "
                    f"context chunk_unit_size ({chunk_unit_size}) is larger than max_num_tokens "
                    "and cannot form a non-empty chunk."
                )
                logger.error(f"[Scheduler] Failing request {req.request_id}: {error_msg}")
                rejected.append((req, error_msg))
                continue
        kept.append(req)
    return kept, rejected


class SimpleScheduler(RequestScheduler):
    def __init__(
        self, capacity_scheduler: CapacityScheduler, micro_batch_scheduler: MicroBatchScheduler
    ):
        super(SimpleScheduler, self).__init__()
        self.capacity_scheduler = capacity_scheduler
        self.micro_batch_scheduler = micro_batch_scheduler
        self._rejected_requests: list[tuple[LlmRequest, str]] = []

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return (
            self.micro_batch_scheduler.no_schedule_until_state,
            self.micro_batch_scheduler.no_schedule_after_state,
        )

    def take_lost_kv_requests(self) -> list[tuple[LlmRequest, str]]:
        rejected, self._rejected_requests = self._rejected_requests, []
        return rejected

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        fitting_requests, fitting_disagg_gen_init_requests, paused_requests = (
            self.capacity_scheduler.schedule_request(active_requests)
        )
        batch_requests, rejected = _filter_unschedulable_chunked_contexts(
            fitting_requests, inflight_request_ids, self.micro_batch_scheduler
        )
        for req, error_msg in rejected:
            if all(existing is not req for existing, _ in self._rejected_requests):
                self._rejected_requests.append((req, error_msg))

        encoder_requests, context_requests, generation_requests = (
            self.micro_batch_scheduler.schedule(batch_requests, inflight_request_ids)
        )
        return SchedulerOutput(
            encoder_requests,
            context_requests,
            generation_requests,
            list(paused_requests),
            list(fitting_disagg_gen_init_requests),
            len(fitting_requests) - len(rejected),
        )

    def can_schedule(self, requests: RequestList) -> bool:
        requests = drop_decoder_context_requests_waiting_for_encoder_output(requests)
        fitting_requests, _, _ = self.capacity_scheduler.schedule_request(requests)
        return len(fitting_requests) == len(requests)


@dataclass
class _MultimodalEncoderStep:
    """MM encoder items selected for one iteration and the budget they leave."""

    batch_slots: int
    tokens: int
    bytes_per_encoder_embedding: int
    selected: dict[int, list[int]] = dataclasses.field(default_factory=dict)
    cache_keys: set[Hashable] = dataclasses.field(default_factory=set)
    output_bytes: int = 0

    def try_select(
        self, request: LlmRequest, state: MultimodalEncoderRequestState, item_idx: int
    ) -> bool:
        """Select one bound item for encoding if it fits the remaining budget."""
        cost = state.encoder_token_lengths[item_idx]
        if self.batch_slots == 0 or (self.selected and cost > self.tokens):
            return False
        self.batch_slots -= 1
        self.tokens -= cost
        self.selected.setdefault(request.request_id, []).append(item_idx)
        self.cache_keys.add(state.item_cache_keys[item_idx])
        self.output_bytes += state.embedding_lengths[item_idx] * self.bytes_per_encoder_embedding
        return True

    def unselect(
        self, request: LlmRequest, state: MultimodalEncoderRequestState, item_idx: int
    ) -> None:
        """Undo `try_select` for one item, if this request selected it."""
        item_indices = self.selected.get(request.request_id)
        if item_indices is None or item_idx not in item_indices:
            return
        item_indices.remove(item_idx)
        if not item_indices:
            del self.selected[request.request_id]
        self.batch_slots += 1
        self.tokens += state.encoder_token_lengths[item_idx]
        self.cache_keys.discard(state.item_cache_keys[item_idx])
        self.output_bytes -= state.embedding_lengths[item_idx] * self.bytes_per_encoder_embedding


class MultimodalScheduler(RequestScheduler):
    """Add per-item MM encoder limits and cache lookup to the LLM scheduler.

    The wrapper is constructed only for ``MultimodalModelMixin`` models. It
    deliberately reuses the wrapped scheduler's capacity and microbatch
    schedulers so MM encoder costs never enter the LLM token budget.

    ``max_batch_size`` and ``max_num_tokens`` are shared across requests and
    modalities. For multimodal encoders, one atomic image or video occupies
    one encoder batch slot even when it expands into several model-internal
    attention sequences. Those attention metadata capacities are derived
    separately from the token budget and model geometry.

    With KV cache manager V2, a request needs only the items that its remaining
    prompt uses: an item wholly inside the confirmed reusable KV prefix is
    never encoded, and the executor releases it once prefill moves past it.
    V1 keeps whole-request encoder scheduling. Each pass selects items in one
    of two ways:

    * Whole request: acquire every remaining item of a request and admit it to
      the LLM batch once all of them are ready. ``DEFAULT`` uses this while the
      FCFS-front MM request fits the cache and one encoder step. Without
      context chunking both policies use it, because no legal chunk boundary
      exists before a later item.
    * Context chunk: start from the chunks the wrapped scheduler proposes,
      acquire only the items each chunk uses, and end a chunk before its first
      item that cannot be produced this iteration.

    Cache hits and items already selected through the same cache entry use no
    encoder budget. The cache tracks bytes and references, retains reusable
    outputs, and chooses LRU entries to remove when space is needed.
    """

    prepares_future_items = False
    """Whether leftover encoder budget prepares later items of active requests."""

    def __init__(
        self,
        scheduler: RequestScheduler,
        max_batch_size: int,
        max_num_tokens: int,
        *,
        encoder_cache: TensorLRUCache[Hashable],
        get_item_cache_keys: Callable[[LlmRequest], list[Hashable] | None],
        bytes_per_encoder_embedding: int,
        retain_cache_entries: bool,
        context_chunk_unit_size: int | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.max_batch_size = max_batch_size
        self.max_num_tokens = max_num_tokens
        self.encoder_cache = encoder_cache
        self.get_item_cache_keys = get_item_cache_keys
        self.bytes_per_encoder_embedding = bytes_per_encoder_embedding
        self.retain_cache_entries = retain_cache_entries
        # Only V2 supplies resolved prompt windows; V1 leaves this unset.
        self.context_chunk_unit_size = context_chunk_unit_size

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return self.scheduler.scheduling_state_range

    # LLM scheduler hooks must reach the inner scheduler even when called on
    # the wrapper. Encoder scheduling and its limits belong to this wrapper.
    def release_context_admission(self, request: LlmRequest) -> None:
        self.scheduler.release_context_admission(request)

    def set_transfer_held_requests(self, requests: RequestList) -> None:
        self.scheduler.set_transfer_held_requests(requests)

    def take_lost_kv_requests(self) -> list[tuple[LlmRequest, str]]:
        return self.scheduler.take_lost_kv_requests()

    def set_disagg_transfer_admission_controller(
        self, controller: "DisaggTransferAdmissionController"
    ) -> None:
        self.scheduler.set_disagg_transfer_admission_controller(controller)

    def set_retiring_gen_receives_probe(self, probe: Callable[[], bool]) -> None:
        self.scheduler.set_retiring_gen_receives_probe(probe)

    def set_async_transfer_manager(self, mgr: "AsyncTransferManager") -> None:
        self.scheduler.set_async_transfer_manager(mgr)

    @property
    def ctx_demote_uncached_tokens(self) -> int:
        return self.scheduler.ctx_demote_uncached_tokens

    @property
    def uncharged_park_ids(self) -> frozenset[int]:
        return self.scheduler.uncharged_park_ids

    def take_decision_counters(self) -> tuple[int, int, int, int]:
        return self.scheduler.take_decision_counters()

    def set_adp_prefill_hold(self, hold: bool) -> None:
        self.scheduler.set_adp_prefill_hold(hold)

    def set_adp_prefill_cap(self, max_tokens: Optional[int]) -> None:
        self.scheduler.set_adp_prefill_cap(max_tokens)

    def _new_encoder_step(self) -> _MultimodalEncoderStep:
        return _MultimodalEncoderStep(
            self.max_batch_size, self.max_num_tokens, self.bytes_per_encoder_embedding
        )

    def _get_request_item_cache_keys(
        self, request: LlmRequest, state: MultimodalEncoderRequestState
    ) -> tuple[list[Hashable], bool]:
        """Return every item's cache key and whether released entries stay reusable."""
        stable_keys = self.get_item_cache_keys(request)
        if stable_keys is None:
            # Hashing can fail or callers can supply processed inputs without
            # hashes. These items still need cache-backed output storage, but
            # their request-local keys must not enable cross-request reuse.
            return [
                make_mm_encoder_transient_cache_key(request.request_id, item_idx)
                for item_idx in range(state.num_items)
            ], False
        return stable_keys, self.retain_cache_entries

    def _acquire_item_cache_entry(
        self,
        state: MultimodalEncoderRequestState,
        item_idx: int,
        cache_key: Hashable,
        retain_after_release: bool,
    ) -> CacheAcquireResult | None:
        """Acquire one item's cache entry and bind it to the request."""
        expected_bytes = state.embedding_lengths[item_idx] * self.bytes_per_encoder_embedding
        acquire_result = self.encoder_cache.acquire(
            cache_key, expected_bytes, retain_after_release=retain_after_release
        )
        if acquire_result is not None:
            state.set_item_cache_key(
                item_idx, cache_key, ready=acquire_result is CacheAcquireResult.READY_HIT
            )
        return acquire_result

    def _acquire_request_cache_entries(
        self,
        request: LlmRequest,
        state: MultimodalEncoderRequestState,
        item_indices: list[int],
    ) -> list[int] | None:
        """Acquire every missing cache entry of the given items, or undo the attempt if full."""
        item_cache_keys, retain_after_release = self._get_request_item_cache_keys(request, state)
        acquired_item_indices: list[int] = []
        for item_idx in item_indices:
            if state.item_cache_keys[item_idx] is not None:
                continue
            if (
                self._acquire_item_cache_entry(
                    state, item_idx, item_cache_keys[item_idx], retain_after_release
                )
                is None
            ):
                self._release_acquired_cache_entries(state, acquired_item_indices)
                return None
            acquired_item_indices.append(item_idx)
        return acquired_item_indices

    def _release_acquired_cache_entries(
        self,
        state: MultimodalEncoderRequestState,
        acquired_item_indices: list[int],
    ) -> None:
        for item_idx in acquired_item_indices:
            cache_key = state.clear_item_cache_key(item_idx)
            self.encoder_cache.release(cache_key)

    def _cache_claims(self, active_requests: RequestList) -> tuple[int, set[Hashable]]:
        """Return protected cache bytes and the keys already referenced by live requests."""
        stats = self.encoder_cache.stats()
        held_keys = {
            cache_key
            for request in active_requests
            if (state := request.py_mm_encoder_state) is not None
            for cache_key in state.item_cache_keys
            if cache_key is not None
        }
        return stats.reserved_bytes + stats.in_use_bytes, held_keys

    def _output_budget_blocks(
        self, request: LlmRequest, held_bytes: int, held_keys: set[Hashable]
    ) -> bool:
        """Check whether unclaimed pending entries can fit beside protected cache entries."""
        state = request.py_mm_encoder_state
        embedding_lengths = state.embedding_lengths
        stable_keys = self.get_item_cache_keys(request)
        item_cache_keys = (
            stable_keys
            if stable_keys is not None
            else [
                make_mm_encoder_transient_cache_key(request.request_id, item_idx)
                for item_idx in range(state.num_items)
            ]
        )
        # Shared READY entries and reservations need no extra bytes. Retained
        # entries without live references are evictable and do not claim space.
        additional_entries = {
            item_cache_keys[item_idx]: (
                embedding_lengths[item_idx] * self.bytes_per_encoder_embedding
            )
            for item_idx in get_mm_pending_items(request)
            if item_cache_keys[item_idx] not in held_keys
        }
        request_bytes = sum(additional_entries.values())
        return held_bytes + request_bytes > self.encoder_cache.max_bytes >= request_bytes

    def _holders_first(
        self, active_requests: RequestList, held_bytes: int, held_keys: set[Hashable]
    ) -> RequestList:
        """Let cache holders prefill before a context blocked on their protected entries.

        Combined schedulers grow KV and charge token budget before encoder
        readiness is known. A cache-blocked context must not take the budget
        needed by holders to prefill and release their cache references.
        """
        if not held_bytes:
            return active_requests
        for position, request in enumerate(active_requests):
            state = request.py_mm_encoder_state
            if (
                state is None
                or any(cache_key is not None for cache_key in state.item_cache_keys)
                or not self._output_budget_blocks(request, held_bytes, held_keys)
            ):
                continue
            holders = [
                holder
                for holder in active_requests[position + 1 :]
                if holder.py_mm_encoder_state is not None
                and any(
                    cache_key is not None
                    for cache_key in holder.py_mm_encoder_state.item_cache_keys
                )
            ]
            if not holders:
                return active_requests
            holder_ids = {holder.py_request_id for holder in holders}
            others = [
                other
                for other in active_requests[position:]
                if other.py_request_id not in holder_ids
            ]
            return [*active_requests[:position], *holders, *others]
        return active_requests

    @staticmethod
    def _is_ready_after_encoder_step(request: LlmRequest, step: _MultimodalEncoderStep) -> bool:
        """Return whether every item the remaining prefill uses is ready after this step."""
        state = request.py_mm_encoder_state
        return state is None or all(
            state.item_cache_keys[item_idx] in step.cache_keys
            for item_idx in get_mm_pending_items(request)
        )

    def _select_items(self, requests: RequestList, step: _MultimodalEncoderStep) -> None:
        """Acquire whole-request output entries and select the items that need encoding.

        Requests are visited in the given order, which callers keep in FCFS
        admission order, with no explicit `MultimodalEncoderProgress`-based
        priority: a request left `PARTIAL` by a budget split necessarily sits
        ahead of anything admitted later, so its remaining items resume before
        newer work by order alone.

        Cache hits and items already selected through the same cache entry use
        no encoder compute budget. Newly acquired entries are kept when the
        request becomes ready from cache hits or a pending output will be
        produced this iteration. The caller passes the summed output bytes of
        the selected producers once to `ensure_capacity` before producer
        commits.
        """
        for request in requests:
            state = request.py_mm_encoder_state
            if state is None:
                continue
            pending_item_indices = get_mm_pending_items(request)
            if not pending_item_indices:
                continue
            acquired_item_indices = self._acquire_request_cache_entries(
                request, state, pending_item_indices
            )
            if acquired_item_indices is None:
                continue
            pending_items = [
                (item_idx, cast(Hashable, state.item_cache_keys[item_idx]))
                for item_idx in pending_item_indices
                if not state.item_ready[item_idx]
            ]
            will_make_progress = any(cache_key in step.cache_keys for _, cache_key in pending_items)
            for item_idx, cache_key in pending_items:
                if cache_key in step.cache_keys:
                    continue
                if not step.try_select(request, state, item_idx):
                    break
                will_make_progress = True

            # Release newly acquired entries if none of this request's pending
            # outputs will be produced in this iteration.
            if acquired_item_indices and pending_items and not will_make_progress:
                self._release_acquired_cache_entries(state, acquired_item_indices)

    def _selects_whole_requests(self, requests: RequestList) -> bool:
        """Return whether this pass selects whole requests rather than context chunks.

        The first request with pending items decides: it keeps whole-request
        selection once it holds every entry it still needs, and starts it only
        when its unbound remaining outputs fit the free cache space and its
        unbound items fit one encoder step. Whole-request selection cannot
        reclaim space that other requests hold, so a request that only fits
        the empty cache follows context chunks instead.
        """
        if self.context_chunk_unit_size is None:
            return True
        if self.prepares_future_items:
            return False
        for request in requests:
            pending_item_indices = get_mm_pending_items(request)
            if not pending_item_indices:
                continue
            state = cast(MultimodalEncoderRequestState, request.py_mm_encoder_state)
            if all(
                state.item_cache_keys[item_idx] is not None for item_idx in pending_item_indices
            ):
                return True
            item_cache_keys, _ = self._get_request_item_cache_keys(request, state)
            # Read cache keys only; do not change cache state for this check.
            unbound_items = [
                item_idx
                for item_idx in get_mm_items_for_chunk(
                    request, get_mm_context_chunk_start(request), request.prompt_len
                )
                if state.item_cache_keys[item_idx] is None
            ]
            output_bytes = {
                item_cache_keys[item_idx]: state.embedding_lengths[item_idx]
                * self.bytes_per_encoder_embedding
                for item_idx in unbound_items
            }
            encoder_tokens = {
                item_cache_keys[item_idx]: state.encoder_token_lengths[item_idx]
                for item_idx in unbound_items
            }
            cache_stats = self.encoder_cache.stats()
            free_bytes = (
                cache_stats.max_bytes - cache_stats.reserved_bytes - cache_stats.in_use_bytes
            )
            return (
                sum(output_bytes.values()) <= free_bytes
                and len(encoder_tokens) <= self.max_batch_size
                and sum(encoder_tokens.values()) <= self.max_num_tokens
            )
        return True

    @staticmethod
    def _get_item_prompt_start(request: LlmRequest, item_idx: int, begin: int) -> int:
        """Return the prompt position of an item's first row, or ``begin`` if unknown."""
        mm_data = request.py_multimodal_data
        cumsum = mm_data.get("multimodal_embed_mask_cumsum") if isinstance(mm_data, dict) else None
        state = request.py_mm_encoder_state
        if cumsum is None or state is None:
            return begin
        row_start = sum(state.embedding_lengths[:item_idx])
        return int(torch.searchsorted(cumsum, row_start + 1).item())

    def _get_chunk_size_before_item(self, chunk: ContextChunk, item_idx: int) -> int:
        """Return an aligned context chunk size that ends before the given item."""
        unit_size = self.context_chunk_unit_size
        if unit_size is None:
            return 0
        request, begin = chunk.request, chunk.start
        limit = min(
            self._get_item_prompt_start(request, item_idx, begin),
            chunk.end,
        )
        aligned_end = (limit // unit_size) * unit_size
        snapshot_end = max(
            (point for point in request.expect_snapshot_points if begin < point <= limit),
            default=0,
        )
        return max(0, max(aligned_end, snapshot_end) - begin)

    @staticmethod
    def _get_reclaimable_items(
        active_requests: RequestList,
        protected_items: set[tuple[int, int]],
        step: _MultimodalEncoderStep,
    ) -> list[tuple[LlmRequest, int]]:
        """Return held outputs that no chunk of this pass uses, newest first.

        A dropped output is acquired and encoded again when a later chunk uses
        it. Outputs at a request's next chunk start come last: that request
        needs them immediately, but requests that each hold one and need
        another item could otherwise block each other permanently.
        """
        candidates = []
        chunk_start_candidates = []
        for request in reversed(active_requests):
            state = request.py_mm_encoder_state
            if state is None:
                continue
            begin = get_mm_context_chunk_start(request)
            next_items = set(get_mm_items_for_chunk(request, begin, begin + 1))
            for item_idx in reversed(get_mm_items_for_chunk(request, begin, request.prompt_len)):
                cache_key = state.item_cache_keys[item_idx]
                if (
                    cache_key is None
                    or cache_key in step.cache_keys
                    or (request.request_id, item_idx) in protected_items
                ):
                    continue
                if item_idx in next_items:
                    chunk_start_candidates.append((request, item_idx))
                else:
                    candidates.append((request, item_idx))
        return candidates + chunk_start_candidates

    def _reclaim_and_acquire_item_cache_entry(
        self,
        state: MultimodalEncoderRequestState,
        item_idx: int,
        cache_key: Hashable,
        retain_after_release: bool,
        active_requests: RequestList,
        protected_items: set[tuple[int, int]],
        step: _MultimodalEncoderStep,
    ) -> CacheAcquireResult | None:
        """Release later outputs only when they can make the target entry fit."""
        candidates = self._get_reclaimable_items(active_requests, protected_items, step)
        stats = self.encoder_cache.stats()
        available_bytes = stats.max_bytes - stats.reserved_bytes - stats.in_use_bytes
        releasable_bytes = self.encoder_cache.releasable_bytes(
            candidate_request.py_mm_encoder_state.item_cache_keys[candidate_idx]
            for candidate_request, candidate_idx in candidates
        )
        expected_bytes = state.embedding_lengths[item_idx] * self.bytes_per_encoder_embedding
        if expected_bytes > available_bytes + releasable_bytes:
            return None

        for candidate_request, candidate_idx in candidates:
            candidate_state = cast(
                MultimodalEncoderRequestState, candidate_request.py_mm_encoder_state
            )
            self.encoder_cache.release(candidate_state.clear_item_cache_key(candidate_idx))
            acquire_result = self._acquire_item_cache_entry(
                state, item_idx, cache_key, retain_after_release
            )
            if acquire_result is not None:
                return acquire_result
        return None

    def _select_items_for_context_chunks(
        self,
        chunks: list[ContextChunk],
        active_requests: RequestList,
        paused_request_ids: set[int],
        step: _MultimodalEncoderStep,
        *,
        output_capacity_blocked_ids: set[int] | None = None,
    ) -> RequestList:
        """Select the items each proposed context chunk uses and return the runnable contexts.

        A chunk ends before its first item that cannot be acquired or encoded
        this iteration, and entries acquired in this pass for items past the
        final chunk are released again. A request whose chunk becomes empty
        waits for a later iteration.
        """
        ready_context_requests: RequestList = []
        protected_items: set[tuple[int, int]] = set()
        # KV reuse can start a prefill past outputs that were bound while it was at zero.
        for chunk in chunks:
            release_consumed_mm_items(chunk.request, self.encoder_cache)
        for chunk in chunks:
            request = chunk.request
            state = request.py_mm_encoder_state
            if state is None:
                ready_context_requests.append(request)
                continue
            begin = chunk.start
            chunk_items = get_mm_items_for_chunk(request, begin, chunk.end)
            item_cache_keys, retain_after_release = self._get_request_item_cache_keys(
                request, state
            )
            acquired_item_indices: list[int] = []
            unavailable_item = None
            for item_idx in chunk_items:
                # Never reclaim an output that an earlier chunk of this pass uses.
                protected_items.add((request.request_id, item_idx))
                if state.item_ready[item_idx]:
                    continue
                if state.item_cache_keys[item_idx] is None:
                    acquire_args = (
                        state,
                        item_idx,
                        item_cache_keys[item_idx],
                        retain_after_release,
                    )
                    acquire_result = self._acquire_item_cache_entry(*acquire_args)
                    if acquire_result is None:
                        acquire_result = self._reclaim_and_acquire_item_cache_entry(
                            *acquire_args, active_requests, protected_items, step
                        )
                    if acquire_result is None:
                        if output_capacity_blocked_ids is not None:
                            output_capacity_blocked_ids.add(request.py_request_id)
                        unavailable_item = item_idx
                        break
                    acquired_item_indices.append(item_idx)
                    if acquire_result is CacheAcquireResult.READY_HIT:
                        continue
                if state.item_cache_keys[item_idx] in step.cache_keys:
                    continue
                if not step.try_select(request, state, item_idx):
                    unavailable_item = item_idx
                    break

            if unavailable_item is not None:
                request.context_chunk_size = self._get_chunk_size_before_item(
                    chunk, unavailable_item
                )
                # A request that cannot run any chunk keeps the items of its
                # smallest next chunk, so their outputs accumulate when they
                # do not fit one encoder step together.
                kept_end = begin + (request.context_chunk_size or self.context_chunk_unit_size or 0)
                final_items = set(get_mm_items_for_chunk(request, begin, kept_end))
                for item_idx in chunk_items:
                    if item_idx not in final_items:
                        step.unselect(request, state, item_idx)
                self._release_acquired_cache_entries(
                    state,
                    [item_idx for item_idx in acquired_item_indices if item_idx not in final_items],
                )
            if request.context_chunk_size > 0:
                ready_context_requests.append(request)

        if self.prepares_future_items:
            self._select_future_items(active_requests, paused_request_ids, step)
        return ready_context_requests

    def _select_future_items(
        self,
        active_requests: RequestList,
        paused_request_ids: set[int],
        step: _MultimodalEncoderStep,
    ) -> None:
        """Spend leftover encoder budget on later items in context-chunk mode, in FCFS order."""
        for request in active_requests:
            state = request.py_mm_encoder_state
            if state is None or request.request_id in paused_request_ids:
                continue
            pending_item_indices = get_mm_pending_items(request)
            if not pending_item_indices:
                continue
            item_cache_keys, retain_after_release = self._get_request_item_cache_keys(
                request, state
            )
            for item_idx in pending_item_indices:
                acquired = False
                if state.item_cache_keys[item_idx] is None:
                    acquire_result = self._acquire_item_cache_entry(
                        state, item_idx, item_cache_keys[item_idx], retain_after_release
                    )
                    if acquire_result is None:
                        break
                    if acquire_result is CacheAcquireResult.READY_HIT:
                        continue
                    acquired = True
                if state.item_cache_keys[item_idx] in step.cache_keys:
                    continue
                if not step.try_select(request, state, item_idx):
                    if acquired:
                        self._release_acquired_cache_entries(state, [item_idx])
                    break

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        """Plan encoder inputs for the actual prompt windows proposed by the LLM.

        DEFAULT spends encoder budget only on proposed contexts. EAGER also
        prepares later items of active requests with the remaining budget.
        Both use the same prepared-window and reservation lifecycle.
        """
        if not any(request.py_mm_encoder_state is not None for request in active_requests):
            return self.scheduler.schedule_request(active_requests, inflight_request_ids)

        step = self._new_encoder_step()
        scheduling_requests = active_requests
        if self.context_chunk_unit_size is None:
            held_bytes, held_keys = self._cache_claims(active_requests)
            scheduling_requests = self._holders_first(active_requests, held_bytes, held_keys)
        scheduler_output = self.scheduler.schedule_request(
            scheduling_requests, inflight_request_ids
        )
        context_ids = {request.py_request_id for request in scheduler_output.context_requests}
        proposed_context_requests = [
            request for request in active_requests if request.py_request_id in context_ids
        ]
        chunks = [ContextChunk.from_request(request) for request in proposed_context_requests]
        context_requests = [chunk.request for chunk in chunks]
        selects_whole_requests = self._selects_whole_requests(context_requests)
        output_capacity_blocked_ids: set[int] = set()
        paused_ids = {request.request_id for request in scheduler_output.paused_requests}
        if selects_whole_requests:
            self._select_items(context_requests, step)
            context_requests = [
                request
                for request in context_requests
                if self._is_ready_after_encoder_step(request, step)
            ]
            if self.prepares_future_items:
                # Whole-request contexts hold every output until prefill ends.
                # Reserve their outputs together so partial claims cannot block each other.
                self._select_items(
                    [
                        request
                        for request in active_requests
                        if request.request_id not in paused_ids
                    ],
                    step,
                )
        else:
            context_requests = self._select_items_for_context_chunks(
                chunks,
                active_requests,
                paused_ids,
                step,
                output_capacity_blocked_ids=output_capacity_blocked_ids,
            )

        held_bytes, held_keys = self._cache_claims(active_requests)
        runnable_ids = {request.py_request_id for request in context_requests}
        for chunk in chunks:
            request = chunk.request
            state = cast(MultimodalEncoderRequestState, request.py_mm_encoder_state)
            if (
                state is None
                or request.py_request_id in runnable_ids
                or not request.is_first_context_chunk
                or any(cache_key is not None for cache_key in state.item_cache_keys)
                or request.py_request_id in step.selected
            ):
                continue
            if selects_whole_requests:
                output_capacity_blocked = self._output_budget_blocks(request, held_bytes, held_keys)
            else:
                output_capacity_blocked = request.py_request_id in output_capacity_blocked_ids
            if output_capacity_blocked:
                self.scheduler.release_context_admission(request)
        self.encoder_cache.ensure_capacity(step.output_bytes)
        return scheduler_output._replace(
            context_requests=[
                request
                for request in scheduler_output.context_requests
                if request.py_request_id in runnable_ids
            ],
            scheduled_mm_encoder_items=step.selected or None,
        )

    def can_schedule(self, requests: RequestList) -> bool:
        return self.scheduler.can_schedule(requests)


class MultimodalEagerEncoderScheduler(MultimodalScheduler):
    """Eagerly schedule encoder work for active MM requests in local prefill.

    With context chunking, this policy first serves the items that the
    proposed LLM chunks use, then spends leftover encoder budget on later
    items of active requests in FCFS order, including requests that are not
    selected for the current LLM batch. Without chunking, it prepares whole
    requests with the remaining budget. It does not admit waiting requests
    or bypass LLM capacity for decoder execution.
    """

    prepares_future_items = True


def get_llm_scheduler(scheduler: RequestScheduler) -> RequestScheduler:
    """Unwrap the LLM scheduler for concrete type checks and V2-only members.

    Call RequestScheduler hooks on the configured scheduler. A multimodal
    wrapper forwards those hooks and keeps its own encoder scheduling limits.
    """
    while isinstance(scheduler, MultimodalScheduler):
        scheduler = scheduler.scheduler
    return scheduler


class ChunkingPolicy(Enum):
    EQUAL_PROGRESS = 1
    FIRST_COME_FIRST_SERVED = 2
    FORCE_CHUNK = 3


@dataclasses.dataclass
class ContextChunkingConfig:
    chunking_policy: ChunkingPolicy
    chunk_unit_size: int


def _to_chunking_policy(policy: Any) -> ChunkingPolicy:
    """Return the ``ChunkingPolicy`` for a policy given in any of its representations.

    The executor hands the schedulers a ``ContextChunkingPolicy`` (llmapi StrEnum);
    callers may also pass a ``ChunkingPolicy``, the C++ binding enum or a string,
    so the name is matched rather than the object. Unknown names fall back to
    FIRST_COME_FIRST_SERVED.
    """
    if isinstance(policy, ChunkingPolicy):
        return policy
    name = str(policy)
    if "EQUAL_PROGRESS" in name:
        return ChunkingPolicy.EQUAL_PROGRESS
    if "FORCE_CHUNK" in name:
        return ChunkingPolicy.FORCE_CHUNK
    return ChunkingPolicy.FIRST_COME_FIRST_SERVED


def _check_forced_chunk_context_limit(
    policy: Any, chunk_unit_size: int, max_num_tokens: Optional[int]
) -> None:
    """Reject a ``max_num_tokens`` below one FORCE_CHUNK unit.

    ``max_num_tokens`` is the schedulers' context-length limit. They reject such
    a limit on every context request (see ``_chunk_forced`` and
    ``microBatchScheduler.cpp``), so the configuration is rejected when the
    scheduler is created instead.
    """
    if _to_chunking_policy(policy) != ChunkingPolicy.FORCE_CHUNK or max_num_tokens is None:
        return
    if max_num_tokens < chunk_unit_size:
        raise ValueError(
            f"max_num_tokens ({max_num_tokens}) must be at least the "
            f"FORCE_CHUNK context chunk unit ({chunk_unit_size}). Increase "
            "max_num_tokens. FORCE_CHUNK is selected for a hybrid linear-attention "
            "model with kv_cache_config.enable_block_reuse, with the KV cache block "
            "size as the unit; otherwise it comes from "
            "scheduler_config.context_chunking_policy."
        )


class MicroBatchScheduler:
    """Base class to match structure."""


def _reuse_adjusted_compute(chunk_size: int, reusable: int, context_remaining: int) -> int:
    """Return the forward-pass token cost for a context chunk with KV cache reuse.

    setPrepopulatedPromptLen shifts the chunk window right by the prepopulated
    amount rather than shrinking it.  For non-last chunks the model still
    processes approximately *chunk_size* tokens; only for the last chunk is the
    cost *context_remaining - reusable*.
    """
    if reusable <= 0:
        return chunk_size
    if reusable + chunk_size < context_remaining:
        return chunk_size
    return max(0, context_remaining - reusable)


def _context_compute_tokens(req: LlmRequest, chunk_size: int) -> int:
    context_remaining = req.context_remaining_length
    reusable = min(
        req.estimated_reusable_tokens if req.is_first_context_chunk else 0,
        context_remaining,
    )
    return _reuse_adjusted_compute(chunk_size, reusable, context_remaining)


class PyMicroBatchScheduler(MicroBatchScheduler):
    def __init__(
        self,
        max_batch_size: int,
        max_num_tokens: Optional[int] = None,
        ctx_chunk_config: Optional[ContextChunkingConfig] = None,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        no_schedule_after_state: LlmRequestState = LlmRequestState.GENERATION_TO_COMPLETE,
    ):
        super().__init__()
        self.max_batch_size = max_batch_size
        self.max_num_tokens = max_num_tokens
        self.ctx_chunk_config = ctx_chunk_config
        self.chunk_unit_size: Optional[int] = (
            ctx_chunk_config.chunk_unit_size if ctx_chunk_config is not None else None
        )
        self.max_context_length = max_num_tokens
        if ctx_chunk_config is not None:
            _check_forced_chunk_context_limit(
                ctx_chunk_config.chunking_policy, ctx_chunk_config.chunk_unit_size, max_num_tokens
            )
        # Match C++ MicroBatchScheduler defaults (see algorithms.cpp line 68-70)
        self.no_schedule_until_state = no_schedule_until_state
        self.no_schedule_after_state = no_schedule_after_state
        # Cache state values to avoid repeated .value access (optimization)
        self._no_schedule_until_state_value = no_schedule_until_state.value
        self._no_schedule_after_state_value = no_schedule_after_state.value
        self._context_init_state_value = LlmRequestState.CONTEXT_INIT.value
        self._encoder_init_state_value = LlmRequestState.ENCODER_INIT.value

    def _can_be_scheduled(self, req: LlmRequest) -> bool:
        """
        Check if request is within the schedulable state range.
        C++ reference: microBatchScheduler.cpp line 192-195
        Optimized: use state_value property to avoid enum object creation
        """
        if is_decoder_context_request_waiting_for_encoder_output(req):
            return False
        # Use state_value property (returns int directly, avoids enum object creation)
        state_value = req.state_value
        # Inline comparison: must have reached until_state but not after_state
        return (
            state_value >= self._no_schedule_until_state_value
            and state_value < self._no_schedule_after_state_value
        )

    def schedule(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> tuple[RequestList, RequestList, RequestList]:
        encoder_requests: RequestList = []
        context_requests: RequestList = []
        generation_requests: RequestList = []

        # Current compute tokens in the scheduled batch (non-reusable only)
        batch_num_tokens = 0
        scheduled_req_size = 0
        scheduled_beam_width = 0

        contexts_to_be_chunked: RequestList = []
        # Compute tokens required by chunked requests (non-reusable only)
        num_chunked_compute_tokens = 0
        all_context_requests_fit = True

        # Cache instance attributes as locals for faster access in loop
        max_batch_size = self.max_batch_size
        max_num_tokens = self.max_num_tokens
        max_context_length = self.max_context_length
        ctx_chunk_config = self.ctx_chunk_config
        # 1. Main Scheduling Loop
        for req in active_requests:
            req_state_value = req.state_value
            # Skip requests already in flight (should be filtered by caller, but C++ checks)
            if req.request_id in inflight_request_ids:
                continue

            if is_decoder_context_request_waiting_for_encoder_output(req):
                continue

            # Skip if request cannot be scheduled yet or should no longer be scheduled,
            # manually inline the condition to reuse req.state_value
            if not (
                req_state_value >= self._no_schedule_until_state_value
                and req_state_value < self._no_schedule_after_state_value
            ):
                continue

            req_num_tokens = 0

            # --- A. Encoder Request Handling ---
            if req_state_value == self._encoder_init_state_value:
                req_num_tokens = req.encoder_output_len

                assert max_context_length is None or req_num_tokens <= max_context_length, (
                    f"The number of encoder tokens ({req_num_tokens}) exceeds the limit value ({max_context_length})"
                )

                if max_num_tokens is not None and (
                    batch_num_tokens + req_num_tokens > max_num_tokens
                ):
                    break

                logger.debug(f"encoder request scheduled: ID {req.request_id}")
                encoder_requests.append(req)
                batch_num_tokens += req_num_tokens

            # --- B. Context Request Handling ---
            elif req_state_value == self._context_init_state_value:
                # Reusable tokens set by capacity scheduler (from radix tree lookup).
                # Only valid for the first context chunk; subsequent chunks must compute all remaining tokens.
                reusable = req.estimated_reusable_tokens if req.is_first_context_chunk else 0

                if not ctx_chunk_config:
                    # No Chunking: Schedule full context
                    # C++ uses getNumTokens(beam=0) which is tokens.size() - numPreDecodedTokens
                    base_tokens = req.get_num_tokens(0)
                    draft_tokens = req.num_draft_tokens if req.has_draft_tokens() else 0
                    req_num_tokens = base_tokens + draft_tokens

                    context_compute = _reuse_adjusted_compute(
                        base_tokens, reusable, req.context_remaining_length
                    )
                    compute_tokens = max(1, context_compute + draft_tokens)

                    assert max_context_length is None or compute_tokens <= max_context_length, (
                        f"Context compute tokens ({compute_tokens}) exceeds limit ({max_context_length})"
                    )

                    if max_num_tokens is not None and (
                        batch_num_tokens + compute_tokens > max_num_tokens
                    ):
                        break

                    logger.debug(
                        f"context request scheduled: ID {req.request_id}"
                        + (f" (reusable {reusable})" if reusable > 0 else "")
                    )
                    context_requests.append(req)
                    batch_num_tokens += compute_tokens
                else:
                    # Chunking Enabled: Tentative schedule
                    req.context_chunk_size = req.context_remaining_length

                    draft_tokens = (
                        req.num_draft_tokens
                        if (req.is_last_context_chunk and req.has_draft_tokens())
                        else 0
                    )
                    # Compute cost: context compute + draft tokens
                    # (reusable tokens only offset context tokens, not draft tokens)
                    context_compute = _reuse_adjusted_compute(
                        req.context_chunk_size, reusable, req.context_remaining_length
                    )
                    compute_tokens = context_compute + draft_tokens

                    if max_context_length is not None:
                        if max_context_length < compute_tokens:
                            compute_tokens = max_context_length
                            all_context_requests_fit = False

                    logger.debug(
                        f"contexts-to-be-chunked request scheduled: ID {req.request_id}"
                        + (f" (reusable {reusable})" if reusable > 0 else "")
                    )
                    contexts_to_be_chunked.append(req)
                    num_chunked_compute_tokens += compute_tokens

            # --- C. Generation Request Handling ---
            else:
                # C++ uses getBeamWidthByIter() which returns dynamic beam width
                # during beam search (1->2->3->...->beamWidth)
                beam_width = req.get_beam_width_by_iter(for_next_iteration=False)
                req_num_tokens = beam_width + req.num_draft_tokens

                if max_num_tokens is not None and (
                    batch_num_tokens + req_num_tokens > max_num_tokens
                ):
                    break

                # Beam Width Consistency Check
                if scheduled_beam_width == 0:
                    scheduled_beam_width = beam_width
                elif scheduled_beam_width != beam_width:
                    logger.debug(
                        f"generation request skipped: ID {req.request_id} since its "
                        f"beam width ({beam_width}) is different from scheduled ones "
                        f"({scheduled_beam_width})"
                    )
                    continue
                generation_requests.append(req)
                batch_num_tokens += req_num_tokens

            # --- Batch Size Limit Check ---
            scheduled_req_size += 1
            if scheduled_req_size >= max_batch_size:
                break

        # 2. Verify Chunking Fits (using compute tokens, not total)
        if max_num_tokens is not None and num_chunked_compute_tokens > (
            max_num_tokens - batch_num_tokens
        ):
            all_context_requests_fit = False

        if ctx_chunk_config and ctx_chunk_config.chunking_policy == ChunkingPolicy.FORCE_CHUNK:
            # Run snapshot-boundary selection even when the full contexts fit.
            all_context_requests_fit = False

        # 3. Apply Chunking Strategy if needed
        if not all_context_requests_fit and contexts_to_be_chunked:
            assert ctx_chunk_config is not None, (
                "If chunking is not enabled, context scheduling should be completed."
            )
            remaining_capacity = (
                (max_num_tokens - batch_num_tokens) if max_num_tokens is not None else None
            )

            self._set_ctx_requests_chunk_size(contexts_to_be_chunked, remaining_capacity)

        # 4. Finalize Chunked Requests
        for req in contexts_to_be_chunked:
            if req.context_chunk_size > 0:
                context_requests.append(req)
                # Reusable credit only applies to the first context chunk.
                reusable = req.estimated_reusable_tokens if req.is_first_context_chunk else 0
                compute_tokens = _reuse_adjusted_compute(
                    req.context_chunk_size, reusable, req.context_remaining_length
                )
                batch_num_tokens += compute_tokens
                logger.debug(
                    f"context request scheduled: ID {req.request_id}, "
                    f"chunk size {req.context_chunk_size}"
                    + (f", reusable {reusable}" if reusable > 0 else "")
                )

        # Sort requests for consistency with C++
        # C++ reference: sortRequests in microBatchScheduler.cpp
        encoder_requests.sort(key=_get_lora_task_id)
        self._sort_requests(context_requests, generation_requests, not all_context_requests_fit)

        # Summary logs
        logger.debug(
            f"batchSize (num ctx/enc requests + num gen requests): "
            f"{len(encoder_requests) + len(context_requests) + len(generation_requests)}"
        )
        logger.debug(
            f"batchNumTokens (num ctx/enc input tokens + num gen input tokens) "
            f"/ maxNumTokens: {batch_num_tokens} / {max_num_tokens or 0}"
        )

        return encoder_requests, context_requests, generation_requests

    def _sort_requests(
        self, context_requests: RequestList, generation_requests: RequestList, chunks_present: bool
    ) -> None:
        """
        Sort requests for consistency with C++.
        C++ reference: sortRequests in microBatchScheduler.cpp

        1. If chunks are present, move context requests that reached the last
           context chunk to the end of the vector.
        2. Sort all requests by lora task id for performance.
        """

        if chunks_present:
            # Partition: non-last-chunk first, last-chunk at end
            not_last_chunk = [r for r in context_requests if not r.is_last_context_chunk]
            last_chunk = [r for r in context_requests if r.is_last_context_chunk]
            # Sort each group by lora_task_id
            not_last_chunk.sort(key=_get_lora_task_id)
            last_chunk.sort(key=_get_lora_task_id)
            # Rebuild the list in-place
            context_requests.clear()
            context_requests.extend(not_last_chunk)
            context_requests.extend(last_chunk)
        else:
            context_requests.sort(key=_get_lora_task_id)

        generation_requests.sort(key=_get_lora_task_id)

    def _set_ctx_requests_chunk_size(
        self,
        requests: RequestList,
        capacity: Optional[int],
    ):
        """
        Mirrors MicroBatchScheduler::setCtxRequestsChunkSize (microBatchScheduler.cpp).

        Structure: reset all chunk sizes to 0, dispatch to policy, then trim draft tokens.
        """
        for req in requests:
            req.context_chunk_size = 0

        policy = self.ctx_chunk_config.chunking_policy
        unit_size = self.ctx_chunk_config.chunk_unit_size

        if policy == ChunkingPolicy.EQUAL_PROGRESS:
            self._chunk_equal_progress(requests, capacity, unit_size)
        elif policy == ChunkingPolicy.FIRST_COME_FIRST_SERVED:
            self._chunk_fcfs(requests, capacity, unit_size)
        elif policy == ChunkingPolicy.FORCE_CHUNK:
            self._chunk_forced(requests, capacity, unit_size)
        else:
            raise ValueError(f"Invalid chunking policy: {policy}")

        self._fit_draft_tokens(requests, capacity, unit_size)

    def _chunk_equal_progress(self, requests: RequestList, capacity: Optional[int], unit_size: int):
        """
        Mirrors the kEQUAL_PROGRESS specialization of setCtxRequestsChunkSize (microBatchScheduler.cpp).

        All requests advance in lock-step: each while-loop iteration offers every request one
        additional unit_size worth of tokens, until the compute budget (capacity) is exhausted
        or no request can make further progress.

        capacity and max_context_length are compute-token budgets (non-reusable only).
        Tokens covered by the reusable KV-cache prefix are not charged against them.
        """
        num_compute_tokens = 0
        num_tokens_single_loop = 1

        # C++ Loop: while ((!capacity || numCtxTokens < capacity) && numTokensSingleLoop)
        while (capacity is None or num_compute_tokens < capacity) and num_tokens_single_loop > 0:
            num_tokens_single_loop = 0
            for req in requests:
                past_size = req.context_chunk_size

                # C++ logic: suggested = past + unit
                suggested_size = past_size + unit_size

                # In C++, setContextChunkSize() clamps to getContextRemainingLength() internally.
                # Python's setter does not clamp, so we replicate that clamp here explicitly.
                remaining_total = req.context_remaining_length
                suggested_size = min(suggested_size, remaining_total)

                req.context_chunk_size = suggested_size

                # In C++, getContextChunkSize() is called after the setter to observe the
                # clamped value. In Python the setter does not re-clamp, so actual_size ==
                # suggested_size; the readback is kept for structural symmetry with C++.
                actual_size = req.context_chunk_size

                # Compute-aware budget accounting for setPrepopulatedPromptLen's
                # chunk-shift behaviour (non-last chunks keep their full size).
                context_remaining = req.context_remaining_length
                reusable = min(
                    req.estimated_reusable_tokens if req.is_first_context_chunk else 0,
                    context_remaining,
                )
                past_compute = _reuse_adjusted_compute(past_size, reusable, context_remaining)
                actual_compute = _reuse_adjusted_compute(actual_size, reusable, context_remaining)
                compute_increment = actual_compute - past_compute

                # Check Constraints — mirrors the if-block guard in C++ before numCtxTokens +=
                # 1. Capacity (in compute tokens)
                if capacity is not None and (num_compute_tokens + compute_increment > capacity):
                    req.context_chunk_size = past_size  # Revert
                    continue

                # 2. Max Context Length (in compute tokens, matching FCFS and C++)
                if self.max_context_length is not None and actual_compute > self.max_context_length:
                    req.context_chunk_size = past_size  # Revert
                    continue

                num_compute_tokens += compute_increment
                # Keep raw increment (actual_size - past_size) including reusable tokens for loop-termination detection,
                # not compute_increment.
                num_tokens_single_loop += actual_size - past_size

    def _chunk_fcfs(
        self,
        requests: RequestList,
        capacity: Optional[int],
        unit_size: int,
    ):
        """Mirrors the kFIRST_COME_FIRST_SERVED specialization of setCtxRequestsChunkSize (microBatchScheduler.cpp).

        Requests are processed in order; each greedily claims as much of the remaining compute
        budget as possible before the next request is considered — hence "first come, first served".

        capacity represents the COMPUTE budget (non-reusable tokens).
        Reusable tokens are "free" — they don't consume forward-pass compute.
        """
        current_compute_capacity = capacity if capacity is not None else float("inf")

        for req in requests:
            suggested_size = req.context_remaining_length
            # Only the first context chunk can reuse cached KV blocks;
            # subsequent chunks must compute all remaining tokens.
            reusable = min(
                req.estimated_reusable_tokens if req.is_first_context_chunk else 0,
                suggested_size,
            )
            compute_cost = _reuse_adjusted_compute(suggested_size, reusable, suggested_size)

            # Start with full context as the allocation target.
            actual_size = suggested_size

            # Constraint 1: compute capacity.
            if current_compute_capacity < compute_cost:
                # Model processes min(chunk_size, P - reusable) tokens from position reusable,
                # where P = suggested_size = context_remaining_length (full prompt on first chunk).
                # To keep model tokens within budget: chunk_size = capacity (not reusable + capacity),
                actual_size = int(current_compute_capacity)

            # Constraint 2: max_context_length (applies to compute portion only).
            if self.max_context_length is not None:
                actual_compute = _reuse_adjusted_compute(actual_size, reusable, suggested_size)
                if actual_compute > self.max_context_length:
                    actual_size = self.max_context_length
                    actual_size = min(actual_size, suggested_size)

            # Align down to unit_size when either constraint trimmed the chunk, to avoid
            # KV-cache fragmentation.
            if actual_size < suggested_size:
                actual_size = (int(actual_size) // unit_size) * unit_size

            req.context_chunk_size = int(actual_size)

            actual_model_cost = _reuse_adjusted_compute(
                req.context_chunk_size, reusable, suggested_size
            )
            if capacity is not None:
                current_compute_capacity -= actual_model_cost

    def _chunk_forced(self, requests: RequestList, capacity: Optional[int], unit_size: int):
        """Mirrors the kFORCE_CHUNK specialization of setCtxRequestsChunkSize (microBatchScheduler.cpp).

        Requests advance to their next expected snapshot point. With no
        remaining snapshot point, they consume the full remaining context.
        Capacity-limited chunks are rounded down to a unit_size multiple.

        This policy is designed for linear attention / Mamba2 state caching, which doesn't support
        estimating reusable tokens, so we don't subtract them from the budget.
        """
        if self.max_context_length is not None and self.max_context_length < unit_size:
            raise ValueError(
                f"The forced chunk size ({unit_size}) exceeds the "
                f"max context length ({self.max_context_length})"
            )
        total_tokens = 0
        for req in requests:
            assert isinstance(req.expect_snapshot_points, list)
            chunk_size = _get_forced_context_chunk_size(req)
            if self.max_context_length is not None and chunk_size > self.max_context_length:
                chunk_size = (self.max_context_length // unit_size) * unit_size
            if capacity is not None and total_tokens + chunk_size > capacity:
                remaining_capacity = max(0, capacity - total_tokens)
                chunk_size = (min(chunk_size, remaining_capacity) // unit_size) * unit_size
            req.context_chunk_size = int(chunk_size)
            total_tokens += req.context_chunk_size
        assert capacity is None or total_tokens <= capacity

    def _fit_draft_tokens(self, requests: RequestList, capacity: Optional[int], unit_size: int):
        # capacity is a compute-token budget. Sum actual model tokens per request:
        # min(chunk_size, P - reusable), where P = context_remaining_length
        # (the full prompt length on the first context chunk).
        num_ctx_tokens = sum(
            _context_compute_tokens(req, req.context_chunk_size) for req in requests
        )

        for req in requests:
            if req.is_last_context_chunk and req.has_draft_tokens():
                remainder = req.context_chunk_size % unit_size
                remaining_space = 0 if remainder == 0 else unit_size - remainder

                if self.max_context_length is not None:
                    req_compute = _context_compute_tokens(req, req.context_chunk_size)
                    remaining_context_len = self.max_context_length - req_compute
                    remaining_space = min(remaining_space, remaining_context_len)

                remaining_space = max(0, remaining_space)
                kept_drafts = min(req.num_draft_tokens, remaining_space)

                if capacity is not None:
                    # capacity - num_ctx_tokens can go negative if the request
                    # batch has already overshot the compute budget. Clamp at 0
                    # and only charge the draft tokens that actually remain
                    # attached to this request.
                    kept_drafts = max(0, min(kept_drafts, capacity - num_ctx_tokens))
                    num_ctx_tokens += kept_drafts

                draft_discard = req.num_draft_tokens - kept_drafts
                if draft_discard > 0:
                    logger.debug(f"Discarding {draft_discard} draft tokens")
                    req.discard_draft_tokens(draft_discard)


class SchedulerPolicyBase(ABC):
    """
    Abstract base class for capacity scheduler policies.
    Each policy implements its own scheduling logic.
    """

    @abstractmethod
    def schedule(
        self, scheduler: "PyCapacityScheduler", active_requests: RequestList
    ) -> tuple[RequestList, RequestList]:
        """
        Schedule requests according to the policy.

        Args:
            scheduler: The capacity scheduler instance (for accessing shared state)
            active_requests: List of active requests to schedule

        Returns:
            Tuple of (scheduled_requests, paused_requests)
        """
        raise NotImplementedError


class MaxRequestsPolicy(SchedulerPolicyBase):
    """
    MaxRequestsScheduler: Simple request count limiting without KV cache checks.
    C++ reference: capacityScheduler.cpp:154-176
    """

    def schedule(
        self, scheduler: "PyCapacityScheduler", active_requests: RequestList
    ) -> tuple[RequestList, RequestList]:
        scheduled_requests: RequestList = []

        for req in active_requests:
            if not scheduler._can_be_scheduled(req):
                continue

            if len(scheduled_requests) >= scheduler.max_num_requests:
                break

            if (
                req.is_encoder_init_state
                or req.is_context_init_state
                or req.is_generation_in_progress_state
            ):
                scheduled_requests.append(req)

        return scheduled_requests, []


class GuaranteedNoEvictPolicy(SchedulerPolicyBase):
    """
    GuaranteedNoEvictScheduler: Reserve blocks for requests to complete without eviction.
    C++ reference: capacityScheduler.cpp:194-331

    Encoder-decoder support: when ``cross_kv_cache_manager`` is configured
    on the parent scheduler and ``no_schedule_until_state=ENCODER_INIT``,
    encoder-init requests are considered in the same *scheduler pass* as
    context/generation requests. This does not mean encoder and decoder
    context execute in the same model iteration: encoder admission only
    admits encoder compute and leaves both KV pools untouched until the
    request transitions to ``CONTEXT_INIT`` on a later decoder-context
    iteration. The in-pass classification preserves the legacy invariant
    that encoder and decoder context never collide on the same self pool
    budget.
    """

    def __init__(self, static_batch: bool = False):
        self.static_batch = static_batch

    def schedule(
        self, scheduler: "PyCapacityScheduler", active_requests: RequestList
    ) -> tuple[RequestList, RequestList]:
        scheduled_requests: RequestList = []
        has_peft = scheduler.peft_cache_manager is not None

        skipping_is_relevant = scheduler._is_skipping_relevant()

        newly_contributed_context_blocks: set[BlockKey] = set()
        newly_contributed_cross_context_blocks: set[BlockKey] = set()
        # Summary caches are populated lazily by _beneficial_to_skip during the
        # pending-loop; enough_available_blocks / decrement_reserved_blocks read
        # them via .get() so only requests that actually walked the tree pay
        # the cost. Mirrors C++ capacityScheduler.cpp's single-walk-per-request.
        summary_by_req, cross_summary_by_req = scheduler._make_prefix_summary_caches()
        if not self.static_batch and skipping_is_relevant:
            newly_contributed_context_blocks, newly_contributed_cross_context_blocks = (
                scheduler._prefill_contributed_blocks(active_requests)
            )

        reserved_blocks = NoEvictScheduledBlocksManager(scheduler.kv_cache_manager)
        reserved_cross_blocks: Optional[NoEvictScheduledBlocksManager] = None
        if scheduler.cross_kv_cache_manager is not None:
            reserved_cross_blocks = NoEvictScheduledBlocksManager(scheduler.cross_kv_cache_manager)

        # PEFT state - only used when has_peft
        claimed_peft_pages = 0
        available_peft_pages = scheduler._get_max_peft_pages() if has_peft else 0
        uniq_task_ids: set[int] = set() if has_peft else None

        pending_requests: RequestList = []
        pending_dis_gen_init_requests: RequestList = []

        # First pass: process in-progress generation and classify requests.
        # Encoder-init and context-init both fall into ``pending_requests``
        # and are budgeted in the second pass; they use distinct pool
        # reservation rules but share ordering.
        for req in active_requests:
            if not scheduler._can_be_scheduled_with_disagg_exception(req):
                continue

            if len(scheduled_requests) >= scheduler.max_num_requests:
                break

            if req.is_generation_in_progress_state:
                scheduled_requests.append(req)
                reserved_blocks.decrement_reserved_blocks(req)
                if reserved_cross_blocks is not None:
                    reserved_cross_blocks.decrement_reserved_blocks(req)

                if has_peft:
                    lora_task_id, is_new_task, peft_pages = scheduler._get_peft_task_info(
                        req, uniq_task_ids
                    )
                    if is_new_task:
                        claimed_peft_pages += peft_pages
                        uniq_task_ids.add(lora_task_id)

            elif req.is_disagg_generation_init_state:
                pending_dis_gen_init_requests.append(req)
            else:
                pending_requests.append(req)

        # Second pass: process pending requests
        if not self.static_batch or len(scheduled_requests) == 0:
            if has_peft:
                available_peft_pages -= claimed_peft_pages

            for requests in [pending_dis_gen_init_requests, pending_requests]:
                for req in requests:
                    if req.is_encoder_init_state and reserved_cross_blocks is None:
                        raise RuntimeError(
                            f"Encoder-init request {req.request_id} requires "
                            "a cross_kv_cache_manager."
                        )

                    # Computed once and reused at the registration sites below, so
                    # the check and the registration cannot drift apart. Mirrors
                    # C++ `skipTrackingApplies` (capacityScheduler.cpp:369-370).
                    skip_tracking_applies = (
                        not self.static_batch
                        and skipping_is_relevant
                        and scheduler._skip_tracking_applies(req)
                    )

                    if skip_tracking_applies and scheduler._beneficial_to_skip(
                        req,
                        newly_contributed_context_blocks,
                        newly_contributed_cross_context_blocks,
                        summary_by_req=summary_by_req,
                        cross_summary_by_req=cross_summary_by_req,
                    ):
                        continue

                    if len(scheduled_requests) >= scheduler.max_num_requests:
                        break

                    # Read cache AFTER _beneficial_to_skip so the
                    # now-populated PrefixReuseSummary is reused by
                    # enough_available_blocks / decrement_reserved_blocks.
                    # Mirrors the inline pattern used by
                    # MaxUtilizationPolicy.schedule and the C++
                    # single-walk-per-request convention.
                    req_id = req.py_request_id
                    cached_summary = summary_by_req.get(
                        req_id
                    ) or scheduler._disabled_prefix_summary(req)
                    cached_cross_summary = cross_summary_by_req.get(
                        req_id
                    ) or scheduler._disabled_prefix_summary(req)

                    if req.is_encoder_init_state:
                        # Encoder admission only admits encoder compute.
                        # KV block budgeting happens when the request is
                        # scheduled as decoder CONTEXT_INIT. Without a cross
                        # manager, the later decoder context cannot satisfy
                        # the dual-pool contract, so fail before running
                        # encoder work.
                        if has_peft:
                            lora_task_id, is_new_task, needed_peft_pages = (
                                scheduler._get_peft_task_info(req, uniq_task_ids)
                            )
                            # A PEFT-page shortage skips to the next request without
                            # registering anything: this request contributes no blocks
                            # in this iteration.
                            if needed_peft_pages > available_peft_pages:
                                continue
                            available_peft_pages -= needed_peft_pages
                            if is_new_task:
                                uniq_task_ids.add(lora_task_id)

                        scheduled_requests.append(req)
                        # No-op today: `_skip_tracking_applies` is context-init-only,
                        # whereas C++ also registers the cross key for admitted
                        # encoder requests — a pre-existing divergence. Call site kept
                        # symmetric so closing that gap stays a one-predicate change.
                        if skip_tracking_applies:
                            scheduler._register_contributed_blocks(
                                req,
                                newly_contributed_context_blocks,
                                newly_contributed_cross_context_blocks,
                                summary_by_req=summary_by_req,
                                cross_summary_by_req=cross_summary_by_req,
                            )

                    elif req.is_context_init_state or req.is_disagg_generation_init_state:
                        enough_blocks = reserved_blocks.enough_available_blocks(
                            req, cached_summary=cached_summary
                        )
                        enough_cross_blocks = True
                        if reserved_cross_blocks is not None:
                            enough_cross_blocks = reserved_cross_blocks.enough_available_blocks(
                                req, cached_summary=cached_cross_summary
                            )

                        if not enough_blocks or not enough_cross_blocks:
                            break

                        # PEFT check only when needed. A shortage skips to the next
                        # request without registering anything: this request
                        # contributes no blocks in this iteration.
                        if has_peft:
                            lora_task_id, is_new_task, needed_peft_pages = (
                                scheduler._get_peft_task_info(req, uniq_task_ids)
                            )
                            if needed_peft_pages > available_peft_pages:
                                continue
                            available_peft_pages -= needed_peft_pages
                            if is_new_task:
                                uniq_task_ids.add(lora_task_id)

                        scheduled_requests.append(req)
                        reserved_blocks.decrement_reserved_blocks(
                            req, cached_summary=cached_summary
                        )
                        if reserved_cross_blocks is not None:
                            reserved_cross_blocks.decrement_reserved_blocks(
                                req, cached_summary=cached_cross_summary
                            )
                        if skip_tracking_applies:
                            scheduler._register_contributed_blocks(
                                req,
                                newly_contributed_context_blocks,
                                newly_contributed_cross_context_blocks,
                                summary_by_req=summary_by_req,
                                cross_summary_by_req=cross_summary_by_req,
                            )

        return scheduled_requests, []


class MaxUtilizationPolicy(SchedulerPolicyBase):
    """
    MaxUtilizationScheduler: Maximize utilization, may pause started requests.
    C++ reference: capacityScheduler.cpp:341-425

    Encoder-decoder support: encoder-init requests are considered in the
    same *scheduler pass* as context/generation requests when
    ``no_schedule_until_state=ENCODER_INIT`` and a
    ``cross_kv_cache_manager`` is configured. Encoder admission only
    schedules encoder compute; self- and cross-pool budgeting happens
    when the request transitions to ``CONTEXT_INIT`` on a later
    decoder-context iteration. Encoder requests are not eligible eviction
    victims (they have no started KV blocks to free).
    """

    def schedule(
        self, scheduler: "PyCapacityScheduler", active_requests: RequestList
    ) -> tuple[RequestList, RequestList]:
        scheduler.kv_cache_manager.start_scheduling()

        skipping_is_relevant = scheduler._is_skipping_relevant()

        scheduled_blocks_manager = MaxUtilizationScheduledBlocksManager(
            scheduler.kv_cache_manager, scheduler.two_step_lookahead
        )
        scheduled_cross_blocks_manager: Optional[MaxUtilizationScheduledBlocksManager] = None
        if scheduler.cross_kv_cache_manager is not None:
            scheduler.cross_kv_cache_manager.start_scheduling()
            scheduled_cross_blocks_manager = MaxUtilizationScheduledBlocksManager(
                scheduler.cross_kv_cache_manager, scheduler.two_step_lookahead
            )

        num_scheduled_peft_pages = 0
        seen_task_ids: set[int] = set()

        newly_contributed_context_blocks, _ = scheduler._prefill_contributed_blocks(active_requests)
        # Summary cache populated lazily by _beneficial_to_skip; consumed by
        # prepare_blocks_if_schedulable. See comment in
        # GuaranteedNoEvictPolicy.schedule for rationale.
        summary_by_req, _ = scheduler._make_prefix_summary_caches()

        def is_started_request(req: LlmRequest) -> bool:
            if not scheduler._can_be_scheduled(req):
                return False
            # Encoder-init requests have not allocated any self-pool blocks
            # yet, so they are never started in the eviction sense.
            return (
                req.is_context_init_state and not req.is_first_context_chunk
            ) or req.is_generation_in_progress_state

        scheduled_requests: RequestList = []
        paused_requests: RequestList = []

        requests_list = list(active_requests)
        req_it_end = len(requests_list)
        req_it = 0

        while req_it < req_it_end:
            req = requests_list[req_it]
            logger.debug(f"MaxUtilizationScheduler: scheduling request ID {req.request_id}")

            if not scheduler._can_be_scheduled_with_disagg_exception(req):
                logger.debug(
                    f"MaxUtilizationScheduler: request ID {req.request_id} "
                    "cannot / should not be scheduled"
                )
                req_it += 1
                continue

            if req.is_encoder_init_state and scheduled_cross_blocks_manager is None:
                raise RuntimeError(
                    f"Encoder-init request {req.request_id} requires a cross_kv_cache_manager."
                )

            # No cross tracking on this path (C++ passes std::nullopt for
            # crossSummary), so pass None and skip the cross-pool walk entirely.
            if skipping_is_relevant and scheduler._beneficial_to_skip(
                req,
                newly_contributed_context_blocks,
                None,
                summary_by_req=summary_by_req,
            ):
                req_it += 1
                continue

            was_scheduled, num_scheduled_peft_pages = self._try_scheduling_request(
                scheduler,
                req,
                scheduled_requests,
                scheduled_blocks_manager,
                scheduled_cross_blocks_manager,
                num_scheduled_peft_pages,
                seen_task_ids,
                cached_summary=summary_by_req.get(req.py_request_id)
                or scheduler._disabled_prefix_summary(req),
            )

            if was_scheduled:
                logger.debug(f"MaxUtilizationScheduler: request ID {req.request_id} -> start")
                # Register only now. The failure branch below pauses a started request and
                # retries this same request without advancing req_it; registering at check
                # time would put this request's own first_new_block in the set and make it
                # skip itself on that retry — wasting the capacity the pause just freed.
                if skipping_is_relevant:
                    scheduler._register_contributed_blocks(
                        req,
                        newly_contributed_context_blocks,
                        None,
                        summary_by_req=summary_by_req,
                    )
                req_it += 1
            else:
                last_started_idx = None
                for i in range(req_it_end - 1, req_it - 1, -1):
                    if is_started_request(requests_list[i]):
                        last_started_idx = i
                        break

                if last_started_idx is not None:
                    paused_req = requests_list[last_started_idx]
                    scheduler.kv_cache_manager.scheduling_remove_sequence(paused_req.py_request_id)
                    if scheduler.cross_kv_cache_manager is not None:
                        scheduler.cross_kv_cache_manager.scheduling_remove_sequence(
                            paused_req.py_request_id
                        )
                    paused_requests.append(paused_req)
                    logger.debug(
                        f"MaxUtilizationScheduler: request ID {paused_req.request_id} -> pause"
                    )
                    req_it_end = last_started_idx
                else:
                    break

        return scheduled_requests, paused_requests

    def _try_scheduling_request(
        self,
        scheduler: "PyCapacityScheduler",
        req: LlmRequest,
        scheduled_requests: RequestList,
        scheduled_blocks_manager: "MaxUtilizationScheduledBlocksManager",
        scheduled_cross_blocks_manager: Optional["MaxUtilizationScheduledBlocksManager"],
        num_scheduled_peft_pages: int,
        seen_task_ids: set[int],
        cached_summary: Optional[PrefixReuseSummary] = None,
    ) -> tuple[bool, int]:
        if len(scheduled_requests) >= scheduler.max_num_requests:
            return False, num_scheduled_peft_pages

        # Encoder-init: no KV blocks are needed until the later decoder
        # context admission. Still require the cross manager so a
        # misconfigured enc-dec runtime fails before running encoder work.
        if req.is_encoder_init_state:
            blocks_if_scheduled = None
            cross_blocks_if_scheduled = None
        else:
            blocks_if_scheduled = scheduled_blocks_manager.prepare_blocks_if_schedulable(
                req, cached_summary=cached_summary
            )
            if blocks_if_scheduled is None:
                return False, num_scheduled_peft_pages
            cross_blocks_if_scheduled: Optional[dict] = None
            if scheduled_cross_blocks_manager is not None:
                cross_blocks_if_scheduled = (
                    scheduled_cross_blocks_manager.prepare_blocks_if_schedulable(req)
                )
                if cross_blocks_if_scheduled is None:
                    return False, num_scheduled_peft_pages

        # PEFT check only when needed
        if scheduler.peft_cache_manager is not None:
            lora_task_id, is_new_task, num_required_peft_pages = scheduler._get_peft_task_info(
                req, seen_task_ids
            )
            logger.debug(
                f"MaxUtilizationScheduler: request ID {req.request_id} "
                f"required peft pages: {num_required_peft_pages}"
            )
            max_peft_pages = scheduler._get_max_peft_pages()
            if num_required_peft_pages + num_scheduled_peft_pages > max_peft_pages:
                return False, num_scheduled_peft_pages
            logger.debug(
                f"MaxUtilizationScheduler: scheduled peft pages: {num_required_peft_pages}"
            )
            num_scheduled_peft_pages += num_required_peft_pages
            if is_new_task:
                seen_task_ids.add(lora_task_id)

        if blocks_if_scheduled is not None:
            scheduled_blocks_manager.update_scheduled_blocks(blocks_if_scheduled)
        if scheduled_cross_blocks_manager is not None and cross_blocks_if_scheduled is not None:
            scheduled_cross_blocks_manager.update_scheduled_blocks(cross_blocks_if_scheduled)
        scheduled_requests.append(req)
        return True, num_scheduled_peft_pages


class NoEvictScheduledBlocksManager:
    """
    Python equivalent of C++ kv_cache_manager::NoEvictScheduledBlocksManager.
    Tracks available blocks per window size for GUARANTEED_NO_EVICT scheduling.

    Reference: cpp/tensorrt_llm/batch_manager/scheduledBlocksManager.h:29-62
    """

    def __init__(self, kv_cache_manager):
        """
        Initialize with free blocks from KVCacheManager.
        C++ equivalent: mAvailableBlocks = mKvCacheManager.getBlockManager().getNumFreeBlocksPerWindowSize()
        """
        self.kv_cache_manager = kv_cache_manager
        stats = kv_cache_manager.get_kv_cache_stats()
        self.available_blocks: dict[int, int] = dict(stats.num_free_blocks_per_window_size)

    def decrement_reserved_blocks(
        self, req: LlmRequest, cached_summary: Optional[PrefixReuseSummary] = None
    ) -> None:
        """
        Decrement available blocks by the blocks needed to complete this request.

        If ``cached_summary`` (a ``PrefixReuseSummary``) is provided, it is forwarded to
        ``get_remaining_blocks_to_completion`` so the C++ side skips re-walking the radix tree.
        C++ reference: scheduledBlocksManager.h:40-46
        """
        for window_size in self.available_blocks:
            needed = _call_with_optional_summary(
                self.kv_cache_manager.get_remaining_blocks_to_completion,
                req,
                window_size,
                cached_summary=cached_summary,
            )
            self.available_blocks[window_size] -= needed

    def enough_available_blocks(
        self, req: LlmRequest, cached_summary: Optional[PrefixReuseSummary] = None
    ) -> bool:
        """
        Check if there are enough available blocks for this request across all window sizes.

        If ``cached_summary`` (a ``PrefixReuseSummary``) is provided, it is forwarded to
        ``get_remaining_blocks_to_completion`` so the C++ side skips re-walking the radix tree.
        C++ reference: scheduledBlocksManager.h:48-57
        """
        return all(
            _call_with_optional_summary(
                self.kv_cache_manager.get_remaining_blocks_to_completion,
                req,
                ws,
                cached_summary=cached_summary,
            )
            <= avail
            for ws, avail in self.available_blocks.items()
        )


class MaxUtilizationScheduledBlocksManager:
    """
    Python equivalent of C++ kv_cache_manager::MaxUtilizationScheduledBlocksManager.
    Tracks scheduled blocks per window size for MAX_UTILIZATION scheduling.

    Reference: cpp/tensorrt_llm/batch_manager/scheduledBlocksManager.h:64-117
    """

    def __init__(self, kv_cache_manager, two_steps_look_ahead: bool):
        """
        Initialize scheduled blocks count per window size.
        C++ equivalent: iterate windowSizes and set mNumScheduledBlocks[windowSize] = 0
        """
        self.kv_cache_manager = kv_cache_manager
        self.two_steps_look_ahead = two_steps_look_ahead
        window_sizes = set(kv_cache_manager.max_attention_window_vec)
        self.num_scheduled_blocks: dict[int, int] = {ws: 0 for ws in window_sizes}

    def prepare_blocks_if_schedulable(
        self, req: LlmRequest, cached_summary: Optional[PrefixReuseSummary] = None
    ) -> Optional[dict[int, int]]:
        """
        Check if request can be scheduled and return new block counts if so.
        Returns None if request cannot fit.

        If ``cached_summary`` (a ``PrefixReuseSummary``) is provided, it is forwarded to
        ``get_needed_blocks_one_step`` so the C++ side skips re-walking the radix tree.
        C++ reference: scheduledBlocksManager.h:80-100
        """
        blocks_if_scheduled = {}
        for window_size, num_scheduled in self.num_scheduled_blocks.items():
            required = _call_with_optional_summary(
                self.kv_cache_manager.get_needed_blocks_one_step,
                req,
                self.two_steps_look_ahead,
                window_size,
                cached_summary=cached_summary,
            )
            logger.debug(
                f"MaxUtilizationScheduler: request ID {req.request_id} "
                f"required blocks {required} for {window_size} window size"
            )
            scheduled_total = num_scheduled + required
            has_free = self.kv_cache_manager.scheduling_has_free_blocks(
                scheduled_total, window_size
            )
            if not has_free:
                return None
            blocks_if_scheduled[window_size] = scheduled_total
        return blocks_if_scheduled

    def update_scheduled_blocks(self, blocks: dict[int, int]) -> None:
        """
        Update the scheduled blocks after successfully scheduling a request.
        C++ reference: scheduledBlocksManager.h:102-110
        """
        assert len(blocks) == len(self.num_scheduled_blocks), (
            f"Block count mismatch: {len(blocks)} vs {len(self.num_scheduled_blocks)}"
        )
        for window_size, blocks_if_scheduled in blocks.items():
            logger.debug(
                f"MaxUtilizationScheduler: scheduled blocks {blocks_if_scheduled} "
                f"for window size {window_size}"
            )
            self.num_scheduled_blocks[window_size] = blocks_if_scheduled


class PyCapacityScheduler:
    """
    Python implementation of the C++ CapacityScheduler.
    Aligned 1:1 with C++ logic in cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp.
    Supports Multiple Window Sizes (VSWA), block reuse optimization, and all policies.

    Policies:
    - MaxRequestsScheduler: No KV cache manager, simple request count limit
    - GuaranteedNoEvictScheduler: Reserve blocks for completion, no eviction
    - StaticBatchScheduler: Only schedule when no requests are active
    - MaxUtilizationScheduler: Maximize utilization, may pause requests

    Reference: cpp/include/tensorrt_llm/batch_manager/capacityScheduler.h
    """

    def __init__(
        self,
        max_num_requests: int,
        kv_cache_manager: object | None = None,
        peft_cache_manager: object | None = None,
        scheduler_policy: CapacitySchedulerPolicy = CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        cross_kv_cache_manager: object | None = None,
        two_step_lookahead: bool = False,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        no_schedule_after_state: LlmRequestState = LlmRequestState.GENERATION_COMPLETE,
        enable_prefix_aware_scheduling: bool = True,
    ) -> None:
        """
        Initialize the capacity scheduler.

        Args:
            max_num_requests: Maximum number of requests to schedule
            kv_cache_manager: KV cache manager (None for MaxRequestsScheduler)
            peft_cache_manager: PEFT/LoRA cache manager (optional)
            scheduler_policy: Scheduling policy
            cross_kv_cache_manager: Cross-attention KV cache manager for encoder-decoder
            two_step_lookahead: Enable two-step lookahead for MAX_UTILIZATION
            no_schedule_until_state: Don't schedule until this state is reached
            no_schedule_after_state: Don't schedule after this state is reached
            enable_prefix_aware_scheduling: Use KV prefix-reuse estimates for scheduler decisions
        """
        self.max_num_requests = max_num_requests
        self.kv_cache_manager = kv_cache_manager
        self.peft_cache_manager = peft_cache_manager
        self.cross_kv_cache_manager = cross_kv_cache_manager
        self.scheduler_policy = scheduler_policy
        self.two_step_lookahead = two_step_lookahead
        self.no_schedule_until_state = no_schedule_until_state
        self.no_schedule_after_state = no_schedule_after_state
        self.enable_prefix_aware_scheduling = enable_prefix_aware_scheduling
        # Cache state values to avoid repeated .value access (optimization)
        self._no_schedule_until_state_value = no_schedule_until_state.value
        self._no_schedule_after_state_value = no_schedule_after_state.value

        # Initialize the appropriate policy
        self._policy = self._create_policy()

    def _create_policy(self) -> SchedulerPolicyBase:
        """Create the appropriate policy based on configuration."""
        if self.kv_cache_manager is None:
            return MaxRequestsPolicy()
        elif self.scheduler_policy == CapacitySchedulerPolicy.MAX_UTILIZATION:
            return MaxUtilizationPolicy()
        elif self.scheduler_policy == CapacitySchedulerPolicy.GUARANTEED_NO_EVICT:
            return GuaranteedNoEvictPolicy(static_batch=False)
        elif self.scheduler_policy == CapacitySchedulerPolicy.STATIC_BATCH:
            return GuaranteedNoEvictPolicy(static_batch=True)
        else:
            raise ValueError(f"Unsupported scheduler policy: {self.scheduler_policy}")

    def _can_be_scheduled(self, req: LlmRequest) -> bool:
        """
        Check if request is within the schedulable state range.
        Returns True if request has reached no_schedule_until_state
        but has not yet reached no_schedule_after_state.
        Optimized: use state_value property to avoid enum object creation
        """
        if is_decoder_context_request_waiting_for_encoder_output(req):
            return False
        # Use state_value property (returns int directly, avoids enum object creation)
        state_value = req.state_value
        # Inline comparison: must have reached until_state but not after_state
        return (
            state_value >= self._no_schedule_until_state_value
            and state_value < self._no_schedule_after_state_value
        )

    def _is_skipping_relevant(self) -> bool:
        """
        Check if block reuse skip optimization is relevant.
        Disabled for VSWA (Variable Sliding Window Attention).
        C++ reference: capacityScheduler.cpp:207-208, 348
        """
        if self.kv_cache_manager is None:
            return False
        if not self.enable_prefix_aware_scheduling:
            return False
        if self.kv_cache_manager.is_variable_window:
            return False
        if (
            self.cross_kv_cache_manager is not None
            and self.cross_kv_cache_manager.is_variable_window
        ):
            return False
        return True

    def _prefill_contributed_blocks(
        self, active_requests: RequestList
    ) -> tuple[set[BlockKey], set[BlockKey]]:
        """
        Collect blocks contributed by chunked context requests already executing.
        These blocks can be reused by later requests.

        C++ reference: capacityScheduler.cpp:34-68 (prefillWithChunkedContextsAlreadyExecuting)
        """
        newly_contributed_context_blocks: set[BlockKey] = set()
        newly_contributed_cross_context_blocks: set[BlockKey] = set()

        if self.kv_cache_manager is None or not self.enable_prefix_aware_scheduling:
            return newly_contributed_context_blocks, newly_contributed_cross_context_blocks

        enable_block_reuse = self.kv_cache_manager.enable_block_reuse
        cross_enable_reuse = (
            self.cross_kv_cache_manager is not None
            and self.cross_kv_cache_manager.enable_block_reuse
        )

        for req in active_requests:
            # Check: isContextInitState() && !isFirstContextChunk()
            if req.is_context_init_state and not req.is_first_context_chunk:
                # Chunked context request already executing
                if enable_block_reuse:
                    unique_tokens = req.get_unique_tokens(0)
                    summary = self.kv_cache_manager.analyze_prefix_reuse(unique_tokens, req)
                    if summary.first_new_block is not None:
                        newly_contributed_context_blocks.add(summary.first_new_block)

                if cross_enable_reuse:
                    encoder_unique_tokens = req.get_encoder_unique_tokens()
                    if encoder_unique_tokens is not None:
                        summary = self.cross_kv_cache_manager.analyze_prefix_reuse(
                            encoder_unique_tokens, req
                        )
                        if summary.first_new_block is not None:
                            newly_contributed_cross_context_blocks.add(summary.first_new_block)

        return newly_contributed_context_blocks, newly_contributed_cross_context_blocks

    def _make_prefix_summary_caches(self) -> tuple[PrefixSummaryCache, PrefixSummaryCache]:
        """Build empty caches for `PrefixReuseSummary` keyed by `py_request_id`."""
        return {}, {}

    def _skip_tracking_applies(self, req: LlmRequest) -> bool:
        """Whether this request participates in duplicate-deferral tracking at all.

        Gates both `_beneficial_to_skip` and `_register_contributed_blocks` so the
        check and the registration can never drift apart. Callers hoist this into
        one per-request local and reuse it at every site.

        Mirrors C++ `isFirstChunkContext` (capacityScheduler.cpp:323-324, :547-548),
        including its defensive `!isDisaggGenerationInitState()`: that state is
        disjoint from CONTEXT_INIT today, so the clause is redundant, but keeping
        it here means the whole predicate lives in exactly one place.
        """
        if not self.enable_prefix_aware_scheduling:
            return False
        return (
            req.is_context_init_state
            and req.is_first_context_chunk
            and not req.is_disagg_generation_init_state
        )

    def _ctx_first_new_block(
        self, req: LlmRequest, summary_by_req: Optional[PrefixSummaryCache] = None
    ) -> Optional[BlockKey]:
        """Return the self-pool firstNewBlock key for `req`, or None if there is none.

        Populates `summary_by_req` on the way so later helpers
        (`enough_available_blocks`, `decrement_reserved_blocks`) reuse the same
        radix-tree walk. This mirrors the C++ single-walk-per-request convention.
        """
        if self.kv_cache_manager is None or not self.kv_cache_manager.enable_block_reuse:
            return None
        req_id = req.py_request_id
        summary = summary_by_req.get(req_id) if summary_by_req is not None else None
        if summary is None:
            unique_tokens = req.get_unique_tokens(0)
            summary = self.kv_cache_manager.analyze_prefix_reuse(unique_tokens, req)
            if summary_by_req is not None:
                summary_by_req[req_id] = summary
        return summary.first_new_block

    def _cross_first_new_block(
        self, req: LlmRequest, cross_summary_by_req: Optional[PrefixSummaryCache] = None
    ) -> Optional[BlockKey]:
        """Return the cross-pool firstNewBlock key for `req`, or None if there is none."""
        if (
            self.cross_kv_cache_manager is None
            or not self.cross_kv_cache_manager.enable_block_reuse
        ):
            return None
        req_id = req.py_request_id
        summary = cross_summary_by_req.get(req_id) if cross_summary_by_req is not None else None
        if summary is None:
            encoder_unique_tokens = req.get_encoder_unique_tokens()
            if encoder_unique_tokens is None:
                return None
            summary = self.cross_kv_cache_manager.analyze_prefix_reuse(encoder_unique_tokens, req)
            if cross_summary_by_req is not None:
                cross_summary_by_req[req_id] = summary
        return summary.first_new_block

    def _beneficial_to_skip(
        self,
        req: LlmRequest,
        newly_contributed_context_blocks: set[BlockKey],
        newly_contributed_cross_context_blocks: Optional[set[BlockKey]],
        summary_by_req: Optional[PrefixSummaryCache] = None,
        cross_summary_by_req: Optional[PrefixSummaryCache] = None,
    ) -> bool:
        """
        Check if it's beneficial to skip this request.
        A request should be skipped if it can reuse blocks contributed by
        already scheduled context requests.

        Pure with respect to the contribution sets: this does NOT register the
        request's own firstNewBlock. Callers must invoke
        `_register_contributed_blocks` once the request has actually been
        scheduled — registering at check time would defer later duplicates on
        behalf of a contributor the budget checks then reject, and in
        MaxUtilization it would make a request skip itself on the retry that
        follows a pause.

        `newly_contributed_cross_context_blocks=None` means the caller does no
        cross-pool tracking, and suppresses the cross walk entirely. Mirrors the
        `std::nullopt` crossSummary the C++ MaxUtilization path passes.

        C++ reference: capacityScheduler.cpp (beneficialToSkip / oneManagerBeneficialToSkip)
        """
        if not self._skip_tracking_applies(req):
            return False

        ctx_new_block = self._ctx_first_new_block(req, summary_by_req)
        if ctx_new_block is not None and ctx_new_block in newly_contributed_context_blocks:
            return True
        if newly_contributed_cross_context_blocks is None:
            return False
        cross_new_block = self._cross_first_new_block(req, cross_summary_by_req)
        if (
            cross_new_block is not None
            and cross_new_block in newly_contributed_cross_context_blocks
        ):
            return True
        return False

    def _register_contributed_blocks(
        self,
        req: LlmRequest,
        newly_contributed_context_blocks: set[BlockKey],
        newly_contributed_cross_context_blocks: Optional[set[BlockKey]],
        summary_by_req: Optional[PrefixSummaryCache] = None,
        cross_summary_by_req: Optional[PrefixSummaryCache] = None,
    ) -> None:
        """
        Register the blocks this request will newly contribute to the reuse tree.

        Call only after the request has been scheduled. This upholds the
        invariant that no request is deferred in an iteration where its
        contributor was not scheduled.

        `newly_contributed_cross_context_blocks=None` means the caller does no
        cross-pool tracking, and suppresses the cross walk entirely. Mirrors the
        `std::nullopt` crossSummary the C++ MaxUtilization path passes.

        C++ reference: capacityScheduler.cpp (registerContributedBlocks)
        """
        if not self._skip_tracking_applies(req):
            return

        ctx_new_block = self._ctx_first_new_block(req, summary_by_req)
        if ctx_new_block is not None:
            newly_contributed_context_blocks.add(ctx_new_block)
        if newly_contributed_cross_context_blocks is None:
            return
        cross_new_block = self._cross_first_new_block(req, cross_summary_by_req)
        if cross_new_block is not None:
            newly_contributed_cross_context_blocks.add(cross_new_block)

    def _disabled_prefix_summary(self, req: LlmRequest) -> Optional[PrefixReuseSummary]:
        if self.enable_prefix_aware_scheduling:
            return None
        if req.is_context_init_state and req.is_first_context_chunk:
            return _zero_prefix_reuse_summary()
        return None

    def _get_max_peft_pages(self) -> int:
        """Get maximum PEFT cache pages."""
        if self.peft_cache_manager is None:
            return 2**31 - 1  # INT_MAX equivalent
        return self.peft_cache_manager.max_device_pages

    def _get_peft_pages_for_request(self, req: LlmRequest) -> int:
        """Get PEFT pages needed for a request."""
        if self.peft_cache_manager is None:
            return 0
        return self.peft_cache_manager.determine_num_pages(req)

    def _get_peft_task_info(
        self, req: LlmRequest, seen_task_ids: set[int]
    ) -> tuple[Optional[int], bool, int]:
        """
        Get PEFT task information for a request.
        Returns (lora_task_id, is_new_task, required_pages).
        """
        lora_task_id = getattr(req, "lora_task_id", None)
        is_new_task = lora_task_id is not None and lora_task_id not in seen_task_ids
        required_pages = self._get_peft_pages_for_request(req) if is_new_task else 0
        return lora_task_id, is_new_task, required_pages

    def _can_be_scheduled_with_disagg_exception(self, req: LlmRequest) -> bool:
        """
        Check if request can be scheduled, with exception for disagg generation init state.
        Disagg generation init requests bypass the normal state gating.
        """
        if req.is_disagg_generation_init_state:
            return True
        return self._can_be_scheduled(req)

    def schedule_request(
        self, active_requests: RequestList
    ) -> tuple[RequestList, RequestList, RequestList]:
        """
        Schedule requests based on the configured policy.

        Args:
            active_requests: List of active requests to consider

        Returns:
            Tuple of (fitting_requests, fitting_disagg_gen_init_requests, paused_requests)

        C++ reference: capacityScheduler.cpp:488-539 (CapacityScheduler::operator())
        """
        scheduled, paused = self._policy.schedule(self, active_requests)

        fitting_requests, fitting_disagg_gen_init_requests = self._classify_output(scheduled)

        logger.debug(
            f"[Summary] Capacity scheduler allows {len(fitting_requests)} requests, "
            f"pauses {len(paused)} requests"
        )

        return fitting_requests, fitting_disagg_gen_init_requests, paused

    def _classify_output(self, scheduled_requests: RequestList) -> tuple[RequestList, RequestList]:
        """
        Separate scheduled requests into normal requests and disagg gen init requests.
        C++ reference: capacityScheduler.cpp:522-534
        """
        fitting_requests: RequestList = []
        fitting_disagg_gen_init_requests: RequestList = []
        for req in scheduled_requests:
            if req.is_disagg_generation_init_state:
                fitting_disagg_gen_init_requests.append(req)
            else:
                fitting_requests.append(req)
        return fitting_requests, fitting_disagg_gen_init_requests


class SimpleUnifiedScheduler(RequestScheduler):
    def __init__(
        self,
        max_batch_size: int,
        max_num_tokens: int,
        kv_cache_manager: object | None,
        peft_cache_manager: object | None,
        scheduler_policy: CapacitySchedulerPolicy,
        ctx_chunk_config: Optional[tuple[ContextChunkingPolicy, int]] = None,
        cross_kv_cache_manager: object | None = None,
        two_step_lookahead: bool = False,
        scheduler_capacity: Optional[int] = None,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        enable_prefix_aware_scheduling: bool = True,
    ) -> None:
        # Use scheduler_capacity if provided, otherwise fall back to max_batch_size
        # scheduler_capacity may differ from max_batch_size (e.g., adjusted for attention_dp + disagg)
        capacity = scheduler_capacity if scheduler_capacity is not None else max_batch_size

        # 1. Initialize Python Capacity Scheduler
        # Now fully aligned with C++ CapacityScheduler
        self.capacity_scheduler = PyCapacityScheduler(
            max_num_requests=capacity,
            kv_cache_manager=kv_cache_manager,
            peft_cache_manager=peft_cache_manager,
            scheduler_policy=scheduler_policy,
            cross_kv_cache_manager=cross_kv_cache_manager,
            two_step_lookahead=two_step_lookahead,
            no_schedule_until_state=no_schedule_until_state,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
        )

        # 2. Initialize Python MicroBatch Scheduler
        py_chunk_config = None
        if ctx_chunk_config:
            py_chunk_config = ContextChunkingConfig(
                _to_chunking_policy(ctx_chunk_config[0]), ctx_chunk_config[1]
            )

        self.micro_batch_scheduler = PyMicroBatchScheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=py_chunk_config,
            no_schedule_until_state=no_schedule_until_state,
        )
        self._rejected_requests: list[tuple[LlmRequest, str]] = []

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return (
            self.micro_batch_scheduler.no_schedule_until_state,
            self.micro_batch_scheduler.no_schedule_after_state,
        )

    def take_lost_kv_requests(self) -> list[tuple[LlmRequest, str]]:
        rejected, self._rejected_requests = self._rejected_requests, []
        return rejected

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        # Step 1: Capacity Check (Who fits in memory?)
        fitting_requests, fitting_disagg_gen_init, paused_requests = (
            self.capacity_scheduler.schedule_request(active_requests)
        )
        batch_requests, rejected = _filter_unschedulable_chunked_contexts(
            fitting_requests, inflight_request_ids, self.micro_batch_scheduler
        )
        for req, error_msg in rejected:
            if all(existing is not req for existing, _ in self._rejected_requests):
                self._rejected_requests.append((req, error_msg))

        # Step 2: MicroBatch Check (Who fits in token budget? + Chunking)
        encoder_requests, context_requests, generation_requests = (
            self.micro_batch_scheduler.schedule(batch_requests, inflight_request_ids)
        )

        return SchedulerOutput(
            encoder_requests=encoder_requests,
            context_requests=context_requests,
            generation_requests=generation_requests,
            paused_requests=paused_requests,
            fitting_disagg_gen_init_requests=fitting_disagg_gen_init,
            num_fitting_requests=len(fitting_requests) - len(rejected),
        )

    def can_schedule(self, requests: RequestList) -> bool:
        requests = drop_decoder_context_requests_waiting_for_encoder_output(requests)
        # Dry run capacity check
        fitting, _, _ = self.capacity_scheduler.schedule_request(requests)
        return len(fitting) == len(requests)
