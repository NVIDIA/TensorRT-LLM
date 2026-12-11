# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request schedulers used by the PyTorch executor."""

import dataclasses
import inspect
from abc import ABC, abstractmethod
from collections import namedtuple
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, TypeAlias, TypeVar

from strenum import StrEnum

from tensorrt_llm.bindings import internal as tb_internal
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy
from tensorrt_llm.logger import logger

# Assuming these imports exist in your environment
from ..llm_request import (
    LlmRequest,
    LlmRequestState,
    MultimodalEncoderRequestState,
    format_multimodal_encoder_output_budget_error,
    is_multimodal_encoder_ready,
)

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
            "scheduled_mm_encoder_items",
            "recompute_paused_requests",
        ],
    )
):
    """Scheduler result.

    ``scheduled_mm_encoder_items`` defaults to ``None``. The V2-only
    ``recompute_paused_requests`` defaults to a fresh empty list so existing
    V1 schedulers can keep constructing the original six-field output.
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
        )


def is_decoder_context_request_waiting_for_encoder_output(req: LlmRequest) -> bool:
    """Return whether decoder-context scheduling is blocked on encoder output."""
    if not req.is_context_init_state:
        return False

    ready_event = getattr(req, "py_encoder_output_ready_event", None)
    return ready_event is not None and not ready_event.query()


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


def _get_forced_context_chunk_size(req: LlmRequest) -> int:
    next_point = min(
        (point for point in req.expect_snapshot_points if point > req.context_current_position),
        default=None,
    )
    if next_point is None:
        return req.context_remaining_length
    next_position = min(next_point, req.prompt_len)
    return max(0, next_position - req.context_current_position)


def _is_forced_context_chunk_boundary(req: LlmRequest, chunk_size: int) -> bool:
    next_position = req.context_current_position + chunk_size
    return next_position >= req.prompt_len or next_position in req.expect_snapshot_points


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
    leader_context_chunks: dict[int, tuple[int, int]] | None = None
    """On a pipeline-parallel rank that received this batch from a first rank
    that opted in (``TLLM_PP_ADOPT_LEADER_SCHEDULE=1`` or ``TLLM_PP_STAGE_AGREE=1``):
    request id -> ``(context_current_position, context_chunk_size)`` of every
    context request, as the first rank scheduled it. ``None`` otherwise, and on
    the rank that scheduled the batch itself."""
    leader_first_context_chunks: set[int] | None = None
    """On a pipeline-parallel rank that received this batch from the first rank
    with ``TLLM_PP_STAGE_AGREE=1``: ids of the context requests whose first chunk
    the first rank admitted in this batch, i.e. whose position is the prefix it
    reused. ``None`` otherwise."""
    leader_reuse_proposals: dict[int, int | None] | None = None
    """On a pipeline-parallel rank that received this batch from the first rank
    with ``TLLM_PP_STAGE_AGREE=1``: request id -> reuse depth the first rank
    proposes for a waiting first chunk (None: drop this rank's reservation of
    it). ``None`` otherwise."""
    leader_context_admission_order: list[int] | None = None
    """On a pipeline-parallel rank that received this batch from a first rank
    with ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1``: ids of the context requests in
    the order the first rank's scheduler pass allocated their chunks, which
    need not be the batch order. ``None`` otherwise."""
    leader_subagent_idle_drops: list[str] | None = None
    """On a pipeline-parallel rank that received this batch from a first rank
    with ``TLLM_KV_SUBAGENT_IDLE_DROP_S`` on: keys of the idle child chains the
    first rank demoted at this pass, which this rank demotes too
    (``subagent_idle_drop.py``). ``None`` otherwise."""
    leader_longchain_ops: list[tuple[str, str, int]] | None = None
    """On a pipeline-parallel rank that received this batch from a first rank
    with ``TLLM_KV_LONGCHAIN_PROTECT_ISL`` on: the (kind, key, generation)
    pin, release and drop operations the first rank applied at this pass,
    which this rank applies too (``longchain_protect.py``). ``None``
    otherwise."""

    def __init__(self):
        self.encoder_requests: RequestList = []
        self.context_requests_chunking: RequestList = []
        self.context_requests_last_chunk: RequestList = []
        self.generation_requests: RequestList = []
        self.paused_requests: RequestList = []
        self.recompute_paused_requests: RequestList = []
        self.added_inflight_req_ids: list[int] = []
        self.scheduled_mm_encoder_items: dict[int, list[int]] | None = None
        # The leader_* attributes above stay class-level None unless a schedule
        # message that carries the pipeline-parallel fields sets them
        # (SerializableSchedulerOutput.to_scheduler_result).

    @property
    def is_generation_only(self) -> bool:
        return self.num_context_requests == 0 and all(
            len(req.draft_tokens) == 0 for req in self.generation_requests
        )

    @property
    def can_run_cuda_graph(self) -> bool:
        return self.num_context_requests == 0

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

    def adopt_context_chunk(self, request: LlmRequest, chunk_size: int) -> bool:
        """Take a context chunk that another pipeline-parallel rank scheduled.

        A non-first pipeline rank forwards the batch the first rank scheduled,
        but runs its own scheduler pass, which can size or admit a context
        request differently. This sets the chunk the first rank chose. Only
        schedulers that allocate KV cache while scheduling must also allocate
        it here; the default only sets the size, because the KV cache is then
        sized from the batch in ``prepare_resources``.

        Returns False when the chunk's KV cache cannot be allocated.
        """
        request.context_chunk_size = chunk_size
        return True

    def adopt_generation_step(self, request: LlmRequest) -> bool:
        """Take a generation step that another pipeline-parallel rank scheduled.

        The counterpart of ``adopt_context_chunk`` for a generation request this
        rank's own pass did not schedule. Only schedulers that allocate KV cache
        while scheduling have anything to do; the default succeeds.
        """
        return True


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

    # The six pipeline-parallel fields below are class-level defaults, not
    # dataclass fields: an instance carries them only when the first rank opted
    # into one of their knobs (from_scheduler_result), so without the knobs the
    # pickled message is the one without these fields.
    context_chunks = None
    """Request id -> ``(context_current_position, context_chunk_size)`` of every
    scheduled context request. The request ids alone do not say how much of each
    prompt the step runs; a receiving rank sizes the chunk with its own scheduler
    pass, which need not reach the same result (``ScheduledRequests.leader_context_chunks``).
    Recorded only with ``TLLM_PP_ADOPT_LEADER_SCHEDULE=1`` or ``TLLM_PP_STAGE_AGREE=1``
    (``pp_stage_agree.py``); ``None`` otherwise, and the receiving ranks then size
    every chunk with their own pass."""
    context_first_chunks = None
    """Ids of the scheduled context requests whose first chunk this step admits
    (their position is the reused prefix). Recorded only with
    ``TLLM_PP_STAGE_AGREE=1`` (``pp_stage_agree.py``); ``None`` otherwise."""
    reuse_proposals = None
    """Request id -> reuse depth the first rank proposes for a waiting first
    chunk, which every other rank claims and answers (None: drop the claim).
    ``TLLM_PP_STAGE_AGREE=1`` only; ``None`` otherwise."""
    context_admission_order = None
    """Ids of the scheduled context requests in the order the scheduler pass
    allocated their chunks (the batch lists them in another order). Recorded
    only with ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1`` (``pp_stage_agree.py``);
    ``None`` otherwise."""
    subagent_idle_drops = None
    """Keys of the idle child chains the first rank demoted at this pass, which
    every other rank demotes at the same pass. ``TLLM_KV_SUBAGENT_IDLE_DROP_S``
    only (``subagent_idle_drop.py``); ``None`` otherwise."""
    longchain_ops = None
    """The (kind, key, generation) long-chain operations the first rank applied
    at this pass, which every other rank applies at the same pass.
    ``TLLM_KV_LONGCHAIN_PROTECT_ISL`` only (``longchain_protect.py``); ``None``
    otherwise."""

    #: Names of the pipeline-parallel fields, in the order they are attached.
    PP_FIELDS = (
        "context_chunks",
        "context_first_chunks",
        "reuse_proposals",
        "context_admission_order",
        "subagent_idle_drops",
        "longchain_ops",
    )

    @classmethod
    def from_scheduler_result(
        cls,
        scheduled_requests: ScheduledRequests,
        fitting_disagg_gen_init_requests: RequestList,
        num_fitting_requests: int,
        wait_for_disagg_gen_transfer_progress: bool = False,
        record_context_chunks: bool = False,
        record_first_chunks: bool = False,
        reuse_proposals: dict[int, int | None] | None = None,
        context_admission_order: list[int] | None = None,
        subagent_idle_drops: list[str] | None = None,
        longchain_ops: list[tuple[str, str, int]] | None = None,
        attach_pp_fields: bool = False,
    ) -> "SerializableSchedulerOutput":
        """The schedule message of a scheduler pass.

        Args:
            attach_pp_fields: the first rank opted into a knob that sends the
                pipeline-parallel fields (``TLLM_PP_ADOPT_LEADER_SCHEDULE``,
                ``TLLM_PP_STAGE_AGREE``, ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER``,
                ``TLLM_KV_SUBAGENT_IDLE_DROP_S``, ``TLLM_KV_LONGCHAIN_PROTECT_ISL``).
                The message then carries all six of them, None where unused; a
                field that is not None is attached in any case. Without either,
                the message carries none of them.
        """
        if context_admission_order is not None:
            # Requests the pass allocated but the batch no longer holds (taken
            # back out after the pass) are left out.
            scheduled_ids = {req.request_id for req in scheduled_requests.context_requests}
            context_admission_order = [
                request_id for request_id in context_admission_order if request_id in scheduled_ids
            ]
        output = cls(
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
        )
        pp_fields = (
            (
                {
                    req.request_id: (req.context_current_position, req.context_chunk_size)
                    for req in scheduled_requests.context_requests
                }
                if record_context_chunks or record_first_chunks
                else None
            ),
            (
                [
                    req.request_id
                    for req in scheduled_requests.context_requests
                    if req.is_first_context_chunk
                ]
                if record_first_chunks
                else None
            ),
            reuse_proposals,
            context_admission_order,
            subagent_idle_drops,
            longchain_ops,
        )
        if attach_pp_fields or any(value is not None for value in pp_fields):
            for name, value in zip(cls.PP_FIELDS, pp_fields):
                setattr(output, name, value)
        return output

    def carries_pp_fields(self) -> bool:
        """Whether the first rank attached the pipeline-parallel fields."""
        return "context_chunks" in vars(self)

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
        if self.carries_pp_fields():
            scheduled_requests.leader_context_chunks = self.context_chunks
            scheduled_requests.leader_first_context_chunks = (
                set(self.context_first_chunks) if self.context_first_chunks is not None else None
            )
            scheduled_requests.leader_reuse_proposals = self.reuse_proposals
            scheduled_requests.leader_context_admission_order = self.context_admission_order
            scheduled_requests.leader_subagent_idle_drops = self.subagent_idle_drops
            scheduled_requests.leader_longchain_ops = self.longchain_ops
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
        ctx_chunk_config: Optional[tuple[StrEnum, int]] = None,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        no_schedule_after_state: LlmRequestState = LlmRequestState.GENERATION_TO_COMPLETE,
    ) -> None:
        super(BindMicroBatchScheduler, self).__init__()
        self.max_batch_size = max_batch_size
        self.max_num_tokens = max_num_tokens
        self.no_schedule_until_state = no_schedule_until_state
        self.no_schedule_after_state = no_schedule_after_state

        ctx_chunk_config_cpp = None
        if ctx_chunk_config is not None:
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


class SimpleScheduler(RequestScheduler):
    def __init__(
        self, capacity_scheduler: CapacityScheduler, micro_batch_scheduler: MicroBatchScheduler
    ):
        super(SimpleScheduler, self).__init__()
        self.capacity_scheduler = capacity_scheduler
        self.micro_batch_scheduler = micro_batch_scheduler

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return (
            self.micro_batch_scheduler.no_schedule_until_state,
            self.micro_batch_scheduler.no_schedule_after_state,
        )

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        fitting_requests, fitting_disagg_gen_init_requests, paused_requests = (
            self.capacity_scheduler.schedule_request(active_requests)
        )

        encoder_requests, context_requests, generation_requests = (
            self.micro_batch_scheduler.schedule(fitting_requests, inflight_request_ids)
        )
        return SchedulerOutput(
            encoder_requests,
            context_requests,
            generation_requests,
            list(paused_requests),
            list(fitting_disagg_gen_init_requests),
            len(fitting_requests),
        )

    def can_schedule(self, requests: RequestList) -> bool:
        requests = drop_decoder_context_requests_waiting_for_encoder_output(requests)
        fitting_requests, _, _ = self.capacity_scheduler.schedule_request(requests)
        return len(fitting_requests) == len(requests)


class MultimodalScheduler(RequestScheduler):
    """Add atomic multimodal item budgeting around the existing scheduler.

    The wrapper is constructed only for ``MultimodalModelMixin`` models. It
    deliberately reuses the wrapped scheduler's capacity and microbatch
    schedulers so MM encoder costs never enter the LLM token budget.

    ``max_batch_size`` and ``max_num_tokens`` are shared across requests and
    modalities. For multimodal encoders, one atomic image or video occupies
    one encoder batch slot even when it expands into several model-internal
    attention sequences. Those attention metadata capacities are derived
    separately from the token budget and model geometry.

    When ``output_budget_bytes`` is configured, selection also enforces the
    encoder output byte budget (allocate-before-compute): an item is only
    selected when its embedding bytes fit alongside the outputs already
    resident on live requests and bytes claimed earlier in the pass.
    Occupancy is derived from request states each pass rather than tracked
    by a counter, so a stripped or aborted request self-heals the budget.
    """

    def __init__(
        self,
        scheduler: SimpleScheduler,
        max_batch_size: int,
        max_num_tokens: int,
        *,
        output_budget_bytes: int | None = None,
        bytes_per_encoder_embedding: int = 0,
    ) -> None:
        self.scheduler = scheduler
        self.max_batch_size = max_batch_size
        self.max_num_tokens = max_num_tokens
        # Optional byte budget for encoder outputs living outside a forward
        # pass. Item selection performs allocate-before-compute against it:
        # occupancy is *derived* each pass from live request states (their
        # recorded, not-yet-consumed outputs) — there is no counter to
        # release or keep in sync; a stripped or aborted request simply
        # stops contributing. `bytes_per_encoder_embedding` converts declared
        # embedding rows to bytes and must be positive alongside a budget.
        self.output_budget_bytes = output_budget_bytes
        self.bytes_per_encoder_embedding = bytes_per_encoder_embedding
        if output_budget_bytes is not None and bytes_per_encoder_embedding <= 0:
            raise ValueError(
                "bytes_per_encoder_embedding must be positive when a byte "
                "budget bounds MM encoder outputs"
            )
        self.has_separate_stages = hasattr(scheduler, "capacity_scheduler") and hasattr(
            scheduler, "micro_batch_scheduler"
        )

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return self.scheduler.scheduling_state_range

    def _total_resident_output_bytes(self, active_requests: RequestList) -> int:
        """Sum per-request resident encoder-output bytes across live states.

        Summed fresh every pass: a request whose outputs were consumed
        (stripped post-prefill) or that was aborted no longer contributes,
        so the accounting self-heals with no release bookkeeping.
        """
        return sum(
            state.resident_output_bytes(self.bytes_per_encoder_embedding)
            for request in active_requests
            if (state := request.py_mm_encoder_state) is not None
        )

    def _output_budget_blocks(self, state: MultimodalEncoderRequestState, held_bytes: int) -> bool:
        """Return whether a request that has not started encoding cannot fit beside ``held_bytes``.

        Its first recorded item allocates the buffer for all of its items, so
        it needs room for its whole embedding. A request larger than the whole
        budget is left to `_select_items`, which raises.
        """
        request_bytes = sum(state.embedding_lengths) * self.bytes_per_encoder_embedding
        return held_bytes + request_bytes > self.output_budget_bytes >= request_bytes

    def _holders_first(self, active_requests: RequestList, resident_bytes: int) -> RequestList:
        """Order requests for a combined scheduler so encoder-output holders go first.

        A combined scheduler (``KVCacheV2Scheduler``) charges the token budget
        and grows KV for each context it admits, in request order, before MM
        readiness is known. A request whose outputs cannot fit beside the
        resident ones cannot start encoding until the requests holding them
        run their prefill. So the holders behind the oldest such request move
        ahead of it, where it cannot take the budget they need. Everything
        else keeps FCFS order, so newer requests are still admitted after it.
        """
        if not resident_bytes:
            return active_requests
        for position, request in enumerate(active_requests):
            state = request.py_mm_encoder_state
            if (
                state is None
                or state.has_storage
                or not self._output_budget_blocks(state, resident_bytes)
            ):
                continue
            holders = [
                holder
                for holder in active_requests[position + 1 :]
                if holder.py_mm_encoder_state is not None and holder.py_mm_encoder_state.has_storage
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

    def _select_items(
        self,
        requests: RequestList,
        *,
        active_requests: RequestList | None = None,
        resident_bytes: int | None = None,
    ) -> tuple[dict[int, list[int]], RequestList]:
        """Greedily select pending MM items under the encoder budgets.

        Requests are visited in the given order, which callers keep in FCFS
        admission order, with no explicit `MultimodalEncoderProgress`-based
        priority: a request left `PARTIAL` by a budget split necessarily sits
        ahead of anything admitted later, so its remaining items resume before
        newer work by order alone.

        When a byte budget is configured, selection also performs
        allocate-before-compute, per request rather than per item: a request
        starts only if its *whole* embedding fits alongside (a) storage
        already held by live requests (derived from `active_requests` unless
        the caller already summed it as `resident_bytes`) and (b) bytes
        claimed earlier in this pass. That matches how the storage is
        allocated — the first recorded item sizes the buffer for all of
        them — and means a started request can always finish, so no
        head-of-line reservation is needed to keep later requests from
        squatting the space it still needs.

        Returns the selected item indices per request id, plus the requests
        eligible for LLM microbatch scheduling this iteration (encoder
        outputs already ready, or every pending item selected above).
        """
        remaining_batch_slots = self.max_batch_size
        remaining_tokens = self.max_num_tokens
        budget = self.output_budget_bytes
        if resident_bytes is None:
            resident_bytes = (
                self._total_resident_output_bytes(
                    active_requests if active_requests is not None else requests
                )
                if budget is not None
                else 0
            )
        reserved_bytes = 0
        selected: dict[int, list[int]] = {}
        llm_eligible: RequestList = []

        for request in requests:
            state = request.py_mm_encoder_state
            if state is None:
                llm_eligible.append(request)
                continue
            if is_multimodal_encoder_ready(request):
                llm_eligible.append(request)
                continue

            # Admission validates user-provided item metadata and stores an
            # owned copy on the request state. Reading only that state here
            # keeps malformed-input failures scoped to the affected request
            # instead of raising from the scheduler loop.
            token_lengths = state.encoder_token_lengths

            pending = state.pending_item_indices()
            # The first item scheduled for a request allocates the storage for
            # *all* of its items, so the byte budget is charged once per
            # request rather than per item. A request that cannot be charged
            # yet stays fully pending instead of occupying part of the budget
            # with work that cannot be prefilled until it completes.
            if (
                budget is not None
                and not state.has_storage
                and pending
                and remaining_batch_slots > 0
                and token_lengths[pending[0]] <= remaining_tokens
            ):
                request_bytes = sum(state.embedding_lengths) * self.bytes_per_encoder_embedding
                if request_bytes > budget:
                    # Liveness backstop: admission
                    # (`initialize_multimodal_encoder_request`) already
                    # rejects requests whose outputs can never coexist
                    # within the budget, so reaching this means an
                    # accounting bug rather than a user input.
                    raise RuntimeError(
                        format_multimodal_encoder_output_budget_error(
                            request_bytes,
                            budget,
                            self.max_num_tokens,
                            request_id=request.py_request_id,
                        )
                    )
                if resident_bytes + reserved_bytes + request_bytes > budget:
                    continue
                reserved_bytes += request_bytes

            request_items: list[int] = []
            for item_idx in pending:
                cost = token_lengths[item_idx]
                if remaining_batch_slots == 0 or cost > remaining_tokens:
                    break
                request_items.append(item_idx)
                remaining_batch_slots -= 1
                remaining_tokens -= cost

            if request_items:
                selected[request.request_id] = request_items

            if pending and len(request_items) == len(pending):
                llm_eligible.append(request)

        return selected, llm_eligible

    def _schedule_micro_batch(
        self,
        fitting_requests: RequestList,
        fitting_disagg_gen_init_requests: RequestList,
        paused_requests: RequestList,
        inflight_request_ids: set[int],
        *,
        llm_eligible: RequestList,
        selected_items: dict[int, list[int]] | None = None,
    ) -> SchedulerOutput:
        encoder_requests, context_requests, generation_requests = (
            self.scheduler.micro_batch_scheduler.schedule(llm_eligible, inflight_request_ids)
        )
        return SchedulerOutput(
            encoder_requests=encoder_requests,
            context_requests=context_requests,
            generation_requests=generation_requests,
            paused_requests=list(paused_requests),
            fitting_disagg_gen_init_requests=list(fitting_disagg_gen_init_requests),
            num_fitting_requests=len(fitting_requests),
            scheduled_mm_encoder_items=selected_items or None,
        )

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        """Apply the default LLM-capacity-coupled MM scheduling policy.

        First use the wrapped scheduler to determine which requests fit
        LLM/KV capacity, then select their pending atomic MM items under the
        encoder budgets. The executor's encoder step is the single site that
        runs MM encoders: an in-budget batch is simply the case where every
        pending item gets selected. Only requests whose encoder outputs are
        ready, or become ready this iteration, enter LLM microbatch
        scheduling.
        """
        if not self.has_separate_stages:
            # Compatibility path for schedulers exposing only a combined API:
            # schedule the LLM batch first, then enforce MM budgets on its
            # context requests, withholding contexts that will still lack MM
            # embeddings after this iteration.
            resident_bytes = (
                self._total_resident_output_bytes(active_requests)
                if self.output_budget_bytes is not None
                else 0
            )
            scheduler_output = self.scheduler.schedule_request(
                self._holders_first(active_requests, resident_bytes), inflight_request_ids
            )
            contexts = scheduler_output.context_requests
            if len(contexts) > 1:
                # The combined scheduler returns non-last chunks first; spend
                # the encoder budgets in admission order.
                context_ids = {request.py_request_id for request in contexts}
                contexts = [
                    request for request in active_requests if request.py_request_id in context_ids
                ]
            selected_items, llm_eligible = self._select_items(
                contexts, resident_bytes=resident_bytes
            )
            if self.output_budget_bytes is not None:
                # Bytes held once the requests selected this pass allocate.
                held_bytes = resident_bytes
                for request in contexts:
                    state = request.py_mm_encoder_state
                    if request.py_request_id in selected_items and not state.has_storage:
                        held_bytes += (
                            sum(state.embedding_lengths) * self.bytes_per_encoder_embedding
                        )
                for request in contexts:
                    state = request.py_mm_encoder_state
                    if (
                        state is not None
                        and not state.has_storage
                        and request.py_request_id not in selected_items
                        and self._output_budget_blocks(state, held_bytes)
                    ):
                        # It cannot start encoding until the holders run their
                        # prefill, so release the KV cache the combined
                        # scheduler grew for it rather than pin what they need.
                        self.scheduler.release_context_admission(request)
            llm_eligible_ids = {request.py_request_id for request in llm_eligible}
            return scheduler_output._replace(
                # Keep the combined scheduler's order for the batch.
                context_requests=[
                    request
                    for request in scheduler_output.context_requests
                    if request.py_request_id in llm_eligible_ids
                ],
                scheduled_mm_encoder_items=selected_items or None,
            )

        # Only requests admitted by ordinary LLM/KV capacity may consume MM
        # encoder budget this iteration.
        fitting_requests, fitting_disagg_gen_init_requests, paused_requests = (
            self.scheduler.capacity_scheduler.schedule_request(active_requests)
        )
        selected_items, llm_eligible = self._select_items(
            list(fitting_requests), active_requests=active_requests
        )
        # Preserve the capacity scheduler's decisions while attaching the MM
        # item plan that the executor must run before the selected LLM
        # microbatch.
        return self._schedule_micro_batch(
            fitting_requests,
            fitting_disagg_gen_init_requests,
            paused_requests,
            inflight_request_ids,
            llm_eligible=llm_eligible,
            selected_items=selected_items,
        )

    def can_schedule(self, requests: RequestList) -> bool:
        return self.scheduler.can_schedule(requests)


class MultimodalEagerEncoderScheduler(MultimodalScheduler):
    """Eagerly schedule encoder work for already-active MM requests.

    Unlike the default coupled policy, this policy selects encoder items before
    LLM capacity scheduling. An active request may therefore make encoder
    progress even when it is not selected for the current LLM batch. It does
    not admit waiting requests or bypass LLM capacity for decoder execution.
    """

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        selected_items, llm_eligible = self._select_items(active_requests)

        if not self.has_separate_stages:
            scheduler_output = self.scheduler.schedule_request(llm_eligible, inflight_request_ids)
            return scheduler_output._replace(scheduled_mm_encoder_items=selected_items or None)

        llm_eligible_ids = {request.request_id for request in llm_eligible}
        fitting_requests, fitting_disagg_gen_init_requests, paused_requests = (
            self.scheduler.capacity_scheduler.schedule_request(active_requests)
        )
        fitting_llm_eligible = [
            request for request in fitting_requests if request.request_id in llm_eligible_ids
        ]
        return self._schedule_micro_batch(
            fitting_requests,
            fitting_disagg_gen_init_requests,
            paused_requests,
            inflight_request_ids,
            llm_eligible=fitting_llm_eligible,
            selected_items=selected_items,
        )


class ChunkingPolicy(Enum):
    EQUAL_PROGRESS = 1
    FIRST_COME_FIRST_SERVED = 2
    FORCE_CHUNK = 3


@dataclasses.dataclass
class ContextChunkingConfig:
    chunking_policy: ChunkingPolicy
    chunk_unit_size: int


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
        self.max_context_length = max_num_tokens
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

        capacity is a compute-token budget (non-reusable only). Tokens covered by the reusable
        KV-cache prefix are not charged against it.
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

                # 2. Max Context Length
                if self.max_context_length is not None and actual_size > self.max_context_length:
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
            _reuse_adjusted_compute(
                req.context_chunk_size,
                min(
                    req.estimated_reusable_tokens if req.is_first_context_chunk else 0,
                    req.context_remaining_length,
                ),
                req.context_remaining_length,
            )
            for req in requests
        )

        for req in requests:
            if req.is_last_context_chunk and req.has_draft_tokens():
                remainder = req.context_chunk_size % unit_size
                remaining_space = 0 if remainder == 0 else unit_size - remainder

                if self.max_context_length is not None:
                    remaining_context_len = self.max_context_length - req.context_chunk_size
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
        ctx_chunk_config: Optional[tuple[StrEnum, int]] = None,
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
            # Fix: Use string comparison to identify the policy.
            # This works regardless of whether the input is a Python Enum, C++ Binding Enum, or String.
            input_policy = ctx_chunk_config[0]

            if "EQUAL_PROGRESS" in str(input_policy):
                policy_enum = ChunkingPolicy.EQUAL_PROGRESS
            elif "FORCE_CHUNK" in str(input_policy):
                policy_enum = ChunkingPolicy.FORCE_CHUNK
            else:
                # Default to FCFS for FIRST_COME_FIRST_SERVED or others
                policy_enum = ChunkingPolicy.FIRST_COME_FIRST_SERVED

            py_chunk_config = ContextChunkingConfig(policy_enum, ctx_chunk_config[1])

        self.micro_batch_scheduler = PyMicroBatchScheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=py_chunk_config,
            no_schedule_until_state=no_schedule_until_state,
        )

    @property
    def scheduling_state_range(self) -> tuple[LlmRequestState, LlmRequestState]:
        return (
            self.micro_batch_scheduler.no_schedule_until_state,
            self.micro_batch_scheduler.no_schedule_after_state,
        )

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        # Step 1: Capacity Check (Who fits in memory?)
        fitting_requests, fitting_disagg_gen_init, paused_requests = (
            self.capacity_scheduler.schedule_request(active_requests)
        )

        # Step 2: MicroBatch Check (Who fits in token budget? + Chunking)
        encoder_requests, context_requests, generation_requests = (
            self.micro_batch_scheduler.schedule(fitting_requests, inflight_request_ids)
        )

        return SchedulerOutput(
            encoder_requests=encoder_requests,
            context_requests=context_requests,
            generation_requests=generation_requests,
            paused_requests=paused_requests,
            fitting_disagg_gen_init_requests=fitting_disagg_gen_init,
            num_fitting_requests=len(fitting_requests),
        )

    def can_schedule(self, requests: RequestList) -> bool:
        requests = drop_decoder_context_requests_waiting_for_encoder_output(requests)
        # Dry run capacity check
        fitting, _, _ = self.capacity_scheduler.schedule_request(requests)
        return len(fitting) == len(requests)
