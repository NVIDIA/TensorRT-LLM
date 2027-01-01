# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import atexit
import copy
import dataclasses
import datetime
import itertools
import json
import math
import os
import sys
import threading
import time
import traceback
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from enum import IntEnum
from queue import Queue
from typing import (TYPE_CHECKING, Callable, Dict, Iterable, Iterator, List,
                    Literal, NamedTuple, NoReturn, Optional, Sequence, Set,
                    Tuple, Union, cast, overload)

import numpy as np
import torch
from strenum import StrEnum

from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.llmapi import DisaggScheduleStyle

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

from tensorrt_llm._profiler import (MetadataValue, custom_region_enabled,
                                    record_function_metadata_scope,
                                    record_workflow_scope)
from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._utils import (CUASSERT, CudaStreamScope, current_cuda_stream,
                                 customized_gc_thresholds, env_switch,
                                 get_steady_clock_now_in_seconds,
                                 is_trace_enabled, mpi_comm, mpi_disabled,
                                 nvtx_range, run_with_frame_stack_reserve,
                                 set_thread_local_mpi_comm, trace_func)
# yapf: disable
from tensorrt_llm.bindings.executor import (ContextPhaseParams,
                                            DisServingRequestStats,
                                            FinishReason, InflightBatchingStats,
                                            IterationStats, KvCacheStats,
                                            KvCacheTransferMode, RequestStage,
                                            RequestStats, RequestType,
                                            SpecDecodingStats,
                                            StaticBatchingStats)
# yapf: enable
from tensorrt_llm.bindings.internal.batch_manager import (LlmRequestType,
                                                          ReqIdsSet)
from tensorrt_llm.executor.request import TruncateKVCacheRequest
from tensorrt_llm.inputs.multimodal import (get_multimodal_item_metadata,
                                            strip_mm_data_for_generation)
# yapf: disable
from tensorrt_llm.llmapi.llm_args import (CapacitySchedulerPolicy,
                                          DSparkDecodingConfig,
                                          ExecutorMemoryType,
                                          GenPreemptionConfig, PeftCacheConfig,
                                          PrefillCudaGraphBackend,
                                          WaitingQueuePolicy,
                                          generation_prompt_readers)
# yapf: enable
from tensorrt_llm.llmapi.utils import \
    _reapply_current_thread_affinity_to_all_threads
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType
from tensorrt_llm.metrics.perf import PerfMetricsCollector
from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfPagesError
from tensorrt_llm.tools.profiler.host_profile_tools.host_profiler import \
    host_profiler_context

from ..attention.backends.fmha.registry import (fmha_step_stats,
                                                reset_fmha_step_stats,
                                                step_stats_fmha_lib_classes)
from ..disaggregation import diagnostics as disagg_diagnostics
from ..disaggregation.base.transfer import get_unique_rid, logical_request_id
from ..disaggregation.kv_cache_transceiver import (
    KvCacheTransceiver, is_disagg_inflight_cancel_enabled)
from ..disaggregation.orchestration.admission import \
    DisaggTransferAdmissionController
from ..disaggregation.orchestration.cancellation import ReceiveCancellation
from ..disaggregation.orchestration.coordinator import (
    CTX_ONLY_SKIP_GEN_SYNC_ENV, DisaggTransferCoordinator,
    NoopDisaggCoordinator, ctx_only_skip_gen_sync_enabled,
    is_gen_only_no_context_benchmark, transfer_window_bypass_eligible,
    uses_async_gen_transfer)
from ..disaggregation.orchestration.pp_termination import \
    DisaggPPTerminationHandler
from ..disaggregation.orchestration.transfer_manager import AsyncTransferManager
from ..distributed import Distributed
from ..distributed.communicator import ReduceOp
from ..distributed.mpi_polling import recv_until, try_recv
from ..host_completion import host_completion_event, synchronize_stream
from ..memory.monitor import providers as monitor_providers
from ..memory.monitor import settings as monitor_settings
from ..memory.monitor import triggers as monitor_triggers
from ..memory.monitor.ranks import RankReporter
from ..memory.oom_kv_borrow import OomKvCacheBorrower, use_kv_cache_borrower
from ..models.modeling_multimodal_mixin import (
    MultimodalModelMixin, _active_encoder_layout, _require_encoder_dp_metadata,
    maybe_prefetch_mm_encoder_for_next_iter)
from ..models.modeling_utils import DecoderModelForCausalLM
from ..modules.decoder_layer import DecoderLayer
from ..modules.dwdp.dense.manager import DenseDwdpManager
from ..moe.expert_statistic import ExpertStatistic
from ..moe.fused_moe.moe_warmup_placement import \
    on_executor_restart as moe_warmup_placement_restart
from ..moe.fused_moe.moe_warmup_placement import \
    on_executor_step as moe_warmup_placement_step
from ..speculative import spec_host
from ..speculative.drafter import Drafter
from ..speculative.interface import get_force_num_accepted_tokens_float
from ..speculative.spec_sampler_base import SampleStateSpec, SpecSampler
from ..speculative.speculation_gate import SpeculationGate
from ..speculative.utils import (get_num_extra_kv_tokens, get_static_draft_len,
                                 update_draft_len)
from . import llm_request
from .adp_iter_stats import ADPIterStatsBuffer
from .benchmark_request_stages import (BenchmarkRequestStage,
                                       parse_benchmark_request_stages)
from .breakable_cuda_graph.breakable_cuda_graph import SegmentReplayError
from .config_utils import configured_disagg_role, disagg_role, is_decode_only
from .connectors.kv_cache_connector import (KvCacheConnectorManager,
                                            KvCacheConnectorShutdownIncomplete,
                                            is_one_token_request)
from .connectors.kv_cache_layout import (build_kv_cache_layout_v2,
                                         has_state_layers)
from .context_logits_plan import FULL_CONTEXT_LOGITS_KEY, context_logits_rows
from .conversation_activity import ConversationActivityTracker
from .cuda_graph_runner import (ADPShapeAgreement, CUDAGraphRunner,
                                DSparkCUDAGraphRunner)
from .disagg_adapter import PyExecutorEffects, PyExecutorRequestRegistry
from .disagg_gen_prefetch import overlap_prefetch_slots
from .dwdp import DwdpManager
from .engine.model_setup import DYNAMO_RECOMPILE_LIMIT
from .engine.multimodal import (_validate_multimodal_input,
                                validate_mrope_positions)
from .error_classification import ErrorBudget
from .executor_request_queue import (PREFIX_LOAD_COMPLETION_REQUEST_ID,
                                     REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID,
                                     ExecutorRequestQueue,
                                     RequestAdmissionState, RequestQueueItem)
from .forward_hot_reload import (CONTROL_HANDLER,
                                 initialize_worker_reload_control)
from .gpu_keepalive import GpuKeepalive
from .guided_decoder import CapturableGuidedDecoder, GuidedDecoder
from .handle_additional_outputs import HandleAdditionalOutputs
from .handle_logits import HandleLogits
from .hang_detector import (HangDetector, distributed_warmup_guard,
                            hard_kill_on_rank_crash, propagate_hard_kill,
                            start_rank_crash_kill_watchdog)
from .hang_diagnostics import create_executor_hang_diagnostics
from .iteration_stats import IterationStatsRecord
from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from .kv_cache.mamba_cache_manager import (BaseMambaCacheManager,
                                           MixedMambaHybridCacheManager)
from .kv_cache_load import KvLoadTracker, aggregate_load
from .kv_cache_stats import (ConversationActivityStats,
                             append_kv_cache_iteration_stats)
# yapf: disable
from .llm_request import (ATTENTION_DP_DUMMY_REQUEST_ID, REQUEST_TYPE_MAPPING,
                          ExecutorRequest, LlmRequest, LlmRequestState,
                          LlmResponse, MultimodalEncoderRequestError,
                          SequenceGroupState, generation_progress,
                          get_draft_token_length, get_mm_pending_items,
                          initialize_multimodal_encoder_request,
                          is_mm_context_chunk_ready,
                          needs_multimodal_item_encoding,
                          release_consumed_mm_items)
# yapf: enable
from .model_engine import ModelEngine
from .multistep_decode import MultistepDecode
from .perf_metrics_manager import PerfMetricsManager, arm_gpu_timestamps
from .pp_utils import (MpiProgressPump, PPCommTag, get_with_mpi_progress,
                       make_mpi_progress_exit_hook, make_mpi_progress_pump)
from .profiling import ProfileController, PyExecutorProfileManager
from .request_delivery import RankZeroIOGate, ResponseChannel, mark_shutdown
from .request_utils import (RequestBroadcaster,
                            derive_attention_dp_per_rank_request_cap,
                            drain_queued_items, get_from_waiting_queue,
                            get_num_child_requests, merge_requests,
                            queued_prompt_length)
from .resource_manager import (BaseResourceManager, KVCacheCompressionManager,
                               KVCacheManager, NoFreeSlotsError,
                               ResourceManager, ResourceManagerType,
                               is_context_only_kv_cache, request_context)
from .response_utils import prepare_response, publish_execution_metadata
from .runtime_hooks import (ExecutorEvents, OverlapPrefetch, RuntimeHooks,
                            runtime_hooks_of)
from .sampler import (NONFINITE_LOGITS_ERROR, AsyncWorkerMixin, Sampler,
                      SamplerEvent, SampleState, SampleStateTensors)
from .sampler.sampler_common import SampleType
from .sampler.sampler_features import first_stop_reason
from .scheduler import (MultimodalScheduler, RequestScheduler,
                        ScheduledRequests, SerializableSchedulerOutput,
                        WaitingQueue, create_waiting_queue)
from .scheduler.adp_prefill_sync import (AdpPrefillSyncController,
                                         install_adp_prefill_sync)
from .scheduler.adp_router import (ADPRouter, KVCacheAwareADPRouter,
                                   RankIterStatsPayload, RankState,
                                   count_retiring_requests, free_rank_slots,
                                   is_retiring_request)
from .scheduler.ctx_decoder_batch import (CtxDecoderBatcher,
                                          install_ctx_decoder_batch)
from .scheduler.gen_admission_queue import (GenAdmissionConfig,
                                            GenAdmissionWaitingQueue)
from .scheduler.gen_preemption import create_gen_preemption
from .scheduler.scheduler import RemoteTailPhase, get_llm_scheduler
from .scheduler.scheduler_v2 import KVCacheV2Scheduler
from .scheduler.waiting_queue import AgingPriorityWaitingQueue

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from tensorrt_llm.bindings import MpiProgressThread

    from ..moe.fused_moe.communication.base import CheckpointableCommunication
    from ..moe.fused_moe.moe_load_balancer import BaseMoeLoadBalancer
    from .checkpoint import NativeCheckpoint
    from .store_host_donor import StoreHostDonor

_UNBOUNDED_STATS_MAX_LEN = -1

# Per-rank int64 words of the DSpark attention-DP agreement, all-gathered once
# per generation step:
#   0       an exact decision was prepared on this rank (0/1)
#   1       real generation rows on this rank
#   2       this rank's batch can run a CUDA graph (0/1)
#   3       number of measured (G, V) cells
#   4..11   cost-table identity words
#   12      native expected yield, scaled
#   13..    compact expected yield per cell, scaled (-1 = infeasible)
# followed by the trailer: batch size, padding dummy ready, secondary padding
# dummy ready.
_DSPARK_EXACT_WIRE_PREFIX_LEN = 13
_DSPARK_ADP_WIRE_TRAILER_LEN = 3
_DSPARK_EXACT_NATIVE_YIELD_INDEX = _DSPARK_EXACT_WIRE_PREFIX_LEN - 1


def _encode_dspark_exact_expected_yields(
        *, exact_local, num_cells: int,
        yield_scale: int) -> Tuple[int, Tuple[int, ...]]:
    """Encode one rank's exact yields without splitting the collective."""
    if yield_scale <= 0:
        raise ValueError("DSpark exact-policy yield scale must be positive")
    num_cells = int(num_cells)
    if num_cells < 0:
        raise ValueError("DSpark exact-policy cell count must be nonnegative")
    if exact_local is None:
        return 0, tuple(-1 for _ in range(num_cells))

    native = float(exact_local.native_expected_yield)
    native_valid = math.isfinite(native) and native >= 0.0
    native_wire = int(math.ceil(native * yield_scale)) if native_valid else 0
    local_values = tuple(exact_local.compact_expected_yields)
    compact_wires = []
    for cell_index in range(num_cells):
        value = (float(local_values[cell_index])
                 if cell_index < len(local_values) else math.nan)
        if (not native_valid or not math.isfinite(value) or value < 0.0
                or value > native):
            compact_wires.append(-1)
        else:
            compact_wires.append(int(math.floor(value * yield_scale)))
    return native_wire, tuple(compact_wires)


def _decode_dspark_exact_expected_yields(
    *,
    payloads: List[List[int]],
    exact_cells: Iterable[Tuple[int, int]],
    graph_batch_size: int,
    yield_scale: int,
) -> Tuple[float, Dict[int, float]]:
    """Decode aggregate native and per-cell compact yields across ranks.

    A cell infeasible on any rank decodes to zero yield, so it never wins.
    """
    if yield_scale <= 0:
        raise ValueError("DSpark exact-policy yield scale must be positive")
    native_expected_yield = sum(
        float(payload[_DSPARK_EXACT_NATIVE_YIELD_INDEX])
        for payload in payloads) / yield_scale
    compact_expected_yields = {}
    for cell_index, (cell_graph_batch_size,
                     verifier_budget) in enumerate(exact_cells):
        if cell_graph_batch_size != graph_batch_size:
            continue
        rank_yields = [
            float(payload[_DSPARK_EXACT_WIRE_PREFIX_LEN + cell_index])
            for payload in payloads
        ]
        if any(value < 0.0 for value in rank_yields):
            compact_expected_yields[verifier_budget] = 0.0
            continue
        if any(value > float(payload[_DSPARK_EXACT_NATIVE_YIELD_INDEX])
               for payload, value in zip(payloads, rank_yields)):
            raise RuntimeError(
                "DSpark exact-policy compact yield exceeds native yield")
        compact_expected_yields[verifier_budget] = sum(
            rank_yields) / yield_scale
    return native_expected_yield, compact_expected_yields


def _validate_dspark_exact_bucket(*, exact_shape, bucket) -> None:
    """Require the graph key to match the globally selected exact cell."""
    if exact_shape is None:
        return
    expected_bucket = int(exact_shape[1])
    if bucket is None or int(bucket) != expected_bucket:
        raise RuntimeError(
            "DSpark exact policy did not publish its selected captured "
            f"verifier bucket V={expected_bucket}; got {bucket}")


def _dspark_tp_shared_ragged_lens(dist, ragged_lens: List[int]) -> List[int]:
    """Use TP rank 0's verify rows on every rank.

    Without attention DP every TP rank runs one token layout, but each rank
    ranks rows from its own confidence snapshot, so rank-local choices can
    differ and the next collective stalls. Every rank holds the same batch,
    so the vectors have one length.
    """
    return [
        int(value) for value in dist.tp_cp_broadcast_int64(ragged_lens, root=0)
    ]


def _classify_dspark_exact_generation_rows(
    generation_requests: List[LlmRequest],
) -> Tuple[Optional[List[LlmRequest]], bool]:
    """Return logical exact rows and whether one idle ADP dummy is scheduled."""
    if not generation_requests:
        return None, False
    real_requests = [
        request for request in generation_requests if not request.is_dummy
    ]
    if len(real_requests) == len(generation_requests):
        return real_requests, False
    one_adp_dummy = bool(not real_requests and len(generation_requests) == 1
                         and generation_requests[0].is_attention_dp_dummy)
    if one_adp_dummy:
        return real_requests, True
    return None, False


def _dspark_exact_common_graph_batch_size(
        payloads: List[List[int]], round_up: Callable[[int], int]) -> int:
    """Resolve a common exact G, preserving zero as all-rank termination."""
    widest_rows = max((int(payload[1]) for payload in payloads), default=0)
    return 0 if widest_rows <= 0 else int(round_up(widest_rows))


def _dspark_exact_secondary_padding_ready(
    payloads: List[List[int]],
    *,
    graph_batch_size: int,
    verifier_budget: int,
    secondary_ready_index: int,
) -> bool:
    """Whether every zero-real peer can represent the selected remainder."""
    if verifier_budget % graph_batch_size <= 1:
        return True
    return all(
        int(payload[1]) != 0 or bool(int(payload[secondary_ready_index]))
        for payload in payloads)


# How long a drain=True control request waits on KV transfers that have left the
# scheduler queues but are not yet pulled by the generation engine (see
# _handle_control_request). Generous relative to a transfer, which is one RDMA of
# a request's KV blocks, but finite: a lost transfer must not park a refit
# forever.
_CONTROL_DRAIN_TRANSFER_TIMEOUT_S = 30.0


class _ADPForwardIntent(IntEnum):
    # MAX reduction gives context precedence when ADP ranks have mixed work.
    NONE = 0
    GENERATION = 1
    CONTEXT = 2


def _stats_buffer_is_unbounded(max_stats_len: int) -> bool:
    return max_stats_len == _UNBOUNDED_STATS_MAX_LEN


def _row_with_mm_encoder_stats(row: str, mm_encoder_stats: dict) -> str:
    """Add ``multimodalEncoderStats`` to a serialized ``/metrics`` row.

    Rank 0's attention-DP fanout row is ``json.dumps`` of a non-empty dict
    without this key (ADPIterStatsBuffer._rank_rows), so the field is appended
    to its text, as IterationStatsRecord.to_json does. The row can carry
    every request's stats, and the other attention-DP ranks wait while rank 0
    exports it, so it is not parsed again. A row of any other form is.

    Args:
        row: One serialized JSON object.
        mm_encoder_stats: The value of the field.

    Returns:
        The row with the field added, or replaced if the row already had it.
    """
    key = '"multimodalEncoderStats"'
    body = row[:-1].rstrip()
    if row.endswith("}") and not body.endswith("{") and key not in row:
        return f"{body}, {key}: {json.dumps(mm_encoder_stats)}}}"
    parsed = json.loads(row)
    parsed["multimodalEncoderStats"] = mm_encoder_stats
    return json.dumps(parsed)


# Environment variable to enable PyTorch profiler tracing.
# Set to a path to save detailed tracing of PyTorch operations.
PROFILE_TRACE_ENV_VAR_NAME = "TLLM_TORCH_PROFILE_TRACE"

# A failed backend may still hold raw DMA pointers. Outer worker shutdown drops
# its engine reference and runs GC, so ownership must outlive that worker.
_failed_kv_connector_executors: dict[int, "PyExecutor"] = {}
_failed_forward_hot_reload_executors: dict[int, "PyExecutor"] = {}


def _validate_connector_admission(connector: Optional[KvCacheConnectorManager],
                                  request: LlmRequest) -> None:
    """Refuse a request a speculative-prefill-only KV connector cannot serve.

    Such a connector serves context-only requests alone. Refusing at admission
    fails just this request (e.g. a /health_generate probe sent to a context
    server) rather than raising in resource preparation, which takes the
    executor down.

    Args:
        connector: The executor's connector manager, or None.
        request: The request being admitted.

    Raises:
        ValueError: When a KV-moving connector in that mode gets a request
            that is not context-only.
    """
    if connector is not None and connector.refuses(request):
        raise ValueError(
            "This server's KV cache connector runs next to one-model "
            "speculative decoding and accepts context-only "
            "(disaggregated prefill) requests only.")


@dataclasses.dataclass
class _KvConnectorTransferDeadline:
    expires_at: float
    reason: str = "Timed out waiting for an ADP KV connector transfer"


# Environment variable to control the benchmark disagg fill target.
BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME = "TLLM_BENCHMARK_REQ_QUEUES_SIZE"
# Idle seconds before a benchmark stage below its budget is reported.
_BENCHMARK_STAGE_STALL_WARN_SECONDS = 120
_REQUEST_ID_RETIREMENT_POLL_INTERVAL_S = 0.05
_PP_REQUEST_ID_RETIREMENT_POLL_INTERVAL_S = 0.2

# How long the benchmark-disagg fill gate may retry without making ANY
# transfer progress before the rank gives up. Generous by default: a fill that
# is merely slow keeps resetting the clock, so this only fires on a fill that
# is not advancing at all. 0 disables the bound.
BENCHMARK_DISAGG_FILL_STALL_ENV_VAR_NAME = "TRTLLM_BENCHMARK_DISAGG_FILL_STALL_SEC"
_BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC = 600.0


def _fill_stall_timeout_sec() -> float:
    """Resolve the fill-gate stall bound; malformed values fall back."""
    raw = os.environ.get(BENCHMARK_DISAGG_FILL_STALL_ENV_VAR_NAME)
    if raw is None:
        return _BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            f"Invalid {BENCHMARK_DISAGG_FILL_STALL_ENV_VAR_NAME}={raw!r}; "
            f"using {_BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC:.0f}s")
        return _BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC
    if not math.isfinite(value):
        # float() accepts "nan" and "inf", and both break the bound in
        # opposite directions. Every nan comparison is False, so `nan <= 0`
        # does not disable it and `stalled_for < nan` does not defer it --
        # control falls straight through to the raise, firing on the second
        # consecutive stalled call (~0.1s) instead of after the window. inf
        # is the mirror: `stalled_for < inf` is always True, so the bound
        # never fires and is silently equivalent to 0. Reject both.
        logger.warning(
            f"Non-finite {BENCHMARK_DISAGG_FILL_STALL_ENV_VAR_NAME}={raw!r}; "
            f"using {_BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC:.0f}s")
        return _BENCHMARK_DISAGG_FILL_STALL_DEFAULT_SEC
    return value


# Track open PyExecutor instances so process-wide caches (e.g. MegaMoE) are
# cleared on teardown only when no other open executor in the process remains.
_LIVE_EXECUTORS: "weakref.WeakSet[PyExecutor]" = weakref.WeakSet()
_PROCESS_CACHE_RELEASE_HOOKS: list[Callable[[], None]] = []


def register_process_cache_release_hook(hook: Callable[[], None]) -> None:
    """Register a process-wide cache release hook invoked when the last PyExecutor closes."""
    if hook not in _PROCESS_CACHE_RELEASE_HOOKS:
        _PROCESS_CACHE_RELEASE_HOOKS.append(hook)


def has_live_py_executors() -> bool:
    """Return whether this process has a PyExecutor that is not closed."""
    return bool(_LIVE_EXECUTORS)


# Environment variable to control which ranks print step logging.
# Format: comma-separated rank IDs, e.g. "0,1,3", or "all" for all ranks.
# Default: "0" (only rank 0 prints, matching existing behavior).
PROFILE_LOG_RANKS_ENV_VAR_NAME = "TLLM_PROFILE_LOG_RANKS"

# C++ LlmRequest.pause() requires a prompt-length cap. Recompute pause should
# replay all generated tokens in PyTorch instead of inheriting TRT build-time
# max_input_len truncation.
_UNBOUNDED_PAUSE_MAX_INPUT_LEN = 0x7fffffff

# The magnitude from which a value rounds to inf in float32: float32 max plus half its spacing
# there (2**128 - 2**103, exact in float64). The bound of an embedding bias value, which every
# submission route narrows to float32 (read per bias entry).
_FLOAT32_OVERFLOW = 2.0**128 - 2.0**103


class _AdpRouting(NamedTuple):
    """What ``ADPRouter.route_requests`` takes for one admission pass."""
    rank_states: List[RankState]
    rank_cap: int
    # Request id -> rank the router planned; empty when none are planned.
    placement: Dict[int, int]


def _is_lone_generation_only(item: RequestQueueItem) -> bool:
    """Whether a queued request is generation-only and has no child requests."""
    return (item.request is not None and not item.child_req_ids
            and item.request.request_type
            == RequestType.REQUEST_TYPE_GENERATION_ONLY)


class _GenerationOnlyRun(WaitingQueue):
    """The lone generation-only requests at the head of a waiting queue.

    Offers the part of ``WaitingQueue`` that ``ADPRouter.pop_requests`` uses;
    Bulk peeks stop at the first ineligible request.
    """

    def __init__(self, queue: WaitingQueue) -> None:
        self._queue = queue
        self.queued_load = queue.queued_load

    def add_request(self, request: RequestQueueItem) -> None:
        self._queue.add_request(request)

    def add_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        self._queue.add_requests(requests)

    def prepend_request(self, request: RequestQueueItem) -> None:
        self._queue.prepend_request(request)

    def _remove_queued(self, request_ids: set[int]) -> None:
        # The inherited remove_by_ids updates our shared queued_load once.
        self._queue._remove_queued(request_ids)

    def __bool__(self) -> bool:
        return bool(self._queue) and _is_lone_generation_only(
            self._queue.peek_request())

    def __len__(self) -> int:
        return len(self.peek_requests(len(self._queue)))

    def __iter__(self) -> Iterator[RequestQueueItem]:
        return iter(self.peek_requests(len(self._queue)))

    def peek_request(self) -> RequestQueueItem:
        if not self:
            raise IndexError("no generation-only request heads the queue")
        return self._queue.peek_request()

    def peek_requests(self, k: int) -> List[RequestQueueItem]:
        run = []
        for item in self._queue.peek_requests(k):
            if not _is_lone_generation_only(item):
                break
            run.append(item)
        return run

    def pop_request(self) -> RequestQueueItem:
        if not self:
            raise IndexError("no generation-only request heads the queue")
        return self._queue.pop_request()

    def prepend_requests(self, requests: Iterable[RequestQueueItem]) -> None:
        self._queue.prepend_requests(requests)

    def admission_groups(self, requests: List[RequestQueueItem]) -> List[int]:
        return self._queue.admission_groups(requests)

    def mark_admitted(self, requests: Iterable[RequestQueueItem]) -> None:
        self._queue.mark_admitted(requests)


# Period of the native MPI progress thread that pipeline-parallel ranks run;
# a value <= 0 disables the thread, and a value above the maximum is malformed.
PP_MPI_PROGRESS_INTERVAL_US_ENV_VAR_NAME = "TLLM_PP_MPI_PROGRESS_INTERVAL_US"
DEFAULT_PP_MPI_PROGRESS_INTERVAL_US = 5000
MAX_PP_MPI_PROGRESS_INTERVAL_US = 1_000_000


def _resolve_pp_mpi_progress_interval_us() -> int:
    raw = os.environ.get(PP_MPI_PROGRESS_INTERVAL_US_ENV_VAR_NAME)
    if raw is None:
        return DEFAULT_PP_MPI_PROGRESS_INTERVAL_US
    try:
        interval_us = int(raw)
    except ValueError:
        interval_us = None
    if interval_us is None or interval_us > MAX_PP_MPI_PROGRESS_INTERVAL_US:
        logger.error(
            f"Ignoring malformed {PP_MPI_PROGRESS_INTERVAL_US_ENV_VAR_NAME}="
            f"{raw!r} (expected an integer up to "
            f"{MAX_PP_MPI_PROGRESS_INTERVAL_US}); using "
            f"{DEFAULT_PP_MPI_PROGRESS_INTERVAL_US} us.")
        return DEFAULT_PP_MPI_PROGRESS_INTERVAL_US
    return interval_us


#: Serialises releasing an executor's part of the GPU memory monitor.
_MONITOR_RELEASE_LOCK = threading.Lock()


def _rank_reports_wanted(memory_monitor_config) -> bool:
    """Whether every rank of the executor being built answers memory reports.

    Only for the executor the monitor follows, in full mode, and only when
    MPI allows calls from several threads: each rank's listener polls MPI
    next to the executor's collectives. Every rank decides the same way:
    ``memory_monitor_config`` comes with the arguments, the environment's
    overrides folded in, and every rank initialised MPI the same way.
    """
    if not (monitor_settings.full_mode_in(memory_monitor_config)
            and monitor_providers.executor_monitored()):
        return False
    from mpi4py import MPI

    if MPI.Query_thread() < MPI.THREAD_MULTIPLE:
        logger.warning_once(
            "memory monitor: MPI does not provide MPI_THREAD_MULTIPLE, so "
            "ranks other than 0 do not answer memory report requests",
            key="memory_monitor_rank_reports_thread_level")
        return False
    return True


class _SleepWakeupTag(IntEnum):
    """MPI message tags for the dedicated sleep/wakeup communicator.

    Because ``_sleep_wakeup_comm`` is a duplicated communicator isolated from
    all other MPI traffic, small tag values are safe and do not conflict with
    ``PPCommTag``.
    """

    ACTION = 0  # rank-0 -> non-rank-0: sleep/wakeup/shutdown msg
    ACK = 1  # non-rank-0 -> rank-0: ACK after action completes


class _SleepWakeupAction(StrEnum):
    """Action values carried in sleep/wakeup control messages."""

    SLEEP = "sleep"
    WAKEUP = "wakeup"
    PREPARE = "prepare"
    MATERIALIZE = "materialize"
    COMMIT = "commit"
    ABORT = "abort"
    SHUTDOWN = "shutdown"


_SLEEP_WAKEUP_LISTENER_JOIN_TIMEOUT_S = 30.0
_SLEEP_WAKEUP_ACK_TIMEOUT_S = 30.0
_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S = 0.01

# How many executor iterations between KV pool rebalance checks.  The V2
# auto-tuner rate-limits itself to one adjustment per 120s, so a check every
# iteration is pure overhead -- and under TP each check costs a broadcast (see
# PyExecutor._agreed_need_adjustment).  At typical iteration times this adds a
# fraction of a second of latency to a rebalance that happens at most twice a
# minute, while cutting the collective rate by an order of magnitude.
KV_POOL_REBALANCE_CHECK_INTERVAL = 10

# How often an idle engine publishes an idle heartbeat when iteration stats
# are enabled (see PyExecutor._plan_idle_heartbeat_wait).
IDLE_HEARTBEAT_PERIOD_S = 1.0

# Longest time IterationStats.gpu_mem_usage may lag the device. Chosen longer
# than IDLE_HEARTBEAT_PERIOD_S so even idle heartbeats avoid querying the CUDA
# driver lock on every beat while keeping Prometheus/metrics readings fresh.
_GPU_MEM_USAGE_REFRESH_INTERVAL_S = 2.0


class _GpuMemUsageSampler:
    """Device-wide GPU memory in use (total - free), throttled per interval.

    cudaMemGetInfo takes a driver lock that other processes on the node can hold
    for tens of milliseconds. Reading it on every iteration stalls the executor
    loop and every rank waiting at the next collective whenever they do.
    """

    def __init__(
        self,
        refresh_interval_s: float = _GPU_MEM_USAGE_REFRESH_INTERVAL_S,
    ) -> None:
        self._refresh_interval_s = refresh_interval_s
        self._used_bytes = 0
        self._next_refresh_time = -math.inf

    def get(self) -> int:
        now = time.monotonic()
        if now >= self._next_refresh_time:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            self._used_bytes = total_bytes - free_bytes
            self._next_refresh_time = now + self._refresh_interval_s
        return self._used_bytes


def _sleep_wakeup_ack_filter(source, expected_op_id, expected_phase):

    def accept(ack: dict) -> bool:
        if expected_op_id is not None and ack.get("op_id") != expected_op_id:
            logger.warning(
                f"Ignoring stale sleep/wakeup ACK from rank {source} for "
                f"op_id={ack.get('op_id')} (expected op_id={expected_op_id}).")
            return False
        ack_phase = ack.get("phase")
        if (expected_phase is not None and ack_phase is not None
                and ack_phase != expected_phase):
            logger.warning(
                f"Ignoring stale sleep/wakeup ACK from rank {source} for "
                f"phase={ack_phase} (expected phase={expected_phase}).")
            return False
        return True

    return accept


def _wait_for_wakeup_commits(comm, ranks, op_id, phase, deadline: float,
                             rebuilding_peers: set[int]):
    """Poll every peer for failure; only native V2 KV reconstruction has no deadline."""
    pending = {
        rank: _sleep_wakeup_ack_filter(rank, op_id, phase)
        for rank in ranks
    }
    replies = []
    while pending:
        for rank, accept in tuple(pending.items()):
            ready, ack = try_recv(comm, rank, _SleepWakeupTag.ACK, accept)
            if not ready:
                continue
            if ack.get("status") != "ok":
                raise RuntimeError(
                    ack.get("error") or f"rank {rank} failed wake {phase}")
            replies.append(ack)
            del pending[rank]
        if pending:
            timed_peers = pending.keys() - rebuilding_peers
            if timed_peers and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for wake {phase} ACK from ranks {sorted(timed_peers)}"
                )
            time.sleep(_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S)
    return replies


def _recv_sleep_wakeup_ack_until(comm,
                                 source: int,
                                 deadline: float,
                                 expected_op_id: Optional[str] = None,
                                 expected_phase: Optional[str] = None) -> dict:
    """Receive a matching ACK before an absolute monotonic deadline."""
    return recv_until(comm,
                      source,
                      _SleepWakeupTag.ACK,
                      deadline,
                      poll_interval_s=_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S,
                      accept=_sleep_wakeup_ack_filter(source, expected_op_id,
                                                      expected_phase),
                      what="sleep/wakeup ACK")


def _recv_sleep_wakeup_ack(comm, source: int, timeout_s: float) -> dict:
    """Receive a sleep/wakeup ACK with a bounded nonblocking poll loop."""
    return _recv_sleep_wakeup_ack_until(comm, source,
                                        time.monotonic() + timeout_s)


def _scheduled_context_tokens(requests: list[LlmRequest]) -> int:
    """Count decoder chunks and encoder rows restored for this forward."""
    from .ced_replay import encoder_replay_tokens
    return sum(req.context_chunk_size + encoder_replay_tokens(req)
               for req in requests)


def _generation_rows(requests: list[LlmRequest]) -> int:
    """The token rows the decoder lays out for the generation ``requests``: a
    request's token and its draft tokens, or one row per beam without drafts
    (a beam search drafts nothing)."""
    rows = 0
    for request in requests:
        draft = get_draft_token_length(request)
        rows += 1 + draft if draft else request.py_beam_width
    return rows


def _observe_scheduled_batch(balancer: "BaseMoeLoadBalancer",
                             scheduled_requests: ScheduledRequests,
                             num_ctx_tokens: int, is_warmup: bool) -> None:
    """Show the MoE load balancer the batch about to run. The forward lays out
    the context tokens first, then the generation rows, which are summed only
    for a batch with context requests on a balancer that counts them
    (``counts_generation_rows``)."""
    generation = scheduled_requests.generation_requests
    generation_rows = None
    if scheduled_requests.context_requests and getattr(
            balancer, "counts_generation_rows", False):
        generation_rows = (num_ctx_tokens,
                           num_ctx_tokens + _generation_rows(generation))
    balancer.observe_scheduled_batch(
        len(generation),
        not scheduled_requests.context_requests,
        is_warmup,
        lambda start, stop: generation_progress(generation, start, stop),
        generation_rows=generation_rows)


def _forward_workflow_metadata(
        executor: "PyExecutor",
        scheduled_requests: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        *,
        microbatch_id: int | None = None,
        **_kwargs: object) -> dict[str, MetadataValue]:
    """Observe host scheduling state before model-engine graph padding."""
    contexts = scheduled_requests.context_requests
    generations = scheduled_requests.generation_requests
    live_contexts = [req for req in contexts if not req.is_dummy]
    live_generations = [req for req in generations if not req.is_dummy]
    num_context_tokens = _scheduled_context_tokens(contexts)
    fields: dict[str, MetadataValue] = {
        "workflow.phase":
        _forward_phase_scope_name(num_context_tokens,
                                  len(generations)).removeprefix("trtllm::"),
        "workflow.executor.iteration":
        executor.iter_counter,
        "workflow.batch.scheduled_context_requests":
        len(contexts),
        "workflow.batch.scheduled_generation_requests":
        len(generations),
        "workflow.batch.live_context_requests":
        len(live_contexts),
        "workflow.batch.live_generation_requests":
        len(live_generations),
        "workflow.batch.live_requests":
        len(live_contexts) + len(live_generations),
        "workflow.batch.scheduled_context_tokens":
        num_context_tokens,
        "workflow.batch.live_context_tokens":
        _scheduled_context_tokens(live_contexts),
        "workflow.batch.attention_dp_dummy_requests":
        sum(
            bool(req.is_attention_dp_dummy)
            for req in (*contexts, *generations)),
        "workflow.batch.cuda_graph_dummy_requests":
        sum(bool(req.is_cuda_graph_dummy) for req in (*contexts, *generations)),
        "workflow.batch.generic_dummy_requests":
        sum(bool(req.is_dummy_request) for req in (*contexts, *generations)),
    }
    fields["workflow.executor.is_warmup"] = executor.is_warmup
    fields["workflow.attention_dp_enabled"] = executor.enable_attention_dp
    mapping = executor.dist.mapping
    for name, value in (
        ("rank", mapping.rank),
        ("world_size", mapping.world_size),
        ("tp_rank", mapping.tp_rank),
        ("tp_size", mapping.tp_size),
        ("pp_rank", mapping.pp_rank),
        ("pp_size", mapping.pp_size),
        ("cp_rank", mapping.cp_rank),
        ("cp_size", mapping.cp_size),
        ("moe_ep_rank", mapping.moe_ep_rank),
        ("moe_ep_size", mapping.moe_ep_size),
    ):
        fields[f"workflow.{name}"] = value
    if microbatch_id is None and mapping.pp_size == 1:
        microbatch_id = 0
    if microbatch_id is not None:
        fields["workflow.executor.microbatch_slot"] = microbatch_id
    return fields


def _forward_phase_scope_name(num_context_tokens: int,
                              num_generation_requests: int) -> str:
    """Return the workflow phase from the current scheduled work.

    Args:
        num_context_tokens: Context tokens in the scheduled chunks, not prompts.
        num_generation_requests: Scheduled generation-request count.

    Returns:
        The prefill, decode, or mixed user-scope name. Empty work uses decode.
    """
    if num_context_tokens > 0 and num_generation_requests > 0:
        return "trtllm::mixed"
    if num_context_tokens > 0:
        return "trtllm::prefill"
    return "trtllm::decode"


@dataclasses.dataclass
class _ADPLoopHeadResult:
    """Outcome of ``PyExecutor._adp_loop_head_exchange`` (enable_packed_sync).

    Every field is derived from the gathered vectors (identical on all ranks)
    or from a buffer this rank already reported through them, so the actions
    driven by it are rank-uniform.
    """
    vectors: List[List[int]]
    any_error: bool
    any_timeout: bool
    rank_states: List
    timed_out_requests: List[LlmRequest]


@dataclasses.dataclass
class ScheduledBatchStats:
    # None means the counter was not captured and _update_iter_stats should
    # fall back to the existing scheduled_batch/request accessors.
    num_ctx_requests: Optional[int] = None
    num_ctx_tokens: Optional[int] = None
    num_ctx_kv_tokens: Optional[int] = None
    num_gen_requests: Optional[int] = None
    num_gen_kv_tokens: Optional[int] = None
    num_paused_requests: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class _RequestIdRetired:
    parent_request_id: Optional[int] = None


@dataclasses.dataclass
class BatchState:
    scheduled_requests: ScheduledRequests
    sample_state: SampleState

    iter_start_time: float = 0
    iter_stats: IterationStats = None
    # Executor iteration that built this batch. Used to stamp an
    # IterationStats record created after the fact for an unsampled batch
    # (see _process_iter_stats).
    iter_id: Optional[int] = None
    scheduled_batch_stats: Optional[ScheduledBatchStats] = None
    gpu_forward_start_event: Optional[torch.cuda.Event] = None
    gpu_forward_end_event: Optional[torch.cuda.Event] = None
    gpu_forward_events_from_perf_pool: bool = False
    # Number of the batch this forward handed to the capturable guided
    # decoder (CapturableGuidedDecoder.last_added_batch_id), None without
    # one. Bounds the guided decoding failures consumed once the batch's
    # sampler event has been synchronized.
    guided_batch_id: Optional[int] = None
    # The capturable guided decoder failures of this batch, taken once its
    # sampler event has been synchronized (_take_capturable_guided_failures);
    # None until then.
    guided_failures: Optional[List[Tuple[int, str]]] = None
    # Earlier samples in a DSpark graph group. The final sample provides the
    # next forward's inputs, with its device offset covering the whole group.
    multistep_prefix: tuple[SampleStateSpec, ...] = ()


@dataclasses.dataclass
class BatchStatePP(BatchState):
    microbatch_id: int = -1
    relay_error: Optional[str] = None
    # The guided decoder failures of this microbatch. Only the last PP rank
    # has a guided decoder; the sample-state relay carries them to the other
    # ranks, so every rank fails them when it handles the microbatch.
    guided_decoder_failures: List[Tuple[int, str]] = dataclasses.field(
        default_factory=list)


@dataclasses.dataclass
class EncoderStepResult:
    hidden_states: torch.Tensor
    sequence_lengths: List[int]
    ready_event: torch.cuda.Event


@dataclasses.dataclass
class PendingEncoderStep:
    requests: List[LlmRequest]
    future: Future[EncoderStepResult]
    result: Optional[EncoderStepResult] = None


EARLY_HOST_WORK_ENV = "TLLM_EARLY_HOST_WORK"
OVERLAP_CTX_FINISH_FIRST_ENV = "TLLM_OVERLAP_CTX_FINISH_FIRST"


def _env_killed(name: str) -> bool:
    """Whether the kill switch ``name`` is set on in the environment (``env_switch``)."""
    return env_switch(name) is True


# A busy fetch (timeout 0) skips the batch_wait_timeout_ms wait while the
# executor already holds context work for the next step (a waiting request that
# is not generation-only, or an active request still in CONTEXT_INIT): the wait
# then only delays that step. Installed as
# ExecutorRequestQueue.skip_batch_wait_when for a model that opts in
# (RuntimeHooks.ctx_batch_wait_skip); kill switch
# TRTLLM_DISABLE_CTX_BATCH_WAIT_SKIP=1.
_CTX_BATCH_WAIT_SKIP_KILLED = _env_killed("TRTLLM_DISABLE_CTX_BATCH_WAIT_SKIP")


def _ctx_batch_wait_skip_enabled(hooks: RuntimeHooks) -> bool:
    """Whether an executor installs the busy-fetch batch-wait skip
    (RuntimeHooks.ctx_batch_wait_skip), unless killed."""
    return bool(hooks.ctx_batch_wait_skip) and not _CTX_BATCH_WAIT_SKIP_KILLED


def _arm_runtime_opt_ins(hooks: RuntimeHooks) -> bool:
    """Arm the process-wide features ``hooks`` opt into; return whether to arm
    the late-compile detector after warmup.

    Both are off for a model that declares neither: the SM107 MXFP8 GEMM
    tactic table (the GEMM runner does not know the model, so it is armed
    here) and the late-compile detector.
    """
    if hooks.mxfp8_pinned_tactics:
        # Imported on use: only an opted-in model needs the table.
        from tensorrt_llm._torch.custom_ops import mxfp8_cute_pinned_tactics
        mxfp8_cute_pinned_tactics.arm()
    return hooks.late_compile_detect


def _request_flag(request, name: str) -> bool:
    """Read a request state predicate that is a nanobind read-only property on
    the C++ ``LlmRequest`` (``is_generation_only_request`` etc.) but a plain
    method on the Python wrapper; a missing attribute reads as False."""
    value = getattr(request, name, False)
    if callable(value):
        value = value()
    return bool(value)


def _index_queued_context_request(targets: dict[str, set[int]],
                                  item: RequestQueueItem) -> None:
    """Add a queued CTX request to the token lookup for this queue pass.

    Args:
        targets: Executor IDs keyed by context cancellation token.
        item: A previously queued or newly accepted request.
    """
    token = item.context_cancellation_token
    if (token is not None and item.request is not None and
            item.request.request_type == RequestType.REQUEST_TYPE_CONTEXT_ONLY):
        targets.setdefault(token, set()).add(item.id)


def _queued_mm_encoder_data(item: RequestQueueItem) -> Optional[dict]:
    """Only a queued request that runs prefill here can use the encoder."""
    if getattr(item.request, "request_type",
               None) == RequestType.REQUEST_TYPE_GENERATION_ONLY:
        return None
    return getattr(item.request, "py_multimodal_data", None)


def _single_rank_adp_skips_padding(executor: "PyExecutor") -> bool:
    """Whether a single-rank attention-DP group can skip ADP dummy padding.

    With one rank there is no peer whose collectives an empty batch would
    stall, so padding only buys a wasted forward pass. A KV connector that
    moves KV is the exception: canceled or completed loads release their slots
    only after a forward pass flushes their responses, so an empty rank must
    still be padded to make progress.

    A module-level function so the minimal executors that unit tests assemble
    can use it without the ``PyExecutor`` properties.
    """
    if executor.dist.tp_size > 1:
        return False
    connector = getattr(executor, "kv_connector_manager", None)
    return connector is None or connector.capacity_only


def _rebuild_disagg_imported_cache(resource_manager: ResourceManager,
                                   requests: List[LlmRequest]) -> None:
    """Rebuild the cache state derived from the KV the requests received.

    Cache state that the generation worker derives from the imported KV
    (e.g. FP4 MLA V scales and packed V) is not transferred. Rebuild it before
    the first forward reads it or the blocks are committed for reuse. A request
    terminated meanwhile (e.g. by a failed sampler setup) is no longer
    transmission-complete, and its cache must not be touched.
    """
    kv_mgr = resource_manager.resource_managers.get(
        ResourceManagerType.KV_CACHE_MANAGER)
    rebuild = getattr(kv_mgr, "rebuild_disagg_imported_cache", None)
    if rebuild is not None:
        rebuild([
            req for req in requests
            if req.is_disagg_generation_transmission_complete
        ])


def _import_first_gen_tokens(req: LlmRequest, beam_width: int) -> None:
    """Append the context server's first token of each live beam to ``req``."""
    first_gen_tokens = req.context_phase_params.first_gen_tokens
    if beam_width > 1:
        beam_width = min(beam_width, req.get_beam_width_by_iter())
    for beam in range(beam_width):
        req.add_new_token(first_gen_tokens[beam], beam)


@dataclasses.dataclass
class PyExecutorResources:
    """Resources and capacities replaced between profiling and serving.

    The executor owns their execution lifetime. Model engines and weights
    remain owned by the executor across resource transitions.

    Add externally constructed, phase-dependent resources here and bind them
    in ``_initialize_execution``. Create derived phase state in that method,
    not in ``__init__``. Keep cross-phase objects on their existing owners.
    Resources requiring teardown must also be handled explicitly by
    ``_release_execution_resources`` and detached by ``release_resources``;
    this input bundle does not perform automatic cleanup. Extend the resource
    rebind tests when adding fields, including any cleanup ordering constraints.
    """

    resource_manager: ResourceManager
    scheduler: RequestScheduler
    kv_cache_transceiver: Optional[KvCacheTransceiver]
    peft_cache_config: Optional[PeftCacheConfig]
    virtual_memory_pools: Optional[dict]
    kv_connector_manager: Optional[KvCacheConnectorManager]
    dwdp_manager: Optional[DwdpManager]
    dense_dwdp_manager: Optional[DenseDwdpManager]
    max_seq_len: Optional[int]
    max_num_sequences: int
    waiting_queue_policy: WaitingQueuePolicy


@dataclasses.dataclass(frozen=True)
class _ExecutorExecutionConfig:
    disable_overlap_scheduler: bool
    enable_early_first_token_response: bool
    max_input_len: int
    max_batch_size: int
    max_beam_width: int
    max_draft_len: int
    max_total_draft_tokens: int
    garbage_collection_gen0_threshold: Optional[int]
    resource_governor_queue: object
    hang_detection_timeout: Optional[int]
    enable_kv_pool_rebalance: bool
    # cache_transceiver_config.max_tokens_in_buffer was set by the user.
    transfer_budget_is_explicit: bool = False
    # kv_cache_config.defer_generation_only_release.
    defer_generation_only_release: bool = False


def _without_batch_idx_first(requests: List[LlmRequest]) -> List[LlmRequest]:
    """A new list of ``requests``, those without a batch index first, stably."""
    without_batch_idx = [req for req in requests if req.py_batch_idx is None]
    if not without_batch_idx:
        return list(requests)
    return without_batch_idx + [
        req for req in requests if req.py_batch_idx is not None
    ]


def _resolve_adp_cuda_graph_batch_sizes(
    model_engine: ModelEngine, ) -> tuple[int, ...] | None:
    """Decode CUDA graph batch sizes for ADP routing, or None.

    Only padded decode graphs round every ADP rank up to one captured size,
    so the bucket key applies only when the engine pads decode batches.
    """
    if (model_engine.cuda_graph_config is None
            or not model_engine.cuda_graph_padding_enabled):
        return None
    return tuple(model_engine.cuda_graph_batch_sizes) or None


_TORCH_MEM_FRACTION_LOCK = threading.RLock()
_ACTIVE_TORCH_MEM_FRACTIONS: dict[int, weakref.WeakKeyDictionary["PyExecutor",
                                                                 float]] = {}


class PyExecutor:
    # Requests generate tokens, rather than finish after one forward.
    is_generation_model = True
    # True while the overlap loop runs with the execution stream current
    # (_overlap_loop_stream_scope).
    _loop_on_execution_stream = False
    _on_context_chunk_end: Optional[Callable[[List[LlmRequest]], None]] = None
    # Whether the model opted into running the overlap loop on the execution
    # stream (RuntimeHooks.loop_on_execution_stream); read once at construction.
    _execution_stream_loop_armed = False
    # Skip the batch wait on busy fetches while context work is held
    # (RuntimeHooks.ctx_batch_wait_skip); read once at construction.
    _ctx_batch_wait_skip = False
    _early_host_work = False
    _overlap_ctx_finish_first = False
    _context_sends_pending = False
    # Post-launch admission on an attention-DP disaggregated generation
    # server; see _init_postlaunch_admit. ``_postlaunch_build`` stages the
    # LlmRequest build of fetched generation-only requests,
    # ``_postlaunch_genprep`` defers their gen-init resource preparation and
    # receive start; both run after the step's forward is launched, and only
    # while the overlap loop runs (``_postlaunch_in_loop``).
    _postlaunch_admission_opted_in = False
    # Resolve the model opt-in before warmup. Ordinary executors have no group state.
    _multistep: MultistepDecode | None = None
    _postlaunch_build = False
    _postlaunch_genprep = False
    _postlaunch_in_loop = False
    _postlaunch_min_tokens = 0
    _postlaunch_items: Optional[List[RequestQueueItem]] = None
    _postlaunch_gen_init: Optional[List[LlmRequest]] = None
    # Set in __init__; None on an executor built without it, which then has no
    # scheduler to report held-back context batches to.
    scheduler: Optional[RequestScheduler] = None
    # Whether an FMHA library that keeps per-step counters is enabled
    # (TLLM_FMHA_LIBS); read once at construction, False by default.
    _fmha_step_stats_enabled = False
    # The model's executor events (RuntimeHooks.executor_events); read once at
    # construction.
    _executor_events: Optional[ExecutorEvents] = None
    # Generation-only requests admitted beyond max_num_active_requests; set at
    # construction.
    disagg_gen_prefetch_requests = 0
    _prefetch_in_headroom = False
    # The executor-thread CPU pin's remask thread and its stop event; set by
    # host_stall.arm_executor_thread.
    _pin_remask_stop: Optional[threading.Event] = None
    _pin_remask_thread: Optional[threading.Thread] = None
    # Whether the waiting queue's wait cap needs rank 0's clock on every rank.
    _waiting_queue_needs_clock = False
    # Whether the ADP rank-state allgather carries rank 0's pending-request
    # count for the busy-path fetch; set at construction.
    _fetch_hint_enabled = False
    # Whether the overlap loop defers the KV cache close of finished
    # generation-only requests (kv_cache_config.defer_generation_only_release).
    _defer_generation_only_release = False
    # Whether the model forward runs under torch.compile; read once at construction.
    _uses_torch_compile = False
    # TLLM_BENCHMARK_REQ_QUEUES_SIZE schedule state; see _configure_benchmark_req_queues_size.
    _benchmark_sweep = False
    _benchmark_stage_error: Optional[str] = None
    _benchmark_stage_base_fetch = 0
    _benchmark_gate_rearm_pending = False
    # Whether the KV cache manager is a KVCacheManagerV2; set at construction.
    _is_kv_manager_v2 = False
    # Device memory in use as read for the last measured record, or at startup
    # before the first one. Zero-duration records (idle heartbeats, queue
    # snapshots) report it instead of querying CUDA, which can be unavailable
    # while the engine is idle (e.g. while its CUDA state is checkpointed).
    _last_gpu_mem_usage = 0
    # Context chunks given back since the last stats record, by cause, and their tokens.
    _num_skipped_forward_ctx_chunks = 0
    _num_dropped_ctx_chunks = 0
    _num_reverted_ctx_tokens = 0
    # Shutdown publication is leader-only, while join/finalize runs on every rank.
    shutdown_all_ranks = True
    # Defaults for executors built without __init__ (test stubs); __init__ sets
    # the real values.
    _packed_sync_enabled = False
    _stage_timing = False
    should_exclude_last_generation_logits = False
    # Set on a rank that reports completions while requests its first-token
    # check finished, which run no batch, wait for an iteration-stats record.
    _has_close_outs_pending_iter_stats = False
    # Turns the responses a rank gathers to the leader into what the leader's
    # consumer forwards. Set to the same callable on every rank, or on none.
    peer_response_packer: Optional[Callable[[Iterable], list]] = None
    # Host memory this process lends to a Mooncake store pool; set by the executor
    # creator when llm_args.store_host_donor is on and released in shutdown().
    store_host_donor: Optional["StoreHostDonor"] = None

    # Minimum number of async micro batches for async PP execution.
    # This is a trade-off between memory usage and performance.
    # If the number of micro batches is too small, the executor will spend too much time in synchronization.
    # If the number of micro batches is too large, the executor will spend too much host memory (No additional GPU memory is required).
    # 1024 in-flight micro batches can avoid synchronization in most cases and keep host memory usage low.
    MIN_ASYNC_MICRO_BATCH_NUM = 1024
    # The buffered responses and terminations of a merged transfer flush, which
    # the next _enqueue_responses gather delivers.
    _merged_transfer_flush: Optional[Tuple[List[Tuple[int, LlmResponse]],
                                           List[LlmRequest]]] = None
    # The longest a received request waits for its parse to overlap a GPU wait.
    INTAKE_WAIT_BOUND_S = 0.03  # 30 ms
    # The executor owns staging. Intake reads _fetch_may_block to avoid waiting
    # while the executor waits for requests. Bare executors publish directly.
    client_io_during_gpu_wait = False
    _stagger_stream_interval = False
    _stage_responses_enabled = False
    _r0_io_gate: Optional[RankZeroIOGate] = None
    _stage_responses = False
    # (request id, response, result queue) entries.
    _staged_responses: list[tuple[int, LlmResponse,
                                  Optional["ActorHandle"]]] | None = None
    # Ended-group keys retired once the staged responses ahead of them are out.
    _staged_retirements: Sequence[int] = ()
    _loop_iteration = 0
    _staged_at = 0
    _fetch_may_block = False
    # Holds context final windows across passes when that empties decoder passes (set by __init__).
    ctx_decoder_batcher: Optional[CtxDecoderBatcher] = None
    # Synchronizes attention-DP prefill cadence and Phase 2 context budgets (set by __init__).
    adp_prefill_sync: Optional[AdpPrefillSyncController] = None
    # Process-wide PyTorch CUDA memory fraction applied for this executor on creation.
    _torch_mem_fraction: Optional[float] = None
    enable_batch_waiting: bool = False
    batch_wait_iter_log: str = ""
    # Declared on the class for executors built without __init__, which the
    # connector bring-up and shutdown paths still reach.
    _kv_connector_config = None

    def __init__(
        self,
        resource_manager,
        scheduler: RequestScheduler,
        model_engine: ModelEngine,
        sampler: Sampler,
        dist: Distributed,
        max_num_sequences: int,
        drafter: Optional[Drafter] = None,
        disable_overlap_scheduler: bool = False,
        enable_early_first_token_response: bool = False,
        max_input_len: int = 0x7fffffff,
        max_batch_size: int = 8,
        max_beam_width: int = 1,
        max_draft_len: int = 0,
        max_total_draft_tokens: int = 0,
        kv_cache_transceiver: Optional[KvCacheTransceiver] = None,
        guided_decoder: Optional[GuidedDecoder] = None,
        capturable_guided_decoder: Optional[CapturableGuidedDecoder] = None,
        garbage_collection_gen0_threshold: Optional[int] = None,
        start_worker: bool = True,
        kv_connector_manager: Optional[KvCacheConnectorManager] = None,
        resource_governor_queue=None,
        max_seq_len: Optional[int] = None,
        peft_cache_config: Optional[PeftCacheConfig] = None,
        virtual_memory_pools: Optional[dict] = None,
        hang_detection_timeout: Optional[int] = None,
        execution_stream: Optional[torch.cuda.Stream] = None,
        waiting_queue_policy: WaitingQueuePolicy = WaitingQueuePolicy.FCFS,
        adp_router: Optional[ADPRouter] = None,
        dwdp_manager: Optional[DwdpManager] = None,
        dense_dwdp_manager: Optional[DenseDwdpManager] = None,
        enable_kv_pool_rebalance: bool = False,
        kv_pool_rebalance_check_interval: int = KV_POOL_REBALANCE_CHECK_INTERVAL,
        enable_adp_dummy_fixes: bool = False,
        enable_scheduler_aware_adp_dummy: bool = False,
        enable_non_overlap_adp_forward_intent: bool = False,
        gen_preemption: Optional[GenPreemptionConfig] = None,
        transfer_budget_is_explicit: bool = False,
        defer_generation_only_release: bool = False,
    ) -> None:
        if kv_pool_rebalance_check_interval <= 0:
            raise ValueError(
                "kv_pool_rebalance_check_interval must be positive, got "
                f"{kv_pool_rebalance_check_interval}")
        super(PyExecutor, self).__init__()
        # Iteration throttle for the KV pool rebalance check.  See
        # _can_pause_for_rebalance / _agreed_need_adjustment.
        self._rebalance_check_interval = kv_pool_rebalance_check_interval
        self._metrics: dict[str, float | dict[str, float]] = {}
        self.device_id = torch.cuda.current_device()
        self.dist = dist
        self.global_rank = dist.rank
        # Store the execution stream for decoder/model forward operations.
        # This stream is used for proper synchronization with
        # KVCacheTransferManager. execution_stream can be provided by
        # create_py_executor. Create a new stream if none provided.
        self.execution_stream = execution_stream if execution_stream is not None else torch.cuda.Stream(
        )
        # Encoder-decoder requests use a dedicated encoder stream so the
        # encoder forward does not serialize the decoder forward when the
        # two operate on disjoint request sets. Per-request CUDA events
        # carry the encoder->decoder dependency to the eventual consumer.
        self.encoder_stream = torch.cuda.Stream()
        # _forward_step orders the current and execution streams with these two
        # events, re-recorded every step: a wait captures the record current at
        # the time of the wait.
        self._stream_ordering_events = (torch.cuda.Event(), torch.cuda.Event())
        # Phase teardown joins users and synchronizes CUDA before rebinding.
        # Sampling synchronization resources therefore live with the executor.
        self.sample_stream = torch.cuda.Stream()
        self.finish_sample_event = torch.cuda.Event()
        logger.info(
            f"[PyExecutor] execution_stream initialized: {self.execution_stream}; "
            f"encoder_stream initialized: {self.encoder_stream}.")

        self.peft_cache_config = peft_cache_config

        # Profile windows (runtime start_profile()/stop_profile() and the
        # TLLM_PROFILE_START_STOP environment variable) live in the
        # controller; the manager adds per-iteration timing and the
        # iteration log around them.
        self._profile_controller = ProfileController(
            rank=self.global_rank,
            current_iteration=lambda: self.iter_counter,
            is_warmup=lambda: self.is_warmup,
            broadcast_start=self._broadcast_profile_start,
            broadcast_stop=self._broadcast_profile_stop,
            sync_ranks_stop=self.dist.allgather
            if self.dist.world_size > 1 else None,
            pause_hang_detector=lambda:
            (self.hang_detector.pause()
             if self.hang_detector is not None else nullcontext()),
            extend_hang_detector=lambda seconds:
            (self.hang_detector.extend(seconds)
             if self.hang_detector is not None else nullcontext()),
        )
        self._perf_metrics = PerfMetricsCollector()
        self._profile_manager = PyExecutorProfileManager(self)

        self.model_engine = model_engine
        # The engine's load balancer (None for most models): the executor
        # feeds it the scheduled batches and reports its iteration stats.
        self._moe_load_balancer = model_engine.moe_load_balancer
        self._uses_torch_compile = model_engine.uses_torch_compile

        model = self.model_engine.model
        if model is not None and hasattr(model, "lm_head"):
            self._num_embeddings: int | None = cast(
                int, model.lm_head.num_embeddings)
        else:
            self._num_embeddings = None

        hooks = runtime_hooks_of(model_engine.model)
        self._execution_stream_loop_armed = hooks.loop_on_execution_stream
        self._executor_events = hooks.executor_events
        self._enable_adp_dummy_fixes = enable_adp_dummy_fixes
        self._enable_scheduler_aware_adp_dummy = enable_scheduler_aware_adp_dummy
        self._enable_non_overlap_adp_forward_intent = enable_non_overlap_adp_forward_intent
        self.sampler = sampler
        self.drafter = drafter
        self.guided_decoder = guided_decoder
        # The decoder installed in the model engine for one-model speculative
        # decoding. Its build runs as CUDA host functions, so the executor
        # collects its failures with _handle_capturable_guided_decoder_errors.
        self.capturable_guided_decoder = capturable_guided_decoder
        self._execution_config = _ExecutorExecutionConfig(
            disable_overlap_scheduler=disable_overlap_scheduler,
            enable_early_first_token_response=enable_early_first_token_response,
            max_input_len=max_input_len,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            max_draft_len=max_draft_len,
            max_total_draft_tokens=max_total_draft_tokens,
            garbage_collection_gen0_threshold=garbage_collection_gen0_threshold,
            resource_governor_queue=resource_governor_queue,
            hang_detection_timeout=hang_detection_timeout,
            enable_kv_pool_rebalance=enable_kv_pool_rebalance,
            transfer_budget_is_explicit=transfer_budget_is_explicit,
            defer_generation_only_release=defer_generation_only_release,
        )
        self._resources_released = False
        self._kv_cache_managers_preserved = False
        self._closed = False
        _LIVE_EXECUTORS.add(self)
        self._gen_preemption_settings = gen_preemption
        try:
            self._initialize_execution(
                PyExecutorResources(
                    resource_manager=resource_manager,
                    scheduler=scheduler,
                    kv_cache_transceiver=kv_cache_transceiver,
                    peft_cache_config=peft_cache_config,
                    virtual_memory_pools=virtual_memory_pools,
                    kv_connector_manager=kv_connector_manager,
                    dwdp_manager=dwdp_manager,
                    dense_dwdp_manager=dense_dwdp_manager,
                    max_seq_len=max_seq_len,
                    max_num_sequences=max_num_sequences,
                    waiting_queue_policy=waiting_queue_policy,
                ))
            if start_worker:
                self.start_worker()
        except BaseException:
            _LIVE_EXECUTORS.discard(self)
            raise

    def _initialize_execution(self, resources: PyExecutorResources) -> None:
        """Initialize a stopped execution phase and warm its bound resources."""
        model_engine = self.model_engine
        sampler = self.sampler
        drafter = self.drafter
        guided_decoder = self.guided_decoder
        dist = self.dist
        resource_manager = resources.resource_manager
        scheduler = resources.scheduler
        kv_cache_transceiver = resources.kv_cache_transceiver
        peft_cache_config = resources.peft_cache_config
        virtual_memory_pools = resources.virtual_memory_pools
        kv_connector_manager = resources.kv_connector_manager
        dwdp_manager = resources.dwdp_manager
        dense_dwdp_manager = resources.dense_dwdp_manager
        max_seq_len = resources.max_seq_len
        max_num_sequences = resources.max_num_sequences
        waiting_queue_policy = resources.waiting_queue_policy
        disable_overlap_scheduler = self._execution_config.disable_overlap_scheduler
        enable_early_first_token_response = self._execution_config.enable_early_first_token_response
        max_input_len = self._execution_config.max_input_len
        max_batch_size = self._execution_config.max_batch_size
        max_beam_width = self._execution_config.max_beam_width
        max_draft_len = self._execution_config.max_draft_len
        max_total_draft_tokens = self._execution_config.max_total_draft_tokens
        garbage_collection_gen0_threshold = self._execution_config.garbage_collection_gen0_threshold
        resource_governor_queue = self._execution_config.resource_governor_queue
        hang_detection_timeout = self._execution_config.hang_detection_timeout
        enable_kv_pool_rebalance = self._execution_config.enable_kv_pool_rebalance
        transfer_budget_is_explicit = self._execution_config.transfer_budget_is_explicit
        # Before anything is bound or warmed up, so that a combination this
        # executor cannot drive fails before the warmup forwards.
        self._validate_dwdp_managers(dwdp_manager, dense_dwdp_manager,
                                     disable_overlap_scheduler)
        self.peft_cache_config = peft_cache_config
        self.iter_counter = 0
        self._reset_scheduler_failure_state()
        self._profile_controller.reset_iterations()

        self._metrics = {}
        self._disagg_coordinator = None
        self._ctx_mla_kv_len_cap = "unset"
        # related modules
        self.resource_manager = resource_manager
        self.kv_connector_manager = kv_connector_manager
        self.dwdp_manager = dwdp_manager
        self.dense_dwdp_manager = dense_dwdp_manager
        # Compatibility checks and MultimodalScheduler wrapping live in
        # `create_py_executor_instance`; the executor only keeps the flag
        # its loop paths branch on.
        self._mm_encoder_item_scheduling_enabled = (
            model_engine.mm_encoder_item_scheduling_enabled)
        # Attention-DP ranks share one encoder TP pass, so all of them enter
        # each encoder step. They skip it together while no rank can have MM
        # encoder work: the can-queue vote and the new requests keep
        # _mm_encoder_work_possible the same on every rank.
        self._mm_encoder_collective = bool(
            self._mm_encoder_item_scheduling_enabled
            and model_engine.mm_encoder_collective_required)
        self._mm_encoder_work_possible = True
        self.scheduler = scheduler
        # Warmup finalization checks disaggregation before request queues and
        # the hang-detector status provider are initialized.
        self.kv_cache_transceiver = kv_cache_transceiver
        # Context-only preemption must not free pages a transfer still reads.
        set_probe = getattr(get_llm_scheduler(self.scheduler),
                            "set_transfer_probe", None)
        transfer_probe = getattr(kv_cache_transceiver, "has_inflight_transfer",
                                 None)
        if set_probe is not None and transfer_probe is not None:
            set_probe(transfer_probe)
        self.enable_attention_dp = model_engine.enable_attention_dp
        self.ctx_decoder_batcher = install_ctx_decoder_batch(self)
        # Opt-in in-graph sampling: let the engine sample inside its forward CUDA
        # graph. The sampler resolves each batch to a tier and stages the
        # buffers the in-graph step reads; the engine keys its graph cache on
        # the tier and calls back at the tail of the forward. Both hooks stay
        # unregistered (and the engine unchanged) unless the sampler implements
        # the protocol and the feature is enabled.
        if (model_engine.enable_in_graph_sampling
                and hasattr(sampler, "resolve_in_graph_sample_type")):
            model_engine.register_sample_type_resolver(
                sampler.resolve_in_graph_sample_type,
                sampler.stage_in_graph_sampling)
            model_engine.register_sample_in_graph_callable(
                self._sample_in_graph)
        # Under beam search a request's per-beam token lists are not the
        # hypotheses the beams hold; the sampler rebuilds those for the engine's
        # logits post-processors.
        if hasattr(sampler, "start_beam_histories"):
            model_engine.register_beam_histories_callable(
                sampler.start_beam_histories)
        self.draft_model_engine = getattr(self.drafter, "draft_model_engine",
                                          None)
        self.disable_overlap_scheduler = disable_overlap_scheduler
        self.enable_kv_pool_rebalance = enable_kv_pool_rebalance
        # Countdown of drain iterations remaining before a pipeline-parallel
        # rebalance can run; None when no rebalance is pending.  Only
        # _executor_loop_pp uses it -- see _start_pp_rebalance_drain.
        self._pp_rebalance_drain_iters: Optional[int] = None
        self.enable_early_first_token_response = enable_early_first_token_response
        self.virtual_memory_pools = virtual_memory_pools
        self._sleeping_memory_tags: set[ExecutorMemoryType] = set()
        self._sleep_padding_dummies: list[tuple[CUDAGraphRunner,
                                                tuple[tuple[int, int],
                                                      ...]]] = []
        self._sleep_guard_managers: list[KVCacheManagerV2] = []

        # enqueue and _fetch_new_requests used data
        self.active = True
        self.max_beam_width = max_beam_width
        self.max_draft_len = max_draft_len
        self.max_total_draft_tokens = max_total_draft_tokens
        # This iteration's speculation switch and draft length, passed to every
        # target forward; the forward may return a narrower effective length.
        self.enable_spec_decode = model_engine.is_spec_decode
        self.runtime_draft_len = (get_static_draft_len(model_engine.spec_config)
                                  if model_engine.is_spec_decode else 0)
        self.llm_args = self.model_engine.llm_args
        self._decode_only = is_decode_only(
            getattr(self.llm_args, "sparse_attention_config", None))
        self._kv_connector_config = self.llm_args.kv_connector_config
        self.max_stats_len = self.llm_args.max_stats_len
        self.max_num_tokens = self.llm_args.max_num_tokens
        self.print_log = self.llm_args.print_iter_log
        self.client_io_during_gpu_wait = self.llm_args.enable_client_io_during_gpu_wait
        runtime_config = self.llm_args.executor_runtime_config
        self._stagger_stream_interval = runtime_config is not None and runtime_config.stagger_stream_interval
        overlap_leader = (not disable_overlap_scheduler and self.dist.rank == 0
                          and self.dist.pp_size == 1)
        self._stage_responses_enabled = (runtime_config is not None
                                         and runtime_config.stage_responses
                                         and overlap_leader)
        self._r0_io_gate = (RankZeroIOGate(runtime_config.rank0_io_gate_ms)
                            if runtime_config is not None
                            and runtime_config.rank0_io_gate_ms
                            and overlap_leader else None)
        # Responses held for the next GPU wait.
        self._staged_responses = []
        self._staged_retirements: List[int] = []
        self._staged_request_id_releases: List[Tuple[int, Optional[int]]] = []
        # Set while the overlap loop waits on the GPU, and for good at shutdown:
        # the request-intake thread parses then (wait_for_intake_window).
        self._intake_window = threading.Event()
        self._intake_window_started = 0.0
        self.enable_iter_perf_stats = self.llm_args.enable_iter_perf_stats
        self._fmha_step_stats_enabled = bool(step_stats_fmha_lib_classes())
        self.enable_iter_req_stats = self.llm_args.enable_iter_req_stats
        self.iter_perf_stats_interval = self.llm_args.iter_perf_stats_interval
        # Request counts not yet reported by an IterationStats record. They
        # accumulate across iterations skipped by iter_perf_stats_interval and
        # drain into the next emitted record, so sums over records stay exact.
        self._pending_num_new_active_requests = 0
        self._pending_num_completed_requests = 0
        self._quiescent_stats_iter: Optional[int] = None
        self._stats_has_pending_work = False
        # Idle heartbeats: the monotonic time the next one is due on this
        # rank, and the rows the latest one added to self.stats (a newer
        # heartbeat replaces them, see _publish_idle_heartbeat).
        self._next_idle_heartbeat_time = 0.0
        self._idle_heartbeat_rows: List[Union[str, tuple]] = []
        # The iteration whose idle wait was cut short to let a loop pass
        # settle pending work (see _plan_idle_heartbeat_wait).
        self._idle_recheck_iter: Optional[int] = None
        # Queue snapshots of a busy engine: the queued counters last exported
        # and the monotonic time an unchanged snapshot may be exported again
        # (see _append_queue_snapshot).
        self._queue_snapshot_counters: Optional[tuple] = None
        self._next_queue_snapshot_time = 0.0
        # Requests finished by their first-token check in a sampled iteration,
        # waiting for their final requestStats entry; their completions are
        # already counted.
        self._pending_close_out_requests: List[LlmRequest] = []
        self.stream_interval = self.llm_args.stream_interval
        # Streaming: also emit on decoding iterations 2..N when the model's
        # runtime hooks ask for it (RuntimeHooks.first_content_emit_iters; 1,
        # the default, keeps the stock schedule).
        model_hooks = runtime_hooks_of(model_engine.model)
        self.first_content_emit_iters = max(
            1, model_hooks.first_content_emit_iters)
        if self.stream_interval > 1 and self.first_content_emit_iters > 1:
            logger.info(
                f"first-content emission engaged: emit on decoding iters "
                f"<= {self.first_content_emit_iters} (stream_interval "
                f"{self.stream_interval}), rank {self.dist.rank}")
        self._late_compile_detect = False
        if model_hooks.mxfp8_pinned_tactics or model_hooks.late_compile_detect:
            self._late_compile_detect = _arm_runtime_opt_ins(model_hooks)
        if model_hooks.ctx_batch_wait_skip:
            self._ctx_batch_wait_skip = _ctx_batch_wait_skip_enabled(
                model_hooks)
        if model_hooks.postlaunch_admission:
            self._postlaunch_admission_opted_in = True
        if model_hooks.gpu_timestamps:
            arm_gpu_timestamps()
        timing_side_stream = False
        if model_hooks.perf_metrics_timing_side_stream:
            timing_side_stream = True
        self.perf_manager = PerfMetricsManager(
            enabled=self.llm_args.return_perf_metrics,
            timing_side_stream=timing_side_stream)
        self.attention_dp_enable_balance = (
            self.llm_args.attention_dp_config is not None
            and self.llm_args.attention_dp_config.enable_balance)
        if self.attention_dp_enable_balance:
            self.attention_dp_time_out_iters = self.llm_args.attention_dp_config.timeout_iters
            self.attention_dp_batching_wait_iters = self.llm_args.attention_dp_config.batching_wait_iters
            # ADP balancing withholds context for up to attention_dp_config.timeout_iters
            # so all ranks start prefill together, which keeps a few ranks' large prefill
            # chunks from setting the DP-padded MoE workload for every rank. When output
            # lengths vary, ranks drain asynchronously and that saturated-load timeout
            # leaves ranks holding decode work waiting on an alignment that may not come.
            #
            # TLLM_ADP_BALANCE_MIN_GENERATION_REQUESTS: the per-rank count of real
            # decode work -- attention-DP pad dummies excluded -- below which the
            # batch counts as under-occupied and the shorter timeout applies.
            # This is the only switch; 0 (default) disables the path. Keep it in
            # [0, max_batch_size].
            # TLLM_ADP_BALANCE_LOW_OCCUPANCY_TIMEOUT_ITERS: that shorter timeout, in
            # scheduler iterations. 0 (default) releases context on the first
            # under-occupied check. Keep it in [0, timeout_iters].
            self.attention_dp_min_generation_requests = int(
                os.environ.get("TLLM_ADP_BALANCE_MIN_GENERATION_REQUESTS", 0))
            if not 0 <= self.attention_dp_min_generation_requests <= max_batch_size:
                raise ValueError(
                    "TLLM_ADP_BALANCE_MIN_GENERATION_REQUESTS must be between "
                    f"0 and max_batch_size ({max_batch_size})")
            self.attention_dp_low_occupancy_timeout_iters = int(
                os.environ.get("TLLM_ADP_BALANCE_LOW_OCCUPANCY_TIMEOUT_ITERS",
                               0))
            if not (0 <= self.attention_dp_low_occupancy_timeout_iters <=
                    self.attention_dp_time_out_iters):
                # Above the configured timeout it would wait longer precisely
                # when the system is less occupied, which inverts the feature.
                raise ValueError(
                    "TLLM_ADP_BALANCE_LOW_OCCUPANCY_TIMEOUT_ITERS must be "
                    "between 0 and attention_dp_config.timeout_iters "
                    f"({self.attention_dp_time_out_iters})")
        self.batch_wait_timeout_ms = self.llm_args.batch_wait_timeout_ms
        self.batch_wait_timeout_iters = self.llm_args.batch_wait_timeout_iters
        self.batch_wait_max_tokens_ratio = self.llm_args.batch_wait_max_tokens_ratio
        self.enable_batch_waiting = self.batch_wait_timeout_iters > 0 or self.batch_wait_max_tokens_ratio > 0

        self.num_fetch_requests_cur_rank = 0
        self.num_fetch_requests = 0
        self.shutdown_event = threading.Event()

        # Rolling true acceptance-rate tracking for permanent speculation
        # disable.
        self.speculation_permanently_disabled = False
        self.speculation_gate = None
        spec_config = self.model_engine.spec_config
        if spec_config is not None:
            window = getattr(spec_config, 'acceptance_rate_window_size', None)
            threshold = getattr(spec_config, 'acceptance_rate_threshold', None)
            if window and threshold is not None:
                self.speculation_gate = SpeculationGate(window, threshold)

        self._dspark_cost_profiler = None
        if getattr(self.model_engine, "_dspark_confidence_enabled", False):
            from ..speculative.dspark_profile import DSparkCostProfiler
            self._dspark_cost_profiler = DSparkCostProfiler.from_env(
                rank=getattr(self.dist, "rank", 0) if self.dist else 0)

        self._response_channel = ResponseChannel()
        # If the event-loop thread (PyExecutor._event_loop_wrapper) raises
        # an exception (e.g. KV cache OOM), it is stashed here so the
        # response paths can surface it instead of hanging:
        #   - _await_single_response re-raises it as a RuntimeError, and
        #   - BaseWorker.AwaitResponseHelper (the bridge between this
        #     engine and per-request GenerationResult queues) reads it to
        #     broadcast an ErrorResponse to every pending request, waking
        #     callers parked in queue.get() / aqueue.get().
        #   - RPC workers read execution_error to fail requests on the stream.
        self._event_loop_error: Optional[BaseException] = None
        # Set once the stashed error has been surfaced to a client. Gates the
        # rank-crash hard kill: if the failure is already reportable, killing
        # the world only replaces a traceback with exit 137. threading.Event
        # because the kill runs on a daemon thread.
        #
        # Only rank 0 can ever set this: both delivery sites need a client
        # consumer (_await_single_response, and AwaitResponseHelper on the
        # single-process path), and subordinate ranks block in wait_shutdown()
        # with no response thread. So in a SYMMETRIC crash the subordinates'
        # kills still fire at crash+grace, and the "N clean tracebacks instead
        # of exit 137" outcome only holds if every subordinate finishes cleanup
        # and exits within the grace -- destroy_process_group() on a wedged
        # NCCL communicator can exceed it. That is the intended tradeoff: the
        # timer doubles as protection against wedged teardown.
        self._event_loop_error_delivered = threading.Event()

        # kv cache events
        self.kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        self.draft_kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
        compression = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
        self._on_context_chunk_end = getattr(compression,
                                             "on_context_chunk_end", None)
        self._is_kv_manager_v2 = isinstance(self.kv_cache_manager,
                                            KVCacheManagerV2)
        # A request its transferred first token ends never decodes, so its
        # completion bound need not cover a decode step; see
        # `_finish_gen_requests_ended_by_first_token`.
        first_token_close_out = (self.kv_cache_transceiver is not None
                                 and not self._kv_connector_moves_kv)
        for manager in (self.kv_cache_manager, self.draft_kv_cache_manager):
            if isinstance(manager, KVCacheManagerV2):
                manager.set_first_token_close_out(first_token_close_out)
        self._defer_generation_only_release = (
            self._is_kv_manager_v2
            and self._execution_config.defer_generation_only_release)
        # The KV cache manager takes Mamba snapshots inside the forward and
        # finishes them on the execution stream right after it (_forward_step).
        self._finish_inforward_snapshots = (
            self._is_kv_manager_v2
            and self.kv_cache_manager.inforward_snapshot_rows > 0)
        cross_kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER)
        self.track_unique_tokens = self._should_track_unique_tokens(
            self.kv_cache_manager,
            self.draft_kv_cache_manager,
            cross_kv_cache_manager,
            self.kv_cache_transceiver,
        )
        self.enable_joint_kv_cache_reuse = (
            self._is_kv_manager_v2
            and self.kv_cache_manager.enable_joint_kv_cache_reuse)
        # V2 owns KV allocation, suspend, resume, and context finalization.
        # The executor skips the V1 terminate/pause paths and finalizes V2
        # context resources before transfer or response handling can terminate
        # a request.
        self._prefetched_request_ids: set[int] = set()
        self.enable_kv_cache_events = (
            self.kv_cache_manager.event_buffer_max_size > 0 or getattr(
                self.kv_cache_manager, "streaming_kv_events_enabled", False))
        # Event routing also needs the sum of actual per-rank capacities after
        # pool rebalance. Keep sampling internal unless GetLoad was enabled.
        routing_load_enabled = (getattr(
            self.llm_args, "_enable_routing_load", False) or getattr(
                self.kv_cache_manager, "streaming_kv_events_enabled", False))
        self._kv_load_tracker = KvLoadTracker(
            self.kv_cache_manager,
            int(self.dist.tp_rank) if self.enable_attention_dp else 0,
            routing_load_enabled)
        self._kv_cache_capacity = self._read_kv_cache_capacity()
        self._openengine_discovery = {}
        self._openengine_node_server = None
        if self._kv_load_tracker.enabled:
            initial_sample = self._kv_load_tracker.sample(
                self._kv_cache_capacity, force=True)
            if self.enable_attention_dp:
                rank_loads = self.dist.tp_allgather(initial_sample)
                if self.dist.rank == 0 and all(rank_loads):
                    self._kv_load_tracker.snapshot = aggregate_load(rank_loads)
            elif initial_sample:
                self._kv_load_tracker.record_local(initial_sample)
        self.enable_kv_cache_reuse = self.kv_cache_manager.enable_block_reuse
        # Router Replay (R3): SharedRouteCache bound, derived once from the KV
        # pool token capacity on the first non-warmup step (0 = block reuse off,
        # -1 = capacity unknown -> the capturer keeps its own fallback bound).
        self._route_cache_capacity: Optional[int] = None
        # AsyncTransferManager pin/unpin path is V1-only; V2 holds blocks via _KVCache refcount.
        self.enable_partial_reuse_for_disagg = (
            self.enable_kv_cache_reuse
            and self.kv_cache_manager.enable_partial_reuse
            and not self._is_kv_manager_v2)
        # Store+pin ctx blocks into the reuse trie at transfer start so the next
        # request reuses them immediately (PP>1 otherwise commits too late and
        # only partially matches). No collective is required for the
        # store-and-pin operation. store_blocks_for_reuse is V1-only;
        # KVCacheManagerV2 has no equivalent yet.
        self.enable_disagg_partial_reuse_store = (
            self.enable_partial_reuse_for_disagg
            and not self.kv_cache_manager.is_vswa)
        # Early-terminating the ctx request in _handle_responses (at prefill
        # done) is a PP=1-only latency win. Under PP>1, ctx termination is
        # routed through the DisaggPPTerminationHandler cross-rank ring
        # consensus, which is only validated against the transfer-complete
        # trigger; driving it from the early path regressed to a hang in CI.
        # So PP>1 keeps eager-store but terminates via the transfer-complete path.
        self.force_terminate_ctx_for_partial_reuse = (
            self.enable_disagg_partial_reuse_store and self.dist.pp_size == 1)

        self._warn_if_kv_block_budget_unchecked()

        self.max_input_len = max_input_len
        # _executor_loop private data
        self.max_num_active_requests = model_engine.get_max_num_sequences()
        # nvbug-6133201: under attention DP, tighten the per-rank request
        # cap so per-rank gen-phase step-token load cannot exceed
        # max_num_tokens. No-op for correctly-sized configs.
        if self.enable_attention_dp:
            derived_cap = derive_attention_dp_per_rank_request_cap(
                base_cap=self.max_num_active_requests,
                max_num_tokens=self.max_num_tokens,
                max_total_draft_tokens=self.max_total_draft_tokens,
            )
            if derived_cap < self.max_num_active_requests:
                step_tokens_per_req = 1 + max(self.max_total_draft_tokens, 0)
                required_max_num_tokens = (self.max_num_active_requests *
                                           step_tokens_per_req)
                logger.warning(
                    f"[PyExecutor] enable_attention_dp: max_num_tokens="
                    f"{self.max_num_tokens} cannot fit max_batch_size="
                    f"{self.max_num_active_requests} at {step_tokens_per_req} "
                    f"step-tokens each; capping per-rank max_num_active_requests "
                    f"to {derived_cap}. Raise max_num_tokens to "
                    f"{required_max_num_tokens} to run at the declared "
                    f"max_batch_size.")
            self.max_num_active_requests = derived_cap
        # Generation-only requests admitted beyond max_num_active_requests so
        # their KV transfer overlaps the running decode (disagg_gen_prefetch).
        # The engine counts only dedicated slots here. Overlap prefetch uses existing slots.
        self.disagg_gen_prefetch_requests = (getattr(
            model_engine, "disagg_gen_prefetch_requests",
            0) if kv_cache_transceiver is not None else 0)
        self._enable_remote_tail_adp = False
        self._remote_tail_phase = RemoteTailPhase.NONE
        self.active_requests: List[LlmRequest] = []
        self.expected_num_active_requests = 0
        # Buffer for responses staged by rank-divergent paths (disagg transfer
        # completion, ADP error handling). With ADP, _enqueue_responses does a
        # tp_gather collective; the owning DP rank has a response but the other
        # rank does not, causing a collective mismatch deadlock. Buffering the
        # responses and flushing them at a synchronised point in the executor
        # loop avoids the mismatch.
        self._pending_transfer_responses: List[Tuple[int, LlmResponse]] = []
        self._pending_request_id_releases: List[Tuple[int, Optional[int]]] = []
        self._next_request_id_vote_time = 0.0
        self._pending_pp_request_id_releases: List[Tuple[int,
                                                         Optional[int]]] = []
        self._pp_retired_request_ids: Dict[Tuple[int, Optional[int]],
                                           set[int]] = {}
        self._cp_ready_request_id_releases: List[Tuple[int, Optional[int]]] = []
        self._cp_retired_request_ids: Dict[Tuple[int, Optional[int]],
                                           set[int]] = {}
        # Failed requests whose KV blocks an unpinned transfer still touches,
        # keyed by id(request): freed only after the transceiver lets go (see
        # _sweep_transfer_held_failures).
        self._transfer_held_failures: Dict[int, Tuple[LlmRequest, str]] = {}
        # Requests with a buffered terminal response are terminated only after
        # the synchronized flush has published that response.  This preserves
        # queue-backed client delivery while retaining normal termination as
        # the single owner of resource and result-queue cleanup.
        self._pending_response_terminations: List[LlmRequest] = []
        # Same buffer-then-synced-flush pattern as _pending_transfer_responses
        # above: _append_iter_stats is reached from per-rank-divergent gates,
        # so its tp_allgather collective is lifted to _flush_iter_stats_synced.
        self._pending_iter_stats_dict: Optional[Dict] = None
        # Legacy ADP dummy role for overlap and PP fallback paths. The generic
        # non-overlap path derives its role from fresh per-iteration intent.
        self._adp_dummy_is_gen: bool = True
        # Dummy allocated by the current scheduling iteration. It is committed
        # to the normal forward/termination lifecycle only after every ADP rank
        # can queue; otherwise only this exact allocation is rolled back.
        self._pending_adp_dummy_request: Optional[LlmRequest] = None
        self.async_transfer_manager = AsyncTransferManager(
            self.resource_manager,
            should_store_blocks=self.enable_disagg_partial_reuse_store)

        # Wire the transfer manager into the V2 scheduler's deadlock detector.
        if hasattr(self.scheduler, "set_async_transfer_manager"):
            self.scheduler.set_async_transfer_manager(
                self.async_transfer_manager)
        if hasattr(self.scheduler, "set_retiring_gen_receives_probe"):
            self.scheduler.set_retiring_gen_receives_probe(
                self._has_scheduler_transfer_holds)

        # Router is built after async_transfer_manager so KVCacheAwareADPRouter
        # can receive the transfer-manager reference at construction time.
        self.adp_router: ADPRouter = self._create_adp_router(
            model_engine, kv_connector_manager=kv_connector_manager)
        # The router publishes the uncached-prefill estimate only when the
        # scheduler's long-prefill demotion consumes it.
        router = self.adp_router
        if (model_hooks.prefer_cached_prefix and self.enable_attention_dp
                and self.dist.rank == 0
                and not isinstance(router, KVCacheAwareADPRouter)
                and not getattr(self.kv_cache_manager, "is_estimating_kv_cache",
                                False)):
            logger.warning_once(
                f"{type(router).__name__} ignores prefer_cached_prefix. "
                "Prefix priority requires KV block reuse and "
                "attention_dp_config.enable_kv_cache_aware_routing. "
                "Conversation affinity takes precedence.",
                key="adp_router.prefer_cached_prefix")
        demote = bool(getattr(self.scheduler, "ctx_demote_uncached_tokens", 0))
        publish = getattr(router, "set_publish_uncached_estimate", None)
        if publish is not None:
            publish(demote)
        if (demote and not (self.enable_attention_dp and publish is not None)
                and not getattr(self.scheduler, "_ctx_demote_probe", False)):
            logger.warning_once(
                "Context demotion has no uncached prefill estimates. Use an "
                "attention-DP conversation or work-aware router, or a non-ADP "
                "disaggregated context worker.",
                key="scheduler_config.context_demote_no_estimates")

        self.previous_batch: Optional[BatchState] = None
        self._overlap_request_id_holds: dict[int, int] = {}
        self._overlap_deferred_request_id_releases: dict[int, LlmRequest] = {}
        self.num_scheduled_requests: int = 0
        # Populated at schedule time (see _prepare_and_schedule_batch).
        self.num_dummy_requests: int = 0
        self.num_unscheduled_requests: int = 0
        self._iter_adp_dummy_ctx_tokens = 0
        self._iter_adp_dummy_gen_tokens = 0
        self._configure_benchmark_req_queues_size()
        # Deadline state for the benchmark-disagg fill gate's retry loop.
        # None means "not currently stalled"; progress resets it.
        self._benchmark_fill_stall_since: Optional[float] = None
        self._benchmark_fill_stall_timeout_sec = _fill_stall_timeout_sec()

        # Sample-state relay mode. "1": a background thread relays them,
        # overlapping with forward, but it needs the GIL and can be starved
        # into a PP deadlock by GIL-holding native calls. "0": relay inline.
        self.pp_async_broadcast_sample_state = os.environ.get(
            "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE", "0") == "1"

        # list of requests in each PP micro batch
        # The synchronous relay retires each microbatch within its own
        # iteration, so pipeline-depth many slots suffice; the async relay
        # thread needs a large window to absorb its delivery lag.
        if self.pp_async_broadcast_sample_state:
            self.num_micro_batches = max(self.dist.pp_size,
                                         self.MIN_ASYNC_MICRO_BATCH_NUM)
        else:
            self.num_micro_batches = self.dist.pp_size
        self.micro_batches: List[BatchStatePP
                                 | None] = [None] * self.num_micro_batches
        self.send_handles = [None] * self.num_micro_batches
        # schedule handle for PP to propagate the first PP rank's schedule result
        self.send_schedule_handles = [None] * self.num_micro_batches
        self.send_expected_batch_num_handles = [None] * self.num_micro_batches
        self.unhandled_batch_counter = 0
        self.pp_scheduler_max_retry_count = int(
            os.environ.get("TLLM_PP_SCHEDULER_MAX_RETRY_COUNT", 10))
        self.pp_multi_stream_sample = os.environ.get(
            "TRTLLM_PP_MULTI_STREAM_SAMPLE", "1") == "1"
        self._beam_relay_stream: Optional[torch.cuda.Stream] = None
        if (self.dist.pp_size > 1 and self.dist.is_last_pp_rank
                and not self.pp_async_broadcast_sample_state
                and self.max_beam_width > 1
                and getattr(self.llm_args,
                            "enable_speculative_beam_history_d2h", False)):
            self._beam_relay_stream = torch.cuda.Stream()
        # Debug: compare each aggregated helix CP rank's schedule every
        # iteration; see _check_helix_schedule_consistency.
        check_requested = os.environ.get("TLLM_HELIX_AGG_CHECK_SCHEDULE",
                                         "0") == "1"
        self._check_helix_schedule = (check_requested
                                      and self.dist.mapping.has_cp_helix()
                                      and self.dist.mapping.pp_size == 1
                                      and self.kv_cache_transceiver is None)
        if check_requested and not self._check_helix_schedule:
            logger.warning(
                "TLLM_HELIX_AGG_CHECK_SCHEDULE=1 is ignored: the schedule check "
                "only runs with aggregated helix context parallelism "
                "and pipeline parallelism disabled.")
        # Set of request IDs that are currently in flight across all micro batches
        # or waiting for synchronized PP resource teardown. The scheduler avoids
        # these requests until their prior execution state is safe to reuse.
        self.inflight_req_ids = ReqIdsSet()
        self._pending_recompute_pause_ids: set[int] = set()

        # Encoder-decoder models execute the encoder and decoder in separate
        # iterations in both executor loops. PP usage is very rare for these
        # models, so encoder PP send/recv support is not implemented in the
        # PyTorch path for now. Reject pp_size > 1.
        # TODO: Add support for pp + encoder models
        self.is_encoder_decoder = bool(
            getattr(getattr(self.model_engine.model, "model_config", None),
                    "is_encoder_decoder", False))
        if self.is_encoder_decoder:
            if self.dist.pp_size > 1:
                raise NotImplementedError(
                    "pp_size > 1 is not supported for encoder-decoder models "
                    "in the PyTorch flow; encoder send/recv hooks are out of "
                    "scope. Set pp_size=1 to run T5/BART/mBART.")
            if (self.llm_args.prefill_cuda_graph_backend ==
                    PrefillCudaGraphBackend.PIECEWISE):
                raise NotImplementedError(
                    "Piecewise CUDA graph is not supported for "
                    "encoder-decoder models. Disable "
                    "torch_compile_config.enable_piecewise_cuda_graph.")
            if (self.model_engine.cuda_graph_config is not None
                    and self.model_engine.spec_config is not None):
                raise NotImplementedError(
                    "Speculative decoding with CUDA graph is not supported "
                    "for encoder-decoder models.")

        self._multistep = None
        if model_hooks.multistep_decode_graph is not None:
            self._multistep = MultistepDecode.configure(
                self, model_hooks.multistep_decode_graph)

        # Synchronize all ranks before warmup. This prevents a PP
        # communication deadlock when ranks on the last PP stage are delayed
        # by heavy initialisation (e.g. guided-decoder / llguidance tokenizer
        # creation) while earlier PP stages already start warmup forward
        # passes that require matching pp_recv on the later stages.
        with _StartupTimer("pre_warmup_rank_barrier"):
            self.dist.barrier()

        # During warmup, we don't enable the profiler
        # Run warmup on the execution_stream for proper synchronization with
        # KVCacheTransferManager's onboard/offload operations.
        with self.warmup_scope():
            self.execution_stream.wait_stream(torch.cuda.current_stream())
            # The engine and its cuda-graph runner are shared with any earlier
            # executor instance built on the same engine (KV-cache estimation);
            # start warmup with no leftover attention-DP padding hint so warmup
            # takes today's gathers whatever the previous instance's gate was.
            self._reset_adp_packed_sync_for_warmup()
            with torch.cuda.stream(self.execution_stream), \
                    distributed_warmup_guard(self.dist, self.dist.mapping):
                self.model_engine.warmup(self.resource_manager)
                if self.draft_model_engine is not None:
                    self.draft_model_engine.warmup(self.resource_manager)
                self._initialize_remote_tail_adp()

            # Ensure the default stream waits for execution_stream to complete
            # before subsequent operations.
            torch.cuda.current_stream().wait_stream(self.execution_stream)
            if self._executor_events is not None:
                # The model's actions after warmup and graph capture, on every
                # rank (some are collective, so every rank reaches this point,
                # and a rank-local failure arms the rank-crash watchdog).
                with distributed_warmup_guard(self.dist, self.dist.mapping):
                    self._executor_events.after_warmup()
            self.encoder_launch_executor = (ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="encoder-launch") if
                                            self.is_encoder_decoder else None)
            self.pending_encoder_steps: List[PendingEncoderStep] = []
            if self.encoder_launch_executor is not None:
                # CUDA graph capture inherits per-thread CUDA library state. Capture
                # on the same single worker that owns every runtime encoder replay.
                self.encoder_stream.wait_stream(self.execution_stream)
                with distributed_warmup_guard(self.dist, self.dist.mapping):
                    self.encoder_launch_executor.submit(
                        self._warmup_encoder_cuda_graphs_enc_dec).result()

        self._arm_kv_transfer_order_stream()
        if self._late_compile_detect:
            from tensorrt_llm._torch.late_compile import mark_server_ready
            mark_server_ready()

        # Install only after warmup/capture so dummy encoder work is excluded.
        self._setup_encoder_perf_metrics()

        # The pages warmup retains (CUDA-graph padding dummies) are never free
        # to a request, so the completion reservation's arrival cap and its
        # max_seq_len clamp are taken from the pool warmup left.
        if hasattr(self.kv_cache_manager, 'remeasure_disagg_completion_cap'):
            self.kv_cache_manager.remeasure_disagg_completion_cap()

        # Snapshot some cumulative KV cache counters so that stats reported to
        # users exclude blocks reused and missed during warmup dummy requests.
        if hasattr(self.kv_cache_manager, 'snapshot_warmup_baseline'):
            self.kv_cache_manager.snapshot_warmup_baseline()
        # Likewise drop the warmup steps from the FMHA libraries' step counters.
        if self._fmha_step_stats_enabled:
            reset_fmha_step_stats(self.kv_cache_manager)

        self.is_shutdown = False
        # Set at the executor loops' normal-exit `break` sites, and ONLY
        # there. It answers exactly one question for _event_loop_wrapper:
        # "did event_loop() reach its own termination?" -- which decides
        # whether an escaping exception stranded this rank's peers.
        # is_shutdown cannot answer it: _handle_errors sets is_shutdown
        # rank-locally on a fatal error (e.g. a CUDA illegal address on this
        # rank alone) while peers are told nothing and the loop keeps running
        # collectives, so a crash after that point still strands them.
        self._event_loop_completed = False
        self._fatal_error: Optional[BaseException] = None
        self._kv_connector_failed = False
        self._kv_connector_has_pending = False
        self._kv_connector_deadlines: dict[int,
                                           _KvConnectorTransferDeadline] = {}
        self._error_budget = ErrorBudget()
        self.max_batch_size = max_batch_size
        self.adp_prefill_sync = install_adp_prefill_sync(self)
        self.adp_ctx_waiting_iters_count = 0
        self.adp_ctx_batching_wait_iters_count = 0
        self._init_batch_wait_stats()
        self.encoder_batch_wait_iters_count = 0

        def on_detected():
            # The graceful shutdown path can itself deadlock on collectives
            # while peer ranks stay blocked in NCCL holding their GPUs. Hard-kill
            # this rank and propagate the kill outward instead.
            # Guard the diagnostic log in try/finally so propagate_hard_kill()
            # always runs even if logging itself raises.
            try:
                logger.error(
                    f"Hang detected on rank {self.global_rank} in PyExecutor; "
                    "hard-killing and propagating to peer ranks.")
            finally:
                propagate_hard_kill()

        self.hang_detector = HangDetector(timeout=hang_detection_timeout,
                                          on_detected=on_detected)
        (self._hang_diagnostics, self._hang_diagnostic_forward_event
         ) = create_executor_hang_diagnostics(self.global_rank,
                                              self.hang_detector,
                                              torch.cuda.Event)

        self._gen_admission = GenAdmissionConfig.from_env()
        waiting_queue_max_wait_s = None
        if waiting_queue_policy == WaitingQueuePolicy.PRIORITY:
            waiting_queue_max_wait_s = (
                self.llm_args.scheduler_config.waiting_queue_max_wait_s)
        # The wait cap ages requests by rank 0's arrival stamps on rank 0's
        # clock, so that every rank pops the same order.
        self._waiting_queue_needs_clock = waiting_queue_max_wait_s is not None

        # request fetcher initialization
        self._set_global_steady_clock_offset()
        self.executor_request_queue = ExecutorRequestQueue(
            dist=self.dist,
            max_batch_size=max_batch_size,
            enable_iter_perf_stats=self.enable_iter_perf_stats,
            batch_wait_timeout_ms=self.batch_wait_timeout_ms,
            stamp_admission_times=self._gen_admission.enabled
            or self._waiting_queue_needs_clock,
        )
        if self._ctx_batch_wait_skip:
            self.executor_request_queue.skip_batch_wait_when = self._holds_context_work
        # When overlap scheduler is enabled then when starting to handle a new prompt,
        # _sample_async is called twice before the first call to update_requests:
        # - 1st time as a context request that operates on the 1st generated token
        # - 2nd time as a generation request that operates on the 2nd generated token.
        # and only after these two calls the sampler's update_request method is called.
        # So in a sampler that works by the expected flow of handling the logits in
        # _sample_async, every update_request doesn't handle the newest token, but one
        # before it. Since all these calls work on the same request object, then its
        # logits storage contains the logits of both the token update_requests should work
        # on, and also its next token. Thus, excluding the last generation logits from any
        # getter is required.
        self.should_exclude_last_generation_logits = (
            not self.disable_overlap_scheduler and self.dist.pp_size == 1)

        # Request processing state (managed by executor)
        self.canceled_req_ids: List[int] = []
        self.control_requests: List[RequestQueueItem] = []
        self.request_accumulated: List[RequestQueueItem] = []
        self.new_active_requests_queue_latency_ms = 0.0
        self._disable_mpi = mpi_disabled()
        self.request_broadcaster = self._create_request_broadcaster()
        # With attention DP, the per-iteration rank-state allgather can carry
        # rank 0's pending-request count, letting the busy-path fetch skip the
        # request-count probe broadcast (one host collective per iteration) or
        # the whole fetch when nothing is pending. Valid only when the TP
        # group spans the whole world: the probe otherwise also relays the
        # count to other PP stages / CP ranks that the allgather never
        # reaches. With a synchronized admission clock the probe also carries
        # rank 0's clock, so it must not be skipped.
        self._fetch_hint_enabled = (self.enable_attention_dp and
                                    self.dist.tp_size == self.dist.world_size
                                    and not self.request_broadcaster.sync_clock)

        # Waiting queue for requests that have been fetched but not yet scheduled
        waiting_queue = create_waiting_queue(
            waiting_queue_policy,
            gen_admission=self._gen_admission,
            max_wait_s=waiting_queue_max_wait_s)
        self.waiting_queue: WaitingQueue = waiting_queue
        self._first_token_timer = None
        if self.dist.rank == 0 and isinstance(waiting_queue,
                                              GenAdmissionWaitingQueue):
            self._first_token_timer = waiting_queue.enable_rank0()
        # GEN slot preemption (scheduler_config.gen_preemption).
        self._gen_preemption = create_gen_preemption(
            self, getattr(self, "_gen_preemption_settings", None))

        self.control_request_barrier = threading.Event()
        self.control_action_done = threading.Event()
        # Deadline for a drain=True control request that is only waiting on KV
        # transfers; None whenever no such wait is in progress.
        self._control_drain_transfer_deadline: Optional[float] = None
        self._active_control_id: Optional[str] = None
        self._sleep_wakeup_pending_aborts: Dict[str, str] = {}
        self._sleep_wakeup_pending_abort_lock = threading.Lock()

        # Resource governor queue (IpcQueue in multi-process mode,
        # IntraProcessQueue in single-process mode) for receiving cache-
        # management requests (e.g. truncation) from ResourceGovernor.
        # The decode loop only enters the collective path when the flag is
        # enabled, so both the queue and the flag must be set before
        # start_worker() to keep the MPI collective order identical on all
        # ranks from iteration 0.
        self._resource_governor_queue = resource_governor_queue
        self._resource_governor_enabled = resource_governor_queue is not None

        self.stats_lock = threading.Lock()
        self.stats = []
        self._gpu_mem_usage_sampler = _GpuMemUsageSampler()
        self._pending_rank_observations: Dict[int, dict] = {}
        self._latest_kv_iter_stats = None
        self._last_kv_iter_stats_fetch_iter = None
        self._kv_iter_stats_interval = getattr(
            getattr(self.llm_args, 'kv_cache_config', None),
            'iteration_stats_interval', 1)
        if (self.enable_iter_perf_stats and self._kv_iter_stats_interval > 1
                and self._kv_iter_stats_interval % self.iter_perf_stats_interval
                != 0):
            # KV iteration deltas are only fetched for sampled records, so the
            # effective KV interval becomes lcm(kv interval, perf interval).
            logger.warning(
                "kv_cache_config.iteration_stats_interval "
                f"({self._kv_iter_stats_interval}) is not a multiple of "
                f"iter_perf_stats_interval ({self.iter_perf_stats_interval}); "
                "KV cache iteration stats are reported every "
                f"{math.lcm(self._kv_iter_stats_interval, self.iter_perf_stats_interval)} "
                "iterations.")
        self._conversation_activity = (
            ConversationActivityTracker() if self.enable_iter_perf_stats and
            (self.enable_attention_dp or self.dist.rank == 0) else None)
        self._next_adp_activity_refresh = math.inf
        self._conversation_activity_refresh = math.inf
        self._conversation_activity_capture_time = float("-inf")
        self._conversation_activity_cached: Optional[
            ConversationActivityStats] = None
        self._last_rank_observations: Dict[int, tuple[Optional[tuple[
            int, int, int]], Optional[ConversationActivityStats]]] = {}
        self._adp_iter_stats = ADPIterStatsBuffer(
            activity_snapshot=self._snapshot_conversation_activity
            if self._conversation_activity is not None else None,
            transfer_outcomes_snapshot=self._snapshot_transfer_outcomes)
        # Per-loop CPU wall and GPU forward time captured by the profile_step
        # closure (see _profiler). Populated whenever enable_iter_perf_stats or
        # print_iter_log is on so the /metrics serializer can read them
        # without depending on the log line. host_step_time describes the loop
        # body that just finished; prev_device_step_time is the GPU forward
        # time read via the ping-pong CUDA event pair (lags host by one loop
        # under steady state — see ping-pong comment in _profiler).
        self._latest_host_step_time_ms: Optional[float] = None
        self._latest_prev_device_step_time_ms: Optional[float] = None
        self._emit_initial_stats()
        self.gather_all_responses = False

        if kv_cache_transceiver is not None:
            self.hang_detector.register_status_provider(
                kv_cache_transceiver.get_status_dump)
        cache_transceiver_config = getattr(self.llm_args,
                                           "cache_transceiver_config", None)
        max_tokens_in_buffer = getattr(cache_transceiver_config,
                                       "max_tokens_in_buffer", None)
        tokens_per_block = getattr(self.kv_cache_manager, "tokens_per_block",
                                   None)
        self._disagg_transfer_admission_controller = DisaggTransferAdmissionController(
            max_tokens_in_buffer, tokens_per_block, transfer_budget_is_explicit)
        transfer_window_enabled = (
            self._disagg_transfer_admission_controller.enabled())
        transfer_window_bypassed = (transfer_window_enabled
                                    and not transfer_budget_is_explicit
                                    and transfer_window_bypass_eligible(
                                        self.kv_cache_transceiver, self.dist,
                                        self._is_kv_manager_v2))
        if self.global_rank == 0 and transfer_window_bypassed:
            logger.warning_once(
                f"[PyExecutor] Bypassing the executor transfer window "
                f"of the default max_tokens_in_buffer={max_tokens_in_buffer} "
                "for asynchronous Python generation with KV cache manager "
                "V2 and pp_size=1; "
                "scheduler KV cache capacity admission remains active. "
                "Set cache_transceiver_config.max_tokens_in_buffer to apply "
                "a transfer window.",
                key="disagg_transfer_window_bypass")
        if (self.kv_cache_transceiver is not None and transfer_window_enabled
                and not transfer_window_bypassed
                and not is_gen_only_no_context_benchmark()):
            # The scheduler skips the KV allocation of generation-init requests
            # the window would defer (DisaggTransferCoordinator.admit).
            self.scheduler.set_disagg_transfer_admission_controller(
                self._disagg_transfer_admission_controller)
        self.is_benchmark_disagg = (self.benchmark_req_queues_size > 0
                                    and self.kv_cache_transceiver is not None)
        if model_hooks.disagg_gen_overlap_prefetch is not None:
            self._configure_overlap_prefetch(
                model_hooks.disagg_gen_overlap_prefetch)
        # True while the benchmark disagg fill phase is in progress (waiting
        # for all benchmark requests to complete KV transfer before the first
        # forward pass).  Cleared by _check_benchmark_disagg_gate when the
        # can_forward gate opens.  Used by _should_skip_dummy_for_benchmark_disagg
        # to prevent permanent dummy insertion during fill; once False, the
        # normal dummy add-forward-terminate lifecycle handles taper-down.
        # Only relevant in benchmark disagg mode; False otherwise.
        self._benchmark_fill_phase_active = self.is_benchmark_disagg
        self._benchmark_transfer_progress_global = False
        # Generation transfers already credited as fill progress, so a request
        # that stays in TRANS_COMPLETE across gate checks resets the fill
        # watchdog only once.
        self._benchmark_completed_gen_transfer_ids: set[int] = set()
        # Completed receives whose first token finished the request; they
        # leave active_requests before the fill gate can see them.
        self._benchmark_first_token_finished_ids: set[int] = set()
        # Slow-start admission cap for benchmark disagg fill (see
        # _pop_from_waiting_queue).  0 = uninitialised; first throttled iter
        # seeds it to tp_size and each subsequent iter doubles it.
        self._fill_admit_cap: int = 0
        # Optional GPU keepalive for the fill gate (TRTLLM_GPU_KEEPALIVE=1).
        # Allocates nothing here; its device side is set up at its first tick.
        self._gpu_keepalive = GpuKeepalive.create_from_env(self.device_id)

        # Initialize disagg PP termination handler if needed
        self._disagg_pp_termination_handler = None
        if self.dist.pp_size > 1 and self.enable_kv_cache_reuse and self.kv_cache_transceiver:
            self._disagg_pp_termination_handler = DisaggPPTerminationHandler(
                self.dist, self._on_disagg_pp_termination)

        if self.dist.pp_size > 1:
            self.event_loop = self._executor_loop_pp
        else:
            self.event_loop = self._executor_loop if self.disable_overlap_scheduler else self._executor_loop_overlap
        self._configure_disagg_overlap_switches()
        if is_trace_enabled("TLLM_TRACE_EXECUTOR_LOOP"):
            self.event_loop = trace_func(self.event_loop)

        if self.drafter is not None:
            if self.event_loop.__name__ == self._executor_loop_pp.__name__:
                raise NotImplementedError(
                    "Drafting is not supported for selected executor loop. "
                    "Please disable disagg/pipeline parallelism scheduler.")
        self.garbage_collection_gen0_threshold = garbage_collection_gen0_threshold
        self.max_seq_len = max_seq_len

        self.worker_started = False
        self.worker_lock = threading.Lock()
        self._broadcast_mpi_comm = None
        # Idle-time MPI progress pump for the sample-state relay thread, built
        # by start_worker(); see pp_utils.make_mpi_progress_pump. The stop
        # Event retires the pump and the quiesced Event acknowledges that the
        # relay thread will issue no further MPI call.
        self._pp_mpi_progress: Optional[MpiProgressPump] = None
        self._pp_mpi_progress_stop = threading.Event()
        self._pp_mpi_progress_quiesced = threading.Event()
        self._mpi_progress_thread: Optional["MpiProgressThread"] = None
        # The callable registered with atexit for that thread, kept so that
        # shutdown can unregister it.
        self._mpi_progress_thread_exit_hook: Optional[Callable[[], None]] = None
        # Secondary MPI communicator and listener thread for multi-rank
        # sleep/wakeup control messages.  Both are None until start_worker()
        # calls Dup() (a collective) on the main thread.
        self._sleep_wakeup_comm = None
        self._sleep_wakeup_listener_thread: Optional[threading.Thread] = None
        # Gathers GPU memory reports from every rank for rank 0; set up in
        # start_worker() in the monitor's full mode when ranks span MPI.
        self._rank_reporter: Optional[RankReporter] = None
        # Whether shutdown stopped the rank reporter, so that a late report
        # request says the ranks are shutting down.
        self._memory_monitor_released = False
        # This executor's registration with the memory monitor, released at
        # shutdown: its OOM reporting, startup record and providers. Set by
        # the executor's creator.
        self._memory_monitor_token: Optional[
            monitor_providers.ExecutorToken] = None
        # Runtime OOM KV-cache borrower, attached by the creator after
        # startup/warmup when KVCacheManagerV2 is eligible for live borrowing.
        self._oom_kv_borrower: Optional[OomKvCacheBorrower] = None
        # Last KVCacheManagerV2.pool_generation reflected in _kv_cache_capacity.
        self._last_kv_pool_generation: Optional[int] = None
        # Serialize the group protocol independently of the local scheduler
        # boundary, which a checkpoint can retain across multiple RPC calls.
        self._sleep_wakeup_lock = threading.Lock()
        self._forward_hot_reload = None
        self._control_handlers: dict[str, Callable[[Optional[str]], None]] = {}
        self._control_action_lock = threading.Lock()
        self.checkpoint: Optional["NativeCheckpoint"] = None

        # enable_packed_sync: pack the per-iteration attention-DP votes of
        # the disaggregated loops into two fixed-width int64 tensor
        # all-gathers (loop head: disagg error vote + RankState + KV-timeout
        # vote; post-schedule: can_queue + the cuda-graph runner's padding
        # vector). Config-derived, so identical on every rank; see
        # _resolve_packed_sync_enabled.
        self._packed_sync_enabled = self._resolve_packed_sync_enabled()
        self._stage_timing = os.environ.get("TLLM_EXECUTOR_STAGE_TIMING",
                                            "0") == "1"
        self._stage_acc: Dict[str, float] = {}
        self._stage_n = 0
        self._stage_busy = 0
        # Stashes produced by the packed exchanges and consumed by the legacy
        # collective sites (use if present, else gather); cleared at the end
        # of every loop pass and in _executor_loop_cleanup.
        self._prefetched_rank_states = None
        self._packed_can_queue: Optional[Tuple[bool, bool]] = None

        self._maybe_init_kv_connector_manager()

        self._validate_moe_a2a_checkpoint_support()
        self._init_postlaunch_admit()

    def _create_adp_router(
        self,
        model_engine: ModelEngine,
        kv_connector_manager: Optional[KvCacheConnectorManager] = None
    ) -> ADPRouter:
        """Build the attention-DP router from executor and model-engine state.

        Args:
            model_engine: The engine whose runtime hooks and padded decode
                CUDA graph batch sizes configure the router.
            kv_connector_manager: The KV cache connector manager being bound,
                or None. `ADPRouter.create` builds WorkAwareADPRouter only for
                a connector that shares prefixes across the ranks.

        Returns:
            The attention-DP router.
        """
        router_hooks = runtime_hooks_of(model_engine.model)
        router_hook_kwargs = {}
        if router_hooks.prefer_cached_prefix:
            router_hook_kwargs["prefer_cached_prefix"] = True
        if router_hooks.kv_balanced_admission_planner is not None:
            router_hook_kwargs[
                "kv_balanced_admission_planner"] = router_hooks.kv_balanced_admission_planner
        adp_cfg = self.llm_args.attention_dp_config
        conv_router_cls = router_hooks.conversation_adp_router_cls
        if (conv_router_cls is not None and adp_cfg is not None
                and adp_cfg.kv_cache_routing_conversation_affinity):
            from .scheduler.adp_router import ConversationAwareADPRouter
            if not (isinstance(conv_router_cls, type) and issubclass(
                    conv_router_cls, ConversationAwareADPRouter)):
                raise TypeError(
                    "RuntimeHooks.conversation_adp_router_cls must be a "
                    f"ConversationAwareADPRouter subclass, got {conv_router_cls!r}"
                )
            if adp_cfg.kv_cache_routing_cached_token_weight:
                logger.warning_once(
                    "kv_cache_routing_cached_token_weight applies only to the generic "
                    f"conversation router. This model uses {conv_router_cls.__name__}.",
                    key="attention_dp_config.custom_router_cached_token_weight")
            from_config = getattr(conv_router_cls, "from_config", None)
            if not callable(from_config):
                raise TypeError(
                    "RuntimeHooks.conversation_adp_router_cls must define a "
                    f"from_config classmethod, got {conv_router_cls!r}")
            if adp_cfg.enable_cuda_graph_bucket_routing:
                logger.warning_once(
                    "attention_dp_config.enable_cuda_graph_bucket_routing is True "
                    "but inactive because kv_cache_routing_conversation_affinity "
                    f"takes precedence (using {conv_router_cls.__name__}).",
                    key="adp_router.bucket_routing.conversation_affinity")
            return from_config(
                dist=self.dist,
                has_seq_slot_headroom=model_engine.enable_overlap_headroom,
                kv_cache_manager=self.kv_cache_manager,
                attention_dp_config=adp_cfg,
            )
        return ADPRouter.create(
            dist=self.dist,
            has_seq_slot_headroom=model_engine.enable_overlap_headroom,
            kv_cache_manager=self.kv_cache_manager,
            attention_dp_config=adp_cfg,
            async_transfer_manager=self.async_transfer_manager,
            cuda_graph_batch_sizes=_resolve_adp_cuda_graph_batch_sizes(
                model_engine),
            **router_hook_kwargs,
            kv_connector_manager=kv_connector_manager,
        )

    def rebind_resources(self, resources: PyExecutorResources) -> None:
        """Bind fresh resources after release_resources(), without starting workers.

        Call collectively on the startup thread. The previous phase must have
        exited cleanly; failed and finally closed executors cannot be reused.
        Warmup captures graphs against the new resource addresses.
        """
        if self._closed or not self._resources_released:
            raise RuntimeError(
                "Executor resources must be released before rebinding")
        if self._event_loop_error is not None or self._fatal_error is not None:
            raise RuntimeError(
                "Cannot rebind an executor after an execution failure")
        self._resources_released = False
        self._perf_metrics.reset()
        try:
            # The step counter restarts at 0, and so does the placement schedule.
            moe_warmup_placement_restart()
            self._initialize_execution(resources)
        except BaseException:
            self.shutdown()
            raise

    def _setup_encoder_perf_metrics(self) -> None:
        """Install optional encoder timing on the module that owns encoder methods.

        Rank 0 also picks the multimodal encoder cache it reports.
        """
        # torch.compile delegates encoder methods with self bound to _orig_mod.
        model = getattr(self.model_engine.model, "_orig_mod",
                        self.model_engine.model)
        # Reported only while cross-request reuse is on: without it the same
        # cache object just stages the encoder outputs of live requests.
        self._mm_encoder_reuse_cache = None
        if (self.enable_iter_perf_stats and self.dist.rank == 0
                and isinstance(model, MultimodalModelMixin)):
            model._encoder_forward_context = self.perf_manager.record_encoder_forward
            if model.encoder_cache_active:
                self._mm_encoder_reuse_cache = model._multimodal_encoder_cache

    @property
    def metrics(self) -> dict[str, float | dict[str, float]]:
        """Return executor construction and model-engine startup metrics."""
        return self._metrics

    @property
    def _kv_connector_moves_kv(self) -> bool:
        """Whether an attached connector has any per-request work to do.

        A capacity-only connector transfers nothing, so both its hooks and the
        executor work surrounding them are no-ops.
        """
        connector = getattr(self, "kv_connector_manager", None)
        return connector is not None and not connector.capacity_only

    @property
    def _can_finish_disagg_on_first_token(self) -> bool:
        return (self.kv_cache_transceiver is not None
                and not self._kv_connector_moves_kv)

    @staticmethod
    def _validate_dwdp_managers(dwdp_manager: Optional[DwdpManager],
                                dense_dwdp_manager: Optional[DenseDwdpManager],
                                disable_overlap_scheduler: bool) -> None:
        """Reject DWDP managers this executor cannot drive.

        Expert DWDP (``dwdp_manager``) runs only with the overlap scheduler
        off. A standalone dense DWDP manager runs with either loop: the
        non-overlap loop primes it before each forward, and in the overlap loop
        the model's forward entry (H0) primes it. With expert DWDP,
        ``DwdpManager`` drives dense DWDP itself, so only one of the two
        managers may be given.

        Raises:
            ValueError: ``dwdp_manager`` with the overlap scheduler on, or both
                managers given.
        """
        if dwdp_manager is not None and not disable_overlap_scheduler:
            raise ValueError(
                "DWDP requires disable_overlap_scheduler=True. "
                "Overlap scheduler is not yet supported with DWDP.")
        if dwdp_manager is not None and dense_dwdp_manager is not None:
            raise ValueError(
                "pass dense_dwdp_manager only without DWDP: with dwdp_manager, "
                "DwdpManager drives dense DWDP")

    @property
    def _kv_connector_reports_failed_loads(self) -> bool:
        """Whether the connector hands failed prefix loads back for a restart."""
        connector = getattr(self, "kv_connector_manager", None)
        return connector is not None and connector.reports_failed_loads

    def _create_request_broadcaster(self) -> RequestBroadcaster:
        """Select the prompt transport when binding the executor resources."""
        model_hooks = runtime_hooks_of(self.model_engine.model)
        if model_hooks.request_broadcaster_cls is not None:
            broadcaster_cls = model_hooks.request_broadcaster_cls
            if not (isinstance(broadcaster_cls, type)
                    and issubclass(broadcaster_cls, RequestBroadcaster)):
                raise TypeError(
                    "RuntimeHooks.request_broadcaster_cls must be a "
                    f"RequestBroadcaster subclass, got {broadcaster_cls!r}")
        else:
            broadcaster_cls = RequestBroadcaster
        sync_clock = (self._gen_admission.needs_clock
                      or self._waiting_queue_needs_clock)
        threshold = self._gen_skip_prompt_min_bytes()
        if threshold is not None:
            return broadcaster_cls(self.dist,
                                   self.hang_detector,
                                   sync_clock=sync_clock,
                                   gen_skip_min_bytes=threshold)
        if model_hooks.prompts_to_owners:
            return broadcaster_cls(
                self.dist,
                self.hang_detector,
                sync_clock=sync_clock,
                prompts_to_owners=(self.enable_attention_dp
                                   and not self._disable_mpi
                                   and self.dist.tp_size > 1
                                   and self.dist.world_size == self.dist.tp_size
                                   and not self.adp_router.reads_prompt_tokens))
        return broadcaster_cls(self.dist,
                               self.hang_detector,
                               sync_clock=sync_clock)

    def _gen_skip_prompt_min_bytes(self) -> Optional[int]:
        """Return the Helix prompt threshold, or None if any consumer needs prompt IDs."""
        switch = "TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS"
        setting = os.environ.get(switch, "0")
        if setting == "0":
            return None
        if setting != "1":
            raise ValueError(f"{switch} must be 0 or 1, got {setting!r}")
        name = "TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES"
        raw = os.environ.get(name, "4096")
        try:
            threshold = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a non-negative integer, got {raw!r}") from exc
        if threshold < 0:
            raise ValueError(
                f"{name} must be a non-negative integer, got {raw!r}")

        reasons = generation_prompt_readers(self.llm_args,
                                            allow_context_parallelism=True)
        if (self.kv_cache_transceiver is None
                or not self.dist.mapping.has_cp_helix()):
            reasons.append("requires disaggregated Helix generation")
        if self.track_unique_tokens:
            reasons.append("a cache manager or transceiver reads token IDs")
        if self.enable_kv_cache_events:
            reasons.append("KV cache events")
        if self.kv_cache_manager.enable_block_reuse:
            reasons.append("KV cache block reuse")
        if self.kv_connector_manager is not None or getattr(
                self.kv_cache_manager, "kv_connector_manager",
                None) is not None:
            reasons.append("a KV cache connector")
        if (self.draft_kv_cache_manager is not None
                and self.draft_kv_cache_manager.enable_block_reuse):
            reasons.append("draft KV cache block reuse")
        if self.llm_args.watermark_config is not None:
            reasons.append("watermarking")
        if self.adp_router.reads_prompt_tokens:
            reasons.append("the router reads prompt IDs")
        model = self.model_engine.model
        if getattr(getattr(model, "model", None), "disagg_remote_tail_replay",
                   False):
            reasons.append("remote tail replay")
        if not runtime_hooks_of(model).supports_disagg_gen_skip_prompt_tokens:
            reasons.append("the target did not opt in")
        if self.drafter is not None:
            hooks = runtime_hooks_of(self.drafter)
            if not hooks.supports_disagg_gen_skip_prompt_tokens:
                reasons.append("the drafter did not opt in")
        if self.draft_model_engine is not None:
            hooks = runtime_hooks_of(self.draft_model_engine.model)
            if not hooks.supports_disagg_gen_skip_prompt_tokens:
                reasons.append("the draft model did not opt in")
        if reasons:
            if self.global_rank == 0:
                message = f"{switch}=1 has no effect: " + ", ".join(
                    dict.fromkeys(reasons))
                logger.warning_once(message, key=message)
            return None
        if self.global_rank == 0:
            logger.info_once(
                f"{switch}=1 skips eligible prompt IDs at {threshold} bytes or more",
                key=(switch, threshold))
        return threshold

    def _maybe_init_kv_connector_manager(self) -> None:
        if self.kv_connector_manager is not None:
            # A connector that moves no KV cannot contend with the transceiver
            # for it, which is the normal arrangement on a generation server.
            capacity_only = self.kv_connector_manager.capacity_only
            if self.kv_cache_transceiver is not None and not capacity_only:
                logger.warning(
                    "Both KV Cache Connector and KV Cache Transceiver are enabled. Are you sure you want to do this?"
                )

            if self.dist.pp_size > 1 or self.dist.cp_size > 1:
                raise NotImplementedError(
                    "KV Cache Connector is not supported with pipeline or "
                    "context parallelism: the connector worker is registered "
                    "with the local rank's primary pool only, with no "
                    "coordination across ranks.")

            if self.max_beam_width > 1:
                raise NotImplementedError(
                    "KV Cache Connector is not supported with beam search "
                    "(max_beam_width > 1). The connector's per-request block "
                    "list has no notion of beams, so non-leading beams would "
                    "save and restore the wrong KV state.")

            if self.enable_attention_dp != self.kv_connector_manager.enable_attention_dp:
                raise ValueError(
                    "KV connector and executor attention-DP modes must agree.")

            is_kv_cache_manager_v2 = isinstance(self.kv_cache_manager,
                                                KVCacheManagerV2)
            speculative_prefill_only = self.kv_connector_manager.speculative_prefill_only

            if speculative_prefill_only and not capacity_only and not is_kv_cache_manager_v2:
                raise NotImplementedError(
                    "KV connector speculative-prefill-only mode requires "
                    "KVCacheManagerV2; disable the incompatible SleepConfig "
                    "that selects V1.")

            if self.enable_attention_dp and not is_kv_cache_manager_v2:
                raise NotImplementedError(
                    "KV connector attention data parallelism requires KVCacheManagerV2. "
                    "Set kv_cache_config.use_kv_cache_manager_v2=True.")

            spec_config = self.model_engine.spec_config
            context_only_dspark = (getattr(self.kv_connector_manager,
                                           "context_only", False) is True
                                   and spec_config is not None
                                   and spec_config.spec_dec_mode.is_dspark())
            if (self._kv_connector_reports_failed_loads
                    and not is_kv_cache_manager_v2):
                raise NotImplementedError(
                    "A KV connector that reports failed prefix loads requires "
                    "KVCacheManagerV2, which restarts the affected requests. "
                    "Set kv_cache_config.use_kv_cache_manager_v2=True.")

            if (is_kv_cache_manager_v2 and self.max_draft_len > 0
                    and not capacity_only and not speculative_prefill_only
                    and not context_only_dspark):
                raise NotImplementedError(
                    "KV Cache Connector is not supported with speculative "
                    "decoding. Rejected draft tokens "
                    "shrink a request's page list, and the freed slot goes to "
                    "whichever request allocates next. The connector is only "
                    "told about pages appended since the last report, so it "
                    "would keep addressing a slot another request now owns. "
                    "One-model MTP or EAGLE3 is supported on a disaggregated "
                    "context server when the connector scheduler and worker "
                    "both declare supports_speculative_prefill=True, and DSpark "
                    "on a server with kv_connector_config.context_only=True. "
                    "Otherwise "
                    "disable speculative decoding to run a connector.")

            scheduler_config = getattr(self.llm_args, 'scheduler_config', None)
            capacity_scheduler_policy = getattr(scheduler_config,
                                                'capacity_scheduler_policy',
                                                None)
            if (not is_kv_cache_manager_v2
                    and capacity_scheduler_policy is not None
                    and capacity_scheduler_policy
                    != CapacitySchedulerPolicy.GUARANTEED_NO_EVICT):
                raise NotImplementedError(
                    "KV Cache Connector in this configuration is only "
                    "supported with the GUARANTEED_NO_EVICT capacity "
                    "scheduler policy. A policy that destroys and replays a "
                    "live request leaves the connector's per-request block "
                    "delta measured against pages that were freed with it. "
                    "Set kv_cache_config.use_kv_cache_manager_v2=True, which "
                    "drops the delta when an allocation dies.")

            kv_cache_config = getattr(self.llm_args, 'kv_cache_config', None)
            if not is_kv_cache_manager_v2 and not capacity_only and (
                    kv_cache_config is not None
                    and kv_cache_config.host_cache_size):
                raise NotImplementedError(
                    "KV Cache Connector is not supported with KV cache host "
                    "offloading (KvCacheConfig.host_cache_size). The connector "
                    "worker is only registered with the primary (GPU) pool and "
                    "cannot read or write blocks that have been evicted to the "
                    "secondary (host) pool, and the connector's load/save "
                    "streams are not synchronized with the internal "
                    "onboard/offload streams.")

            # VSWA allocates one pool per window size, which a single-tensor
            # registration cannot describe. `register_kv_cache_layout` can, so
            # the rejection only applies to the flat-tensor path.
            if not is_kv_cache_manager_v2 and getattr(self.kv_cache_manager,
                                                      'is_vswa', False):
                raise NotImplementedError(
                    "KV Cache Connector is not supported with variable "
                    "sliding-window attention (per-layer max_attention_window "
                    "with more than one distinct window size). The connector "
                    "is registered with a single primary pool, but VSWA "
                    "models allocate one pool per window size.")

            # A V2 cache says in its layout which layers keep recurrent state.
            # V1 has no layout to ask, so its recurrent managers are named.
            if is_kv_cache_manager_v2:
                keeps_recurrent_state = has_state_layers(self.kv_cache_manager)
            else:
                keeps_recurrent_state = isinstance(self.kv_cache_manager,
                                                   BaseMambaCacheManager)
            if keeps_recurrent_state:
                raise NotImplementedError(
                    "KV Cache Connector is not supported with Mamba / hybrid "
                    "linear-attention models. Mamba layers carry SSM state "
                    "rather than per-token KV blocks, so the connector's "
                    "per-layer load/save hooks have nothing meaningful to "
                    "transfer for those layers.")

            # Backstop: the creator keeps one-model draft layers in the target
            # pool on a disaggregated server.
            if (speculative_prefill_only and getattr(
                    self, "draft_kv_cache_manager", None) is not None):
                raise NotImplementedError(
                    "KV Cache Connector with one-model speculative prefill "
                    "requires the draft layers to share the target KV cache. "
                    "A separate draft KV cache is not registered with the "
                    "connector, so a restored prefix would carry stale draft "
                    "KV.")

            self.kv_connector_manager.configure_prefix_reservations(
                is_kv_cache_manager_v2
                and (scheduler_config is None
                     or scheduler_config.enable_prefix_aware_scheduling))
            # After the reservation decision, which excludes admission queries.
            self._check_admission_query_config()

            if is_kv_cache_manager_v2:
                # A registered region is only a valid address while its page is
                # pinned to GPU. V2 migrates pages between cache tiers, and it
                # provisions a host tier by default, so reject any non-GPU tier
                # until the connector participates in migration. Read the
                # resolved tier list rather than KvCacheConfig.host_cache_size,
                # whose default of None is falsy but still yields a host tier.
                # A capacity-only connector has nothing for either rejection
                # to protect, and one that accepts tiers below GPU keeps them.
                accepts_lower_tiers = getattr(self.kv_connector_manager,
                                              "accepts_cache_tiers_below_gpu",
                                              False) is True
                if not capacity_only:
                    if not accepts_lower_tiers:
                        self._reject_non_gpu_cache_tiers(self.kv_cache_manager)
                    self._reject_connector_prefix_without_block_reuse(
                        self.kv_cache_manager)
                if accepts_lower_tiers:
                    self.kv_connector_manager.worker.bind_kv_cache_manager(
                        self.kv_cache_manager)
                layout = build_kv_cache_layout_v2(self.kv_cache_manager)
                self.kv_connector_manager.reject_flat_only_scheduler(
                    len(layout.groups))
                window = (layout.groups[0].window_size
                          if len(layout.groups) == 1 else None)
                self.kv_connector_manager.warn_flat_scheduler_under_swa(window)
                try:
                    self.kv_connector_manager.worker.register_kv_cache_layout(
                        layout)
                except KvCacheConnectorShutdownIncomplete:
                    # The connector still holds memory the KV cache manager
                    # owns, and this executor will never be shut down.
                    self._kv_connector_failed = True
                    _failed_kv_connector_executors[id(self)] = self
                    logger.error(
                        "KV connector start-up failed and left memory "
                        "registered; retaining DMA resources until process "
                        "exit. Process restart is required.")
                    raise
            else:
                kv_tensor = self.kv_cache_manager.get_unique_primary_pool()
                self.kv_connector_manager.worker.register_kv_caches(kv_tensor)

            # For each of our layers, we need to register the pre/post hooks.
            # These are used for methods like `wait_for_layer_load` and `save_kv_layer`.
            # A capacity-only connector has no per-layer work, so it is spared
            # a hook on every layer of every forward pass.
            if not capacity_only:
                load_layers = []
                for _name, module in self.model_engine.model.named_modules():
                    if isinstance(module, DecoderLayer):
                        module.register_forward_pre_hook(
                            self.kv_connector_manager.layer_pre_hook)
                        module.register_forward_hook(
                            self.kv_connector_manager.layer_post_hook)
                        load_layers.append(module.layer_idx)
                self.kv_connector_manager.register_load_layers(load_layers)

            self.kv_connector_manager.wait_for_initialization()

    def _attach_cancel_ctx_phase_params(self, request: LlmRequest) -> None:
        """Give a cancelled context-only request the params its response reads.

        `LlmRequest::createResult` reads `ContextPhaseParams` for a
        context-only request in a context transmission or complete state.
        Those params are set when the request's KV transfer is set up, so a
        request cancelled mid-prefill, which a connector save moves into a
        transmission state, has none. Placeholder params carry no transfer
        state; the response they produce is a CANCELLED one.
        """
        if (getattr(request, "is_context_only_request", False) is not True
                or request.context_phase_params is not None
                or not (request.is_disagg_context_transmission_state
                        or request.is_disagg_context_complete_state)):
            return
        mapping = getattr(self.dist, "mapping", None)
        ctx_dp_rank = (mapping.tp_rank if mapping is not None
                       and mapping.enable_attention_dp else 0)
        request.context_phase_params = ContextPhaseParams(
            first_gen_tokens=[],
            req_id=request.py_request_id,
            opaque_state=None,
            draft_tokens=None,
            ctx_dp_rank=ctx_dp_rank,
            disagg_info_endpoint="",
        )

    @staticmethod
    def _reject_connector_prefix_without_block_reuse(kv_cache_manager) -> None:
        """Reject a connector on KVCacheManagerV2 with block reuse disabled.

        V2 honours a connector-served prefix whatever ``enable_block_reuse``
        says -- the flag governs the local radix tree, and the connector is a
        separate source. With reuse off it honours the offer and the restored
        KV is wrong: prefill is skipped for the served range and generation
        drifts within a few tokens. Measured on the reference connector with a
        plain full-attention model, so it is neither VSWA- nor
        connector-specific.

        Read off the manager rather than ``KvCacheConfig.enable_block_reuse``,
        which ``create_py_executor`` coerces to False for several unrelated
        reasons (SM version, KV cache quantization algorithm, hybrid linear
        models). A user who never touched the flag can still land here, and a
        config-level check would not see it.

        V1 is deliberately not guarded. It never honours the offer in this
        configuration -- it asks the connector, then schedules the whole prompt
        anyway -- so it miscomputes nothing. That it silently discards the
        connector's work, and reports a negative ``computed_position`` while
        doing so, is a separate defect tracked in the backlog.
        """
        if getattr(kv_cache_manager, "enable_block_reuse", True):
            return
        raise NotImplementedError(
            "KV Cache Connector is not supported with KV cache block reuse "
            "disabled. The connector's prefix is honoured "
            "regardless of that setting, and restores incorrect KV without it, "
            "so the request would silently produce wrong output. Set "
            "kv_cache_config.enable_block_reuse=True. Note that block reuse is "
            "also disabled automatically for some quantization and model "
            "combinations, so this can trigger without the flag being set "
            "explicitly.")

    @staticmethod
    def _reject_non_gpu_cache_tiers(kv_cache_manager) -> None:
        """Reject cache tiers below GPU while a connector runs.

        A registered region is only a valid device address while its page is
        pinned to GPU, and eviction to another tier reassigns that page's slot.
        The resolved tier list is read from the manager rather than from
        ``KvCacheConfig.host_cache_size``, whose default of ``None`` is falsy
        but still yields a host tier.
        """
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

        cache_tiers = kv_cache_manager.impl.init_config.cache_tiers
        extra = [tier for tier in cache_tiers if tier.tier != CacheTier.GPU_MEM]
        if extra:
            names = ", ".join(str(tier.tier) for tier in extra)
            raise NotImplementedError(
                "KV Cache Connector is not supported with "
                f"cache tiers below GPU (found: {names}). Pages evicted to "
                "another tier have their GPU slot reassigned, which would "
                "invalidate the addresses registered with the connector. Set "
                "KvCacheConfig.host_cache_size=0 and "
                "KvCacheConfig.disk_cache_size=0, and leave "
                "remote_cache_config.level unset, to run GPU-only.")

    def _release_transfer(self, request: LlmRequest) -> None:
        """Release one transfer claim held by the KV connector or transceiver.

        With a transceiver the coordinator owns the release (response
        staging, shared refcount with the connector). Without one only the
        connector holds claims, so the request terminates as soon as its last
        save completes.
        """
        if self.kv_cache_transceiver is not None:
            self.disagg.release_transfer(request)
            return
        if self.async_transfer_manager.end_transfer(request):
            if request.py_request_terminated:
                self._retire_request_id_if_unowned(request)
            else:
                self._terminate_request(request)

    def _flush_pending_transfer_responses(self, merge: bool = False):
        """Enqueue responses buffered by rank-divergent executor paths.

        Must be called at a point where ALL DP ranks execute in lockstep so
        that the tp_gather inside _enqueue_responses does not deadlock. With
        ``merge`` under multi-rank attention DP, every rank defers the buffers
        to its next _enqueue_responses call instead of gathering here.
        """
        if (merge and not self.gather_all_responses
                and self._merge_pending_transfer_responses()):
            return
        responses = self._pending_transfer_responses
        self._pending_transfer_responses = []
        requests_to_terminate = self._pending_response_terminations
        self._pending_response_terminations = []
        if responses or self.enable_attention_dp:
            # Even when this rank has no responses we must participate in the
            # collective when ADP is enabled so that the other rank's gather
            # can complete.
            self._publish_responses_and_terminate(responses,
                                                  requests_to_terminate)
        else:
            self._terminate_requests(requests_to_terminate)

    def _publish_responses_and_terminate(
            self, responses: list[tuple[int, LlmResponse]],
            requests: Iterable[LlmRequest]) -> None:
        """Publish at the caller's collective boundary before removing routing."""
        self._enqueue_responses(responses)
        self._terminate_requests(requests)

    def _merge_pending_transfer_responses(self) -> bool:
        """Defer the buffered responses to the next _enqueue_responses call.

        Only under multi-rank attention DP, where that call's gather publishes
        them; returns whether it deferred. Issues no collective, so any rank
        may call it.
        """
        if not (self.enable_attention_dp and self.dist.world_size != 1):
            return False
        responses = self._pending_transfer_responses
        self._pending_transfer_responses = []
        requests_to_terminate = self._pending_response_terminations
        self._pending_response_terminations = []
        if self._merged_transfer_flush is None:
            self._merged_transfer_flush = (responses, requests_to_terminate)
        else:
            self._merged_transfer_flush[0].extend(responses)
            self._merged_transfer_flush[1].extend(requests_to_terminate)
        return True

    def _flush_iter_stats_synced(self):
        """ADP-safe drain of the TLLM_METRICS_ALL_RANKS dict-gather collective.

        Lifted out of _append_iter_stats (same divergent-gate problem as
        the coordinator's handle_timeouts_synced).  Under ADP every rank sends
        either the local dict or ``None`` every iter so the gather stays in
        lockstep with peer collectives.  When the gate doesn't hold,
        _append_iter_stats takes its legacy path and never populates the
        buffer.
        """
        tp_size = self.dist.tp_size
        gather_all_ranks = os.environ.get("TLLM_METRICS_ALL_RANKS", "0") == "1"
        if not (gather_all_ranks and self.enable_iter_perf_stats and tp_size > 1
                and self.enable_attention_dp):
            return
        local_dict = self._pending_iter_stats_dict
        self._pending_iter_stats_dict = None
        gathered = self.dist.tp_allgather(local_dict)
        if self.dist.tp_rank != 0:
            return
        rank_dicts = [d for d in gathered if d is not None]
        if not rank_dicts:
            return
        with self.stats_lock:
            if not _stats_buffer_is_unbounded(self.max_stats_len):
                cap = self.max_stats_len * tp_size
                overflow = max(0, len(self.stats) + len(rank_dicts) - cap)
                if overflow:
                    del self.stats[:overflow]
            for d in rank_dicts:
                self.stats.append(("per_rank_dict", d))

    # Performance metrics methods are in PerfMetricsManager (self.perf_manager)

    def _apply_dynamo_recompile_limit(self) -> None:
        """Apply the compiled model's Dynamo recompile limit on this thread.

        torch keeps each Dynamo config value per thread, so the limit set
        while the engine was built does not reach the worker thread.
        """
        if self._uses_torch_compile:
            torch._dynamo.config.cache_size_limit = DYNAMO_RECOMPILE_LIMIT

    def _arm_kv_transfer_order_stream(self) -> bool:
        """Hand the execution stream to the KV transceiver once warmup is over.

        GPU copies of received KV (the transfer agent's bounce scatters) are
        then enqueued on the stream the forwards run on, so they never run
        concurrently with a forward. Armed only after warmup: all CUDA graphs
        are captured by then, and later capture is disabled.
        """
        if self.kv_cache_transceiver is None or self.is_warmup:
            return False
        return self.kv_cache_transceiver.set_execution_stream(
            self.execution_stream)

    def _event_loop_wrapper(self) -> None:
        crashed = False
        watchdog = None
        self._event_loop_completed = False
        try:
            self._apply_dynamo_recompile_limit()
            # Skip line profiler during warmup/memory estimation phase to avoid
            # saving incomplete results that would be overwritten anyway
            enable_profiler = bool(os.environ.get(
                "TLLM_LINE_PROFILER_PATH")) and not self.is_warmup
            with host_profiler_context(enable=enable_profiler), \
                 customized_gc_thresholds(self.garbage_collection_gen0_threshold):
                run_with_frame_stack_reserve(self.event_loop)
        except Exception as e:
            # A raise AFTER the loop reached its own normal-exit `break` (from
            # the profiler's or hang detector's __exit__, or from the enclosing
            # context managers) is a teardown error: this rank finished its
            # work and no peer is waiting on it, so log it but never escalate
            # to SIGKILLing the job. Anything else -- including a raise before
            # the loop ever started -- leaves peers blocked in their next
            # collective, which is what the kill exists to cut short.
            #
            # Deliberately NOT is_shutdown: _handle_errors flips that flag
            # rank-locally on a fatal error (a CUDA illegal address on one rank
            # is classified immediate_fatal and bypasses the error budget) and
            # tells peers nothing, so a crash after that point -- the single
            # most common trigger for this kill -- still strands them.
            crashed = not self._event_loop_completed
            if (crashed
                    and getattr(self, "enable_attention_dp", False) and getattr(
                        self, "kv_connector_manager", None) is not None):
                # A callback can fail outside the synchronized start/poll gates.
                # Mark retention before cleanup wakes shutdown callers.
                self._kv_connector_failed = True
            if crashed:
                # Armed BEFORE the error is reported and logged and before
                # cleanup: cleanup can block without bound on a send handle
                # wedged by the crash. A kill placed after it could be
                # delayed or never fire.
                watchdog = start_rank_crash_kill_watchdog(
                    self.dist.world_size,
                    error_delivered=self._event_loop_error_delivered,
                )
                # One of the executor's own error exits: an out-of-memory
                # crash is reported in every monitor mode but off, on its own
                # thread so the error still reaches the waiters first.
                monitor_triggers.notify_error(error=e,
                                              owner=getattr(
                                                  self, "_memory_monitor_token",
                                                  None),
                                              background=True)
            logger.error(f"Error in event loop: {e}")
            logger.error(traceback.format_exc())
            # Stash the original error so local consumers
            # (_await_single_response and BaseWorker.AwaitResponseHelper)
            # can surface it instead of letting callers hang. We do NOT
            # call _handle_errors / _enqueue_responses here: they trigger
            # tp_gather / allgather collectives that would deadlock when
            # only this rank crashed. The is_shutdown notification in
            # _executor_loop_cleanup is enough to wake local waiters.
            self._event_loop_error = e
            raise e
        except BaseException:
            # SystemExit / KeyboardInterrupt are NOT Exception, so they reach
            # here rather than the handler above. Peers are just as stranded,
            # but these are deliberate teardown signals -- the launcher is
            # already tearing the job down -- and arming an MPI_Abort on top
            # would turn a clean Ctrl-C into exit 137. Left unarmed on
            # purpose; `crashed` stays False. Stated explicitly because the
            # comment above describes the invariant the *Exception* path
            # enforces, not this one.
            raise
        finally:
            if (gate := self._r0_io_gate) is not None:
                gate.resume(shutdown=True)
            try:
                node_server = getattr(self, "_openengine_node_server", None)
                if node_server is not None:
                    node_server.close()
                    self._openengine_node_server = None
                if self.enable_batch_waiting:
                    self._maybe_log_batch_wait_stats(force=True)
                self._executor_loop_cleanup()
            finally:
                if not crashed:
                    # A rank whose loop ends without its own shutdown() -- a
                    # follower under the RPC orchestrator's rank-local
                    # shutdown -- still leaves the monitor and hot-reload state.
                    # A crashed rank is about to be killed and skips it.
                    if getattr(getattr(self, "dist", None), "rank", 0) != 0:
                        try:
                            hot_reload = getattr(self, "_forward_hot_reload",
                                                 None)
                            if hot_reload is not None and getattr(
                                    hot_reload, "can_close", lambda: True)():
                                from tensorrt_llm._torch.custom_ops.torch_custom_ops import \
                                    MoERunner
                                MoERunner.clear_all_workspaces()
                            self._close_forward_hot_reload()
                        except BaseException as exc:
                            logger.warning(
                                f"Forward hot reload follower cleanup failed: {exc}"
                            )
                    self._release_memory_monitor()
                if crashed:
                    # Peers cannot make progress without this rank's loop:
                    # they would block in their next collective until their
                    # own HangDetectors fire 300s later. Kill the world now
                    # instead; the grace inside lets the stashed error reach
                    # rank-local waiters and the ready handshake first, so
                    # the client sees the original exception rather than a
                    # bare worker death. Nested finally: the kill must fire
                    # even when cleanup itself raises.
                    #
                    # Cleanup returned, so the watchdog's only job (covering
                    # a cleanup that never returns) is done: hand the timer
                    # over rather than leave two running. This is bookkeeping,
                    # not protection -- the kill still fires, on the SAME
                    # deadline, one line below. Whether a rank is killed at
                    # all is decided solely by `crashed` above.
                    deadline = None
                    if watchdog is not None:
                        watchdog.cancel()
                        deadline = watchdog.deadline
                    hard_kill_on_rank_crash(
                        self.dist.world_size,
                        deadline=deadline,
                        error_delivered=self._event_loop_error_delivered)

    @property
    def is_warmup(self) -> bool:
        return getattr(self, "_is_warmup", False)

    @is_warmup.setter
    def is_warmup(self, value: bool):
        self._is_warmup = value

    @contextmanager
    def warmup_scope(self) -> Iterator[None]:
        """Run the enclosed executor passes as warmup on every engine.

        Scopes nest; leaving one restores the flag it found.
        """
        with ExitStack() as engine_scopes:
            for engine in (self.model_engine, self.draft_model_engine):
                if engine is not None:
                    engine_scopes.enter_context(engine.warmup_scope())
            was_warmup = self.is_warmup
            self.is_warmup = True
            try:
                yield
            finally:
                self.is_warmup = was_warmup

    def _init_postlaunch_admit(self) -> None:
        """Arm post-launch admission on an attention-DP generation server.

        On an attention-DP disaggregated generation server, the rank that
        admits a new request spends O(prompt tokens) host time building its
        LlmRequest and preparing its gen-init KV resources before the step's
        forward is launched, while every other rank waits at the next
        attention-DP collective. A gen-init request is never in the forward
        batch of the step that admits it (it joins once its KV has landed),
        so both pieces of work are rank-local and can run after the forward
        is launched, where they overlap the GPU instead of delaying it:

        - Build (``TRTLLM_DISABLE_POSTLAUNCH_ADMISSION_BUILD=1`` turns it off): the
          routed generation-only queue items of this rank are staged in
          ``_fetch_new_requests`` and built, validated and activated by
          ``_run_postlaunch_admission``. Every collective of the fetch
          (rank-state gather, broadcast, routing) stays where it is.
        - Gen-init preparation (``TRTLLM_DISABLE_POSTLAUNCH_ADMISSION_GENPREP=1``):
          ``receive_gen_init`` for the requests admitted this iteration runs
          in ``_run_postlaunch_admission``, after the input copy of the
          launched step completed, because it writes the host page table.

        The model opts in with ``RuntimeHooks.postlaunch_admission``;
        ``TRTLLM_DISABLE_POSTLAUNCH_ADMISSION=1`` turns both off.
        ``TRTLLM_POSTLAUNCH_ADMISSION_MIN_TOKENS`` (default 0) stages only
        prompts at least that long.
        """

        self._postlaunch_items = []
        self._postlaunch_gen_init = []
        transceiver = self.kv_cache_transceiver
        eligible = (self._postlaunch_admission_opted_in
                    and not _env_killed("TRTLLM_DISABLE_POSTLAUNCH_ADMISSION")
                    and transceiver is not None and self.enable_attention_dp
                    and self.dist.pp_size == 1 and self.dist.cp_size == 1
                    and not self.is_benchmark_disagg)
        self._postlaunch_build = (
            eligible
            and not _env_killed("TRTLLM_DISABLE_POSTLAUNCH_ADMISSION_BUILD"))
        # receive_gen_init ends in a gen-transfer status poll that is
        # rank-local only while the transceiver needs no cross-rank
        # consensus for it.
        self._postlaunch_genprep = (
            eligible
            and not _env_killed("TRTLLM_DISABLE_POSTLAUNCH_ADMISSION_GENPREP")
            and getattr(transceiver, "_gen_need_sync", True) is False)
        self._postlaunch_min_tokens = int(
            os.environ.get("TRTLLM_POSTLAUNCH_ADMISSION_MIN_TOKENS", "0"))

    def _report_unprocessed_context(self, batch: Optional[BatchState]) -> None:
        """Tell the scheduler which context requests sit in ``batch``, the
        previous batch kept unprocessed this pass (None: nothing is held back),
        so context-only preemption leaves them alone until it is processed."""
        report = getattr(get_llm_scheduler(self.scheduler),
                         "set_unprocessed_context", None)
        if report is None:
            return
        report(frozenset() if batch is None else frozenset(
            req.py_request_id
            for req in batch.scheduled_requests.context_requests))

    def _stage_postlaunch_items(self, items: list) -> list:
        """Stage this rank's routed generation-only items for a post-launch
        build; return the items to build now."""
        if not (self._postlaunch_build and self._postlaunch_in_loop and items):
            return items
        build_now = []
        for item in items:
            request = item.request
            if (request is not None and request.request_type
                    == RequestType.REQUEST_TYPE_GENERATION_ONLY
                    and self._postlaunch_long_enough(request)):
                self._postlaunch_items.append(item)
            else:
                build_now.append(item)
        return build_now

    def _postlaunch_long_enough(self, request) -> bool:
        """Whether a prompt reaches the staging threshold.

        ``input_token_ids`` of an executor request converts the whole prompt
        to a Python list, which is the cost staging moves off the launch path,
        so the length is read only when a threshold is set, from the
        request's token count.
        """
        if self._postlaunch_min_tokens <= 0:
            return True
        return request.num_input_tokens >= self._postlaunch_min_tokens

    def _build_staged_requests(self) -> List[LlmRequest]:
        """Build, validate and activate the staged generation-only items."""
        items = self._postlaunch_items
        if not items:
            return []
        self._postlaunch_items = []
        built = merge_requests(items,
                               cp_config=self.dist.cp_config,
                               cp_rank=self.dist.cp_rank,
                               cp_size=self.dist.cp_size,
                               exclude_last_generation_logits=self.
                               _should_exclude_last_generation_logits(),
                               is_disagg=self.kv_cache_transceiver is not None,
                               track_unique_tokens=self.track_unique_tokens,
                               vocab_size=self._num_embeddings)
        activity = getattr(self, "_conversation_activity", None)
        if activity is not None and built:
            now = time.monotonic()
            for request in built:
                if not request.is_child and activity.observe_admission(
                        request, now):
                    self._conversation_activity_capture_time = -math.inf
        failed_children = set()
        validated = [
            request for request in built
            if not self._respond_if_invalid(request, failed_children)
        ]
        self.active_requests.extend(validated)
        return validated

    @nvtx_range("_run_postlaunch_admission")
    def _run_postlaunch_admission(self) -> None:
        """Build the staged requests, then prepare the deferred gen-init
        requests and start their KV receive.

        Rank-local: no collective runs here. The overlap loop calls it once on
        every path of every iteration, so no staged item or deferred gen-init
        request outlives the iteration that produced it.
        """
        if not (self._postlaunch_items or self._postlaunch_gen_init):
            return
        if self._fatal_error is not None:
            # The fatal drain in _handle_errors failed the staged items.
            self._postlaunch_items, self._postlaunch_gen_init = [], []
            return
        built = self._build_staged_requests()
        if self.enable_iter_perf_stats:
            # Counted once built and validated; the pending count carries them
            # into the next record taken.
            self._pending_num_new_active_requests += len(built)
        gen_init, self._postlaunch_gen_init = self._postlaunch_gen_init, []
        # A failed step (_handle_errors) may have completed a parked request;
        # rank-local filter, as receive_gen_init runs no collective here.
        # A receive poll since admission can also have closed a request's wire
        # (group receive cancellation); it must not acquire KV or publish.
        retiring_ids = self._retiring_gen_model_ids(gen_init)
        gen_init = [
            req for req in gen_init
            if req.state == LlmRequestState.DISAGG_GENERATION_INIT
            and not req.is_finished and req.py_request_id not in retiring_ids
        ]
        if gen_init:
            # prepare_gen_resources writes the host page table, which the
            # input copy of the step just launched may still read.
            self._wait_for_model_engine_input_copy()
            self.disagg.receive_gen_init(gen_init)

    def _validate_moe_a2a_checkpoint_support(self) -> None:
        """Reject sleep/wakeup up front when a MoE resource cannot checkpoint.

        The MNNVL all-reduce workspaces checkpoint through their own path in
        distributed/ops.py and are not covered here. Without this the conflict
        only surfaces at the first sleep request, once the engine is already
        serving.
        """
        if getattr(self.llm_args, "sleep_config", None) is None:
            return

        from tensorrt_llm._torch.moe.fused_moe.communication.base import \
            CheckpointBlockable

        blockers: set[str] = set()

        def check(resource: object) -> None:
            if not isinstance(resource, CheckpointBlockable):
                return
            reason = resource.checkpoint_blocked_reason()
            if reason is not None:
                blockers.add(reason)

        for resource in self._mnnvl_checkpoint_resources(
                list(ExecutorMemoryType)):
            check(resource)

        # Fused MoE workspaces can veto sleep without MNNVL hooks.
        for engine in (self.model_engine, self.draft_model_engine):
            model = getattr(engine, "model", None)
            if model is None:
                continue
            for module in model.modules():
                workspace = getattr(module, "workspace", None)
                if workspace is not None:
                    check(workspace)

        if blockers:
            raise ValueError(
                "sleep_config was requested, but the engine holds a resource that "
                "cannot be checkpointed: " + "; ".join(sorted(blockers)) + ". "
                "Remove sleep_config to keep the current configuration.")

    def start_worker(self):
        with self.worker_lock:
            if not self.worker_started:
                if not self.is_warmup:
                    reload_comm = (mpi_comm() if self.dist.world_size > 1
                                   and not self._disable_mpi else None)
                    self._forward_hot_reload = initialize_worker_reload_control(
                        self, reload_comm)
                    if self._forward_hot_reload is not None:
                        getattr(self, "_control_handlers",
                                {})[CONTROL_HANDLER] = (
                                    self._run_forward_hot_reload_safe_point)
                if self.checkpoint is not None:
                    self.checkpoint.start()
                # Model/KV-cache/transceiver construction can create threads
                # after configure_cpu_affinity(). Refresh the existing-thread
                # snapshot immediately before launching executor threads.
                # Explicit affinity opt-out must remain a true opt-out.
                if os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY") in (None,
                                                                         "1"):
                    _reapply_current_thread_affinity_to_all_threads()
                if self.dist.pp_size > 1:
                    self.executed_batch_queue: Queue[BatchStatePP] = Queue(
                        maxsize=self.num_micro_batches)
                    self.executed_batch_response_queue: Queue[
                        BatchStatePP] = Queue(maxsize=-1)
                    # Duplicate the communicator on the main thread before the
                    # PP event loop starts. MPI_Comm_dup is collective across
                    # ranks, so doing it here avoids racing with the worker
                    # thread's point-to-point traffic on the original
                    # communicator during startup.
                    logger.info(
                        "Create new MPI comm for broadcast sample state thread to avoid deadlock."
                    )
                    self._broadcast_mpi_comm = mpi_comm().Dup()
                    # Build the idle-time MPI progress pump on the main thread
                    # and hand it the relay thread's own communicator, never
                    # the executor thread's.
                    assert self._broadcast_mpi_comm is not None
                    assert self._broadcast_mpi_comm is not mpi_comm()
                    # Fresh Events rather than clear(): an executor may be
                    # started again after shutdown(), and a flag left set by
                    # the previous run would disarm the new pump.
                    self._pp_mpi_progress_stop = threading.Event()
                    self._pp_mpi_progress_quiesced = threading.Event()
                    self._pp_mpi_progress = make_mpi_progress_pump(
                        self._broadcast_mpi_comm, self._pp_mpi_progress_stop,
                        self._pp_mpi_progress_quiesced)
                    if self._pp_mpi_progress is not None:
                        # Retire the pump before MPI_Finalize on exit paths
                        # that never reach shutdown(). The hook must not hold
                        # a reference to self.
                        atexit.register(
                            make_mpi_progress_exit_hook(
                                self._pp_mpi_progress_stop,
                                self._pp_mpi_progress_quiesced,
                                self._pp_mpi_progress[1]))
                    broadcast_sample_state_loop = self._broadcast_sample_state_loop
                    if is_trace_enabled("TLLM_TRACE_EXECUTOR_LOOP"):
                        broadcast_sample_state_loop = trace_func(
                            broadcast_sample_state_loop)
                    self.broadcast_sample_state_handler = threading.Thread(
                        target=broadcast_sample_state_loop,
                        daemon=True,
                        name="broadcast_sample_state_handler",
                    )
                    self.broadcast_sample_state_handler.start()
                # Duplicate the communicator on the main thread for
                # sleep/wakeup control messages.  MPI_Comm_dup is collective
                # across all ranks and must run before any worker thread
                # starts to avoid racing with the worker's MPI traffic.
                # Only needed when multi-rank sleep/wakeup is actually
                # possible, i.e. MPI executor path (not Ray), sleep_config
                # enabled, and more than one rank participating.
                if (self.dist.world_size > 1
                        and not self._disable_mpi and getattr(
                            self.llm_args, "sleep_config", None) is not None):
                    logger.info(
                        "Create new MPI comm for sleep/wakeup control listener."
                    )
                    self._sleep_wakeup_comm = mpi_comm().Dup()
                    if self.dist.rank != 0:
                        self._sleep_wakeup_listener_thread = threading.Thread(
                            target=self._sleep_wakeup_listener_loop,
                            daemon=True,
                            name="sleep_wakeup_listener_thread",
                        )
                        self._sleep_wakeup_listener_thread.start()
                self._start_rank_reporter()
                if self.dist.pp_size > 1 and not self._disable_mpi:
                    self._start_mpi_progress_thread()
                self.worker_thread = threading.Thread(
                    target=self._event_loop_wrapper, daemon=True)
                self.worker_thread.start()
                self.worker_started = True
            # Start the sampler's async worker, if it is enabled
            if (isinstance(self.sampler, AsyncWorkerMixin)
                    and self.sampler.async_worker_enabled()):
                logger.info("Starting the async worker for sampler D2H copies")
                self.sampler.async_worker_start()

    def _set_global_steady_clock_offset(self):
        assert self.global_rank >= 0, "rank should be >= 0"

        # First calibration wins (mirrors the C++ guard in CacheTransceiver).
        # PyExecutor is constructed twice per process (memory-profiling dry run,
        # then the real executor), so this method runs twice. Recalibration is
        # idempotent as long as the measurement below reads the raw
        # steady_clock, but skipping it avoids a redundant barrier+allgather
        # and protects the offset if the measurement path ever becomes
        # offset-aware (which would make a second pass observe ~zero skew and
        # wipe the correct value).
        if LlmRequest.global_steady_clock_offset is not None:
            logger.info(
                f"global_steady_clock_offset already set "
                f"({LlmRequest.global_steady_clock_offset}); skipping recalibration "
                f"for rank {self.global_rank}")
            return

        # Sync all ranks
        self.dist.barrier()
        # Immediately take the local steady clock timestamp
        local_timestamp = get_steady_clock_now_in_seconds()
        all_rank_timestamps = self.dist.allgather(local_timestamp)
        if self.global_rank == 0:
            logger.info(
                f"global_steady_clock_offset at each rank: {[local_timestamp - ts for ts in all_rank_timestamps]}"
            )
        # Compute the steady clock offset between rank 0 and current rank
        global_steady_clock_offset = all_rank_timestamps[0] - local_timestamp
        LlmRequest.global_steady_clock_offset = global_steady_clock_offset
        logger.info(
            f"Setting global_steady_clock_offset: {global_steady_clock_offset} seconds for rank {self.global_rank}"
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()

    def _start_rank_reporter(self) -> None:
        """Let rank 0 ask every rank for its GPU memory report.

        A report request reaches rank 0 only; rank 0 asks the others over
        their own communicator. ``Dup()`` is collective, and every rank makes
        the same decision (:func:`_rank_reports_wanted`). No report can be
        requested from the KV-sizing pass, which runs as warmup on every
        rank, so it gets no reporter. Call on the main thread before the
        worker thread starts.
        """
        if (self.dist.world_size <= 1 or self._disable_mpi or self.is_warmup or
                not _rank_reports_wanted(self.llm_args.memory_monitor_config)):
            return
        self._rank_reporter = RankReporter(mpi_comm().Dup(), self.dist.rank,
                                           self.dist.world_size, self.device_id)

    def gather_memory_reports(self) -> list[dict]:
        """GPU memory reports of ranks 1..N-1, gathered by rank 0.

        Only rank 0 answers report requests under MPI. Without the monitor's
        full mode the other ranks have no listener, and each gets a line
        saying so; with Ray every worker answers for itself and this is
        empty.
        """
        rank_reporter = self._rank_reporter
        if rank_reporter is not None:
            return rank_reporter.gather()
        dist = self.dist
        if dist.world_size <= 1 or dist.rank != 0 or self._disable_mpi:
            return []
        if self._memory_monitor_released:
            return [
                monitor_triggers.unavailable_report(rank,
                                                    RankReporter.SHUTTING_DOWN)
                for rank in range(1, dist.world_size)
            ]
        token = self._memory_monitor_token
        if token is not None and not token.monitored:
            return [
                monitor_triggers.unavailable_report(
                    rank, monitor_providers.NOT_MONITORED)
                for rank in range(1, dist.world_size)
            ]
        if monitor_settings.full_mode_in(self.llm_args.memory_monitor_config):
            # Full mode with no reporter: _rank_reports_wanted declined it.
            return [
                monitor_triggers.unavailable_report(
                    rank,
                    "not gathered; MPI does not provide MPI_THREAD_MULTIPLE, which the ranks' report listeners need"
                ) for rank in range(1, dist.world_size)
            ]
        return [
            monitor_triggers.unavailable_report(
                rank,
                "not gathered; run with memory_monitor_config.mode='full' (or TLLM_MEM_MONITOR=1) to get every rank's report"
            ) for rank in range(1, dist.world_size)
        ]

    def _release_memory_monitor(self) -> None:
        """Stop this executor's part of the GPU memory monitor.

        Called by shutdown and by the executor thread when its loop ends,
        possibly at the same time; each step clears its attribute, under a
        lock, before it runs, so no step runs twice. Like the rest of
        shutdown, it reads attributes with defaults, so it also works on an
        executor built without ``__init__``.
        """
        with _MONITOR_RELEASE_LOCK:
            self._release_memory_monitor_locked()

    def _release_memory_monitor_locked(self) -> None:
        self._oom_kv_borrower = None
        rank_reporter = getattr(self, "_rank_reporter", None)
        self._rank_reporter = None
        if rank_reporter is not None:
            self._memory_monitor_released = True
            rank_reporter.stop()
        token = getattr(self, "_memory_monitor_token", None)
        self._memory_monitor_token = None
        if token is not None:
            monitor_providers.end_executor(token)

    def _shutdown_sleep_wakeup_listeners(self) -> None:
        """Signal sleep/wakeup listener threads to exit and drain bounded ACKs."""
        if self._sleep_wakeup_comm is None or self.dist.world_size <= 1:
            return

        if self.dist.rank == 0:
            logger.info(f"Sending shutdown to {self.dist.world_size - 1} "
                        "sleep/wakeup listener thread(s).")
            shutdown_ack_deadline = (time.monotonic() +
                                     _SLEEP_WAKEUP_ACK_TIMEOUT_S)
            shutdown_errors = []
            shutdown_ranks = []
            for dest in range(1, self.dist.world_size):
                try:
                    self._sleep_wakeup_comm.send(
                        {
                            "action": _SleepWakeupAction.SHUTDOWN,
                            "tags": []
                        },
                        dest=dest,
                        tag=_SleepWakeupTag.ACTION,
                    )
                    shutdown_ranks.append(dest)
                except Exception as exc:
                    shutdown_errors.append(
                        f"rank {dest} shutdown send failed: {exc}")
                    logger.warning(
                        "Failed to send sleep/wakeup listener shutdown to "
                        f"rank {dest}: {exc}")
            for src in shutdown_ranks:
                try:
                    ack = _recv_sleep_wakeup_ack_until(self._sleep_wakeup_comm,
                                                       src,
                                                       shutdown_ack_deadline)
                except Exception as exc:
                    shutdown_errors.append(
                        f"rank {src} shutdown ACK recv failed: {exc}")
                    logger.warning(
                        "Failed to receive sleep/wakeup listener shutdown ACK "
                        f"from rank {src}: {exc}")
                    continue
                if ack.get("status") != "ok":
                    shutdown_errors.append(
                        ack.get("error")
                        or f"rank {src} returned unknown shutdown ACK")
            if shutdown_errors:
                logger.warning(
                    "Sleep/wakeup listener shutdown completed with errors: "
                    f"{'; '.join(shutdown_errors)}")
        elif self._sleep_wakeup_listener_thread is not None:
            self._sleep_wakeup_listener_thread.join(
                timeout=_SLEEP_WAKEUP_LISTENER_JOIN_TIMEOUT_S)
            if self._sleep_wakeup_listener_thread.is_alive():
                logger.warning(
                    "Sleep/wakeup listener thread did not exit within "
                    f"{_SLEEP_WAKEUP_LISTENER_JOIN_TIMEOUT_S:.1f} seconds on "
                    f"rank {self.dist.rank}.")

    def _record_sleep_wakeup_abort(self,
                                   control_id: str,
                                   error_msg: str,
                                   *,
                                   release_active: bool = False) -> None:
        """Remember an early ABORT until the matching control request fires."""
        if not hasattr(self, "_sleep_wakeup_pending_abort_lock"):
            self._sleep_wakeup_pending_abort_lock = threading.Lock()
        if not hasattr(self, "_sleep_wakeup_pending_aborts"):
            self._sleep_wakeup_pending_aborts = {}
        with self._sleep_wakeup_pending_abort_lock:
            if (release_active and self.control_request_barrier.is_set()
                    and self._active_control_id == control_id):
                self.control_request_barrier.clear()
                self.control_action_done.set()
            else:
                self._sleep_wakeup_pending_aborts[control_id] = error_msg

    def _pop_sleep_wakeup_abort(self,
                                control_id: Optional[str],
                                *,
                                acknowledge: bool = False) -> Optional[str]:
        """Pop a pending ABORT for a control request, if one arrived early."""
        if control_id is None and not acknowledge:
            return None
        if not hasattr(self, "_sleep_wakeup_pending_abort_lock"):
            self._sleep_wakeup_pending_abort_lock = threading.Lock()
        if not hasattr(self, "_sleep_wakeup_pending_aborts"):
            self._sleep_wakeup_pending_aborts = {}
        with self._sleep_wakeup_pending_abort_lock:
            error = self._sleep_wakeup_pending_aborts.pop(
                control_id, None) if control_id is not None else None
            # Publish readiness atomically with the early-cancellation check.
            if acknowledge and error is None:
                self.control_request_barrier.set()
            return error

    def enqueue_requests(
            self,
            requests: List[ExecutorRequest],
            result_wait_queue: "Optional[ActorHandle]" = None) -> List[int]:
        """
        Enqueue new requests
        """
        for request in requests:
            self._check_benchmark_schedule_request(request)
        waiter = None if result_wait_queue is None else (self._response_channel,
                                                         result_wait_queue)
        return self.executor_request_queue.enqueue_requests(requests,
                                                            waiter=waiter)

    @staticmethod
    def _non_dummy_request_ids(requests: Iterable[LlmRequest]) -> List[int]:
        return [
            request.py_request_id for request in requests
            if not request.is_attention_dp_dummy
        ]

    def _maybe_record_hang_diagnostic_phase(
        self,
        phase: str,
        scheduled_requests: Optional[ScheduledRequests] = None,
        forward_completion: Literal["keep", "clear", "record"] = "keep",
    ) -> None:
        """Record one in-memory breadcrumb without emitting a success-path log.

        `forward_completion` selects what happens to the last-recorded forward
        CUDA-completion event: "keep" it as-is (default), "clear" it, or
        "record" a fresh one on `self.execution_stream` now.
        """
        diagnostics = getattr(self, "_hang_diagnostics", None)
        if diagnostics is None:
            return

        # Omit forward_completion_event entirely for "keep" so `record()` falls
        # back to its own "leave the previous event untouched" default.
        record_kwargs = {}
        if forward_completion == "record":
            forward_completion_event = getattr(
                self, "_hang_diagnostic_forward_event", None)
            if forward_completion_event is None:
                record_kwargs["forward_completion_event"] = None
            else:
                record_kwargs[
                    "forward_completion_event"] = diagnostics.record_forward_completion_event(
                        forward_completion_event, self.execution_stream)
        elif forward_completion == "clear":
            record_kwargs["forward_completion_event"] = None

        try:
            active_ids = self._non_dummy_request_ids(self.active_requests)
            details = (
                f"active_request_ids={active_ids}, "
                f"request_queue_size="
                f"{self.executor_request_queue.get_request_queue_size()}")
            if scheduled_requests is not None:
                context_ids = self._non_dummy_request_ids(
                    scheduled_requests.context_requests)
                generation_ids = self._non_dummy_request_ids(
                    scheduled_requests.generation_requests)
                details += (
                    f", scheduled_context_ids={context_ids}, "
                    f"scheduled_generation_ids={generation_ids}, "
                    f"scheduled_context_tokens="
                    f"{sum(request.context_chunk_size for request in scheduled_requests.context_requests)}"
                )
        except Exception as error:  # noqa: BLE001 - diagnostics must not affect execution
            details = (
                f"request_snapshot_failed={type(error).__name__}: {error}")

        diagnostics.record(phase, self.iter_counter, details, **record_kwargs)

    @overload
    def await_responses(
        self,
        id: Optional[int] = None,
        timeout: Optional[datetime.timedelta] = None,
    ) -> List[LlmResponse]:
        ...

    @overload
    def await_responses(
        self,
        id: List[int],
        timeout: Optional[datetime.timedelta] = None,
    ) -> List[List[LlmResponse]]:
        ...

    def await_responses(
        self,
        id: Optional[Union[List[int], int]] = None,
        timeout: Optional[datetime.timedelta] = None,
    ) -> Union[List[List[LlmResponse]], List[LlmResponse]]:
        """
        Await ready responses
        Args:
            id (Optional[Union[List[int], int]]): Request id
            timeout (Optional[datetime.timedelta]): The maximum time to wait for new responses
        Returns:
            Union[List[LlmResponse], List[List[LlmResponse]]]: Responses
        """
        timeout = timeout.total_seconds() if timeout is not None else None
        if id is None:
            return self._await_any_response(timeout=timeout)
        if isinstance(id, int):
            return self._await_single_response(id=id, timeout=timeout)
        responses = []
        for req_id in id:
            responses.append(
                self._await_single_response(id=req_id, timeout=timeout))

        return responses

    def cancel_request(self, id: int):
        """
        Cancel the request with provided request id
        Args:
            id (int): The request id for which to cancel the response
        """
        if self._r0_io_gate is not None:
            self._r0_io_gate.resume()
        self.executor_request_queue.enqueue_cancel_request(id)

    def cancel_request_for_client(self, id: int, client_id: int) -> None:
        if self._r0_io_gate is not None:
            self._r0_io_gate.resume()
        self.executor_request_queue.enqueue_cancel_request(
            id, expected_client_id=client_id)

    def _cancel_context_transfer(self, client_id: int) -> None:
        """Request cleanup after a CTX result has left frontend routing.

        This enqueues intent, not an acceptance or resource-release receipt.

        Args:
            client_id: Original frontend identity of the retained CTX request.
        """
        if (gate := self._r0_io_gate) is not None:
            gate.resume()
        self.executor_request_queue.enqueue_context_transfer_cancel(client_id)

    def supports_logical_context_cancellation(
            self, request: Optional[LlmRequest] = None) -> bool:
        """Expose the executor's qualified independent CTX retirement capability.

        Args:
            request: Exact request to check, or None for the runtime capability.

        Returns:
            Whether the transfer coordinator owns cancellation independently of
            response completion. Connector-backed requests remain unsupported.
        """
        return (self.kv_connector_manager is None
                and self.disagg.supports_logical_context_cancellation(request)
                is True)

    def cancel_context_request(self, token: str) -> None:
        """Queue intent for a worker-authenticated context request instance.

        Successful enqueue is neither cancellation handling nor a
        physical-retirement receipt.

        Args:
            token: Single-use identity validated by the admission owner.

        Raises:
            RuntimeError: The cancellation queue closed before enqueue.
        """
        if not self.executor_request_queue.enqueue_context_token_cancel(token):
            raise RuntimeError("Context cancellation queue is closed")

    def _start_mpi_progress_thread(self) -> None:
        """Start a native thread that keeps this rank's MPI sends moving.

        Pipeline-parallel ranks post their schedule and sample-state messages
        with isend and continue. A message large enough for the rendezvous
        protocol completes only when this process enters MPI again; if the
        executor thread meanwhile blocks in a native call that holds the GIL
        (e.g. a lazy CUDA kernel load that waits for an in-flight NCCL
        kernel), no thread of this process enters MPI, the next rank never
        receives the message, and the pipeline deadlocks. The thread issues a
        non-matching MPI_Iprobe every interval without taking the GIL.

        Leaves ``_mpi_progress_thread`` None when the thread is disabled or
        unavailable.
        """
        interval_us = _resolve_pp_mpi_progress_interval_us()
        if interval_us <= 0:
            logger.error(
                f"{PP_MPI_PROGRESS_INTERVAL_US_ENV_VAR_NAME}={interval_us}: the "
                f"pipeline-parallel MPI progress thread is disabled.")
            return
        from mpi4py import MPI

        from tensorrt_llm.bindings import MpiProgressThread

        if MPI.Query_thread() < MPI.THREAD_MULTIPLE:
            logger.error(
                "MPI does not provide MPI_THREAD_MULTIPLE; the "
                "pipeline-parallel MPI progress thread stays off. A rank that "
                "blocks in a GIL-holding native call while one of its sends "
                "is in flight can then deadlock the pipeline.")
            return
        thread = MpiProgressThread(mpi_comm().py2f(), interval_us,
                                   int(PPCommTag.MPI_PROGRESS_PROBE))
        # Must stop before MPI_Finalize. mpi4py finalizes MPI from a
        # Py_AtExit hook, which runs after all atexit handlers. Keep the
        # registered callable: each `thread.stop` access creates a new bound
        # method, which atexit.unregister would not match.
        self._mpi_progress_thread = thread
        self._mpi_progress_thread_exit_hook = thread.stop
        atexit.register(self._mpi_progress_thread_exit_hook)
        logger.info(f"Started the pipeline-parallel MPI progress thread "
                    f"(interval {interval_us} us).")

    def _stop_mpi_progress_thread(self) -> None:
        """Stop the native MPI progress thread if it runs.

        stop() waits only for a probe already in flight to return, and
        MPI_Iprobe is non-blocking.
        """
        if self._mpi_progress_thread is not None:
            self._mpi_progress_thread.stop()
            atexit.unregister(self._mpi_progress_thread_exit_hook)
            self._mpi_progress_thread = None
            self._mpi_progress_thread_exit_hook = None

    def release_resources(
        self,
        *,
        preserve_kv_cache_managers: bool = False,
    ) -> None:
        """Stop a profiling phase and detach resources before cache replacement.

        Call collectively after consuming profiling responses. Graph destruction
        precedes workspace release. Transfers drain before cache release, while
        deferred registrations are released after the pools are unmapped. Model
        engines, weights and the execution stream remain valid.

        When ``preserve_kv_cache_managers`` is True, KV cache managers remain
        alive (and registered with the memory monitor) so the caller can expand
        them in place instead of tearing down and re-creating them.
        """
        if self._closed or self._resources_released:
            raise RuntimeError("Executor resources are already released")
        if not self._release_execution_resources(
                preserve_kv_cache_managers=preserve_kv_cache_managers):
            raise RuntimeError(
                "Cannot release resources after an executor hang")
        self._on_context_chunk_end = None
        self.resource_manager = None
        self.scheduler = None
        self.kv_cache_manager = None
        self.draft_kv_cache_manager = None
        self.kv_cache_transceiver = None
        self.kv_connector_manager = None
        self.async_transfer_manager = None
        self.adp_router = None
        self.ctx_decoder_batcher = None
        self.adp_prefill_sync = None
        self._kv_load_tracker = None
        self.hang_detector = None
        self._sleep_wakeup_comm = None
        self._sleep_wakeup_listener_thread = None
        self._rank_reporter = None
        self.request_broadcaster = None
        self._disagg_coordinator = None
        self._disagg_pp_termination_handler = None
        self.previous_batch = None
        self.micro_batches = []
        self.pending_encoder_steps.clear()
        self.active_requests.clear()
        self._response_channel.clear()
        self._pending_transfer_responses.clear()
        self._pending_response_terminations.clear()
        self._merged_transfer_flush = None
        self.request_accumulated.clear()
        self.control_requests.clear()
        self.waiting_queue = None
        self._pending_adp_dummy_request = None
        if self.dist.pp_size > 1:
            self.executed_batch_queue = None
            self.executed_batch_response_queue = None
        self._resources_released = True

    def register_torch_mem_fraction(self, fraction: Optional[float]) -> None:
        """Record this executor as an active memory-cap owner on its CUDA device."""
        with _TORCH_MEM_FRACTION_LOCK:
            self._torch_mem_fraction = fraction
            owners = _ACTIVE_TORCH_MEM_FRACTIONS.get(self.device_id)
            if fraction is None:
                if owners is not None:
                    owners.pop(self, None)
                    if not owners:
                        _ACTIVE_TORCH_MEM_FRACTIONS.pop(self.device_id, None)
                return
            if owners is None:
                owners = weakref.WeakKeyDictionary()
                _ACTIVE_TORCH_MEM_FRACTIONS[self.device_id] = owners
            owners[self] = fraction

    def raise_torch_mem_fraction_by_bytes(self, freed_bytes: int) -> None:
        """Raise the PyTorch per-process CUDA memory cap by ``freed_bytes``.

        Called right after KV-cache OOM borrowing unmaps non-PyTorch VMM chunks
        so PyTorch's caching allocator can actually allocate the newly freed
        device memory on the retry. Updates this executor's own cap entry and
        any later-registered owner entries on the same device under
        ``_TORCH_MEM_FRACTION_LOCK`` so shutdown cap hand-off stays consistent.
        """
        if freed_bytes <= 0:
            return
        with _TORCH_MEM_FRACTION_LOCK:
            if self._torch_mem_fraction is None:
                return
            if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
                return
            try:
                _, mem_total = torch.cuda.mem_get_info(self.device_id)
                if mem_total <= 0:
                    return
                delta = freed_bytes / mem_total
                current = torch.cuda.get_per_process_memory_fraction(
                    self.device_id)
                new_cap = min(1.0, current + delta)
                if not math.isclose(new_cap, current, rel_tol=0.0,
                                    abs_tol=1e-9):
                    torch.cuda.set_per_process_memory_fraction(
                        new_cap, device=self.device_id)
                owners = _ACTIVE_TORCH_MEM_FRACTIONS.get(self.device_id)
                if owners is not None:
                    seen_self = False
                    for owner in list(owners.keys()):
                        if owner is self:
                            seen_self = True
                        if seen_self:
                            updated = min(1.0, owners[owner] + delta)
                            owners[owner] = updated
                            owner._torch_mem_fraction = updated
                else:
                    self._torch_mem_fraction = min(
                        1.0, self._torch_mem_fraction + delta)
            except RuntimeError as exc:
                logger.warning(
                    "Failed to raise PyTorch CUDA memory fraction on device %s after KV borrow: %s",
                    self.device_id,
                    exc,
                )

    def _release_torch_mem_fraction(self) -> None:
        """Release this executor's memory-cap ownership on its CUDA device."""
        with _TORCH_MEM_FRACTION_LOCK:
            own_fraction = self._torch_mem_fraction
            self._torch_mem_fraction = None
            if own_fraction is None:
                return
            owners = _ACTIVE_TORCH_MEM_FRACTIONS.get(self.device_id)
            if owners is not None:
                owners.pop(self, None)
                if not owners:
                    _ACTIVE_TORCH_MEM_FRACTIONS.pop(self.device_id, None)
            remaining_caps = list(owners.values()) if owners else []
            if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
                return
            try:
                current = torch.cuda.get_per_process_memory_fraction(
                    self.device_id)
                if remaining_caps:
                    if math.isclose(current,
                                    own_fraction,
                                    rel_tol=0.0,
                                    abs_tol=1e-6):
                        target = min(remaining_caps)
                        if not math.isclose(
                                current, target, rel_tol=0.0, abs_tol=1e-6):
                            torch.cuda.set_per_process_memory_fraction(
                                target, device=self.device_id)
                elif math.isclose(current,
                                  own_fraction,
                                  rel_tol=0.0,
                                  abs_tol=1e-6):
                    torch.cuda.set_per_process_memory_fraction(
                        1.0, device=self.device_id)
            except RuntimeError as exc:
                logger.warning(
                    "Failed to restore PyTorch CUDA memory fraction on device %s: %s",
                    self.device_id,
                    exc,
                )

    def shutdown(self) -> None:
        """Finally close the executor; closed executors cannot be rebound."""
        if self._closed:
            # A donor whose earlier retirement failed is retried here.
            self._retire_store_host_donor()
            return
        # Capture model owners before any rank-local shutdown step can fail;
        # outer workers still need them for an all-rank unsafe preflight.
        terminal_engines = list(getattr(self, "_terminal_model_engines", ()))
        for engine in (self.model_engine, self.draft_model_engine):
            if engine is not None and all(engine is not item
                                          for item in terminal_engines):
                terminal_engines.append(engine)
        self._terminal_model_engines = tuple(terminal_engines)
        if not self._resources_released:
            if not self._release_execution_resources(
                    release_model_owned_graphs=True):
                return
        else:
            self._retire_store_host_donor()
            for engine in self._terminal_model_engines:
                engine.release_executor_resources(
                    release_model_owned_graphs=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            # Sizing finished, but serving did not acquire the borrowed observer.
            args = getattr(self, "llm_args", None)
            observer = getattr(args, "extra_resource_managers", {}).get(
                ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
            if isinstance(observer, KVCacheCompressionManager):
                from ..kv_cache_compression.runtime import \
                    release_compression_manager
                release_compression_manager(observer)
        if self._torch_mem_fraction is not None:
            self._release_torch_mem_fraction()
        self._closed = True
        _LIVE_EXECUTORS.discard(self)
        self._mm_encoder_reuse_cache = None
        # The snapshot above keeps the model owners reachable for the outer
        # worker's collective terminal cleanup.
        del self.model_engine
        if self.draft_model_engine is not None:
            del self.draft_model_engine

    def _retire_store_host_donor(self) -> None:
        """Retire the lent host memory; on failure keep the reference to retry."""
        if self.store_host_donor is None:
            return
        if getattr(self, "_kv_connector_failed", False):
            # A transfer the connector did not drain may still use the lent
            # memory; keep it registered until process exit, like the KV pools.
            return
        from .store_host_donor import close_active_donor
        if close_active_donor(self.store_host_donor):
            self.store_host_donor = None
        else:
            logger.error(
                "store_host_donor: retiring the lent host memory failed; it "
                "stays registered with the store")

    def _release_execution_resources(
            self,
            *,
            release_model_owned_graphs: bool = False,
            preserve_kv_cache_managers: bool = False) -> bool:
        """Stop execution and release GPU resources; retain model ownership."""
        if getattr(self, "_shutdown_runtime_complete", False):
            # A donor whose earlier retirement failed is retried here.
            self._retire_store_host_donor()
            # If an earlier release preserved KV cache managers and failed during
            # pool teardown, a subsequent non-preserved shutdown must still shut
            # down those preserved managers once before retrying pool cleanup.
            if (not preserve_kv_cache_managers
                    and getattr(self, "_kv_cache_managers_preserved", False)):
                self._shutdown_preserved_kv_cache_managers()
            return self._release_execution_pools()
        # Released whichever step below raises or returns early: a live
        # registration would keep the next executor in this process from
        # being monitored.
        try:
            node_server = getattr(self, "_openengine_node_server", None)
            if node_server is not None:
                node_server.close()
                self._openengine_node_server = None
            if self.worker_started:
                checkpoint = getattr(self, "checkpoint", None)
                if checkpoint is not None:
                    try:
                        checkpoint.close()
                    except TimeoutError:
                        logger.error(
                            "Checkpoint control has not retired; retaining engine "
                            "resources. The external supervisor must terminate the "
                            "entire worker job before retrying startup.")
                        raise
                self.executor_request_queue.enqueue_shutdown_request()
                self.shutdown_event.wait()
            if (self.enable_attention_dp
                    and self.kv_connector_manager is not None and
                    self.kv_connector_manager.get_pending_transfer_requests()):
                self._kv_connector_failed = True
            if self._kv_connector_failed:
                _failed_kv_connector_executors[id(self)] = self
                logger.error(
                    "KV connector failed; retaining DMA resources until "
                    "process exit. Process restart is required.")
            # Tear down any profile window an HTTP caller left open (i.e.
            # /start_profile without a matching /stop_profile).  Runs before the
            # hang-detector early return below so the leaked window is closed on
            # every shutdown path.  A no-op when the executor loop already
            # unwound its own profiling state.
            self._profile_manager.cleanup()
            if self.hang_detector is not None and self.hang_detector.detected():
                # Early return here to avoid waiting for hanging threads.
                # Since `on_detected` has sent the error message as response,
                # this worker will be asked to shutdown immediately.
                # Since the whole process will shutdown after this `shutdown` call,
                # All threads and memory pools will be freed properly.
                logger.error("Hang detected, shutting down immediately.")
                # Stop the relay thread and the native progress thread from
                # probing while the hang detector aborts MPI. A relay-thread probe
                # already in flight is not interrupted. Do not let the outer worker
                # enter model collectives on a broken rank set.
                self._pp_mpi_progress_stop.set()
                self._stop_mpi_progress_thread()
                self._terminal_model_engines = ()
                return False
            if self.worker_started:
                self.worker_thread.join()
            # Stop the executor-thread pinning's remask thread, which restores
            # the masks it changed.
            pin_stop = getattr(self, "_pin_remask_stop", None)
            if pin_stop is not None:
                pin_stop.set()
            if self.kv_connector_manager is not None and not self._kv_connector_failed:
                try:
                    drained = self.kv_connector_manager.shutdown() is not False
                    reason = "it did not drain its transfers"
                except KvCacheConnectorShutdownIncomplete as exc:
                    # The KV cache manager would free memory the connector still uses.
                    drained, reason = False, str(exc)
                if not drained:
                    # A transfer may still use the KV pools, so they must not be
                    # freed below.
                    self._kv_connector_failed = True
                    _failed_kv_connector_executors[id(self)] = self
                    logger.error(
                        f"KV connector shutdown incomplete ({reason}); retaining "
                        "DMA resources until process exit. Process restart is "
                        "required.")
            # The worker loop has exited; nothing in this process uses the
            # lent memory, so its registrations can be retired now.
            self._retire_store_host_donor()
            if self.dist.pp_size > 1 and self.worker_started:
                # The worker thread has exited, so no PP traffic needs progress.
                self._pp_mpi_progress_stop.set()
                self.executed_batch_queue.put(None)
                self.broadcast_sample_state_handler.join()
                # The relay thread exits through the sentinel without another
                # pump tick, so acknowledge the quiesce here; otherwise the exit
                # hook would wait out its full timeout.
                self._pp_mpi_progress_quiesced.set()
                self._stop_mpi_progress_thread()
            # Signal non-rank-0 sleep/wakeup listener threads to exit.  This runs
            # after the worker thread has joined, which guarantees that the non-rank-0
            # executor loops have already processed the shutdown broadcast and are
            # no longer driving NCCL, so the send cannot deadlock.
            self._shutdown_sleep_wakeup_listeners()
        finally:
            self._release_memory_monitor()
        encoder_launch_executor = getattr(self, "encoder_launch_executor", None)
        if encoder_launch_executor is not None:
            encoder_launch_executor.shutdown(wait=True)
            self.encoder_launch_executor = None

        # Stop the sampler's async worker, if it was used. A retried
        # release stops it only once.
        if not getattr(self, "_shutdown_sampler_complete", False):
            if (isinstance(self.sampler, AsyncWorkerMixin)
                    and self.sampler.async_worker_enabled()):
                self.sampler.async_worker_stop()
            self._shutdown_sampler_complete = True

        self.worker_started = False
        if self._kv_connector_failed:
            # Thread/listener cleanup above is safe. Graph destruction, device
            # synchronization and allocator teardown can touch DMA-owned memory
            # or hang on a failed device, so retain the whole execution state.
            return False
        hot_reload = getattr(self, "_forward_hot_reload", None)
        if hot_reload is not None and not getattr(hot_reload, "can_close",
                                                  lambda: True)():
            # An installation that failed mid-capture retains GPU state and
            # refuses close(); fail before MoERunner.clear_all_workspaces() so
            # workspaces referenced by live/retained graphs are not freed early.
            self._close_forward_hot_reload()
        if release_model_owned_graphs:
            # The C++ MoE runners are cached for the whole process and keep
            # their GPU workspaces between calls, so a later executor in the
            # same process would start with them still allocated. Release them
            # before the graphs below: a workspace captured into a graph's
            # memory pool must be freed while that pool still exists. They are
            # re-allocated on next use.
            from tensorrt_llm._torch.custom_ops.torch_custom_ops import \
                MoERunner
            MoERunner.clear_all_workspaces()
        if getattr(self, "_forward_hot_reload", None) is not None:
            self._close_forward_hot_reload()
        # Release CUDA graphs before resource managers free their GPU memory.
        # Resource managers (e.g. SuffixAutomatonManager) allocate GPU workspace
        # that is referenced by raw pointers inside captured CUDA graphs.  If
        # the workspace is freed first (and returned to the driver via
        # empty_cache), the subsequent CUDA graph teardown can trigger a
        # device-wide cudaErrorIllegalAddress when the driver touches metadata
        # for the now-freed memory regions.
        #
        # When preserving KV cache managers, release any CUDA-graph padding
        # dummy requests BEFORE engine.release_executor_resources() calls
        # runner.clear() -> reset_padding_dummies() (which drops the runner's
        # dict entries without freeing their KV cache allocations).
        if preserve_kv_cache_managers and self.resource_manager is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            for runner in self._sleep_graph_runners():
                runner.release_padding_dummies(self.resource_manager)
        for engine in (self.model_engine, self.draft_model_engine):
            if engine is not None:
                engine.release_executor_resources(
                    release_model_owned_graphs=release_model_owned_graphs)
        # Ensure graph destruction has fully completed on device before
        # resource managers start freeing GPU-backed workspaces.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # The guided decoders keep the native fill's threads until the process exits unless released here; captured
        # host functions would otherwise keep their factories alive.
        for guided in (getattr(self, "guided_decoder", None),
                       getattr(self, "capturable_guided_decoder", None)):
            if guided is not None:
                guided.close()
        if self.kv_cache_transceiver is not None:
            self.kv_cache_transceiver.prepare_shutdown()
        if self.resource_manager is not None:
            key = ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
            compression = self.resource_manager.resource_managers.get(key)
            if compression is not None:
                from ..kv_cache_compression.runtime import \
                    release_compression_manager
                profile = None if release_model_owned_graphs else self.llm_args
                release_compression_manager(compression, profiling_args=profile)
                del self.resource_manager.resource_managers[key]
            if preserve_kv_cache_managers:
                preserved_types = (
                    ResourceManagerType.KV_CACHE_MANAGER,
                    ResourceManagerType.DRAFT_KV_CACHE_MANAGER,
                    ResourceManagerType.CROSS_KV_CACHE_MANAGER,
                )
                managers_to_shutdown = [
                    manager for manager_type, manager in
                    self.resource_manager.resource_managers.items()
                    if manager_type not in preserved_types
                ]
            else:
                managers_to_shutdown = self.resource_manager.resource_managers.values(
                )
            self._shutdown_resource_managers(managers_to_shutdown)
        if self.kv_cache_transceiver is not None:
            # Backends that defer deregistration release it after the pools.
            self.kv_cache_transceiver.shutdown()
        # Retry a later failure without repeating request publication, graph
        # release, or resource-manager shutdown.
        self._kv_cache_managers_preserved = bool(
            preserve_kv_cache_managers and self.resource_manager is not None)
        self._shutdown_runtime_complete = True
        return self._release_execution_pools()

    def _shutdown_preserved_kv_cache_managers(self) -> None:
        """Shut down KV cache managers left alive by an earlier preserved release."""
        self._kv_cache_managers_preserved = False
        if self.resource_manager is None:
            return
        preserved_types = (
            ResourceManagerType.KV_CACHE_MANAGER,
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER,
            ResourceManagerType.CROSS_KV_CACHE_MANAGER,
        )
        preserved = [
            self.resource_manager.resource_managers.get(manager_type)
            for manager_type in preserved_types
        ]
        self._shutdown_resource_managers(preserved)

    def _close_forward_hot_reload(self) -> None:
        """Close candidate owners before model graphs/cache managers are destroyed."""
        control = getattr(self, "_forward_hot_reload", None)
        if control is None:
            return
        try:
            control.close()
        except BaseException:
            # Failed device work may still reference graph-backed resources.
            _failed_forward_hot_reload_executors[id(self)] = self
            raise
        _failed_forward_hot_reload_executors.pop(id(self), None)
        getattr(self, "_control_handlers", {}).pop(CONTROL_HANDLER, None)
        self._forward_hot_reload = None

    def _run_forward_hot_reload_safe_point(self,
                                           control_id: Optional[str]) -> None:
        self._synchronize_forward_hot_reload()
        self._forward_hot_reload.execute_safe_point(control_id or "")

    @staticmethod
    def _shutdown_resource_managers(managers) -> None:
        """Shut the resource managers down, out of the memory monitor first.

        A manager is dropped from the monitor before it frees its memory, so
        the reading that closes the startup step doing the release (the KV
        sizing pass's, for its temporary pool) no longer counts it. A KV cache
        manager V1 keeps reporting the bytes it allocated after its shutdown.
        """
        for manager in managers:
            if manager:
                monitor_providers.unregister_providers_of(manager)
                manager.shutdown()

    def _release_execution_pools(self) -> bool:
        if self.virtual_memory_pools is not None:
            keys = list(self.virtual_memory_pools.keys())
            for key in keys:
                del self.virtual_memory_pools[key]
        if self.dwdp_manager is not None:
            self.dwdp_manager.__exit__(None, None, None)
            self.dwdp_manager = None
        if self.dense_dwdp_manager is not None:
            self.dense_dwdp_manager.__exit__(None, None, None)
            self.dense_dwdp_manager = None
        # Released in full: the next release, after a rebind or of resources a
        # failed rebind bound, starts over.
        self._kv_cache_managers_preserved = False
        self._shutdown_runtime_complete = False
        self._shutdown_sampler_complete = False
        return True

    def terminal_cleanup(self, *, local_safe: bool = True) -> None:
        """Collectively release model resources after all worker threads stop.

        Every rank first completes local graph preparation for every engine,
        then participates in every manager preflight/collective in the same
        order. Rank-local model and FC12 cache release happens only afterwards.
        """
        engines = getattr(self, "_terminal_model_engines", ())
        if not engines:
            return
        # A failed or undrained KV connector may still DMA into memory the
        # graphs and pools use: vote unsafe, but still join the collectives so
        # peer ranks do not hang.
        local_safe = bool(local_safe) and not getattr(
            self, "_kv_connector_failed", False)

        prepare_errors = []
        if local_safe:
            for engine in engines:
                try:
                    engine.prepare_cleanup()
                except BaseException as error:
                    prepare_errors.append(error)

        collective_errors = []
        collective_safe = bool(local_safe and not prepare_errors)
        for engine in engines:
            try:
                manager_safe = engine.shutdown_moe_load_balancer(
                    local_safe=collective_safe)
            except BaseException as error:
                collective_errors.append(error)
                collective_safe = False
            else:
                collective_safe = collective_safe and manager_safe

        if prepare_errors:
            raise prepare_errors[0]
        if collective_errors:
            raise collective_errors[0]
        if not collective_safe:
            raise RuntimeError(
                "MoE load-balancer collective shutdown was not safe on every rank"
            )

        local_errors = []
        for engine in engines:
            try:
                engine.finish_cleanup()
            except BaseException as error:
                local_errors.append(error)

        # FC12 runners are rank-local and may be released only after every
        # model-owned collective resource has been closed.
        try:
            self.release_rank_local_caches()
        except BaseException as error:
            local_errors.append(error)

        if local_errors:
            raise local_errors[0]
        self._terminal_model_engines = ()

    def local_cleanup(self) -> None:
        """Rank-local teardown for executors without collective EP resources.

        Drops the terminal model snapshot so the engines release their model
        state through their own finalizers, as before collective cleanup.
        """
        try:
            self.release_rank_local_caches()
        finally:
            self._terminal_model_engines = ()

    def release_rank_local_caches(self) -> None:
        """Release rank-local caches and, when no executor stays live, process-wide caches."""
        device = self.execution_stream.device
        device_index = device.index if hasattr(device, "index") else int(device)
        stream_handle = int(self.execution_stream.cuda_stream)

        shared_fc12 = sys.modules.get(
            "tensorrt_llm._torch.moe.kernels.megamoe_shared_fc12")
        if shared_fc12 is not None:
            shared_fc12.release_shared_fc12_cache(
                device_index,
                stream_handle=stream_handle,
            )

        csa2_mod = sys.modules.get(
            "tensorrt_llm._torch.attention.backends.sparse.csa2.module")
        if csa2_mod is not None:
            csa2_mod.release_o_a_input_workspaces(device_index=device_index)

        if not has_live_py_executors():
            shared_expert = sys.modules.get(
                "tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert")
            if shared_expert is not None:
                shared_expert.release_shared_activation_buffers()

            for hook in list(_PROCESS_CACHE_RELEASE_HOOKS):
                hook()

    def can_enqueue_requests(self) -> bool:
        """
        Indicates if the current process is allowed to enqueue requests
        """
        return self.executor_request_queue.can_enqueue_request()

    def _can_enqueue_cancellation(self) -> bool:
        """Keep existing-work cancellation open during a sleep drain."""
        return self.executor_request_queue.can_enqueue_cancellation()

    def begin_sleep_transition(self, tags: list[ExecutorMemoryType]) -> None:
        self.validate_sleep_tags(tags)
        self.executor_request_queue.begin_sleep_transition(tag.value
                                                           for tag in tags)

    def validate_sleep_tags(self, tags: list[ExecutorMemoryType]) -> None:
        """Reject KV sleep while external consumers can access native V2 pools.

        Args:
            tags: Runtime memory components requested for release.
        """
        if ExecutorMemoryType.KV_CACHE not in tags or not self._kv_memory_resources(
        ):
            return
        if any(
                isinstance(manager, (KVCacheManager, BaseMambaCacheManager))
                and not isinstance(manager, KVCacheManagerV2) for manager in
                self.resource_manager.resource_managers.values()):
            raise ValueError(
                "KV_CACHE sleep with mixed V1/V2 managers is not supported. "
                "Exclude KV_CACHE or select a uniform supported manager configuration."
            )
        if self.kv_cache_transceiver is not None:
            raise NotImplementedError(
                "Sleep of registered V2 KV cache requires remote "
                "memory re-registration, which is not supported. "
                "Exclude KV_CACHE when using a cache transceiver.")
        if self._kv_connector_moves_kv:
            raise NotImplementedError(
                "V2 KV cache sleep with a KV-moving connector requires "
                "connector memory re-registration, which is not supported. "
                "Exclude KV_CACHE when using a KV-moving connector.")

    def _kv_memory_resources(self) -> list[KVCacheManagerV2]:
        managers: list[KVCacheManagerV2] = []
        for manager in self.resource_manager.resource_managers.values():
            if isinstance(manager, KVCacheManagerV2) and not any(
                    manager is existing for existing in managers):
                managers.append(manager)
        return managers

    def validate_sleep_config(self, tags: list[ExecutorMemoryType]) -> None:
        """Validate this rank's native KV ownership for any release mode.

        Args:
            tags: Normalized tags selected for release.

        Raises:
            ValueError: A selected KV manager has unsupported ownership or
                tiers, or a selected weights tag would not release the expert
                weights adaptive EPLB moved into MNNVL memory.
        """
        moved = [
            tag.value for tag, engine in (
                (ExecutorMemoryType.MODEL_WEIGHTS_MAIN, "model_engine"),
                (ExecutorMemoryType.MODEL_WEIGHTS_DRAFT, "draft_model_engine"),
            ) if tag in tags and self._has_adaptive_eplb_blocks(engine)
        ]
        if moved:
            raise ValueError(
                f"Invalid sleep configuration: {moved} cannot sleep with adaptive "
                "EPLB, which moved the model's expert weights into MNNVL memory "
                "outside the weights memory tag, so the sleep would not release "
                "them. Exclude the weights tags or drop "
                "moe_config.load_balancer.")
        if ExecutorMemoryType.KV_CACHE not in tags:
            return
        mode = self.llm_args.sleep_config.restore_modes[
            ExecutorMemoryType.KV_CACHE]
        errors = []
        for manager in self._kv_memory_resources():
            try:
                manager.validate_sleep_config(mode)
            except ValueError as error:
                errors.append(str(error))
        if errors:
            raise ValueError("Invalid sleep configuration: " +
                             "; ".join(errors))

    def _has_adaptive_eplb_blocks(self, engine: str) -> bool:
        """Whether a module of the model of engine ``engine`` holds an adaptive
        EPLB block (``adaptive_eplb_block``): its slot planes live there."""
        model = getattr(getattr(self, engine, None), "model", None)
        if model is None:
            return False
        return any(
            getattr(module, "adaptive_eplb_block", None) is not None
            for module in model.modules())

    def validate_memory_release(self, tags: list[ExecutorMemoryType]) -> None:
        """Run non-mutating capacity checks inside the drained control barrier.

        Args:
            tags: Normalized tags selected for release.

        Raises:
            ValueError: Native KV capacity preflight fails.
            RuntimeError: Native ownership or memory state is invalid.
        """
        if ExecutorMemoryType.KV_CACHE not in tags:
            return
        mode = self.llm_args.sleep_config.restore_modes[
            ExecutorMemoryType.KV_CACHE]
        for manager in self._kv_memory_resources():
            retiring = set()
            for runner in self._sleep_graph_runners():
                retiring.update(
                    runner.retiring_padding_ids(self.resource_manager, manager))
            manager.validate_memory_release(mode, retiring_padding_ids=retiring)

    def _sleep_graph_runners(self) -> list[CUDAGraphRunner]:
        runners = []
        for engine in (getattr(self, "model_engine",
                               None), getattr(self, "draft_model_engine",
                                              None)):
            runner = getattr(engine, "cuda_graph_runner", None)
            if runner is not None and not any(runner is saved
                                              for saved in runners):
                runners.append(runner)
        return runners

    def _release_sleep_internal_caches(self) -> None:
        """Retire internal requests while retaining graph-facing storage.

        The caller holds the drained control barrier. Failure leaves admission
        closed; no partially released request is safe for inference.
        """
        torch.cuda.synchronize()
        self._sleep_padding_dummies = []
        self._sleep_guard_managers = []
        for runner in self._sleep_graph_runners():
            variants = runner.release_padding_dummies(self.resource_manager)
            self._sleep_padding_dummies.append((runner, variants))
        for manager in self._kv_memory_resources():
            if manager.release_guard_page_for_sleep():
                self._sleep_guard_managers.append(manager)

    def _restore_sleep_internal_caches(self) -> None:
        """Rebuild prior internal requests before the rank can acknowledge wake.

        Raises:
            RuntimeError: Required internal resources could not be recreated.
                Existing all-rank controls must keep admission closed.
        """
        for manager in self._sleep_guard_managers:
            manager.restore_guard_page_after_sleep()
        for runner, variants in self._sleep_padding_dummies:
            runner.restore_padding_dummies(self.resource_manager, variants)
        # Do not add a collective here: MPI can execute the leader's local
        # operation before dispatching peer commits. Group ACKs gate admission.
        torch.cuda.synchronize()
        self._sleep_guard_managers.clear()
        self._sleep_padding_dummies.clear()

    def release_memory(self, tags: tuple[str, ...]) -> None:
        """Release native KV pools before tagged auxiliary buffers, while drained.

        The control caller owns manager access while the executor loop waits on
        control_action_done: the rank-0 worker, MPI peer listener, or Ray actor.
        Keep the loop parked until the call and any local rollback finish.
        Exclusive access does not permit thread-affine external consumers to
        migrate threads; those consumers remain unsupported for KV sleep.

        Args:
            tags: Normalized runtime tag values selected for release.

        Raises:
            MemoryReleaseAbortedError: Local execution recovered; a changed reuse
                epoch still requires distributed failure handling.
            Exception: Release or rollback failed; admission must remain closed.
        """
        from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError

        new_tags = set(ExecutorMemoryType(tag)
                       for tag in tags) - self._sleeping_memory_tags
        self._sleeping_memory_tags.update(new_tags)
        self._notify_graph_runners_of_memory_change(new_tags)
        if ExecutorMemoryType.KV_CACHE in new_tags and self._kv_memory_resources(
        ):
            self._release_sleep_internal_caches()
            mode = self.llm_args.sleep_config.restore_modes[
                ExecutorMemoryType.KV_CACHE]
            released = []
            route_capture = getattr(getattr(self, "model_engine", None),
                                    "route_capture", None)
            try:
                for manager in self._kv_memory_resources():
                    if route_capture is not None and manager is self.kv_cache_manager:
                        manager.release_memory(
                            mode, on_cleared=route_capture.clear_shared)
                    else:
                        manager.release_memory(mode)
                    released.append(manager)
            except MemoryReleaseAbortedError as error:
                for manager in reversed(released):
                    manager.materialize_memory()
                self._restore_sleep_internal_caches()
                # Both discard and preserve can change prefix contents while releasing.
                if released:
                    error.reuse_state_changed = True
                self._sleeping_memory_tags.difference_update(new_tags)
                raise
        self._pp_rebalance_drain_iters = None

    def _notify_graph_runners_of_memory_change(
            self, tags: set[ExecutorMemoryType] | tuple[str, ...]) -> None:
        tag_set = {ExecutorMemoryType(t) for t in tags}
        engines = []
        if ExecutorMemoryType.MODEL_ENGINE_MAIN in tag_set:
            engines.append(getattr(self, "model_engine", None))
        if ExecutorMemoryType.MODEL_ENGINE_DRAFT in tag_set:
            engines.append(getattr(self, "draft_model_engine", None))
        for engine in engines:
            cgr = getattr(engine, "cuda_graph_runner", None)
            if cgr is not None and hasattr(cgr, "on_engine_memory_change"):
                cgr.on_engine_memory_change()

    def materialize_memory(self, tags: tuple[str, ...]) -> None:
        """Restore native KV pools after tagged auxiliary buffers are available.

        Use the same exclusive control-thread handoff as release_memory().
        The executor loop must remain parked until binding restoration finishes.

        Args:
            tags: Normalized runtime tag values selected for restoration.

        Raises:
            Exception: Backing or binding restoration failed. Keep admission closed.
        """
        self._notify_graph_runners_of_memory_change(tags)
        if (ExecutorMemoryType.KV_CACHE in tags
                and ExecutorMemoryType.KV_CACHE in self._sleeping_memory_tags
                and self._kv_memory_resources()):
            for manager in self._kv_memory_resources():
                manager.materialize_memory()
        remaining_tags = self._sleeping_memory_tags.difference(tags)
        # Speculative dummy creation can also write MODEL_ENGINE buffers.
        # A partial KV wake must wait until every tagged dependency is usable.
        if not remaining_tags and (self._sleep_guard_managers
                                   or self._sleep_padding_dummies):
            self._restore_sleep_internal_caches()
        self._sleeping_memory_tags.difference_update(tags)

    def complete_sleep_transition(self) -> None:
        self.executor_request_queue.complete_sleep_transition()

    def abort_sleep_transition(self) -> None:
        self.executor_request_queue.abort_sleep_transition()

    def begin_wakeup_transition(self, tags: list[ExecutorMemoryType]) -> None:
        self.executor_request_queue.begin_wakeup_transition(tag.value
                                                            for tag in tags)

    def complete_wakeup_transition(self) -> None:
        self.executor_request_queue.complete_wakeup_transition()

    def abort_wakeup_transition(self) -> None:
        self.executor_request_queue.abort_wakeup_transition()

    def fail_sleep_wakeup_transition(self) -> None:
        self._sleeping_memory_tags.update(ExecutorMemoryType)
        self._pp_rebalance_drain_iters = None
        self.executor_request_queue.fail_sleep_wakeup_transition()

    def get_memory_status(self) -> dict[str, object]:
        state, parked_tags, failure_reason = self.executor_request_queue.get_memory_status(
        )
        return {
            "state": state.value,
            "parked_tags": sorted(parked_tags),
            "failure_reason": failure_reason,
        }

    def get_request_admission_state(self) -> RequestAdmissionState:
        return self.executor_request_queue.get_admission_state()

    def can_shutdown(self) -> bool:
        return self.executor_request_queue.can_enqueue_control_request()

    @staticmethod
    def _overlay_pending_rank_observations(latest_stats: list,
                                           pending: dict) -> None:
        if not pending:
            return
        for index in range(len(latest_stats) - 1, -1, -1):
            entry = latest_stats[index]
            if isinstance(entry, str):
                row = json.loads(entry)
            elif isinstance(entry, IterationStatsRecord):
                if (entry.attention_dp_rank or 0) not in pending:
                    continue
                row = entry.to_dict()
            else:
                continue
            fields = pending.pop(row.get("attentionDpRank", 0), None)
            if fields is not None:
                row.update(fields)
                latest_stats[index] = ("per_rank_dict", row)
            if not pending:
                break

    def _peek_iteration_stats_with_heartbeat_tail(self):
        """Return (snapshot, replaceable_heartbeat_tail_count, raw_entries) without draining."""
        if not self.enable_iter_perf_stats:
            return [], 0, []

        with self.stats_lock:
            raw_entries = list(self.stats)
            latest_stats = list(raw_entries)
            pending = dict(self._pending_rank_observations)
            previous = getattr(self, "_idle_heartbeat_rows", ())
            count = len(previous)
            hb_tail = (count if count and len(latest_stats) >= count and all(
                kept is row
                for kept, row in zip(latest_stats[-count:], previous)) else 0)
        PyExecutor._overlay_pending_rank_observations(latest_stats, pending)
        return latest_stats, hb_tail, raw_entries

    def peek_latest_iteration_stats(self):
        """Return a non-destructive snapshot of buffered iteration stats."""
        latest_stats, _, _ = PyExecutor._peek_iteration_stats_with_heartbeat_tail(
            self)
        return latest_stats

    def _drain_iteration_stats_with_raw_entries(self):
        """Drain buffered iteration stats and return (overlaid_rows, raw_entries)."""
        if not self.enable_iter_perf_stats:
            return [], []

        with self.stats_lock:
            raw_entries, self.stats = self.stats, []
            latest_stats = list(raw_entries)
            pending = self._pending_rank_observations
            PyExecutor._overlay_pending_rank_observations(latest_stats, pending)
        return latest_stats, raw_entries

    def get_latest_iteration_stats(self):
        """
        Returns the per-iterations statistics computed since last call to this method.
        Includes the bounded iteration history and the latest changed snapshot per rank.
        """
        latest_stats, _ = PyExecutor._drain_iteration_stats_with_raw_entries(
            self)
        return latest_stats

    def _read_kv_cache_capacity(self) -> dict:
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)

        block_counts = getattr(type(kv_cache_manager),
                               "get_primary_block_counts", None)
        if callable(block_counts):
            _, max_num_blocks = block_counts(kv_cache_manager)
            tokens_per_block = kv_cache_manager.capacity_tokens_per_block
        else:
            kv_stats = kv_cache_manager.get_kv_cache_stats()
            max_num_blocks = getattr(kv_stats, "max_num_blocks", 0)
            tokens_per_block = getattr(kv_stats, "tokens_per_block", 0)
        if not max_num_blocks:
            max_num_blocks = getattr(kv_cache_manager, "blocks_in_primary_pool",
                                     0)
        if not max_num_blocks:
            resource_count = kv_cache_manager.get_max_resource_count()
            max_num_blocks = (resource_count
                              if isinstance(resource_count, int) else 0)
        if not tokens_per_block:
            tokens_per_block = getattr(kv_cache_manager, "tokens_per_block", 0)

        if not max_num_blocks or not tokens_per_block:
            return {}

        max_num_blocks = int(max_num_blocks)
        tokens_per_block = int(tokens_per_block)
        capacity = {
            "maxNumBlocks": max_num_blocks,
            "tokensPerBlock": tokens_per_block,
            "maxNumTokens": max_num_blocks * tokens_per_block,
        }
        if getattr(kv_cache_manager, "streaming_kv_events_enabled",
                   False) is True:
            capacity["kvEventsEnabled"] = True
        return capacity

    def get_kv_cache_capacity(self) -> dict:
        """Return the latest scheduler-owned primary KV capacity."""
        return self._kv_cache_capacity.copy()

    def get_openengine_discovery(self) -> dict:
        """Return immutable-at-startup OpenEngine node and publisher discovery."""
        return self._openengine_discovery

    def get_kv_cache_load(self) -> dict:
        """Return the scheduler-owned KV load snapshot.

        Control-plane callers can execute on RPC threads. They must never query
        the single-threaded cache manager directly.
        """
        return self._kv_load_tracker.snapshot

    def get_latest_kv_cache_events(self):
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if not self.enable_kv_cache_events:
            return []

        events = kv_cache_manager.get_latest_events(0)
        return events

    def wait_shutdown(self):
        self.shutdown_event.wait()

    @property
    def execution_error(self) -> BaseException | None:
        """Return the terminal error, which may be known before response publication ends."""
        return self._event_loop_error if self._event_loop_error is not None else self._fatal_error

    def enqueue_request(
            self,
            request: ExecutorRequest,
            result_wait_queue: "Optional[ActorHandle]" = None) -> int:
        """
        Enqueue a new request.
        """
        self._check_benchmark_schedule_request(request)
        waiter = None if result_wait_queue is None else (self._response_channel,
                                                         result_wait_queue)
        return self.executor_request_queue.enqueue_request(request,
                                                           waiter=waiter)

    def set_resource_governor_queue(self, queue):
        """Swap the queue used by ResourceGovernor.

        ``queue`` is an IpcQueue (multi-process / proxy path) or an
        IntraProcessQueue (single-process / BaseWorker path). The resource
        governor enablement flag must already have been established during
        construction before the worker thread starts.
        """
        self._resource_governor_queue = queue

    def set_gather_responses(self, gather_all_responses):
        self.gather_all_responses = gather_all_responses

    @property
    def should_stop_processing(self) -> bool:
        return self.is_shutdown and len(self.active_requests) == 0 and \
            len(self.waiting_queue) == 0 and not self._has_pending_connector_transfers() and \
            not self._has_pending_native_sends() and \
            not self.disagg.has_retiring_gen_receives and \
            not self._has_pending_context_retirement()

    def _sync_context_intake(
            self,
            idle: bool,
            fetch_needed: bool = False) -> tuple[bool, Optional[int]]:
        """Agree on shutdown before rank zero can block on an empty queue.

        Return a shared idle decision and a queue hint. A due owner vote,
        bounded vote wait, or transfer-poll wait needs an empty-queue fetch.
        """
        fatal = self._fatal_error is not None
        sends = self.async_transfer_manager.requests_in_transfer()
        expired = self.is_shutdown and any(req.py_kv_transfer_timed_out
                                           for req in sends.values())
        queue = self.executor_request_queue
        queued = self.dist.rank == 0 and bool(self.request_accumulated
                                              or queue.get_request_queue_size())
        can_hint = (queue.batch_wait_timeout_ms == 0
                    and not self.request_broadcaster.sync_clock
                    and not fetch_needed)
        votes = self._context_votes(fatal, bool(sends), expired, queued,
                                    can_hint, idle)
        failures, pending, timeouts, arrivals, hints, idle_ranks = zip(*votes)
        self._context_sends_pending = any(pending)
        if any(timeouts):
            # A session that failed to start on a peer cannot win the
            # transceiver's retirement vote. Escalate through the executor's
            # crash path without unpinning potentially live source blocks.
            owners = self.dist.tp_cp_allgather(sorted(sends))
            if any(ids != owners[0] for ids in owners):
                raise RuntimeError(
                    "Timed-out context sends differ across ranks at shutdown")
        if any(failures):
            if not fatal:
                message = "Fatal error on another context rank"
                self._fatal_error = RuntimeError(message)
                self._handle_errors(message, charge_budget=False)
            # The drain can replace the snapshotted queue with a sentinel.
            return False, None
        return all(idle_ranks), int(any(arrivals)) if all(hints) else None

    def _has_pending_context_retirement(self) -> bool:
        """Keep qualified source retirement live after the logical result leaves.

        Returns:
            Whether a source claim still awaits TP-agreed retirement. All
            qualified cleanup paths retain these claims until group settlement.
        """
        transfers = getattr(self, "async_transfer_manager", None)
        return (getattr(self, "kv_cache_transceiver", None) is not None
                and transfers is not None and any(
                    self.disagg.supports_logical_context_cancellation(req)
                    for req in transfers.requests_in_transfer().values()))

    def _has_pending_connector_transfers(self) -> bool:
        connector = getattr(self, "kv_connector_manager", None)
        if connector is None:
            return False
        if self.enable_attention_dp:
            # Fleet-wide snapshot from the routing allgather; a rank-local
            # decision here can strand peers in request broadcast or shutdown.
            return self._kv_connector_has_pending
        transfers = getattr(self, "async_transfer_manager", None)
        return (connector.has_pending_loads()
                or (transfers is not None
                    and transfers.has_any_inflight_requests()))

    def _has_pending_native_sends(self) -> bool:
        # An optimized context worker can publish a handoff before the next
        # forward fails. Its idle batches still poll TP/CP send progress.
        if getattr(self, "kv_connector_manager", None) is not None:
            return False
        if self.dist.world_size != 1:
            return self._context_sends_pending
        transfers = getattr(self, "async_transfer_manager", None)
        return transfers is not None and transfers.has_any_inflight_requests()

    # ------------------------------------------------------------------
    # TLLM_EXECUTOR_STAGE_TIMING=1: coarse wall / thread-CPU stage timers of the
    # overlap loop, logged every 500 passes on the first and last rank (dev
    # diagnostic for host-bound disaggregated loops; off unless set).
    def _stage_begin(self) -> None:
        if not self._stage_timing:
            return
        self._stage_pass_t0 = self._stage_t = time.perf_counter()
        self._stage_cpu0 = time.thread_time()

    def _stage_mark(self, name: str) -> None:
        if not self._stage_timing:
            return
        now = time.perf_counter()
        self._stage_acc[name] = self._stage_acc.get(name,
                                                    0.0) + (now - self._stage_t)
        self._stage_t = now

    def _stage_end(self, busy: bool) -> None:
        if not self._stage_timing:
            return
        now = time.perf_counter()
        self._stage_acc["wall"] = self._stage_acc.get(
            "wall", 0.0) + (now - self._stage_pass_t0)
        self._stage_acc["thread_cpu"] = self._stage_acc.get(
            "thread_cpu", 0.0) + (time.thread_time() - self._stage_cpu0)
        self._stage_n += 1
        self._stage_busy += int(bool(busy))
        if self._stage_n % 500 == 0:
            rank = getattr(self.dist, "rank", 0)
            world = getattr(self.dist, "world_size", 1)
            if rank in (0, world - 1):
                parts = " ".join(f"{k}={v * 1e3 / 500:.2f}"
                                 for k, v in self._stage_acc.items())
                logger.info(
                    f"EXECUTOR_STAGES rank={rank} iter={self.iter_counter} passes=500 "
                    f"busy={self._stage_busy} ms/pass: {parts}")
            self._stage_acc = {}
            self._stage_busy = 0

    @contextmanager
    def _profiler(self):
        """Per-iteration profile bookkeeping driver.

        Forwards to ``PyExecutorProfileManager.profile_step``; see
        ``profiling.py`` for the full state machine. Kept as a method
        on ``PyExecutor`` so the executor loop's ``with self._profiler()``
        call site is unchanged.
        """
        with self._profile_manager.profile_step() as step:
            yield step

    def start_profile(self,
                      output_dir: Optional[str] = None,
                      num_steps: Optional[int] = None,
                      start_step: int = 0,
                      activities: Optional[List[str]] = None,
                      *,
                      with_stack: bool = False,
                      record_shapes: bool = True,
                      profile_memory: bool = False,
                      profile_prefix: Optional[str] = None) -> None:
        """Schedule an iteration-scoped profile window through the controller."""
        return self._profile_controller.start_profile(
            output_dir=output_dir,
            num_steps=num_steps,
            start_step=start_step,
            activities=activities,
            with_stack=with_stack,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            profile_prefix=profile_prefix,
        )

    def stop_profile(self) -> None:
        """Schedule the in-progress runtime profiling to stop on the
        next executor iteration.

        See ``ProfileController.stop_profile`` for details.
        """
        return self._profile_controller.stop_profile()

    def _broadcast_profile_start(self, config: Dict) -> None:
        self.executor_request_queue.enqueue_profile_start_request(config)

    def _broadcast_profile_stop(self) -> None:
        self.executor_request_queue.enqueue_profile_stop_request()

    def _apply_profile_start_config(self, config: Dict) -> None:
        """Apply a broadcasted profile-start config on this rank.

        Forwards to ``ProfileController.apply_start_config``.
        Kept on ``PyExecutor`` so ``_handle_special_queue_items`` and
        unit tests that patch this name continue to work unchanged.
        """
        return self._profile_controller.apply_start_config(config)

    def _apply_profile_stop_config(self) -> bool:
        """Apply a broadcasted profile-stop on this rank.

        Forwards to ``ProfileController.apply_stop_config``.

        Returns:
            ``True`` when a pending start was cancelled before it
            fired, ``False`` when a stop iteration was scheduled.
        """
        return self._profile_controller.apply_stop_config()

    # _wake_executor_loop_for_profile was previously used to enqueue a
    # sentinel cancel-request to unblock the idle executor loop.  It is
    # no longer needed: the profile-start / profile-stop broadcast
    # items (enqueued by start_profile/stop_profile on rank 0) land on
    # the same queue and already wake the fetch. The broadcast of those
    # items via RequestBroadcaster also synchronizes all ranks, so we
    # don't need a separate wake on non-zero ranks.

    def _get_init_iter_stats(self, num_new_active_requests,
                             new_active_requests_queue_latency_ms):
        stats = IterationStats()
        # Stamp iter at construction time so the JSON `iter` field identifies
        # the loop that CONSTRUCTED this batch. Under the overlap and PP
        # schedulers _process_iter_stats consumes this record in a later
        # loop, so stamping at consumption time (via self.iter_counter)
        # would mislabel the record by 1+ iterations.
        stats.iter = self.iter_counter
        stats.timestamp = datetime.datetime.now().strftime(
            "%m-%d-%Y %H:%M:%S.%f")

        stats.num_new_active_requests = num_new_active_requests
        stats.num_active_requests = len(self.active_requests)
        stats.new_active_requests_queue_latency_ms = new_active_requests_queue_latency_ms
        stats.inflight_batching_stats = InflightBatchingStats()
        # staticBatchingStats is not used in pytorch path
        stats.static_batching_stats = StaticBatchingStats()

        # Create specdec_stats if speculative decoding is enabled
        # Either via spec_resource_manager or spec_config
        spec_resource_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        has_spec_config = self.model_engine.spec_config is not None

        if spec_resource_manager is not None or has_spec_config:
            stats.specdec_stats = SpecDecodingStats()
            # User-provided drafters may report latency only on some iterations.
            if self.drafter is not None and hasattr(self.drafter,
                                                    "last_draft_latency_ms"):
                setattr(self.drafter, "last_draft_latency_ms", 0.0)

        return stats

    def _init_iter_stats_if_sampled(
            self, num_new_active_requests: int) -> Optional[IterationStats]:
        """Create the IterationStats for the batch built in this iteration.

        Returns None when iteration stats are disabled or when this iteration
        is skipped by ``iter_perf_stats_interval``. A None ``iter_stats``
        makes the rest of the stats path (scheduled-batch counters, forward
        timing events, ``_process_iter_stats``) skip the batch.

        The decision only depends on ``iter_counter``, which advances in
        lockstep on all ranks, so Attention-DP ranks sample the same
        iterations and their stats payloads stay aligned.

        New requests only join the pending count here; the record takes it
        over once its batch is queued (_take_pending_new_active_requests).
        """
        if not self.enable_iter_perf_stats:
            return None
        self._pending_num_new_active_requests += num_new_active_requests
        if self.iter_counter % self.iter_perf_stats_interval != 0:
            return None
        return self._get_init_iter_stats(
            0, self._get_new_active_requests_queue_latency())

    def _take_pending_new_active_requests(
            self,
            iter_stats: Optional[IterationStats]) -> Optional[IterationStats]:
        """Move the pending new-request count into a queued batch's record."""
        if iter_stats is not None:
            iter_stats.num_new_active_requests = self._pending_num_new_active_requests
            self._pending_num_new_active_requests = 0
        return iter_stats

    def _should_flush_skipped_iter_stats(
            self, active_requests: List[LlmRequest]) -> bool:
        """Whether an unsampled batch must still emit a record.

        True when the batch left no active requests while counters from
        skipped iterations are pending. The executor goes idle after such a
        batch, so waiting for the next sampled iteration could hold those
        counters back indefinitely. Always False with an interval of 1, which
        keeps the default behavior unchanged. Also False under attention DP,
        where a rank-local drain record would misalign the ADP stats payloads.
        """
        return (self.iter_perf_stats_interval > 1
                and not self.enable_attention_dp and not active_requests
                and (self._pending_num_completed_requests > 0
                     or self._pending_num_new_active_requests > 0))

    @staticmethod
    def _is_stats_dummy_request(req) -> bool:
        return bool(getattr(req, "is_dummy", False))

    def _collect_scheduled_batch_stats(
            self, scheduled_batch: ScheduledRequests) -> ScheduledBatchStats:
        """Collect scheduled-batch counters before forward mutates requests."""
        filter_dummies = getattr(self, "enable_attention_dp", False)

        num_context_requests = 0
        num_ctx_tokens = 0
        num_ctx_kv_tokens = 0
        for req in scheduled_batch.context_requests:
            if filter_dummies and self._is_stats_dummy_request(req):
                continue
            num_context_requests += 1
            try:
                start = req.context_current_position
                chunk = req.context_chunk_size
            except RuntimeError:
                last_chunk = getattr(req, "py_last_context_chunk", None)
                if last_chunk is None or last_chunk[0] is None:
                    continue
                start, end = last_chunk
                chunk = end - start
            from .ced_replay import encoder_replay_tokens
            num_ctx_tokens += chunk + encoder_replay_tokens(req)
            num_ctx_kv_tokens += start

        num_gen_requests = 0
        num_gen_kv_tokens = 0
        for req in scheduled_batch.generation_requests:
            if filter_dummies and self._is_stats_dummy_request(req):
                continue
            num_gen_requests += 1
            try:
                num_gen_kv_tokens += req.get_num_tokens(0)
            except RuntimeError:
                pass

        num_paused_requests = 0
        paused_requests = (scheduled_batch.paused_requests +
                           scheduled_batch.recompute_paused_requests)
        for req in paused_requests:
            if filter_dummies and self._is_stats_dummy_request(req):
                continue
            num_paused_requests += 1

        return ScheduledBatchStats(
            num_ctx_requests=num_context_requests,
            num_ctx_tokens=num_ctx_tokens,
            num_ctx_kv_tokens=num_ctx_kv_tokens,
            num_gen_requests=num_gen_requests,
            num_gen_kv_tokens=num_gen_kv_tokens,
            num_paused_requests=num_paused_requests,
        )

    def _populate_req_stats(
            self, finished_requests: List[LlmRequest],
            active_requests: List[LlmRequest],
            scheduled_requests: ScheduledRequests
    ) -> Optional[List[RequestStats]]:

        def get_req_stats(req: LlmRequest) -> RequestStats:
            req_stat = RequestStats()
            req_stat.id = req.request_id
            req_stat.context_prefill_position = req.context_current_position
            req_stat.num_generated_tokens = req.max_beam_num_tokens - req.orig_prompt_len
            req_stat.avg_num_decoded_tokens_per_iter = req.avg_decoded_tokens_per_iter
            req_stat.alloc_total_blocks_per_request = req.alloc_total_blocks
            req_stat.alloc_new_blocks_per_request = req.alloc_new_blocks
            req_stat.reused_blocks_per_request = req.reused_blocks
            req_stat.missed_blocks_per_request = req.missed_blocks
            req_stat.kv_cache_hit_rate_per_request = req.kv_cache_hit_rate
            req_stat.scheduled = (req in scheduled_requests.encoder_requests
                                  or req in scheduled_requests.context_requests
                                  or req
                                  in scheduled_requests.generation_requests)
            if req.llm_request_type == LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY or req.llm_request_type == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY:
                req_stat.dis_serving_stats = DisServingRequestStats()
                req_stat.dis_serving_stats.kv_cache_transfer_ms = req.kv_cache_transfer_time_ms
                req_stat.dis_serving_stats.kv_cache_size = req.kv_cache_size
            return req_stat

        def get_queued_req_stats(request_id: int) -> RequestStats:
            req_stat = RequestStats()
            req_stat.id = request_id
            req_stat.context_prefill_position = 0
            req_stat.num_generated_tokens = 0
            req_stat.avg_num_decoded_tokens_per_iter = 0
            req_stat.alloc_total_blocks_per_request = 0
            req_stat.alloc_new_blocks_per_request = 0
            req_stat.reused_blocks_per_request = 0
            req_stat.missed_blocks_per_request = 0
            req_stat.kv_cache_hit_rate_per_request = 0
            return req_stat

        req_stats = []
        for req in active_requests:
            req_stat = get_req_stats(req)
            req_stat.stage = req.stage
            req_stats.append(req_stat)

        for req in list(self.executor_request_queue.get_request_queue().queue):
            if isinstance(req, RequestQueueItem):
                req_stat = get_queued_req_stats(req.id)
                req_stat.stage = RequestStage.QUEUED
                req_stats.append(req_stat)

        for req in finished_requests:
            req_stat = get_req_stats(req)
            req_stat.stage = RequestStage.GENERATION_COMPLETE
            req_stats.append(req_stat)

        return req_stats

    def _update_iter_stats(
            self,
            stats,
            iter_latency_ms,
            num_completed_requests,
            scheduled_batch,
            micro_batch_id,
            scheduled_batch_stats: Optional[ScheduledBatchStats] = None,
            consume_deltas: bool = True,
            current_batch: Optional[ScheduledRequests] = None
    ) -> IterationStats:
        stats.iter_latency_ms = iter_latency_ms
        scheduled_batch_stats = (scheduled_batch_stats or ScheduledBatchStats())

        stats.num_queued_requests = self.executor_request_queue.get_request_queue_size(
        )
        stats.num_completed_requests = num_completed_requests
        stats.max_num_active_requests = self.max_num_active_requests

        if consume_deltas:
            self._last_gpu_mem_usage = self._gpu_mem_usage_sampler.get()
        stats.gpu_mem_usage = self._last_gpu_mem_usage
        stats.cpu_mem_usage = 0
        stats.pinned_mem_usage = 0

        # NOTE: stats.iter was stamped at construction time in
        # _get_init_iter_stats. Do NOT re-stamp here from self.iter_counter
        # — under the overlap and PP schedulers this method runs in a later
        # loop than the one that built the batch, so the live counter would
        # mislabel the record.

        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        kv_stats = kv_cache_manager.get_kv_cache_stats()
        kv_stats_to_save = KvCacheStats()
        kv_stats_to_save.max_num_blocks = kv_stats.max_num_blocks
        kv_stats_to_save.free_num_blocks = kv_stats.free_num_blocks
        kv_stats_to_save.used_num_blocks = kv_stats.used_num_blocks
        kv_stats_to_save.tokens_per_block = kv_stats.tokens_per_block
        kv_stats_to_save.alloc_total_blocks = kv_stats.alloc_total_blocks
        kv_stats_to_save.alloc_new_blocks = kv_stats.alloc_new_blocks
        kv_stats_to_save.reused_blocks = kv_stats.reused_blocks
        kv_stats_to_save.missed_blocks = kv_stats.missed_blocks
        kv_stats_to_save.cache_hit_rate = kv_stats.cache_hit_rate
        self._fill_kv_host_stats(kv_stats_to_save, kv_cache_manager,
                                 consume_deltas)
        stats.kv_cache_stats = kv_stats_to_save

        # Collect per-iteration stats (with deltas) at configured interval.
        # Between calls, C++ deltas accumulate so the reported values cover multiple iterations.
        # Key the interval on the record's construction iteration, not
        # the live counter: under the overlap and PP schedulers this runs
        # in a later loop, and with iter_perf_stats_interval > 1 only
        # sampled construction iterations reach this point, so a check on
        # the live counter could never match.
        # Guard: only fetch once per record iteration.
        # Queue-only snapshots pass consume_deltas=False: the C++ delta
        # fetch and the two cached fields below belong to measured
        # iterations and must not be consumed or cleared here.
        if consume_deltas:
            if (stats.iter % self._kv_iter_stats_interval == 0
                    and self._last_kv_iter_stats_fetch_iter != stats.iter):
                self._latest_kv_iter_stats = kv_cache_manager.get_iteration_stats(
                )
                self._last_kv_iter_stats_fetch_iter = stats.iter
            else:
                self._latest_kv_iter_stats = None

        rank_metrics = {
            "rank": self.dist.rank,
            "globalRank": self.global_rank,
            "batchIter": stats.iter,
            "gpuMemUsage": stats.gpu_mem_usage,
            "cpuMemUsage": stats.cpu_mem_usage,
            "pinnedMemUsage": stats.pinned_mem_usage,
        }
        rank_metrics["kvCacheStats"] = {
            "maxNumBlocks": kv_stats.max_num_blocks,
            "freeNumBlocks": kv_stats.free_num_blocks,
            "usedNumBlocks": kv_stats.used_num_blocks,
            "tokensPerBlock": kv_stats.tokens_per_block,
            "allocTotalBlocks": kv_stats.alloc_total_blocks,
            "allocNewBlocks": kv_stats.alloc_new_blocks,
            "reusedBlocks": kv_stats.reused_blocks,
            "missedBlocks": kv_stats.missed_blocks,
            "cacheHitRate": kv_stats.cache_hit_rate,
        }
        append_kv_cache_iteration_stats(rank_metrics,
                                        self._latest_kv_iter_stats)

        paused_requests = (scheduled_batch.paused_requests +
                           scheduled_batch.recompute_paused_requests)

        # Attention-DP may add dummy requests to keep ranks aligned during
        # distributed scheduling. CUDA graph padding can add dummies too.
        # Those placeholders are not user work, so count the request lists
        # with a filter instead of using the cached batch counters, which
        # include every scheduled item.
        if getattr(self, "enable_attention_dp", False):
            # The sum(...) scans are small and keep planner-facing metrics
            # from treating dummy requests as real load.
            num_context_requests = sum(
                1 for req in scheduled_batch.context_requests
                if not self._is_stats_dummy_request(req))
            num_gen_requests = sum(
                1 for req in scheduled_batch.generation_requests
                if not self._is_stats_dummy_request(req))
            num_paused_requests = sum(1 for req in paused_requests
                                      if not self._is_stats_dummy_request(req))
        else:
            num_context_requests = scheduled_batch.num_context_requests
            num_gen_requests = scheduled_batch.num_generation_requests
            num_paused_requests = len(paused_requests)
        num_context_requests = int(
            scheduled_batch_stats.num_ctx_requests if scheduled_batch_stats.
            num_ctx_requests is not None else num_context_requests)
        num_gen_requests = int(
            scheduled_batch_stats.num_gen_requests if scheduled_batch_stats.
            num_gen_requests is not None else num_gen_requests)
        num_paused_requests = int(
            scheduled_batch_stats.num_paused_requests if scheduled_batch_stats.
            num_paused_requests is not None else num_paused_requests)

        stats.inflight_batching_stats.num_context_requests = num_context_requests
        stats.inflight_batching_stats.num_gen_requests = num_gen_requests
        stats.inflight_batching_stats.num_scheduled_requests = (
            stats.inflight_batching_stats.num_context_requests +
            stats.inflight_batching_stats.num_gen_requests)
        stats.inflight_batching_stats.num_paused_requests = num_paused_requests
        # Queue-only snapshots keep the rank snapshot of the last measured
        # iteration: a new one would carry that iteration's KV deltas again.
        if consume_deltas:
            rank_metrics["numPausedRequests"] = num_paused_requests
            self._perf_metrics.collect_rank(rank_metrics,
                                            capture_iter=self.iter_counter)
        stats.inflight_batching_stats.avg_num_decoded_tokens_per_iter = 0
        stats.inflight_batching_stats.micro_batch_id = micro_batch_id

        if stats.specdec_stats is not None:
            total_draft_tokens = 0
            total_accepted_tokens = 0
            num_requests_with_draft = 0

            # Aggregate stats from all generation requests
            for req in scheduled_batch.generation_requests:
                # exclude attention dp dummy / CUDA Graph padding requests from AL calculation
                if getattr(req, 'is_dummy', False):
                    continue
                draft_len = getattr(req, 'num_draft_tokens', 0)
                py_draft_tokens = getattr(req, 'py_draft_tokens', None)
                py_num_accepted = getattr(req, 'py_num_accepted_draft_tokens',
                                          None)

                # Use py_draft_tokens length if num_draft_tokens is 0
                if draft_len == 0 and py_draft_tokens is not None:
                    # Count non-zero draft tokens
                    draft_len = sum(1 for t in py_draft_tokens if t != 0)

                if draft_len > 0:
                    total_draft_tokens += draft_len
                    accepted_tokens = py_num_accepted if py_num_accepted is not None else 0
                    total_accepted_tokens += accepted_tokens
                    num_requests_with_draft += 1

            stats.specdec_stats.num_draft_tokens = total_draft_tokens
            stats.specdec_stats.num_accepted_tokens = total_accepted_tokens
            stats.specdec_stats.num_requests_with_draft_tokens = num_requests_with_draft

            # Calculate acceptance length: average tokens produced per step for requests with draft tokens
            if num_requests_with_draft > 0:
                # acceptance_length = (total_accepted_tokens + num_requests_with_draft) / num_requests_with_draft
                # Each request produces 1 target token + accepted draft tokens per iteration
                stats.specdec_stats.acceptance_length = float(
                    total_accepted_tokens +
                    num_requests_with_draft) / float(num_requests_with_draft)
            else:
                stats.specdec_stats.acceptance_length = 0.0

            draft_latency_ms = 0.0
            if total_draft_tokens > 0:
                draft_latency_ms = float(
                    getattr(self.drafter, "last_draft_latency_ms", 0.0))
            stats.specdec_stats.iter_latency_ms = draft_latency_ms
            stats.specdec_stats.draft_overhead = (
                draft_latency_ms /
                iter_latency_ms if iter_latency_ms > 0.0 else 0.0)

        # Extra per-iteration request-aggregate counters attached to
        # inflight_batching_stats. These complement the existing
        # num_context_requests / num_gen_requests / num_ctx_tokens /
        # num_paused_requests members with token-weighted counts and
        # queue/paused KV accounting.
        stats.inflight_batching_stats.num_ctx_tokens = int(
            scheduled_batch_stats.num_ctx_tokens if scheduled_batch_stats.
            num_ctx_tokens is not None else stats.inflight_batching_stats.
            num_ctx_tokens)

        # Tokens read from prior state (prefix-cache hits and
        # previously-chunked tokens) summed across scheduled context
        # requests; complements num_ctx_tokens (tokens computed this
        # iteration). Read from py_last_context_chunk, a Python-side
        # cache set by _update_request_states before state mutation — it
        # stays valid after the request transitions to
        # GENERATION_IN_PROGRESS, unlike the C++ getContextChunkSize() /
        # getContextCurrentPosition() accessors that would raise
        # RuntimeError on a mutated request.
        num_ctx_kv_tokens = 0
        if scheduled_batch_stats.num_ctx_kv_tokens is not None:
            num_ctx_kv_tokens = int(scheduled_batch_stats.num_ctx_kv_tokens)
        else:
            ctx_chunk_tokens = 0
            for req in scheduled_batch.context_requests:
                if self._is_stats_dummy_request(req):
                    continue
                last_chunk = getattr(req, "py_last_context_chunk", None)
                if last_chunk is not None and last_chunk[0] is not None:
                    start, stop = last_chunk
                    num_ctx_kv_tokens += start
                    ctx_chunk_tokens += stop - start
                else:
                    try:
                        num_ctx_kv_tokens += \
                            req.context_current_position
                    except RuntimeError:
                        pass
            if scheduled_batch_stats.num_ctx_tokens is None:
                # Drain record of an unsampled batch (see _process_iter_stats).
                stats.inflight_batching_stats.num_ctx_tokens = ctx_chunk_tokens

        # Total KV context length (prompt + tokens generated so far)
        # summed across scheduled generation requests.
        num_gen_kv_tokens = 0
        if scheduled_batch_stats.num_gen_kv_tokens is not None:
            num_gen_kv_tokens = int(scheduled_batch_stats.num_gen_kv_tokens)
        else:
            for req in scheduled_batch.generation_requests:
                if self._is_stats_dummy_request(req):
                    continue
                try:
                    num_gen_kv_tokens += req.get_num_tokens(0)
                except RuntimeError:
                    pass

        # The ingress and pre-admission queues contain ExecutorRequests;
        # admitted requests waiting for a prefill slot are LlmRequests.
        # Replicated pre-admission work belongs to rank 0, while each ADP
        # rank contributes only its own admitted backlog to the stats fanout.
        num_queued_context_requests = 0
        num_queued_ctx_tokens = 0
        num_queued_gen_requests = 0
        num_queued_gen_kv_tokens = 0
        seen_queued_ids = set()
        canceled_ids = set(self.canceled_req_ids)
        waiting_load = None
        if not self.enable_attention_dp or self.dist.rank == 0:
            # The waiting queue keeps incremental totals (only accepted normal
            # requests enter it); only the ingress queue is scanned, and it is
            # normally drained every iteration. Items fetched behind a control
            # request stay parked on rank 0, unfiltered, until the first fetch
            # after that request is handled, so they take the same scan.
            request_queue = self.executor_request_queue.get_request_queue()
            with request_queue.mutex:
                intake_items = list(request_queue.queue)
            intake_items.extend(self.request_accumulated)
            waiting_load = self.waiting_queue.queued_load
            canceled_owners = {
                (item.id, item.cancel_admission_id)
                for item in intake_items
                if item.is_canceled_request and item.cancel_context_client_id is
                None and item.cancel_admission_id is not None
            }
            canceled_ids.update(
                request_id for request_id, admission_id in canceled_owners
                if self.executor_request_queue.matches_admission(
                    request_id, admission_id))
            (num_queued_context_requests, num_queued_ctx_tokens,
             num_queued_gen_requests,
             num_queued_gen_kv_tokens) = waiting_load.totals(canceled_ids)
            for item in intake_items:
                if (not item.is_normal_request or item.request is None
                        or item.id in seen_queued_ids
                        or (item.id, item.admission_id) in canceled_owners
                        or item.id in waiting_load):
                    continue
                seen_queued_ids.add(item.id)
                try:
                    token_count = queued_prompt_length(item)
                except (AttributeError, TypeError) as e:
                    logger.warning(
                        f"Excluding queued item {item.id} from queued counters: "
                        f"num_input_tokens not readable ({type(e).__name__})")
                    continue
                if item.request.request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY:
                    num_queued_gen_requests += 1
                    num_queued_gen_kv_tokens += token_count
                else:
                    num_queued_context_requests += 1
                    num_queued_ctx_tokens += token_count

        excluded_request_ids = {
            req.py_request_id
            for req in (scheduled_batch.context_requests +
                        scheduled_batch.generation_requests + paused_requests)
        }
        if current_batch is not None:
            # The overlap scheduler collects this record after scheduling the
            # next batch (before or after launching its forward pass); that
            # batch is scheduled, not queued.
            excluded_request_ids.update(
                req.py_request_id
                for req in (current_batch.context_requests +
                            current_batch.generation_requests +
                            current_batch.paused_requests +
                            current_batch.recompute_paused_requests))
        for req in self.active_requests:
            if (self._is_stats_dummy_request(req) or req.is_finished
                    or req.py_request_id in excluded_request_ids
                    or req.py_request_id in self.inflight_req_ids
                    or req.py_request_id in seen_queued_ids
                    or (waiting_load is not None
                        and req.py_request_id in waiting_load)):
                continue
            cancel_id = (req.parent_request_id
                         if req.is_child else req.py_request_id)
            if cancel_id in canceled_ids:
                continue
            # A generation-first context request parked until its peer is
            # ready has left the waiting queue and is not schedulable yet, but
            # its prompt is still unscheduled prefill work.
            # Native getters raise RuntimeError on a request whose C++ state
            # was already released; skip it rather than fail stats collection.
            if (req.is_context_init_state or req.state
                    == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER):
                try:
                    remaining_tokens = max(0, req.context_remaining_length)
                except RuntimeError:
                    continue
                if remaining_tokens:
                    num_queued_context_requests += 1
                    num_queued_ctx_tokens += remaining_tokens
            elif req.is_disagg_generation_init_state:
                try:
                    gen_kv_tokens = req.get_num_tokens(0)
                except RuntimeError:
                    continue
                num_queued_gen_requests += 1
                num_queued_gen_kv_tokens += gen_kv_tokens

        stats.num_queued_requests = (num_queued_context_requests +
                                     num_queued_gen_requests)

        # Total KV context length summed across paused (preempted-decode)
        # requests — were decoding but got evicted back to the waiting
        # pool for this iteration.
        num_paused_kv_tokens = 0
        for req in paused_requests:
            if self._is_stats_dummy_request(req):
                continue
            try:
                num_paused_kv_tokens += req.get_num_tokens(0)
            except RuntimeError:
                pass

        stats.inflight_batching_stats.num_ctx_kv_tokens = num_ctx_kv_tokens
        stats.inflight_batching_stats.num_gen_kv_tokens = num_gen_kv_tokens
        stats.inflight_batching_stats.num_queued_context_requests = num_queued_context_requests
        stats.inflight_batching_stats.num_queued_ctx_tokens = num_queued_ctx_tokens
        stats.inflight_batching_stats.num_queued_gen_requests = num_queued_gen_requests
        stats.inflight_batching_stats.num_queued_gen_kv_tokens = num_queued_gen_kv_tokens
        stats.inflight_batching_stats.num_paused_kv_tokens = num_paused_kv_tokens
        if consume_deltas:
            # A queue-only snapshot may never be exported, so the counters
            # stay for the next measured record.
            self._take_scheduling_counters(stats.inflight_batching_stats)

        return stats

    def _fill_kv_host_stats(self,
                            kv_stats: KvCacheStats,
                            kv_cache_manager,
                            consume_deltas: bool = True) -> None:
        """Fill the host slab bytes and page-table counters of a V2 KV cache manager.

        Reading the page-table counters resets them, so a queue-only snapshot
        (``consume_deltas=False``) leaves them for the next measured record.
        """
        if not self._is_kv_manager_v2:
            return
        kv_stats.host_slab_bytes = kv_cache_manager.host_slab_bytes()
        if not consume_deltas:
            return
        (kv_stats.num_page_table_reuses, kv_stats.num_page_table_row_updates,
         kv_stats.num_page_table_full_builds, kv_stats.page_table_full_build_ms
         ) = kv_cache_manager.take_page_table_stats()

    def _take_scheduling_counters(self, ifb: InflightBatchingStats) -> None:
        """Move the scheduling decision counters gathered since the last record into ``ifb``."""
        ifb.num_skipped_forward_ctx_chunks = self._num_skipped_forward_ctx_chunks
        ifb.num_dropped_ctx_chunks = self._num_dropped_ctx_chunks
        ifb.num_reverted_ctx_tokens = self._num_reverted_ctx_tokens
        self._num_skipped_forward_ctx_chunks = 0
        self._num_dropped_ctx_chunks = 0
        self._num_reverted_ctx_tokens = 0
        take_holds = getattr(self.scheduler, "take_decision_counters", None)
        if take_holds is not None:
            (ifb.num_gen_init_cap_holds, ifb.num_gen_init_transfer_budget_holds,
             ifb.num_ctx_decoder_hold_passes,
             ifb.num_ctx_decoder_held_requests) = take_holds()
        disagg = getattr(self, "_disagg_coordinator", None)
        if disagg is not None:
            (ifb.num_deferred_gen_receives, ifb.gen_receive_ready_wait_ms
             ) = disagg.take_gen_receive_counters()

    def _update_batch_acceptance_rate(
            self,
            scheduled_batch: ScheduledRequests,
            sample_state: SampleState,
            iteration_id: Optional[int] = None) -> Tuple[bool, Optional[float]]:
        if (self.speculation_gate is None
                or self.speculation_permanently_disabled or self.is_warmup):
            return False, None

        if (getattr(self.dist, 'has_pp', False)
                and not self.dist.is_last_pp_rank):
            return False, None
        new_tokens_lens = getattr(sample_state.host, 'new_tokens_lens', None)
        if new_tokens_lens is None:
            return False, None
        total_draft_tokens = 0
        total_accepted_tokens = 0
        windows = None
        gate_widths = scheduled_batch.gate_draft_lens
        if gate_widths is None:
            requests = scheduled_batch.generation_requests
        else:
            # The sampler saves the executed windows in request order. Statistics
            # have already consumed the per-request verification counters.
            requests = sample_state.requests
            verify_lens = getattr(sample_state.host, "verify_lens", None)
            windows = verify_lens.tolist() if verify_lens is not None else None
        for idx, request in enumerate(requests):
            if request.is_dummy:
                continue
            if gate_widths is None:
                draft_len = request.num_draft_tokens
            else:
                verified = (windows[idx] - 1 if windows is not None else
                            scheduled_batch.gate_verify_draft_len)
                draft_len = min(gate_widths.get(request.py_request_id, 0),
                                verified)
                if self.max_draft_len > 0:
                    draft_len = min(draft_len, self.max_draft_len)
            if draft_len <= 0:
                continue
            total_draft_tokens += draft_len
            total_accepted_tokens += min(request.py_num_accepted_draft_tokens,
                                         draft_len)

        if total_draft_tokens <= 0:
            return False, None

        acceptance_rate = total_accepted_tokens / total_draft_tokens
        disabled_now, avg = self.speculation_gate.record_acceptance_rate(
            acceptance_rate, sample_id=iteration_id)
        if disabled_now:
            self.speculation_permanently_disabled = True
        return disabled_now, avg

    def _append_iter_stats(self,
                           stats: IterationStats,
                           req_stats: Optional[List[RequestStats]] = None,
                           host_step_time_ms: Optional[float] = None,
                           prev_device_step_time_ms: Optional[float] = None,
                           gpu_forward_time_ms: Optional[float] = None):
        """Append one iteration's finalized stats to the export buffer.

        Args:
            stats: Iteration-level stats.
            req_stats: Optional per-request stats.
            host_step_time_ms: Per-loop CPU wall captured by profile_step
                for the loop that built this batch. Surfaces as
                ``hostStepTimeMS`` in the /metrics JSON. Always a clean
                single-loop measurement (matches the log line's
                ``host_step_time``).
            prev_device_step_time_ms: GPU forward time captured by the
                ping-pong CUDA event pair in profile_step. Surfaces as
                ``prevDeviceStepTimeMS`` in the /metrics JSON. Note the
                value lags by one loop relative to ``host_step_time_ms``
                (its sibling on the same record describes a slightly
                older batch); see _profiler ping-pong comment.
            gpu_forward_time_ms: Batch-matched GPU forward time captured by
                the events surrounding this batch's ``_forward_step``.
                Surfaces as ``gpuForwardTimeMS`` in the /metrics JSON.
        """
        # Non-ADP appends immediately, so the latest KV stats and per-loop
        # timings belong to this IterationStats.
        kv_iter_stats = None
        if not self.enable_attention_dp:
            kv_iter_stats = self._latest_kv_iter_stats
            if host_step_time_ms is None:
                host_step_time_ms = self._latest_host_step_time_ms
            if prev_device_step_time_ms is None:
                prev_device_step_time_ms = self._latest_prev_device_step_time_ms

        scheduler_mode = self._stats_scheduler_mode()
        balancer = getattr(self, "_moe_load_balancer", None)
        balancer_stats = (balancer.iteration_stats()
                          if balancer is not None else None)

        # Legacy callers keep the historical tuple slot order: the saved stats
        # buffer used to carry attention_dp_rank on rank-local rows. Those rows
        # are fanned out pre-serialized by the ADP buffer, so this path leaves
        # it unset.
        attention_dp_rank = None

        mm_encoder_stats = self._take_mm_encoder_stats()
        entry = IterationStatsRecord(
            iteration_stats=stats,
            request_stats=req_stats,
            kv_iteration_stats=kv_iter_stats,
            attention_dp_rank=attention_dp_rank,
            host_step_time_ms=host_step_time_ms,
            prev_device_step_time_ms=prev_device_step_time_ms,
            scheduler_mode=scheduler_mode,
            gpu_forward_time_ms=gpu_forward_time_ms,
            mm_encoder_stats=mm_encoder_stats,
            executor_loop=PyExecutor._latest_executor_loop_metrics(self),
            fmha_step_stats=(fmha_step_stats(self.kv_cache_manager)
                             if self._fmha_step_stats_enabled else None),
            moe_load_balancer_stats=balancer_stats)

        tp_size = getattr(self.dist, "tp_size", 1)
        gather_all_ranks = os.environ.get("TLLM_METRICS_ALL_RANKS", "0") == "1"
        if (gather_all_ranks and self.enable_iter_perf_stats and tp_size > 1
                and self.enable_attention_dp):
            local_dict = entry.to_dict(tp_rank=self.dist.tp_rank)
            # Buffer for _flush_iter_stats_synced; in-place tp_allgather would
            # desync (reached from per-rank-divergent gates).
            self._pending_iter_stats_dict = local_dict
            return

        # See _append_queue_snapshot.
        self._queue_snapshot_counters = None
        with self.stats_lock:
            if (not _stats_buffer_is_unbounded(self.max_stats_len)
                    and len(self.stats) > self.max_stats_len):
                self.stats.pop(0)
            self.stats.append(entry)

    def _latest_executor_loop_metrics(self) -> Optional[dict]:
        runtime_metrics = getattr(self, "_perf_metrics", None)
        loop = runtime_metrics.latest_loop if runtime_metrics is not None else None
        return {
            "kind": "loop",
            "per_iter": dict(loop.per_iter)
        } if loop is not None else None

    def _stats_scheduler_mode(self) -> str:
        """Per-record indicator so consumers can interpret iterLatencyMS without
        inspecting server config: it spans ~2 loops under "overlap" (PP
        included: _executor_loop_pp consumes a batch in a later loop) and one
        clean loop under "non_overlap"; hostStepTimeMS is always one loop."""
        is_overlap_like = (not self.disable_overlap_scheduler
                           or self.dist.pp_size > 1)
        return "overlap" if is_overlap_like else "non_overlap"

    def _zero_duration_stats_row(self,
                                 stats: IterationStats) -> IterationStatsRecord:
        """The export record of a queue snapshot, a record taken without a
        forward pass: it is marked as one and has no request stats, no KV
        iteration stats, zero per-loop timings, no encoder observations and
        no executor-loop observation."""
        return IterationStatsRecord(iteration_stats=stats,
                                    host_step_time_ms=0.0,
                                    prev_device_step_time_ms=0.0,
                                    scheduler_mode=self._stats_scheduler_mode(),
                                    gpu_forward_time_ms=0.0,
                                    is_queue_snapshot=True)

    def _take_mm_encoder_stats(self) -> Optional[dict]:
        """Completed rank-0 encoder calls, including side-stream prefetch,
        and rank 0's multimodal encoder cache.

        The calls can finish after the iteration that launched them, so each
        call is taken once, for the next exported row. The cache counts are
        totals since the cache was created, so a consumer that misses a row
        catches up on the next one.
        """
        encoder_gpu_times_ms = self.perf_manager.take_encoder_gpu_times_ms()
        cache = self._mm_encoder_reuse_cache
        if cache is None:
            return {
                "gpuTimesMS": encoder_gpu_times_ms
            } if encoder_gpu_times_ms else None
        # One read of the cache lock per exported row.
        cache_stats = cache.stats()
        return {
            "gpuTimesMS": encoder_gpu_times_ms,
            "cache": {
                "hits": cache_stats.hits,
                "misses": cache_stats.misses,
                "evictions": cache_stats.evictions,
                "currentBytes": cache_stats.current_bytes,
                "itemCount": cache_stats.item_count,
                "maxBytes": cache_stats.max_bytes,
            },
        }

    def _append_stats_rows(self,
                           rows: Sequence[Union[str, tuple]],
                           take_encoder_stats: bool = True) -> None:
        """Append rows to the export buffer: pre-serialized /metrics rows, or
        IterationStatsRecord entries.

        Args:
            rows: The rows to append.
            take_encoder_stats: Whether the rows are rank 0's attention-DP
                fanout in rank order, led by rank 0's own row. Rank 0's
                encoder calls and cache totals go on that row only, not on
                every rank's row. Idle heartbeats and queue snapshots can be
                replaced or dropped, so they leave the calls for the next
                such fanout.
        """
        if take_encoder_stats:
            mm_encoder_stats = self._take_mm_encoder_stats()
            if mm_encoder_stats is not None:
                rows = [
                    _row_with_mm_encoder_stats(rows[0], mm_encoder_stats),
                    *rows[1:]
                ]
        # See _append_queue_snapshot.
        self._queue_snapshot_counters = None
        with self.stats_lock:
            for row in rows:
                if (not _stats_buffer_is_unbounded(self.max_stats_len)
                        and len(self.stats) > self.max_stats_len):
                    self.stats.pop(0)
                self.stats.append(row)

    def _process_iter_stats(
        self,
        finished_requests: list[LlmRequest],
        active_requests: List[LlmRequest],
        batch_state: BatchState,
        micro_batch_id: int = 0,
        current_batch: Optional[ScheduledRequests] = None,
    ):
        """All ranks: build local stats; ADP queues them for later fanout.

        ``current_batch`` is the next scheduled batch when the overlap
        scheduler collects ``batch_state`` (before or after its forward
        launches), if any.
        """
        iter_end_time = time.time()
        # iterLatencyMS semantics differ by scheduler:
        # - Overlap / PP: batch_state.iter_start_time was captured at the top
        #   of the loop that BUILT this batch (one or more loops ago). The
        #   end timestamp is taken here, during the consuming loop. So
        #   iter_latency_ms spans roughly two loops and tracks the batch's
        #   full lifecycle, not the loop body that produced it. Under steady
        #   state, sum(iterLatencyMS) ≈ 2 × wall_time.
        # - Non-overlap: iter_start_time was captured at the top of THIS
        #   loop and the end is taken at the bottom of the same loop, so
        #   iterLatencyMS is the clean per-loop CPU wall.
        # The always-clean alternative is host_step_time_ms (set on every
        # IterationStats record); the per-record schedulerMode field tells
        # consumers which interpretation applies.
        iter_latency_ms = (iter_end_time - batch_state.iter_start_time) * 1e3
        self._pending_num_completed_requests += len(finished_requests)
        if batch_state.iter_stats is None:
            # Batch skipped by iter_perf_stats_interval: its completed
            # requests stay pending for the next emitted record.
            if not self._should_flush_skipped_iter_stats(active_requests):
                if batch_state.gpu_forward_events_from_perf_pool:
                    self.perf_manager.release_forward_timing_events(
                        batch_state.gpu_forward_start_event,
                        batch_state.gpu_forward_end_event)
                return
            # This batch drained the executor. No sampled iteration may follow
            # until new requests arrive, so emit a record now instead of
            # holding the carried-over counters back while idle.
            batch_state.iter_stats = self._take_pending_new_active_requests(
                self._get_init_iter_stats(
                    0, self._get_new_active_requests_queue_latency()))
            if batch_state.iter_id is not None:
                batch_state.iter_stats.iter = batch_state.iter_id
        num_completed_requests = self._pending_num_completed_requests
        self._pending_num_completed_requests = 0
        self._has_close_outs_pending_iter_stats = False

        # Snapshot per-loop profiler timings plus the batch-matched GPU
        # forward time. Events on the current stream are only queried (not
        # complete -> no value); every caller runs after _update_requests,
        # whose sampler synchronize (TorchSampler) follows this forward on that
        # stream. With the timing side stream (perf_metrics_timing_side_stream)
        # try_compute_gpu_elapsed_time_ms synchronizes on the end event, which
        # that stream records once this batch's forward has finished: the host
        # can wait for that point (already passed after a sampler synchronize),
        # never for later work.
        host_step_time_ms = self._latest_host_step_time_ms
        prev_device_step_time_ms = self._latest_prev_device_step_time_ms
        gpu_forward_time_ms = self.perf_manager.try_compute_gpu_elapsed_time_ms(
            batch_state.gpu_forward_start_event,
            batch_state.gpu_forward_end_event)
        if batch_state.gpu_forward_events_from_perf_pool:
            self.perf_manager.release_forward_timing_events(
                batch_state.gpu_forward_start_event,
                batch_state.gpu_forward_end_event)

        # First-token close-outs finished outside any batch; they join the
        # finished requests here for requestStats only.
        req_stats = self._populate_req_stats(
            finished_requests + self._pending_close_out_requests,
            active_requests, batch_state.scheduled_requests) if (
                self.enable_iter_req_stats
                and self.enable_iter_perf_stats) else None
        self._pending_close_out_requests = []

        stats = self._update_iter_stats(batch_state.iter_stats,
                                        iter_latency_ms,
                                        num_completed_requests,
                                        batch_state.scheduled_requests,
                                        micro_batch_id,
                                        batch_state.scheduled_batch_stats,
                                        current_batch=current_batch)
        if self.enable_attention_dp:
            balancer = getattr(self, "_moe_load_balancer", None)
            self._adp_iter_stats.queue(
                stats,
                req_stats,
                kv_iter_stats=self._latest_kv_iter_stats,
                is_rank0=self.dist.rank == 0,
                host_step_time_ms=host_step_time_ms,
                prev_device_step_time_ms=prev_device_step_time_ms,
                gpu_forward_time_ms=gpu_forward_time_ms,
                executor_loop=(PyExecutor._latest_executor_loop_metrics(self)
                               if self.dist.rank == 0 else None),
                moe_load_balancer_stats=None
                if balancer is None else balancer.iteration_stats())
        else:
            self._append_iter_stats(
                stats,
                req_stats,
                host_step_time_ms=host_step_time_ms,
                prev_device_step_time_ms=prev_device_step_time_ms,
                gpu_forward_time_ms=gpu_forward_time_ms)

    @property
    def _reports_completions(self) -> bool:
        """Whether this rank's iteration-stats records report completed
        requests: with attention DP only rank 0's do, the other ranks' rows
        carry zero."""
        return self.enable_iter_perf_stats and (not self.enable_attention_dp
                                                or self.dist.rank == 0)

    def _process_close_out_iter_stats(self,
                                      iter_stats: Optional[IterationStats],
                                      iter_start_time: float) -> None:
        """Record first-token close-outs from an iteration that has no batch
        record, under the usual sampling rules.

        Otherwise their completions wait for the next batch, which may not
        come once the executor is idle. Only ranks that report completions
        have any pending (see ``_reports_completions``).
        """
        if not self._has_close_outs_pending_iter_stats:
            return
        self._process_iter_stats(
            [], self.active_requests,
            BatchState(
                scheduled_requests=ScheduledRequests(),
                sample_state=None,
                iter_start_time=iter_start_time,
                iter_stats=self._take_pending_new_active_requests(iter_stats),
                iter_id=self.iter_counter))
        if not self._has_close_outs_pending_iter_stats:
            # The record just built reports this iteration's queues too. A
            # queue snapshot of the same iteration would repeat them, and
            # under attention DP replace the record before its fanout.
            self._quiescent_stats_iter = self.iter_counter

    def _executor_loop_cleanup(self):
        # Responses held for the next GPU wait go out first.
        self._stage_responses = False
        self._flush_staged_responses()
        # Wake any waiters in await_responses BEFORE potentially-blocking
        # work below. If wait_on_pp_send_handles hangs (e.g. after a
        # crash leaves PP send handles in a bad state), the await loop
        # must not hang with it.
        mark_shutdown(self, self._response_channel)
        # A request-intake thread waiting for a GPU wait parses now.
        self._intake_window.set()
        self.shutdown_event.set()
        request_queue = getattr(self, "executor_request_queue", None)
        if (request_queue is not None and not request_queue.active
                and self.dist.rank == 0):
            for request_id in request_queue.release_remaining_request_ids_at_shutdown(
            ):
                self._response_channel.release(request_id)

        # A loop that exited between the packed post-schedule exchange and
        # the end-of-pass clear must not leave a stash behind: the cuda-graph
        # runner is shared with the next executor instance on this engine.
        # getattr: partially constructed executors in unit tests borrow this method.
        clear_packed_sync = getattr(self, "_adp_clear_packed_sync_state", None)
        if clear_packed_sync is not None:
            clear_packed_sync()

        # The loop may exit while the benchmark fill gate is still closed.
        keepalive = getattr(self, "_gpu_keepalive", None)
        if keepalive is not None:
            keepalive.close()

        for i in range(self.num_micro_batches):
            try:
                self.wait_on_pp_send_handles(self.send_handles, i)
                self.wait_on_pp_send_handles(self.send_schedule_handles, i)
                self.wait_on_pp_send_handles(
                    self.send_expected_batch_num_handles, i)
            except Exception:
                # PP send handles may be in a broken state after an
                # event-loop crash. Log and continue; the waiters have
                # already been notified above.
                logger.error(
                    f"Error waiting on PP send handles during cleanup: "
                    f"{traceback.format_exc()}")

        if self._executor_events is not None and self._event_loop_completed:
            self._executor_events.at_shutdown()

    def _pp_rank_schedules(self) -> bool:
        """Whether this rank computes the schedule that the other PP ranks receive.

        For TP/CP cases, the first rank schedules the requests. For DP cases,
        each first PP rank schedules its own requests. Every other rank receives
        the schedule and runs its scheduler locally, so each rank schedules once
        per iteration.
        """
        if self.dist.rank == 0:
            return True
        return (self.dist.is_first_pp_rank and self.dist.tp_size > 1
                and self.enable_attention_dp)

    def _pp_schedule_and_propagate(self, microbatch_id: int):
        """The first PP rank schedules the requests and propagates the result to all other PP ranks."""

        local_schedule = None
        serializable_schedule = None
        if self._pp_rank_schedules():
            scheduled_batch, fitting_disagg_gen_init_requests, num_fitting_reqs = self._schedule(
            )
            fitting_disagg_gen_init_requests, wait_for_disagg_gen_transfer_progress = (
                self.disagg.admit(fitting_disagg_gen_init_requests))
            local_schedule = (scheduled_batch, fitting_disagg_gen_init_requests,
                              num_fitting_reqs,
                              wait_for_disagg_gen_transfer_progress)
            serializable_schedule = SerializableSchedulerOutput.from_scheduler_result(
                *local_schedule)

        # Broadcast within first tp+cp group before send/recv chain to other tp+cp groups
        if self.dist.is_first_pp_rank:
            if self.dist.tp_size > 1 and not self.enable_attention_dp:
                with nvtx_range("tp_broadcast_schedule"):
                    serializable_schedule = self.dist.tp_broadcast(
                        serializable_schedule, root=0)
            if self.dist.cp_size > 1:
                with nvtx_range("cp_broadcast_schedule"):
                    serializable_schedule = self.dist.cp_broadcast(
                        serializable_schedule, root=0)

        # Other ranks receive the schedule result from the previous PP rank.
        if not self.dist.is_first_pp_rank:
            with nvtx_range("recv_schedule_from_prev_pp"):
                serializable_schedule = self.dist.recv_object(
                    self.dist.prev_pp_rank, PPCommTag.SCHEDULE_RESULT)

        # Propagate the schedule result to the next PP rank except the last PP rank.
        if not self.dist.is_last_pp_rank:
            self.wait_on_pp_send_handles(self.send_schedule_handles,
                                         microbatch_id)
            with nvtx_range("send_schedule_to_next_pp"):
                self.send_schedule_handles[
                    microbatch_id] = self.dist.isend_object(
                        serializable_schedule, self.dist.next_pp_rank,
                        PPCommTag.SCHEDULE_RESULT)

        if local_schedule is not None:
            return local_schedule
        return (*serializable_schedule.to_scheduler_result(
            self.active_requests),
                serializable_schedule.wait_for_disagg_gen_transfer_progress)

    def _pp_retry_until_can_schedule(self, scheduled_batch):
        """
        If current rank cannot run the scheduled batch, it will retry following steps until it has enough KV cache resources or reach maximum retry count:
        1. Wait for cache transceiver to finish at least one cache transmission.
        2. Terminate requests that have finished context cache transmission.
        3. Check if current rank has enough KV cache resources to run the scheduled batch.
        """
        scheduled_batch_requests = scheduled_batch.all_requests()
        if self.scheduler.can_schedule(scheduled_batch_requests):
            return

        logger.warning(
            "Cannot run first PP's schedule result due to limited KV cache resources. This may cause bubbles in the PP pipeline. Please consider increasing the KV cache size by setting `free_gpu_memory_fraction` to a larger value."
        )
        if self.kv_cache_transceiver is None:
            raise RuntimeError(
                "KV cache transceiver is not enabled, but current rank cannot run first PP's schedule result due to limited KV cache resources. This is not expected."
            )
        if not self.async_transfer_manager.has_any_inflight_requests():
            raise RuntimeError(
                "No context cache transmission is in progress, but current rank cannot run first PP's schedule result due to limited KV cache resources. This is not expected."
            )
        if self.enable_kv_cache_reuse and self._disagg_pp_termination_handler is not None:
            raise RuntimeError(
                "Cannot terminate requests in cache transmission and release their KV cache resources when block reuse is enabled. Please consider increasing the KV cache size."
            )

        for retry_count in range(self.pp_scheduler_max_retry_count):
            if self.scheduler.can_schedule(scheduled_batch_requests):
                break
            logger.debug(
                f"Retrying to run first PP's schedule result ({retry_count + 1}/{self.pp_scheduler_max_retry_count})"
            )

            # Let cache transceiver finish at least one cache transmission and release requests' KV cache resources
            self.disagg.reap_context_sends(1)
            self.disagg.check_transfer_timeouts()
        else:
            raise RuntimeError(
                f"Reach maximum PP retry count ({self.pp_scheduler_max_retry_count}) but still cannot run first PP's schedule result. Please consider increasing the KV cache size by setting `free_gpu_memory_fraction` to a larger value. Or you can set `TLLM_PP_SCHEDULER_MAX_RETRY_COUNT` to a larger value to allow more retries."
            )

    def _executor_loop_pp(self):
        """Drive pipeline-parallel batches through their microbatch slots."""
        logger.debug(f"Starting executor loop for pp_rank {self.dist.pp_rank}")
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        # Ranks receiving a schedule run their scheduler outside the traced _schedule.
        schedule_local = traced_schedule = None
        if not self._pp_rank_schedules():
            assert self.scheduler is not None
            schedule_local = self.scheduler.schedule_request
            if custom_region_enabled("workflow"):
                traced_schedule = record_workflow_scope("trtllm::schedule")(
                    schedule_local)
        profiler_enabled = torch.autograd._profiler_enabled
        microbatch_id = 0
        with self._profiler() as profile_step, self.hang_detector:
            iter_start_time = time.time()
            iter_stats = None
            while True:
                self.hang_detector.checkpoint()
                profile_step()
                if self.enable_iter_perf_stats:
                    iter_start_time = time.time()

                # A rebalance cannot run inline here the way it does in the
                # other two loops -- the ring has to drain first -- so this
                # only starts the drain.  Skipped while one is already
                # pending so the decision is not retaken mid-drain.
                if (self._is_kv_manager_v2
                        and self._pp_rebalance_drain_iters is None
                        and self._can_pause_for_rebalance()
                        and self._agreed_need_adjustment()):
                    self._start_pp_rebalance_drain()

                self.disagg.handle_errors_synced()

                # Fetch new requests from request queue
                new_requests = self._fetch_and_activate_new_requests()
                if self.should_stop_processing:
                    self._event_loop_completed = True
                    break

                self._handle_control_request()

                self.disagg.prepare_context_schedulable(new_requests)
                self.disagg.poll_gen_transfers()
                self._activate_completed_remote_tails()
                self._sweep_transfer_held_failures()
                self._finish_gen_requests_ended_by_first_token()

                iter_stats = self._init_iter_stats_if_sampled(len(new_requests))

                self._pad_attention_dp_dummy_request()

                # Stage 0: first PP rank schedules requests and propagates the result to all other PP ranks.
                (scheduled_batch, fitting_disagg_gen_init_requests, _,
                 _) = self._pp_schedule_and_propagate(microbatch_id)
                if schedule_local is not None:
                    # Retry until current rank can run first PP's schedule result.
                    self._pp_retry_until_can_schedule(scheduled_batch)
                    # Run scheduler locally because scheduler may change llm requests' state.
                    if self.kv_cache_manager is not None:
                        self.kv_cache_manager.prepare_expect_snapshot_points(
                            self.active_requests)
                    schedule = schedule_local
                    if traced_schedule is not None and profiler_enabled():
                        schedule = traced_schedule
                    local_scheduler_output = schedule(self.active_requests,
                                                      self.inflight_req_ids)
                    scheduled_batch.failed_requests.extend(
                        local_scheduler_output.failed_requests)
                    local_disagg_candidates = getattr(
                        local_scheduler_output,
                        "fitting_disagg_gen_init_requests", [])
                    self.disagg.revert_deferred_gen_init(
                        local_disagg_candidates,
                        fitting_disagg_gen_init_requests)

                self._fail_scheduler_requests(scheduled_batch)

                if self._mm_encoder_item_scheduling_enabled:
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                    self._pause_recompute_paused_requests(scheduled_batch)

                # For requests that are fitting disagg gen init, also prepare resources for KV cache manager
                self.disagg.receive_gen_init(fitting_disagg_gen_init_requests)
                self.disagg.poll_progress_when_idle(
                    batch_is_empty=scheduled_batch.batch_size == 0)

                self.num_scheduled_requests = scheduled_batch.batch_size
                self.num_dummy_requests = sum(
                    1 for r in scheduled_batch.all_requests()
                    if r.is_attention_dp_dummy)
                self.num_unscheduled_requests = (len(self.active_requests) -
                                                 scheduled_batch.batch_size)

                logger.debug(
                    f'iteration {self.iter_counter}, microbatch {microbatch_id}, '
                    f'has {len(self.active_requests)} active_requests, '
                    f'scheduled {scheduled_batch.num_encoder_requests} encoder requests, '
                    f'{scheduled_batch.num_context_requests} context requests and '
                    f'{scheduled_batch.num_generation_requests} generation requests'
                )

                if scheduled_batch.encoder_requests:
                    self._run_encoder_step(scheduled_batch.encoder_requests)

                can_queue, _ = self._can_queue(scheduled_batch)
                if self._pp_rebalance_drain_iters is not None:
                    # Draining for a KV pool rebalance: stop feeding the ring
                    # so it can empty out.  Every rank starts and ends the
                    # drain on the same iteration, so suppressing the queue
                    # here keeps them in lockstep rather than breaking it.
                    can_queue = False
                if not can_queue:
                    self._revert_unexecuted_alloc(scheduled_batch)
                    self._finalize_adp_dummy_allocation(False)
                    logger.debug(
                        f"microbatch {microbatch_id} cannot be queued, skipping"
                    )
                    batch_state = None
                else:
                    logger.debug(f"microbatch {microbatch_id} can be queued")

                    if not self.pp_async_broadcast_sample_state:
                        # Drain the relay isends whose recv is due before this
                        # forward: rendezvous sends need this rank to keep
                        # entering MPI, and a forward blocked in a native call
                        # would starve the receiving rank.
                        self._drain_relay_sends_before_forward(microbatch_id)

                    self._add_inflight_ids(scheduled_batch)

                    self._prepare_disagg_gen_transmission_complete(
                        scheduled_batch)

                    self._handle_dynamic_draft_len(scheduled_batch)

                    # The generation requests that do not have batch_idx
                    # need to be in front of the batch due to the assumptions
                    # made in model_engine.py::_forward_step. This is only important
                    # for disaggregated serving. For non-disaggregated serving,
                    # the generation requests always have batch_idx.
                    # Sort before preparing resources, so the resource managers see
                    # the requests in the order the forward runs them.
                    scheduled_batch.generation_requests = _without_batch_idx_first(
                        scheduled_batch.generation_requests)

                    self._maybe_record_hang_diagnostic_phase(
                        "preparing_resources", scheduled_batch)
                    self.resource_manager.prepare_resources(scheduled_batch)
                    self._add_promoted_inflight_ids(scheduled_batch)
                    self._hold_overlap_request_ids(scheduled_batch)

                    if self.kv_cache_transceiver:
                        # Return the first token to the client
                        self._handle_first_token_response(scheduled_batch)

                    scheduled_batch_stats = (
                        self._collect_scheduled_batch_stats(scheduled_batch)
                        if iter_stats is not None else None)
                    gpu_forward_start = None
                    gpu_forward_end = None
                    gpu_forward_events_from_perf_pool = False
                    if iter_stats is not None:
                        gpu_forward_start, gpu_forward_end = self.perf_manager.borrow_forward_timing_events(
                        )
                        gpu_forward_events_from_perf_pool = True

                    # Stage 1.1: Async forward (all ranks) and decoding pass (last rank only)
                    # Per-iteration step[...] scope. Appears in Kineto traces
                    # under the user_annotation / gpu_user_annotation
                    # categories so trtllm-serve /start_profile output exposes
                    # per-iteration boundaries to downstream trace viewers.
                    # Elided entirely when no profile window is active.
                    guided_decoder_failed_requests = None
                    if not self.dist.is_last_pp_rank:
                        with torch.cuda.nvtx.range(
                                f"_forward_step_inter_pp pp_rank {self.dist.pp_rank}"
                        ), self._step_scope(scheduled_batch):
                            sample_state = self._forward_step_inter_pp(
                                scheduled_batch,
                                gpu_forward_start,
                                gpu_forward_end,
                                microbatch_id=microbatch_id)
                    else:
                        with torch.cuda.nvtx.range(
                                f"_forward_step_last_pp pp_rank {self.dist.pp_rank}"
                        ), self._step_scope(scheduled_batch):
                            # init_disagg_gen_requests must be before engine forward, where the prev_seq_slot is updated.
                            if self.guided_decoder is not None and self.kv_cache_transceiver:
                                self.guided_decoder.add_batch(scheduled_batch)
                                self.guided_decoder.init_disagg_gen_requests()

                            with self.perf_manager.record_perf_events(
                                    gpu_forward_start, gpu_forward_end):
                                batch_outputs = self._forward_step(
                                    scheduled_batch,
                                    microbatch_id=microbatch_id)

                            if batch_outputs is None:
                                # _forward_step hit an exception; _handle_errors
                                # already responded to the affected requests.
                                # Peer PP ranks are inside inter-PP
                                # communication for this microbatch and cannot
                                # skip it in lockstep, so the iteration is not
                                # survivable here.
                                raise RuntimeError(
                                    "model forward failed on the last PP rank; "
                                    "see the preceding forward error")

                            if self.guided_decoder is not None:
                                self.guided_decoder.add_batch(scheduled_batch)
                                guided_decoder_failed_requests = self.guided_decoder.execute(
                                    batch_outputs['logits'])

                            if self.pp_multi_stream_sample:
                                # Wait for the previous sample to finish.
                                self.finish_sample_event.wait()
                                # Copy the batch outputs as sampler inputs
                                # to avoid next forward step overwriting them.
                                batch_outputs_copy = {
                                    name:
                                    value.clone() if isinstance(
                                        value, torch.Tensor) else value
                                    for name, value in batch_outputs.items()
                                }
                                self.sample_stream.wait_stream(
                                    torch.cuda.current_stream())
                                with torch.cuda.stream(self.sample_stream):
                                    sample_state = self._sample_async(
                                        scheduled_batch, batch_outputs_copy)
                                    self.finish_sample_event.record()
                            else:
                                sample_state = self._sample_async(
                                    scheduled_batch, batch_outputs)

                            assert sample_state is not None, "Sampling failed"

                            self._update_request_states(scheduled_batch)
                            if not self.disable_overlap_scheduler:
                                self._update_generation_requests_that_will_complete_next_iteration(
                                    scheduled_batch.generation_requests)

                    batch_state = BatchStatePP(
                        scheduled_requests=scheduled_batch,
                        sample_state=sample_state,
                        iter_start_time=iter_start_time,
                        iter_stats=self._take_pending_new_active_requests(
                            iter_stats),
                        iter_id=self.iter_counter,
                        scheduled_batch_stats=scheduled_batch_stats,
                        gpu_forward_start_event=gpu_forward_start,
                        gpu_forward_end_event=gpu_forward_end,
                        gpu_forward_events_from_perf_pool=
                        gpu_forward_events_from_perf_pool,
                        guided_batch_id=self._capturable_guided_batch_id(),
                        microbatch_id=microbatch_id,
                        guided_decoder_failures=guided_decoder_failed_requests
                        or [],
                    )

                self.micro_batches[microbatch_id] = batch_state

                # Stage 1.2: Sync sampler for previous microbatch to start new sample state comm chain.
                # For last PP rank, we must synchronize the previous batch
                # since we need to broadcast its sample state soon afterwards in the same iteration.
                # For other PP ranks, we can delay the synchronization if the current batch cannot be queued.
                previous_batch = self.previous_batch
                if batch_state is not None:
                    self.previous_batch = batch_state
                if (self.dist.is_last_pp_rank
                        or can_queue) and previous_batch is not None:
                    with nvtx_range("sync_previous_sampler_event"):
                        previous_batch.sample_state.sampler_event.synchronize()

                # Stage 2: Enqueue sample state for executed batch to ring broadcast it in background thread asynchronously.
                # send/recv chain: (pp_size - 1) -> 0 -> 1 -> ... -> (pp_size - 2)
                # intermediate ranks: send/recv sample state for next microbatch to allow overlap
                offset = -1 if self.dist.is_last_pp_rank else (
                    1 - self.dist.pp_size)
                executed_microbatch_id = (microbatch_id +
                                          offset) % self.num_micro_batches
                executed_batch = self.micro_batches[executed_microbatch_id]
                if executed_batch is not None:
                    if self.pp_async_broadcast_sample_state:
                        self.executed_batch_queue.put(executed_batch)
                    else:
                        # Relay inline on the executor thread; unlike the
                        # background thread, delivery cannot be starved by the
                        # GIL when a forward blocks inside a native call.
                        # Requires the pre-forward drain above: the isend
                        # completes via rendezvous only while this rank keeps
                        # entering MPI calls.
                        self._ring_broadcast_sample_state(executed_batch)
                    self.unhandled_batch_counter += 1
                self.micro_batches[executed_microbatch_id] = None

                def fetch_executed_batches() -> list[BatchStatePP]:
                    executed_batches = []
                    if self.pp_async_broadcast_sample_state:
                        # Wait for at least one batch to finish if no new request is available.
                        must_get = not can_queue
                    else:
                        must_get = True
                    while not self.executed_batch_response_queue.empty() or (
                            must_get and self.unhandled_batch_counter > 0):
                        with nvtx_range("get_executed_batch"):
                            executed_batches.append(
                                self.executed_batch_response_queue.get())
                        must_get = False
                    return executed_batches

                def ring_broadcast_executed_batch_num(
                        executed_batch_num: int) -> int:
                    if self.dist.is_first_pp_rank and self.dist.tp_size * self.dist.cp_size > 1:
                        with nvtx_range("tp_cp_broadcast_executed_batch_num"):
                            executed_batch_num = self.dist.tp_cp_broadcast(
                                executed_batch_num,
                                root=0,
                            )
                    if not self.dist.is_first_pp_rank:
                        with nvtx_range("recv_expected_batch_num"):
                            executed_batch_num = self.dist.recv_object(
                                src=self.dist.prev_pp_rank,
                                tag=PPCommTag.EXECUTED_BATCH_NUM,
                            )
                    if not self.dist.is_last_pp_rank:
                        self.wait_on_pp_send_handles(
                            self.send_expected_batch_num_handles, microbatch_id)
                        with nvtx_range("send_expected_batch_num"):
                            self.send_expected_batch_num_handles[
                                microbatch_id] = self.dist.isend_object(
                                    executed_batch_num,
                                    dest=self.dist.next_pp_rank,
                                    tag=PPCommTag.EXECUTED_BATCH_NUM,
                                )
                    return executed_batch_num

                def handle_executed_batches(executed_batch_num: int):
                    if self.dist.rank != 0:
                        dequeue_counter = 0
                        while dequeue_counter < executed_batch_num:
                            with nvtx_range("get_executed_batch"):
                                executed_batch = self.executed_batch_response_queue.get(
                                )
                            self._handle_executed_batch(executed_batch)
                            dequeue_counter += 1
                    else:
                        for executed_batch in executed_batches:
                            self._handle_executed_batch(executed_batch)
                    self.unhandled_batch_counter -= executed_batch_num

                executed_batch_num = 0

                # Stage 3.1: The first rank determines the number of executed batches.
                if self.dist.rank == 0:
                    executed_batches = fetch_executed_batches()
                    executed_batch_num = len(executed_batches)

                # Stage 3.2: Broadcast the number of executed batches to other ranks.
                executed_batch_num = ring_broadcast_executed_batch_num(
                    executed_batch_num)

                # Stage 3.3: Handle executed batches.
                handle_executed_batches(executed_batch_num)
                self._progress_idle_pp_iteration(executed_batch_num, can_queue)

                # Stage 3.4: Rebalance the KV pools once the drain started at
                # the top of some earlier iteration has emptied the ring.
                if self._is_kv_manager_v2:
                    self._maybe_finish_pp_rebalance()

                if not can_queue and self._pp_ring_is_drained():
                    # No batch in flight can carry pending close-outs into
                    # its record.
                    self._process_close_out_iter_stats(iter_stats,
                                                       iter_start_time)
                    self._maybe_emit_quiescent_stats(engine_idle=False)
                    self.disagg.pace_idle()

                # Stage 4: March forward in microbatch slots
                microbatch_id = (microbatch_id + 1) % self.num_micro_batches
                self.iter_counter += 1

            # Stage 5: Handle remaining executed batches in the queue.
            # Note: _event_loop_completed was already set at the break above,
            # so a raise in this drain is classified as benign teardown rather
            # than a peer-stranding crash. That is deliberate: reaching here
            # means every rank observed should_stop_processing, so no peer is
            # parked in a collective waiting on this one -- this drain only
            # consumes from a rank-local queue.
            while self.unhandled_batch_counter > 0:
                with nvtx_range("get_executed_batch"):
                    executed_batch = self.executed_batch_response_queue.get()
                self._handle_executed_batch(executed_batch)
                self.unhandled_batch_counter -= 1
            self.previous_batch = None
            for slot, pending_batch in enumerate(self.micro_batches):
                if pending_batch is not None:
                    self.micro_batches[slot] = None
                    self._release_overlap_request_id_holds(
                        pending_batch.scheduled_requests)

    def _broadcast_sample_state_loop(self):
        logger.debug(
            f"Starting broadcast sample state loop for pp_rank {self.dist.pp_rank}"
        )
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        # pkl5.Intracomm serializes send/recv through internal locks. Sharing
        # one communicator between the executor loop and this background
        # thread can serialize unrelated traffic or deadlock. Use the
        # communicator duplicated on the main thread so this thread does not
        # perform pkl5 operations on the worker's startup communicator.
        broadcast_mpi_comm = self._broadcast_mpi_comm
        assert broadcast_mpi_comm is not None
        set_thread_local_mpi_comm(broadcast_mpi_comm)
        try:
            while True:
                executed_batch = get_with_mpi_progress(
                    self.executed_batch_queue, self._pp_mpi_progress,
                    self._pp_mpi_progress_stop)
                if executed_batch is None:
                    break
                self._ring_broadcast_sample_state(executed_batch)
                # Do not wait for PP send handles here. The next
                # _ring_broadcast_sample_state call drains the previous isend
                # for the same microbatch_id before reusing that slot.
                #
                # Waiting here can hang during shutdown. Peer ranks may have
                # left this loop and moved to the next executor setup, so no
                # rank is polling the broadcast communicator. In that state,
                # pkl5's final MPI_Waitall can spin in ucp_worker_progress
                # because UCX rendezvous sends need receive-side progress to
                # complete.
                #
                # UCX workers are shared across communicators in the process.
                # Later MPI activity on the main communicator can still
                # advance these pending broadcast-comm sends, and they
                # complete before MPI_Finalize. (nvbug/6095421)
        finally:
            # Keep the duplicated communicator alive until process teardown.
            # With PP >= 3, the ring has asymmetric send/recv roles: the
            # second-last PP rank never issues an isend, so its broadcast
            # thread can exit with no pending sends. Freeing it tears down the
            # receive-side handle for peer ranks' in-flight isends; their
            # MPI_Test then stops making progress on the remaining pkl5
            # subsidiary requests, leaving wait_on_pp_send_handles spinning.
            # (nvbug/6095421)
            #
            # This retention is bounded: PyExecutor is created at most a few
            # times per process (KV-cache estimation executor and real
            # executor), and MPI reclaims the communicators on MPI_Finalize.
            set_thread_local_mpi_comm(None)

    def _sleep_wakeup_listener_loop(self) -> None:
        """Listener loop for sleep/wakeup control messages on non-rank-0 workers.

        Runs in a dedicated daemon thread on every non-rank-0 rank.  Blocks on
        ``_sleep_wakeup_comm.recv`` waiting for a control message from rank-0.
        ``PREPARE`` quiesces the rank and ACKs without changing VMM state;
        ``COMMIT`` executes the requested VMM operation
        (``release_with_tag`` or ``materialize_with_tag``), releases the local
        control barrier, and ACKs.  ``ABORT`` either releases the matching
        active control barrier or records the ``op_id`` so the executor loop can
        skip that control request when it arrives later.  ``SHUTDOWN`` ACKs
        rank-0 and breaks the loop cleanly.

        Safety notes:
        - ``_sleep_wakeup_comm`` is a dedicated duplicated MPI communicator, isolated
          from all regular executor MPI traffic.
        - The ``CONTROL_REQUEST_ID`` sentinel is broadcast to all ranks via the
          normal request-broadcaster path, so each non-rank-0 executor loop also
          enters ``_handle_control_request()`` and blocks on ``control_action_done``.
          This listener thread owns the ``control_action_done`` / ``control_request_barrier``
          lifecycle on non-rank-0 ranks:
            1. Wait on ``control_request_barrier`` to confirm the executor loop has
               drained all in-flight work (mirroring rank-0's ``control_action()``
               barrier handshake).
            2. ACK ``PREPARE`` while keeping the executor loop parked.
            3. On ``COMMIT``, perform the VMM operation with
               ``torch.cuda.synchronize()`` guards.
            4. Clear ``control_request_barrier`` (reset for the next cycle) then set
               ``control_action_done`` to unblock the executor loop.
            5. Send the final ACK to rank-0 only *after* step 4, so rank-0 cannot exit
               ``control_action()`` and resume broadcasting new requests before this
               rank's executor loop is guaranteed to have cleared the control barrier.
        - ``gc.collect()`` and ``torch.cuda.empty_cache()`` are safe to call
          from a non-main thread.
        """
        import gc
        import sys

        from tensorrt_llm._torch.virtual_memory import (materialize_with_tag,
                                                        release_with_tag)
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        torch.cuda.set_device(self.device_id)
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        set_thread_local_mpi_comm(self._sleep_wakeup_comm)
        materialized_op_id = None
        try:
            while True:
                msg = self._sleep_wakeup_comm.recv(source=0,
                                                   tag=_SleepWakeupTag.ACTION)
                if msg.get("action") == _SleepWakeupAction.SHUTDOWN:
                    logger.debug(
                        f"Sleep/wakeup listener (rank {self.dist.rank}): "
                        "received shutdown, exiting.")
                    self._sleep_wakeup_comm.send(
                        {
                            "status": "ok",
                            "error": None,
                            "phase": _SleepWakeupAction.SHUTDOWN,
                        },
                        dest=0,
                        tag=_SleepWakeupTag.ACK,
                    )
                    break
                # Use .get() so a missing "action" key surfaces as an unknown
                # action inside the try rather than a bare KeyError here.
                action = msg.get("action", "<unknown>")
                op_id = msg.get("op_id")
                error_msg = None
                abort_acknowledged = False
                release_control_request = True
                has_mnnvl_resources = False
                rebuilding_v2_kv = False
                try:
                    # Decode tags inside the try so KeyError / ValueError from
                    # a malformed message still results in an error ACK being
                    # sent via the finally below, rather than deadlocking rank-0.
                    tags = [ExecutorMemoryType(t) for t in msg["tags"]]
                    target_action = msg.get("target_action", action)
                    # Wait for the executor loop to drain all active requests and
                    # enter _handle_control_request().  It signals readiness by
                    # setting control_request_barrier (the same event rank-0's
                    # control_action() waits on locally).  This guarantees no
                    # in-flight CUDA kernels from the executor are still running
                    # on this rank when the VMM mapping is changed below.
                    if action == _SleepWakeupAction.ABORT:
                        # ABORT is sent after rank-0 fails to broadcast an
                        # ACTION to every peer.  If the matching control
                        # request is already parked, release it below.  If the
                        # ABORT arrived early, record it so _handle_control_request()
                        # can skip the matching sentinel later.  This keeps
                        # stale ABORT messages from clearing the wrong barrier
                        # or parking the listener thread forever.
                        error_msg = (
                            "rank 0 aborted sleep/wakeup before local "
                            f"execution: {msg.get('reason', 'unknown error')}")
                        release_control_request = False
                        if op_id is not None:
                            self._record_sleep_wakeup_abort(op_id,
                                                            error_msg,
                                                            release_active=True)
                            abort_acknowledged = True
                        logger.warning(f"Sleep/wakeup listener: {error_msg}")
                    elif action in (_SleepWakeupAction.PREPARE,
                                    _SleepWakeupAction.MATERIALIZE,
                                    _SleepWakeupAction.COMMIT,
                                    _SleepWakeupAction.SLEEP,
                                    _SleepWakeupAction.WAKEUP):
                        self.control_request_barrier.wait()
                        active_control_id = getattr(self, "_active_control_id",
                                                    None)
                        if op_id is not None and active_control_id != op_id:
                            error_msg = (
                                f"stale control message for op_id={op_id}; "
                                f"active control_id={active_control_id}")
                            release_control_request = False
                            logger.warning(
                                f"Sleep/wakeup listener: {error_msg}")
                        else:
                            if action == _SleepWakeupAction.PREPARE:
                                # Even failed synchronization leaves PREPARE
                                # parked until rank 0 sends the matching ABORT.
                                release_control_request = False
                            torch.cuda.synchronize()
                            if action == _SleepWakeupAction.PREPARE:
                                if target_action == _SleepWakeupAction.SLEEP:
                                    self.validate_sleep_tags(tags)
                                    self.validate_sleep_config(tags)
                                    self.validate_memory_release(tags)
                                # Prepared means this rank is quiesced and
                                # ready to commit, but VMM state is unchanged.
                                has_mnnvl_resources = (
                                    self._has_mnnvl_checkpoint_resources(tags))
                                rebuilding_v2_kv = (
                                    target_action == _SleepWakeupAction.WAKEUP
                                    and ExecutorMemoryType.KV_CACHE in tags
                                    and bool(
                                        getattr(self, "_kv_memory_resources",
                                                lambda: ())()))
                            elif target_action == _SleepWakeupAction.SLEEP:
                                self._run_mnnvl_checkpoint_resources(
                                    target_action, tags)
                                self.invalidate_v1_prefix_cache_for_sleep(tags)
                                release_with_tag(*tags, resource=self)
                                torch.cuda.synchronize()
                                gc.collect()
                                torch.cuda.empty_cache()
                            elif target_action == _SleepWakeupAction.WAKEUP:
                                if action == _SleepWakeupAction.MATERIALIZE:
                                    release_control_request = False
                                if msg.get("materialized", False):
                                    if op_id is None or op_id != materialized_op_id:
                                        raise RuntimeError(
                                            "MNNVL wake lacks local materialization"
                                        )
                                else:
                                    materialize_with_tag(*tags, resource=self)
                                    torch.cuda.synchronize()
                                if action == _SleepWakeupAction.MATERIALIZE:
                                    materialized_op_id = op_id
                                else:
                                    materialized_op_id = None
                                    self._run_mnnvl_checkpoint_resources(
                                        target_action, tags)
                            else:
                                error_msg = (
                                    f"unknown target action '{target_action}'")
                                logger.warning(
                                    f"Sleep/wakeup listener: {error_msg}, ignoring."
                                )
                    else:
                        error_msg = f"unknown action '{action}'"
                        logger.warning(
                            f"Sleep/wakeup listener: {error_msg}, ignoring.")
                except Exception as exc:
                    # This is the control-message boundary. Native KV errors
                    # must be ACKed without terminating the listener before ABORT.
                    error_msg = (f"rank {self.dist.rank} '{action}' failed: "
                                 f"{exc}\n{traceback.format_exc()}")
                    logger.error(f"Sleep/wakeup listener: {error_msg}")
                finally:
                    # Always ACK so rank-0 does not deadlock; carry error
                    # details so rank-0 can raise after all ranks respond.
                    # If a BaseException bypassed the message boundary, detect
                    # it via sys.exc_info()
                    # so the ACK correctly reflects failure rather than falsely
                    # reporting status=ok while the thread is unwinding.
                    if error_msg is None and sys.exc_info()[0] is not None:
                        exc = sys.exc_info()[1]
                        error_msg = (
                            f"rank {self.dist.rank} '{action}' failed with "
                            f"uncaught {type(exc).__name__}: {exc!r}\n"
                            f"{traceback.format_exc()}")
                        logger.error(f"Sleep/wakeup listener: {error_msg}")
                    # Unblock the executor loop that is waiting in
                    # _handle_control_request().  Clear control_request_barrier
                    # first so that it is clean for the next sleep/wakeup cycle
                    # before the executor loop resumes and could potentially
                    # set it again.  Only then signal control_action_done.
                    if release_control_request:
                        self.control_request_barrier.clear()
                        self.control_action_done.set()
                    # Send the ACK to rank-0 only after the executor loop on
                    # this rank has been unblocked.  This prevents rank-0 from
                    # exiting control_action() and broadcasting new requests
                    # before our executor loop has cleared its control barrier
                    # and is ready to participate in the next collective.
                    ack_error = None if abort_acknowledged else error_msg
                    ack = {
                        "status": "ok" if ack_error is None else "error",
                        "error": ack_error,
                        "op_id": op_id,
                        "phase": action,
                        "has_mnnvl_resources": has_mnnvl_resources,
                    }
                    if abort_acknowledged:
                        ack["reason"] = error_msg
                    if rebuilding_v2_kv:
                        ack["rebuilding_v2_kv"] = True
                    self._sleep_wakeup_comm.send(
                        ack,
                        dest=0,
                        tag=_SleepWakeupTag.ACK,
                    )
        except (OSError, RuntimeError):
            # A failed listener cannot notify a leader waiting without a
            # deadline for healthy materialization. Terminate the MPI job.
            propagate_hard_kill(diagnostics=False,
                                communicator=self._sleep_wakeup_comm)
            raise
        finally:
            set_thread_local_mpi_comm(None)

    def _mnnvl_checkpoint_resources(
        self,
        tags: list[ExecutorMemoryType],
    ) -> list["CheckpointableCommunication"]:
        """Return unique native MNNVL MoE resources selected by engine tags."""
        from tensorrt_llm._torch.moe.fused_moe.communication.base import \
            CheckpointableCommunication

        selected_engines = []
        if ExecutorMemoryType.MODEL_ENGINE_MAIN in tags:
            selected_engines.append(self.model_engine)
        if ExecutorMemoryType.MODEL_ENGINE_DRAFT in tags and self.draft_model_engine is not None:
            selected_engines.append(self.draft_model_engine)

        resources: list[CheckpointableCommunication] = []
        seen = set()
        for engine in selected_engines:
            model = getattr(engine, "model", None)
            if model is None:
                continue
            for module in model.modules():
                resource = getattr(module, "comm", None)
                if not isinstance(resource, CheckpointableCommunication):
                    continue
                key = resource.checkpoint_resource_key()
                if key in seen:
                    continue
                seen.add(key)
                resources.append(resource)
        return resources

    def _has_mnnvl_checkpoint_resources(
        self,
        tags: list[ExecutorMemoryType],
    ) -> bool:
        return bool(self._mnnvl_checkpoint_resources(tags))

    def _run_mnnvl_checkpoint_resources(
        self,
        action: _SleepWakeupAction,
        tags: list[ExecutorMemoryType],
    ) -> None:
        """Execute process-local native MNNVL hooks while the engine is parked."""
        resources = self._mnnvl_checkpoint_resources(tags)
        if action == _SleepWakeupAction.SLEEP:
            for resource in resources:
                resource.checkpoint_prepare()
            return
        if action == _SleepWakeupAction.WAKEUP:
            for resource in resources:
                resource.checkpoint_restore()
            return
        raise ValueError(f"unknown MNNVL checkpoint action '{action}'")

    def _ring_broadcast_sample_state(
        self,
        executed_batch: Optional[BatchStatePP],
    ) -> None:
        if executed_batch is None:
            return

        tag = PPCommTag.SAMPLE_STATE
        microbatch_id = executed_batch.microbatch_id
        sample_state = executed_batch.sample_state
        requests = sample_state.requests

        if self.dist.is_last_pp_rank:
            # The other ranks only get the host part of the state; the sampler
            # completes it with what they need of the step before it leaves.
            stream = self._beam_relay_stream
            if stream is not None and sample_state.sampler_event is not None:
                sample_state.sampler_event.synchronize()
            relay_context = torch.cuda.stream(
                stream) if stream is not None else nullcontext()
            with relay_context:
                try:
                    self.sampler.prepare_pp_relay(sample_state)
                except Exception as exc:
                    logger.error(traceback.format_exc())
                    executed_batch.relay_error = (
                        "Preparing the sample-state relay on the last pipeline rank failed: "
                        f"{type(exc).__name__}: {exc}")
            # The loop synchronized this batch's sampler before relaying it,
            # so its capturable guided decoder failures are complete; they
            # ride the relay with the others.
            executed_batch.guided_decoder_failures = (
                executed_batch.guided_decoder_failures +
                self._take_capturable_guided_failures(executed_batch))
        else:
            # Receive tokens from previous pp rank (w.r.t model forward direction)
            with nvtx_range("recv_sample_state"):
                (sample_state.host, py_result_diffs,
                 executed_batch.guided_decoder_failures,
                 executed_batch.relay_error) = self.dist.recv_object(
                     src=self.dist.prev_pp_rank,
                     tag=tag,
                 )

            for request, py_result_diff in zip(requests, py_result_diffs):
                request.py_result.apply_diff(py_result_diff)

        self.executed_batch_response_queue.put(executed_batch)

        # Send tokens to next pp rank (w.r.t model forward direction)
        # Second last rank does not need to since last rank has original decoded tokens
        if not self.dist.is_second_last_pp_rank:
            py_result_diffs = []
            host = None
            if executed_batch.relay_error is None:
                host = sample_state.host
                for request in requests:
                    diff = request.py_result.get_diff()
                    py_result_diffs.append(diff)
                    request.py_result.reset_diff()
            self.wait_on_pp_send_handles(self.send_handles, microbatch_id)
            with nvtx_range("send_sample_state"):
                self.send_handles[microbatch_id] = self.dist.isend_object(
                    (host, py_result_diffs,
                     executed_batch.guided_decoder_failures,
                     executed_batch.relay_error),
                    dest=self.dist.next_pp_rank,
                    tag=tag,
                )

    def _progress_idle_pp_iteration(self, executed_batch_num: int,
                                    can_queue: bool) -> None:
        """Advance what executed-batch handling drives, when no batch executed.

        Both arguments agree on every rank: ``executed_batch_num`` is
        broadcast along the PP ring and ``can_queue`` follows the propagated
        schedule, so the calls below stay symmetric. With a batch queued, one
        executes soon and drives them; otherwise responses buffered outside a
        batch (first-token finishes, transfer errors) are flushed and deferred
        PP terminations advance, so finished requests release their blocks
        while nothing executes.
        """
        if executed_batch_num != 0:
            return
        if can_queue:
            self._progress_recompute_pause_termination_if_idle(
                executed_batch_num)
            return
        self._flush_pending_transfer_responses()
        if self._disagg_pp_termination_handler is not None:
            self._disagg_pp_termination_handler.terminate_pending_requests()
        elif self._pending_recompute_pause_ids:
            raise RuntimeError(
                "Deferred recompute pause requires a PP termination handler")

    def _progress_recompute_pause_termination_if_idle(
            self, executed_batch_num: int) -> None:
        """Advance deferred recompute teardown when no batch can drive it."""
        if executed_batch_num != 0 or not self._pending_recompute_pause_ids:
            return
        if self._disagg_pp_termination_handler is None:
            raise RuntimeError(
                "Deferred recompute pause requires a PP termination handler")
        self._disagg_pp_termination_handler.terminate_pending_requests()

    def _handle_executed_batch(self,
                               executed_batch: Optional[BatchStatePP]) -> None:
        finished_requests = []
        if executed_batch is not None:
            with torch.cuda.nvtx.range("_handle_executed_batch_pp"):
                scheduled_requests = executed_batch.scheduled_requests
                resource_batch = scheduled_requests
                relay_errors = [executed_batch.relay_error]
                if (self.dist.tp_size > 1
                        or self.dist.cp_size > 1) and self.max_beam_width > 1:
                    if not self.enable_attention_dp:
                        relay_errors = self.dist.tp_cp_allgather(
                            executed_batch.relay_error, small_payload=True)
                    elif self.dist.cp_size > 1:
                        relay_errors = self.dist.cp_allgather(
                            executed_batch.relay_error, small_payload=True)
                relay_error = next(
                    (error for error in relay_errors if error is not None),
                    None)
                if relay_error is not None:
                    # A receiver can still have this microbatch's forward in flight.
                    sampler_event = executed_batch.sample_state.sampler_event
                    if sampler_event is not None:
                        sampler_event.synchronize()
                    batch_ids = {
                        id(req)
                        for req in executed_batch.sample_state.requests
                    }
                    active_batch = [
                        req for req in self.active_requests
                        if id(req) in batch_ids
                    ]
                    if active_batch:
                        self._handle_errors(relay_error, requests=active_batch)
                    surviving_ids = {
                        id(req)
                        for req in self.active_requests
                        if id(req) not in batch_ids
                    }
                    resource_batch = copy.copy(scheduled_requests)
                    resource_batch.context_requests_chunking = [
                        req
                        for req in scheduled_requests.context_requests_chunking
                        if id(req) in surviving_ids
                    ]
                    resource_batch.context_requests_last_chunk = [
                        req for req in
                        scheduled_requests.context_requests_last_chunk
                        if id(req) in surviving_ids
                    ]
                    resource_batch.generation_requests = [
                        req for req in scheduled_requests.generation_requests
                        if id(req) in surviving_ids
                    ]
                    # The relay error supersedes guided failures for this batch.
                    self._take_capturable_guided_failures(executed_batch)
                else:
                    self._update_requests(executed_batch.sample_state)
                    if self.speculation_gate is not None:
                        self._update_batch_acceptance_rate(
                            executed_batch.scheduled_requests,
                            executed_batch.sample_state,
                            iteration_id=self.iter_counter)

                if self._is_kv_manager_v2:
                    self._update_v2_context_resources(resource_batch)
                    self._update_v2_generation_resources(resource_batch)
                if relay_error is None:
                    self._handle_guided_decoder_errors(
                        scheduled_requests,
                        executed_batch.guided_decoder_failures)
                    if self.kv_cache_transceiver:
                        failed_ids = {
                            request_id
                            for request_id, _ in
                            executed_batch.guided_decoder_failures
                        }
                        finished_ctx_reqs = [
                            req for req in
                            scheduled_requests.context_requests_last_chunk
                            if req.py_request_id not in failed_ids
                        ]
                        self._send_kv_async(finished_ctx_reqs)
                self._flush_pending_transfer_responses()
                if relay_error is None:
                    self._handle_nonfinite_logits(executed_batch.sample_state)
                # Rides on _handle_responses' gather; see
                # _process_previous_batch.
                self._merge_pending_transfer_responses()
                self._handle_canceled_requests()

                finished_requests = self._handle_responses(
                    handled_inflight_ids=scheduled_requests.
                    added_inflight_req_ids)
                # Complete ctx send sessions AFTER responses are created so
                # _handle_responses sees the request before it is terminated.
                self.disagg.reap_context_sends(0)
                self.resource_manager.update_resources(
                    resource_batch,
                    self.model_engine.attn_metadata,
                    self.model_engine.kv_cache_dtype_byte_size,
                    skip_kv_cache_manager=self._is_kv_manager_v2)

                self._remove_inflight_ids(scheduled_requests)

        self.disagg.check_transfer_timeouts(only_with_context_sends=True)

        if self._disagg_pp_termination_handler is not None:
            self._disagg_pp_termination_handler.terminate_pending_requests()

        if executed_batch is not None:
            self._commit_kv_cache_stats(executed_batch.scheduled_requests)

        if self.enable_iter_perf_stats and executed_batch is not None:
            self._process_iter_stats(
                finished_requests,
                self.active_requests,
                executed_batch,
                executed_batch.microbatch_id % self.dist.pp_size,
            )

        # Drain the synced-collective buffers outside the per-rank-divergent
        # ``executed_batch is not None`` branch.  handle_executed_batches
        # invokes this helper the same number of times on every rank
        # (broadcast count), so the flushes are rank-symmetric.
        self.disagg.handle_timeouts_synced()
        self._flush_iter_stats_synced()
        if executed_batch is not None:
            self._release_overlap_request_id_holds(
                executed_batch.scheduled_requests)

    @nvtx_range("wait_on_pp_send_handles")
    def wait_on_pp_send_handles(self, send_handles, microbatch_id):
        if send_handles[microbatch_id] is not None:
            send_handles[microbatch_id].wait()
            send_handles[microbatch_id] = None

    def _drain_relay_sends_before_forward(self, microbatch_id: int) -> None:
        """Wait on the inline relay isends whose matching recv is posted this
        iteration, so a forward blocked in a native call cannot starve it.

        Ranks other than the last relay each sample state in the iteration
        they receive it, so every isend they still hold was matched last
        iteration and the full sweep only clears finished handles.

        The last rank originates the ring, and the first rank posts the
        matching recv only ``pp_size - 2`` iterations later, when its
        executed-microbatch cursor reaches that slot. Waiting on such a slot
        earlier blocks this rank on a recv the peer issues after its next
        top-of-loop collectives (the disagg transfer consensus, for one),
        which cannot complete without this rank: with pp >= 4 and a
        rendezvous-size sample state that is a deadlock. Wait only on the slot
        the first rank relays this iteration; later slots are drained on the
        iteration their recv is due, ahead of that iteration's forward.
        """
        if not self.dist.is_last_pp_rank:
            for mb in range(self.num_micro_batches):
                self.wait_on_pp_send_handles(self.send_handles, mb)
            return
        # Same offset the non-last ranks apply to pick their executed
        # microbatch in stage 2 of this iteration.
        due_microbatch_id = (microbatch_id + 1 -
                             self.dist.pp_size) % self.num_micro_batches
        self.wait_on_pp_send_handles(self.send_handles, due_microbatch_id)

    def _stage_dspark_confidence(self, worker, planner) -> None:
        buffer = worker.staged_confidence_buffer()
        if buffer is None:
            return
        worker.bump_draft_seq()
        planner.stage_confidence(buffer)

    def _dspark_confidence_draft_len(self,
                                     scheduled_batch: ScheduledRequests) -> int:
        """Agree one DSpark verify shape and stage confidence asynchronously."""
        max_draft_len = self.model_engine.max_draft_len
        worker = self.model_engine._get_spec_worker()
        planner = getattr(worker, "verify_planner", None)
        if planner is None:
            return max_draft_len

        runtime_cost_table = getattr(self.model_engine,
                                     "_dspark_sps_cost_table", None)
        if runtime_cost_table is not None and planner.cost_table is not runtime_cost_table:
            planner.install_runtime_cost_table(runtime_cost_table)

        gen_requests = scheduled_batch.generation_requests
        is_distributed = self.dist is not None and self.dist.tp_size > 1
        compute_windows = bool(
            getattr(self.model_engine, "_dspark_trims_submitted_tokens", False))

        ragged_lens = None
        device_budget = None
        exact_local = None
        exact_table = planner.exact_cost_table
        if exact_table is None:
            raise RuntimeError(
                "DSpark confidence scheduling has no authenticated exact SPS table"
            )
        exact_cells = tuple(
            getattr(self.model_engine, "_dspark_exact_candidate_cells", ()))
        if not exact_cells:
            exact_cells = exact_table.candidate_cells()
        exact_requests, exact_zero_real_adp_dummy = (
            _classify_dspark_exact_generation_rows(gen_requests))

        # A stale capacity must never re-rank a later batch.
        self.model_engine._dspark_device_budget = None
        # Steps with context requests keep full verification.
        if (compute_windows and not scheduled_batch.context_requests
                and exact_requests is not None):
            exact_rows = [
                worker.confidence_row_for(request.py_request_id)
                for request in exact_requests
            ]
            exact_local = planner.prepare_exact_sps_decision(
                num_gen_requests=len(exact_requests), rows=exact_rows)

        exact_yield_scale = 1_000_000
        exact_identity_words = tuple(
            getattr(
                self.model_engine,
                "_dspark_exact_identity_words",
                exact_table.collective_identity_words,
            ))
        native_yield_wire, compact_yields_wire = _encode_dspark_exact_expected_yields(
            exact_local=exact_local,
            num_cells=len(exact_cells),
            yield_scale=exact_yield_scale,
        )
        runner = cast(DSparkCUDAGraphRunner,
                      self.model_engine.cuda_graph_runner)
        local_payload = [
            1 if exact_local is not None else 0,
            int(exact_local.num_requests) if exact_local is not None else 0,
            1 if scheduled_batch.can_run_cuda_graph else 0,
            len(exact_cells),
            *exact_identity_words,
            native_yield_wire,
            *compact_yields_wire,
            int(scheduled_batch.batch_size),
            1 if planner.max_verify_len in getattr(
                runner, "padding_dummy_requests", {}) else 0,
            1 if planner.max_verify_len in getattr(
                runner, "secondary_padding_dummy_requests", {}) else 0,
        ]
        payloads = (self.dist.tp_allgather_int64(local_payload).tolist()
                    if is_distributed else [local_payload])

        exact_payload_end = _DSPARK_EXACT_WIRE_PREFIX_LEN + len(exact_cells)
        expected_payload_len = exact_payload_end + _DSPARK_ADP_WIRE_TRAILER_LEN
        if any(len(payload) != expected_payload_len for payload in payloads):
            raise RuntimeError(
                "DSpark ADP agreement payload has an inconsistent shape")

        exact_cell_counts = [int(payload[3]) for payload in payloads]
        exact_identities = [
            tuple(int(value) for value in payload[4:12]) for payload in payloads
        ]
        if (len(set(exact_cell_counts)) != 1
                or exact_cell_counts[0] != len(exact_cells)
                or len(set(exact_identities)) != 1):
            raise RuntimeError(
                "DSpark exact SPS ranks disagree on the authenticated "
                "(G,V), T(G,V), or minimum-gain table identity")

        all_can_graph = all(int(payload[2]) for payload in payloads)
        peer_stats = None
        exact_policy_agreed = bool(all(int(payload[0]) for payload in payloads))
        if not exact_policy_agreed:
            exact_local = None

        batch_size_index = exact_payload_end
        padding_dummy_index = exact_payload_end + 1
        secondary_padding_dummy_index = exact_payload_end + 2
        peer_batch_sizes = tuple(
            int(payload[batch_size_index]) for payload in payloads)
        widest_batch_size = max(peer_batch_sizes, default=0)
        common_padded_batch_size = runner._round_up_batch_size_with_draft_len(
            widest_batch_size, planner.max_verify_len)
        padding_needed = any(
            int(payload[batch_size_index]) != common_padded_batch_size
            for payload in payloads)
        padding_supported = bool(
            not padding_needed
            or (runner.padding_enabled
                and common_padded_batch_size <= runner.config.batch_size))
        padding_ready = bool(
            common_padded_batch_size > 0 and padding_supported and all(
                int(payload[batch_size_index]) == common_padded_batch_size
                or int(payload[padding_dummy_index]) for payload in payloads))
        agreement = ADPShapeAgreement(
            iteration=int(self.iter_counter),
            batch_identity=id(scheduled_batch),
            local_batch_size=int(scheduled_batch.batch_size),
            peer_batch_sizes=peer_batch_sizes,
            all_can_graph=all_can_graph,
            widest_batch_size=widest_batch_size,
            graph_batch_size=common_padded_batch_size,
            draft_len=int(planner.max_verify_len),
            padding_ready=padding_ready,
        )
        runner.adp_shape_agreement = agreement
        if not agreement.can_queue:
            runner.agreed_ragged_bucket = None
            runner.ragged_pad_verify_len = 0
            runner.ragged_zero_real_high_rows = 0
            for request in gen_requests:
                request.py_verify_len = None
            return int(planner.max_verify_len)

        exact_shape = None
        if exact_local is not None:
            if not all_can_graph:
                exact_local = None
            else:
                common_graph_batch_size = _dspark_exact_common_graph_batch_size(
                    payloads, runner._round_up_batch_size)
                if common_graph_batch_size == 0:
                    exact_local = None
                else:
                    from ..speculative.dspark_planner import \
                        select_exact_sps_candidate

                    cost_profiler = getattr(self, "_dspark_cost_profiler", None)
                    if cost_profiler is not None:
                        # Cost profiling: a fixed schedule replaces the policy.
                        selected_verifier_budget = cost_profiler.choose(
                            iteration=int(self.iter_counter),
                            graph_batch_size=common_graph_batch_size,
                            budgets=(0, ) +
                            exact_table.production_candidate_budgets(
                                common_graph_batch_size),
                            all_ranks_full=all(
                                int(payload[1]) == common_graph_batch_size
                                for payload in payloads),
                        )
                    else:
                        (
                            native_expected_yield,
                            compact_expected_yields,
                        ) = _decode_dspark_exact_expected_yields(
                            payloads=payloads,
                            exact_cells=exact_cells,
                            graph_batch_size=common_graph_batch_size,
                            yield_scale=exact_yield_scale,
                        )
                        selected_verifier_budget = select_exact_sps_candidate(
                            graph_batch_size=common_graph_batch_size,
                            native_expected_yield=native_expected_yield,
                            compact_expected_yields=compact_expected_yields,
                            cost_table=exact_table,
                        )
                    if selected_verifier_budget == 0 or not (
                            _dspark_exact_secondary_padding_ready(
                                payloads,
                                graph_batch_size=common_graph_batch_size,
                                verifier_budget=selected_verifier_budget,
                                secondary_ready_index=
                                secondary_padding_dummy_index,
                            )):
                        exact_local = None
                    else:
                        ragged_lens, local_exact_budget, exact_pad_tokens = (
                            planner.allocate_exact_sps_candidate(
                                exact_local,
                                graph_batch_size=common_graph_batch_size,
                                verifier_budget=selected_verifier_budget,
                            ))
                        if is_distributed and not self.enable_attention_dp:
                            ragged_lens = _dspark_tp_shared_ragged_lens(
                                self.dist, ragged_lens)
                        if exact_local.num_requests == 0:
                            if not exact_zero_real_adp_dummy:
                                raise RuntimeError(
                                    "zero-real exact SPS allocation has no "
                                    "authenticated attention-DP dummy row")
                            _, remainder = divmod(selected_verifier_budget,
                                                  common_graph_batch_size)
                            scheduled_tokens = int(exact_pad_tokens) + int(
                                remainder > 0)
                            ragged_lens = [scheduled_tokens - 1]
                        exact_shape = (
                            common_graph_batch_size,
                            selected_verifier_budget,
                            exact_pad_tokens,
                        )
                        if planner.device_windows and local_exact_budget > 0:
                            device_budget = int(local_exact_budget)

                        from ..speculative.dspark_verify import \
                            _exact_cell_geometry

                        peer_stats = []
                        for payload in payloads:
                            peer_rows = int(payload[1])
                            peer_geometry = _exact_cell_geometry(
                                num_real=peer_rows,
                                graph_batch_size=common_graph_batch_size,
                                verifier_budget=selected_verifier_budget,
                                min_verify_len=planner.cfg.min_verify_len,
                                max_verify_len=planner.max_verify_len,
                            )
                            if peer_geometry is None:
                                raise RuntimeError(
                                    "Selected exact SPS cell is infeasible for "
                                    f"peer rows={peer_rows}, "
                                    f"G={common_graph_batch_size}, "
                                    f"V={selected_verifier_budget}")
                            _, peer_real_tokens, _ = peer_geometry
                            peer_stats.append([
                                peer_rows, peer_real_tokens,
                                1 if all_can_graph else 0
                            ])

        bucket = None
        ragged_active = False
        if ragged_lens is not None:
            if exact_shape is None:
                raise RuntimeError(
                    "DSpark exact allocation produced no measured graph shape")
            if all_can_graph:
                bucket = self.model_engine.fit_ragged_verify_lens(
                    gen_requests,
                    ragged_lens,
                    peer_stats=peer_stats,
                    exact_shape=exact_shape,
                    exact_zero_real=exact_zero_real_adp_dummy,
                )
                ragged_active = bucket is not None
                if ragged_active and device_budget is not None:
                    self.model_engine._dspark_device_budget = int(device_budget)
            else:
                runner.agreed_ragged_bucket = None
                runner.ragged_pad_verify_len = 0
                runner.ragged_zero_real_high_rows = 0
                for request, window in zip(gen_requests, ragged_lens):
                    request.py_verify_len = int(window)
                ragged_active = True

        reuse_graph_shape = bool(exact_policy_agreed and runner.enabled
                                 and all_can_graph and padding_ready
                                 and not runner.config.use_mrope)
        _validate_dspark_exact_bucket(exact_shape=exact_shape, bucket=bucket)
        if (reuse_graph_shape and exact_shape is not None
                and exact_shape[0] != common_padded_batch_size):
            raise RuntimeError(
                "DSpark exact policy selected a graph batch size that "
                "disagrees with the cached ADP padding shape")
        runner.adp_shape_agreement = dataclasses.replace(
            agreement,
            ragged_bucket=None if bucket is None else int(bucket),
            reuse_graph_shape=reuse_graph_shape,
        )

        if not ragged_active:
            for request in gen_requests:
                request.py_verify_len = None
            runner.agreed_ragged_bucket = None
            runner.ragged_pad_verify_len = 0
            runner.ragged_zero_real_high_rows = 0

        self._stage_dspark_confidence(worker, planner)
        return int(planner.max_verify_len)

    def _handle_dynamic_draft_len(self,
                                  scheduled_batch: ScheduledRequests) -> None:
        """Synchronize draft width and confidence policy before KV admission."""
        spec_config = getattr(self.model_engine, "spec_config", None)
        confidence_driven = bool(
            spec_config is not None
            and getattr(spec_config, "enable_confidence_scheduling", False))
        if not confidence_driven or self.speculation_permanently_disabled:
            # Main owns the static, scheduled and disabled draft-buffer rules.
            self.runtime_draft_len = update_draft_len(
                self.model_engine,
                scheduled_batch,
                speculation_permanently_disabled=self.
                speculation_permanently_disabled)
            return

        runner = cast(DSparkCUDAGraphRunner,
                      self.model_engine.cuda_graph_runner)
        runner.set_policy_iteration(self.iter_counter)
        signature = (
            int(self.iter_counter),
            id(scheduled_batch),
            int(scheduled_batch.batch_size),
            int(scheduled_batch.num_context_requests),
            int(scheduled_batch.num_generation_requests),
        )
        if getattr(self, "_dspark_dynamic_handled_signature",
                   None) == signature:
            return
        runtime_draft_len = self._dspark_confidence_draft_len(scheduled_batch)
        agreement = runner.adp_shape_agreement
        if (agreement is not None and agreement.matches(
                scheduled_batch, self.iter_counter, padded=False)
                and not agreement.can_queue):
            self.runtime_draft_len = runtime_draft_len
        else:
            self.runtime_draft_len = update_draft_len(
                self.model_engine, scheduled_batch, draft_len=runtime_draft_len)
        self._dspark_dynamic_handled_signature = signature

    def _dspark_adp_shape_cache_enabled(self) -> bool:
        runner = getattr(self.model_engine, "cuda_graph_runner", None)
        return bool(
            self.enable_attention_dp and self.dist is not None
            and self.dist.tp_size > 1 and runner is not None
            and getattr(self.model_engine, "_dspark_confidence_enabled", False)
            and getattr(self, "kv_connector_manager", None) is None
            and getattr(self, "kv_cache_transceiver", None) is None
            and getattr(self, "drafter", None) is None
            and getattr(self, "_pp_rebalance_drain_iters", None) is None)

    def _initialize_remote_tail_adp(self) -> None:
        """Reserve the execution-only idle row after final KV/graph warmup."""
        model = getattr(self.model_engine.model, "model", None)
        if (not self.enable_attention_dp
                or not getattr(model, "disagg_remote_tail_replay", False)
                or getattr(model, "disagg_context_only", False)
                or self.kv_cache_transceiver is None or getattr(
                    self.kv_cache_manager, "is_estimating_kv_cache", False)):
            return
        runner = self.model_engine.cuda_graph_runner
        spec_config = self.model_engine.spec_config
        supports_speculation = spec_config is None or (
            spec_config.spec_dec_mode.is_dspark() and cast(
                DSparkDecodingConfig, spec_config).draft_is_embedded_in_target)
        if (not isinstance(get_llm_scheduler(self.scheduler),
                           KVCacheV2Scheduler) or self.dist.pp_size != 1
                or self.dist.cp_size != 1 or not supports_speculation
                or self.max_beam_width != 1 or runner is None
                or not runner.enabled or not runner.padding_enabled):
            raise ValueError(
                "Conditional disaggregation with attention DP requires V2 "
                "scheduling, PP=CP=1, beam width 1, speculation disabled or "
                "embedded DSpark, and padded decode CUDA graphs")
        # Draft-length changes must not allocate idle-rank KV during a forward.
        for draft_len in range(get_static_draft_len(spec_config) + 1):
            dummy = runner._get_or_create_padding_dummy(self.resource_manager,
                                                        draft_len)
            if dummy is None:
                raise RuntimeError(
                    "Conditional disaggregation with attention DP could not "
                    f"reserve its CUDA graph padding request for draft length {draft_len} "
                    "at startup")
        self._enable_remote_tail_adp = True

    def _snapshot_remote_tail_phase_work(
        self, active_requests: List[LlmRequest]
    ) -> tuple[frozenset[int], frozenset[int]]:
        context_ids = set()
        generation_ids = set()
        for request in active_requests:
            if (request.is_dummy or request.request_id in self.inflight_req_ids
                    or
                    not self.scheduler.is_request_in_schedulable_state(request)
                ):
                continue
            if request.state in (LlmRequestState.CONTEXT_INIT,
                                 LlmRequestState.ENCODER_INIT):
                context_ids.add(request.request_id)
            else:
                generation_ids.add(request.request_id)
        return frozenset(context_ids), frozenset(generation_ids)

    def _select_remote_tail_phase(
        self,
        all_rank_states: List[RankState],
        context_ids: frozenset[int],
        generation_ids: frozenset[int],
    ) -> None:
        has_context = any(state.num_context_requests
                          for state in all_rank_states)
        has_generation = any(state.num_generation_requests
                             for state in all_rank_states)
        if has_context and has_generation:
            phase = RemoteTailPhase.MIXED
        elif has_context:
            phase = RemoteTailPhase.CONTEXT
        elif has_generation:
            phase = RemoteTailPhase.DECODE
        else:
            phase = RemoteTailPhase.NONE
        self._remote_tail_phase = phase
        scheduler = cast(KVCacheV2Scheduler, get_llm_scheduler(self.scheduler))
        scheduler.set_remote_tail_phase(phase, context_ids, generation_ids)

    @nvtx_range("_can_queue")
    def _can_queue(self, scheduled_batch):

        # can_queue_this_rank is for case that the batch is not empty on this rank, but empty on other ranks
        # For bs == 1, we cannot pad dummy request to make the batch non-empty since it will cause the batch size to be 2.
        # 1 for dummy request, 1 for the yet-to-complete but not-yet-updated request.
        runner = getattr(self.model_engine, "cuda_graph_runner", None)
        if self._dspark_adp_shape_cache_enabled():
            signature = (
                int(self.iter_counter),
                id(scheduled_batch),
                int(scheduled_batch.batch_size),
                int(scheduled_batch.num_context_requests),
                int(scheduled_batch.num_generation_requests),
            )
            if getattr(self, "_dspark_dynamic_handled_signature",
                       None) != signature:
                runner.adp_shape_agreement = None
            self._handle_dynamic_draft_len(scheduled_batch)
            agreement = runner.adp_shape_agreement
            if agreement is not None and agreement.matches(
                    scheduled_batch, self.iter_counter, padded=False):
                return agreement.can_queue, agreement.can_queue_this_rank
        elif runner is not None:
            # Optional surfaces can mutate the request set after policy
            # selection, so never reuse their preceding agreement.
            runner.adp_shape_agreement = None

        # With a shared encoder TP pass, the vote also carries whether this
        # rank has MM encoder work. That decides if the next encoder step
        # runs; _fetch_new_requests opens it for new requests.
        mm_column = [
            int(
                any(
                    getattr(request, "py_mm_encoder_state", None) is not None
                    for request in self.active_requests))
        ] if getattr(self, "_mm_encoder_collective", False) else []
        if getattr(self, "_enable_remote_tail_adp", False):
            # An idle execution row needs no active-request or sampler slot.
            # Still veto an all-empty fleet (e.g. cancellations after the vote).
            effective_size = scheduled_batch.batch_size or int(
                scheduled_batch.is_attention_dp_phase_idle)
            if 0 not in self.model_engine.cuda_graph_runner.padding_dummy_requests:
                effective_size = -1
            sizes = self.dist.tp_allgather_int64(
                [effective_size, scheduled_batch.batch_size] + mm_column)
            if mm_column:
                self._mm_encoder_work_possible = bool(sizes[:, -1].any())
            if (sizes[:, 0] < 0).any():
                raise RuntimeError(
                    "Conditional attention-DP execution lost its reserved "
                    "CUDA graph padding request on at least one rank")
            can_queue = bool((sizes[:, 0] > 0).all()
                             and (sizes[:, 1] > 0).any())
            can_queue_this_rank = scheduled_batch.batch_size > 0
        elif self.enable_attention_dp:
            # Stash contract (enable_packed_sync): the post-schedule packed
            # exchange already carried every rank's batch size; use it if
            # present, otherwise gather. The stash is set by rank-uniform
            # code, so every rank takes the same branch.
            packed = getattr(self, "_packed_can_queue", None)
            if packed is not None:
                self._packed_can_queue = None
                return packed
            # Vote over TP x CP. The helix CP ranks of one DP rank run each
            # forward together, but their batch sizes can differ: one CP rank
            # can pad a dummy request that its peer failed to allocate. With
            # cp_size == 1 this is the TP gather.
            rows = self.dist.tp_cp_allgather_int64(
                [scheduled_batch.batch_size] + mm_column)
            if mm_column:
                self._mm_encoder_work_possible = bool(rows[:, -1].any())
            batch_sizes = rows[:, 0]
            can_queue = bool(batch_sizes.all())
            # Rows are TP-major, CP-minor. The CP peers of this DP rank decide
            # together whether to defer the previous batch.
            cp_rows = batch_sizes.reshape(-1, self.dist.cp_size)
            can_queue_this_rank = bool(cp_rows[self.dist.tp_rank].any())
        else:
            can_queue = can_queue_this_rank = scheduled_batch.batch_size > 0

        return can_queue, can_queue_this_rank

    def _open_mm_encoder_step_for(
            self, new_requests: Iterable[RequestQueueItem]) -> None:
        """Open the next shared encoder step if a new request has raw MM inputs.

        Every rank sees the same new requests, so all ranks agree.
        """
        if any(
                needs_multimodal_item_encoding(_queued_mm_encoder_data(item))
                for item in new_requests):
            self._mm_encoder_work_possible = True

    def _revert_unexecuted_alloc(self, scheduled_batch):
        """Revert the KV cache growth of a scheduled batch whose forward pass is skipped.

        With attention DP, can_queue=False means another rank has an empty
        batch so no forward pass will run. The V2 scheduler already grew the
        KV cache capacity of every scheduled request; give it back so it does
        not accumulate across skipped iterations, and so a context request
        rescheduled with another chunk still has capacity equal to history.
        A KV-moving connector may already hold the pages of generation and
        reported context allocations, so those are kept for the retry instead.

        Only applies to KV cache manager V2 + scheduler V2, because the V2
        scheduler allocates KV cache capacity during scheduling, before the
        can_queue check. V1 allocates in prepare_resources() after the
        can_queue check, so no revert is needed.
        """
        if self._kv_connector_moves_kv:
            # Loads started for the skipped forward must land before their
            # pages can be released.
            self.kv_connector_manager.finish_loads_of_skipped_forward(
                torch.cuda.current_stream())
        if not self._is_kv_manager_v2:
            return
        managers = [self.kv_cache_manager]
        if self.enable_joint_kv_cache_reuse:
            managers.append(self.draft_kv_cache_manager)
        for req in scheduled_batch.generation_requests:
            # The empty-batch padding dummy joins after scheduling, so its
            # capacity was never grown; reverting would shrink it.
            if getattr(req, "py_skip_gen_alloc_revert", False):
                continue
            for manager in managers:
                if self._kv_connector_moves_kv:
                    # Published pages and pending saves keep their owner; the
                    # next scheduling attempt reuses this allocation.
                    manager.keep_generation_allocation(req)
                else:
                    manager.revert_allocate_generation(req)
        reverted = []
        for req in scheduled_batch.context_requests:
            retain = (self._kv_connector_moves_kv
                      and req.py_connector_allocation_reported)
            for manager in managers:
                if retain:
                    manager.keep_context_allocation(req)
                else:
                    manager.revert_unexecuted_context_chunk(req)
            if not retain and not PyExecutor._is_stats_dummy_request(req):
                reverted.append(req)
        self._num_skipped_forward_ctx_chunks += len([
            req for req in scheduled_batch.context_requests
            if not PyExecutor._is_stats_dummy_request(req)
        ])
        self._num_reverted_ctx_tokens += sum(req.context_chunk_size
                                             for req in reverted)

    def _revert_context_chunks(self, context_requests) -> None:
        """Give back the KV growth the V2 scheduler made for context chunks that will not run."""
        if not self._is_kv_manager_v2:
            return
        managers = [self.kv_cache_manager]
        if self.enable_joint_kv_cache_reuse:
            managers.append(self.draft_kv_cache_manager)
        for req in context_requests:
            for manager in managers:
                manager.revert_unexecuted_context_chunk(req)
            if not PyExecutor._is_stats_dummy_request(req):
                self._num_dropped_ctx_chunks += 1
                self._num_reverted_ctx_tokens += req.context_chunk_size

    def _update_v2_context_resources(self, scheduled_batch) -> None:
        """Update self, draft, and cross caches after a context forward."""
        self.kv_cache_manager.update_context_resources(scheduled_batch)
        if self.enable_joint_kv_cache_reuse:
            self.draft_kv_cache_manager.update_context_resources(
                scheduled_batch)
        cross_kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER)
        if cross_kv_cache_manager is not None:
            cross_kv_cache_manager.update_context_resources(scheduled_batch)

    def _terminate_attention_dp_dummy_requests(self) -> None:
        """Terminate every local attention-DP dummy without assuming its position.

        Requests activated after the dummy was appended can follow it in
        ``active_requests``; a dummy left behind keeps its KV cache and blocks
        the next iteration from padding again.
        """
        for request in list(self.active_requests):
            if not request.is_attention_dp_dummy:
                continue
            request.state = LlmRequestState.GENERATION_COMPLETE
            self.inflight_req_ids.erase(request.py_request_id)
            self._terminate_request(request)
            self.active_requests.remove(request)

    def _finalize_adp_dummy_allocation(self, can_queue: bool) -> None:
        """Commit or roll back this iteration's tentative ADP dummy.

        Dummy allocation is rank-local, while ``can_queue`` is a TP x CP-wide
        decision. If one rank cannot allocate its dummy, peers that succeeded
        must release theirs before retrying or the fixed dummy request ID leaks
        cache resources on every skipped iteration.

        Only paths that register a pending dummy are affected; the others leave
        ``_pending_adp_dummy_request`` unset and no-op here.
        """
        dummy_request = self._pending_adp_dummy_request
        self._pending_adp_dummy_request = None
        if dummy_request is None or can_queue:
            return

        dummy_request.state = LlmRequestState.GENERATION_COMPLETE
        if getattr(dummy_request, "py_seq_slot", None) is not None:
            # Full resource preparation already ran before a connector changed
            # the final queue decision. Every manager can use normal teardown.
            self._terminate_request(dummy_request)
            self.active_requests.remove(dummy_request)
            return

        # Before prepare_resources(), only the KV and speculative managers have
        # allocated anything for the dummy. Do not run the full teardown path:
        # other resource managers may require a prior prepare call.
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            spec_resource_manager.free_resources(dummy_request)
        self.kv_cache_manager.free_resources(dummy_request)
        # The draft pool holds a cache under the dummy ID too: a paired pool
        # gets it with the dummy (add_dummy_requests), and the V2 scheduler
        # admits an unpaired pool's mirror while it schedules the dummy
        # (KVCacheV2Scheduler._admit_unpaired_draft). Left behind, it outlives
        # this dummy, and the deferred previous batch -- which still holds the
        # earlier, finished dummy with the same ID -- resizes it to that
        # dummy's history in update_resources ("History length cannot exceed
        # capacity").
        draft_kv_cache_manager = getattr(self, "draft_kv_cache_manager", None)
        if (getattr(self, "_is_kv_manager_v2", False)
                and draft_kv_cache_manager is not None):
            draft_kv_cache_manager.free_resources(dummy_request)
        self.active_requests.remove(dummy_request)

    def _revert_ctx_alloc(self, dropped_context_requests):
        """Revert V2 context KV growth for requests deferred after scheduling."""
        for req in dropped_context_requests:
            if not self.kv_cache_manager.revert_allocate_context(req):
                # The cache was dropped and the shared cursor rewound, so drop
                # the paired draft pool too or it describes abandoned progress.
                if self.enable_joint_kv_cache_reuse:
                    self.draft_kv_cache_manager.free_resources(req)

    @nvtx_range("_prefetch_for_context_requests")
    def _prefetch_for_context_requests(self) -> None:
        """Pre-stage disk blocks to host for upcoming context requests with block reuse."""
        if not self._is_kv_manager_v2:
            return
        if not self.kv_cache_manager.enable_block_reuse:
            return
        if self.kv_cache_manager.disk_prefetch_num_reqs <= 0:
            return
        max_prefetch = self.kv_cache_manager.disk_prefetch_num_reqs
        candidates = []
        for req in self.active_requests:
            if len(candidates) >= max_prefetch:
                break
            if (req.is_first_context_chunk and req.py_request_id
                    not in self.kv_cache_manager.kv_cache_map
                    and req.py_request_id not in self._prefetched_request_ids):
                candidates.append(req)
                self._prefetched_request_ids.add(req.py_request_id)

        if candidates:
            self.kv_cache_manager.prefetch_for_context_tokens(candidates)

    def _commit_kv_cache_stats(self,
                               scheduled_batch: ScheduledRequests) -> None:
        if self._is_kv_manager_v2:
            self.kv_cache_manager.commit_scheduled_kv_cache_stats(
                scheduled_batch)

    @property
    def disagg(self) -> DisaggTransferCoordinator:
        """Disagg transfer entry points; built on first use."""
        coordinator = self.__dict__.get("_disagg_coordinator")
        if coordinator is None:
            coordinator = self._build_disagg_coordinator()
            self._disagg_coordinator = coordinator
        return coordinator

    def _build_disagg_coordinator(self) -> DisaggTransferCoordinator:
        """Build the coordinator for this executor's transceiver configuration.

        Invariant: the transceiver is created from ``cache_transceiver_config``
        on every rank, so within a collective group either every rank gets the
        real coordinator or every rank gets the no-op one. The rank-consensus
        collectives inside the coordinator rely on this.
        """
        transceiver = getattr(self, "kv_cache_transceiver", None)
        if transceiver is None:
            return NoopDisaggCoordinator()
        is_kv_manager_v2 = getattr(self, "_is_kv_manager_v2", False)
        # Only the overlap loop admits while the previous forward is still
        # queued on the execution stream that records the admission fence. A
        # KV connector is reported after that fence, so it keeps the wait.
        defer_unready_gen_receives = (
            is_kv_manager_v2
            and not getattr(self, "disable_overlap_scheduler", True)
            and self._dist_size(getattr(self, "dist", None), "pp_size") == 1
            and getattr(self, "kv_connector_manager", None) is None)
        return DisaggTransferCoordinator(
            transceiver=transceiver,
            transfer_manager=getattr(self, "async_transfer_manager", None),
            kv_cache_manager=getattr(self, "kv_cache_manager", None),
            draft_kv_cache_manager=getattr(self, "draft_kv_cache_manager",
                                           None),
            dist=getattr(self, "dist", None),
            effects=PyExecutorEffects(self),
            registry=PyExecutorRequestRegistry(self),
            enable_attention_dp=getattr(self, "enable_attention_dp", False),
            admission_controller=getattr(
                self, "_disagg_transfer_admission_controller", None),
            is_kv_manager_v2=is_kv_manager_v2,
            skip_gen_sync=ctx_only_skip_gen_sync_enabled(
                configured_disagg_role(getattr(self, "llm_args", None))),
            defer_unready_gen_receives=defer_unready_gen_receives,
            enable_transfer_metrics=getattr(self, "enable_iter_perf_stats",
                                            False))

    @staticmethod
    def _dist_size(dist, name: str) -> int:
        try:
            return int(getattr(dist, name))
        except (AttributeError, TypeError, ValueError):
            return 1

    def _allgather_model_parallel_status(
            self, local_status: Tuple[int, bool]) -> List[Tuple[int, bool]]:
        """Gather a status over the TP+CP scheduling group.

        Args:
            local_status: Caller-defined ``(state, flag)`` pair from this rank.
                The fill gate uses ``(ready, transfer_progress)`` and the
                fail-fast path uses ``(ready_to_fail, local_no_fit)``.

        Returns:
            One status pair per TP+CP rank in the current pipeline-parallel
            slice. A singleton group returns ``[local_status]``.
        """
        # CP may coexist with TP; tp_cp_allgather covers both CP-only and
        # TP+CP configurations.
        if self._dist_size(self.dist, "cp_size") > 1:
            return self.dist.tp_cp_allgather(local_status)
        if self._dist_size(self.dist, "tp_size") > 1:
            return self.dist.tp_allgather(local_status)
        return [local_status]

    def _pp_ring_is_drained(self) -> bool:
        """Return whether no microbatch is queued or awaiting handling."""
        return (self.unhandled_batch_counter == 0
                and all(batch is None for batch in self.micro_batches))

    def _sync_gen_only_benchmark_has_insufficient_kv(
            self, scheduler_fitting_disagg_gen_init_requests: List[LlmRequest],
            wait_for_disagg_gen_transfer_progress: bool) -> bool:
        """Return whether benchmark fill has terminal KV exhaustion.

        Model-parallel ranks can make different local scheduling decisions.
        Every rank must therefore vote before entering the collective error-
        handling path. One terminal rank prevents the global benchmark fill
        gate from opening. The vote is fill-only to avoid adding a collective
        to every decode iteration after the gate opens.

        Args:
            scheduler_fitting_disagg_gen_init_requests: Generation INIT
                requests that fit KV capacity before transfer admission. A
                nonempty list means KV capacity exists even if transfer
                admission temporarily defers every request.
            wait_for_disagg_gen_transfer_progress: Whether active generation
                transfers are consuming the admission budget and transfer
                progress can unblock a deferred request.

        Returns:
            True when every TP+CP rank has fetched its full benchmark queue,
            no receive or pending KV release still needs progress, and a rank
            has an INIT request that cannot fit; otherwise False.
        """
        if (self.benchmark_req_queues_size <= 0 or self.is_warmup
                or not self._benchmark_fill_phase_active):
            return False

        cancelled = self._cancelled_disagg_model_request_ids()
        local_has_stuck = any(req.is_disagg_generation_init_state
                              and req.py_request_id not in cancelled
                              for req in self.active_requests)
        local_all_fetched = (self._benchmark_stage_fetched()
                             >= self.benchmark_req_queues_size)
        local_no_fit = (local_has_stuck
                        and not scheduler_fitting_disagg_gen_init_requests
                        and not wait_for_disagg_gen_transfer_progress)
        # Allow every rank's receives to settle before failing the fill, so
        # error cleanup can respond and release KV even on a fitting peer.
        # A live vote also owes a poll even if it never acquired local pages.
        transceiver = self.kv_cache_transceiver
        drain_pending = False
        if transceiver is not None and uses_async_gen_transfer():
            drain_pending = (
                transceiver.has_cancelling_gen_pages() is True
                or transceiver.has_pending_gen_cancellation_vote() is True
                or any(req.is_disagg_generation_transmission_in_progress
                       for req in self.active_requests))
        # An already settled cancellation can still hold pages until the
        # response flush later in this same iteration.
        release_pending = self._is_kv_manager_v2 and any(
            self.kv_cache_manager.is_request_active(req.py_request_id)
            for req in getattr(self, "_pending_response_terminations", ()))
        local_status = (local_all_fetched and not drain_pending
                        and not release_pending, local_no_fit)

        all_rank_status = self._allgather_model_parallel_status(local_status)
        return all(status[0] for status in all_rank_status) and any(
            status[1] for status in all_rank_status)

    @record_workflow_scope("trtllm::prepare_batch")
    def _prepare_and_schedule_batch(
        self,
        defer_gen_receives: bool = False
    ) -> tuple[Optional[ScheduledRequests], Optional[IterationStats]]:
        """Schedule the next batch and admit gen-init requests for receive.

        With ``defer_gen_receives`` the caller posts the admitted receives
        (``start_deferred_gen_receives``) once the step in flight has finished.
        """
        self._release_unused_connector_reservations()
        self._poll_encoder_steps()
        new_requests = self._fetch_and_activate_new_requests()
        if self.should_stop_processing:
            self._kv_connector_drain_shutdown()
            return None, None

        self._handle_control_request()

        # A request still waiting for its deferred receive would be admitted
        # again.
        self.disagg.start_deferred_gen_receives()
        new_requests = self._progress_context_cancellations(new_requests)
        new_requests = self._cancel_waiting_disagg_requests(new_requests)
        self.disagg.prepare_context_schedulable(new_requests)
        self.disagg.poll_gen_transfers(batch_full=self._gen_transfer_batch_full
                                       if self._prefetch_in_headroom else None)
        if self.disagg.needs_post_poll_gen_cancellation:
            # Apply same-iteration decisions without a second empty TP vote.
            new_requests = self._cancel_waiting_disagg_requests(new_requests)
        self._activate_completed_remote_tails()
        self.disagg.check_transfer_timeouts()
        # After the polls so a transfer that completed this iteration releases
        # its parked failure before scheduling can admit the request.
        self._sweep_transfer_held_failures()
        # After the sweep, so a failed transfer is reported as a failure
        # rather than closed out as a success.
        self._finish_gen_requests_ended_by_first_token()

        iter_stats = self._init_iter_stats_if_sampled(len(new_requests))

        self._pad_attention_dp_dummy_request()

        self._prefetch_for_context_requests()

        if self.drafter is not None:
            # Honor permanent disable flag based on rolling acceptance first
            if self.drafter.draft_len_schedule is not None:
                batch_size_input = len(self.active_requests)

                self.max_total_draft_tokens = self.drafter.get_draft_len_for_batch_size(
                    batch_size_input)

                self.drafter.update_max_total_draft_tokens(
                    self.max_total_draft_tokens)

            # Check if draft_len=0 → immediately disable
            # self.max_total_draft_tokens==0 is only possible when draft_len_schedule is provided
            # for example, draft_len_schedule = {1:4, 4:2, 8:0}, batch_size >= 8 will set self.max_draft_len = 0
            if self.drafter.draft_len_schedule is not None and self.max_total_draft_tokens == 0:
                self.use_spec_decode = False
            elif getattr(self, 'speculation_permanently_disabled', False):
                self.use_spec_decode = False
            else:
                self.use_spec_decode = self.drafter.should_use_spec_decode(
                    self.active_requests, self.max_batch_size,
                    self.model_engine.llm_args.max_num_tokens,
                    self.max_total_draft_tokens)
            logger.debug(f"Use spec decode: {self.use_spec_decode}")
            self.enable_spec_decode = self.use_spec_decode

            # Set up draft_tokens in active_requests, because they could be used in the scheduling stage.
            for request in self.active_requests:
                if request.state not in (
                        LlmRequestState.GENERATION_IN_PROGRESS,
                        LlmRequestState.DISAGG_GENERATION_INIT):
                    continue
                request.draft_tokens = [
                    0
                ] * self.max_total_draft_tokens if self.max_total_draft_tokens > 0 else []

            # If speculation is off, this function sets py_draft_tokens to []
            # for all active requests. If it's on, we initialize py_draft_tokens
            # with dummy draft tokens to make the scheduler aware of the fact
            # that speculation is about to happen.
            self._prepare_draft_requests()
        elif (getattr(self, "model_engine", None) is not None
              and self.model_engine.is_spec_decode
              and self.max_total_draft_tokens > 0):
            # One-model speculative decoding (MTP / Eagle3 one-model) has no separate
            # drafter, so the block above is skipped -- but the model still verifies
            # max_total_draft_tokens draft tokens per generation step. The C++ micro-batch
            # scheduler budgets each gen request as beam_width + getNumDraftTokens(); without
            # populating the draft-token count here it under-reserves and, under chunked
            # prefill + overlap scheduler, the forward's uniform (1 + runtime_draft_len)
            # build overshoots max_num_tokens (total_num_tokens > max_num_tokens). Mirror the
            # drafter normalization above so scheduling reserves the correct token budget.
            # model_engine is guarded first so partially-constructed executors in unit tests
            # (which may not set model_engine) do not raise AttributeError.
            rejection_on = (
                self.model_engine.spec_config is not None
                and self.model_engine.spec_config.use_rejection_sampling)
            for request in self.active_requests:
                if request.state not in (
                        LlmRequestState.GENERATION_IN_PROGRESS,
                        LlmRequestState.DISAGG_GENERATION_INIT):
                    continue
                # Populate the Python-side count only when no real draft tokens
                # are available from the previous iteration.
                if not request.py_draft_tokens:
                    request.py_needs_onehot_draft_probs |= rejection_on
                    request.py_draft_tokens = [0] * self.max_total_draft_tokens
                request.draft_tokens = [0] * self.max_total_draft_tokens

        scheduled_batch, scheduler_fitting_disagg_gen_init_requests, _ = self._schedule(
        )
        if getattr(self, "_check_helix_schedule", False):
            self._check_helix_schedule_consistency(scheduled_batch)
        self._fail_scheduler_requests(scheduled_batch)

        # Must run after _schedule(): the empty scheduled batch it repairs does
        # not exist until the capacity scheduler has returned its verdict.
        self._pad_empty_attention_dp_batch(scheduled_batch)

        if self.drafter is not None and not self.use_spec_decode:
            for request in scheduled_batch.all_requests():
                request.py_disable_speculative_decoding = True

        if self.kv_cache_transceiver:
            wait_for_disagg_gen_transfer_progress = False
            admitted_disagg_gen_init_requests, wait_for_disagg_gen_transfer_progress = (
                self.disagg.admit(scheduler_fitting_disagg_gen_init_requests))
            # receive_gen_init enters the gen transfer status collective only
            # on ranks that admitted something. All CP peers, and TP peers
            # without attention DP, must start the same receives.
            admitted_disagg_gen_init_requests = (
                self.disagg.align_gen_admission_across_cp(
                    admitted_disagg_gen_init_requests))
            # Prepare KV cache manager resources only for requests admitted
            # into the transfer window this iteration.
            if self._postlaunch_genprep and self._postlaunch_in_loop:
                # Post-launch admission runs it after the forward is launched;
                # the requests stay in DISAGG_GENERATION_INIT until then.
                self._postlaunch_gen_init.extend(
                    admitted_disagg_gen_init_requests)
            else:
                self.disagg.receive_gen_init(admitted_disagg_gen_init_requests,
                                             defer=defer_gen_receives)

            self.disagg.poll_progress_when_idle(
                batch_is_empty=scheduled_batch.batch_size == 0)

            # In gen-only benchmark mode, all requests must fit in KV cache
            # simultaneously. If some requests are stuck in INIT state and the
            # scheduler could not allocate KV for any of them, the benchmark
            # will hang forever because in-progress generation requests won't
            # release their KV cache.
            # Check the scheduler result from before transfer admission. An
            # empty admitted list can mean that active transfers are
            # temporarily consuming the transfer budget.
            has_insufficient_kv = self._sync_gen_only_benchmark_has_insufficient_kv(
                scheduler_fitting_disagg_gen_init_requests,
                wait_for_disagg_gen_transfer_progress)
            if has_insufficient_kv:
                error_msg = (
                    f"Insufficient KV cache for gen-only benchmark mode: "
                    f"one or more requests are waiting for KV cache allocation "
                    f"on a model-parallel rank whose scheduler could not fit "
                    f"any of them. Increase free_gpu_memory_fraction or reduce "
                    f"{BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME} (currently "
                    f"{self.benchmark_req_queues_size}).")
                logger.error(error_msg)
                self._run_postlaunch_admission()
                # Fail all active and waiting requests on every rank so every
                # client receives an error instead of hanging.
                self._handle_errors(error_msg,
                                    requests=self.active_requests,
                                    charge_budget=not self._benchmark_sweep)
                if (self.is_shutdown
                        and self.disagg.supports_group_receive_cancellation
                        and self.disagg.has_retiring_gen_receives):
                    # Poll retiring destinations before shutdown.
                    return ScheduledRequests(), iter_stats
                if self.is_shutdown or not self._benchmark_sweep:
                    return None, None
                # A stage can have more requests than its fill target. Fail
                # later admissions up to its budget and keep polling until
                # all ranks have drained it. None would stop the event loop.
                self._benchmark_stage_error = error_msg
                scheduled_batch = ScheduledRequests()

        if self._packed_sync_enabled:
            # Executed on every pass that reaches this point (also
            # forward-less ones), so the collective sequence is identical on
            # every rank.
            self._adp_post_schedule_exchange(scheduled_batch)

        PyExecutor._record_scheduled_request_counts(self, scheduled_batch)
        logger.debug(
            f'has {len(self.active_requests)} active_requests, '
            f'scheduled {scheduled_batch.num_encoder_requests} encoder requests, '
            f'{scheduled_batch.num_context_requests} context requests and '
            f'{scheduled_batch.num_generation_requests} generation requests')
        return scheduled_batch, iter_stats

    def _record_scheduled_request_counts(
            self, scheduled_batch: ScheduledRequests) -> None:
        self.num_scheduled_requests = scheduled_batch.batch_size
        self.num_dummy_requests = sum(1 for r in scheduled_batch.all_requests()
                                      if r.is_attention_dp_dummy)
        self.num_unscheduled_requests = (len(self.active_requests) -
                                         scheduled_batch.batch_size)

    @staticmethod
    def _filter_scheduled_batch(scheduled_batch: ScheduledRequests,
                                keep: Callable[[LlmRequest], bool]) -> None:
        """Filter encoder, context, generation, and recompute-paused lists in place."""
        scheduled_batch.encoder_requests = [
            r for r in scheduled_batch.encoder_requests if keep(r)
        ]
        scheduled_batch.reset_context_requests(
            [r for r in scheduled_batch.context_requests if keep(r)])
        scheduled_batch.generation_requests = [
            r for r in scheduled_batch.generation_requests if keep(r)
        ]
        scheduled_batch.recompute_paused_requests = [
            r for r in scheduled_batch.recompute_paused_requests if keep(r)
        ]

    def _release_unused_connector_reservations(
            self, scheduled_batch: Optional[ScheduledRequests] = None) -> None:
        connector = getattr(self, "kv_connector_manager", None)
        if connector is None or not connector.prefix_reservations_enabled:
            return
        accepted = ({
            req.py_request_id
            for req in scheduled_batch.context_requests
        } if scheduled_batch is not None else set())
        self.kv_cache_manager.release_unused_connector_reservations(accepted)

    def _check_admission_query_config(self) -> None:
        """Check `kv_connector_config.admission_query` once the executor binds the connector.

        The executor ignores the setting, with a warning, where the scheduler
        cannot ask the connector at admission. The KVCacheV2Scheduler then
        admits no request without a token charge. The creator rejects the
        overlap scheduler earlier (`_validate_connector_admission_query`), so
        this check is a backstop.

        Raises:
            NotImplementedError: With the overlap scheduler, or without the
                KVCacheV2Scheduler.
        """
        config = (self._kv_connector_config.admission_query
                  if self._kv_connector_config is not None else None)
        if config is None:
            return
        connector = self.kv_connector_manager
        reason = None
        if connector.enable_attention_dp:
            reason = "attention data parallelism"
        elif connector.capacity_only:
            reason = "a capacity-only connector role"
        elif connector.prefix_reservations_enabled:
            reason = "a connector that reserves its prefix during admission"
        elif not connector.admission_query_capable:
            reason = ("a connector scheduler that does not declare "
                      "supports_admission_query")
        if reason is not None:
            logger.warning(
                f"kv_connector_config.admission_query has no effect with {reason}."
            )
            return
        if not self.disable_overlap_scheduler:
            raise NotImplementedError(
                "kv_connector_config.admission_query requires "
                "disable_overlap_scheduler=True")
        scheduler = self._find_kv_cache_v2_scheduler()
        if scheduler is None:
            raise NotImplementedError(
                "kv_connector_config.admission_query requires KVCacheManagerV2 "
                "and its KVCacheV2Scheduler, got "
                f"{type(getattr(self, 'scheduler', None)).__name__}")
        # Without context chunking the scheduler warns and never asks.
        if scheduler.chunking_enabled:
            logger.info(
                "kv_connector_config.admission_query is on: the connector is "
                "asked while a first context chunk is admitted, with up to "
                f"{config.max_uncharged_parks} uncharged parks per iteration.")

    def _find_kv_cache_v2_scheduler(self) -> Optional[KVCacheV2Scheduler]:
        """Return the underlying KV cache V2 scheduler, if present."""
        scheduler = get_llm_scheduler(getattr(self, "scheduler", None))
        return scheduler if isinstance(scheduler, KVCacheV2Scheduler) else None

    def _check_uncharged_parks_left_batch(
            self, scheduled_batch: ScheduledRequests) -> None:
        """Fail-stop when a request admitted with a 0-token charge did not park.

        One left in the batch would run a chunk the token budget never counted,
        so the forward pass could exceed max_num_tokens. Other parked requests'
        asynchronous loads are already registered and may own destination
        pages, so this fails through `_kv_connector_fail`, which retains them.

        Args:
            scheduled_batch: The batch after the connector took its parked
                requests out.
        """
        if self.scheduler is None:
            return
        park_ids = self.scheduler.uncharged_park_ids
        if not park_ids:
            return
        unparked = [
            req.py_request_id for req in scheduled_batch.context_requests
            if req.py_request_id in park_ids
        ]
        if unparked:
            self._kv_connector_fail(
                f"Context requests {unparked} were admitted with no token "
                "charge for an asynchronous connector load but did not park")

    def _kv_connector_start_batch(
            self, scheduled_batch: ScheduledRequests) -> tuple[bool, bool]:
        """Prepare connector work and return fleet/local compute readiness."""
        if not self._kv_connector_moves_kv:
            # The caller already established fleet-wide readiness.
            return True, True
        if not self.enable_attention_dp:
            self._kv_connector_prepare_batch(scheduled_batch)
            return self._can_queue(scheduled_batch)

        # Every ADP owner enters this gate, including owners already ready to
        # compute. Catch arbitrary backend exceptions only at this plugin
        # boundary so a failed owner still joins its peers' failure vote.
        loading_context: list[LlmRequest] = []
        error: Optional[str] = None
        try:
            loading_context = self._kv_connector_prepare_batch(scheduled_batch)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        while True:
            waiting = bool(loading_context and scheduled_batch.batch_size == 0
                           and not scheduled_batch.is_attention_dp_phase_idle)
            if error is None:
                try:
                    self._kv_connector_terminate_requests(synchronize=False)
                    if self._kv_connector_reports_failed_loads:
                        # A parked request whose load failed went back to the
                        # scheduler without an allocation and must not rejoin
                        # this batch. Its freed pages may let padding succeed.
                        pending_before = len(loading_context)
                        loading_context = [
                            req for req in loading_context
                            if not self._is_restarted_connector_load(req)
                        ]
                        if pending_before and not loading_context:
                            self._pad_attention_dp_batch_emptied_by_connector(
                                scheduled_batch)
                    # Synchronous prefix loads remain in the prepared batch.
                    # Completion can cancel them, so remove them before the
                    # status vote flushes responses and frees their KV pages.
                    batch_changed = any(
                        req.is_finished
                        for req in scheduled_batch.context_requests)
                    if batch_changed:
                        scheduled_batch.reset_context_requests([
                            req for req in scheduled_batch.context_requests
                            if not req.is_finished
                        ])
                    waiting = bool(
                        loading_context and scheduled_batch.batch_size == 0
                        and not scheduled_batch.is_attention_dp_phase_idle)
                    if waiting:
                        scheduled_batch.reset_context_requests([
                            req for req in loading_context
                            if req.state == LlmRequestState.CONTEXT_INIT
                        ])
                        if (scheduled_batch.batch_size == 0
                                and all(req.is_finished
                                        for req in loading_context)):
                            # Response flushing in the status vote may need to
                            # release a canceled load's slot before padding can
                            # succeed on the next iteration.
                            self._pad_attention_dp_batch_emptied_by_connector(
                                scheduled_batch)
                        waiting = scheduled_batch.batch_size == 0
                        batch_changed = not waiting
                    if batch_changed and not waiting:
                        # Replace the compute plan after cancellation or restore
                        # without allocating surviving contexts' pages again.
                        self.kv_connector_manager.build_scheduler_output(
                            scheduled_batch, self.kv_cache_manager)
                        self._kv_connector_start_loads(scheduled_batch)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            phase_idle = scheduled_batch.is_attention_dp_phase_idle
            if (getattr(self, "_enable_remote_tail_adp", False) and 0 not in
                    self.model_engine.cuda_graph_runner.padding_dummy_requests
                    and error is None):
                error = ("Conditional attention-DP execution lost its reserved "
                         "CUDA graph padding request")
            waiting, can_queue = self._kv_connector_sync_status(
                waiting,
                error,
                batch_size=scheduled_batch.batch_size,
                phase_idle=phase_idle)
            if not waiting:
                return can_queue, scheduled_batch.batch_size > 0
            self.hang_detector.checkpoint()
            time.sleep(0.001)

    def _kv_connector_fail(self, error: str) -> NoReturn:
        self._kv_connector_failed = True
        raise RuntimeError(
            f"KV connector failed: {error}. Process restart is required; "
            "pending transfer resources were not released.")

    def _kv_connector_sync_status(
            self,
            waiting: bool,
            error: Optional[str] = None,
            *,
            batch_size: int = 0,
            phase_idle: bool = False) -> tuple[bool, bool]:
        """Return fleet waiting/readiness from one rank-aligned status vote."""
        assert self._kv_connector_config is not None
        pending = self.kv_connector_manager.get_pending_transfer_requests()
        now = time.monotonic()
        for request_id in list(self._kv_connector_deadlines):
            if request_id not in pending:
                del self._kv_connector_deadlines[request_id]
        for request_id in pending:
            deadline = self._kv_connector_deadlines.get(request_id)
            if deadline is None:
                deadline = _KvConnectorTransferDeadline(
                    now + self._kv_connector_config.transfer_timeout_sec)
                self._kv_connector_deadlines[request_id] = deadline
            if now >= deadline.expires_at and error is None:
                error = f"{deadline.reason} (request {request_id})"

        canceled_ids = (set(self.canceled_req_ids)
                        |
                        self.executor_request_queue.pending_cancellation_ids())
        shutdown = self.is_shutdown or not self.executor_request_queue.active
        local_status = [
            int(waiting),
            int(error is not None),
            int(bool(pending)),
            int(shutdown or bool(canceled_ids)),
            int(bool(self._pending_response_terminations)),
            batch_size,
            int(batch_size > 0 or phase_idle),
        ]
        statuses = (self.dist.tp_allgather_int64(local_status).tolist()
                    if self.dist.tp_size > 1 else [local_status])
        if any(status[1] for status in statuses):
            errors = (self.dist.tp_allgather(error)
                      if self.dist.tp_size > 1 else [error])
            owner, message = next((rank, message)
                                  for rank, message in enumerate(errors)
                                  if message)
            self._kv_connector_fail(f"ADP owner {owner}: {message}")

        # Only exchange Python control payloads when transfers and control
        # requests coexist. Rank zero may own no transfer itself.
        has_pending = any(status[2] for status in statuses)
        has_control = any(status[3] for status in statuses)
        if has_pending and has_control:
            control = (shutdown, canceled_ids)
            controls = (self.dist.tp_allgather(control)
                        if self.dist.tp_size > 1 else [control])
            stop_all = any(stop for stop, _ in controls)
            all_canceled = set().union(*(ids for _, ids in controls))
            for request_id, request in pending.items():
                client_id = (request.parent_request_id
                             if request.is_child else request.py_request_id)
                if stop_all or client_id in all_canceled:
                    deadline = self._kv_connector_deadlines[request_id]
                    expires_at = now + self._kv_connector_config.control_grace_sec
                    if expires_at < deadline.expires_at:
                        deadline.expires_at = expires_at
                        deadline.reason = (
                            "Shutdown requested during ADP KV connector recovery"
                            if stop_all else
                            "Cancellation requested for a pending ADP KV connector transfer"
                        )
        if any(status[4] for status in statuses):
            # Completed canceled loads can free their slots only after their
            # responses use the routing entries. All owners enter this gather,
            # including ready peers in the no-dummy recovery loop.
            self._flush_pending_transfer_responses()
        return (any(status[0] for status in statuses),
                all(status[6] for status in statuses)
                and any(status[5] > 0 for status in statuses))

    def _kv_connector_prepare_batch(
            self, scheduled_batch: ScheduledRequests) -> list[LlmRequest]:
        if not self._kv_connector_moves_kv:
            return []
        loading_context = ([
            req for req in scheduled_batch.context_requests
            if self.kv_connector_manager.has_pending_load(req)
        ] if self.enable_attention_dp else [])
        self.kv_connector_manager.take_scheduled_requests_pending_load(
            scheduled_batch)
        self._check_uncharged_parks_left_batch(scheduled_batch)
        self._pad_attention_dp_batch_emptied_by_connector(scheduled_batch)
        self._kv_connector_start_loads(scheduled_batch)
        return loading_context

    def _kv_connector_start_loads(self,
                                  scheduled_batch: ScheduledRequests) -> None:
        """Bind this pass's connector plan, start its loads and restart failed ones.

        Args:
            scheduled_batch: The batch the plan was built for. Requests whose
                synchronous load failed are removed from it.
        """
        self.kv_connector_manager.handle_metadata()
        self.kv_connector_manager.mark_prefix_loads_dispatched()
        self.kv_connector_manager.worker.start_load_kv(
            torch.cuda.current_stream())
        self.kv_connector_manager.mark_loads_started()
        if self._kv_connector_reports_failed_loads:
            failed = self.kv_connector_manager.take_failed_load_requests()
            if failed:
                self._recover_failed_connector_loads(scheduled_batch, failed)

    def _pad_attention_dp_batch_emptied_by_connector(
            self, scheduled_batch: ScheduledRequests) -> None:
        """Keep an attention-DP owner in the collective forward pass.

        Async restores and failed-load restarts can empty a batch after the
        usual ADP padding and resource preparation. The padding dummy is
        prepared without reporting the batch to the connector again, which
        would replace the plan about to be bound.

        Args:
            scheduled_batch: The batch to pad when it is empty.
        """
        if not self.enable_attention_dp or scheduled_batch.batch_size != 0:
            return
        self._pad_empty_attention_dp_batch(scheduled_batch)
        if scheduled_batch.batch_size:
            self.resource_manager.prepare_resources(
                scheduled_batch, publish_connector_output=False)

    def _recover_failed_connector_loads(self,
                                        scheduled_batch: ScheduledRequests,
                                        failed_ids: set[int]) -> None:
        """Restart the context requests whose connector prefix could not be loaded.

        The scheduler skipped these requests past a stored prefix whose pages
        were then missing (evicted, or never fully written), so they cannot run
        in this forward pass. They leave the batch, drop their allocation and
        progress, and stay active for the scheduler to admit again from local
        reuse. Restarts are rank-local, so only attention-DP owners and
        single-rank servers report failures.

        Args:
            scheduled_batch: The batch whose loads were just started.
            failed_ids: The request IDs the connector reported.

        Raises:
            RuntimeError: When a reported ID is not in this pass's context
                batch.
        """
        batch_ids = {req.request_id for req in scheduled_batch.context_requests}
        unknown = failed_ids - batch_ids
        if unknown:
            raise RuntimeError(
                f"KV connector reported failed prefix loads for requests "
                f"{sorted(unknown)} that are not in this pass's context batch")
        restarted = [
            req for req in scheduled_batch.context_requests
            if req.request_id in failed_ids
        ]
        scheduled_batch.reset_context_requests([
            req for req in scheduled_batch.context_requests
            if req.request_id not in failed_ids
        ])
        restarted_ids = self._restart_failed_connector_loads(restarted)
        if restarted_ids:
            logger.warning_once(
                f"KV connector: restarted {len(restarted_ids)} context request(s) "
                f"after a failed prefix load; sample IDs: {restarted_ids[:8]}",
                key="kv_connector_failed_prefix_restart")
        self._pad_attention_dp_batch_emptied_by_connector(scheduled_batch)

    def _restart_failed_connector_loads(
            self, requests: list[LlmRequest]) -> list[int]:
        """Drop bound saves, then release allocations for local recompute.

        Fences the execution stream once first, since preparation may have
        queued draft or cache work. Every request is marked failed before the
        connector callbacks so the connector can refuse another external load.

        Returns:
            IDs restarted; a request that fails again is terminated instead.
        """
        if not requests:
            return []
        self.execution_stream.synchronize()
        already_failed = {
            req.request_id
            for req in requests if req.py_connector_load_failed
        }
        for req in requests:
            req.py_connector_load_failed = True
        self.kv_connector_manager.drop_bound_saves(requests)
        restarted_ids: list[int] = []
        for req in requests:
            if req.request_id in already_failed:
                self._handle_errors(
                    "KV connector reported another failed prefix load after recompute fallback",
                    requests=[req],
                    charge_budget=False)
                continue
            self.kv_cache_manager.drop_context_allocation(req)
            if getattr(self, "enable_joint_kv_cache_reuse", False):
                # The paired draft pool holds this request's allocation too.
                self.draft_kv_cache_manager.free_resources(req)
            spec_manager = self.resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER)
            if spec_manager is not None:
                spec_manager.free_resources(req)
            restarted_ids.append(req.request_id)
        return restarted_ids

    def _recover_failed_async_loads(self) -> None:
        """Restart the parked requests whose asynchronous prefix load came up short.

        `get_finished` has just returned them to context state. As in
        `_recover_failed_connector_loads`, their allocation and progress are
        dropped before the scheduler can admit them.
        """
        requests = self.kv_connector_manager.pop_failed_async_loads()
        restarted_ids = self._restart_failed_connector_loads(requests)
        if restarted_ids:
            logger.warning_once(
                f"KV connector: restarted {len(restarted_ids)} parked context "
                f"request(s) after a failed asynchronous prefix load; "
                f"sample IDs: {restarted_ids[:8]}",
                key="kv_connector_failed_async_prefix_restart")

    def _is_restarted_connector_load(self, req: LlmRequest) -> bool:
        """Whether a parked request was handed back for a restart.

        Only a restarted request is in CONTEXT_INIT with `should_add_sequence`
        True: a completed load is still in `finished_async_loading_requests`,
        a pending one is in DISAGG_GENERATION_TRANS_IN_PROGRESS, and a
        cancelled one is finished. Valid only when the connector reports failed
        loads: prefix reservations are then refused, so every parked request
        is an asynchronous load.

        Args:
            req: A request parked for an asynchronous load.

        Returns:
            True when `req` was restarted and must not rejoin the batch.
        """
        return (req.state == LlmRequestState.CONTEXT_INIT
                and self.kv_connector_manager.should_add_sequence(req))

    def _kv_connector_terminate_requests(
            self,
            *,
            synchronize: bool = True,
            wait_for_pending: bool = False) -> bool:
        if not self._kv_connector_moves_kv:
            return False
        error: Optional[str] = None
        try:
            self._defer_connector_load_cancellations()
            reqs_to_terminate = self.kv_connector_manager.get_finished()
            for req in reqs_to_terminate:
                if self._resume_preempted_request(req):
                    continue
                self._release_transfer(req)
            for req in self.kv_connector_manager.take_finished_load_terminations(
            ):
                self._finish_connector_load_termination(req)
            if self._kv_connector_reports_failed_loads:
                # Runs after the terminations, so a deferred cancellation has
                # already finished and is not restarted.
                self._recover_failed_async_loads()
        except Exception as exc:
            if not self.enable_attention_dp or not synchronize:
                raise
            error = f"{type(exc).__name__}: {exc}"
        if self.enable_attention_dp and synchronize:
            # Both executor loops call this once per iteration on every owner,
            # even when no batch could run. Recovery polls use their own gate.
            waiting = (wait_for_pending and bool(
                self.kv_connector_manager.get_pending_transfer_requests()))
            waiting, _ = self._kv_connector_sync_status(waiting, error)
            return waiting
        return False

    def _kv_connector_drain_shutdown(self) -> None:
        """Drain ADP transfers at the rank-aligned executor-loop exit."""
        if not self.enable_attention_dp or self.kv_connector_manager is None:
            return
        # Finished requests can leave active_requests while their saves still
        # own KV memory. Every owner must poll/vote here, including owners with
        # no local transfer, until all saves finish or the control grace expires.
        # Stay on the executor thread: shutdown() runs after its collectives end.
        while self._kv_connector_terminate_requests(wait_for_pending=True):
            self.hang_detector.checkpoint()
            time.sleep(0.001)

    def _defer_connector_load_cancellations(self) -> None:
        # A cancelled load must drain without becoming schedulable again.
        cancelled = set(self.canceled_req_ids)
        for req in self.active_requests:
            req_id = (req.parent_request_id
                      if req.is_child else req.py_request_id)
            if req_id in cancelled:
                self.kv_connector_manager.defer_load_termination(req)

    def _finish_connector_load_termination(self, request: LlmRequest) -> None:
        """Finish a cancelled load or reclaim a load whose error was reported."""
        defer_termination = False
        if not request.is_finished:
            request.py_kv_transfer_timed_out = False
            request.finish_by_reason(FinishReason.CANCELLED)
            response = prepare_response(request, publish_metadata=True)
            if response is not None:
                if self.enable_attention_dp:
                    # Owner-local completions cannot enter a response gather.
                    self._pending_transfer_responses.append(
                        (request.py_request_id, response))
                    self._pending_response_terminations.append(request)
                    defer_termination = True
                else:
                    self._enqueue_responses([(request.py_request_id, response)])
        self.active_requests[:] = [
            req for req in self.active_requests if req is not request
        ]
        cancel_id = (request.parent_request_id
                     if request.is_child else request.py_request_id)
        if not any((req.parent_request_id if req.is_child else req.py_request_id
                    ) == cancel_id for req in self.active_requests):
            self.canceled_req_ids[:] = [
                req_id for req_id in self.canceled_req_ids
                if req_id != cancel_id
            ]
        if not defer_termination:
            self._terminate_request(request)

    def _is_preemption_pending(self, request: LlmRequest) -> bool:
        """True while *request* is a preemption victim awaiting its connector.

        Deferring a release is a V2-only path, read through `getattr` because
        the response pass this guards also runs on the minimal executors unit
        tests assemble.
        """
        if not getattr(self, "_is_kv_manager_v2", False):
            return False
        return self.kv_cache_manager.is_preemption_pending(request)

    def _has_pending_preemption(self) -> bool:
        """True while any victim is parked mid-preemption (V2 only).

        Lets per-request loops skip `_is_preemption_pending` in the common
        case where nothing is parked.
        """
        if not getattr(self, "_is_kv_manager_v2", False):
            return False
        return self.kv_cache_manager.has_pending_preemption()

    def _resume_preempted_request(self, request: LlmRequest) -> bool:
        """Complete a preemption whose connector saves have now retired.

        A preempted request is handed to the connector the same way a finished
        one is, so both come back through `get_finished` and only the KV cache
        manager knows which is which.

        Returns True when a preemption completion was handled, either by
        replaying prefill or by requesting terminal teardown. Preemption saves
        have no async-transfer claim, so terminal victims are retired here.
        """
        if not self._is_kv_manager_v2:
            return False
        if not self.kv_cache_manager.try_complete_preemption(request):
            return False
        if request.py_request_termination_requested:
            self._terminate_request(request)
            return True
        # The same teardown an immediate recompute pause does. Pausing alone
        # would clear py_seq_slot while SeqSlotManager still owned the slot,
        # and the next schedule would trip its assertion.
        self._free_request_resources(request, for_recompute=True)
        self._pause_recompute_request(request)
        return True

    def _kv_connector_wait_for_save(self):
        if self._kv_connector_moves_kv:
            self.kv_connector_manager.worker.wait_for_save(
                torch.cuda.current_stream())
            # The forward just run waited for every load this pass started.
            self.kv_connector_manager.mark_loads_waited()

    def _is_benchmark_disagg_fill_complete(
            self,
            scheduled_batch: ScheduledRequests,
            local_transfer_progress: bool = False) -> bool:
        """State-based fill-complete predicate for benchmark disagg mode.

        The gate opens when all three conditions hold globally:

        (A) The executor has fetched at least ``benchmark_req_queues_size``
            requests in the current benchmark stage (cumulatively for scalar mode),
            or the executor is shutting down.
        (B) Every request in ``active_requests`` on this rank completed the
            KV-transfer phase (not in INIT, TRANS_IN_PROGRESS, or ERROR).
        (C) The KV cache transceiver has no pending receive sessions.

        The conditions and transfer-progress signal are gathered across the
        TP+CP scheduling group so every model-parallel rank makes the same gate
        and sleep decision.

        This method must only be called when ``is_benchmark_disagg`` is True.

        Args:
            scheduled_batch: Passed for API compatibility with callers
                but no longer used by this predicate.
            local_transfer_progress: Whether this rank completed a KV transfer
                in the current iteration.

        Returns:
            True when the fill phase is complete and the first forward
            pass can proceed.
        """
        if not self.is_benchmark_disagg:
            raise RuntimeError(
                "_is_benchmark_disagg_fill_complete() should not be called "
                "outside benchmark disagg mode.")

        # (A) All benchmark requests have been fetched from the queue. Keep
        # going to the shared allgather even when this rank is not done so
        # model-parallel ranks cannot diverge in collective order. Shutdown
        # admits no more requests, so a partial fill only waits for transfers.
        local_all_fetched = (self._benchmark_stage_fetched()
                             >= self.benchmark_req_queues_size
                             or self.is_shutdown)
        if not local_all_fetched:
            if self.dist.rank == 0:
                logger.debug(
                    f"Benchmark disagg fill: fetching "
                    f"{self._benchmark_stage_fetched()}/{self.benchmark_req_queues_size}"
                )

        # (B) Every active request on this rank is past KV-transfer states.
        local_all_past_transfer = not any(
            req.is_disagg_generation_init_state
            or req.is_disagg_generation_transmission_in_progress
            or req.state == LlmRequestState.DISAGG_TRANS_ERROR
            for req in self.active_requests)

        # Also require the transceiver's async receive bookkeeping to be
        # drained before opening the fill gate.
        local_no_inflight = (
            self.kv_cache_transceiver is None
            or self.kv_cache_transceiver.check_gen_transfer_complete())

        local_ok = int(local_all_fetched and local_all_past_transfer
                       and local_no_inflight)
        local_status = (local_ok, bool(local_transfer_progress))

        all_rank_status = self._allgather_model_parallel_status(local_status)
        all_ranks_ok = [status[0] for status in all_rank_status]
        global_ok = min(all_ranks_ok) == 1
        self._benchmark_transfer_progress_global = any(
            status[1] for status in all_rank_status)

        if self.dist.rank == 0:
            if global_ok:
                logger.info(
                    f"Benchmark disagg fill complete: "
                    f"{len(self.active_requests)} active requests ready, "
                    f"gate opening.")
            else:
                blocked_ranks = [
                    rank for rank, ok in enumerate(all_ranks_ok) if not ok
                ]
                num_init = sum(1 for req in self.active_requests
                               if req.is_disagg_generation_init_state)
                num_in_progress = sum(
                    1 for req in self.active_requests
                    if req.is_disagg_generation_transmission_in_progress)
                num_errors = sum(
                    1 for req in self.active_requests
                    if req.state == LlmRequestState.DISAGG_TRANS_ERROR)
                logger.debug(
                    f"Benchmark disagg fill: blocked on ranks {blocked_ranks} "
                    f"(rank {self.dist.rank} local: {num_init} INIT, "
                    f"{num_in_progress} in-progress, {num_errors} errors, "
                    f"inflight={not local_no_inflight})")
        return global_ok

    def _check_benchmark_disagg_gate(self, scheduled_batch: ScheduledRequests,
                                     can_forward: bool) -> tuple[bool, bool]:
        """Gate the forward pass until all benchmark disagg requests are ready.

        In benchmark disagg mode the GEN executor must defer the forward
        pass until every request has completed KV transfer.  This helper
        consolidates the check used by both ``_executor_loop`` and
        ``_executor_loop_overlap``.

        A short sleep (0.1s) yields the CPU between retries that made no
        transfer progress while keeping the polling interval short enough to
        avoid KV transfer backpressure on the CTX server. Retries that complete
        a transfer do not sleep. With ``TRTLLM_GPU_KEEPALIVE=1`` every closed
        retry also queues a short GPU keepalive chunk, so the GPU does not read
        idle for the whole wait; the chunks are drained when the gate opens.

        Args:
            scheduled_batch: The current scheduled batch.
            can_forward: Current gate state.

        Returns:
            ``(can_forward, should_retry)`` — when *should_retry* is True
            the caller should ``continue`` to the next loop iteration.
        """
        if not self.is_warmup and self._benchmark_gate_rearm_pending:
            can_forward = False
            self._benchmark_gate_rearm_pending = False
        if not self.is_warmup and not can_forward:
            transfer_made_progress = self._benchmark_gen_transfer_made_progress(
            )
            can_forward = self._is_benchmark_disagg_fill_complete(
                scheduled_batch, transfer_made_progress)
            transfer_made_progress = self._benchmark_transfer_progress_global
            keepalive = getattr(self, "_gpu_keepalive", None)
            if can_forward:
                if self._benchmark_sweep:
                    event = "failed" if self._benchmark_stage_error else "gate_open"
                    self._log_benchmark_stage(event)
                self._benchmark_fill_phase_active = False
                self._fill_admit_cap = 0
                self._benchmark_fill_stall_since = None
                self._benchmark_completed_gen_transfer_ids.clear()
                if keepalive is not None:
                    keepalive.drain()
            else:
                if keepalive is not None:
                    keepalive.tick()
                if not transfer_made_progress:
                    time.sleep(0.1)
            if not can_forward:
                self._fail_if_fill_gate_stalled(transfer_made_progress)
                return can_forward, True
        return can_forward, False

    def _benchmark_gen_transfer_made_progress(self) -> bool:
        """Whether a generation KV transfer completed since the last gate check.

        Both transceiver runtimes leave a completed receive in
        DISAGG_GENERATION_TRANS_COMPLETE until the gate opens and the request
        is promoted to generation, so scanning request state here observes
        every completion regardless of how the runtime reported it. Receives
        whose first token finished the request have left active_requests;
        the first-token check records them instead.
        """
        completed_ids = {
            get_unique_rid(req)
            for req in self.active_requests
            if req.is_disagg_generation_transmission_complete
        }
        completed_ids |= self._benchmark_first_token_finished_ids
        self._benchmark_first_token_finished_ids.clear()
        new_completed_ids = (completed_ids -
                             self._benchmark_completed_gen_transfer_ids)
        self._benchmark_completed_gen_transfer_ids.update(new_completed_ids)
        return bool(new_completed_ids)

    def _fail_if_fill_gate_stalled(self, made_progress: bool) -> None:
        """Give the fill gate's retry loop a deadline.

        The retry is otherwise unbounded, and it is invisible while it spins:
        the ``continue`` it drives sits before ``iter_counter += 1``, so the
        iteration counter freezes while wall-clock advances. Archived wedges
        show exactly that -- tens of thousands of byte-identical iteration
        lines at ``host_step_time`` ~110 ms, which is this function's own
        ``time.sleep(0.1)`` seen from outside.

        Progress resets the clock, so a slow-but-advancing fill is never
        killed; only a fill that makes no progress at all for the whole
        window is. ``TRTLLM_BENCHMARK_DISAGG_FILL_STALL_SEC=0`` disables the
        bound entirely.

        Raising here surfaces the stall through the executor loop's normal
        error path rather than adding a second one, and the rank that raises
        names itself in the message.
        """
        # A re-armed schedule stage waits for its client, not for transfers.
        if made_progress or (self._benchmark_sweep
                             and self._benchmark_stage_fetched() == 0):
            self._benchmark_fill_stall_since = None
            return
        timeout_s = self._benchmark_fill_stall_timeout_sec
        if timeout_s <= 0:
            return
        now = time.monotonic()
        if self._benchmark_fill_stall_since is None:
            self._benchmark_fill_stall_since = now
            return
        stalled_for = now - self._benchmark_fill_stall_since
        if stalled_for < timeout_s:
            return
        self._benchmark_fill_stall_since = None
        raise RuntimeError(
            f"Benchmark disagg fill gate made no progress for "
            f"{stalled_for:.0f}s on rank {self.dist.rank} "
            f"(TRTLLM_BENCHMARK_DISAGG_FILL_STALL_SEC="
            f"{timeout_s:.0f}). The KV transfers this gate waits on are not "
            f"completing; the loop would otherwise retry forever without "
            f"advancing iter_counter.")

    def _resolve_packed_sync_enabled(self) -> bool:
        """Resolve the attention_dp_config.enable_packed_sync gate from config-derived state.

        The packed exchanges (_adp_loop_head_exchange,
        _adp_post_schedule_exchange) replace per-iteration attention-DP
        collectives of the disaggregated executor loops with two fixed-width
        int64 tensor all-gathers. Every term below is identical on every rank
        and for every executor instance built on this engine (the KV-cache
        estimation executor evaluates the same llm_args, dist and
        environment), which is what keeps the collective sequence uniform.
        Modes whose collectives the packing does not cover keep today's code:
        non-ADP TP, PP > 1, CP, aggregated ADP (no transceiver, so no
        loop-head vote exists), in-flight cancel (world poison all-reduce), KV
        connectors (second _can_queue), benchmark disagg, speculative decoding
        / drafters, enable_early_first_token_response, iteration stats (their
        payload is variable-width and holds a float), conditional attention DP and
        KV-load routing telemetry.
        """
        attention_dp_config = self.llm_args.attention_dp_config
        if attention_dp_config is None or not attention_dp_config.enable_packed_sync:
            return False
        dist = self.dist
        world_size = self._dist_size(dist, "world_size")
        inactive_reasons = []
        if not self.enable_attention_dp:
            inactive_reasons.append("attention DP is off")
        if world_size == 1:
            inactive_reasons.append("single rank")
        if self._dist_size(dist, "tp_size") != world_size:
            inactive_reasons.append("tp_size != world_size")
        if self._dist_size(dist, "pp_size") != 1:
            inactive_reasons.append("pp_size > 1")
        if self._dist_size(dist, "cp_size") != 1:
            inactive_reasons.append("cp_size > 1")
        if self.kv_cache_transceiver is None:
            inactive_reasons.append("no KV cache transceiver")
        if is_disagg_inflight_cancel_enabled():
            inactive_reasons.append("TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL=1")
        if self.kv_connector_manager is not None:
            inactive_reasons.append("KV connector")
        if self.is_benchmark_disagg:
            inactive_reasons.append("benchmark disagg")
        if self.drafter is not None:
            inactive_reasons.append("drafter")
        if getattr(self.model_engine, "is_spec_decode", False):
            inactive_reasons.append("speculative decoding")
        if self.enable_early_first_token_response:
            inactive_reasons.append("enable_early_first_token_response")
        if self.enable_iter_perf_stats:
            inactive_reasons.append("enable_iter_perf_stats")
        if not hasattr(self.model_engine, "make_graph_batch"):
            inactive_reasons.append("engine without make_graph_batch")
        if not hasattr(getattr(self, "adp_router", None),
                       "gather_all_rank_states_with_extras"):
            inactive_reasons.append("router without packed rank-state gather")
        if getattr(self, "_enable_remote_tail_adp", False):
            # Conditional attention DP decides can_queue from its own size
            # gather and votes forward work on the rank-state gather; the
            # packed exchanges carry neither.
            inactive_reasons.append("conditional attention DP")
        if self._mm_encoder_item_scheduling_enabled:
            # An encoder error can empty a rank's batch after the packed
            # can_queue vote was taken.
            inactive_reasons.append("multimodal encoder item scheduling")
        if self._kv_load_tracker.enabled:
            # The packed exchanges do not carry the KV-cache load telemetry
            # that routing reads from the rank-state gather.
            inactive_reasons.append("KV load routing telemetry")
        enabled = not inactive_reasons
        if getattr(dist, "rank", 0) == 0:
            if enabled:
                logger.info("attention_dp_config.enable_packed_sync: packed "
                            "attention-DP executor state exchange enabled")
            else:
                logger.info(
                    "attention_dp_config.enable_packed_sync requested but inactive "
                    f"({', '.join(inactive_reasons)}); using the "
                    "per-vote collectives")
        return enabled

    @nvtx_range("_adp_loop_head_exchange")
    def _adp_loop_head_exchange(self) -> _ADPLoopHeadResult:
        """Packed loop-head exchange (enable_packed_sync, "Group A").

        One int64 tensor all-gather carries, per rank, the disagg transfer
        error vote counts, the KV-transfer timeout vote and the attention-DP
        RankState that _fetch_new_requests would otherwise gather itself.
        Replaces the coordinator's handle_errors_synced (steady state) and
        handle_timeouts_synced and the RankState all-gather.
        Local state is always *sent*; whether anything happens is decided by
        the gathered vectors in _adp_apply_loop_head_actions.
        """
        # The head of the coordinator's handle_errors_synced: context sends
        # that failed after leaving the transfer manager join the vote.
        local_vote = self.disagg.local_error_vote()
        n_error_ids = len(local_vote["error_ids"])
        n_blocked_ids = len(local_vote["blocked_ids"])
        # Drained here exactly as handle_timeouts_synced does before its
        # vote: a non-empty local buffer implies any_timeout.
        timed_out = self.disagg.take_pending_timed_out()
        has_kv_timeout = int(bool(timed_out))

        # RankState built exactly as _fetch_new_requests does (next_payload
        # only peeks; finalize consumes once the states are aligned).
        iter_stats_payload = (self._adp_iter_stats.payload_for_exchange()
                              if self.enable_iter_perf_stats else None)
        if self.enable_iter_perf_stats:
            iter_stats_payload = self._with_pending_work_flag(
                iter_stats_payload)
        num_pending_new_requests = 0
        if self._fetch_hint_enabled and self.dist.rank == 0:
            num_pending_new_requests = (
                len(self.request_accumulated) +
                self.executor_request_queue.get_request_queue_size())
        extra_ints = [n_error_ids, n_blocked_ids, has_kv_timeout]
        rank_states, vectors = self.adp_router.gather_all_rank_states_with_extras(
            self.active_requests,
            extra_ints,
            iter_stats_payload=iter_stats_payload,
            num_pending_new_requests=num_pending_new_requests,
            num_pending_request_id_releases=len(
                self._pending_request_id_releases) +
            len(self._overlap_deferred_request_id_releases),
            num_retiring_request_id_holds=int(
                not self.active_requests
                and bool(self._overlap_request_id_holds)))
        any_error = any(vector[0] > 0 for vector in vectors)
        any_timeout = any(vector[2] > 0 for vector in vectors)

        return _ADPLoopHeadResult(vectors=vectors,
                                  any_error=any_error,
                                  any_timeout=any_timeout,
                                  rank_states=rank_states,
                                  timed_out_requests=timed_out)

    def _adp_apply_loop_head_actions(self, result: _ADPLoopHeadResult) -> bool:
        """Apply the voted loop-head actions (enable_packed_sync).

        Rank-uniform: every branch is taken on the gathered result. On an
        error vote the legacy handler runs verbatim on every rank (its dict
        all-gather carries the variable-size id lists, only needed now) and
        the RankStates (likewise after a timeout vote) are considered stale, so _fetch_new_requests gathers
        again after the failed requests left active_requests -- exactly
        today's routing inputs. Otherwise the states are stashed for it. On a
        timeout vote the coordinator fails this rank's drained buffer (an
        empty list on ranks without a timeout, like handle_timeouts_synced).
        Returns the coordinator's flush-before-idle-fetch flag.
        """
        flush_transfer_errors = False
        if result.any_error:
            flush_transfer_errors = self.disagg.handle_errors_synced()
        if result.any_timeout:
            self.disagg.fail_timed_out_synced(result.timed_out_requests)
        if result.any_error or result.any_timeout:
            self._prefetched_rank_states = None
        else:
            self._prefetched_rank_states = result.rank_states
        return flush_transfer_errors

    @nvtx_range("_adp_post_schedule_exchange")
    def _adp_post_schedule_exchange(self,
                                    scheduled_batch: ScheduledRequests) -> None:
        """Packed post-schedule exchange (enable_packed_sync, "Group B").

        One int64 tensor all-gather of ``[batch_size, can_run_cuda_graph,
        graph_batch_size]`` per rank replaces the _can_queue all-gather and
        the cuda-graph runner's pre-padding all-gather (_get_padded_batch).
        Both results are stashed for their legacy consumers (use if present,
        else gather). The runner's row is built from the very batch the
        forward hands it (PyTorchModelEngine.make_graph_batch), so the hint
        equals what the runner would gather; the post-padding graph-key
        gather is kept, its input depends on a rank-local dummy allocation.
        """
        batch_size = scheduled_batch.batch_size
        graph_batch, _ = self.model_engine.make_graph_batch(
            scheduled_batch,
            self.resource_manager,
            enable_spec_decode=self.enable_spec_decode,
            runtime_draft_len=self.runtime_draft_len)
        cuda_graph_runner = getattr(self.model_engine, "cuda_graph_runner",
                                    None)
        can_run_cuda_graph = bool(
            cuda_graph_runner._can_run_cuda_graph_batch(
                graph_batch)) if cuda_graph_runner is not None else False
        vectors = self.dist.allgather_ints(
            [batch_size,
             int(can_run_cuda_graph), graph_batch.batch_size])
        batch_sizes = [vector[0] for vector in vectors]
        graph_hint = [(bool(vector[1]), vector[2], SampleType.FULL.value)
                      for vector in vectors]

        self._packed_can_queue = (0 not in batch_sizes, batch_size > 0)
        if cuda_graph_runner is not None:
            cuda_graph_runner.set_adp_graph_batch_hint(graph_hint)

    def _clear_adp_graph_batch_hint(self) -> None:
        cuda_graph_runner = getattr(getattr(self, "model_engine", None),
                                    "cuda_graph_runner", None)
        clear = getattr(cuda_graph_runner, "clear_adp_graph_batch_hint", None)
        if clear is not None:
            clear()

    def _reset_adp_packed_sync_for_warmup(self) -> None:
        """Put the shared cuda-graph runner into its knob-off state before
        warmup: no padding hint may survive from a previous executor instance
        on this engine (KV-cache estimation), so warmup gathers as today."""
        self._clear_adp_graph_batch_hint()

    def _adp_clear_packed_sync_state(self) -> None:
        """End-of-pass clear of every enable_packed_sync stash.

        Forward-less passes set the padding hint without a consumer, and the
        RankState / can_queue stashes must never outlive the pass that
        produced them. Unconditional and rank-uniform; a no-op when nothing
        is set (knob off).
        """
        self._prefetched_rank_states = None
        self._packed_can_queue = None
        self._clear_adp_graph_batch_hint()

    def _emit_initial_stats(self) -> None:
        """Emit a startup stats snapshot so that cache_config_info is
        immediately available to external metric scrapers (e.g. the
        Kubernetes Inference Gateway EPP) before any inference request."""
        if not self.enable_iter_perf_stats:
            return
        # Zero-duration records report this value until the first measured one.
        free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
        self._last_gpu_mem_usage = total_gpu_memory - free_gpu_memory
        stats = self._get_init_iter_stats(0, 0)
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        kv_stats = kv_cache_manager.get_kv_cache_stats()
        kv_stats_to_save = KvCacheStats()
        kv_stats_to_save.max_num_blocks = kv_stats.max_num_blocks
        kv_stats_to_save.tokens_per_block = kv_stats.tokens_per_block
        kv_stats_to_save.free_num_blocks = kv_stats.free_num_blocks
        kv_stats_to_save.used_num_blocks = kv_stats.used_num_blocks
        stats.kv_cache_stats = kv_stats_to_save
        self._append_iter_stats(stats)

    def _build_step_scope_label(self,
                                scheduled_batch: ScheduledRequests,
                                phase: Optional[str] = None) -> str:
        """Format a per-iteration scope label for ``torch.profiler``.

        The label uses a ``step[...]`` convention that exposes per-iteration
        boundaries in chrome traces and can be parsed programmatically. The
        label appears in the Kineto ``user_annotation`` /
        ``gpu_user_annotation`` lanes.

        Format:
          - ``step[DECODE bs=N]`` when every scheduled request is in
            generation phase (no context requests this iteration).
          - ``step[EXTEND bs=N toks=M]`` when any context requests are
            scheduled. ``bs`` is the number of extend (context) requests
            and ``toks`` is the total number of context tokens being
            processed this iteration (sum of each request's
            ``context_chunk_size`` plus encoder replay rows).

        Exactly one bare ``step[...]`` scope is emitted per iteration, so a
        trace consumer can derive iteration boundaries by counting them.
        The overlap-scheduler loop cannot wrap the whole iteration in a
        single scope -- ``_update_requests`` for the previous batch runs
        between the forward and the sampling region -- so it emits its
        second, non-nested scope with a ``phase`` suffix
        (``step[...] sample``). Suffixed labels are distinct strings and
        must not be counted as iteration boundaries.

        Args:
            scheduled_batch: The batch scheduled for this iteration.
            phase: Optional sub-iteration phase name. When set, it is
                appended after the bracketed body to keep the resulting
                label distinguishable from the bare per-iteration label.
        """
        num_ctx = scheduled_batch.num_context_requests
        num_gen = scheduled_batch.num_generation_requests
        total_toks = _scheduled_context_tokens(scheduled_batch.context_requests)
        scope_name = _forward_phase_scope_name(total_toks, num_gen)
        if scope_name == "trtllm::decode":
            label = f"step[DECODE bs={num_gen}]"
        else:
            label = f"step[EXTEND bs={num_ctx} toks={total_toks}]"
        return f"{label} {phase}" if phase else label

    def _step_scope(self,
                    scheduled_batch: ScheduledRequests,
                    phase: Optional[str] = None):
        """Return the per-iteration ``step[...]`` profiler scope.

        Only builds the label and enters ``torch.profiler.record_function``
        while a profile window is actually active. Both cost real time on
        every executor iteration -- ``_build_step_scope_label`` formats a
        string and sums ``context_chunk_size`` over the scheduled context
        requests, and ``record_function`` traps into the profiler
        machinery -- and none of that is observable unless someone is
        profiling.

        This matters beyond raw throughput: on a single-GPU deployment the
        executor loop shares the GIL with the FastAPI event loop, so
        per-iteration Python work in this loop delays HTTP handlers. The
        disaggregated clock handshake (``/steady_clock_offset``) estimates
        its offset from a single round trip, so a few milliseconds of added
        latency there skews every timestamp the server reports afterwards.

        ``ProfileController.enabled`` is read without its lock on
        purpose: this is a per-iteration fast path, and the worst case is
        that a window that just opened or closed is reflected one
        iteration late in the trace. Taking the lock here would put a
        mutex in the hot loop to buy nothing.

        Returns:
            A context manager -- ``nullcontext()`` when no profile window
            is active, otherwise a ``record_function`` for this iteration.
        """
        if not self._profile_controller.enabled:
            return nullcontext()
        return torch.profiler.record_function(
            self._build_step_scope_label(scheduled_batch, phase))

    def _prime_dwdp(self) -> None:
        """Start DWDP for the next forward of the non-overlap loop.

        Expert DWDP starts its prefetch (``DwdpManager.start_forward``): the
        first MoE layers, unless the previous forward already prefetched them,
        each after the layer's dense weights when dense DWDP is attached. A
        standalone dense DWDP manager enqueues the dense weights of the first
        two layers. Dense DWDP skips what is primed already and leaves the
        recovery after an aborted forward to the model's forward entry (H0).
        The overlap and pipeline-parallel loops do not call this: expert DWDP
        refuses the overlap scheduler, and a standalone dense DWDP manager is
        primed by H0 in every forward there.
        """
        if self.dwdp_manager is not None:
            self.dwdp_manager.start_forward()
        elif self.dense_dwdp_manager is not None:
            self.dense_dwdp_manager.prefetch_first_layers()

    def _context_votes(self, *flags: bool) -> List[Tuple[bool, ...]]:
        """Agree on host decisions without submitting work to the GPU."""
        vec = [int(flag) for flag in flags]
        if self._dist_size(self.dist, "cp_size") > 1:
            rows = self.dist.tp_cp_allgather_int64(vec, prefer_cpu=True)
        elif self._dist_size(self.dist, "tp_size") > 1:
            rows = self.dist.tp_allgather_int64(vec, prefer_cpu=True)
        else:
            return [flags]
        return [tuple(bool(v) for v in row) for row in rows]

    def _context_step_votes(self, ok: bool, *flags:
                            bool) -> list[tuple[bool, ...]]:
        """Keep ranks on the same recovery path before the next collective."""
        fatal = self._fatal_error is not None
        votes = self._context_votes(ok, fatal, *flags)
        if any(row[0] != ok or (ok and row[1] != fatal) for row in votes):
            raise RuntimeError(
                f"Context ranks disagree on the step outcome: {votes}")
        if not ok and not fatal and any(row[1] for row in votes):
            # All ranks failed the step. A peer exhausted its local budget.
            # Drain this rank without charging it for the failure twice.
            message = "Fatal error on another context rank"
            self._fatal_error = RuntimeError(message)
            self._handle_errors(message, charge_budget=False)
        return votes

    def _configure_disagg_overlap_switches(self) -> None:
        """Select one CTX optimization for the worker's scheduling loop."""
        self._early_host_work = self._overlap_ctx_finish_first = False
        if (self.kv_cache_transceiver is None or self.enable_attention_dp
                or self.dist.pp_size != 1):
            return

        # Even a rank with an unset or malformed switch must join the vote.
        valid = True
        try:
            early = env_switch(EARLY_HOST_WORK_ENV) is True
            first = env_switch(OVERLAP_CTX_FINISH_FIRST_ENV) is True
        except ValueError:
            valid = early = first = False
        eligible = (self._is_kv_manager_v2
                    and disagg_role(self.llm_args) == "context"
                    and self.kv_connector_manager is None
                    and not self.kv_cache_transceiver.pipeline_transfer_enabled)
        votes = self._context_votes(
            valid, early and eligible and self.disable_overlap_scheduler, first
            and eligible and not self.disable_overlap_scheduler)
        invalid = [i for i, (ok, _, _) in enumerate(votes) if not ok]
        if invalid:
            raise ValueError(
                f"Invalid {EARLY_HOST_WORK_ENV} or "
                f"{OVERLAP_CTX_FINISH_FIRST_ENV} on rank(s) {invalid}")
        if len(set(votes)) != 1:
            logger.warning(f"Inconsistent {EARLY_HOST_WORK_ENV} or "
                           f"{OVERLAP_CTX_FINISH_FIRST_ENV} across ranks. "
                           "Using the default execution order.")
            return
        _, self._early_host_work, self._overlap_ctx_finish_first = votes[0]
        if (early or first) and not (
                self._early_host_work
                or self._overlap_ctx_finish_first) and self.dist.rank == 0:
            logger.warning(
                "Ignoring context overlap switches on an unsupported "
                "worker or scheduling loop.")

    @staticmethod
    def _context_only(batch: ScheduledRequests) -> bool:
        return (bool(batch.context_requests) and not batch.generation_requests
                and not batch.encoder_requests
                and all(r.is_context_only_request
                        for r in batch.context_requests))

    def _enqueue_early_context_requests(self) -> None:
        """Queue the normal prefix. Leave cancellation and control to the loop head."""
        items: List[RequestQueueItem] = []
        if self.dist.rank == 0 and not self.request_accumulated:
            items = self.executor_request_queue.get_from_request_queue(
                datetime.timedelta(0), wait_for_batch=False)
            for i, item in enumerate(items):
                if not item.is_normal_request:
                    self.request_accumulated.extend(items[i:])
                    del items[i:]
                    break
        items = self._handle_special_queue_items(
            self.request_broadcaster.broadcast(items, prefer_cpu=True))
        if items and self.dist.rank == 0 and self.dist.world_size > 1:
            self.executor_request_queue.mark_dispatched_request_ids(items)
        self.waiting_queue.add_requests(items)

    def _apply_context_sample(
            self,
            state: SampleState,
            resources: Optional[ResourceManager] = None) -> bool:
        """Wait once and settle sampling errors before any rank sends KV."""
        # A failed device wait must escape the loop. No vote or slot reuse
        # is safe until the sampler has relinquished its buffers.
        if state.sampler_event is not None:
            state.sampler_event.synchronize()
        error = None
        fatal = False
        try:
            self._apply_sample_results(state, resources)
        except Exception as exc:
            traceback.print_exc()
            error = str(exc) or "Sampling failed"
            logger.error(f"Encountered an error in sampling: {error}")
            fatal = self._error_budget.consume(error)
        votes = self._context_votes(error is None, fatal)
        if all(ok for ok, _ in votes):
            return True
        message = error or "Sampling failed on another context rank"
        if any(failed for _, failed in votes):
            self._fatal_error = RuntimeError(message)
        self._handle_errors(message, charge_budget=False)
        return False

    def _executor_loop(self) -> None:
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        with self._profiler() as profile_step, self.hang_detector, \
                self._private_loop_stream_scope():
            sample_state = None
            iter_start_time = time.time()
            iter_stats = None
            can_forward = not self.is_benchmark_disagg
            while True:
                self.hang_detector.checkpoint()
                profile_step()
                if self.enable_iter_perf_stats:
                    iter_start_time = time.time()

                if self._resource_governor_enabled:
                    self._sync_and_process_resource_governor_queue()

                if self._is_kv_manager_v2 and self._can_pause_for_rebalance():
                    self._maybe_rebalance_kv_pools()

                if self._packed_sync_enabled:
                    # No input copy is in flight in this loop, so the voted
                    # actions follow the exchange directly.
                    flush_transfer_errors = self._adp_apply_loop_head_actions(
                        self._adp_loop_head_exchange())
                else:
                    flush_transfer_errors = self.disagg.handle_errors_synced()
                if flush_transfer_errors and (not self.gather_all_responses
                                              or self.dist.tp_size
                                              == self.dist.world_size):
                    # Error cleanup can remove the last live request. Publish
                    # its response before the next fetch can block on an idle
                    # queue. A TP-uniform vote cannot trigger a wider-world
                    # response gather; that keeps the existing aligned flush.
                    self._flush_pending_transfer_responses()

                scheduled_batch, iter_stats = self._prepare_and_schedule_batch()

                if scheduled_batch is None:
                    # handle_errors_synced() can buffer a non-fatal response
                    # before scheduling observes shutdown.
                    # Drain it before leaving the loop so the client does not
                    # wait for its own timeout. Scheduling shutdown is
                    # model-parallel synchronized, so every ADP rank reaches
                    # this collective together.
                    self._flush_pending_transfer_responses()
                    self._event_loop_completed = True
                    break

                can_forward, should_retry = self._check_benchmark_disagg_gate(
                    scheduled_batch, can_forward)
                if should_retry:
                    self._release_unused_connector_reservations()
                    if self._is_kv_manager_v2:
                        self._revert_unexecuted_alloc(scheduled_batch)
                        self._terminate_recompute_paused_requests(
                            scheduled_batch)
                        self._pause_recompute_paused_requests(scheduled_batch)
                    self._finalize_adp_dummy_allocation(False)
                    # _check_benchmark_disagg_gate() makes this retry decision
                    # with a model-parallel all-gather. Flush before retrying so
                    # a response buffered at the top of this pass is not held
                    # until the benchmark fill gate opens.
                    self._flush_pending_transfer_responses()
                    continue

                if self._mm_encoder_item_scheduling_enabled:
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                    self._pause_recompute_paused_requests(scheduled_batch)
                else:
                    for request in scheduled_batch.paused_requests:
                        self._free_request_resources(request,
                                                     for_recompute=True)
                    self._pause_requests(scheduled_batch.paused_requests)

                finished_requests = []
                sample_state = None
                scheduled_batch_stats = None
                gpu_forward_start = None
                gpu_forward_end = None
                gpu_forward_events_from_perf_pool = False

                can_queue, _ = self._can_queue(scheduled_batch)
                self._release_unused_connector_reservations(
                    scheduled_batch if can_queue else None)

                if can_queue:
                    self._prepare_disagg_gen_transmission_complete(
                        scheduled_batch)
                    if self.kv_cache_transceiver:
                        # Return the first token to the client
                        self._handle_first_token_response(scheduled_batch)

                    self._handle_dynamic_draft_len(scheduled_batch)

                    self._maybe_record_hang_diagnostic_phase(
                        "preparing_resources", scheduled_batch)
                    self.resource_manager.prepare_resources(scheduled_batch)

                if self._kv_connector_moves_kv:
                    self.kv_connector_manager.handle_metadata()

                if can_queue:
                    # Connector preparation can change the batch. Its status
                    # vote also supplies the updated fleet queue decision.
                    can_queue, _ = self._kv_connector_start_batch(
                        scheduled_batch)
                elif self._kv_connector_moves_kv:
                    can_queue, _ = self._can_queue(scheduled_batch)

                if not can_queue:
                    self._revert_unexecuted_alloc(scheduled_batch)
                self._finalize_adp_dummy_allocation(can_queue)

                if not can_queue and scheduled_batch.encoder_requests:
                    self._run_encoder_step(scheduled_batch.encoder_requests)

                if can_queue:
                    # init_disagg_gen_requests must be before engine forward, where the prev_seq_slot is updated.
                    if self.guided_decoder is not None:
                        self.guided_decoder.add_batch(scheduled_batch)
                        if self.kv_cache_transceiver:
                            self.guided_decoder.init_disagg_gen_requests()

                    if self.drafter is not None and self.use_spec_decode:
                        if self.guided_decoder is not None:
                            self.guided_decoder.rollback_rejected_tokens()
                        with request_context(
                                is_draft=self.draft_model_engine is not None,
                                scheduled_requests=scheduled_batch):
                            self.execution_stream.wait_stream(
                                torch.cuda.current_stream())
                            with torch.cuda.stream(self.execution_stream):
                                self.drafter.prepare_draft_tokens(
                                    scheduled_batch, self.resource_manager)
                                # Pad draft tokens to the max draft length and extend KV cache
                                # capacity to match. This is for CUDA graph compatibility.
                                self.drafter.pad_draft_tokens_for_cuda_graph(
                                    scheduled_batch, self.resource_manager)
                            torch.cuda.current_stream().wait_stream(
                                self.execution_stream)
                        # add_batch must be called again to pick up the updated draft tokens.
                        if self.guided_decoder is not None:
                            self.guided_decoder.add_batch(scheduled_batch)
                            if hasattr(self.drafter, "guided_decoder"):
                                self.guided_decoder.rollback_draft_tokens()

                    scheduled_batch_stats = (
                        self._collect_scheduled_batch_stats(scheduled_batch)
                        if iter_stats is not None else None)
                    self._commit_kv_cache_stats(scheduled_batch)

                    # GPU and CPU timing for perf metrics
                    gpu_forward_start, gpu_forward_end, gpu_sample_end = self.perf_manager.create_timing_events(
                    )
                    if iter_stats is not None and gpu_forward_start is None:
                        gpu_forward_start, gpu_forward_end = self.perf_manager.borrow_forward_timing_events(
                        )
                        gpu_forward_events_from_perf_pool = True

                    # Emit a step[...] user_annotation scope around the
                    # forward+sample region so Kineto traces from
                    # trtllm-serve /start_profile expose per-iteration
                    # boundaries with a consistent category and label
                    # format.
                    sample_timing = None
                    guided_decoder_failed_requests = None
                    with self._step_scope(scheduled_batch):
                        if scheduled_batch.encoder_requests:
                            self._submit_encoder_step(
                                scheduled_batch.encoder_requests)

                        with self.perf_manager.record_perf_events(
                                gpu_forward_start,
                                gpu_forward_end) as fwd_timing:
                            self._prime_dwdp()
                            batch_outputs = self._forward_step(scheduled_batch)
                            guided_batch_id = self._capturable_guided_batch_id()

                        # None: _forward_step hit an exception and
                        # _handle_errors already failed the affected requests
                        # and enqueued their error responses. Skip this
                        # iteration's sampling and bookkeeping.
                        if batch_outputs is not None:
                            self._maybe_prefetch_next_iter_mm_encoders(
                                scheduled_batch)

                            if self.guided_decoder is not None:
                                guided_decoder_failed_requests = self.guided_decoder.execute(
                                    batch_outputs['logits'])

                            with self.perf_manager.record_perf_events(
                                    None, gpu_sample_end) as sample_timing:
                                sample_state = self._sample_async(
                                    scheduled_batch, batch_outputs)

                    early = self._early_host_work and not self.is_warmup
                    can_fetch = False
                    if early:
                        step_ok = sample_state is not None
                        ctx_only = step_ok and self._context_only(
                            scheduled_batch)
                        queue = self.executor_request_queue
                        fetch_ok = (not self.control_requests
                                    and not self.is_shutdown
                                    and queue.batch_wait_timeout_ms == 0)
                        votes = self._context_step_votes(
                            step_ok, ctx_only, fetch_ok)
                        if step_ok:
                            early = all(ctx for _, _, ctx, _ in votes)
                            can_fetch = all(fetch for _, _, _, fetch in votes)
                        else:
                            # The forward or sampler already failed the batch.
                            batch_outputs = None
                    if batch_outputs is not None:
                        if self.perf_manager.enabled:
                            assert sample_timing is not None
                            self.perf_manager.save_timing_to_requests(
                                scheduled_batch.all_requests(),
                                gpu_forward_start, gpu_forward_end,
                                gpu_sample_end, fwd_timing.start_time,
                                fwd_timing.end_time, sample_timing.start_time,
                                sample_timing.end_time)

                        # Handle guided decoder errors after _sample_async to avoid state conflicts.
                        # If called before, failed requests would be marked as GENERATION_COMPLETE,
                        # causing _sample_async to fail when accessing context_chunk_size property.
                        self._handle_guided_decoder_errors(
                            scheduled_batch, guided_decoder_failed_requests)

                        # Handle SaveHiddenStates mode - save hidden states after forward
                        if not self.is_warmup:
                            spec_resource_mgr = self.resource_manager.resource_managers.get(
                                ResourceManagerType.SPEC_RESOURCE_MANAGER)
                            if spec_resource_mgr is not None and hasattr(
                                    spec_resource_mgr, 'process_and_save'):
                                spec_metadata = self.model_engine.spec_metadata
                                spec_resource_mgr.process_and_save(
                                    scheduled_batch, spec_metadata)

                        if early:
                            # Updating V2 can rewrite the host page table.
                            self._wait_for_model_engine_input_copy()
                        self._update_request_states(scheduled_batch)
                        if early:
                            self._update_v2_context_resources(scheduled_batch)
                            if can_fetch:
                                self._enqueue_early_context_requests()
                            update_ok = self._apply_context_sample(
                                sample_state, self.resource_manager)
                        else:
                            self._update_requests(sample_state,
                                                  self.resource_manager)
                            update_ok = True
                        if not update_ok:
                            sample_state = None
                        else:
                            if self.speculation_gate is not None:
                                self._update_batch_acceptance_rate(
                                    scheduled_batch,
                                    sample_state,
                                    iteration_id=self.iter_counter)

                            if self._is_kv_manager_v2:
                                # Finalize V2 KV before transfer/response handling can
                                # terminate the request.
                                if not early:
                                    self._update_v2_context_resources(
                                        scheduled_batch)
                                self._update_v2_generation_resources(
                                    scheduled_batch)
                            self._send_kv_async(scheduled_batch.all_requests())

                            self._handle_nonfinite_logits(sample_state)
                            self._handle_capturable_guided_decoder_errors(
                                scheduled_batch, guided_batch_id)
                            # Rides on _handle_responses' gather; see
                            # _process_previous_batch.
                            self.disagg.apply_pending_context_failures()
                            self._merge_pending_transfer_responses()
                            self._handle_canceled_requests()
                            finished_requests = self._handle_responses()
                            # Complete ctx send sessions AFTER responses are created so
                            # _handle_responses sees the request before it is terminated.
                            self.disagg.reap_context_sends(0)
                            # Compute GPU times after _handle_responses creates metric entries
                            # (safe in non-overlap mode: no next iteration to overwrite events)
                            self.perf_manager.compute_batch_gpu_times(
                                scheduled_batch.all_requests())
                            attn_metadata = self.model_engine.attn_metadata
                            kv_cache_dtype_byte_size = (
                                self.model_engine.kv_cache_dtype_byte_size)
                            self.resource_manager.update_resources(
                                scheduled_batch,
                                attn_metadata,
                                kv_cache_dtype_byte_size,
                                skip_kv_cache_manager=self._is_kv_manager_v2)
                    else:
                        # Healthy attention-DP peers still enter the
                        # _handle_responses gather this rank just skipped, and
                        # collectives pair by call order, so enter it with an
                        # empty response list to keep the group aligned. No-op
                        # without attention DP.
                        self._enqueue_responses([])

                # Drain timeout buffer outside ``if can_queue`` so the synced
                # collective fires every iter regardless of future restructuring.
                # Under enable_packed_sync the buffer is reported and drained
                # by the next loop-head exchange instead.
                if not self._packed_sync_enabled:
                    self.disagg.handle_timeouts_synced()
                # Drop any enable_packed_sync stash this pass left behind
                # (unconsumed padding hint on a forward-less pass).
                self._adp_clear_packed_sync_state()

                self.disagg.check_transfer_timeouts(
                    only_with_context_sends=True)

                if not self.enable_attention_dp:
                    self._kv_connector_terminate_requests()

                # This is the one ADP-synchronized response flush for a
                # completed executor-loop pass. It is deliberately outside
                # ``if can_queue``: non-fatal errors can be buffered on an
                # idle pass, and every ADP rank must enter the tp_gather in
                # the same order. Keep it after all per-pass error handling
                # so a response is not needlessly delayed to the next pass.
                self._flush_pending_transfer_responses()

                # KV-cache event flushing performs an attention-DP allgather,
                # so every rank enters it on every pass. After the flush, so
                # the events of requests it terminated (including those
                # finished without a batch) are published this pass.
                if self.enable_kv_cache_events:
                    self._add_kv_cache_events()

                if self.enable_iter_perf_stats and sample_state is not None:
                    iter_stats = self._take_pending_new_active_requests(
                        iter_stats)
                    self._process_iter_stats(
                        finished_requests, self.active_requests,
                        BatchState(scheduled_requests=scheduled_batch,
                                   sample_state=sample_state,
                                   iter_stats=iter_stats,
                                   iter_id=self.iter_counter,
                                   iter_start_time=iter_start_time,
                                   scheduled_batch_stats=scheduled_batch_stats,
                                   gpu_forward_start_event=gpu_forward_start,
                                   gpu_forward_end_event=gpu_forward_end,
                                   gpu_forward_events_from_perf_pool=
                                   gpu_forward_events_from_perf_pool))
                elif gpu_forward_events_from_perf_pool:
                    self.perf_manager.release_forward_timing_events(
                        gpu_forward_start, gpu_forward_end)
                if sample_state is None:
                    self._process_close_out_iter_stats(iter_stats,
                                                       iter_start_time)
                if not can_queue:
                    self._maybe_emit_quiescent_stats(engine_idle=False)
                # Same lockstep guarantee for iter-stats; no-op when
                # TLLM_METRICS_ALL_RANKS=0.
                self._flush_iter_stats_synced()

                if not can_queue:
                    self.disagg.pace_idle()

                self.iter_counter += 1

    def _prepare_draft_requests(self):
        try:
            # Set draft tokens here to make the KV cache manager
            # and scheduler aware of them.
            for req in self.active_requests:
                if req.state not in (LlmRequestState.GENERATION_IN_PROGRESS,
                                     LlmRequestState.DISAGG_GENERATION_INIT):
                    continue

                # Skip DISAGG_GENERATION_INIT: snapshotting the dummy py_draft_tokens leaks stale state into the first real draft.
                if req.state == LlmRequestState.GENERATION_IN_PROGRESS:
                    req.py_last_draft_tokens = req.py_draft_tokens

                if self.max_total_draft_tokens > 0 and self.use_spec_decode and not req.py_disable_speculative_decoding:
                    req.py_draft_tokens = [0] * self.max_total_draft_tokens
                    req.py_draft_pages_allocated = self.max_total_draft_tokens
                else:
                    req.py_draft_tokens = []
                    req.py_draft_pages_allocated = 0

        except Exception as e:
            traceback.print_exc()
            error_msg = str(e)
            logger.error(f"Encountered an error in decode: {error_msg}")
            self._handle_errors(error_msg)

    def _maybe_retire_ready_context_batch(
            self, scheduled_batch: ScheduledRequests) -> bool:
        """Retire a completed context-only batch before another prefill.

        In the overlap loop, an eager context step can finish on the GPU before
        the next iteration launches. Holding it across a second prefill delays
        its first tokens without hiding GPU work.

        Returns:
            True if this call retired ``previous_batch`` and removed finished
            or inactive requests from ``scheduled_batch``.
        """
        # Rank-uniform exclusions: keep multi-rank collectives, disagg/connector
        # transfers, paused-request handling, and multistep prefixes untouched.
        if (not scheduled_batch.context_requests
                or scheduled_batch.paused_requests
                or scheduled_batch.recompute_paused_requests):
            return False
        batch = self.previous_batch
        if batch is None or batch.multistep_prefix:
            return False
        if (self._dist_size(self.dist, "world_size") > 1
                or self.enable_attention_dp
                or self.kv_cache_transceiver is not None
                or self.kv_connector_manager is not None):
            return False
        prev_scheduled = batch.scheduled_requests
        if prev_scheduled.generation_requests:
            return False
        prev_ctx = prev_scheduled.context_requests
        if not prev_ctx or any(r.is_context_init_state for r in prev_ctx):
            return False
        if not any(
                r.streaming or r.state == LlmRequestState.GENERATION_TO_COMPLETE
                for r in prev_ctx):
            return False
        # Rank-local readiness poll (safe because world_size == 1 above).
        sample_state = batch.sample_state
        sampler_event = (sample_state.sampler_event
                         if sample_state is not None else None)
        if sampler_event is None or not sampler_event.is_ready():
            return False
        self._retire_inflight_batch_for_control(scheduled_next=scheduled_batch)
        self._flush_staged_responses()
        if (self._defer_generation_only_release
                and self.kv_cache_manager is not None):
            # Release closed KV pages before the next prefill's prepare_resources.
            self.kv_cache_manager.flush_deferred_closes()
        active_ids = {id(r) for r in self.active_requests}

        def _is_live(r: LlmRequest) -> bool:
            return not r.is_finished and id(r) in active_ids

        PyExecutor._filter_scheduled_batch(scheduled_batch, _is_live)
        PyExecutor._record_scheduled_request_counts(self, scheduled_batch)
        return True

    def _retire_inflight_batch_for_control(
            self,
            *,
            scheduled_next: Optional[ScheduledRequests] = None) -> None:
        """Retire the overlap loop's in-flight batch before a control action or prefill.

        ``_handle_control_request`` runs on the executor-loop thread at a point
        every rank reaches in the same iteration (the control sentinel travels
        in the request broadcast and blocks further fetches), so this is a
        lockstep point. The overlap loop may still hold ``previous_batch`` -- a
        batch whose forward and sampling completed but whose results were not
        applied to the requests yet -- on some ranks only: it is kept on a rank
        whose own batch was non-empty while the attention-DP group could not
        queue, and it is None on ranks whose batch was empty. A control action
        that touches the KV cache (weight update + recompute, sleep/wakeup)
        must not run with such a batch pending, and consuming it later from a
        per-rank code path issues the attention-DP gathers of
        ``_flush_pending_transfer_responses`` / ``_handle_responses`` on some
        ranks only, which deadlocks the TP group against the loop's own
        exchanges.

        Mirrors the tail of ``_executor_loop_overlap`` with the loop's own
        divergence handling made unconditional: ranks without a batch join
        every gather with an empty payload. Per rank the collectives are
        [first-token 1] + flush 1 + responses 1 under attention-DP and none
        otherwise. Pipeline parallelism keeps its in-flight microbatches
        (``previous_batch`` is a ``BatchStatePP`` consumed by
        ``_handle_executed_batch``) and is out of scope, as is the non-overlap
        loop, which never has an in-flight batch.

        Also called by ``_maybe_retire_ready_context_batch`` on single-rank
        executors before a back-to-back prefill. Every caller must make a
        rank-uniform retirement decision. When ``scheduled_next`` is given,
        ``_process_previous_batch`` forwards it to iteration stats so the
        already-scheduled batch is not counted as queued.
        """
        if self.dist.pp_size > 1 or self.disable_overlap_scheduler:
            return
        batch = self.previous_batch
        if batch is not None:
            self._commit_overlap_samples(batch)
            if self.speculation_gate is not None:
                self._update_batch_acceptance_rate(
                    batch.scheduled_requests,
                    batch.sample_state,
                    iteration_id=self.iter_counter)
            self._send_kv_async(batch.scheduled_requests.all_requests())
        if self.enable_early_first_token_response:
            if batch is not None:
                self._emit_first_token_responses(
                    batch.scheduled_requests,
                    skip_request_ids=self._failed_request_ids(batch))
            else:
                self._enqueue_responses([])
        self._flush_pending_transfer_responses()
        if batch is not None:
            self._commit_kv_cache_stats(batch.scheduled_requests)
            self._wait_for_model_engine_input_copy()
            self._process_previous_batch(scheduled_next=scheduled_next)
            self.perf_manager.compute_batch_gpu_times(
                batch.scheduled_requests.all_requests())
            self._release_overlap_request_id_holds(batch.scheduled_requests)
            self.previous_batch = None
            self._report_unprocessed_context(None)
        else:
            # Match the one gather _handle_responses issues on ranks that had
            # a batch to process.
            self._enqueue_responses([])
        # The next forward runs on host tokens, like the loop's first iteration.
        self.has_previous_draft_tokens = False

    def _num_inflight_kv_transfers(self) -> int:
        """Context-only requests whose KV has not been pulled yet.

        Zero on an aggregated engine (no transceiver, hence no transfer manager)
        and on mocks that never build one, so callers can treat it as a plain
        count without guarding.
        """
        manager = getattr(self, "async_transfer_manager", None)
        if manager is None:
            return 0
        return len(manager.requests_in_transfer())

    def _control_drain_ready(self,
                             transfers_in_flight: int,
                             connector_pending: bool = False) -> bool:
        """Rank-local part of the drain=True gate (see _handle_control_request).

        Legacy transceiver transfers use _CONTROL_DRAIN_TRANSFER_TIMEOUT_S once
        the queues are empty. Protected ownership must settle through its own
        retirement policy; this control timeout cannot bypass it. Pending KV
        connector loads and transfers also block the control action.
        """
        # Protected transfers remain active work after logical completion.
        queues_busy = (len(self.active_requests) > 0
                       or len(self.waiting_queue) > 0
                       or self.disagg.has_retiring_gen_receives
                       or self._has_pending_context_retirement())
        if not (queues_busy or connector_pending or transfers_in_flight > 0):
            return True
        if transfers_in_flight > 0 and not connector_pending and not queues_busy:
            deadline = getattr(self, "_control_drain_transfer_deadline", None)
            if deadline is None:
                deadline = time.monotonic() + _CONTROL_DRAIN_TRANSFER_TIMEOUT_S
                self._control_drain_transfer_deadline = deadline
                self._control_drain_deadline_warned = False
            if time.monotonic() < deadline:
                return False
            if not getattr(self, "_control_drain_deadline_warned", False):
                self._control_drain_deadline_warned = True
                logger.warning(
                    "[control_action] %d KV transfer(s) still in flight after "
                    "%.0fs; firing the control request anyway. A generation "
                    "engine may decode this KV under the updated weights.",
                    transfers_in_flight,
                    _CONTROL_DRAIN_TRANSFER_TIMEOUT_S,
                )
            return True
        # Queues (or a connector) are still draining; restart the transfer
        # deadline so it only measures time spent waiting on transfers alone.
        self._control_drain_transfer_deadline = None
        return False

    def _handle_control_request(self):
        """Fire the next pending control action at the next step boundary.

        drain=True (default): wait for request queues, protected ownership and
            connector work to drain. Legacy transceiver transfers have a bounded
            wait; expiry permits the action despite possible stale KV.
        drain=False: as soon as a fetched batch contains a control request,
            fire the action first, then continue forwarding requests.
        """
        # Return when control_requests is an empty list, or absent (some
        # unit tests build a mock PyExecutor that never sets the attribute).
        if not getattr(self, "control_requests", None):
            return

        assert len(self.control_requests) == 1, (
            f"Expected exactly one control request to be processed at a time, "
            f"but found {len(self.control_requests)} control requests. "
            f"This may indicate a race condition or improper control request handling."
        )

        from .forward_hot_reload_state import transfers_idle

        pending = self.control_requests[0]
        strict_transfer_drain = bool(
            getattr(pending, "control_strict_transfer_drain", False))

        # Under disaggregated serving a context-only request leaves both queues
        # the moment its forward ends: start_transfer() frees its scheduler slot
        # and parks it in AsyncTransferManager, keeping the KV blocks pinned
        # until the generation engine pulls them. Draining only the two queues
        # would therefore let a weight update land while that KV is still in
        # flight, and the generation engine would decode weights-N KV under
        # weights-N+1. Wait for the transfers as well.
        #
        # Legacy transfers are bounded: a stuck or lost transfer must not park
        # the control request forever -- a refit that never fires hangs the
        # training loop,
        # which is worse than the staleness this avoids. Past the deadline, warn
        # and proceed. A KV connector's pending loads and transfers are still
        # waited for without a bound. Protected ownership instead follows its
        # retirement/fail-close policy and cannot be bypassed by this timeout.
        connector_pending = self._has_pending_connector_transfers()
        transfers_in_flight = self._num_inflight_kv_transfers()
        if pending.control_requires_drain:
            drained = self._control_drain_ready(transfers_in_flight,
                                                connector_pending)
            if strict_transfer_drain:
                drained = drained and transfers_idle(self)
            if (self.enable_attention_dp and self.dist.world_size != 1
                    or self._dist_size(self.dist, "tp_size") > 1):
                # Attention-DP ranks drain independently (per-rank queues). A
                # rank that fires alone parks its loop while its peers still
                # need it for the per-iteration ADP exchanges, so vote and fire
                # only when every rank is drained. Replicated TP ranks vote too:
                # the KV-transfer deadline is wall-clock, so they could cross it
                # in different iterations. All ranks reach this point in every
                # iteration while the control request is pending.
                drained = all(self.dist.tp_allgather(int(drained)))
            if not drained:
                return
        self._control_drain_transfer_deadline = None

        logger.debug(f"[control_action] firing control request "
                     f"drain={pending.control_requires_drain} "
                     f"active_requests={len(self.active_requests)} "
                     f"waiting_queue={len(self.waiting_queue)} "
                     f"kv_transfers_in_flight={transfers_in_flight}")
        # Quiesce the device before the action mutates GPU state. Under the
        # overlap scheduler a previous batch's forward/sample kernels may still
        # be in flight, so an in-place update_weights reload (or sleep/wakeup
        # freeing memory) could race with kernels still reading those tensors.
        torch.cuda.synchronize()
        # Retire the overlap loop's in-flight batch (lockstep on all ranks) so
        # the action runs against a quiescent executor and nothing consumes it
        # later from a per-rank code path.
        self._retire_inflight_batch_for_control()
        self._flush_staged_responses()
        self.control_requests.pop(0)
        control_id = getattr(pending, "control_id", None)
        handler_name = getattr(pending, "control_handler", None)
        if handler_name is not None:
            handler = getattr(self, "_control_handlers", {}).get(handler_name)
            if handler is None:
                raise RuntimeError(
                    f"Unregistered control handler {handler_name!r} for "
                    f"control request {control_id!r}")
            detector = getattr(self, "hang_detector", None)
            with detector.pause() if detector is not None else nullcontext():
                handler(control_id)
            return
        self._active_control_id = control_id
        pending_abort = self._pop_sleep_wakeup_abort(control_id,
                                                     acknowledge=True)
        if pending_abort is not None:
            logger.warning(
                f"[control_action] skipping aborted control request {control_id}: "
                f"{pending_abort}")
            self._active_control_id = None
            return
        with self.hang_detector.pause():
            self.control_action_done.wait()
        self.control_action_done.clear()
        self._active_control_id = None
        if self.dwdp_manager is not None:
            # The action may have changed the expert weights that the last
            # forward pass already prefetched for the next one.
            self.dwdp_manager.invalidate_prefetch()
        logger.debug("[control_action] control request finished")

    def _sync_and_process_resource_governor_queue(self):
        """Synchronize and process resource governor requests across all ranks.

        Only called when ``_resource_governor_enabled`` is `True`.
        Uses a two-phase broadcast: first broadcast the count (a single int),
        then broadcast the actual requests only when count > 0.  This avoids
        serializing and deserializing an empty Python list on every iteration.
        """
        if self.dist.rank == 0:
            if self._resource_governor_queue is not None:
                resource_governor_requests = self._resource_governor_queue.drain(
                )
            else:
                resource_governor_requests = []
            count = len(resource_governor_requests)
        else:
            resource_governor_requests = None
            count = 0

        count = self.dist.broadcast(count, root=0)
        if count == 0:
            return

        resource_governor_requests = self.dist.broadcast(
            resource_governor_requests, root=0)

        for request in resource_governor_requests:
            if isinstance(request, TruncateKVCacheRequest):
                self.kv_cache_manager.truncate_blocks(
                    request.messages, len(request.messages_to_retain))
            else:
                raise ValueError(f"Invalid request type: {type(request)}.")

    def _can_pause_for_rebalance(self) -> bool:
        """Gate KV pool rebalance to the cases the hook supports.

        Scope: no in-flight disagg transfer, no KV connector, no drafter, not
        during warmup or shutdown. Honors the ``enable_kv_pool_rebalance``
        opt-in flag (default off).

        Beam search *is* supported.  It needs no special handling on this side:
        ``KvCache::suspend`` / ``resume`` walk every beam already
        (``_activePages`` iterates ``block.pages.size()``), ``adjust()`` moves
        pages without touching beam width, and the CUDA-graph padding dummies
        are created at ``max_beam_width``.  What did have to change is the
        target the tuner converges to -- ``ratioFromLength`` now models the
        shared prompt prefix and the per-beam tail separately, so the ratio it
        aims at is no longer skewed by beam width.

        Pipeline parallelism *is* supported, but not in the same shape as the
        other two loops.  ``_executor_loop`` and ``_executor_loop_overlap``
        rebalance inline, because at the top of an iteration at most one
        in-flight batch exists (``previous_batch``) and it can be consumed on
        the spot.  ``_executor_loop_pp`` keeps up to ``num_micro_batches``
        batches in flight in a ring, so a ``True`` here only *starts* a drain;
        the rebalance itself happens once the ring is empty.  See
        ``_start_pp_rebalance_drain``.

        A ``True`` here is what puts a TP rank into
        ``_agreed_need_adjustment``'s collective, so ranks that disagree on this
        predicate *on the same iteration* would enter that collective in
        different numbers.  The config checks are identical across ranks by
        construction, and ``is_warmup`` / ``is_shutdown`` are phase flags the
        executor loop already has to keep in lockstep for the many other
        per-iteration collectives it runs, so relying on them adds no new
        requirement.  Note that the throttle below reads ``iter_counter``
        instead of keeping its own counter precisely so that a rank which does
        return early here cannot carry a lasting cadence offset out of it.
        """
        if not self.enable_kv_pool_rebalance:
            return False
        if self._sleeping_memory_tags:
            return False
        if self.kv_cache_transceiver is not None:
            return False
        if self.kv_connector_manager is not None:
            # Rebalance suspends every active request and runs a defragmenting
            # migration, which reassigns slot_id -- the same field a tier
            # eviction reassigns, and the reason tiers below GPU are rejected
            # at bring-up. The addresses a connector holds come from
            # update_state_after_alloc and outlive the iteration, so every
            # connector run is exposed, synchronous included.
            return False
        if self.is_warmup:
            return False
        if self.is_shutdown:
            return False
        if self.drafter is not None:
            return False

        # Throttle the check itself.  Rebalance is rate-limited to once per
        # 120s by the V2 auto-tuner's own cooldown, so polling every iteration
        # buys nothing and costs a collective per iteration in the TP case
        # (see _agreed_need_adjustment).  At typical iteration times this
        # delays a rebalance by a couple of seconds at most.
        #
        # Throttling on iter_counter rather than on a counter of our own is
        # deliberate.  A private counter would only advance on iterations where
        # every gate above already passed, so a single iteration on which one
        # rank returned early would leave that rank's counter permanently offset
        # from its peers -- and the ranks would then reach the collective in
        # _agreed_need_adjustment on different iterations from then on.
        # iter_counter is bumped unconditionally at the end of every executor
        # loop iteration, so being a pure function of the iteration index it
        # cannot accumulate that offset.  This file already throttles the same
        # way for iter stats (see _kv_iter_stats_interval).
        if self.iter_counter % self._rebalance_check_interval != 0:
            return False
        return True

    def _agreed_need_adjustment(self) -> bool:
        """Decide whether to rebalance, identically on every TP rank.

        Every input to ``need_adjustment`` is a deterministic function of the
        request stream -- the sample counters and the moving averages that
        produce the target ratios are all fed from request-derived values with
        no randomness -- **except** the 120s cooldown, which compares against a
        per-rank ``steady_clock`` reading (``kvCacheManager.cpp:855``, stamped
        per rank at ``:126`` and ``:873``).

        Two TP ranks can therefore straddle the cooldown boundary on different
        iterations and rebalance one iteration apart.  That window is enough to
        break TP: ``_prepare_and_schedule_batch`` runs ``_schedule()`` on every
        rank independently with no broadcast, so ranks holding different pool
        geometry can admit different requests and issue mismatched collectives.

        So rank 0 of the TP group decides and broadcasts.  Only the *trigger*
        needs agreement -- the resulting ratios do not, because they are pure
        functions of statistics that are already identical across TP ranks, and
        those statistics keep being maintained on every rank regardless (they
        are updated from the KvCache close path, not from this read).

        Context parallelism needs the same treatment.  A request is split across
        CP ranks, so they must admit it together, and CP runs on the same
        executor loops as TP -- the loop choice keys only on ``pp_size`` -- which
        means CP ranks also compute ``_schedule()`` independently.  Note that
        ``dist.tp_size`` is ``mapping.tp_size``, which is 1 for a pure-CP job, so
        keying on it alone would silently leave CP unsynchronized.  Under
        Ulysses, CP is folded into attention TP (``attn_tp_size = tp_size *
        cp_size``), making those ranks TP-shaped for KV purposes.

        Broadcasting over the CP group and then the TP group propagates global
        rank 0's decision to everyone: after the CP step each rank holds
        ``V(its tp_rank, cp_rank 0)``, and the TP step then replaces that with
        ``V(tp_rank 0, cp_rank 0)``.  Dedicated sub-communicators are used rather
        than the global one, which carries regular executor traffic.

        Attention DP suppresses the **TP** hop only, matching the scheduler's
        own propagation (``py_executor.py:2470-2477``), which likewise gates its
        ``tp_broadcast`` on ``not enable_attention_dp`` while running its
        ``cp_broadcast`` unconditionally.  Under ADP the TP dimension *is* the
        DP dimension (``mapping.py``: ``dp_size = tp_size if
        enable_attention_dp else 1``), so those ranks own independent request
        streams and independent KV caches and legitimately need different pool
        ratios at different times.

        That independence covers the *ratios*, but not the *timing*: the ranks
        must still enter the rebalance together, so under ADP the TP hop
        becomes an OR-reduction instead of being skipped.  The reason is that
        the rebalance path is itself collective under ADP.
        ``_consume_previous_batch_for_rebalance`` calls
        ``_flush_pending_transfer_responses``, which -- as its own docstring
        requires -- enters ``_enqueue_responses`` on every DP rank even with an
        empty response list, and that performs a ``tp_gather``.  A rank
        rebalancing alone therefore joins a collective its peers are not in, and
        pairs up against whatever they happen to be running (in a live 4-rank
        Qwen3-Next run: the ``tp_allgather`` of batch sizes in ``_can_queue``,
        which returned ints where responses were expected and crashed the
        executor loop).

        ``any()`` rather than rank 0's reading is what keeps the starvation
        argument intact: a rank that needs to rebalance still gets one instead
        of waiting for rank 0 to want the same thing.

        The cost to a rank that did *not* need one is not zero.  It runs the
        whole hook: the stream sync, ``_consume_previous_batch_for_rebalance``
        (which in the overlap loop collapses that iteration's overlap), then
        suspend-all / ``adjust()`` / resume-all.  Measured end to end on
        Qwen3-Next-80B (tp4 = ep4, ADP, 2 pool groups, 17 active requests) with
        one rank needing the rebalance and three pulled in by it:

            rank that needed it   21.1 ms  = 0.4 drain + 7.3 sync/agree + 13.5 rebalance
            ranks pulled in        8.1 ms  = 0.3 drain + 7.3 sync/agree +  0.5 rebalance

        So an uninvolved rank pays ~8 ms, not the 0.04 ms its no-op ``adjust()``
        suggests, and the dominant term is the pre-existing wait for the
        current stream below (``synchronize_stream``) rather than anything this
        agreement adds -- a check that decides *not* to rebalance, which skips
        that wait, costs 0.1-1.5 ms.

        Note the cooldown couples too: ``adjust()`` stamps
        ``_last_adjustment_time`` unconditionally, so a rank dragged into a peer's
        rebalance has its own 120s clock reset by it.  That keeps the group's
        cadence aligned rather than letting N ranks each rebalance on their own
        schedule, at the price of deferring a need that arises immediately
        afterwards by up to one cooldown.

        The extra collective costs one allgather per check, and the check is
        already throttled to one iteration in
        ``KV_POOL_REBALANCE_CHECK_INTERVAL``, against the batch-size gather that
        ``_can_queue`` runs every iteration under ADP anyway.  It does add a
        lockstep requirement that ADP did not have before: every TP rank must
        reach this on the same iteration, so the ``_can_pause_for_rebalance``
        gates above must stay rank-uniform under ADP as well as under plain TP.

        CP is orthogonal to that and must **not** be skipped.  Within a single
        DP replica the CP ranks still split the same request along the sequence
        dimension, so they must admit it together for exactly the reason given
        above for pure CP.  Nothing in ``Mapping`` or ``LlmArgs`` rejects
        ``enable_attention_dp`` with ``cp_size > 1``, so skipping the CP hop
        under ADP would reintroduce this PR's divergence inside every replica.
        The net effect is that each DP replica decides on its own ``cp_rank``-0
        reading, and its CP ranks follow it.

        Pipeline parallelism needs agreement too, for a different reason.  PP
        ranks do *not* schedule independently -- the first PP rank schedules and
        propagates the result (``_pp_schedule_and_propagate``) -- so the
        divergent-``_schedule()`` argument above does not apply.  What does
        apply is the drain: rebalancing under PP requires every rank to stop
        feeding the microbatch ring **on the same iteration**
        (``_start_pp_rebalance_drain``).  A rank that drained alone while its
        peers kept queueing microbatches would desynchronize the per-iteration
        send/recv chain -- the sample-state relay and
        ``ring_broadcast_executed_batch_num`` -- and hang the pipeline.  Each PP
        rank also holds a *different* slice of layers, hence its own pools, its
        own ``need_adjustment`` reading and its own cooldown clock, so left
        alone they would not agree by construction.

        Unlike the TP hop, the PP hop must **not** be suppressed under attention
        DP.  ADP replicates along the TP dimension, so a replica's pipeline
        stages all serve that replica's own request stream and must drain
        together; ``pp_group`` for a given ``tp_rank`` holds exactly those
        stages, so broadcasting over it propagates the replica's first-stage
        decision to its own stages and nothing wider.

        Chaining CP, then TP, then PP leaves every rank holding global rank 0's
        value (or, under ADP, its own replica's first-stage value).
        """
        need = self.kv_cache_manager.impl.need_adjustment
        if self.dist.cp_size > 1:
            need = self.dist.cp_broadcast(need, root=0)
        if self.dist.tp_size > 1:
            if self.enable_attention_dp:
                need = any(self.dist.tp_allgather(need))
            else:
                need = self.dist.tp_broadcast(need, root=0)
        if self.dist.pp_size > 1:
            need = self.dist.pp_broadcast(need, root=0)
        return need

    def _consume_previous_batch_for_rebalance(self) -> None:
        """Drain in-flight batch work before KV pool rebalance.

        In overlap mode, ADP ranks must participate in the transfer-response,
        batch-response, and KV-event collectives even without a local batch.
        Other modes remain a no-op when there is no previous batch.
        """
        previous_batch = self.previous_batch
        if previous_batch is None and (not self.enable_attention_dp
                                       or self.disable_overlap_scheduler):
            return
        if previous_batch is not None:
            self._commit_overlap_samples(previous_batch)
            self._send_kv_async(
                previous_batch.scheduled_requests.all_requests())
        self._flush_pending_transfer_responses()
        if previous_batch is not None:
            self._process_previous_batch()
        else:
            self._enqueue_responses([])
        if self.enable_kv_cache_events:
            self._add_kv_cache_events()
        if previous_batch is not None:
            self.perf_manager.compute_batch_gpu_times(
                previous_batch.scheduled_requests.all_requests())
            self._release_overlap_request_id_holds(
                previous_batch.scheduled_requests)
            self.previous_batch = None
            self._report_unprocessed_context(None)

    def _maybe_rebalance_kv_pools(self) -> None:
        """Rebalance KV pool ratios when the V2 auto-tuner asks for it.

        Fast path: ``need_adjustment`` checks the sample counter and the
        120s cooldown before doing any real work.  On the slow path we
        drain pending GPU work, consume any in-flight ``previous_batch``
        (overlap loop only), suspend every active request, call
        ``adjust()``, and resume.  Resume failures stay suspended; the
        scheduler reactivates them through prepare_context /
        try_allocate_generation on the next iteration, the same path it
        uses today after eviction.

        This is the inline path used by ``_executor_loop`` and
        ``_executor_loop_overlap``, where consuming ``previous_batch`` is
        enough to reach quiescence.  ``_executor_loop_pp`` cannot rebalance
        inline and instead drains its microbatch ring first, then calls
        ``_rebalance_kv_pools_now`` directly.
        """
        if not self._agreed_need_adjustment():
            return

        synchronize_stream(torch.cuda.current_stream(), "result")
        self._consume_previous_batch_for_rebalance()
        self._rebalance_kv_pools_now()

    def _rebalance_kv_pools_now(self) -> None:
        """Suspend every active request, ``adjust()``, resume.

        The caller guarantees quiescence -- no forward may be in flight and
        no _KVCache may be mid-update -- because ``adjust()`` moves pages
        underneath whatever holds them.
        """
        mgr = self.kv_cache_manager
        if self._defer_generation_only_release:
            # adjust() moves pages; a deferred close must not hold any.
            mgr.flush_deferred_closes()

        paused: List[LlmRequest] = []
        for req in self.active_requests:
            if mgr.is_request_active(req.py_request_id):
                mgr.suspend_request(req)
                paused.append(req)
        paused_dummies = self._suspend_padding_dummies_for_rebalance(mgr)

        try:
            mgr.impl.adjust()
        except OutOfPagesError as e:
            logger.warning(f"KV pool adjust() failed: {e!r}")

        remote_tail_adp = getattr(self, "_enable_remote_tail_adp", False)
        if remote_tail_adp:
            # Preserve the one execution-only row before real requests reclaim
            # the resized pools. It is required even when a rank is at capacity.
            self._resume_padding_dummies_after_rebalance(mgr, paused_dummies)
            dummy = self.model_engine.cuda_graph_runner.padding_dummy_requests.get(
                0)
            reserved = dummy is not None and mgr.is_request_active(
                dummy.py_request_id)
            if not all(self.dist.tp_allgather(reserved)):
                raise RuntimeError(
                    "KV pool rebalance could not preserve the reserved "
                    "conditional attention-DP execution row on every rank")
        for req in paused:
            mgr.resume_request(req)
        if not remote_tail_adp:
            self._resume_padding_dummies_after_rebalance(mgr, paused_dummies)

        # Rebalancing can change the number of primary blocks.
        self._kv_cache_capacity = self._read_kv_cache_capacity()

    def _start_pp_rebalance_drain(self) -> None:
        """Begin emptying the microbatch ring ahead of a PP rebalance.

        ``adjust()`` needs every _KVCache quiescent, but ``_executor_loop_pp``
        keeps up to ``num_micro_batches`` batches in flight across the pipeline
        at once.  Those cannot be consumed on the spot the way the overlap
        loop's single ``previous_batch`` can: a microbatch is completed by the
        sample-state relay travelling around the PP ring, which only advances
        as iterations run.

        So instead of draining inline we stop *feeding* the ring and let the
        loop drain it: while a drain is pending, ``_executor_loop_pp`` forces
        ``can_queue`` to False, which is the loop's existing "skip this
        microbatch slot" path -- the same one an empty batch takes on an idle
        server (``_can_queue`` is just ``batch_size > 0``).  Each iteration
        retires one slot and queues nothing new, so ``num_micro_batches``
        iterations empty the ring.

        The countdown is a rank-independent constant and every rank starts it
        on the same iteration (``_agreed_need_adjustment`` broadcasts over the
        PP group), so all ranks stop feeding, reach quiescence, and rebalance
        together.  That is what keeps the per-iteration send/recv chain in
        lockstep through the drain.
        """
        self._pp_rebalance_drain_iters = self.num_micro_batches

    def _pp_ring_is_quiescent(self) -> bool:
        """True when no microbatch is in flight anywhere in the ring.

        Both halves matter: ``micro_batches`` covers batches this rank has
        queued but not yet retired, and ``unhandled_batch_counter`` covers
        sample states that have been handed to the relay but whose results
        have not been applied to the requests yet.
        """
        return (self._pp_rebalance_drain_iters is not None
                and self.unhandled_batch_counter == 0
                and all(mb is None for mb in self.micro_batches))

    def _maybe_finish_pp_rebalance(self) -> None:
        """Run the pending PP rebalance once the ring has drained.

        Called at the end of every ``_executor_loop_pp`` iteration.  Counts
        down the drain and, when it expires, rebalances.  Both the countdown
        and the quiescence test are pure functions of state that the loop keeps
        symmetric across ranks, so every rank takes the same branch on the same
        iteration.

        If the ring is somehow still busy when the countdown expires the
        rebalance is skipped rather than forced: adjusting underneath a live
        _KVCache would corrupt it, and skipping costs only a delay -- the
        auto-tuner still wants the adjustment and will ask again on the next
        check interval.
        """
        if self._pp_rebalance_drain_iters is None:
            return
        self._pp_rebalance_drain_iters -= 1
        if self._pp_rebalance_drain_iters > 0:
            return

        if not self._pp_ring_is_quiescent():
            logger.warning(
                "KV pool rebalance skipped: the PP microbatch ring was still "
                f"busy after {self.num_micro_batches} drain iterations "
                f"(unhandled_batch_counter={self.unhandled_batch_counter}, "
                f"in-flight slots="
                f"{sum(mb is not None for mb in self.micro_batches)}).")
            self._pp_rebalance_drain_iters = None
            return

        synchronize_stream(torch.cuda.current_stream(), "result")
        if self.pp_multi_stream_sample:
            # Sampling for the last microbatch runs on its own stream; its
            # writes must land before pages move underneath them.
            synchronize_stream(self.sample_stream, "result")
        self._rebalance_kv_pools_now()
        self._pp_rebalance_drain_iters = None

    def _suspend_padding_dummies_for_rebalance(
            self, mgr: KVCacheManagerV2) -> List[Tuple[int, int, LlmRequest]]:
        """Suspend the CUDA-graph padding dummies before ``adjust()``.

        ``CUDAGraphRunner`` retains one padding dummy per captured draft
        length, whose KV cache stays ACTIVE across iterations but never
        appears in ``active_requests`` -- so the suspend loop above never
        reaches them and ``adjust()`` fails its all-caches-suspended
        precondition, terminating the executor event loop.

        Suspending is what the precondition actually asks for: it tears
        down the cache's base-page-index buffers and releases its page
        locks, which is exactly what makes the pages safe to migrate.  The
        dummies are deliberately *not* freed -- they are pre-allocated at
        warmup because re-allocating one from a loaded KV cache can fail
        and silently drop padded batches to eager mode for the rest of the
        process lifetime.

        Returns ``(draft_len, variant, dummy)`` triples. Variant zero is the
        low-row dummy and variant one is the high-row dummy.
        """
        runner = getattr(self.model_engine, "cuda_graph_runner", None)
        if runner is None:
            return []
        suspended: List[Tuple[int, int, LlmRequest]] = []
        caches = (
            getattr(runner, "padding_dummy_requests", {}),
            getattr(runner, "secondary_padding_dummy_requests", {}),
        )
        for variant, cache in enumerate(caches):
            for draft_len, dummy in cache.items():
                if mgr.is_request_active(dummy.py_request_id):
                    mgr.suspend_request(dummy)
                    suspended.append((draft_len, variant, dummy))
        return suspended

    def _resume_padding_dummies_after_rebalance(
            self, mgr: KVCacheManagerV2,
            suspended: List[Tuple[int, int, LlmRequest]]) -> None:
        """Resume the padding dummies suspended for ``adjust()``.

        A real request that fails to resume is left suspended for the
        scheduler to reactivate, but nothing reschedules a padding dummy,
        and ``_get_or_create_padding_dummy`` returns a cached dummy without
        checking that its cache is live.  A dummy left suspended would
        therefore be padded into a batch with a torn-down block table, so
        one that cannot be resumed is released and dropped from the runner
        instead, falling back to lazy re-creation on a later padded step.

        The release goes through ``CUDAGraphRunner.release_padding_dummy`` so
        that every manager the dummy was registered with is covered, not just
        the main KV cache manager.
        """
        runner = getattr(self.model_engine, "cuda_graph_runner", None)
        if runner is None:
            return
        failed_draft_lens = set()
        for draft_len, variant, dummy in suspended:
            if mgr.resume_request(dummy):
                continue
            if getattr(self, "_enable_remote_tail_adp",
                       False) and draft_len == 0:
                # The caller agrees reservation failure across ranks before
                # raising; a local throw here would strand peers in collectives.
                continue
            logger.warning(
                "Could not resume the CUDA graph padding dummy request "
                f"(draft_len={draft_len}, variant={variant}) after a KV pool "
                "rebalance; "
                "releasing it and falling back to lazy re-creation.")
            failed_draft_lens.add(draft_len)
        # Resume both siblings before releasing a low/high pair. Releasing
        # inline could free a resumed sibling and later try to resume it.
        for draft_len in sorted(failed_draft_lens):
            runner.release_padding_dummy(self.resource_manager, draft_len)

    @contextmanager
    def control_action(
            self,
            *,
            drain: bool = True,
            control_id: Optional[str] = None,
            checkpoint_owner: Optional["NativeCheckpoint"] = None,
            timeout: Optional[float] = None) -> Iterator["PyExecutor"]:
        """Run an action at a scheduler step boundary.

        drain=True  (default): block until ``active_requests`` and
                               ``waiting_queue`` are empty before yielding.
        drain=False: yield at the next step boundary without draining.
                     In-flight requests keep their KV caches across the
                     action; same-batch requests fetched after the sentinel
                     are parked until the ``with`` block exits.

        Args:
            drain: Whether all requests must retire before the action starts.
            control_id: Identity used to reject a late, cancelled sentinel.
            checkpoint_owner: Native checkpoint authority, if it owns the gate.
            timeout: Optional total budget for control ownership and scheduler drain.

        Yields:
            The protected executor. The admission gate is not released on exit.

        Raises:
            RuntimeError: If checkpoint ownership excludes this caller.
            TimeoutError: If ownership or scheduler acknowledgement exceeds the budget.
            ValueError: If a timed control has no identity for late cancellation.
        """

        # Never run while a forward hot reload is in flight or a PD transaction
        # is held. BaseWorker sleep/wakeup reach here holding
        # _sleep_wakeup_lock, which hot reload also takes, so the state cannot
        # change between this check and the action.
        reload_control = getattr(self, "_forward_hot_reload", None)
        if (reload_control is not None
                and reload_control.status()["state"] != "READY"):
            raise RuntimeError("Forward hot reload is held or unavailable; "
                               "control action rejected")
        if timeout is not None and control_id is None:
            raise ValueError("Timed scheduler control requires a control ID.")
        owner = checkpoint_owner is not None and checkpoint_owner is self.checkpoint
        if self.executor_request_queue.checkpoint_admission_closed(
        ) and not owner:
            raise RuntimeError(
                "Checkpoint owns the scheduler control boundary.")
        deadline = None if timeout is None else time.monotonic() + timeout
        if not self._control_action_lock.acquire(
                timeout=-1 if timeout is None else timeout):
            raise TimeoutError(
                "Timed out waiting for scheduler control ownership.")
        try:
            if self.executor_request_queue.checkpoint_admission_closed(
            ) and not owner:
                raise RuntimeError(
                    "Checkpoint owns the scheduler control boundary.")
            if self.dist.rank == 0:
                self.executor_request_queue.enqueue_control_request(
                    drain=drain,
                    control_id=control_id,
                    checkpoint_session=self.checkpoint.session_id
                    if owner else None)
            remaining = None if deadline is None else max(
                0, deadline - time.monotonic())
            if not self.control_request_barrier.wait(timeout=remaining):
                if control_id is not None:
                    self._record_sleep_wakeup_abort(
                        control_id,
                        "Scheduler drain timed out.",
                        release_active=True)
                if owner:
                    self.executor_request_queue.fail_checkpoint()
                else:
                    self.executor_request_queue.fail_sleep_wakeup_transition()
                raise TimeoutError(
                    "Timed out draining the scheduler for control.")
            try:
                yield self
            finally:
                self.control_request_barrier.clear()
                self.control_action_done.set()
        finally:
            self._control_action_lock.release()

    def _synchronize_forward_hot_reload(self):
        """Wait for input copies and every device stream before graph/state changes."""
        self._wait_for_model_engine_input_copy()
        torch.cuda.synchronize()

    def _wait_for_model_engine_input_copy(self):
        self.model_engine.wait_for_input_copy()

    @contextmanager
    def _postlaunch_admission_scope(self):
        """Allow post-launch admission while the overlap loop runs."""
        self._postlaunch_in_loop = self._postlaunch_build or self._postlaunch_genprep
        try:
            yield
        finally:
            self._postlaunch_in_loop = False

    @contextmanager
    def _overlap_loop_stream_scope(self):
        """Run the overlap loop with the execution stream current, when the model opted in.

        _forward_step makes the execution stream wait for the current stream
        before every forward and the current stream wait for the execution
        stream after it. On the thread's default stream, which in steady decode
        carries only these waits and timing events, step N+1's inputs wait for
        decode graph N through two cross-stream event hops. With the execution
        stream current the loop's stream work is queued in the same order on one
        stream and _forward_step skips both waits.

        Not taken with a two-model drafter, a guided decoder, a KV connector,
        an encoder-decoder model or multimodal encoder item scheduling, whose
        side streams synchronize with the current stream. The loop may then
        still leave the legacy default stream; see _private_loop_stream_scope.
        """
        if not (self._execution_stream_loop_armed and self.drafter is None and
                self.draft_model_engine is None and self.guided_decoder is None
                and self.kv_connector_manager is None
                and not self.is_encoder_decoder
                and not self._mm_encoder_item_scheduling_enabled):
            with self._private_loop_stream_scope():
                yield
            return
        with torch.cuda.stream(self.execution_stream):
            self._loop_on_execution_stream = True
            try:
                yield
            finally:
                self._loop_on_execution_stream = False

    def _hold_overlap_request_ids(self, batch: ScheduledRequests) -> None:
        """Retain IDs until the batch's post-forward resource update finishes."""
        holds = self._overlap_request_id_holds
        for request in batch.all_requests():
            if not getattr(request, "is_dummy", False):
                request_key = id(request)
                holds[request_key] = holds.get(request_key, 0) + 1

    def _release_overlap_request_id_holds(self,
                                          batch: ScheduledRequests) -> None:
        """Announce a completed request once no overlapping batch still uses it."""
        holds = self._overlap_request_id_holds
        if not holds:
            return
        parked = self._overlap_deferred_request_id_releases
        for request in batch.all_requests():
            request_key = id(request)
            if request_key not in holds:
                continue
            if holds[request_key] > 1:
                holds[request_key] -= 1
            else:
                del holds[request_key]
                retired_request = parked.pop(request_key, None)
                if retired_request is not None:
                    self._retire_request_id_if_unowned(retired_request)

    @contextmanager
    def _private_loop_stream_scope(self) -> Iterator[None]:
        """Run the executor loop on a private stream instead of the legacy default stream.

        Taken only when the KV connector declares ``wants_private_loop_stream``.
        Every other thread's per-thread default stream is ordered behind the
        legacy default stream, so a transfer engine that host-waits on its own
        per-thread stream would otherwise wait for the forward in flight. The
        private stream carries the same work and waits in the same order.
        """
        # Read with a default: stand-in managers predate the declaration.
        if getattr(self.kv_connector_manager, "wants_private_loop_stream",
                   False) is not True:
            yield
            return
        outer = torch.cuda.current_stream()
        loop_stream = torch.cuda.Stream()
        loop_stream.wait_stream(outer)
        try:
            with torch.cuda.stream(loop_stream):
                yield
        finally:
            outer.wait_stream(loop_stream)

    def _executor_loop_overlap(self) -> None:
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        if self._executor_events is not None:
            self._executor_events.before_overlap_loop()
        # A finished generation-only request's KV cache close (a host-side page
        # release) runs after the next forward is queued instead of before the
        # next batch's preparation.
        defer_kv_close = self._defer_generation_only_release
        io_gate = self._r0_io_gate
        if defer_kv_close:
            self.kv_cache_manager.enable_deferred_close(True)
        # The events' optional per-iteration call (ExecutorEvents).
        on_iteration = (getattr(self._executor_events, "on_iteration", None)
                        if self._executor_events is not None else None)
        multistep = self._multistep
        with self._overlap_loop_stream_scope(), self._profiler() as profile_step, \
                self.hang_detector, self._postlaunch_admission_scope():
            iter_start_time = time.time()
            iter_stats = None
            previous_tensors_device = None
            forward_scope = None
            can_forward = not self.is_benchmark_disagg
            while True:
                self.hang_detector.checkpoint()
                profile_step()
                self._stage_begin()
                if on_iteration is not None:
                    on_iteration(self.iter_counter)
                if self.enable_iter_perf_stats:
                    iter_start_time = time.time()
                self._start_response_staging_iteration()

                if self._resource_governor_enabled:
                    self._sync_and_process_resource_governor_queue()

                if self._is_kv_manager_v2 and self._can_pause_for_rebalance():
                    self._maybe_rebalance_kv_pools()

                loop_head = None
                flush_transfer_errors = False
                if self._packed_sync_enabled:
                    loop_head = self._adp_loop_head_exchange()
                else:
                    flush_transfer_errors = self.disagg.handle_errors_synced()

                # Need to wait for the copy of previous iteration before
                # modifying any host memory copied to GPU. Scheduler V2
                # modifies the host page table, so wait before scheduling.
                # This wait is also needed for legacy scheduler, but it can
                # be pushed later, e.g. before DecoderInputPreparer.prepare_inputs().
                self._wait_for_model_engine_input_copy()
                if loop_head is not None:
                    # The voted error actions may free KV pages and rewrite
                    # host page-index entries, so apply them only after the
                    # previous pass's input copy has completed.
                    flush_transfer_errors = self._adp_apply_loop_head_actions(
                        loop_head)
                if flush_transfer_errors and (not self.gather_all_responses
                                              or self.dist.tp_size
                                              == self.dist.world_size):
                    # Termination may modify copied page tables. Flush after
                    # the copy settles, but before an idle fetch can block.
                    # Keep wider-world gathers at their existing aligned flush.
                    self._flush_pending_transfer_responses()
                # A receive waits for its pages' admission work, which queues
                # behind the step in flight; it is posted after _update_requests.
                # Preparing a receive reports it to a KV connector, which must
                # see it after that work, so a connector keeps the wait.
                scheduled_batch, iter_stats = self._prepare_and_schedule_batch(
                    defer_gen_receives=self.previous_batch is not None
                    and self.kv_connector_manager is None)
                self._stage_mark('schedule')

                if scheduled_batch is None:
                    if self.previous_batch is not None:
                        self._release_overlap_request_id_holds(
                            self.previous_batch.scheduled_requests)
                    self._flush_pending_transfer_responses()
                    self._event_loop_completed = True
                    break

                can_forward, should_retry = self._check_benchmark_disagg_gate(
                    scheduled_batch, can_forward)
                if should_retry:
                    self._release_unused_connector_reservations()
                    if self._is_kv_manager_v2:
                        self._revert_unexecuted_alloc(scheduled_batch)
                        self._terminate_recompute_paused_requests(
                            scheduled_batch)
                        self._pause_recompute_paused_requests(scheduled_batch)
                    self._finalize_adp_dummy_allocation(False)
                    self._run_postlaunch_admission()
                    self._flush_pending_transfer_responses()
                    if defer_kv_close:
                        # The flush after the forward is skipped this round.
                        self.kv_cache_manager.flush_deferred_closes()
                    continue

                if self._mm_encoder_item_scheduling_enabled:
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                else:
                    for request in scheduled_batch.paused_requests:
                        self._free_request_resources(request,
                                                     for_recompute=True)

                gpu_forward_events_from_perf_pool = False
                multistep_reservation = 0
                multistep_samples = []
                # Per-iteration scope labels for torch.profiler. The
                # overlap loop runs ``_update_requests`` for the previous
                # batch between the forward and the sampling region, so the
                # two cannot share one enclosing scope. Only the forward
                # scope carries the bare ``step[...]`` label that marks an
                # iteration boundary; the sampling scope gets a ``sample``
                # phase suffix so trace consumers counting ``step[...]``
                # annotations still see exactly one per iteration. Both
                # are elided when no profile window is active -- see
                # ``_step_scope``.

                can_queue, can_queue_this_rank = self._can_queue(
                    scheduled_batch)
                if multistep is not None:
                    if can_queue:
                        self._handle_dynamic_draft_len(scheduled_batch)
                    can_queue, multistep_reservation = multistep.admit(
                        self, scheduled_batch, can_queue)
                    # Under pure TP, all ranks must also harvest together when
                    # a peer could not schedule the next ordinary step.
                    can_queue_this_rank = can_queue
                self._release_unused_connector_reservations(
                    scheduled_batch if can_queue else None)

                retired_prev = False
                if can_queue:
                    retired_prev = self._maybe_retire_ready_context_batch(
                        scheduled_batch)
                    if retired_prev:
                        can_queue, can_queue_this_rank = self._can_queue(
                            scheduled_batch)

                if can_queue:
                    self._prepare_disagg_gen_transmission_complete(
                        scheduled_batch)

                    if multistep is None or retired_prev:
                        self._handle_dynamic_draft_len(scheduled_batch)

                    # The generation requests that do not have batch_idx
                    # need to be in front of the batch due to the assumptions
                    # made in model_engine.py::_forward_step. This is only important
                    # for disaggregated serving. For non-disaggregated serving,
                    # the generation requests always have batch_idx.
                    # Sort before preparing resources, so the resource managers see
                    # the requests in the order the forward runs them.
                    scheduled_batch.generation_requests = _without_batch_idx_first(
                        scheduled_batch.generation_requests)

                    self._maybe_record_hang_diagnostic_phase(
                        "preparing_resources", scheduled_batch)
                    self.resource_manager.prepare_resources(scheduled_batch)

                if self._kv_connector_moves_kv:
                    self.kv_connector_manager.handle_metadata()

                if can_queue:
                    # Reuse the connector vote after preparation, preserving
                    # local readiness for processing the previous batch.
                    can_queue, can_queue_this_rank = self._kv_connector_start_batch(
                        scheduled_batch)
                elif self._kv_connector_moves_kv:
                    can_queue, can_queue_this_rank = self._can_queue(
                        scheduled_batch)

                if not can_queue:
                    self._revert_unexecuted_alloc(scheduled_batch)
                self._finalize_adp_dummy_allocation(can_queue)

                if not can_queue and scheduled_batch.encoder_requests:
                    self._run_encoder_step(scheduled_batch.encoder_requests)

                # If the batch is not empty on this rank, but empty on other ranks,
                # we need to delay the update of the previous batch's sample state,
                # and let the later iteration to update it.
                should_process_previous_batch = can_queue or not can_queue_this_rank
                batch_outputs = None
                scheduled_batch_stats = None
                gpu_forward_start = gpu_forward_end = gpu_sample_end = None
                fwd_timing = None
                finished_first = False
                if (self._overlap_ctx_finish_first
                        and self._can_finish_context_first(
                            scheduled_batch, can_queue)):
                    finished_first = self._finish_context_first(scheduled_batch)
                    if not finished_first:
                        can_queue = can_queue_this_rank = False
                        should_process_previous_batch = False
                if can_queue:
                    if io_gate is not None and self.previous_batch is not None:
                        io_gate.defer()
                    if self.kv_cache_transceiver:
                        # Return the first token to the client. This
                        # iteration's transfer flush delivers it before any
                        # later token of these requests.
                        self._handle_first_token_response(
                            scheduled_batch, ride_transfer_flush=True)

                    # init_disagg_gen_requests must be before engine forward, where the prev_seq_slot is updated.
                    if self.guided_decoder is not None and self.kv_cache_transceiver:
                        self.guided_decoder.add_batch(scheduled_batch)
                        self.guided_decoder.init_disagg_gen_requests()

                    previous_tensors_device = self.previous_batch and self.previous_batch.sample_state and self.previous_batch.sample_state.device

                    scheduled_batch_stats = (
                        self._collect_scheduled_batch_stats(scheduled_batch)
                        if iter_stats is not None else None)

                    # GPU timing for perf metrics
                    gpu_forward_start, gpu_forward_end, gpu_sample_end = self.perf_manager.create_timing_events(
                    )
                    if iter_stats is not None and gpu_forward_start is None:
                        gpu_forward_start, gpu_forward_end = self.perf_manager.borrow_forward_timing_events(
                        )
                        gpu_forward_events_from_perf_pool = True
                    if scheduled_batch.encoder_requests:
                        self._submit_encoder_step(
                            scheduled_batch.encoder_requests)

                    with self.perf_manager.record_perf_events(
                            gpu_forward_start, gpu_forward_end) as fwd_timing:
                        self._stage_mark('pre_forward')
                        with self._step_scope(scheduled_batch) as forward_scope:
                            batch_outputs = self._forward_step(
                                scheduled_batch, previous_tensors_device)

                    self._stage_mark('forward')
                    if self._overlap_ctx_finish_first and self.dist.world_size > 1:
                        self._context_step_votes(batch_outputs is not None)
                    if batch_outputs is None:
                        # _forward_step hit an exception; _handle_errors
                        # already failed the affected requests (the previous
                        # batch's included) and enqueued their error responses.
                        # Drop the previous batch rather than updating
                        # terminated requests; that skips _process_iter_stats,
                        # which normally returns the borrowed timing events to
                        # the pool, so release them here.
                        can_queue = False
                        can_queue_this_rank = False
                        should_process_previous_batch = False
                        prev = self.previous_batch
                        if multistep_reservation:
                            MultistepDecode.release(
                                self, scheduled_batch.generation_requests[0],
                                multistep_reservation)
                            multistep_reservation = 0
                        if prev is not None and prev.gpu_forward_events_from_perf_pool:
                            self.perf_manager.release_forward_timing_events(
                                prev.gpu_forward_start_event,
                                prev.gpu_forward_end_event)
                        if prev is not None:
                            self._release_overlap_request_id_holds(
                                prev.scheduled_requests)
                        self.previous_batch = None
                        self.has_previous_draft_tokens = False
                        target_inputs = None
                        previous_tensors_device = None
                        if gpu_forward_events_from_perf_pool:
                            self.perf_manager.release_forward_timing_events(
                                gpu_forward_start, gpu_forward_end)
                            gpu_forward_events_from_perf_pool = False
                    else:
                        self._hold_overlap_request_ids(scheduled_batch)
                        self._maybe_prefetch_next_iter_mm_encoders(
                            scheduled_batch)

                if defer_kv_close:
                    # Closes left by the previous iteration's terminations.
                    self.kv_cache_manager.flush_deferred_closes()

                if io_gate is not None:
                    io_gate.resume()
                # Staged responses go out now, so the response threads work
                # while this thread waits on the sampler event below.
                self._flush_staged_responses()

                # Rank-local admission work, after the forward is launched (or
                # skipped fleet-wide) and before the wait for the previous
                # step's sample; see _init_postlaunch_admit.
                self._run_postlaunch_admission()

                if self.previous_batch is not None and should_process_previous_batch:
                    self._intake_window_started = time.monotonic()
                    self._intake_window.set()
                    try:
                        self._commit_overlap_samples(self.previous_batch)
                    finally:
                        if not self.is_shutdown:
                            self._intake_window.clear()
                    # Turning off speculative decoding when Acceptance Rate is low.
                    # In overlap scheduler path, it will do an extra iter with spec decode on.
                    if self.speculation_gate is not None:
                        self._update_batch_acceptance_rate(
                            self.previous_batch.scheduled_requests,
                            self.previous_batch.sample_state,
                            iteration_id=self.iter_counter)

                    self._stage_mark('update_requests')
                    self._send_kv_async(
                        self.previous_batch.scheduled_requests.all_requests())

                # Receives whose admission work is still running are posted by
                # the next scheduling pass instead of waited for here.
                self.disagg.start_deferred_gen_receives(wait_all=False)

                if self.enable_early_first_token_response and not finished_first:
                    if self.previous_batch is not None and should_process_previous_batch:
                        # Early first-token emission. Must run after
                        # `_update_requests` (so `py_decoding_iter` is current)
                        # and `_send_kv_async` (so disagg ctx state has advanced).
                        # The failed guided and non-finite logits requests get
                        # their error from _process_previous_batch instead of
                        # a first token.
                        self._stage_mark('send_kv')
                        self._emit_first_token_responses(
                            self.previous_batch.scheduled_requests,
                            skip_request_ids=self._failed_request_ids(
                                self.previous_batch))
                    else:
                        # Pair the attention-DP gather invoked by
                        # `_emit_first_token_responses` on the active branch.
                        self._enqueue_responses([])
                        self._flush_staged_responses()

                # Flush outside the conditional so that all DP ranks
                # participate in the tp_gather collective even when
                # should_process_previous_batch differs between ranks. Under
                # attention DP the buffers ride on this pass's response gather
                # below (_handle_responses or the empty gather).
                self._stage_mark('first_tok_enqueue')
                self._flush_pending_transfer_responses(merge=True)

                if self._is_kv_manager_v2:
                    self._pause_recompute_paused_requests(scheduled_batch)
                else:
                    self._pause_requests(scheduled_batch.paused_requests)

                sample_state = None
                sample_timing = None
                if batch_outputs is not None:
                    if io_gate is not None:
                        io_gate.defer()
                    guided_decoder_failed_requests = None
                    # The one-model speculative sampler only moves the forward's
                    # outputs into its stores, and the next forward reads those
                    # on the execution stream. Sampling on that stream too keeps
                    # the chain between two forwards on one stream (None: the
                    # current stream).
                    sample_stream = (self.execution_stream if isinstance(
                        self.sampler, SpecSampler) else None)
                    with CudaStreamScope(
                            sample_stream
                    ), self.perf_manager.record_perf_events(
                            None, gpu_sample_end) as sample_timing:
                        # Forward can consume the batch's replay rows. Keep its original label.
                        sample_scope = (nullcontext() if forward_scope is None
                                        else torch.profiler.record_function(
                                            f"{forward_scope.name} sample"))
                        with sample_scope:
                            if self.guided_decoder is not None:
                                # add_batch must be called again to have updated new tokens.
                                self.guided_decoder.add_batch(scheduled_batch)
                                guided_decoder_failed_requests = self.guided_decoder.execute(
                                    batch_outputs['logits'])

                            self._stage_mark('update_prev')
                            sample_state = self._sample_async(
                                scheduled_batch, batch_outputs)
                            if multistep_reservation:
                                multistep_samples = MultistepDecode.launch(
                                    self,
                                    scheduled_batch.generation_requests[0],
                                    batch_outputs, sample_state,
                                    multistep_reservation)

                    assert sample_state is not None, "Sampling failed"
                    if io_gate is not None:
                        io_gate.resume()

                    # Handle guided decoder errors after _sample_async to avoid state conflicts.
                    # If called before, failed requests would be marked as GENERATION_COMPLETE,
                    # causing _sample_async to fail when accessing context_chunk_size property.
                    self._handle_guided_decoder_errors(
                        scheduled_batch, guided_decoder_failed_requests)
                    # _update_request_states() can terminate attention-DP
                    # dummy requests, which frees V2 KV pages and overwrites
                    # host page-index entries with BAD_PAGE_INDEX. Wait until
                    # the current input preparation has consumed those buffers.
                    self._wait_for_model_engine_input_copy()
                    self._update_request_states(scheduled_batch)

                    # Update context requests' KV cache so that sliding-window
                    # blocks freed by this chunk are visible to the next
                    # iteration's scheduler.
                    # Only applies to KV cache manager V2 + scheduler V2.
                    if (self._is_kv_manager_v2
                            and scheduled_batch.context_requests):
                        self._update_v2_context_resources(scheduled_batch)

                if self.previous_batch is not None and should_process_previous_batch:
                    self._commit_kv_cache_stats(
                        self.previous_batch.scheduled_requests)
                    # _process_previous_batch may terminate requests or resize
                    # generation KV caches, both of which can mutate V2 page
                    # indices used by the current batch's input preparation.
                    self._wait_for_model_engine_input_copy()
                    self._stage_mark('sample')
                    self._process_previous_batch(
                        scheduled_batch if can_queue else None)
                    self._stage_mark('process_prev')
                    self.perf_manager.compute_batch_gpu_times(
                        self.previous_batch.scheduled_requests.all_requests())
                    self._release_overlap_request_id_holds(
                        self.previous_batch.scheduled_requests)
                else:
                    self._enqueue_responses([])

                if defer_kv_close and not self.active_requests:
                    # Idle: no next forward to overlap with, so close now and
                    # let the KV cache events below publish it.
                    self.kv_cache_manager.flush_deferred_closes()

                # KV-cache event flushing performs an attention-DP allgather.
                # Keep it outside the rank-divergent previous-batch branch so
                # every rank enters the collective in the same order.
                if self.enable_kv_cache_events:
                    self._add_kv_cache_events()

                # Drain buffers from the (per-rank-divergent)
                # _process_previous_batch above; rank-symmetric companion to
                # the _enqueue_responses([]) call in the else branch. Under
                # enable_packed_sync the timeout buffer is reported and
                # drained by the next loop-head exchange instead.
                if not self._packed_sync_enabled:
                    self.disagg.handle_timeouts_synced()
                # A previous batch deferred on this rank records them instead,
                # in iteration order.
                if not can_queue and (self.previous_batch is None
                                      or should_process_previous_batch):
                    self._process_close_out_iter_stats(iter_stats,
                                                       iter_start_time)
                self._flush_iter_stats_synced()

                # Drop any enable_packed_sync stash this pass left behind
                # (unconsumed padding hint on a forward-less pass).
                self._adp_clear_packed_sync_state()

                # Call set_exclude_last_generation_logits after _process_previous_batch.
                # If set before, the response of a request may be incorrect, as it will
                # use the wrong indices for generation logits when streaming is enabled.
                if can_queue:
                    self._update_generation_requests_that_will_complete_next_iteration(
                        scheduled_batch.generation_requests)

                if sample_state is not None:
                    if self.perf_manager.enabled:
                        assert fwd_timing is not None and sample_timing is not None
                        self.perf_manager.save_timing_to_requests(
                            scheduled_batch.all_requests(), gpu_forward_start,
                            gpu_forward_end, gpu_sample_end,
                            fwd_timing.start_time, fwd_timing.end_time,
                            sample_timing.start_time, sample_timing.end_time)

                    multistep_prefix = ()
                    if multistep_samples:
                        multistep_prefix = (sample_state,
                                            *multistep_samples[:-1])
                        sample_state = multistep_samples[-1]
                    self.previous_batch = BatchState(
                        scheduled_requests=scheduled_batch,
                        sample_state=sample_state,
                        iter_start_time=iter_start_time,
                        iter_stats=self._take_pending_new_active_requests(
                            iter_stats),
                        iter_id=self.iter_counter,
                        scheduled_batch_stats=scheduled_batch_stats,
                        gpu_forward_start_event=gpu_forward_start,
                        gpu_forward_end_event=gpu_forward_end,
                        gpu_forward_events_from_perf_pool=
                        gpu_forward_events_from_perf_pool,
                        guided_batch_id=self._capturable_guided_batch_id(),
                        multistep_prefix=multistep_prefix)
                elif not can_queue_this_rank:
                    # If the batch is empty on this rank, we need to clear the previous batch.
                    self.previous_batch = None
                self._report_unprocessed_context(
                    self.previous_batch
                    if not can_queue and can_queue_this_rank else None)

                self.disagg.check_transfer_timeouts(
                    only_with_context_sends=True)

                if not self.enable_attention_dp:
                    self._kv_connector_terminate_requests()

                if defer_kv_close and not self.active_requests:
                    # Requests terminated since the flush above: do not hold
                    # their pages while the next fetch may block.
                    self.kv_cache_manager.flush_deferred_closes()

                if not can_queue:
                    if self.previous_batch is None:
                        self._maybe_emit_quiescent_stats(engine_idle=False)
                    self.disagg.pace_idle()

                self._stage_mark('tail')
                self._stage_end(can_queue)
                self.iter_counter += 1

    def _can_finish_context_first(self, current: ScheduledRequests,
                                  can_queue: bool) -> bool:
        """Every rank votes, including peers without a previous batch."""
        prev = self.previous_batch
        eligible = (can_queue and prev is not None and not prev.multistep_prefix
                    and self._fatal_error is None and not self.canceled_req_ids
                    and not self.is_warmup and self._context_only(current)
                    and self._context_only(prev.scheduled_requests))
        if eligible:
            previous_ids = {
                logical_request_id(r)
                for r in prev.scheduled_requests.context_requests
            }
            eligible = all(
                logical_request_id(r) not in previous_ids
                for r in current.context_requests)
        votes = self._context_votes(can_queue, prev is not None, eligible,
                                    self._fatal_error is not None)
        if len({(ready, pending, fatal)
                for ready, pending, _, fatal in votes}) != 1:
            raise RuntimeError(
                "Context ranks disagree on batch ownership or fatal state")
        return all(ok for _, _, ok, _ in votes)

    def _finish_context_first(self, current: ScheduledRequests) -> bool:
        """Publish the previous CTX batch while protecting the unlaunched one."""
        prev = self.previous_batch
        assert prev is not None
        requests = prev.scheduled_requests
        protected = {id(r) for r in current.context_requests}
        self._intake_window_started = time.monotonic()
        self._intake_window.set()
        try:
            ok = self._apply_context_sample(prev.sample_state)
        finally:
            if not self.is_shutdown:
                self._intake_window.clear()
        if ok:
            if self.speculation_gate is not None:
                self._update_batch_acceptance_rate(
                    requests, prev.sample_state, iteration_id=self.iter_counter)
            self._stage_mark('update_requests')
            self._send_kv_async(requests.all_requests())
            if self.enable_early_first_token_response:
                self._stage_mark('send_kv')
                self._emit_first_token_responses(
                    requests, skip_request_ids=self._failed_request_ids(prev))
            self._commit_kv_cache_stats(requests)
            self._flush_pending_transfer_responses(merge=True)
            self._process_previous_batch(scheduled_next=current,
                                         protected=protected)
            self.perf_manager.compute_batch_gpu_times(requests.all_requests())
        elif prev.gpu_forward_events_from_perf_pool:
            self.perf_manager.release_forward_timing_events(
                prev.gpu_forward_start_event, prev.gpu_forward_end_event)
        self._release_overlap_request_id_holds(requests)
        self.previous_batch = None
        self.has_previous_draft_tokens = False
        self._flush_staged_responses()

        # An error or group termination can invalidate a prepared request.
        alive = {id(r) for r in self.active_requests if not r.is_finished}
        intact = ok and protected <= alive
        votes = self._context_votes(intact, self._fatal_error is not None)
        if len({fatal for _, fatal in votes}) != 1:
            raise RuntimeError("Context ranks disagree on fatal state")
        if all(valid and not fatal for valid, fatal in votes):
            return True
        surviving = ScheduledRequests()
        for request in current.context_requests:
            if id(request) in alive:
                surviving.append_context_request(request)
        if surviving.context_requests:
            self._revert_unexecuted_alloc(surviving)
        return False

    def _commit_overlap_samples(self, batch: BatchState) -> None:
        if batch.multistep_prefix:
            MultistepDecode.harvest(self, batch)
        self._update_requests(batch.sample_state)

    def _update_v2_generation_resources(
            self, scheduled_requests: ScheduledRequests) -> None:
        if not self._is_kv_manager_v2:
            return
        attn_metadata = self.model_engine.attn_metadata
        kv_cache_dtype_byte_size = self.model_engine.kv_cache_dtype_byte_size
        self.kv_cache_manager.update_resources(scheduled_requests,
                                               attn_metadata,
                                               kv_cache_dtype_byte_size)

    def _process_previous_batch(
        self,
        current_batch: Optional[ScheduledRequests] = None,
        *,
        scheduled_next: Optional[ScheduledRequests] = None,
        protected: Optional[Set[int]] = None,
    ) -> None:
        scheduled_requests = self.previous_batch.scheduled_requests
        # A request that finishes here may still be in the in-flight next
        # batch, which writes KV past the committed prefix after commit/close.
        # This is safe: the radix tree trusts only each page's committed token
        # count, and the write is enqueued on execution_stream before close()
        # records the page release that eviction and reuse wait on.
        self._update_v2_generation_resources(scheduled_requests)
        # The batch's sampler event was synchronized in _update_requests, so
        # every guided decoding failure and non-finite logits row of the batch
        # has been reported; fail those requests before their responses are
        # built.
        self._handle_nonfinite_logits(self.previous_batch.sample_state)
        self._handle_guided_decoder_errors(
            scheduled_requests,
            self._take_capturable_guided_failures(self.previous_batch))
        # Under multi-rank attention DP those failures are buffered; send them
        # with this batch's response gather below rather than the next
        # iteration's flush, which an idle request fetch may never reach.
        self._merge_pending_transfer_responses()
        if protected is None:
            self._handle_canceled_requests()
        # Skip iter-1 emission when `_emit_first_token_responses` already
        # handled it.
        include_latest_logits = (current_batch is None
                                 and self.should_exclude_last_generation_logits)
        emit = not self.enable_early_first_token_response
        if protected is None:
            finished_requests = self._handle_responses(
                emit_first_iter=emit,
                include_latest_logits=include_latest_logits)
        else:
            finished_requests = self._handle_responses(
                emit_first_iter=emit,
                include_latest_logits=include_latest_logits,
                protected=protected)
        attn_metadata = self.model_engine.attn_metadata
        kv_cache_dtype_byte_size = self.model_engine.kv_cache_dtype_byte_size
        self.resource_manager.update_resources(
            scheduled_requests,
            attn_metadata,
            kv_cache_dtype_byte_size,
            skip_kv_cache_manager=self._is_kv_manager_v2)

        if self.enable_iter_perf_stats:
            self._process_iter_stats(
                finished_requests,
                self.active_requests,
                self.previous_batch,
                current_batch=(current_batch if current_batch is not None else
                               scheduled_next),
            )

        # The previous sample is now harvested. Requests absent from the
        # current forward must resume from their host tokens, not an unrelated
        # batch's device output. Keep the marker written by the current forward
        # for requests that are still overlapping; their next sample is pending.
        current_request_ids = {
            request.py_request_id
            for request in current_batch.all_requests()
        } if current_batch is not None else set()
        for request in scheduled_requests.all_requests():
            if request.py_request_id not in current_request_ids:
                request.py_batch_idx = None

    def _forward_step_inter_pp(self,
                               scheduled_batch: ScheduledRequests,
                               gpu_forward_start: torch.cuda.Event
                               | None = None,
                               gpu_forward_end: torch.cuda.Event | None = None,
                               *,
                               microbatch_id: int | None = None) -> SampleState:
        with self.perf_manager.record_perf_events(gpu_forward_start,
                                                  gpu_forward_end):
            self._forward_step(scheduled_batch, microbatch_id=microbatch_id)
        sampler_event = host_completion_event("result")
        sampler_event.record()
        self._update_request_states(scheduled_batch)
        sampling_requests = scheduled_batch.context_requests_last_chunk + scheduled_batch.generation_requests
        return self.sampler.SampleState(
            requests=sampling_requests,
            sampler_event=SamplerEvent(cuda_event=sampler_event),
            runtime_draft_len=self.runtime_draft_len,
        )

    def _validate_token_id_range(self, request: LlmRequest) -> None:
        if self._num_embeddings is None:
            return

        end_id = request.py_end_id
        if end_id is not None and (end_id < -1
                                   or end_id >= self._num_embeddings):
            raise ValueError(f"EndId ({end_id}) is not within acceptable range "
                             f"[-1, {self._num_embeddings}).")

        model = self.model_engine.model
        if isinstance(model, DecoderModelForCausalLM):
            # Only skip token-range checks for Llama4 when the request has
            # multimodal data. Probed via sys.modules so this module does not
            # import a model-zoo module at startup (which would defeat the
            # zoo's lazy loading): if the providing module was never imported,
            # the engine's model cannot be a Llama4 instance. The module name
            # comes from the sync-tested index, so re-homing the class updates
            # the probe (or fails test_arch_index_matches_decorators) instead
            # of silently turning it into a constant False.
            from ..models._arch_index import MODEL_ARCH_TO_MODULE
            modeling_llama = sys.modules.get(
                "tensorrt_llm._torch.models." +
                MODEL_ARCH_TO_MODULE["Llama4ForConditionalGeneration"])
            if modeling_llama is not None and isinstance(
                    model, modeling_llama.Llama4ForConditionalGeneration):
                has_mm = bool(request.py_multimodal_data)
                if has_mm:
                    logger.debug(
                        f"Skipping token-range validation for {type(self.model_engine.model).__name__} "
                        "(multimodal request)")
                    return

            # Recorded when a trimmed prompt was restored; spares a full scan.
            token_bound = request.py_prompt_token_bound
            if token_bound is not None:
                if token_bound >= self._num_embeddings:
                    raise ValueError("Token ID out of range")
            elif not request.check_token_id_range(self._num_embeddings):
                raise ValueError("Token ID out of range")

    def _warn_if_kv_block_budget_unchecked(self) -> None:
        """Warn when beam search runs against a pool no admission check covers.

        Managers that keep their own cost model -- sparse/compressed KV,
        variable- or uniform-sliding-window, linear attention, mamba hybrids --
        opt out of ``get_request_kv_block_budget``, so
        ``_validate_request_budget`` cannot reject a request whose per-beam
        demand exceeds the pool. Such a request is admitted and then cannot
        complete: under GUARANTEED_NO_EVICT it waits for capacity that will
        never exist rather than failing. Leave a trace so that is diagnosable.

        Logged once because KV cache estimation builds a throwaway executor
        before the real one (see create_py_executor), which would otherwise
        report the same pools twice per startup.
        """
        if self.max_beam_width <= 1:
            return
        unchecked = self.resource_manager.get_unchecked_kv_block_budget_pools()
        if not unchecked:
            return
        logger.warning_once(
            f"[PyExecutor] max_beam_width={self.max_beam_width} with "
            f"{', '.join(pool.value for pool in unchecked)}: these pools "
            "estimate their own KV cache demand, so requests are admitted "
            "without a per-beam block feasibility check. A request needing "
            "more blocks than a pool holds waits unscheduled instead of "
            "failing; lower max_beam_width or max_seq_len if generation makes "
            "no progress.",
            key="kv_block_budget_unchecked")

    def _validate_request_budget(self, request: LlmRequest) -> None:
        self._validate_encoder_output_len(request)
        # A KV cache manager whose max_seq_len was lowered after warmup holds the
        # request to it (or rejects a prompt with no room left) before its budget.
        cap_to_clamped_max_seq_len = getattr(
            self.resource_manager.get_resource_manager(
                ResourceManagerType.KV_CACHE_MANAGER),
            "cap_to_clamped_max_seq_len", None)
        if cap_to_clamped_max_seq_len is not None:
            cap_to_clamped_max_seq_len(request)
        # Compare worst-case, beam-aware demand against every supported KV
        # pool. Reject requests that can never fit so they fail cleanly instead
        # of stalling the scheduler forever.
        for resource_type, required_blocks, primary_capacity in (
                self.resource_manager.get_request_kv_block_budgets(request)):
            if required_blocks > primary_capacity:
                # The capacity is of the pool the budget checks: the GPU primary
                # pool, or with sparse KV cache offload the host history pool.
                raise ValueError(
                    f"{resource_type.value} requires {required_blocks} KV cache "
                    f"blocks to complete the request, which exceeds its "
                    f"capacity of {primary_capacity} blocks "
                    f"(prompt_len={request.orig_prompt_len}, "
                    f"max_new_tokens={request.max_new_tokens}, "
                    f"beam_width={request.py_beam_width}).")

    def _validate_embedding_bias(self, request: LlmRequest) -> None:
        embedding_bias = request.py_embedding_bias
        if not embedding_bias:
            return

        vocab_size = self._num_embeddings
        if vocab_size is None:
            # Targets without lm_head can expose their unpadded output vocabulary.
            vocab_size = getattr(self.model_engine.model,
                                 "embedding_bias_vocab_size", None)

        for idx, val in embedding_bias:
            # Without a known vocabulary the indices go unchecked; the values never do.
            if vocab_size is not None and not 0 <= idx < vocab_size:
                raise ValueError(
                    f"Embedding bias index must be in [0, {vocab_size - 1}]")
            # The bias tables hold float32.
            if not math.isfinite(val) or abs(val) >= _FLOAT32_OVERFLOW:
                raise ValueError(
                    "Embedding bias values must be finite in float32")

    def _validate_encoder_output_len(self, request: LlmRequest) -> None:
        """Reject an encoder input that no iteration can serve.

        An encoder input is never chunked: it runs whole in one iteration,
        which the scheduler limits to max_num_tokens and the encoder step to
        encoder_max_num_tokens, and its output must fit one sequence of the
        cross-attention KV cache. A longer input is rejected here, where only
        this request fails.
        """
        encoder_output_len = request.try_get_encoder_output_len()
        if encoder_output_len is None:
            return
        limits = {
            "max_num_tokens": self.model_engine.max_num_tokens,
            "encoder_max_num_tokens": self.model_engine.encoder_max_num_tokens,
        }
        cross_kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER)
        if cross_kv_cache_manager is not None:
            limits["cross KV cache max_seq_len"] = (
                cross_kv_cache_manager.max_seq_len)
        limits = {name: value for name, value in limits.items() if value}
        if limits and encoder_output_len > min(limits.values()):
            details = ", ".join(f"{name}={value}"
                                for name, value in limits.items())
            raise ValueError(
                f"The number of encoder tokens ({encoder_output_len}) exceeds "
                f"the limit value ({min(limits.values())}) of one encoder "
                f"iteration ({details}).")

    def _configure_csa2_remote_tail(self, request: LlmRequest) -> None:
        """Attach the model-derived remote-tail contract to a disagg request."""
        causal_model = getattr(self.model_engine, "model", None)
        model = getattr(causal_model, "model", None)
        context_only = getattr(model, "disagg_context_only", False) is True
        remote_tail_enabled = getattr(model, "disagg_remote_tail_replay", False)
        if not context_only and not remote_tail_enabled:
            return
        params = request.py_disaggregated_params
        request_type = request.py_llm_request_type
        if context_only:
            # KV capacity profiling admits local requests before serving. The
            # temporary executor can already own a transceiver, but these
            # requests have no disaggregated parameters. Their single output
            # token ends the encoder-only warmup after prefill, with no decode
            # step or handoff.
            if (getattr(self, "is_warmup", False) is True
                    and remote_tail_enabled and params is None and request_type
                    == LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION
                    and request.max_new_tokens == 1
                    and request.py_beam_width == 1
                    and not request.py_return_context_logits
                    and not request.py_multimodal_data):
                return
            if (request_type != LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
                    or params is None or self.kv_cache_transceiver is None):
                raise ValueError(
                    "CSA2 context model without decoder weights requires a "
                    "context-only request with disaggregated parameters and a KV transceiver "
                    f"(request_type={request_type}, "
                    f"is_warmup={getattr(self, 'is_warmup', False)}, "
                    f"has_disaggregated_params={params is not None}, "
                    f"has_kv_transceiver={self.kv_cache_transceiver is not None}, "
                    f"max_new_tokens={getattr(request, 'max_new_tokens', None)}, "
                    f"beam_width={request.py_beam_width}, "
                    f"context_logits={request.py_return_context_logits}, "
                    f"multimodal={bool(request.py_multimodal_data)})")
            if not remote_tail_enabled:
                raise ValueError(
                    "CSA2 context model without decoder weights requires remote-tail replay"
                )
        elif not remote_tail_enabled:
            return
        if params is None or self.kv_cache_transceiver is None:
            return
        split = getattr(model, "decoder_replay_split", None)
        window = getattr(model, "decoder_replay_window", 0)
        if split is None or split <= 0 or window <= 0:
            if context_only:
                raise ValueError(
                    "CSA2 context model without decoder weights requires a valid "
                    "remote-tail split and replay window")
            return
        context_limit = getattr(get_llm_scheduler(self.scheduler),
                                "max_context_length", None)
        if self.max_num_tokens is not None and window > self.max_num_tokens:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay window exceeds max_num_tokens"
            )
        if context_limit is not None and window > context_limit:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay window exceeds max_context_length"
            )

        if (request_type == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
                and params.remote_tail_start is None and params.schedule_style
                == DisaggScheduleStyle.GENERATION_FIRST):
            params.remote_tail_start = max(0, request.prompt_len - window)

        if request_type == LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY:
            mode = "source"
            remote_tail_start = max(0, request.prompt_len - window)
        elif (request_type == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
              and params.remote_tail_start is not None):
            mode = "destination"
            remote_tail_start = params.remote_tail_start
            expected_start = max(0, request.prompt_len - window)
            if remote_tail_start != expected_start:
                raise ValueError(
                    "CSA2 remote-tail boundary differs between context and generation workers: "
                    f"received {remote_tail_start}, expected {expected_start}")
        else:
            return

        if self.kv_cache_transceiver.pipeline_transfer_enabled:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay does not support pipelined transfer"
            )
        if request.py_beam_width != 1:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay requires beam_width == 1"
            )
        if request.py_return_context_logits:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay does not support context logits"
            )
        if request.py_multimodal_data:
            raise ValueError(
                "CSA2 disaggregated remote-tail replay currently supports text prompts only"
            )
        if getattr(request, "py_prompt_embeds", None) is not None:
            # A generation-only request holds only the rows' identity, not the rows to replay.
            raise ValueError(
                "CSA2 disaggregated remote-tail replay does not support prompt_embeds"
            )
        request.py_csa2_remote_tail_mode = mode
        request.py_csa2_remote_tail_start = remote_tail_start
        request.py_csa2_remote_tail_split = split

    def _validate_context_only_connector(self, request: LlmRequest) -> None:
        """Reject a request a ``context_only`` KV connector cannot serve.

        Such a server runs only context phases. A one-token request
        (KV-capacity profiling, warmup) finishes after prefill and is let
        through.
        """
        connector = getattr(self, "kv_connector_manager", None)
        if getattr(connector, "context_only", False) is not True:
            return
        request_type = request.py_llm_request_type
        if (request_type != LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
                and not is_one_token_request(request)):
            raise ValueError(
                "kv_connector_config.context_only: this server runs only "
                "context phases; send context-only requests "
                "(disaggregated_params) or max_tokens=1 "
                f"(request_type={request_type}, "
                f"max_new_tokens={request.max_new_tokens}).")

    def _validate_request(self, request: LlmRequest) -> None:
        request.raise_if_validation_failed()
        # Bound through the class: it reads only optional executor attributes,
        # so validation also works on executors that do not define it.
        PyExecutor._validate_context_only_connector(self, request)
        if (getattr(getattr(self, "disagg", None), "skips_gen_sync",
                    False) is True
                and _request_flag(request, "is_generation_only_request")):
            raise ValueError(
                f"{CTX_ONLY_SKIP_GEN_SYNC_ENV}=1. This context-only server "
                "does not accept generation-only requests.")

        if getattr(self.model_engine, "_dspark_context_worker", False) is True:
            # Overlap can schedule another step before the context KV is sent.
            if (request.is_generation_only_request
                    or (request.max_new_tokens > 1 and
                        (not request.is_context_only_request
                         or not self.disable_overlap_scheduler))):
                raise ValueError(
                    "A DeepSeek-V4.1 DSpark context worker cannot run decode. "
                    "Send generation requests through the disaggregated server."
                )

        if getattr(self, "_decode_only",
                   False) and not request.is_generation_only_request:
            raise ValueError(
                "Sparse KV offload supports generation-only requests; "
                "route prefill to a context worker.")

        _validate_connector_admission(
            getattr(self, "kv_connector_manager", None), request)
        if (getattr(request, "multimodal_hashes", None) is not None
                and not request.is_generation_only_request):
            llm_request._check_mm_identity(request, request.total_input_len_cp)
        # GUARANTEED_NO_EVICT rejects an impossible request on arrival through
        # `_validate_request_budget`; the manager checks it again at admission.
        if self._is_kv_manager_v2 and getattr(self.kv_cache_manager,
                                              "reserves_completion",
                                              False) is not True:
            self.kv_cache_manager.validate_completion_capacity(request)
        if getattr(self.model_engine, "_dspark_confidence_enabled", False):
            from ..speculative.dspark import validate_confidence_request

            validate_confidence_request(self.model_engine.spec_config, request)
        self._configure_csa2_remote_tail(request)
        retention = request.kv_cache_retention_config
        if self._is_kv_manager_v2 and retention is not None:
            if retention.transfer_mode != KvCacheTransferMode.DRAM:
                raise ValueError(
                    "KVCacheManagerV2 does not support per-request GDS/POSIX "
                    "transfer_mode or directory; configure the manager's cache tiers instead."
                )
            if not 0 <= retention.decode_retention_priority <= 100:
                raise ValueError(
                    "Decode retention priority must be between 0 and 100")
            has_retention_duration = (
                retention.decode_duration_ms is not None
                or any(r.duration_ms is not None
                       for r in retention.token_range_retention_configs))
            if (has_retention_duration
                    and self.kv_cache_manager.enable_block_reuse
                    and self.dist.mapping.has_cp_helix()
                    and self.kv_cache_transceiver is None):
                raise ValueError(
                    "KV cache retention duration_ms is not supported with "
                    "block reuse under aggregated helix context parallelism: "
                    "each CP rank would expire it on its own clock. Use "
                    "retention priorities without a duration.")
            if (self._kv_connector_moves_kv
                    and self.kv_cache_manager.num_pools > 1):
                raise ValueError(
                    "Per-request KV cache retention is not supported with "
                    "a KV cache connector and multiple layer groups: "
                    "the connector priority metadata supports only one group.")
        # Validate context-side pipelined-transfer constraints.
        disagg_params = request.py_disaggregated_params
        if (self.kv_cache_transceiver is not None
                and self.kv_cache_transceiver.pipeline_transfer_enabled
                and disagg_params is not None and request.llm_request_type
                == LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY):
            if not self.model_engine.attn_runtime_features.chunked_prefill:
                raise ValueError(
                    "enable_chunked_prefill is required when enable_pipelined_transfer is set."
                )
            if request.py_beam_width != 1:
                raise ValueError(
                    "enable_pipelined_transfer requires beam_width == 1, got "
                    f"{request.py_beam_width}.")
            if disagg_params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST:
                raise ValueError(
                    "enable_pipelined_transfer requires "
                    "schedule_style='generation_first' on the request.")
            if self.dist.pp_size != 1:
                raise ValueError(
                    "enable_pipelined_transfer is not supported with "
                    f"pipeline_parallel_size={self.dist.pp_size} on context workers."
                )

        # Validate beam width
        sampling_config = request.sampling_config
        if sampling_config is not None:
            # Requests must run at exactly max_beam_width.
            #
            # TorchSampler can sample a narrower request (buffers are allocated
            # at max_beam_width and it slices to the per-request width), but the
            # layers around it are not ready: the attention metadata is stamped
            # with max_beam_width while the generation rows are laid out at the
            # per-request width, and the scheduler is not beam-width aware, so a
            # narrower request can be batched with a wider one and fail at
            # forward time. Keep rejecting until those agree; TRTLLM-14792.
            if sampling_config.beam_width != self.max_beam_width:
                raise ValueError(
                    f"Request beam width {sampling_config.beam_width} "
                    f"is not equal to max_beam_width {self.max_beam_width}. "
                    "This is not supported!")

            # Variable-Beam-Width-Search is only defined for a non-decreasing
            # array. The documented semantics (see getBeamWidthByIter in
            # llmRequest.h) only cover widening, ending at the full width, and
            # both samplers rely on that: the per-step ops write the leading
            # beam_width_out rows while finalize reads py_beam_width (the
            # array maximum) of them, so a narrowing array leaves the trailing
            # rows holding ancestry from an earlier, wider step. The C++
            # finalize path has the same gap -- it indexes with nBeamWidth
            # only. Reject rather than emit silently stale beams; narrowing
            # can be allowed once its semantics are defined (TRTLLM-14792).
            beam_width_array = sampling_config.beam_width_array
            if beam_width_array:
                if any(b < a
                       for a, b in zip(beam_width_array, beam_width_array[1:])):
                    raise ValueError(
                        f"beam_width_array {list(beam_width_array)} decreases; "
                        "only non-decreasing arrays are supported for "
                        "Variable-Beam-Width-Search.")

            # length_penalty is an exponent on the generated length, and the
            # ranking assumes it only ever shrinks the magnitude of a negative
            # cum_log_prob. A negative exponent inverts that: dividing by
            # length**negative multiplies instead, so longer beams score
            # higher and the beam order is reversed.
            length_penalty = sampling_config.length_penalty
            if length_penalty is not None:
                if isinstance(length_penalty, (list, tuple)):
                    invalid = [p for p in length_penalty if p < 0]
                else:
                    invalid = [length_penalty] if length_penalty < 0 else []
                if invalid:
                    raise ValueError(
                        f"length_penalty {invalid} is negative; only "
                        "non-negative values are supported.")

        # Check token ID ranges
        self._validate_token_id_range(request)

        self._validate_embedding_bias(request)

        # Perform sampler-specific validation
        self.sampler.validate_request(request)

        # Perform model-specific validation, for models that define the hook.
        # An executor without a model engine has no hook to call.
        model = getattr(getattr(self, "model_engine", None), "model", None)
        validate = getattr(model, "validate_request", None)
        if validate is not None:
            validate(request)

        # Check if request has enough budget
        self._validate_request_budget(request)

        # Model-specific multimodal admission checks: rejecting here fails
        # only this request; the same condition raised inside forward is
        # handled batch-wide.
        mm_data = getattr(request, 'py_multimodal_data', None)
        if mm_data:
            mrope_config = mm_data.get('mrope_config')
            if mrope_config and model is not None:
                text_config = model.model_config.pretrained_config.get_text_config(
                )
                table_size = getattr(text_config, "max_position_embeddings",
                                     None)
                if table_size is not None:
                    # As the KV cache is sized: the draft tokens of a step and
                    # of the overlap scheduler's next step, plus extra tokens of
                    # a one-engine drafter.
                    spec_config = self.model_engine.spec_config
                    draft_tokens = self.model_engine.original_max_total_draft_tokens
                    decode_lookahead = (
                        draft_tokens *
                        (1 if self.disable_overlap_scheduler else 2) +
                        get_num_extra_kv_tokens(spec_config))
                    # Once the acceptance-rate cutoff turns speculation off it
                    # stays off: each later step of a linear decoder clears its
                    # drafts, context's included, and forwards none. The full
                    # count stays for a tree or dynamic tree. Attention DP over
                    # several TP ranks gives each rank its own requests, and
                    # each reaches the cutoff on its own. Under pipeline
                    # parallelism only the last rank reaches it. The attention
                    # DP flag is the executor's, the one its router reads.
                    if (self.speculation_permanently_disabled
                            and spec_config.is_linear_tree and
                            not getattr(spec_config, "use_dynamic_tree", False)
                            and not (self.enable_attention_dp
                                     and self.dist.tp_size > 1)
                            and not self.dist.has_pp):
                        decode_lookahead = 0
                    validate_mrope_positions(
                        request,
                        mrope_config,
                        table_size,
                        decode_lookahead,
                        can_finish_disagg_on_first_token=(
                            self._can_finish_disagg_on_first_token),
                    )
        if mm_data and not _request_flag(request, "is_generation_only_request"):
            _validate_multimodal_input(model, mm_data)
            validate_mm = getattr(model, 'validate_multimodal_request_data',
                                  None)
            if validate_mm is not None:
                validate_mm(mm_data)
            layout = _active_encoder_layout(model)
            if (layout is not None and layout.distributes_items
                    and needs_multimodal_item_encoding(mm_data)):
                metadata = _require_encoder_dp_metadata(mm_data)
                if not self._mm_encoder_item_scheduling_enabled:
                    metadata.validate()

    def _snapshot_conversation_activity(
            self) -> Optional[ConversationActivityStats]:
        """Refresh on the executor thread at window expiry or after one second."""
        tracker = getattr(self, "_conversation_activity", None)
        if tracker is None or not self.enable_iter_perf_stats:
            return None
        now = time.monotonic()
        if (now >= self._conversation_activity_refresh
                or now - self._conversation_activity_capture_time >= 1.0):
            self._conversation_activity_cached = tracker.snapshot_activity(now)
            self._conversation_activity_capture_time = now
            self._conversation_activity_refresh = tracker.next_refresh(now)
        snapshot = self._conversation_activity_cached
        if snapshot is not None and self.enable_attention_dp and math.isfinite(
                self._conversation_activity_refresh):
            return snapshot._replace(refresh_after_ms=max(
                1, math.ceil((self._conversation_activity_refresh - now) *
                             1000)))
        return snapshot

    def _snapshot_transfer_outcomes(self) -> Optional[tuple[int, int, int]]:
        if not self.enable_iter_perf_stats:
            return None
        coordinator = self.__dict__.get("_disagg_coordinator")
        return coordinator.transfer_outcomes if coordinator is not None else None

    def _publish_rank_observations(self,
                                   rank_states: Optional[List[RankState]] = None
                                   ) -> None:
        """Stage changed endpoint observations for the next exported row on each rank."""
        if (not getattr(self, "enable_iter_perf_stats", False)
                or self.dist.rank != 0
                or not hasattr(self, "_pending_rank_observations")):
            return
        if rank_states is None:
            if self.enable_attention_dp:
                return
            snapshots = ((0, self._snapshot_transfer_outcomes(),
                          self._snapshot_conversation_activity()), )
        else:
            snapshots = [(state.rank, state.iter_stats.kv_transfer_outcomes,
                          state.iter_stats.conversation_activity)
                         for state in rank_states]
            refresh_after = min(
                (activity.refresh_after_ms / 1000
                 for _, _, activity in snapshots
                 if activity is not None and activity.refresh_after_ms),
                default=math.inf)
            self._next_adp_activity_refresh = time.monotonic() + max(
                IDLE_HEARTBEAT_PERIOD_S, refresh_after)
        changed = {}
        for rank, outcomes, activity in snapshots:
            if activity is not None and activity.refresh_after_ms:
                activity = activity._replace(refresh_after_ms=0)
            snapshot = (outcomes, activity)
            if snapshot == (
                    None,
                    None) or self._last_rank_observations.get(rank) == snapshot:
                continue
            fields = {}
            if outcomes is not None:
                fields["kvTransferOutcomes"] = dict(
                    zip(("success", "error", "timeout"), outcomes))
            if activity is not None:
                fields["conversationActivity"] = activity.to_dict()
            changed[rank] = fields
            self._last_rank_observations[rank] = snapshot
        if changed:
            with self.stats_lock:
                self._pending_rank_observations.update(changed)

    def _idle_kv_transfer_poll_timeout(self) -> Optional[datetime.timedelta]:
        """Request-queue wait bound while context KV transfers are tracked.

        Returns the KV-transfer poll interval to use as the wait bound when
        any rank of this engine still tracks a context-only request in the
        AsyncTransferManager, else None. Under attention DP the ranks own
        different requests, so the per-rank flags are combined with a TP-wide
        max; every rank calls this on the (rank-consistent) idle path, so the
        collective is symmetric. Optimized context workers reuse the intake
        vote to include peer sends. Other non-ADP workers use the local flag,
        including on transfer-only non-idle passes.
        """
        transceiver = getattr(self, "kv_cache_transceiver", None)
        transfer_manager = getattr(self, "async_transfer_manager", None)
        if transceiver is None or transfer_manager is None:
            return None
        local_inflight = bool(
            transfer_manager.has_any_inflight_requests()) or (getattr(
                transceiver, "has_pending_agent_recovery", False) is True)
        tp_size = getattr(self.dist, "tp_size", 1)
        if not getattr(self, "enable_attention_dp", False):
            any_inflight = local_inflight or self._context_sends_pending
        elif tp_size > 1:
            any_inflight = bool(
                self.dist.tp_allreduce(int(local_inflight), op=ReduceOp.MAX))
        else:
            any_inflight = local_inflight
        if not any_inflight:
            return None
        poll_interval_ms = getattr(transceiver, "kv_transfer_poll_interval_ms",
                                   None) or 1000
        return datetime.timedelta(milliseconds=poll_interval_ms)

    def _fetch_drain_cancellations(
            self, waiting_queue: WaitingQueue) -> List[RequestQueueItem]:
        """Fetch only cancellations for work already on this side of the control."""
        retained = self.async_transfer_manager.requests_in_transfer().values()
        request_ids = {item.id for item in waiting_queue}
        request_ids.update(
            req.parent_request_id if req.is_child else req.py_request_id
            for req in itertools.chain(self.active_requests, retained))
        client_ids = {req.py_client_id for req in retained}
        tokens = set(self._context_cancellation_targets(waiting_queue))
        if self.enable_attention_dp:
            # Every bridge rank enters this fixed drain-fetch slot, including
            # empty ranks. Rank zero need not own the request being cancelled.
            participants = self.dist.tp_allgather(
                (request_ids, client_ids, tokens))
            request_ids = set().union(*(ids for ids, _, _ in participants))
            client_ids = set().union(*(ids for _, ids, _ in participants))
            tokens = set().union(*(ids for _, _, ids in participants))
        if self.dist.rank != 0:
            return []
        self.request_accumulated.extend(
            self.executor_request_queue.get_from_request_queue(
                datetime.timedelta(0), wait_for_batch=False))
        cancellations = []
        deferred = []
        for item in self.request_accumulated:
            if item.cancel_context_token is not None:
                matches_existing = item.cancel_context_token in tokens
            elif item.cancel_context_client_id is not None:
                matches_existing = item.cancel_context_client_id in client_ids
            else:
                matches_existing = item.id in request_ids
            if item.is_canceled_request and matches_existing:
                cancellations.append(item)
            else:
                # In particular, a cancel for a submit behind the control must
                # stay with that submit, not be consumed as an unknown request.
                deferred.append(item)
        self.request_accumulated[:] = deferred
        return cancellations

    def _holds_context_work(self) -> bool:
        """Whether the next step already has context work without new requests:
        a waiting request that is not generation-only, or an active request
        still in CONTEXT_INIT."""
        return any(item.request.request_type !=
                   RequestType.REQUEST_TYPE_GENERATION_ONLY
                   for item in self.waiting_queue) or any(
                       request.is_context_init_state
                       for request in self.active_requests)

    def _fetch_and_enqueue_requests(self,
                                    waiting_queue: WaitingQueue,
                                    total_num_live_requests: int,
                                    new_requests_hint: Optional[int] = None,
                                    pending_request_id_releases: bool = False,
                                    request_id_vote_needed: bool = False,
                                    wait_for_request_id_vote: bool = False,
                                    skip_batch_fill: bool = False) -> None:
        """Fetch requests from request_queue and enqueue to waiting_queue.

        Args:
            waiting_queue: Queue of fetched-but-unscheduled requests.
            total_num_live_requests: Active plus retiring requests across all
                DP ranks (or on this rank when attention DP is off).
            new_requests_hint: Rank 0's pending-request count or nonempty
                flag shared in the ADP rank-state or context intake vote.
                On the busy path, 0 skips the fetch entirely and a positive
                value skips the request-count probe broadcast
                (both save one host collective per iteration); the idle path
                ignores the hint and keeps the blocking probe as the wake
                mechanism. A request enqueued after the snapshot is picked up
                one iteration later — the same timing window the probe has.
                None keeps the probe path unchanged.
            pending_request_id_releases: Whether an ID reservation or retirement
                needs another executor pass before an otherwise idle fetch.
            request_id_vote_needed: Whether rank zero requests a retirement
                exchange in this broadcast slot.
            wait_for_request_id_vote: Whether rank zero is awaiting a peer's
                retirement rather than having local work ready to advance.
            skip_batch_fill: Whether retiring-only work may bypass batch filling
                when no requests are already waiting for admission.
        """
        if (not self.enable_attention_dp
                and getattr(self, "enable_iter_perf_stats", False)
                and hasattr(self, "_pending_rank_observations")):
            self._publish_rank_observations()
        connector = self.kv_connector_manager
        control_pending = len(self.control_requests) != 0
        # Continue the existing broadcast slot for cancellations during drain.
        # The request-independent capability selects the same bridge on every
        # ADP rank; unqualified ADP and connector controls keep their old path.
        if control_pending and self.enable_attention_dp:
            transceiver = self.kv_cache_transceiver
            if (not self.control_requests[0].control_requires_drain
                    or connector is not None or transceiver is None
                    or transceiver.supports_idle_request_cancellation()
                    is not True):
                return
        completed_prefix_loads = (
            connector.take_finished_prefix_loads() if connector is not None
            and not self.enable_attention_dp and self.dist.rank == 0 else [])

        # Calculate timeout. Never wait once the shutdown sentinel has been
        # consumed: no further item will arrive to wake a blocking get(), so
        # blocking would keep the loop from reaching the
        # `should_stop_processing` check that ends it, deadlocking shutdown()
        # on `shutdown_event`. A rank with a pending cancellation that the
        # loop-head vote clears is not idle either: the vote calls a TP+CP
        # collective on every rank, and a blocking fetch here would hold it.
        # Without a transceiver there is no vote to run: a stale ID then waits
        # for the next batch's post-sampler cleanup instead of busy-polling.
        pending_retirement = (self.disagg.has_retiring_gen_receives
                              or self._has_pending_context_retirement())
        pending_cancel_holds_vote = (
            self.canceled_req_ids and self.kv_cache_transceiver is not None
            and self.disagg.requires_gen_cancellation_consensus)
        transfer_only = (not self.enable_attention_dp
                         and self.dist.world_size > 1 and not self.dist.has_pp
                         and not total_num_live_requests and not waiting_queue
                         and not control_pending
                         and not pending_cancel_holds_vote
                         and not pending_retirement and not self.is_shutdown
                         and (self._num_inflight_kv_transfers() > 0
                              or self._has_pending_connector_transfers()))
        pp_termination_handler = getattr(self, "_disagg_pp_termination_handler",
                                         None)
        pp_termination_ready = (
            pp_termination_handler is not None and self.dist.rank == 0
            and not total_num_live_requests and not waiting_queue
            and pp_termination_handler.has_pending_termination is True)
        releases_only = (pending_request_id_releases
                         and total_num_live_requests == 0
                         and len(waiting_queue) == 0)
        idle = (not control_pending and total_num_live_requests == 0
                and len(waiting_queue) == 0 and not pending_cancel_holds_vote
                and not self.is_shutdown and not transfer_only
                and not self._has_pending_connector_transfers()
                and not pending_retirement and not pending_request_id_releases)
        if ((getattr(self, "_early_host_work", False)
             or getattr(self, "_overlap_ctx_finish_first", False))
                and self.dist.world_size > 1):
            idle, new_requests_hint = self._sync_context_intake(
                idle,
                fetch_needed=(request_id_vote_needed or wait_for_request_id_vote
                              or transfer_only))
        ray_transport = (self._disable_mpi and not self.enable_attention_dp
                         and self.dist.world_size > 1)
        coordinate_ray_idle = (
            ray_transport and not self.dist.has_pp
            and not (self._benchmark_sweep and self.is_benchmark_disagg)
            and self.dist.supports_single_round_broadcast)
        # Only trust the hint on the busy path; `idle`, `control_pending` and
        # the hint are identical on all ranks, so every rank takes the same
        # branch. A connector delivers prefix-load completions through this
        # fetch, so it never skips it.
        use_hint = (new_requests_hint is not None and not idle
                    and not control_pending)
        if use_hint and new_requests_hint == 0 and connector is None:
            return
        idle_tick = None
        if idle:
            # The fetch below may block until a request arrives.
            self._flush_staged_responses()
            # In Ray path (TLLM_DISABLE_MPI=1), use a periodic heartbeat timeout so rank 0
            # reaches the broadcast path regularly to prevent trtllm-serve timeout when idle.
            timeout = datetime.timedelta(
                seconds=1200) if self._disable_mpi else None
            # Context-only requests leave active_requests once their forward
            # is done but stay in the AsyncTransferManager until the
            # generation side has pulled their KV. Blocking on the request
            # queue while such a transfer is tracked stops the loop from
            # polling the transceiver: a completed transfer is not reaped
            # (its KV blocks and recurrent-state snapshot stay pinned) and
            # kv_transfer_timeout_ms then measures idle time instead of
            # transfer time, firing a spurious timeout on the next wake-up.
            # Keep iterating at the transfer poll interval until the
            # transfer set is empty. The decision is identical on every
            # rank (see _idle_kv_transfer_poll_timeout).
            poll_timeout = self._idle_kv_transfer_poll_timeout()
            if poll_timeout is not None:
                timeout = (poll_timeout if timeout is None else min(
                    timeout, poll_timeout))
            if self.enable_iter_perf_stats:
                timeout, idle_tick = self._plan_idle_heartbeat_wait(timeout)
        else:
            timeout = datetime.timedelta(0)
            poll_timeout = None
            if transfer_only:
                poll_timeout = self._idle_kv_transfer_poll_timeout()
            if self.dist.rank == 0:
                if (wait_for_request_id_vote and not request_id_vote_needed and
                        not (self.is_shutdown or control_pending or
                             pending_cancel_holds_vote or pending_retirement)):
                    timeout = datetime.timedelta(seconds=min(
                        _REQUEST_ID_RETIREMENT_POLL_INTERVAL_S,
                        max(
                            0.0,
                            getattr(self, '_next_request_id_vote_time', 0.0) -
                            time.monotonic())))
                    if poll_timeout is not None:
                        timeout = min(timeout, poll_timeout)
                    elif (not self.enable_attention_dp
                          and self.kv_cache_transceiver is not None):
                        timeout = min(
                            timeout,
                            datetime.timedelta(milliseconds=getattr(
                                self.kv_cache_transceiver,
                                'kv_transfer_poll_interval_ms', None) or 1000))
                elif transfer_only and not pending_request_id_releases:
                    timeout = poll_timeout or datetime.timedelta(seconds=1)

        if completed_prefix_loads or pp_termination_ready:
            timeout = datetime.timedelta(0)

        # Don't block while a benchmark stage drains; wake up periodically
        # to report a stage that never reaches its budget.
        if (self._benchmark_sweep and self.is_benchmark_disagg
                and not self.is_warmup):
            if self._benchmark_stage_draining:
                timeout = datetime.timedelta(0)
            elif (self._benchmark_stage_started
                  and not self._benchmark_fill_phase_active and
                  self._benchmark_stage_index < len(self._benchmark_stages)):
                wake = datetime.timedelta(
                    seconds=_BENCHMARK_STAGE_STALL_WARN_SECONDS / 2)
                timeout = wake if timeout is None else min(timeout, wake)

        ray_wait_after_fetch = (coordinate_ray_idle and self.dist.rank == 0
                                and (timeout is None
                                     or timeout.total_seconds() > 0))
        ray_transport_transition = (
            ray_wait_after_fetch
            and not self.request_broadcaster.prefer_cpu_next)
        if ray_transport_transition:
            timeout = datetime.timedelta(0)

        # Fetch requests from rank 0
        new_requests = []
        if control_pending:
            if self.control_requests[0].control_requires_drain:
                new_requests = self._fetch_drain_cancellations(waiting_queue)
        elif self.dist.rank == 0:
            # Process accumulated requests that were queued during control request handling.
            if len(self.request_accumulated) != 0:
                new_requests.extend(self.request_accumulated)
                self.request_accumulated.clear()
                # Reset timeout to 0 to avoid hanging when no new requests are available
                timeout = datetime.timedelta(0)
            fetch_kwargs = {
                "wait_for_batch":
                not (pending_retirement or releases_only or skip_batch_fill
                     or transfer_only or completed_prefix_loads
                     or pp_termination_ready or self.is_shutdown or
                     (self._benchmark_sweep and self._benchmark_stage_draining))
            }
            if ray_transport_transition and not new_requests:
                fetch_kwargs["wait_for_batch_if_empty"] = False
            if idle_tick is not None:
                fetch_kwargs["idle_tick"] = idle_tick
            self._fetch_may_block = (timeout is None
                                     or timeout.total_seconds() > 0)
            try:
                with self.hang_detector.pause():
                    # Zero queue timeout does not disable waiting to fill a batch.
                    # Retirement, shutdown and a draining benchmark stage must
                    # keep progressing without arrivals.
                    new_requests.extend(
                        self.executor_request_queue.get_from_request_queue(
                            timeout, **fetch_kwargs))
            finally:
                self._fetch_may_block = False

        if completed_prefix_loads:
            # Apply completions even when a shutdown or control item stops
            # consumption of the rest of this request envelope.
            new_requests.insert(
                0,
                RequestQueueItem(
                    PREFIX_LOAD_COMPLETION_REQUEST_ID,
                    finished_prefix_load_ids=completed_prefix_loads))

        if self.dist.rank == 0 and request_id_vote_needed:
            new_requests.insert(
                0, RequestQueueItem(REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID))
            poll_interval = (_PP_REQUEST_ID_RETIREMENT_POLL_INTERVAL_S
                             if self.enable_attention_dp else
                             _REQUEST_ID_RETIREMENT_POLL_INTERVAL_S)
            self._next_request_id_vote_time = time.monotonic() + poll_interval

        first_token_timer = getattr(self, "_first_token_timer", None)
        if first_token_timer is not None:
            first_token_timer.observe(self.active_requests, time.monotonic())
            self.request_broadcaster.aux = first_token_timer.value

        # Broadcast self-contained request envelopes. RequestBroadcaster probes
        # the request count first and can skip the heavy payload broadcast on
        # empty iterations; with a positive hint the probe itself is skipped
        # (rank 0's queue only grows between the snapshot and the drain above,
        # so a payload is guaranteed). A zero hint reaches this point only with
        # a connector attached, which keeps the probe.
        # prefer_cpu=idle: on the idle path non-root ranks park in the probe
        # for as long as rank 0 blocks on the queue (up to 20 min) -- that
        # wait must not hold a spinning NCCL kernel under the 600 s watchdog.
        # ADP's all-rank live-request count keeps its idle choice identical;
        # non-ADP Ray instead shares the next transport in the broadcast.
        # A benchmark schedule keeps the CPU transport throughout: without
        # attention DP, a rank that retires a timed-out request alone reaches
        # `idle` first, and the stage-vote request must still reach every rank.
        broadcast_kwargs = {
            "prefer_cpu":
            self.request_broadcaster.prefer_cpu_next if coordinate_ray_idle else
            idle or (self._benchmark_sweep and self.is_benchmark_disagg)
            or ray_transport
        }
        if coordinate_ray_idle:
            broadcast_kwargs["coordinate_idle"] = True
            broadcast_kwargs["idle_after_fetch"] = ray_wait_after_fetch
        if use_hint and new_requests_hint > 0:
            # Every rank agrees rank 0 holds requests: skip the count probe.
            broadcast_kwargs["known_nonempty"] = True
        new_requests = self.request_broadcaster.broadcast(
            new_requests, **broadcast_kwargs)
        if isinstance(waiting_queue, GenAdmissionWaitingQueue):
            if self._gen_admission.needs_clock:
                waiting_queue.set_now(self.request_broadcaster.rank0_now,
                                      self.request_broadcaster.rank0_aux)
            else:
                waiting_queue.set_now(time.monotonic())
        elif self._waiting_queue_needs_clock:
            cast(AgingPriorityWaitingQueue,
                 waiting_queue).set_now(self.request_broadcaster.rank0_now)

        # Validate and filter requests
        new_requests = self._handle_special_queue_items(new_requests)

        if (new_requests and self.dist.rank == 0 and self.dist.world_size > 1
                and (not self.enable_attention_dp or self.dist.pp_size > 1)):
            first_pp_dispatch = (
                self.enable_attention_dp and
                not self.executor_request_queue.has_dispatched_request_ids())
            self.executor_request_queue.mark_dispatched_request_ids(
                new_requests)
            if first_pp_dispatch:
                self._next_request_id_vote_time = (
                    time.monotonic() +
                    _PP_REQUEST_ID_RETIREMENT_POLL_INTERVAL_S)
        waiting_queue.add_requests(new_requests)
        if (idle and not new_requests and not self.control_requests
                and self.enable_iter_perf_stats):
            pending_stats_work = (self._stats_has_pending_work
                                  if self.enable_attention_dp else
                                  self._has_pending_iteration_stats_work())
            if not pending_stats_work:
                self._maybe_emit_quiescent_stats(engine_idle=True)

    def _with_pending_work_flag(
            self,
            payload: Optional[RankIterStatsPayload]) -> RankIterStatsPayload:
        """Attach this rank's current pending-work flag to the ADP payload."""
        if payload is None:
            payload = RankIterStatsPayload()
        payload.has_pending_work = self._has_pending_iteration_stats_work()
        return payload

    def _has_pending_iteration_stats_work(self) -> bool:
        """Include native KV sends, outstanding model batches and completions
        that wait for their record in idleness."""
        transfers = self.async_transfer_manager
        pending_batch = (not self._pp_ring_is_drained() if self.dist.pp_size > 1
                         else self.previous_batch is not None)
        return (pending_batch or bool(self.control_requests)
                or self._has_close_outs_pending_iter_stats
                or self._context_sends_pending
                or (transfers is not None
                    and transfers.has_any_inflight_requests()))

    def _plan_idle_heartbeat_wait(
        self, timeout: Optional[datetime.timedelta]
    ) -> Tuple[Optional[datetime.timedelta], Optional[Callable[[], float]]]:
        """Choose how rank 0 waits on the request queue while the engine is idle.

        An idle engine with iteration stats enabled publishes a heartbeat
        every IDLE_HEARTBEAT_PERIOD_S. Returning from the queue wait to do so
        would wake every rank through the request broadcast and run a full
        executor loop pass (with its collectives) per heartbeat. Instead rank
        0 stays parked on the queue for the caller's ``timeout`` and publishes
        the heartbeats locally from an ``idle_tick`` callback, so the other
        ranks stay parked in the broadcast probe.

        Rank 0 can do that alone because "every rank is idle with no pending
        work" only ends through a request or control item, and those only
        enter through rank 0's queue. The cases that need a loop pass first
        get a bounded wait and no callback:

        - Some rank still has pending work, so the engine is not reportable
          as idle yet. A loop pass is what harvests a pending model batch, so
          one runs at once; if work is still pending after it (a native KV
          send, a control request), the wait is one period.
        - Attention DP exports one row per DP rank, and rank 0 only has the
          peers' rows after an idle heartbeat went through the routing
          exchange. Snapshots still queued behind the one this pass exported
          drain one per pass, so those passes run at once. With nothing
          queued, the wait ends when the next heartbeat is due: every rank
          then queues a snapshot and the next pass fans it out. Later
          heartbeats repeat those rows.

        Args:
            timeout: The idle wait chosen without regard to heartbeats.

        Returns:
            The timeout to use and the ``idle_tick`` callback, if any.
        """
        if self.dist.rank != 0:
            # Only rank 0 waits on the queue.
            return timeout, None

        def at_most(wait: datetime.timedelta) -> datetime.timedelta:
            return wait if timeout is None else min(timeout, wait)

        period = datetime.timedelta(seconds=IDLE_HEARTBEAT_PERIOD_S)
        immediately = datetime.timedelta(0)
        pending_work = (self._stats_has_pending_work if self.enable_attention_dp
                        else self._has_pending_iteration_stats_work())
        if pending_work or self.control_requests:
            if self._idle_recheck_iter != self.iter_counter - 1:
                self._idle_recheck_iter = self.iter_counter
                return immediately, None
            return at_most(period), None
        if not self.enable_attention_dp:
            return timeout, self._idle_heartbeat_tick
        adp_stats = self._adp_iter_stats
        payload = adp_stats.next_payload()
        if payload is not None and payload.has_iter_stats:
            # Ranks that are not aligned yet settle nothing; do not spin.
            return (immediately if adp_stats.last_finalize_settled else
                    at_most(period)), None
        if adp_stats.last_idle_rank_states is not None:
            # This pass fanned out an idle heartbeat: the peers' rows are
            # current.
            activity_refresh = getattr(self, "_next_adp_activity_refresh",
                                       math.inf)
            if math.isfinite(activity_refresh):
                # One exchange at the next possible change, while the local
                # heartbeats continue without waking peers.
                remaining = max(0.0, activity_refresh - time.monotonic())
                timeout = at_most(datetime.timedelta(seconds=remaining))
            return timeout, self._idle_heartbeat_tick
        due = datetime.timedelta(
            seconds=max(0.0, self._next_idle_heartbeat_time - time.monotonic()))
        return at_most(due), None

    def _idle_heartbeat_tick(self) -> float:
        """Publish an idle heartbeat if one is due.

        Runs on rank 0 while it is parked on an empty request queue (see
        _plan_idle_heartbeat_wait). It does no inter-rank communication.

        Returns:
            Seconds until the next heartbeat is due.
        """
        remaining = self._next_idle_heartbeat_time - time.monotonic()
        if remaining > 0:
            return remaining
        stats = self._build_quiescent_stats()
        if self.enable_attention_dp:
            rows = self._adp_iter_stats.make_idle_heartbeat_rows(
                stats, self._stats_scheduler_mode())
        else:
            PyExecutor._publish_rank_observations(self)
            rows = [self._zero_duration_stats_row(stats)]
        self._publish_idle_heartbeat(rows)
        self._next_idle_heartbeat_time = (time.monotonic() +
                                          IDLE_HEARTBEAT_PERIOD_S)
        return IDLE_HEARTBEAT_PERIOD_S

    def _publish_idle_heartbeat(self, rows: Sequence[Union[str,
                                                           tuple]]) -> None:
        """Export idle-heartbeat rows in place of the previous heartbeat's.

        An idle engine repeats the same snapshot every period. Only the newest
        heartbeat is kept at the tail of the export buffer: the buffer is a
        bounded FIFO, so appending each one would evict measured records that
        a slow consumer has not read yet, and would grow without bound when
        the buffer is unbounded. Rows a consumer already took are not touched.

        Args:
            rows: The heartbeat's export rows (see _append_stats_rows).
        """
        if not rows:
            return
        self._queue_snapshot_counters = None
        with self.stats_lock:
            previous = self._idle_heartbeat_rows
            count = len(previous)
            if count and len(self.stats) >= count and all(
                    kept is row
                    for kept, row in zip(self.stats[-count:], previous)):
                del self.stats[-count:]
            for row in rows:
                if (not _stats_buffer_is_unbounded(self.max_stats_len)
                        and len(self.stats) > self.max_stats_len):
                    self.stats.pop(0)
                self.stats.append(row)
            kept_count = min(len(rows), len(self.stats))
            self._idle_heartbeat_rows = (list(self.stats[-kept_count:])
                                         if kept_count else [])

    def _export_adp_fanout(self, rows: List[str]) -> None:
        """Export the rows rank 0 fanned out for one attention-DP iteration."""
        adp_stats = self._adp_iter_stats
        if adp_stats.last_idle_rank_states is not None:
            self._publish_idle_heartbeat(rows)
        elif adp_stats.last_fanout_is_busy_queue_snapshot:
            self._append_queue_snapshot(rows,
                                        adp_stats.last_fanout_queued_counters)
        elif rows:
            # A queue snapshot can drop rank 0's row.
            self._append_stats_rows(
                rows, take_encoder_stats=adp_stats.last_fanout_has_rank0_row)

    def _append_queue_snapshot(self, rows: Sequence[Union[str, tuple]],
                               counters: tuple) -> None:
        """Export a busy engine's queue snapshot.

        Loops without a forward pass can spin far faster than a consumer
        reads, and every pass takes a snapshot. One that repeats the queued
        counters of the snapshot exported last, with no other row exported
        since, is dropped until IDLE_HEARTBEAT_PERIOD_S has passed, so repeats
        cannot evict measured records from the bounded export buffer. A
        changed snapshot is always exported.

        Args:
            rows: The snapshot's export rows (see _append_stats_rows).
            counters: The snapshot's queued counters; under attention DP
                every rank's, in rank order, so that a backlog moving between
                ranks is a change too.
        """
        if not rows:
            return
        now = time.monotonic()
        if (counters == self._queue_snapshot_counters
                and now < self._next_queue_snapshot_time):
            return
        self._append_stats_rows(rows, take_encoder_stats=False)
        # Set after the append, which clears it: any other exported row makes
        # the next snapshot the newest word on the queues again.
        self._queue_snapshot_counters = counters
        self._next_queue_snapshot_time = now + IDLE_HEARTBEAT_PERIOD_S

    def _build_quiescent_stats(self) -> IterationStats:
        """Snapshot the queues without inventing a completed forward pass."""
        return self._update_iter_stats(self._get_init_iter_stats(0, 0.0),
                                       0.0,
                                       0,
                                       ScheduledRequests(),
                                       0,
                                       consume_deltas=False)

    def _maybe_emit_quiescent_stats(self, *, engine_idle: bool) -> None:
        """Report queues without inventing a completed forward pass.

        ``engine_idle`` must come from the all-rank live-work decision, never
        from an empty local schedule. ADP retains the normal stats exchange
        so older measured iterations are finalized before these snapshots.
        """
        if not self.enable_iter_perf_stats or self.is_shutdown:
            return
        if self._quiescent_stats_iter == self.iter_counter:
            return
        if not engine_idle and self.iter_counter % self.iter_perf_stats_interval:
            return
        self._quiescent_stats_iter = self.iter_counter
        if (engine_idle and not self.enable_attention_dp
                and time.monotonic() < self._next_idle_heartbeat_time):
            # At most one idle heartbeat per period. This clock is rank-local,
            # so it must not gate ADP snapshots, which every rank has to queue
            # for the same iteration; rank 0 paces those through its idle wait
            # (see _plan_idle_heartbeat_wait).
            return
        stats = self._build_quiescent_stats()
        if engine_idle:
            self._next_idle_heartbeat_time = (time.monotonic() +
                                              IDLE_HEARTBEAT_PERIOD_S)
        if self.enable_attention_dp:
            self._adp_iter_stats.queue(stats,
                                       is_rank0=self.dist.rank == 0,
                                       kv_iter_stats=None,
                                       host_step_time_ms=0.0,
                                       prev_device_step_time_ms=0.0,
                                       gpu_forward_time_ms=0.0,
                                       is_queue_snapshot=True,
                                       idle_heartbeat=engine_idle)
        elif engine_idle:
            self._publish_idle_heartbeat([self._zero_duration_stats_row(stats)])
        else:
            ifb = stats.inflight_batching_stats
            if (ifb.num_queued_context_requests + ifb.num_queued_gen_requests):
                self._append_queue_snapshot(
                    [self._zero_duration_stats_row(stats)],
                    tuple(
                        getattr(ifb, name)
                        for name in RankIterStatsPayload._QUEUED_FIELDS))

    def _configure_overlap_prefetch(self, policy: OverlapPrefetch) -> None:
        """Use existing overlap slots only when running decodes keep their seats."""
        scheduler = self.scheduler
        reason = None
        if not isinstance(scheduler, KVCacheV2Scheduler):
            reason = "requires KVCacheV2Scheduler"
        elif self.max_beam_width != 1:
            reason = "beam search"
        elif scheduler.prioritizes_first_token_gen:
            reason = "first-token priority"
        elif self.is_benchmark_disagg:
            reason = "benchmark fill"
        elif self.dist.cp_size != 1:
            reason = "context parallelism"
        elif self._gen_preemption is not None:
            reason = "GEN preemption"
        elif not self.model_engine.enable_overlap_headroom:
            reason = "no overlap headroom"
        elif not transfer_window_bypass_eligible(
                self.kv_cache_transceiver, self.dist, self._is_kv_manager_v2):
            reason = "requires async Python KV transfers, PP1 and KV cache V2"

        self.disagg_gen_prefetch_requests = overlap_prefetch_slots(
            self.max_num_active_requests,
            self.enable_attention_dp,
            default_enabled=reason is None and policy.matches(
                self.model_engine.mapping, self.max_num_active_requests,
                self.kv_cache_manager.has_cache_tier_below_gpu),
            disabled_reason=reason,
            warn=self.dist.rank == 0
            and configured_disagg_role(self.llm_args) != "context")
        self._prefetch_in_headroom = self.disagg_gen_prefetch_requests > 0
        if self._prefetch_in_headroom:
            assert isinstance(scheduler, KVCacheV2Scheduler)
            scheduler.set_prefetch_batch_size(self.max_num_active_requests)

    def _get_request_admission_capacity(self) -> int:
        """Return the maximum number of distinct requests admitted at once."""
        if self.enable_attention_dp:
            return self.dist.tp_size * self.max_num_active_requests
        return (self.max_num_active_requests +
                getattr(self, "disagg_gen_prefetch_requests", 0))

    def _limit_prefetch_admission(
            self, waiting_queue: WaitingQueue,
            new_requests: List[RequestQueueItem],
            total_num_active_requests: int) -> List[RequestQueueItem]:
        """Admit only generation-only requests into the KV prefetch slots.

        Popped items (with their child requests) that fit within
        ``max_num_active_requests - total_num_active_requests`` use the
        regular slots. Later items use the prefetch slots and must be
        generation-only requests without child requests; the first item that
        is not, and everything after it, go back to the front of the waiting
        queue so FCFS order is kept.
        """
        regular = self.max_num_active_requests - total_num_active_requests
        cut = len(new_requests)
        used = 0
        for idx, item in enumerate(new_requests):
            used += 1 + len(item.child_req_ids or ())
            if used <= regular:
                continue
            if not _is_lone_generation_only(item):
                cut = idx
                break
        if cut < len(new_requests):
            waiting_queue.prepend_requests(new_requests[cut:])
        return new_requests[:cut]

    def _configure_benchmark_req_queues_size(self) -> None:
        """Configure scalar gating or a bounded, ordered benchmark schedule."""
        value = os.environ.get(BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME, "0")
        requested_stages = parse_benchmark_request_stages(value)
        self._benchmark_sweep = "," in value or "/" in value
        if self._benchmark_sweep and self.dist.pp_size > 1:
            raise ValueError(
                "Benchmark request stages require pipeline_parallel_size=1")
        admission_capacity = self._get_request_admission_capacity()
        self._benchmark_stages = [
            BenchmarkRequestStage(min(stage.fill_target, admission_capacity),
                                  stage.num_requests)
            for stage in requested_stages
        ]
        self._benchmark_stage_index = 0
        self._benchmark_stage_base_fetch = 0
        self._benchmark_stage_started = False
        self._benchmark_gate_rearm_pending = False
        self._benchmark_stage_draining = False
        self._benchmark_stage_idle_since: Optional[float] = None
        self._benchmark_stage_vote_requested = False
        self._benchmark_stage_vote_pending = False
        self.benchmark_req_queues_size = self._benchmark_stages[0].fill_target
        for index, (requested, effective) in enumerate(
                zip(requested_stages, self._benchmark_stages)):
            if requested.fill_target > effective.fill_target and self.dist.rank == 0:
                logger.warning(
                    f"[PyExecutor] {BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME} "
                    f"stage {index}: requested fill target {requested.fill_target} "
                    f"exceeds the executor request admission capacity {admission_capacity}; "
                    f"using effective fill target {effective.fill_target}.")

    def _check_benchmark_schedule_request(self,
                                          request: ExecutorRequest) -> None:
        """Reject n > 1 requests, which a request-counting schedule can't fit."""
        if (self._benchmark_sweep and self.is_benchmark_disagg
                and get_num_child_requests(request) > 0):
            raise ValueError(
                f"{BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME} schedules count "
                "requests and require n=1")

    def _benchmark_stage_fetched(self) -> int:
        """Count admitted requests relative to the current measurement."""
        return self.num_fetch_requests - self._benchmark_stage_base_fetch

    def _maybe_advance_benchmark_stage(self,
                                       total_num_live_requests: int) -> None:
        """Advance to the next stage once all ranks have drained this one.

        Rank 0 requests a vote once it has drained locally; the request
        reaches every rank through the request broadcast in the same
        iteration, so all ranks enter the allgather together and decode steps
        pay no collective.
        """
        if not self._benchmark_sweep or self.is_warmup or not self.is_benchmark_disagg:
            return
        if self._benchmark_stage_index == len(self._benchmark_stages):
            return
        if not self._benchmark_stage_started:
            self._benchmark_stage_started = True
            self._benchmark_stage_base_fetch = self.num_fetch_requests
            self._log_benchmark_stage("armed")
            return
        stage = self._benchmark_stages[self._benchmark_stage_index]
        self._benchmark_stage_draining = self._benchmark_stage_fetched(
        ) >= stage.num_requests
        if (self._benchmark_stage_draining or self._benchmark_fill_phase_active
                or total_num_live_requests != 0):
            self._benchmark_stage_idle_since = None
        elif self._benchmark_stage_idle_since is None:
            self._benchmark_stage_idle_since = time.monotonic()
        elif (time.monotonic() - self._benchmark_stage_idle_since
              > _BENCHMARK_STAGE_STALL_WARN_SECONDS):
            self._benchmark_stage_idle_since = float("inf")  # warn once
            if self.dist.rank == 0:
                logger.warning(
                    f"[BENCH-STAGE] index={self._benchmark_stage_index} "
                    f"stalled at {self._benchmark_stage_fetched()}/"
                    f"{stage.num_requests} requests")
        local_drained = (
            self._benchmark_stage_draining
            and not self._benchmark_fill_phase_active
            and total_num_live_requests == 0 and self.previous_batch is None
            and self.kv_cache_transceiver.check_gen_transfer_complete())
        if not self._benchmark_stage_vote_pending:
            if (local_drained and self.dist.rank == 0
                    and not self._benchmark_stage_vote_requested):
                self._benchmark_stage_vote_requested = True
                self.executor_request_queue.enqueue_benchmark_stage_vote_request(
                )
            if self._benchmark_stage_draining and total_num_live_requests == 0:
                time.sleep(0.001)  # the draining fetch does not block
            return
        self._benchmark_stage_vote_pending = False
        self._benchmark_stage_vote_requested = False
        status = self._allgather_model_parallel_status((int(local_drained), 0))
        if not all(item[0] for item in status):
            return
        self._log_benchmark_stage("drained")
        self._benchmark_stage_index += 1
        self._benchmark_stage_error = None
        self._benchmark_stage_draining = False
        self._benchmark_stage_base_fetch = self.num_fetch_requests
        if self._benchmark_stage_index == len(self._benchmark_stages):
            self._benchmark_fill_phase_active = False
            self._benchmark_gate_rearm_pending = False
            self._log_benchmark_stage("finished")
            return
        self.benchmark_req_queues_size = self._benchmark_stages[
            self._benchmark_stage_index].fill_target
        self._benchmark_fill_phase_active = True
        self._benchmark_gate_rearm_pending = True
        self._fill_admit_cap = 0
        self._benchmark_transfer_progress_global = False
        self._benchmark_fill_stall_since = None
        self._benchmark_completed_gen_transfer_ids.clear()
        self._benchmark_first_token_finished_ids.clear()
        self._log_benchmark_stage("armed")

    def _log_benchmark_stage(self, event: str) -> None:
        """Log a stage boundary on rank 0."""
        if self.dist.rank == 0:
            logger.info(f"[BENCH-STAGE] index={self._benchmark_stage_index} "
                        f"event={event} fill={self.benchmark_req_queues_size} "
                        f"admitted={self._benchmark_stage_fetched()}")

    def _apply_mm_encoder_admission(
            self, waiting_queue: WaitingQueue,
            new_requests: List[RequestQueueItem]) -> List[RequestQueueItem]:
        """Apply MM encoder item/token budgets to capacity-admitted requests.

        Active requests in local prefill consume this iteration's budget first.
        Queued generation-only requests use no encoder capacity.
        Chunked DEFAULT scheduling charges only the current chunk; EAGER
        also charges future items. New requests preserve waiting-queue FCFS
        order: once the head cannot make encoder progress, later requests
        are deferred and prepended to the waiting queue.
        """
        remaining_batch_slots = self.model_engine.encoder_batch_size
        remaining_tokens = self.model_engine.encoder_max_num_tokens

        def consume_pending(costs, pending_indices=None):
            nonlocal remaining_batch_slots, remaining_tokens
            if pending_indices is None:
                pending_indices = range(len(costs))
            progressed = False
            for item_idx in pending_indices:
                cost = costs[item_idx]
                if remaining_batch_slots == 0 or cost > remaining_tokens:
                    break
                remaining_batch_slots -= 1
                remaining_tokens -= cost
                progressed = True
            return progressed

        assert isinstance(self.scheduler, MultimodalScheduler)
        chunk_unit = (None if self.scheduler.prepares_future_items else
                      self.scheduler.context_chunk_unit_size)
        for request in self.active_requests:
            state = request.py_mm_encoder_state
            if state is None:
                continue
            pending_item_indices = get_mm_pending_items(request, chunk_unit)
            if pending_item_indices:
                consume_pending(state.encoder_token_lengths,
                                pending_item_indices)

        admitted = []
        deferred = []
        blocked = False
        for queue_item in new_requests:
            if blocked:
                deferred.append(queue_item)
                continue
            if (queue_item.request is None or queue_item.request.request_type
                    == RequestType.REQUEST_TYPE_GENERATION_ONLY):
                admitted.append(queue_item)
                continue
            mm_data = queue_item.request.py_multimodal_data
            try:
                item_metadata = (get_multimodal_item_metadata(mm_data)
                                 if isinstance(mm_data, dict) else None)
                if item_metadata is not None:
                    item_metadata.validate()
            except (TypeError, ValueError):
                # Admission only estimates capacity. Pass malformed requests
                # through so the normal request-scoped validation path can
                # report the error without terminating the executor loop or
                # blocking later FCFS entries behind an invalid request.
                admitted.append(queue_item)
                continue
            costs = (item_metadata.encoder_token_lengths
                     if item_metadata is not None else None)
            has_full_embedding = (isinstance(mm_data, dict)
                                  and mm_data.get("multimodal_embedding")
                                  is not None)
            if costs and any(cost > self.model_engine.encoder_max_num_tokens
                             for cost in costs):
                # Admit the invalid request so normal request validation can
                # return an error instead of leaving the FCFS queue blocked.
                admitted.append(queue_item)
                continue
            if costs and not has_full_embedding and not consume_pending(costs):
                blocked = True
                deferred.append(queue_item)
                continue
            admitted.append(queue_item)

        if deferred:
            waiting_queue.prepend_requests(deferred)
        return admitted

    def _pop_from_waiting_queue(
        self,
        waiting_queue: WaitingQueue,
        total_num_active_requests: int,
        all_rank_states: Optional[List[RankState]] = None
    ) -> Tuple[List[RequestQueueItem], Optional[_AdpRouting]]:
        """Pop requests and return the rank loads, cap and placement for ADP."""
        admission_capacity = self._get_request_admission_capacity()
        prefetch = getattr(self, "disagg_gen_prefetch_requests", 0)
        max_new_requests = admission_capacity - total_num_active_requests

        # Benchmark disagg fill-phase admission throttle (slow-start ramp).
        if (self.is_benchmark_disagg and self._benchmark_fill_phase_active
                and not self.is_warmup):
            if self._fill_admit_cap == 0:
                self._fill_admit_cap = self.dist.tp_size
            else:
                self._fill_admit_cap = min(self._fill_admit_cap * 2,
                                           admission_capacity)
            max_new_requests = min(max_new_requests, self._fill_admit_cap)

        if (self.is_benchmark_disagg and self._benchmark_sweep
                and not self.is_warmup
                and self._benchmark_stage_index < len(self._benchmark_stages)):
            remaining = (
                self._benchmark_stages[self._benchmark_stage_index].num_requests
                - self._benchmark_stage_fetched())
            max_new_requests = min(max_new_requests, remaining)

        if self.enable_attention_dp:
            # FIFO in warmup and the benchmark fill phase, where every request
            # must fit at once.
            kv_balance = not (self.is_warmup or
                              (self.is_benchmark_disagg
                               and self._benchmark_fill_phase_active))
            assert all_rank_states is not None
            queue = waiting_queue
            rank_states = all_rank_states
            rank_cap = self.max_num_active_requests
            if prefetch:
                # Fill regular seats before the router may place a prefetch on a full rank.
                max_new_requests = free_rank_slots(rank_states, rank_cap)
                if not max_new_requests and waiting_queue and _is_lone_generation_only(
                        waiting_queue.peek_request()):
                    queue = _GenerationOnlyRun(waiting_queue)
                    rank_cap += prefetch
                    # Retiring requests still own overlap slots on their ranks.
                    rank_states = [
                        dataclasses.replace(
                            state,
                            num_active_requests=state.num_active_requests +
                            min(state.num_retiring_requests, prefetch))
                        for state in all_rank_states
                    ]
                    max_new_requests = free_rank_slots(rank_states, rank_cap)
            new_requests, placement = self.adp_router.pop_requests(
                queue,
                rank_states,
                max_new_requests,
                rank_cap,
                kv_balance=kv_balance)
            return new_requests, _AdpRouting(rank_states, rank_cap, placement)
        mm_admission = getattr(self, "_mm_encoder_item_scheduling_enabled",
                               False)
        if prefetch and self._prefetch_in_headroom:
            retiring = len(self.active_requests) - total_num_active_requests
            max_new_requests -= min(prefetch, max(0, retiring))
        # The KV prefetch limit and the multimodal encoder admission may put
        # popped requests back, so they report admissions themselves.
        new_requests = get_from_waiting_queue(
            waiting_queue,
            max_new_requests,
            enable_attention_dp=False,
            max_num_active_requests=self.max_num_active_requests,
            mark_admitted=not (mm_admission or prefetch > 0))
        if new_requests and prefetch > 0:
            new_requests = self._limit_prefetch_admission(
                waiting_queue, new_requests, total_num_active_requests)
        if not mm_admission:
            if prefetch > 0:
                waiting_queue.mark_admitted(new_requests)
            return new_requests, None
        # Deferred requests go back with their arrival order, so only the rest are admitted.
        admitted = (self._apply_mm_encoder_admission(
            waiting_queue, new_requests) if new_requests else [])
        waiting_queue.mark_admitted(admitted)
        return admitted, None

    def _publish_adp_iter_stats(self, all_rank_states: List[RankState],
                                idle_wait_follows: bool) -> None:
        """Append the iteration stats rows the rank-state exchange completes.

        Each exchange carries one iteration, and an iteration that only rank 0
        queued (requests finished at their first token run no batch) is fanned
        out on the exchange after the one that carried it. Before an idle
        wait, which would put those exchanges off until the next request
        arrives, exchange again until the TP group's first rank has nothing
        pending. The ranks of a TP group derive that from the same gathered
        states, so they exchange the same number of times. Under helix CP the
        other TP groups may need a different number, so these exchanges stay
        inside the TP group.

        Args:
            all_rank_states: Rank states this iteration's exchange gathered.
            idle_wait_follows: Whether the fleet has no live or waiting request.
        """
        while True:
            self._publish_rank_observations(all_rank_states)
            self._export_adp_fanout(
                self._adp_iter_stats.finalize(
                    all_rank_states,
                    is_rank0=self.dist.rank == 0,
                    scheduler_mode=self._stats_scheduler_mode()))
            if not (idle_wait_follows
                    and ADPIterStatsBuffer.rank0_sent_payload(all_rank_states)):
                return
            all_rank_states = self.adp_router.gather_iter_stats(
                self._adp_iter_stats.payload_for_exchange())
            if not ADPIterStatsBuffer.rank0_sent_payload(all_rank_states):
                # Nothing is left to fan out, and finalize() would only
                # forget what the last fanout was: the idle wait is planned
                # from it (see _plan_idle_heartbeat_wait).
                self._publish_rank_observations(all_rank_states)
                return

    def _exchange_pp_request_id_releases(self) -> None:
        """Forward retirements only after every stage of this DP lane finishes."""
        local_releases = list(self._pending_pp_request_id_releases)
        releases_by_pp = self.dist.pp_allgather(local_releases)
        self._pending_pp_request_id_releases.clear()
        for pp_rank, releases in enumerate(releases_by_pp):
            for release in releases:
                retired = self._pp_retired_request_ids.setdefault(
                    release, set())
                retired.add(pp_rank)
                if len(retired) == self.dist.pp_size:
                    if self.dist.mapping.pp_rank == 0:
                        self._pending_request_id_releases.append(release)
                    del self._pp_retired_request_ids[release]

    def _exchange_cp_request_id_releases(self) -> None:
        """Forward a retirement only after every owning replica has freed it."""
        if self.enable_attention_dp:
            if self.dist.cp_size == 1:
                return
            releases_by_cp = self.adp_router.take_cp_request_id_releases(
                tuple(self._pending_request_id_releases))
            num_owners = self.dist.cp_size
        else:
            if self.dist.world_size == 1:
                return
            releases_by_cp = self.dist.allgather(
                list(self._pending_request_id_releases))
            num_owners = self.dist.world_size
        if not any(releases_by_cp):
            return
        self._pending_request_id_releases.clear()
        if self.enable_attention_dp and self.dist.mapping.cp_rank != 0:
            return
        for owner_rank, releases in enumerate(releases_by_cp):
            for release in releases:
                retired = self._cp_retired_request_ids.setdefault(
                    release, set())
                retired.add(owner_rank)
                if len(retired) == num_owners:
                    self._cp_ready_request_id_releases.append(release)
                    del self._cp_retired_request_ids[release]

    def _gen_transfer_batch_full(self) -> bool:
        """Only a full resident decode batch can defer an idle receive poll."""
        generating = LlmRequestState.GENERATION_IN_PROGRESS.value
        resident = self.kv_cache_manager.is_request_active
        # Connector loads share the transfer state and may have no context parameters.
        # A generation-first receive can finish on arrival even without a free seat.
        if any(req.is_disagg_generation_transmission_in_progress
               for req in self.active_requests):
            return False
        return sum(
            1 for req in self.active_requests if req.state_value == generating
            and resident(req.py_request_id)) >= self.max_num_active_requests

    @nvtx_range("_fetch_new_requests")
    def _fetch_new_requests(
            self, waiting_queue: WaitingQueue,
            active_requests: List[LlmRequest]) -> List[LlmRequest]:
        """Fetch new requests and return LlmRequests ready for execution."""
        # 1. Gather rank states and calculate total_num_active_requests
        load_sample = self._kv_load_tracker.begin_step(active_requests,
                                                       self.enable_attention_dp,
                                                       self._kv_cache_capacity)

        replica_retirement_pending = False
        if self.enable_attention_dp:
            root_dispatched_request_id = (
                self.dist.pp_size > 1 and self.dist.rank == 0
                and self.executor_request_queue.has_dispatched_request_ids())
            if self.dist.pp_size > 1:
                replica_retirement_pending = bool(
                    self._pending_pp_request_id_releases
                    or self._pp_retired_request_ids)
            # NOTE: gather_all_rank_states is called here (before step 3)
            # because _pop_from_waiting_queue needs the rank states
            # from the allgather result. Moving it to step 5 would require an
            # extra allgather. When introducing new router implementations
            # (e.g. KV-cache-aware) that need new_requests to gather additional
            # info, the allgather position may need to be revisited.

            # The rank-state allgather is always required for ADP routing.
            # When iteration stats are enabled, piggyback this rank's oldest
            # pending payload and use the gathered states below to fan out or
            # clear stats once every rank is aligned.
            # Stash contract (enable_packed_sync): the loop-head packed
            # exchange may already have gathered this pass's states; use them
            # if present (and consume the stash), otherwise gather here. The
            # packed exchange is off under conditional attention DP and with a
            # KV connector (see _resolve_packed_sync_enabled), so those modes
            # always gather here.
            all_rank_states = getattr(self, "_prefetched_rank_states", None)
            self._prefetched_rank_states = None
            if all_rank_states is None:
                iter_stats_payload = (
                    self._adp_iter_stats.payload_for_exchange()
                    if self.enable_iter_perf_stats else None)
                if self.enable_iter_perf_stats:
                    iter_stats_payload = self._with_pending_work_flag(
                        iter_stats_payload)
                if load_sample:
                    if iter_stats_payload is None:
                        iter_stats_payload = RankIterStatsPayload()
                    iter_stats_payload.kv_used_blocks = load_sample[
                        "usedKvBlocks"]
                    iter_stats_payload.kv_total_blocks = load_sample[
                        "totalKvBlocks"]
                    iter_stats_payload.kv_load_timestamp_ns = load_sample[
                        "timestampUnixNanos"]
                # Piggyback rank 0's pending-request count on the same
                # allgather so _fetch_and_enqueue_requests can skip the
                # request-count probe broadcast (or the whole fetch) on the
                # busy path. The snapshot is a lower bound: only this thread
                # drains the queue, so it can only grow before the drain.
                num_pending_new_requests = 0
                if self._fetch_hint_enabled and self.dist.rank == 0:
                    num_pending_new_requests = (
                        len(self.request_accumulated) +
                        self.executor_request_queue.get_request_queue_size())
                remote_tail_adp = getattr(self, "_enable_remote_tail_adp",
                                          False)
                context_ids, generation_ids = (
                    self._snapshot_remote_tail_phase_work(active_requests)
                    if remote_tail_adp else (frozenset(), frozenset()))
                connector_error: Optional[str] = None
                connector_pending = 0
                if self._kv_connector_moves_kv:
                    try:
                        self._kv_connector_terminate_requests(synchronize=False)
                    except Exception as exc:
                        connector_error = f"{type(exc).__name__}: {exc}"
                    connector_pending = len(self.kv_connector_manager.
                                            get_pending_transfer_requests())
                    connector_pending += len(
                        self._pending_response_terminations)
                all_rank_states = self.adp_router.gather_all_rank_states(
                    active_requests,
                    iter_stats_payload=iter_stats_payload,
                    num_connector_transfers=connector_pending,
                    connector_poll_failed=connector_error is not None,
                    forward_work=(len(context_ids), len(generation_ids))
                    if remote_tail_adp else None,
                    num_pending_new_requests=num_pending_new_requests,
                    include_kv_cache_load=self._kv_load_tracker.enabled,
                    iter_stats_enabled=self.enable_iter_perf_stats,
                    num_pending_request_id_releases=int(
                        replica_retirement_pending) +
                    int(root_dispatched_request_id) +
                    len(self._pending_request_id_releases) +
                    len(self._cp_ready_request_id_releases) +
                    len(self._overlap_deferred_request_id_releases) +
                    (len(self._cp_retired_request_ids)
                     if self.dist.cp_size > 1 else 0),
                    local_request_id_releases=(tuple(
                        self._pending_request_id_releases) if self.dist.cp_size
                                               > 1 else ()),
                    num_retiring_request_id_holds=int(
                        not active_requests
                        and bool(self._overlap_request_id_holds)))
                if remote_tail_adp:
                    self._select_remote_tail_phase(all_rank_states, context_ids,
                                                   generation_ids)
            else:
                connector_error = None
            self._exchange_cp_request_id_releases()
            if self.enable_iter_perf_stats:
                self._stats_has_pending_work = any(
                    state.iter_stats.has_pending_work
                    for state in all_rank_states)
            self._kv_connector_has_pending = any(s.num_connector_transfers
                                                 for s in all_rank_states)
            # Reuse the routing exchange to skip deadline/control voting when
            # the fleet has no transfers. New work is checked by start_batch;
            # async saves enter this snapshot on the following iteration.
            if self._kv_connector_has_pending or any(s.connector_poll_failed
                                                     for s in all_rank_states):
                self._kv_connector_sync_status(False, connector_error)
            else:
                self._kv_connector_deadlines.clear()
            if self._kv_load_tracker.enabled and self.dist.rank == 0:
                self._kv_load_tracker.record_rank_states(all_rank_states)
            total_num_active_requests = sum(s.num_active_requests
                                            for s in all_rank_states)
            total_num_live_requests = total_num_active_requests + sum(
                s.num_retiring_requests for s in all_rank_states)
            if self.enable_iter_perf_stats:
                # With no live or waiting request, the fetch below waits for
                # the next one.
                self._publish_adp_iter_stats(
                    all_rank_states,
                    idle_wait_follows=(total_num_live_requests == 0
                                       and len(waiting_queue) == 0))
            new_requests_hint = None
            if self._fetch_hint_enabled:
                # RankState.rank is the TP rank; with the hint enabled the TP
                # group spans the whole world, so TP rank 0 is global rank 0.
                new_requests_hint = next(
                    (s.num_pending_new_requests
                     for s in all_rank_states if s.rank == 0), None)
        else:
            if self.dist.world_size > 1:
                replica_retirement_pending = bool(
                    self._pending_request_id_releases
                    or self._cp_retired_request_ids)
            total_num_live_requests = len(active_requests)
            total_num_active_requests = total_num_live_requests
            if self.adp_router.exclude_retiring_requests:
                # Retiring requests hold a seat from the overlap headroom, not
                # one that admission hands out (see
                # should_enable_overlap_headroom). They still count as live.
                # A retiring context-and-generation request keeps its seat:
                # its last response is sent after the next forward.
                total_num_active_requests -= sum(
                    1 for req in active_requests
                    if is_retiring_request(req) and req.llm_request_type !=
                    LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION)
            all_rank_states = None
            new_requests_hint = None

        if self.kv_cache_transceiver is not None:
            self._maybe_advance_benchmark_stage(total_num_live_requests)

        # 2. Fetch and enqueue to waiting queue
        retiring_only = False
        wait_for_request_id_vote = False
        if self.enable_attention_dp:
            votes_pending = any(state.num_pending_request_id_releases
                                for state in all_rank_states)
            retiring_only = (not total_num_active_requests
                             and bool(total_num_live_requests))
            pending_request_id_releases = votes_pending or retiring_only
            request_id_vote_needed = False
            if self.dist.pp_size > 1 and self.dist.rank == 0:
                request_id_vote_needed = bool(
                    self._pending_pp_request_id_releases
                    or (root_dispatched_request_id and time.monotonic()
                        >= getattr(self, '_next_request_id_vote_time', 0.0)))
        else:
            root_has_unfinished_id = (
                self.dist.world_size > 1 and self.dist.rank == 0
                and not total_num_live_requests and not len(waiting_queue)
                and not self.control_requests
                and not self._num_inflight_kv_transfers()
                and not self._has_pending_connector_transfers()
                and self.executor_request_queue.has_dispatched_request_ids())
            pending_request_id_releases = replica_retirement_pending or bool(
                self._overlap_deferred_request_id_releases) or bool(
                    self._overlap_request_id_holds) or root_has_unfinished_id
            request_id_vote_needed = (
                self.dist.world_size > 1 and self.dist.rank == 0 and bool(
                    self._pending_request_id_releases or
                    ((root_has_unfinished_id or self._cp_retired_request_ids)
                     and time.monotonic() >= getattr(
                         self, '_next_request_id_vote_time', 0.0))))
            wait_for_request_id_vote = bool(
                self.dist.world_size > 1 and self.dist.pp_size == 1
                and self.dist.rank == 0 and not total_num_live_requests
                and not waiting_queue and self._cp_retired_request_ids
                and not self.canceled_req_ids and not self.is_shutdown
                and not self._pending_request_id_releases
                and not self._overlap_deferred_request_id_releases
                and not self._overlap_request_id_holds)
        self._fetch_and_enqueue_requests(
            waiting_queue,
            total_num_live_requests,
            new_requests_hint=new_requests_hint,
            pending_request_id_releases=pending_request_id_releases,
            request_id_vote_needed=request_id_vote_needed,
            wait_for_request_id_vote=wait_for_request_id_vote,
            skip_batch_fill=retiring_only and not waiting_queue)
        self._cancel_queued_requests(waiting_queue)

        # 2b. GEN slot preemption: resume paused requests, then pause running
        # ones for at-risk waiting requests.
        preemption = getattr(self, "_gen_preemption", None)
        if preemption is not None:
            total_num_active_requests = preemption.step(
                active_requests, self.request_broadcaster.rank0_now,
                self._get_request_admission_capacity(),
                total_num_active_requests, waiting_queue)
            scheduler = cast(KVCacheV2Scheduler,
                             get_llm_scheduler(self.scheduler))
            scheduler.set_gen_paused_ids(preemption.paused_ids,
                                         preemption.resumed_ids)
            if self.dist.rank == 0:
                preemption.maybe_log()

        # 3. Pop requests from waiting queue
        new_requests, routing = self._pop_from_waiting_queue(
            waiting_queue, total_num_active_requests, all_rank_states)

        # 4. Update performance metrics (before DP scheduling to clear all start_times)
        if self.enable_iter_perf_stats and self.dist.rank == 0:
            self._update_new_active_requests_queue_latency(new_requests)

        # 5. Update total fetch counter (used by benchmark disagg gating)
        self.num_fetch_requests += len(new_requests)

        # 6. Schedule requests across ranks (DP only)
        if self.enable_attention_dp:
            if getattr(self, "_mm_encoder_collective", False):
                self._open_mm_encoder_step_for(new_requests)
            # Symmetric skip — after _pop_from_waiting_queue all ranks see identical new_requests.
            if new_requests:
                self.adp_router.gather_prefix_matches(new_requests)

            assert routing is not None
            all_ranks_new_requests, self.expected_num_active_requests = \
                self.adp_router.route_requests(
                    routing.rank_states, new_requests,
                    routing.rank_cap, placement=routing.placement)
            self.request_broadcaster.deliver_prompts(all_ranks_new_requests)
            new_requests_cur_rank = all_ranks_new_requests[self.dist.tp_rank]

            all_new_flat = [
                req for reqs in all_ranks_new_requests.values() for req in reqs
            ]
            if not self._enable_non_overlap_adp_forward_intent:
                self._update_adp_dummy_role(all_new_flat)

            # Update per-rank counter for DP
            self.num_fetch_requests_cur_rank += len(new_requests_cur_rank)

            new_requests = new_requests_cur_rank

        if getattr(self, "_is_kv_manager_v2", False) and new_requests:
            num_domains = getattr(self.kv_cache_manager, "num_locality_domains",
                                  1)
            multi_domain_reuse = (isinstance(num_domains, int)
                                  and num_domains > 1
                                  and getattr(self.kv_cache_manager,
                                              "enable_block_reuse", False))
            for req_item in new_requests:
                if req_item.is_normal_request:
                    request = req_item.request
                    input_tokens = None
                    if multi_domain_reuse:
                        delivered = getattr(req_item, "prompt_token_ids", None)
                        if isinstance(delivered, np.ndarray):
                            input_tokens = delivered
                        else:
                            get_arr = getattr(request,
                                              "get_input_token_ids_array", None)
                            arr = get_arr() if callable(get_arr) else None
                            input_tokens = (arr if isinstance(
                                arr, np.ndarray) else getattr(
                                    request, "input_token_ids", None))
                    lora_config = getattr(request, "lora_config", None)
                    req_item.locality_domain_id = (
                        self.kv_cache_manager.pick_locality_domain(
                            input_tokens, lora_config.task_id
                            if lora_config is not None else None,
                            getattr(request, "cache_salt", None)))

        # 7. Merge requests
        if self._kv_load_tracker.enabled and new_requests:
            self._kv_load_tracker.idle_sampled = False
        new_requests = self._stage_postlaunch_items(new_requests)
        admitted_requests = merge_requests(
            new_requests,
            cp_config=self.dist.cp_config,
            cp_rank=self.dist.cp_rank,
            cp_size=self.dist.cp_size,
            exclude_last_generation_logits=self.
            _should_exclude_last_generation_logits(),
            is_disagg=self.kv_cache_transceiver is not None,
            track_unique_tokens=self.track_unique_tokens,
            vocab_size=self._num_embeddings,
        )
        activity = getattr(self, "_conversation_activity", None)
        if activity is not None and admitted_requests:
            now = time.monotonic()
            for request in admitted_requests:
                if not request.is_child and activity.observe_admission(
                        request, now):
                    self._conversation_activity_capture_time = -math.inf
        return admitted_requests

    def _cancel_queued_requests(self, waiting_queue: WaitingQueue) -> None:
        """Finish cancelled queued requests before admission or rank placement.

        Every fetch runs this before admission, so it is the only place a
        queued entry leaves the queue on cancellation, for every request type.
        Entries already activated remain on the active-request cancellation
        path. Raw entries hold no model, KV, transfer or KV-connector state
        (connectors first see a request at allocation), so only a terminal
        response is emitted, not resource teardown.

        Args:
            waiting_queue: Replicated queue of accepted, unactivated requests.
        """
        if not self.canceled_req_ids:
            return
        # A cancellation held across fetches (a deferred connector load) must
        # not rescan the queue each fetch: walk it only when one is queued.
        cancelled_ids = waiting_queue.queued_load.queued(self.canceled_req_ids)
        if not cancelled_ids:
            return
        cancelled_items = [
            item for item in waiting_queue
            if item.id in cancelled_ids and item.request is not None
        ]
        if not cancelled_items:
            return
        handled_ids = {item.id for item in cancelled_items}
        waiting_queue.remove_by_ids(handled_ids)
        self.canceled_req_ids[:] = [
            req_id for req_id in self.canceled_req_ids
            if req_id not in handled_ids
        ]
        if self.dist.rank == 0:
            # Discard parent/child timing records without counting admission.
            self.executor_request_queue.calculate_queue_latency(
                cancelled_items, time.time())

        # Before ADP placement every rank owns the same raw queue. Contribute
        # one copy to the existing response gather, including empty peer lists.
        emit_response = self.dist.rank == 0 or (self.gather_all_responses and
                                                not self.enable_attention_dp)
        responses = []
        for item in cancelled_items if emit_response else ():
            raw = item.request
            assert raw is not None  # filtered above
            inputs = ExecutorRequest.adapt(raw).inputs
            # Reuse native beam/sequence completion and result serialization,
            # without activation or copying multimodal/LoRA execution inputs.
            request = LlmRequest(
                request_id=item.id,
                max_new_tokens=raw.max_tokens,
                input_tokens=raw.get_input_token_ids_array(),
                sampling_config=raw.sampling_config,
                is_streaming=raw.streaming,
                draft_tokens=None,
                exclude_input_from_output=raw.output_config.
                exclude_input_from_output,
                client_id=raw.client_id
                if raw.client_id is not None else item.id,
                llm_request_type=REQUEST_TYPE_MAPPING[raw.request_type],
                return_perf_metrics=raw.output_config.return_perf_metrics,
                arrival_time=inputs.arrival_time,
            )
            for child_id in item.child_req_ids or ():
                request.create_child_request(child_id)
            for sequence in (request, *request.child_requests):
                sequence.finish_by_reason(FinishReason.CANCELLED)
                response = sequence.create_response()
                if response is not None:
                    responses.append((item.id, response))
        # This replicated pre-admission boundary also runs on idle PP passes;
        # do not wait for a model batch or flush unrelated resource teardown.
        self._enqueue_responses(responses)
        if self.dist.rank == 0 or self.gather_all_responses:
            for req_id in handled_ids:
                self._response_channel.release(req_id)
        if self.dist.rank == 0:
            for item in cancelled_items:
                self._release_request_id_on_admitting_rank(item.id, None)
                for child_id in item.child_req_ids or ():
                    self._release_request_id_on_admitting_rank(
                        child_id, item.id)

    def _handle_special_queue_items(
            self,
            new_requests: List[RequestQueueItem]) -> List[RequestQueueItem]:
        """Handle special signals."""
        accepted_new_requests = []
        finished_prefix_load_ids = []
        pending_cancellations = list(self.canceled_req_ids)
        pending_cancel_ids = set(pending_cancellations)
        cancellation_cutoffs = {}
        staged_request_ids = None
        context_targets: dict[str, set[int]] | None = None
        for idx, req_item in enumerate(new_requests):
            if req_item.is_prefix_load_completion_request:
                finished_prefix_load_ids.extend(
                    req_item.finished_prefix_load_ids)
            elif req_item.is_shutdown_request:
                # Response waiters wait for a response or for shutdown, and an
                # empty response batch does not wake them, so wake them here.
                mark_shutdown(self, getattr(self, "_response_channel", None))
                break
            elif req_item.is_canceled_request:
                token = req_item.cancel_context_token
                if token is not None:
                    if context_targets is None:
                        context_targets = self._context_cancellation_targets(
                            itertools.chain(self.waiting_queue,
                                            accepted_new_requests))
                    token_request_ids = sorted(context_targets.get(token, ()))
                    pending_cancellations.extend(token_request_ids)
                    pending_cancel_ids.update(token_request_ids)
                elif req_item.cancel_context_client_id is None:
                    if req_item.cancel_admission_id is not None:
                        pending_cancellations.append(req_item.id)
                        pending_cancel_ids.add(req_item.id)
                else:
                    # Never reinterpret a client ID as an executor ID. A late
                    # abort applies only to its still-retained CTX transfer.
                    transfers = getattr(self, "async_transfer_manager", None)
                    if transfers is not None:
                        for req in transfers.requests_in_transfer().values():
                            if (req.py_client_id
                                    == req_item.cancel_context_client_id
                                    and self.disagg.
                                    supports_logical_context_cancellation(req)):
                                request_id = (req.parent_request_id
                                              if req.is_child else
                                              req.py_request_id)
                                pending_cancellations.append(request_id)
                                pending_cancel_ids.add(request_id)
            elif req_item.is_control_request:
                self.control_requests.append(req_item)
                if self.dist.rank == 0:
                    self.request_accumulated.extend(new_requests[idx + 1:])
                break
            elif req_item.is_profile_start_request:
                # Broadcasted from rank 0 via RequestBroadcaster; apply
                # on this rank so every PyExecutor has the same
                # profile_start_iters / pending markers.  Idempotent on
                # rank 0 (start_profile already applied locally).
                self._apply_profile_start_config(req_item.profile_config or {})
            elif req_item.is_profile_stop_request:
                self._apply_profile_stop_config()
            elif req_item.is_benchmark_stage_vote_request:
                self._benchmark_stage_vote_pending = True
            elif req_item.is_request_id_retirement_vote_request:
                if self.enable_attention_dp:
                    self._exchange_pp_request_id_releases()
                else:
                    self._exchange_cp_request_id_releases()
                    for request_id, parent_id in self._cp_ready_request_id_releases:
                        if self.dist.rank == 0:
                            self._release_request_id_on_admitting_rank(
                                request_id, parent_id)
                    self._cp_ready_request_id_releases.clear()
            else:
                if (req_item.is_normal_request and self.gather_all_responses
                        and self.dist.rank != 0):
                    if staged_request_ids is None:
                        staged_request_ids = {
                            response.request_id
                            for _, response, _ in (self._staged_responses or ())
                            if type(response) is LlmResponse
                        }
                    if req_item.id in staged_request_ids:
                        self._flush_staged_responses()
                        staged_request_ids.clear()
                    self._response_channel.retire(req_item.id)
                if req_item.is_normal_request and req_item.id in pending_cancel_ids:
                    cancellation_cutoffs[req_item.id] = len(
                        pending_cancellations)
                    pending_cancel_ids.remove(req_item.id)
                accepted_new_requests.append(req_item)
                if context_targets is not None:
                    # Later submissions only become visible to later cancels.
                    _index_queued_context_request(context_targets, req_item)

        self.canceled_req_ids[:] = [
            request_id for index, request_id in enumerate(pending_cancellations)
            if index >= cancellation_cutoffs.get(request_id, 0)
        ]
        if finished_prefix_load_ids:
            self._defer_connector_load_cancellations()
            self.kv_connector_manager.finish_prefix_loads(
                finished_prefix_load_ids)
        return accepted_new_requests

    def _context_cancellation_targets(
            self,
            queued_requests: Iterable[RequestQueueItem]) -> dict[str, set[int]]:
        """Map context tokens to existing work on this side of a control barrier.

        Args:
            queued_requests: Unscheduled requests already visible to cancellation.

        Returns:
            Executor identities keyed by the exact context cancellation token.
        """
        targets: dict[str, set[int]] = {}
        for item in queued_requests:
            _index_queued_context_request(targets, item)
        transfers = self.async_transfer_manager.requests_in_transfer().values()
        for req in itertools.chain(self.active_requests, transfers):
            token = getattr(req.py_disaggregated_params,
                            "context_cancellation_token", None)
            if token is not None and self.supports_logical_context_cancellation(
                    req):
                targets.setdefault(token,
                                   set()).add(req.parent_request_id if req.
                                              is_child else req.py_request_id)
        return targets

    def _update_new_active_requests_queue_latency(
            self, new_requests: List[RequestQueueItem]):
        """Update queue latency metrics for new requests."""
        now = time.time()
        latency = self.executor_request_queue.calculate_queue_latency(
            new_requests, now)
        self.new_active_requests_queue_latency_ms += latency

    def _get_new_active_requests_queue_latency(self) -> float:
        return self.new_active_requests_queue_latency_ms

    def _should_exclude_last_generation_logits(self) -> bool:
        return self.should_exclude_last_generation_logits

    def _respond_if_invalid(self, request: LlmRequest,
                            failed_children: Set[int]) -> bool:
        """Immediately fail invalid request.

        Return True if invalid request was encountered and
        handled. A failed parent fails its child sequences with it; their
        ids go in ``failed_children`` so that they are skipped when met.
        """
        if id(request) in failed_children:
            return True
        try:
            self._validate_request(request)
            if (self._mm_encoder_item_scheduling_enabled
                    and not request.is_generation_only_request):
                initialize_multimodal_encoder_request(
                    request,
                    max_num_tokens=self.model_engine.encoder_max_num_tokens,
                    max_output_bytes=self.model_engine.
                    mm_encoder_output_budget_bytes,
                    bytes_per_encoder_embedding=(
                        self.model_engine.bytes_per_mm_encoder_embedding),
                    context_chunk_unit_size=getattr(self.scheduler,
                                                    "context_chunk_unit_size",
                                                    None))
            return False
        except Exception as e:
            failed_children.update(map(id, request.child_requests))
            self._handle_errors(str(e),
                                requests=[request, *request.child_requests],
                                charge_budget=False)
            return True

    def _fetch_and_activate_new_requests(self) -> List[LlmRequest]:
        # Children of failed parents, by identity; they follow their parent.
        failed_children = set()
        new_requests_cur_rank = self._fetch_new_requests(
            self.waiting_queue, self.active_requests)
        if self._benchmark_stage_error is not None and new_requests_cur_rank:
            self._handle_errors(self._benchmark_stage_error,
                                requests=new_requests_cur_rank,
                                charge_budget=False)
            return []

        validated_requests = [
            request for request in new_requests_cur_rank
            if not self._respond_if_invalid(request, failed_children)
        ]

        self.active_requests.extend(validated_requests)
        if self._postlaunch_items and (self.is_shutdown
                                       or self.control_requests):
            # Shutdown and control requests read active_requests right after
            # this fetch; activate staged requests now so they see them.
            validated_requests.extend(self._build_staged_requests())
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            with disagg_diagnostics.suppress_diagnostic_errors():
                for request in validated_requests:
                    if not request.is_disagg_generation_init_state:
                        continue
                    prompt_tokens = getattr(request, "total_input_len_cp", None)
                    if prompt_tokens is None:
                        prompt_tokens = request.prompt_len
                    disagg_diagnostics.emit_request_event(
                        "gen_ingress",
                        request,
                        side="gen",
                        rank=self.global_rank,
                        dist=self.dist,
                        prompt_tokens=prompt_tokens,
                        state=request.state.name,
                    )
        return validated_requests

    def _add_kv_cache_events(self):
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        # Flush iteration events at each iteration to ensure that events have enough time
        # to be transferred to main thread when user needs them.
        kv_cache_manager.flush_iteration_events()

    def _balance_adp_requests(self, context_requests: list[LlmRequest],
                              generation_requests: list[LlmRequest]):
        balanced_context_requests = context_requests
        num_scheduled_context_requests = len(context_requests)
        num_scheduled_generation_requests = len(generation_requests)
        # The low-occupancy test below asks how much real decode work the least
        # busy rank has, and an attention-DP pad dummy is not decode work: a
        # rank that is padded holds one generation request and no useful work.
        # The count above keeps counting the scheduled batch, because the
        # predicates built from it are about batch occupancy, not usefulness.
        num_real_generation_requests = sum(1 for req in generation_requests
                                           if not req.is_attention_dp_dummy)
        num_scheduled_tokens = sum([
            req.get_num_tokens(0) if isinstance(req, LlmRequest) else len(
                req.get_tokens(0)) for req in context_requests
        ]) + num_scheduled_generation_requests
        # Note: We use tp_allgather instead of tp_cp_allgather because we want to
        # balance the requests across DP ranks; not CP ranks within those DP ranks.
        responses_list = self.dist.tp_allgather_int64([
            num_scheduled_context_requests, num_scheduled_generation_requests,
            num_scheduled_tokens, num_real_generation_requests
        ]).tolist()
        all_ranks_num_real_generation_requests = [
            response[3] for response in responses_list
        ]
        all_ranks_num_scheduled_context_requests = [
            response[0] for response in responses_list
        ]
        all_ranks_num_scheduled_generation_requests = [
            response[1] for response in responses_list
        ]
        all_ranks_have_free_ctx_slots = all([
            num_gen < self.max_batch_size
            for num_gen in all_ranks_num_scheduled_generation_requests
        ])
        all_ranks_have_ctx_requests = all([
            num_ctx > 0 for num_ctx in all_ranks_num_scheduled_context_requests
        ])
        all_ranks_have_gen_requests = all([
            num_gen > 0
            for num_gen in all_ranks_num_scheduled_generation_requests
        ])

        if self.attention_dp_enable_balance:
            # wait for all ranks have context requests
            if all_ranks_have_free_ctx_slots and all_ranks_have_ctx_requests:
                self.adp_ctx_waiting_iters_count = 0
                # balance number of context requests across ranks
                if all_ranks_have_gen_requests:
                    if self.adp_ctx_batching_wait_iters_count < self.attention_dp_batching_wait_iters:
                        self.adp_ctx_batching_wait_iters_count += 1
                        balanced_context_requests = []
                    else:
                        self.adp_ctx_batching_wait_iters_count = 0
            else:
                self.adp_ctx_waiting_iters_count += 1
                balanced_context_requests = []
                # Shorten the wait while the least busy rank is under-occupied;
                # see the constructor for what the two knobs mean and how to
                # tune them.
                timeout_iters = self.attention_dp_time_out_iters
                if (min(all_ranks_num_real_generation_requests)
                        < self.attention_dp_min_generation_requests):
                    timeout_iters = self.attention_dp_low_occupancy_timeout_iters
                timeout_reached = self.adp_ctx_waiting_iters_count >= timeout_iters
                if timeout_reached or not all_ranks_have_gen_requests:
                    self.adp_ctx_waiting_iters_count = 0
                    balanced_context_requests = context_requests
        return balanced_context_requests

    @staticmethod
    def _compute_scheduled_tokens(context_requests, generation_requests):
        """Compute the total number of scheduled tokens for batch waiting decisions.

        For context requests, we estimate the actual compute tokens for this
        iteration (excluding tokens served from KV cache).

        For generation requests, each contributes 1 + num_draft_tokens.

        Note on reusable token handling:
        estimated_reusable_tokens is an absolute count from position 0.
        Depending on the scheduler, context_current_position may or may not
        have been advanced past the reusable prefix by the time this method
        is called:
        - V1 scheduler: prepare_context runs after scheduling, so
          context_current_position is still 0.
        - V2 scheduler: prepare_context runs during scheduling, so
          context_current_position is already advanced to the reused offset.
        To handle both correctly, the reusable credit applied to the current
        chunk is max(0, reusable - context_current_position), i.e. only the
        portion of the reusable range that falls within this chunk's span.
        """
        num_scheduled_ctx_tokens = 0
        for ctx_req in context_requests:
            reusable = (ctx_req.estimated_reusable_tokens
                        if ctx_req.is_first_context_chunk else 0)
            # Credit only the reusable tokens that overlap with the current
            # chunk: if context_current_position has already been advanced past
            # the reusable prefix (V2), the credit is 0; if not (V1), the full
            # reusable count is subtracted.
            reusable_in_chunk = max(0,
                                    reusable - ctx_req.context_current_position)
            remaining = ctx_req.context_remaining_length
            if reusable_in_chunk <= 0:
                compute = ctx_req.context_chunk_size
            elif reusable_in_chunk + ctx_req.context_chunk_size < remaining:
                compute = ctx_req.context_chunk_size
            else:
                compute = max(1, remaining - reusable_in_chunk)
            if getattr(ctx_req, "py_ced_replay", None) is not None:
                from .ced_replay import encoder_replay_tokens
                compute += encoder_replay_tokens(ctx_req)
            num_scheduled_ctx_tokens += compute
        num_scheduled_gen_tokens = sum(1 + gen_req.num_draft_tokens
                                       for gen_req in generation_requests)
        return num_scheduled_ctx_tokens + num_scheduled_gen_tokens

    @staticmethod
    def _compute_adp_dummy_tokens(
            scheduled_requests: ScheduledRequests) -> Tuple[int, int]:
        """Return CTX and GEN compute tokens from attention-DP dummies."""
        num_ctx_tokens = sum(req.context_chunk_size
                             for req in scheduled_requests.context_requests
                             if getattr(req, "is_attention_dp_dummy", False))
        num_gen_tokens = sum(1 + get_draft_token_length(req)
                             for req in scheduled_requests.generation_requests
                             if getattr(req, "is_attention_dp_dummy", False))
        return num_ctx_tokens, num_gen_tokens

    def _waiting_requests(self, context_requests: list[LlmRequest],
                          generation_requests: list[LlmRequest]):
        """
        Return an empty list if scheduled requests fulfill the waiting conditions, otherwise return the original context requests.
        Waiting conditions:
        - Every scheduled context request has been held fewer than `self.batch_wait_timeout_iters` iterations.
        - The number of scheduled tokens (both context and generation) is smaller than `self.batch_wait_max_tokens_ratio * self.max_num_tokens`

        Held iterations are tracked per request (`py_batch_wait_iters`); once released,
        a request is marked at the limit and never held again.
        """
        limit = self.batch_wait_timeout_iters
        if limit > 0 and any(req.py_batch_wait_iters == limit
                             for req in context_requests):
            return self._release_batch_wait(context_requests, "timeout")

        num_scheduled_tokens = self._compute_scheduled_tokens(
            context_requests, generation_requests)
        token_threshold = self.batch_wait_max_tokens_ratio * self.max_num_tokens
        if num_scheduled_tokens >= token_threshold:
            return self._release_batch_wait(context_requests, "tokens")

        if any(req.py_batch_wait_iters >= limit for req in context_requests):
            return self._release_batch_wait(context_requests, "timeout")

        for req in context_requests:
            req.py_batch_wait_iters += 1
        self.batch_wait_iters_count = max(req.py_batch_wait_iters
                                          for req in context_requests)
        self._batch_wait_stats["held_iters"] += 1
        self._batch_wait_stats["max_hold"] = max(
            self._batch_wait_stats["max_hold"], self.batch_wait_iters_count)
        return []

    def _init_batch_wait_stats(self) -> None:
        self.batch_wait_iters_count = 0
        self._batch_wait_stats = dict.fromkeys(
            ("held_iters", "release_timeout", "release_drain", "release_tokens",
             "max_hold"), 0)
        self._batch_wait_stats_logged = dict(self._batch_wait_stats)
        self._batch_wait_stats_logged_at = time.monotonic()
        self.batch_wait_iter_log = ""

    def _release_batch_wait(self, context_requests: list[LlmRequest],
                            reason: str) -> list[LlmRequest]:
        """Admit `context_requests` and mark them released (`limit + 1`) so they are not held again.

        `release_*` counters increment only when the release actually ends a hold.
        """
        limit = self.batch_wait_timeout_iters
        if reason == "timeout":
            ended_hold = limit > 0 and any(req.py_batch_wait_iters == limit
                                           for req in context_requests)
        else:
            ended_hold = any(0 < req.py_batch_wait_iters <= limit
                             for req in context_requests)
        if ended_hold:
            self._batch_wait_stats[f"release_{reason}"] += 1
        released_sentinel = limit + 1
        for req in context_requests:
            req.py_batch_wait_iters = released_sentinel
        self.batch_wait_iters_count = 0
        return context_requests

    def _maybe_log_batch_wait_stats(self, force: bool = False) -> None:
        """Log cumulative batch-wait counters at INFO on rank 0, at most once a minute unless forced."""
        now = time.monotonic()
        if not force and now - self._batch_wait_stats_logged_at < 60.0:
            return
        if self._batch_wait_stats == self._batch_wait_stats_logged:
            return
        self._batch_wait_stats_logged_at = now
        self._batch_wait_stats_logged = dict(self._batch_wait_stats)
        if self.global_rank == 0:
            counts = " ".join(f"{key}={value}"
                              for key, value in self._batch_wait_stats.items())
            logger.info(f"Batch waiting: {counts}")

    def _waiting_encoder_requests(
            self, encoder_requests: list[LlmRequest],
            context_requests: list[LlmRequest],
            generation_requests: list[LlmRequest]) -> list[LlmRequest]:
        """Accumulate encoder work while an admitted decode batch progresses.

        Encoder-decoder serving can otherwise launch one eager encoder forward
        for each replacement request. Use the existing iteration deadline and
        token threshold to form a larger encoder microbatch without blocking
        the executor thread. Decoder generation continues while the encoder
        requests wait. The encoder has its own counter because the resulting
        decoder-context requests are already coalesced and must not wait for a
        second window. CUDA-graph microbatch admission returns at most one
        supported graph batch so scheduler overfill cannot turn a target-eight
        batch into an eager batch of nine or more requests. The encoder step
        limits are applied afterwards (_fit_encoder_requests_to_encoder_step):
        when the variable-length encoder inputs of a graph batch exceed
        encoder_max_num_tokens, the batch is cut to fit, and its encoder step
        may then run without a captured graph. The token-threshold path also
        releases the requests once they fill one encoder step
        (encoder_max_batch_size requests or encoder_max_num_tokens tokens),
        since waiting cannot make that step larger.
        """
        if not encoder_requests:
            self.encoder_batch_wait_iters_count = 0
            return encoder_requests

        encoder_max_batch_size = self.llm_args.encoder_max_batch_size
        encoder_cuda_graph_config = self.llm_args.encoder_cuda_graph_config
        if (encoder_max_batch_size is not None
                and encoder_cuda_graph_config is not None):
            encoder_batch_size_limit = min(encoder_max_batch_size,
                                           self.max_batch_size)
            supported_batch_sizes = (
                self.model_engine.encoder_graph_batch_sizes(
                    encoder_batch_size_limit))

            if supported_batch_sizes:
                microbatch_target = supported_batch_sizes[-1]
                decoder_occupancy = (len(context_requests) +
                                     len(generation_requests))
                decoder_low_watermark = (self.max_batch_size -
                                         microbatch_target)
                deadline_reached = (self.encoder_batch_wait_iters_count
                                    >= self.batch_wait_timeout_iters)

                if decoder_occupancy <= decoder_low_watermark:
                    if len(encoder_requests) >= microbatch_target:
                        self.encoder_batch_wait_iters_count = 0
                        return encoder_requests[:microbatch_target]

                    if deadline_reached:
                        releasable_batch_sizes = [
                            batch_size for batch_size in supported_batch_sizes
                            if batch_size <= len(encoder_requests)
                        ]
                        fallback_batch_size = (
                            releasable_batch_sizes[-1] if releasable_batch_sizes
                            else min(len(encoder_requests), microbatch_target))
                        self.encoder_batch_wait_iters_count = 0
                        return encoder_requests[:fallback_batch_size]

                self.encoder_batch_wait_iters_count += 1
                return []

        num_encoder_tokens = sum(request.encoder_output_len
                                 for request in encoder_requests)
        num_scheduled_tokens = num_encoder_tokens + sum(
            1 + request.num_draft_tokens for request in generation_requests)
        has_decoder_work = bool(context_requests or generation_requests)
        if not has_decoder_work:
            has_decoder_work = any(
                request.request_id in self.inflight_req_ids
                and request.state != LlmRequestState.ENCODER_INIT
                for request in self.active_requests)
        should_wait = (
            has_decoder_work and self.encoder_batch_wait_iters_count
            < self.batch_wait_timeout_iters and num_scheduled_tokens
            < self.batch_wait_max_tokens_ratio * self.max_num_tokens
            and len(encoder_requests) < self.model_engine.encoder_batch_size
            and num_encoder_tokens < self.model_engine.encoder_max_num_tokens)
        if should_wait:
            self.encoder_batch_wait_iters_count += 1
            return []

        self.encoder_batch_wait_iters_count = 0
        return encoder_requests

    def _get_ctx_mla_kv_len_cap(self):
        """Cap on the summed context attended-KV length (total_kv_len) per forward step, cached.

        The KV-cache estimator carries the token cap computed by
        `get_mla_context_workspace_reserve` onto the KV manager as `fp8_ctx_mla_kv_len_cap`.
        The scheduler reads it directly: V2's `blocks_in_primary_pool` is an index upper bound,
        not the available-page count, so it cannot recover the workspace budget from pool layout.
        A carried value of None -- no affected MLA workspace or no reservation needed -- means no admission
        cap is applied. A carried 0 is a real cap (without chunked prefill, a budget smaller than one token's
        KV and workspace), not "no cap", so it must not be collapsed into None.
        """
        cap = getattr(self, "_ctx_mla_kv_len_cap", "unset")
        if cap != "unset":
            return cap
        if self.is_warmup:
            # Estimation/warmup runs fresh-prefill dummies against a throwaway manager that reserved
            # nothing; don't cap them (and don't cache -- real serving recomputes from the real manager).
            return None
        # getattr: managers not built by the estimator (and test doubles) never carry the attribute.
        carried = getattr(self.kv_cache_manager, "fp8_ctx_mla_kv_len_cap", None)
        self._ctx_mla_kv_len_cap = int(carried) if carried is not None else None
        self._warn_if_ctx_mla_kv_len_cap_degenerate()
        return self._ctx_mla_kv_len_cap

    def _warn_if_ctx_mla_kv_len_cap_degenerate(self) -> None:
        """Surface a context-MLA admission cap too tight to batch context requests on.

        `_cap_context_by_total_kv_len` logs its deferrals at debug level, so a deployment whose budget
        lands here sees context throughput collapse with nothing in the log at default level. Called from
        the cached resolution in `_get_ctx_mla_kv_len_cap`, so it fires at most once per executor.

        The user override is floored at `max_seq_len` by
        `get_mla_context_workspace_kv_len_cap`; only the estimator's memory budget can
        make the resolved cap smaller. Point at that budget, rather than the override.
        """
        cap = self._ctx_mla_kv_len_cap
        if cap is None:
            return
        if cap == 0:
            consequence = (
                "every forward step will schedule exactly one context request -- the "
                "forward-progress request kept unconditionally -- whatever its length"
            )
        elif self.max_seq_len and cap < self.max_seq_len:
            consequence = (
                f"a single request attending max_seq_len={self.max_seq_len} already exceeds it, so "
                "context requests near that length will be scheduled one per forward step"
            )
        else:
            return
        logger.warning(
            f"context-MLA admission cap resolved to {cap} token(s) of summed attended KV: "
            f"{consequence}. Prefill batching is degraded, not incorrect -- generation is unaffected "
            "and requests still complete. The cap is the workspace reserve the KV-cache estimator "
            "could afford divided by its per-token cost, so the KV cache memory budget is the binding "
            "constraint: raise free_gpu_memory_fraction or max_gpu_total_bytes. Raising "
            "KvCacheConfig.fp8_context_mla_kv_len_cap will not help (it is already floored at "
            "max_seq_len).")

    @staticmethod
    def _context_attended_kv_len(ctx_req) -> int:
        """Attended KV length this context request contributes to total_kv_len this step.

        Cached prefix (post-reuse begin position) plus this chunk's new tokens, clamped to the prompt length.
        V1 leaves `context_current_position` at 0 with the reuse credit in `estimated_reusable_tokens` (first
        chunk only); V2 has already advanced `context_current_position`.
        """
        begin = ctx_req.context_current_position
        if ctx_req.is_first_context_chunk:
            begin = max(begin, ctx_req.estimated_reusable_tokens)
        attended = begin + ctx_req.context_chunk_size
        return min(attended, ctx_req.orig_prompt_len)

    def _cap_context_by_total_kv_len(self, context_requests):
        """Trim context requests to the summed attended-KV workspace reservation.

        Cached prefixes can push total_kv_len far past `max_num_tokens`.
        The first request is always kept: the reserve covers what one request can hold with its workspace
        (at most `max_seq_len` tokens) or, with chunked prefill, the partition buffer of a complete batch, so its
        workspace fits even above the admission cap. Deferred requests stay active and retry next iteration,
        mirroring `_waiting_requests`.
        """
        cap = self._get_ctx_mla_kv_len_cap()
        if cap is None or len(context_requests) <= 1:
            return context_requests
        cumulative = 0
        for i, ctx_req in enumerate(context_requests):
            cumulative += self._context_attended_kv_len(ctx_req)
            if i > 0 and cumulative > cap:
                logger.debug(
                    f"Deferring {len(context_requests) - i} context request(s): summed attended "
                    f"KV length {cumulative} would exceed the context-MLA workspace cap {cap}."
                )
                return context_requests[:i]
        return context_requests

    def _encoder_requests_in_arrival_order(
            self, encoder_requests: list[LlmRequest]) -> list[LlmRequest]:
        """Order scheduled encoder requests as they are in active_requests.

        Encoder batch waiting and the encoder step limits keep a prefix of
        these requests and defer the rest, so the oldest must come first. The
        C++ micro-batch scheduler sorts its output with an unstable sort and
        does not keep this order. The schedulers' grouping by LoRA task id is
        not kept either: the encoder step has no LoRA path.
        """
        if len(encoder_requests) <= 1:
            return encoder_requests
        position = {
            request.py_request_id: index
            for index, request in enumerate(self.active_requests)
        }
        return sorted(encoder_requests,
                      key=lambda request: position[request.py_request_id])

    def _fit_encoder_requests_to_encoder_step(
            self, encoder_requests: list[LlmRequest]) -> list[LlmRequest]:
        """Trim encoder requests to what one encoder step can run.

        The schedulers pack encoder requests against max_num_tokens and
        max_batch_size, while the encoder step runs at most
        encoder_max_num_tokens tokens of at most encoder_max_batch_size
        requests (each falls back to the decoder-side value when unset). Keep
        the longest prefix within both limits. The first request is always
        kept: admission rejects an encoder input longer than
        encoder_max_num_tokens. Deferred requests stay in ENCODER_INIT and are
        scheduled again next iteration.
        """
        if len(encoder_requests) <= 1:
            return encoder_requests
        max_requests = self.model_engine.encoder_batch_size
        max_tokens = self.model_engine.encoder_max_num_tokens
        num_tokens = encoder_requests[0].encoder_output_len
        for i in range(1, len(encoder_requests)):
            num_tokens += encoder_requests[i].encoder_output_len
            if i == max_requests:
                limit = f"{max_requests} requests"
            elif num_tokens > max_tokens:
                limit = f"{max_tokens} encoder tokens"
            else:
                continue
            logger.debug(f"Deferring {len(encoder_requests) - i} encoder "
                         f"request(s): one encoder step runs at most {limit}.")
            return encoder_requests[:i]
        return encoder_requests

    @nvtx_range("_schedule")
    @record_workflow_scope("trtllm::schedule")
    def _schedule(self):
        """Schedule context, generation, and encoder requests for execution."""
        self._maybe_record_hang_diagnostic_phase("scheduling",
                                                 forward_completion="clear")
        assert self.scheduler is not None
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.prepare_expect_snapshot_points(
                self.active_requests)

        cancelled_model_ids = self._cancelled_disagg_model_request_ids()
        if getattr(self, "canceled_req_ids", None):
            cancelled_model_ids.update(self._context_first_harvest_ids())
        excluded_model_ids = cancelled_model_ids
        if (getattr(self, "kv_cache_transceiver", None) is not None
                and self.disagg.supports_group_receive_cancellation is True):
            excluded_model_ids = excluded_model_ids | self._retiring_gen_model_ids(
                self.active_requests)
        held_failures = self._held_transfer_failures()
        if held_failures and self.dist.pp_size == 1:
            held_requests = [req for req, _ in held_failures.values()]
            excluded_model_ids = excluded_model_ids | {
                req.py_request_id
                for req in held_requests
            }
            if self._is_kv_manager_v2:
                self.scheduler.set_transfer_held_requests(held_requests)
        scheduling_requests = [
            request for request in self.active_requests
            if request.py_request_id not in excluded_model_ids
        ] if excluded_model_ids else self.active_requests
        if any(request.py_request_id in cancelled_model_ids
               and request.lora_task_id is not None
               for request in self.active_requests) or any(
                   request.lora_task_id is not None for request in getattr(
                       self, "_pending_response_terminations", ())):
            # Filtered requests can still pin an adapter in the previous batch
            # or until a queued terminal response is flushed. Keep LoRA admission
            # closed until normal cleanup; non-PEFT work can still progress.
            scheduling_requests = [
                request for request in scheduling_requests
                if request.lora_task_id is None
            ]
        batcher = self.ctx_decoder_batcher
        prefill_sync = self.adp_prefill_sync
        adp_cadence_active = False
        batcher_entered = False
        prefill_sync_entered = False
        try:
            if batcher is not None:
                batcher.before_schedule(scheduling_requests,
                                        self.inflight_req_ids)
                batcher_entered = True
            if prefill_sync is not None:
                prefill_sync_entered = True
                adp_cadence_active = prefill_sync.before_schedule(
                    scheduling_requests, self.inflight_req_ids)
            if (getattr(self, "_multistep", None) is not None
                    and self.previous_batch is not None
                    and self.previous_batch.multistep_prefix):
                request = self.previous_batch.multistep_prefix[0].requests[0]
                scheduler_output = self.scheduler.schedule_request(
                    scheduling_requests,
                    self.inflight_req_ids,
                    pending_multistep_request_id=request.py_request_id)
            else:
                scheduler_output = self.scheduler.schedule_request(
                    scheduling_requests, self.inflight_req_ids)
        finally:
            if prefill_sync_entered and prefill_sync is not None:
                prefill_sync.after_schedule()
            if batcher_entered and batcher is not None:
                batcher.after_schedule()
        # Requests the scheduler fails alone: those whose KV pages a failed remote cache level took with it, unable
        # to recompute them here, and under GUARANTEED_NO_EVICT those that can never fit. Neither is an executor
        # error, so neither is charged to the error budget. A wrapping scheduler (e.g. MultimodalScheduler) forwards
        # them from the scheduler it wraps.
        for request, error_msg in self.scheduler.take_lost_kv_requests():
            self._handle_errors(error_msg,
                                requests=[request],
                                charge_budget=False)

        scheduled_encoder_requests = self._encoder_requests_in_arrival_order(
            scheduler_output.encoder_requests)
        should_batch_encoder_requests = (self.is_encoder_decoder
                                         and not self.enable_attention_dp
                                         and self.enable_batch_waiting)
        if should_batch_encoder_requests:
            scheduled_encoder_requests = self._waiting_encoder_requests(
                scheduled_encoder_requests, scheduler_output.context_requests,
                scheduler_output.generation_requests)
        scheduled_encoder_requests = self._fit_encoder_requests_to_encoder_step(
            scheduled_encoder_requests)

        # Uncharged parks (`RequestScheduler.uncharged_park_ids`) leave the
        # batch before the forward pass. Batch waiting and the context filters
        # below see only the charged chunks; the parks rejoin in order after them.
        park_ids = (self.scheduler.uncharged_park_ids
                    if scheduler_output.context_requests else frozenset())
        context_requests = scheduler_output.context_requests
        if park_ids:
            context_requests = [
                req for req in context_requests
                if req.py_request_id not in park_ids
            ]
        scheduled_context_requests = context_requests
        if (self.enable_attention_dp and self.attention_dp_enable_balance
                and not adp_cadence_active):
            scheduled_context_requests = self._balance_adp_requests(
                context_requests, scheduler_output.generation_requests)

        # If no generation requests, no need to wait, to avoid dead waiting
        decoder_batch_wait_eligible = (not self.is_encoder_decoder
                                       and not self.enable_attention_dp
                                       and self.enable_batch_waiting)
        should_check_waiting = (decoder_batch_wait_eligible
                                and len(context_requests) > 0 and len(
                                    scheduler_output.generation_requests) > 0)
        batch_wait_held = False
        release_without_wait_check = False
        if should_check_waiting:
            # With KV cache manager V2, scheduling has already grown context request KV cache capacity. Requests dropped
            # for batch waiting still occupy KV cache and may reduce the batch size available for generation requests.
            scheduled_context_requests = self._waiting_requests(
                context_requests, scheduler_output.generation_requests)
            batch_wait_held = not scheduled_context_requests
        elif decoder_batch_wait_eligible and len(context_requests) > 0:
            release_without_wait_check = True

        num_fitting = scheduler_output.num_fitting_requests
        #TODO(TRTLLM-12359): remove the WAR when PythonMambaCacheManager is deprecated.
        if isinstance(
                self.kv_cache_manager,
                MixedMambaHybridCacheManager) and self.kv_cache_transceiver:
            if len(scheduled_context_requests) > 0:
                scheduled_context_requests = self.kv_cache_manager.filter_ctx_requests_by_capacity(
                    scheduled_context_requests)
                num_fitting = len(scheduled_context_requests)

        # Cap summed context attended-KV length so the context-MLA attention workspace stays within the
        # headroom the estimator reserved for it (a no-op for unaffected models).
        scheduled_context_requests = self._cap_context_by_total_kv_len(
            scheduled_context_requests)
        charged_context_requests = scheduled_context_requests
        if park_ids:
            # The parks still need `prepare_resources`, which commits their offers.
            kept = {id(req) for req in charged_context_requests}
            scheduled_context_requests = [
                req for req in scheduler_output.context_requests
                if req.py_request_id in park_ids or id(req) in kept
            ]
        # Chunks the scheduler grew but that were dropped above (ADP balance, batch waiting, KV-length
        # cap) give the growth back, so a different chunk next iteration resizes from history.
        if len(scheduled_context_requests) < len(
                scheduler_output.context_requests):
            kept = {id(req) for req in scheduled_context_requests}
            self._revert_context_chunks([
                req for req in scheduler_output.context_requests
                if id(req) not in kept
            ])

        if decoder_batch_wait_eligible:
            if release_without_wait_check:
                # Mark only context requests surviving capacity filters.
                self._release_batch_wait(charged_context_requests, "drain")
            if park_ids:
                # A park skips batch waiting. Mark it released, without a
                # counter, so batch waiting does not hold it after its load
                # lands.
                for req in scheduled_context_requests:
                    if req.py_request_id in park_ids:
                        req.py_batch_wait_iters = self.batch_wait_timeout_iters + 1
            self.batch_wait_iter_log = (
                f"batch_wait_hold = {self.batch_wait_iters_count}, "
                if batch_wait_held else "")
            self._maybe_log_batch_wait_stats()

        scheduled_requests = ScheduledRequests()
        if getattr(self, "_enable_remote_tail_adp", False):
            scheduled_requests.attention_dp_phase = self._remote_tail_phase
        scheduled_requests.encoder_requests = scheduled_encoder_requests
        scheduled_requests.reset_context_requests(scheduled_context_requests)
        scheduled_requests.generation_requests = scheduler_output.generation_requests
        scheduled_requests.paused_requests = scheduler_output.paused_requests
        scheduled_requests.scheduled_mm_encoder_items = (
            scheduler_output.scheduled_mm_encoder_items)
        scheduled_requests.recompute_paused_requests = scheduler_output.recompute_paused_requests
        if getattr(self, "_gen_preemption", None) is not None:
            retained_ids = set(self._gen_preemption.paused_ids)
            scheduled_ids = {
                req.py_request_id
                for req in scheduled_requests.generation_requests
            }
            evicted_ids = {
                req.py_request_id
                for req in (scheduled_requests.paused_requests +
                            scheduled_requests.recompute_paused_requests)
            }
            num_displaced = len(scheduled_ids
                                & self._gen_preemption.forced_resumed_ids)
            for req in self.active_requests:
                if (num_displaced > 0
                        and req.state == LlmRequestState.GENERATION_IN_PROGRESS
                        and req.py_batch_idx is not None
                        and req.py_request_id not in scheduled_ids
                        and req.py_request_id not in retained_ids
                        and req.py_request_id not in evicted_ids):
                    # Forced resumes may displace another live decode request.
                    # Its previous sample is harvested without a new forward.
                    req.py_batch_idx = None
                    self._gen_preemption.record_displaced(req)
                    retained_ids.add(req.py_request_id)
                    num_displaced -= 1
            scheduled_requests.paused_in_place_ids = frozenset(retained_ids)
        scheduled_requests.failed_requests = scheduler_output.failed_requests

        self._maybe_record_hang_diagnostic_phase("scheduled",
                                                 scheduled_requests)

        return scheduled_requests, scheduler_output.fitting_disagg_gen_init_requests, num_fitting

    def _forward_multimodal_encoder_step(
            self, scheduled_requests: ScheduledRequests) -> None:
        """Update the MM cache and encode selected items before LLM prefill.

        A rank with no items still enters when attention-DP ranks share one
        encoder TP pass.
        """
        scheduled_items = scheduled_requests.scheduled_mm_encoder_items or {}
        if not scheduled_items and not (
                self.model_engine.mm_encoder_collective_required
                and getattr(self, "_mm_encoder_work_possible", True)):
            return
        try:
            self.model_engine.forward_multimodal_encoder_items(
                self.active_requests, scheduled_items)
        except MultimodalEncoderRequestError as e:
            error_msg = str(e)
            logger.error(f"Encountered an error in multimodal encoder forward: "
                         f"{error_msg}\n{traceback.format_exc()}")

            failed_request_ids = set(e.request_ids or scheduled_items)
            self._handle_multimodal_encoder_request_error(
                scheduled_requests, error_msg, failed_request_ids)

    def _has_scheduler_transfer_holds(self) -> bool:
        """Include transfer-owned KV even if the request is no longer schedulable."""
        transceiver = getattr(self, "kv_cache_transceiver", None)
        return (bool(self._held_transfer_failures())
                or self.disagg.has_local_retiring_gen_receives
                or (transceiver is not None
                    and transceiver.has_cancelling_gen_pages() is True))

    def _reset_scheduler_failure_state(self) -> None:
        self._pending_scheduler_failures: set[int] = set()
        self._scheduler_failure_sync_tick = 0
        self._scheduler_progress_since_vote = False
        self._scheduler_stall_rounds = 0

    def _fail_scheduler_requests(self,
                                 scheduled_batch: ScheduledRequests) -> None:
        """Agree on admission failures before freeing any rank's request state."""
        if not self._is_kv_manager_v2:
            return
        local_ids = {
            req.py_request_id
            for req in scheduled_batch.failed_requests
        }
        rank_local = self.enable_attention_dp and self.dist.cp_size == 1 and self.dist.pp_size == 1
        if rank_local or (self.dist.tp_size == self.dist.cp_size ==
                          self.dist.pp_size == 1):
            failed_ids = local_ids
            made_progress = self._scheduler_progress_since_vote
        else:
            pending = self._pending_scheduler_failures
            # Withdraw proposals for every row kind the vote would remove.
            pending.difference_update(
                req.py_request_id
                for rows in (scheduled_batch.encoder_requests,
                             scheduled_batch.all_requests(),
                             scheduled_batch.recompute_paused_requests)
                for req in rows)
            pending.update(local_ids)
            self._scheduler_failure_sync_tick += 1
            scheduled_batch.failed_requests = []
            # Every participant advances once per scheduling pass, including
            # empty passes. Phase rebinding resets the counter on every rank.
            if self._scheduler_failure_sync_tick % 64:
                return
            active_ids = {req.py_request_id for req in self.active_requests}
            vote = (list(pending & active_ids),
                    self._scheduler_progress_since_vote)
            if self.enable_attention_dp:
                # ADP owns distinct requests across TP, but replicas span both
                # CP and PP. Reduce CP first, then propagate that union over PP.
                votes = self.dist.cp_allgather(
                    vote) if self.dist.cp_size > 1 else [vote]
                vote = ([rid for ids, _ in votes for rid in ids],
                        any(progress for _, progress in votes))
                votes = self.dist.pp_allgather(
                    vote) if self.dist.pp_size > 1 else [vote]
            elif self.dist.pp_size > 1:
                votes = self.dist.allgather(vote)
            elif self.dist.cp_size > 1:
                votes = self.dist.tp_cp_allgather(vote)
            else:
                votes = self.dist.tp_allgather(vote)
            pending.clear()
            failed_ids = {rid for ids, _ in votes for rid in ids}
            made_progress = any(progress for _, progress in votes)
        self._scheduler_progress_since_vote = False
        if made_progress:
            self._scheduler_stall_rounds = 0
        elif failed_ids:
            self._scheduler_stall_rounds += 1
            if self._scheduler_stall_rounds >= 3:
                # The event-loop rank-crash path contains this systemic stall;
                # an ADP subgroup must not enter world response collectives.
                raise RuntimeError(
                    "KV cache admission made no progress after three failure rounds"
                )
        scheduled_batch.failed_requests = []
        if not failed_ids:
            return
        failed = [
            req for req in self.active_requests
            if req.py_request_id in failed_ids
        ]

        PyExecutor._filter_scheduled_batch(
            scheduled_batch, lambda req: req.py_request_id not in failed_ids)
        self._handle_errors(
            "KV cache admission made no progress within the scheduler limit",
            requests=failed,
            charge_budget=False)

    def _handle_multimodal_encoder_request_error(
            self, scheduled_requests: ScheduledRequests, error_msg: str,
            failed_request_ids: set[int]) -> None:
        """Fail the named requests and defer any unready contexts for retry."""
        failed_requests = [
            request for request in self.active_requests
            if request.request_id in failed_request_ids
        ]

        # Requests enter the context batch before their selected items are
        # encoded. If encoding stops early, also defer contexts whose outputs
        # are still missing. Only the named owners fail; the others keep their
        # cache references and retry on the next scheduling pass.
        scheduled_requests.reset_context_requests([
            request for request in scheduled_requests.context_requests
            if request.request_id not in failed_request_ids
            and is_mm_context_chunk_ready(request)
        ])
        scheduled_requests.scheduled_mm_encoder_items = None

        self._handle_errors(error_msg,
                            requests=failed_requests,
                            charge_budget=False)

    # ---------------------------------------------------------------
    # Encoder-decoder handoff.
    #
    # An encoder-decoder request starts in ENCODER_INIT. Schedulers return
    # encoder requests and decoder-context requests in disjoint buckets, so
    # the two never share a micro-batch; this preserves the cross-KV
    # lifecycle and the dual-pool budget.
    #
    # 1. Submit: _submit_encoder_step adds the requests to inflight_req_ids
    #    and runs the encoder on encoder_stream from the encoder-launch
    #    thread. With TP>1 it waits for the step and publishes it before the
    #    decoder forward; with TP1 it queues a PendingEncoderStep.
    #    _run_encoder_step runs and publishes in one call when the iteration
    #    queues no decoder work.
    # 2. Publish: _poll_encoder_steps publishes a queued step once its ready
    #    event has completed, and the step's requests leave inflight_req_ids.
    #    _scatter_encoder_output gives each request still in ENCODER_INIT its
    #    view of the packed output, the ready event and
    #    py_skip_cross_kv_projection=False, and moves it to CONTEXT_INIT; a
    #    request cancelled or failed meanwhile is skipped.
    # 3. Admit: schedulers hold a CONTEXT_INIT request until its ready event
    #    has completed. Its first context step reserves self- and cross-KV;
    #    encoder admission reserves neither.
    # 4. Consume: _attach_encoder_output_to_execution_stream records the
    #    output on execution_stream and drops the event. The first context
    #    step projects cross-KV, then _mark_cross_kv_projection_consumed
    #    drops the output and sets py_skip_cross_kv_projection; later chunks,
    #    decode steps and beams only read cross-KV. The packed output is
    #    freed once every request of its step has dropped its view.
    # 5. Recompute: a pause frees both KV pools and returns the request to
    #    ENCODER_INIT; the next publish clears the skip flag, so cross-KV is
    #    reserved and projected once per cycle. Schedulers pause only requests
    #    past their first context chunk, so a scheduler pause never meets an
    #    output that has not been consumed.
    #
    # A failed encoder step fails its requests that have not finished.
    # Terminating a request drops an output it has not consumed.
    # ---------------------------------------------------------------
    def _warmup_encoder_cuda_graphs_enc_dec(self) -> None:
        """Capture encoder graphs on the worker used for runtime replay."""
        torch.cuda.set_device(self.device_id)
        with torch.cuda.stream(self.encoder_stream):
            self.model_engine.warmup_encoder(self.resource_manager)

    def _submit_encoder_step(self, encoder_requests: List[LlmRequest]) -> None:
        """Queue encoder work, joining the launch before the caller runs the decoder."""
        executor = self.encoder_launch_executor
        if executor is None:
            raise RuntimeError("Encoder launch executor is unavailable.")

        requests = list(encoder_requests)
        for request in requests:
            self.inflight_req_ids.insert(request.request_id)

        serialize_tp = self.dist.tp_size > 1
        if serialize_tp:
            self.encoder_stream.wait_stream(self.execution_stream)

        try:
            future = executor.submit(self._run_encoder_step_unchecked, requests)
        except Exception:
            for request in requests:
                self.inflight_req_ids.erase(request.request_id)
            raise

        if serialize_tp:
            # Encoder and decoder forwards share TP communicators and
            # workspaces. Complete encoder GPU work before the caller launches
            # decoder work, while retaining the worker thread affinity needed
            # by encoder CUDA graph replay.
            try:
                result = future.result()
                result.ready_event.synchronize()
                self._publish_encoder_step(requests, result)
            except Exception as e:
                self._finish_failed_encoder_step(requests, e)
                return
            for request in requests:
                self.inflight_req_ids.erase(request.request_id)
            return

        # torch.fx's tracing state is process-global, so a dynamo compile on
        # either thread captures the other's concurrent module calls
        # (https://nvbugs/6683840). Join the launch, but leave ready_event
        # unsynchronized so encoder kernels still overlap decoder work.
        try:
            result = future.result()
        except Exception as e:
            self._finish_failed_encoder_step(requests, e)
            return

        self.pending_encoder_steps.append(
            PendingEncoderStep(requests=requests, future=future, result=result))

    @nvtx_range("_poll_encoder_steps")
    def _poll_encoder_steps(self) -> None:
        """Publish ready encoder batches without waiting for their futures.

        Encoder request IDs stay in ``inflight_req_ids`` from submission
        until both the launch worker and its CUDA completion event finish.
        Consequently the scheduler cannot submit an encoder request twice or
        admit its decoder-context step before the encoder output is ready.
        """
        pending_steps = getattr(self, "pending_encoder_steps", None)
        if not pending_steps:
            return

        while pending_steps:
            pending = pending_steps[0]
            if pending.result is None:
                if not pending.future.done():
                    break
                try:
                    pending.result = pending.future.result()
                except Exception as e:
                    pending_steps.pop(0)
                    self._finish_failed_encoder_step(pending.requests, e)
                    continue

            if not pending.result.ready_event.query():
                break

            pending_steps.pop(0)
            try:
                self._publish_encoder_step(pending.requests, pending.result)
            except Exception as e:
                self._finish_failed_encoder_step(pending.requests, e)
                continue

            for request in pending.requests:
                self.inflight_req_ids.erase(request.request_id)

    def _finish_failed_encoder_step(self, encoder_requests: List[LlmRequest],
                                    error: Exception) -> None:
        for request in encoder_requests:
            self.inflight_req_ids.erase(request.request_id)
        traceback.print_exception(error)
        error_msg = str(error)
        logger.error(f"Encountered an error in encoder forward: {error_msg}")
        failed_requests = [
            request for request in encoder_requests
            if request.state != LlmRequestState.GENERATION_COMPLETE
        ]
        if failed_requests:
            self._handle_errors(error_msg, requests=failed_requests)

    def _run_encoder_step(self, encoder_requests: List[LlmRequest]) -> None:
        try:
            executor = self.encoder_launch_executor
            if executor is None:
                raise RuntimeError("Encoder launch executor is unavailable.")
            future = executor.submit(self._run_encoder_step_unchecked,
                                     encoder_requests)
            result = future.result()
            if self.dist.tp_size > 1:
                result.ready_event.synchronize()
            self._publish_encoder_step(encoder_requests, result)
        except Exception as e:
            self._finish_failed_encoder_step(encoder_requests, e)

    @nvtx_range("_run_encoder_step")
    def _run_encoder_step_unchecked(
            self, encoder_requests: List[LlmRequest]) -> EncoderStepResult:
        """Drive one encoder iteration for ``encoder_requests``.

        Runs the encoder stack on its independent stream and returns packed
        output plus a completion event. Request state remains owned by the
        main executor thread and is updated by ``_poll_encoder_steps`` only
        after this event reports ready.

        The caller submits encoder work immediately before decoder forward so
        their independent CPU launch and GPU execution can overlap. Encoder
        inputs are staged inside this stream, and request-level completion
        events guard the only downstream dependency. Successive encoder
        batches remain ordered by the stream itself.
        """
        if not encoder_requests:
            raise ValueError("Encoder step requires at least one request.")

        torch.cuda.set_device(self.device_id)
        with torch.cuda.stream(self.encoder_stream):
            encoder_hidden_states, encoder_seq_lens = (
                self.model_engine.forward_encoder(
                    encoder_requests,
                    resource_manager=self.resource_manager,
                ))

        ready_event = host_completion_event("result")
        ready_event.record(self.encoder_stream)
        return EncoderStepResult(
            hidden_states=encoder_hidden_states,
            sequence_lengths=encoder_seq_lens,
            ready_event=ready_event,
        )

    def _publish_encoder_step(self, encoder_requests: List[LlmRequest],
                              result: EncoderStepResult) -> None:
        """Make a completed encoder batch visible to decoder scheduling."""
        self._scatter_encoder_output(
            encoder_requests,
            result.hidden_states,
            result.sequence_lengths,
            result.ready_event,
        )
        # TODO(TRTLLM-12339): Honor return_encoder_output once the public
        # LLM API shape for returned encoder hidden states is finalized.

    @nvtx_range("_scatter_encoder_output")
    def _scatter_encoder_output(
        self,
        encoder_requests: List[LlmRequest],
        encoder_hidden_states: torch.Tensor,
        encoder_seq_lens: List[int],
        ready_event: torch.cuda.Event,
    ) -> None:
        """Give each request still in ENCODER_INIT its slice of the packed output."""
        if encoder_hidden_states is None:
            raise RuntimeError(
                "Encoder forward returned None hidden states; cannot "
                "scatter encoder output to requests.")

        assert len(encoder_seq_lens) == len(encoder_requests), (
            "Encoder packed sequence lengths must match the number of "
            "encoder requests")
        assert encoder_hidden_states.shape[0] == sum(encoder_seq_lens), (
            "Encoder packed hidden states first dim must equal "
            "sum(encoder_seq_lens)")

        offset = 0
        for req, seq_len in zip(encoder_requests, encoder_seq_lens):
            if req.state == LlmRequestState.ENCODER_INIT:
                req.py_encoder_output = encoder_hidden_states[offset:offset +
                                                              seq_len]
                req.py_skip_cross_kv_projection = False
                req.py_encoder_output_ready_event = ready_event
                req.state = LlmRequestState.CONTEXT_INIT
            offset += seq_len

    @nvtx_range("_attach_encoder_output_to_execution_stream")
    def _attach_encoder_output_to_execution_stream(
            self, scheduled_requests: ScheduledRequests) -> None:
        """Record encoder outputs on the execution stream and drop their events.

        Schedulers admit a context request only after its ready event has
        completed, so no ``wait_event`` is needed; ``record_stream`` keeps the
        caching allocator from reusing the storage before the decoder forward
        has read it.
        """
        for req in scheduled_requests.context_requests:
            ready_event = getattr(req, "py_encoder_output_ready_event", None)
            if ready_event is None:
                continue

            if req.py_encoder_output is not None:
                req.py_encoder_output.record_stream(self.execution_stream)
            req.py_encoder_output_ready_event = None

    def _mark_cross_kv_projection_consumed(
            self, scheduled_requests: ScheduledRequests) -> None:
        """Release temporary encoder outputs after decoder context consumes them."""
        for req in scheduled_requests.context_requests:
            if getattr(req, "py_encoder_output", None) is None:
                continue
            req.py_encoder_output = None
            req.py_skip_cross_kv_projection = True

    def _count_schedulable_active_requests(self) -> int:
        """Count active requests that are ready for scheduling.

        The non-PP disaggregated ADP path uses the scheduler's state-
        eligibility contract. This keeps decoder-only and encoder-decoder
        boundaries and special exclusions aligned without duplicating them
        here. PP eligibility remains follow-up scope.

        Returns:
            The number of active requests eligible for scheduling.
        """
        if (not self._enable_scheduler_aware_adp_dummy
                or self.kv_cache_transceiver is None):
            if self.kv_cache_transceiver is None:
                return len(self.active_requests)

            # PP intentionally preserves its established ADP padding behavior
            # until its dummy lifecycle is generalized. Keep this fallback on
            # semantic request properties so enum reordering cannot silently
            # change which transfer states it excludes.
            return sum(
                1 for req in self.active_requests
                if not (req.is_disagg_generation_init_state
                        or req.is_disagg_generation_transmission_in_progress))

        return sum(1 for req in self.active_requests
                   if self.scheduler.is_request_in_schedulable_state(req))

    def _get_non_overlap_adp_forward_intent(
            self) -> tuple[int, _ADPForwardIntent]:
        """Return local eligible-real count and fresh TP-wide forward role.

        This runs before capacity scheduling so the result is forward intent,
        not a guarantee that every eligible request will be admitted. The
        post-schedule queue vote commits or rolls back the tentative dummy.
        """
        local_schedulable_count = 0
        local_intent = _ADPForwardIntent.NONE
        for request in self.active_requests:
            if (request.is_attention_dp_dummy or
                    not self.scheduler.is_request_in_schedulable_state(request)
                ):
                continue

            local_schedulable_count += 1
            if request.is_encoder_init_state or request.is_context_init_state:
                local_intent = _ADPForwardIntent.CONTEXT
            elif local_intent == _ADPForwardIntent.NONE:
                local_intent = _ADPForwardIntent.GENERATION

        global_intent = self.dist.tp_allreduce(int(local_intent),
                                               op=ReduceOp.MAX)
        return local_schedulable_count, _ADPForwardIntent(global_intent)

    def _has_adp_dummy_kv_capacity(self,
                                   token_nums: Optional[List[int]],
                                   draft_reserve: Optional[int] = None) -> bool:
        """Check the full dummy allocation before entering rank-local code.

        V1's dummy allocator historically checked only that one block was
        free. Generation dummies also reserve draft tokens, so that check can
        still let the C++ batch allocation fail after a peer rank has
        succeeded. ``draft_reserve`` overrides the draft tokens reserved for
        the dummy; by default they follow the dummy role.
        """
        token_num = (token_nums[0] if token_nums is not None else 1 +
                     self.max_total_draft_tokens)
        mapping = getattr(self.kv_cache_manager, "mapping", None)
        has_cp_helix = getattr(mapping, "has_cp_helix", None)
        if callable(has_cp_helix) and has_cp_helix():
            token_num = max(token_num, 2)
        if draft_reserve is None:
            draft_reserve = (self.max_total_draft_tokens
                             if self._adp_dummy_is_gen else 0)
        available_tokens = self.kv_cache_manager.get_num_available_tokens(
            token_num_upper_bound=token_num, max_num_draft_tokens=draft_reserve)
        if available_tokens < token_num:
            return False
        # For mamba hybrid models using the C++ unified pool, also check that
        # the recurrent-state pool has at least one free block for the dummy.
        if getattr(self.kv_cache_manager, "is_linear_attention", False):
            stats = self.kv_cache_manager.impl.get_kv_cache_stats()
            from tensorrt_llm._torch.pyexecutor.resource_manager import \
                LinearCacheType
            recurrent_free = stats.num_free_blocks_per_window_size.get(
                LinearCacheType.RECURRENT_STATES.value, None)
            if recurrent_free is not None and recurrent_free < 1:
                return False
        return True

    def _should_skip_dummy_for_benchmark_disagg(
            self, num_schedulable_requests: int) -> bool:
        """Decide whether to skip ADP dummy insertion during benchmark disagg fill.

        During the fill phase (``_benchmark_fill_phase_active`` is True),
        the ``can_forward`` gate prevents forward-pass collectives, so
        temporarily-empty ranks don't need dummies.  Dummies added during
        the fill phase would never be cleaned up (termination only runs
        after a forward pass), permanently wasting KV cache slots.

        Once a fill succeeds and the gate opens, the flag is
        cleared and this method stops skipping — the normal dummy
        add-forward-terminate lifecycle handles taper-down correctly
        (e.g., when ranks empty out at different rates due to varied
        speculative decoding acceptance rates).

        Args:
            num_schedulable_requests: Number of active requests that have
                completed KV transfer and are ready for the forward pass.

        Returns:
            True if dummy insertion should be skipped for this iteration.
        """
        # Every rank rejects the rest of a failed stage. There is no peer
        # forward to pad, even if the router just assigned it more requests.
        if self._benchmark_stage_error is not None:
            return True
        if not self._benchmark_fill_phase_active or self.is_warmup:
            return False

        logger.info(f"Skipped adding dummy requests: "
                    f"num_fetch_requests={self.num_fetch_requests}, "
                    f"num_schedulable_requests={num_schedulable_requests}")
        return True

    def _update_adp_dummy_role(self,
                               candidates: list[RequestQueueItem]) -> None:
        if not self.enable_attention_dp or self.kv_cache_transceiver is None:
            return
        has_ctx = False
        has_gen = False
        for candidate in candidates:
            req = candidate.request
            assert req is not None
            request_type = req.request_type
            if request_type == RequestType.REQUEST_TYPE_CONTEXT_ONLY:
                has_ctx = True
            elif request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY:
                has_gen = True
        # Prefer the CTX role when both types are present this iteration so the
        # dummy follows the same request lifecycle as ranks doing real context
        # work.
        if has_ctx:
            self._adp_dummy_is_gen = False
        elif has_gen:
            self._adp_dummy_is_gen = True

    @nvtx_range("_pad_attention_dp_dummy_request")
    def _pad_attention_dp_dummy_request(self):
        """Pad an idle attention-DP rank with a role-matched dummy request."""
        if getattr(self, "_enable_remote_tail_adp", False):
            return
        if not self.enable_attention_dp or _single_rank_adp_skips_padding(self):
            return

        expected_num_active_requests = self.expected_num_active_requests
        num_routable_active_requests = len(self.active_requests)
        if self.adp_router.exclude_retiring_requests:
            num_routable_active_requests -= count_retiring_requests(
                self.active_requests)
        if expected_num_active_requests < num_routable_active_requests:
            # Not fatal, and not a capacity violation. The router derives this
            # value as
            #   min(max(ceil(multiplier * fair_share), max(per_rank_loads)),
            #       max_num_active_requests)
            # (adp_router.AttentionDpRouter._expected_num_active_requests), so
            # the per-rank-load floor normally keeps it at or above this rank's
            # own load -- but the hard cap is applied last. Any rank that ends
            # up holding max_num_active_requests + 1 requests therefore breaks
            # the relation, e.g. when an attention-DP pad dummy survives an
            # iteration that was skipped fleet-wide (can_queue False skips both
            # _forward_step and _update_request_states, and
            # _update_request_states_tp is the only place the dummy is removed)
            # and the next gather_all_rank_states counts it.
            #
            # Inside this method the value is consumed only by the idle-rank
            # test below, and a rank holding surplus requests needs no dummy,
            # so tolerate the surplus. Asserting here took down the executor
            # event loop on every affected rank at once, leaving the survivors
            # to HangDetector-abort. Prefetched requests can remain on
            # a rank after the router returns to the regular cap.
            prefetch = getattr(self, "disagg_gen_prefetch_requests", 0)
            if not (prefetch and num_routable_active_requests
                    <= self.max_num_active_requests + prefetch):
                logger.warning(
                    f"routable active_requests "
                    f"({num_routable_active_requests}) exceeds "
                    f"expected_num_active_requests "
                    f"({expected_num_active_requests}); tolerating (a busy "
                    f"rank needs no attention-DP dummy).")
            expected_num_active_requests = num_routable_active_requests

        num_active_request = self._count_schedulable_active_requests()

        if self._should_skip_dummy_for_benchmark_disagg(num_active_request):
            return

        if (self._enable_non_overlap_adp_forward_intent
                and self.kv_cache_transceiver is not None):
            num_active_request, global_intent = (
                self._get_non_overlap_adp_forward_intent())
            if global_intent != _ADPForwardIntent.NONE:
                self._adp_dummy_is_gen = (
                    global_intent == _ADPForwardIntent.GENERATION)
            needs_dummy = (global_intent != _ADPForwardIntent.NONE
                           and num_active_request == 0)
        else:
            needs_dummy = (expected_num_active_requests > 0
                           and num_active_request == 0)
        if not needs_dummy:
            return

        if self._adp_dummy_is_gen and is_context_only_kv_cache(
                self.kv_cache_manager):
            # A context-only cache (KDA draft-verify buffers or FP4 MLA V
            # scales omitted) cannot run a generation row, even when the
            # peers' intent is generation; pad with a context dummy.
            self._adp_dummy_is_gen = False

        dummy_request_ids = [ATTENTION_DP_DUMMY_REQUEST_ID]
        token_nums = None
        if not self._adp_dummy_is_gen and self.kv_cache_transceiver is not None:
            # The dummy only needs a non-empty context request to enter the
            # context lifecycle and collectives. max_num_tokens is a batch-wide
            # scheduling limit; using it as one synthetic prompt performs a
            # full max-sized prefill on every idle ADP rank. Under Helix the
            # capacity check budgets two tokens for any dummy, while
            # KVCacheManagerV2 raises only generation dummies to two.
            token_nums = [1]

        if not self._has_adp_dummy_kv_capacity(token_nums):
            logger.warning_once(
                "Unable to fit the complete attention-DP dummy KV allocation; "
                "skipping this forward iteration and retrying",
                key="attention_dp_dummy_insufficient_kv_capacity")
            return

        # A paired draft pool admits every scheduled request together with the
        # target pool, so the dummy needs a cache in both.
        draft_kv_cache_manager = (self.draft_kv_cache_manager
                                  if self.enable_joint_kv_cache_reuse else None)

        if (not self._enable_adp_dummy_fixes
                or self.kv_cache_transceiver is None):
            try:
                dummy_requests = self.kv_cache_manager.add_dummy_requests(
                    request_ids=dummy_request_ids,
                    token_nums=token_nums,
                    is_gen=self._adp_dummy_is_gen,
                    max_num_draft_tokens=self.max_total_draft_tokens,
                    draft_kv_cache_manager=draft_kv_cache_manager,
                )
            except OutOfPagesError:
                dummy_requests = None
            if not dummy_requests:
                # Both KV cache managers report allocation failure by returning
                # None, expecting the caller to retry on a later iteration. An
                # empty batch is safe here because _can_queue() allgathers batch
                # sizes, so every rank skips the forward pass together.
                logger.warning_once(
                    "Cannot allocate the attention DP pad dummy request; this "
                    "rank schedules an empty batch and the fleet will retry.",
                    key="adp_pad_dummy_alloc_failed")
                return
            llm_request = dummy_requests[0]
            llm_request.is_attention_dp_dummy = True
            spec_resource_manager = self.resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER)
            if spec_resource_manager is not None:
                try:
                    spec_resource_manager.add_dummy_requests(dummy_request_ids)
                except NoFreeSlotsError:
                    self.kv_cache_manager.free_resources(llm_request)
                    if draft_kv_cache_manager is not None:
                        draft_kv_cache_manager.free_resources(llm_request)
                    return
            self.active_requests.append(llm_request)
            return

        assert self._pending_adp_dummy_request is None
        has_live_adp_dummy = any(
            request.py_request_id == ATTENTION_DP_DUMMY_REQUEST_ID
            for request in self.active_requests)
        if has_live_adp_dummy:
            return

        try:
            dummy_requests = self.kv_cache_manager.add_dummy_requests(
                request_ids=dummy_request_ids,
                token_nums=token_nums,
                is_gen=self._adp_dummy_is_gen,
                max_num_draft_tokens=self.max_total_draft_tokens,
                draft_kv_cache_manager=draft_kv_cache_manager,
            )
        except OutOfPagesError:
            dummy_requests = None
        if not dummy_requests:
            logger.warning("Cannot allocate ADP pad dummy; rank schedules "
                           "an empty batch and the fleet will retry.")
            return

        dummy_request = dummy_requests[0]
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            try:
                spec_resource_manager.add_dummy_requests(dummy_request_ids)
            except NoFreeSlotsError:
                self.kv_cache_manager.free_resources(dummy_request)
                if draft_kv_cache_manager is not None:
                    draft_kv_cache_manager.free_resources(dummy_request)
                return

        assert dummy_request is not None
        dummy_request.is_attention_dp_dummy = True
        self.active_requests.append(dummy_request)
        self._pending_adp_dummy_request = dummy_request

    @nvtx_range("_pad_empty_attention_dp_batch")
    def _pad_empty_attention_dp_batch(
            self, scheduled_batch: ScheduledRequests) -> None:
        """Pad an empty scheduled batch so attention DP can make progress.

        `_can_queue` vetoes the forward pass on every rank when any rank's
        *scheduled* batch is empty. `_pad_attention_dp_dummy_request` cannot
        prevent that: it guarantees every rank has an *active* request, and runs
        before `_schedule()`, so a rank whose only active request does not fit
        the free KV cache is left unpadded and schedules an empty batch. Peers
        then never advance their context chunks (`_update_request_states` runs
        under `if can_queue:`), so no KV cache is freed and the rank stays
        starved -- silently, since nothing on that path raises or times out.

        Padding is rank-local because `_schedule()` allgathers inside
        `_balance_adp_requests` or `AdpPrefillSyncController.before_schedule`.
        The dummy follows the selected forward role;
        a context-only cache cannot run a generation row, so there the dummy
        is a one-token context request. Not reached under pipeline
        parallelism, which does not call `_prepare_and_schedule_batch`.
        """
        if not self.enable_attention_dp:
            return
        if scheduled_batch is None or scheduled_batch.batch_size != 0:
            return
        if getattr(self, "_enable_remote_tail_adp", False):
            scheduled_batch.is_attention_dp_phase_idle = (
                scheduled_batch.attention_dp_phase
                in (RemoteTailPhase.CONTEXT, RemoteTailPhase.DECODE,
                    RemoteTailPhase.MIXED) and 0
                in self.model_engine.cuda_graph_runner.padding_dummy_requests)
            return
        # With a single attention-DP rank `_can_queue` vetoes only this rank's
        # own empty batch, so there is no peer to unblock.
        if _single_rank_adp_skips_padding(self):
            return
        # A canceled connector load can remove the last local request during
        # recovery while peers still need this owner to participate in forward.
        if self.expected_num_active_requests <= 0:
            return
        # A rank can hold prefetched requests in addition to its regular batch.
        if (len(self.active_requests) >= self.max_num_active_requests +
                getattr(self, "disagg_gen_prefetch_requests", 0)):
            return
        # The fill gate suppresses forwards on purpose; dummies added then are
        # never terminated (termination follows a forward pass).
        if self._should_skip_dummy_for_benchmark_disagg(
                self._count_schedulable_active_requests()):
            return
        # ATTENTION_DP_DUMMY_REQUEST_ID is a singleton resource.
        if any(request.py_request_id == ATTENTION_DP_DUMMY_REQUEST_ID
               for request in self.active_requests):
            return
        # The dummy follows the selected forward role. A context-only cache
        # manager keeps no KDA replay or draft-verification buffers, or no FP4
        # MLA V scales, so it cannot run a generation row; it always pads with
        # a one-token context dummy.
        context_dummy = (not self._adp_dummy_is_gen
                         or is_context_only_kv_cache(self.kv_cache_manager))
        token_nums = [1] if context_dummy else None
        if not self._has_adp_dummy_kv_capacity(
                token_nums, draft_reserve=0 if context_dummy else None):
            logger.warning_once(
                "attention-DP rank scheduled an empty batch and cannot afford "
                "even a padding dummy; the forward pass is vetoed fleet-wide "
                "this iteration",
                key="attention_dp_empty_batch_no_pad_capacity")
            return

        dummy_request_ids = [ATTENTION_DP_DUMMY_REQUEST_ID]
        # Allocate the paired draft cache with the dummy, where a shortage
        # degrades to an empty batch, rather than leaving it to the draft
        # manager's prepare_resources mirror, which raises on one.
        draft_kv_cache_manager = (self.draft_kv_cache_manager
                                  if self.enable_joint_kv_cache_reuse else None)
        try:
            # Degrade to an empty batch rather than propagate: the ranks have
            # yet to agree on can_queue, so a rank-local raise would strand the
            # peers in the collectives that follow.
            dummy_requests = self.kv_cache_manager.add_dummy_requests(
                request_ids=dummy_request_ids,
                token_nums=token_nums,
                is_gen=not context_dummy,
                max_num_draft_tokens=(0 if context_dummy else
                                      self.max_total_draft_tokens),
                draft_kv_cache_manager=draft_kv_cache_manager,
            )
        except (OutOfPagesError, NoFreeSlotsError):
            dummy_requests = None
        if not dummy_requests:
            logger.warning_once(
                "Could not allocate the attention-DP empty-batch padding "
                "dummy; retrying next iteration",
                key="attention_dp_empty_batch_pad_alloc_failed")
            return

        dummy_request = dummy_requests[0]
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            try:
                spec_resource_manager.add_dummy_requests(dummy_request_ids)
            except NoFreeSlotsError:
                self.kv_cache_manager.free_resources(dummy_request)
                if draft_kv_cache_manager is not None:
                    draft_kv_cache_manager.free_resources(dummy_request)
                return

        dummy_request.is_attention_dp_dummy = True
        # Never grown by the V2 scheduler, so `_revert_unexecuted_alloc` must skip it.
        dummy_request.py_skip_gen_alloc_revert = True
        self.active_requests.append(dummy_request)
        if context_dummy:
            dummy_request.context_chunk_size = dummy_request.context_remaining_length
            scheduled_batch.context_requests_last_chunk.append(dummy_request)
        else:
            scheduled_batch.generation_requests.append(dummy_request)
        # Let `_finalize_adp_dummy_allocation` roll this back if the fleet still
        # cannot queue: no forward runs then, so the usual dummy teardown in
        # `_handle_responses` is not reached this iteration.
        self._pending_adp_dummy_request = dummy_request

    @nvtx_range("_prepare_disagg_gen_resources")
    def _prepare_disagg_gen_resources(self, requests: List[LlmRequest]) -> None:
        """Prepare resource-manager state for gen-init requests about to
        receive their KV cache; the coordinator calls this before it starts
        the receive."""
        disagg_gen_init_to_prepare = ScheduledRequests()
        disagg_gen_init_to_prepare.context_requests_last_chunk = requests

        for resource_mgr_type in (ResourceManagerType.KV_CACHE_MANAGER,
                                  ResourceManagerType.SPEC_RESOURCE_MANAGER,
                                  ResourceManagerType.DRAFT_KV_CACHE_MANAGER):
            if (resource_mgr_type in self.resource_manager.resource_managers and
                    self.resource_manager.resource_managers[resource_mgr_type]
                    is not None):
                self.resource_manager.resource_managers[
                    resource_mgr_type].prepare_resources(
                        disagg_gen_init_to_prepare)

        # These requests skip DecoderInputPreparer._pack_context_requests (their
        # context phase ran on another worker); latch cached_tokens from the
        # prefix this worker just matched in its own cache.
        for req in requests:
            req.cached_tokens = req.prepopulated_prompt_len

        # Reporting this mini-batch to the KV connector used to happen
        # inside KVCacheManager.prepare_resources; it now runs after the
        # token-budget trim, which this path does not go through. Kept here
        # so the connector's per-request state advances exactly as before.
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if isinstance(kv_cache_manager, KVCacheManagerV2):
            kv_cache_manager.report_batch_to_connector(
                disagg_gen_init_to_prepare, finalize_prefix_reservations=False)
        elif hasattr(kv_cache_manager, "report_batch_to_connector"):
            kv_cache_manager.report_batch_to_connector(
                disagg_gen_init_to_prepare)

    def _activate_completed_remote_tails(self) -> None:
        """Make completed generation-side handoffs schedulable as local context."""
        for req in self.active_requests:
            if (getattr(req, "py_csa2_remote_tail_mode", None) != "destination"
                    or not req.is_disagg_generation_transmission_complete):
                continue
            req.state = LlmRequestState.CONTEXT_INIT
            req.context_current_position = req.py_csa2_remote_tail_start
            req.context_chunk_size = 0
            req.decoding_iter = 0
            req.py_decoding_iter = 0
            req.py_draft_tokens = []
            req.py_kv_transfer_start_time = None
            req.py_kv_transfer_timed_out = False

    def _first_gen_token_finish_reason(
            self, req: LlmRequest) -> Optional[FinishReason]:
        """The reason the context server's first token ends ``req``, if any.

        Applies the sampler's stop criteria to the sequence the token
        produces, without appending it. Every rank holding ``req`` must reach
        the same result. Under Helix each CP rank holds only its slice of the
        prompt: the ``max_seq_len`` limit is left to the decode steps, since
        the KV cache managers disagree on whether it bounds the full sequence
        or a rank's slice, and multi-token stop words are matched against the
        prompt tail every rank keeps.
        """
        first_gen_tokens = req.context_phase_params.first_gen_tokens
        if not first_gen_tokens:
            return None
        helix = self.dist.mapping.has_cp_helix()
        num_tokens = req.get_num_tokens(0)

        def stop_word_history(count: int) -> List[int]:
            if helix:
                return req.py_helix_prompt_tail[-count:]
            return req.get_tokens_range(0, max(0, num_tokens - count),
                                        num_tokens)

        return first_stop_reason(
            req,
            first_gen_tokens[0],
            num_generated_tokens=num_tokens + 1 - req.py_orig_prompt_len,
            num_tokens=num_tokens + 1,
            max_seq_len=None if helix else self.sampler.max_seq_len,
            stop_word_history=stop_word_history)

    def _finish_gen_requests_ended_by_first_token(self) -> None:
        """Finish received generation requests that their first token ends.

        The context server samples the first token of a context-only request
        with ``max_tokens`` set to 1, so its stop check reports LENGTH before
        it can apply the client's limit or stop words, and this server imports
        that token without a stop check. A request the token ends is finished
        here with the reason aggregated serving gives, instead of being
        scheduled for a decode step past its stop.

        Runs after the transfer polls and the parked-failure sweep, so a
        failed transfer is still reported as a failure, and before
        attention-DP padding and scheduling. Responses and terminations go
        through ``_flush_pending_transfer_responses``, which every executor
        loop enters at a rank-synchronized point. Every rank holding a request
        must decide the same way, or one would schedule a request another
        closed out.
        """
        if not self._can_finish_disagg_on_first_token:
            # Without a transceiver no request receives KV. A connector that
            # moves KV is handed a finished request's blocks only on the batch
            # path (_save_kv_to_connector_async).
            return
        candidates = [
            req for req in self.active_requests
            if req.is_disagg_generation_transmission_complete
            and not req.py_first_token_checked
        ]
        if not candidates:
            return
        held = self._held_transfer_failures()
        retiring_ids = self._retiring_gen_model_ids(candidates)
        closing = []
        for req in candidates:
            # Beam search needs the sampler's beam finalization. Parked
            # failures and cancellations keep their own outcome.
            cancel_id = (req.parent_request_id
                         if req.is_child else req.py_request_id)
            if (req.py_beam_width != 1 or id(req) in held
                    or req.py_request_id in retiring_ids
                    or cancel_id in self.canceled_req_ids):
                continue
            reason = self._first_gen_token_finish_reason(req)
            if reason is None:
                # The verdict holds while the request waits to be scheduled.
                req.py_first_token_checked = True
            else:
                closing.append((req, reason))
        if not closing:
            return
        _rebuild_disagg_imported_cache(self.resource_manager,
                                       [req for req, _ in closing])
        batch_token_time = self.perf_manager.get_timestamp()
        finished = []
        for req, reason in closing:
            # A candidate is transmission-complete, so this always finishes.
            finished_receive = self.disagg.try_finish_gen_receive(req)
            assert finished_receive
            if req.return_perf_metrics:
                # Set at seq slot assignment on the scheduled path.
                req.set_first_scheduled_time()
            req.py_decoding_iter = 1
            _import_first_gen_tokens(req, 1)
            # No forward follows to move the prepended logits to host
            # storage, so prepend them on the host and flush them now.
            self._maybe_prepend_logprobs_and_logits(
                req, 1, logits_device=torch.device("cpu"))
            if (req.py_return_generation_logits
                    and req.py_use_chunked_generation_logits):
                req.py_result.transfer_remaining_device_logits()
            req.finish_by(reason, 0)
            finished.append(req)
        if not finished:
            return
        # A scheduled request's KV stats are committed from its batch.
        closed_batch = ScheduledRequests()
        closed_batch.generation_requests = finished
        self._commit_kv_cache_stats(closed_batch)
        for req in finished:
            response = self._create_first_token_terminal_response(
                req, batch_token_time)
            if response is not None:
                self._pending_transfer_responses.append(
                    (req.py_request_id, response))
            self._pending_response_terminations.append(req)
        if self._benchmark_fill_phase_active:
            # The fill gate counts completed receives as progress. It stops
            # polling once the fill completes, so nothing is recorded after.
            self._benchmark_first_token_finished_ids.update(
                get_unique_rid(req) for req in finished)
        finished_ids = {id(req) for req in finished}
        self.active_requests[:] = [
            req for req in self.active_requests if id(req) not in finished_ids
        ]
        if self._first_token_timer is not None:
            self._first_token_timer.observe(finished, time.monotonic())
        if self._reports_completions:
            self._pending_num_completed_requests += len(finished)
            self._has_close_outs_pending_iter_stats = True
            # As for requests that finish in a batch, only an iteration that
            # builds a record gives them a requestStats entry.
            if (self.enable_iter_req_stats
                    and self.iter_counter % self.iter_perf_stats_interval == 0):
                self._pending_close_out_requests.extend(finished)

    def _create_first_token_terminal_response(
            self, req: LlmRequest,
            batch_token_time: Optional[float]) -> Optional[LlmResponse]:
        """Terminal response of a request finished at its first token.

        Records the step metrics and creates the response as
        ``_handle_responses`` does for a finished request; route capture has
        nothing to attach, as no forward ran. The response is also the
        first-token response, so first-token logits prepended from the context
        server are snapshotted past ``exclude_last_generation_logits``, as in
        ``_handle_first_token_response``.
        """
        req.draft_tokens = []
        req.decoding_iter = req.py_decoding_iter
        self.perf_manager.append_step_metrics(req,
                                              self.iter_counter,
                                              batch_token_time=batch_token_time)
        if req.return_perf_metrics:
            req.update_perf_metrics(self.iter_counter)
        logits_snapshot = (req.py_result.get_latest_logits_unexcluded()
                           if self._has_prepended_logits(req) else None)
        response = self._create_request_response(req, {})
        if logits_snapshot is not None and response is not None and response.result is not None:
            response.result.generation_logits = logits_snapshot
        return response

    @nvtx_range("_prepare_disagg_gen_transmission_complete")
    def _prepare_disagg_gen_transmission_complete(self, scheduled_batch):
        completed_receives = self.disagg.completed_gen_receives(scheduled_batch)
        cache_trans_complete_requests = [
            req for req in completed_receives
            if getattr(req, "py_csa2_remote_tail_mode", None) != "destination"
        ]
        if not cache_trans_complete_requests:
            return
        requests = ScheduledRequests()
        requests.context_requests_last_chunk = cache_trans_complete_requests
        self.resource_manager.resource_managers[
            ResourceManagerType.SEQ_SLOT_MANAGER].prepare_resources(requests)
        self._setup_sampler_step(requests)
        if self.enable_spec_decode:
            kv_mgr = self.resource_manager.resource_managers.get(
                ResourceManagerType.KV_CACHE_MANAGER)
            if kv_mgr is not None:
                kv_mgr.on_state_transfer_complete([
                    req.py_request_id for req in cache_trans_complete_requests
                ])
        # The sampler setup above may have terminated requests; the rebuild
        # skips them.
        _rebuild_disagg_imported_cache(self.resource_manager,
                                       cache_trans_complete_requests)

        for req in completed_receives:
            if getattr(req, "py_csa2_remote_tail_mode", None) == "destination":
                raise RuntimeError(
                    "remote-tail request reached generation scheduling before activation"
                )
            # Re-checked per request: the sampler setup above may have failed
            # and terminated the request, leaving nothing to finish.
            if not self.disagg.try_finish_gen_receive(req):
                continue
            req.decoding_iter = 1
            req.py_decoding_iter = 1
            first_gen_tokens = req.context_phase_params.first_gen_tokens
            ctx_draft_tokens = req.context_phase_params.draft_tokens
            # The sender can use a different drafter. Its IDs carry no validity
            # flag or probabilities. Verify them naturally on the first step.
            if self.enable_spec_decode:
                req.py_real_draft_len = 0
                req.py_received_draft_len = len(
                    ctx_draft_tokens) if ctx_draft_tokens else 0
                spec_cfg = getattr(getattr(self, "model_engine", None),
                                   "spec_config", None)
                rejection_on = (spec_cfg is not None
                                and spec_cfg.use_rejection_sampling)
                if not ctx_draft_tokens:
                    ctx_draft_tokens = [
                        0
                    ] * self.model_engine.max_total_draft_tokens
                    if rejection_on:
                        req.py_needs_onehot_draft_probs = True
                else:
                    if len(ctx_draft_tokens
                           ) < self.model_engine.max_total_draft_tokens:
                        ctx_draft_tokens = list(ctx_draft_tokens) + [0] * (
                            self.model_engine.max_total_draft_tokens -
                            len(ctx_draft_tokens))
                    if all(t == 0 for t in ctx_draft_tokens):
                        if rejection_on:
                            req.py_needs_onehot_draft_probs = True
                    else:
                        req.py_needs_onehot_draft_probs = False
            req.py_draft_tokens = [] if ctx_draft_tokens is None else ctx_draft_tokens
            # This server wrote no draft distribution for the drafts received
            # from the context server; rejection sampling verifies them against
            # the one-hot row, which is exact for any fixed draft token.
            spec_config = getattr(self.model_engine, "spec_config", None)
            if (self.enable_spec_decode and spec_config is not None
                    and spec_config.use_rejection_sampling):
                req.py_needs_onehot_draft_probs = True
            beam_width = req.py_beam_width
            if not self._update_sampler_state_for_disagg_gen_request(
                    req, beam_width, first_gen_tokens):
                continue
            _import_first_gen_tokens(req, beam_width)

            for engine in (self.model_engine, self.draft_model_engine):
                prepare = getattr(getattr(engine, "model", None),
                                  "prepare_disagg_generation_request", None)
                if prepare is not None:
                    prepare(req)

            self._maybe_prepend_logprobs_and_logits(req, beam_width)
            if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                with disagg_diagnostics.suppress_diagnostic_errors():
                    prompt_tokens = getattr(req, "total_input_len_cp", None)
                    if prompt_tokens is None:
                        prompt_tokens = req.prompt_len
                    disagg_diagnostics.emit_request_event(
                        "gen_decode_ready",
                        req,
                        side="gen",
                        rank=self.global_rank,
                        dist=self.dist,
                        prompt_tokens=prompt_tokens,
                    )

    def _update_sampler_state_for_disagg_gen_request(self, req, beam_width,
                                                     first_gen_tokens) -> bool:
        """Update beam sampler state with context-side first-token data.

        Seeds this side's beam state from the handoff: the per-beam token, its
        cumulative log-prob, and an identity cache indirection. A beam whose
        token is the end id finished during prefill and is latched for harvest
        so the first CBA step pools it here -- the context server's own pool is
        not transferred (TRTLLM-14792), which is why its end id is masked for
        the CBA op so such a token stays in the beam slot and survives the
        handoff.
        """
        if beam_width <= 1:
            return True

        def fail_request(message: str) -> bool:
            logger.error(message)
            req.state = LlmRequestState.DISAGG_TRANS_ERROR
            return False

        seq_slot = req.py_seq_slot
        if seq_slot is None:
            return fail_request(
                "Cannot update sampler state for disagg beam request "
                f"{req.py_request_id}: seq slot is not assigned.")

        sampler_store = getattr(self.sampler, 'store', None)
        beam_search_store = getattr(sampler_store, 'beam_search_store', None)
        if beam_search_store is None:
            return fail_request(
                "Cannot update sampler state for disagg beam request "
                f"{req.py_request_id}: sampler has no beam search store.")
        if len(first_gen_tokens) < beam_width:
            return fail_request(
                "Invalid first_gen_tokens length for disagg beam "
                f"request {req.py_request_id}: "
                f"{len(first_gen_tokens)} < {beam_width}")

        disagg_params = getattr(req, 'py_disaggregated_params', None)
        if disagg_params is None:
            return fail_request(
                "No disaggregated params available for disagg beam "
                f"request {req.py_request_id}.")

        first_gen_log_probs = getattr(disagg_params, 'first_gen_log_probs',
                                      None)
        if first_gen_log_probs is None:
            return fail_request(
                "No first_gen_log_probs available for disagg beam "
                f"request {req.py_request_id}.")

        if len(first_gen_log_probs) != beam_width:
            return fail_request(
                "Invalid first_gen_log_probs length for disagg beam "
                f"request {req.py_request_id}: "
                f"{len(first_gen_log_probs)} != {beam_width}")

        first_gen_scores = []
        for beam_idx, (token_id, token_log_probs) in enumerate(
                zip(first_gen_tokens[:beam_width], first_gen_log_probs)):
            token_log_prob = token_log_probs.get(token_id)
            if token_log_prob is None:
                return fail_request(
                    "Missing first_gen_log_probs entry for disagg beam "
                    f"request {req.py_request_id}: beam={beam_idx}, "
                    f"token_id={token_id}")
            first_gen_scores.append(token_log_prob.logprob)

        original_tokens = beam_search_store.original_tokens
        first_gen_token_values = torch.tensor(first_gen_tokens[:beam_width],
                                              device=original_tokens.device,
                                              dtype=original_tokens.dtype)
        original_tokens[seq_slot, :beam_width,
                        req.prompt_len].copy_(first_gen_token_values)
        cache_indirection = beam_search_store.cache_indirection
        beam_idx_arange = torch.arange(beam_width,
                                       device=original_tokens.device,
                                       dtype=cache_indirection.dtype)
        cache_indirection[seq_slot, :beam_width,
                          req.prompt_len].copy_(beam_idx_arange)

        cum_log_probs = beam_search_store.cum_log_probs
        values = torch.tensor(first_gen_scores,
                              device=cum_log_probs.device,
                              dtype=cum_log_probs.dtype)
        cum_log_probs[seq_slot, :beam_width].copy_(values)

        # The handoff carries one token already produced upstream, seeded above
        # at index prompt_len. No generated-length counter needs seeding to
        # match: length_penalty normalizes by seq_lens - prompt_lens, which
        # counts that token because it occupies the first generated slot.

        # A beam whose handed-off token is the end id finished during prefill.
        # The context server keeps such a token in its beam slot rather than
        # pooling it (its end id is masked for the CBA op, see
        # _group_requests_with_metadata), precisely so it survives the handoff
        # and can be pooled here instead. Raise the harvest latch and the first
        # CBA step folds the path into this side's pool and frees the slot --
        # the same route stop words take.
        end_id = req.py_end_id
        if end_id is not None and end_id >= 0:
            finished_beams = [
                beam_idx for beam_idx in range(
                    min(beam_width, req.get_beam_width_by_iter()))
                if first_gen_tokens[beam_idx] == end_id
            ]
            if finished_beams:
                pending_harvest = beam_search_store.pending_harvest
                pending_harvest[seq_slot,
                                torch.tensor(finished_beams,
                                             device=pending_harvest.device,
                                             dtype=torch.long)] = True
        return True

    def _maybe_prepend_logprobs_and_logits(
            self,
            req,
            beam_width,
            logits_device: Optional[torch.device] = None) -> None:
        """Prepend logprobs and generation logits for first_gen_tokens
        if transferred from prefill.

        The logits go to ``logits_device``, this rank's GPU by default.
        """
        disagg_params = getattr(req, 'py_disaggregated_params', None)
        if disagg_params is None:
            return

        if getattr(disagg_params, 'first_gen_log_probs', None) is not None:
            if beam_width != 1:
                pass
            else:
                req.py_result.append_log_probs([
                    self._first_gen_log_probs_in_request_format(
                        req, disagg_params)
                ])

        if getattr(disagg_params, 'first_gen_logits', None) is not None:
            if beam_width != 1:
                logger.warning(
                    "Skipping first_gen_logits prepend for "
                    "request %s: beam_width=%s is not supported.",
                    req.py_request_id, beam_width)
            else:
                device = logits_device or torch.device('cuda', self.device_id)
                for logits_tensor in disagg_params.first_gen_logits:
                    req.py_result.append_generation_logits(
                        logits_tensor.to(device))

    @staticmethod
    def _first_gen_log_probs_in_request_format(req, disagg_params) -> list:
        """The first token's logprobs as the request returns every other token's.

        The context worker may not share the generation worker's format: one-model speculative decoding
        returns a flat float per token, the other samplers a ``{token: Logprob}`` dict. A request that mixes
        the two would have entries of different types, and the dict form of the top logprobs a different
        length.
        """
        entries = disagg_params.first_gen_log_probs
        tokens = getattr(disagg_params, 'first_gen_tokens', None) or []
        simple = bool(getattr(req, 'py_logprobs_simple_format', False))
        converted = []
        for i, entry in enumerate(entries):
            token = tokens[i] if i < len(tokens) else None
            if simple and isinstance(entry, dict) and token in entry:
                entry = entry[token].logprob
            elif not simple and isinstance(entry, (int, float)):
                # A scalar score cannot give the token's vocabulary rank (the sampled token need not be the
                # argmax), so the rank is left unknown rather than guessed.
                entry = {token: Logprob(logprob=entry, rank=None)}
            converted.append(entry)
        return converted

    def _has_prepended_logits(self, req) -> bool:
        """Check whether the request has first-gen logits prepended from
        prefill that need a snapshot before response creation."""
        if not self.should_exclude_last_generation_logits:
            return False
        disagg_params = getattr(req, 'py_disaggregated_params', None)
        if disagg_params is None:
            return False
        return getattr(disagg_params, 'first_gen_logits', None) is not None

    @nvtx_range("_send_kv_async")
    def _send_kv_async(self, scheduled_requests: List[LlmRequest]):
        # Order matters: reaping before the connector registers its transfer
        # can release a request the connector still needs.
        # A context failing for non-finite logits has no first token to hand
        # off; _handle_nonfinite_logits fails it.
        self.disagg.send_completed_context([
            request for request in scheduled_requests
            if not getattr(request, "py_nonfinite_logits", False)
        ])
        self._save_kv_to_connector_async(scheduled_requests)
        self.disagg.reap_context_sends(0)

    def _start_connector_async_save(self, req: LlmRequest) -> None:
        """Offer the connector *req*'s blocks, pinning them if it takes them.

        A request whose pages the connector is still reading stays in the
        transfer manager, which `_terminate_request` consults before it frees
        anything. Call this for every request that stops producing KV, however
        it stopped: the pages are the same memory either way.

        A request the connector already holds a save for is skipped rather
        than refused: under the overlap scheduler one cancelled during
        `_process_previous_batch` is still in the batch
        `_save_kv_to_connector_async` walks on the next iteration, and reads
        as finished there.
        """
        if self.kv_connector_manager.has_outstanding_save(req.request_id):
            return

        by_layer_group = None
        try:
            # KVCacheManagerV2 has no primary-pool block list, so
            # `get_cache_indices` raises there. The warning path below
            # swallows that, leaving `request_finished` uncalled and the
            # connector never told to save anything.
            if isinstance(self.kv_cache_manager, KVCacheManagerV2):
                by_layer_group = self.kv_cache_manager.get_page_indices_by_layer_group(
                    req)
                cache_block_ids = by_layer_group[0] if len(
                    by_layer_group) == 1 else []
            else:
                cache_block_ids = self.kv_cache_manager.get_cache_indices(req)
        except Exception as e:
            logger.warning(
                f"Unable to get cache blocks for request {req.py_request_id}. Skipping asynchronous saving: {e}"
            )
        else:
            if self.kv_connector_manager.request_finished(
                    req, cache_block_ids, by_layer_group):
                self.async_transfer_manager.start_transfer(req)

    def _save_kv_to_connector_async(
            self, scheduled_requests: List[LlmRequest]) -> None:
        """Hand finished requests' KV blocks to the KV connector for async saving."""
        # A capacity-only connector has no save to start, so the page index
        # gather in `_start_connector_async_save` would run on every finished
        # request for nothing.
        if not self._kv_connector_moves_kv:
            return

        if not self.disable_overlap_scheduler:
            requests = self.previous_batch.scheduled_requests.all_requests(
            ) if self.previous_batch is not None else []
        else:
            requests = scheduled_requests
        # A request failing for non-finite logits saves nothing, including
        # from the overlap batch scheduled before it failed.
        for req in requests:
            if req.is_finished and not getattr(req, "py_nonfinite_logits",
                                               False):
                self._start_connector_async_save(req)

    def _maybe_prefetch_next_iter_mm_encoders(
            self, scheduled_batch: ScheduledRequests) -> None:
        """Best-effort hook for cross-iter MM encoder prefetch.

        Called immediately after `_forward_step`, so the side-stream encoder
        work can overlap current-iteration sampling in the non-overlap loop and
        previous-batch `_update_requests` in the overlap loop. No-op unless
        `multimodal_config.encoder_side_stream_max_ahead` is positive and the
        model is a `MultimodalModelMixin` subclass.

        Walks `active_requests` for context-init candidates that are NOT
        in the just-scheduled batch (and, in overlap mode, not in the
        previous batch either) and dispatches one of them, subject to the
        outstanding-ahead cap in `maybe_prefetch_mm_encoder_for_next_iter`.
        That helper runs the encoder on a side CUDA stream and stashes
        results back into `request.py_multimodal_data`. The next iteration's
        `_prepare_inputs` then waits on the recorded CUDA event and picks
        up the cached embedding.

        Shared between `_executor_loop` (non-overlap) and
        `_executor_loop_overlap`. `self.previous_batch` is always None in
        non-overlap mode, so the second union term is a no-op there.
        """
        model = getattr(self.model_engine, "model", None)
        # The helper does nothing for other models or with the prefetch off.
        if not isinstance(model, MultimodalModelMixin):
            return
        max_prefetch_ahead = (
            self.llm_args.multimodal_config.encoder_side_stream_max_ahead)
        if max_prefetch_ahead is None or max_prefetch_ahead <= 0:
            return
        in_flight = {r.py_request_id for r in scheduled_batch.all_requests()}
        if self.previous_batch is not None:
            in_flight |= {
                r.py_request_id
                for r in self.previous_batch.scheduled_requests.all_requests()
            }
        pending = [
            r for r in self.active_requests
            if r.state == LlmRequestState.CONTEXT_INIT
        ]
        if not pending:
            return
        try:
            maybe_prefetch_mm_encoder_for_next_iter(
                model=model,
                pending_requests=pending,
                in_flight_request_ids=in_flight,
                max_prefetch=1,
                max_prefetch_ahead=max_prefetch_ahead,
            )
        except Exception:
            # Speculative prefetch is best-effort and must never crash the
            # executor loop. The dispatch helper stamps an event when it queued
            # any auxiliary-stream work, even on a partial failure, so the next
            # iteration can safely inspect the request-local data and fall back
            # to the standard in-iter encode path for any missing embedding.
            logger.warning(
                f"Cross-iter MM encoder prefetch failed; falling back to "
                f"in-iter encode.\n{traceback.format_exc()}")

    @record_workflow_scope("trtllm::forward",
                           metadata_factory=_forward_workflow_metadata)
    def _forward_step(
            self,
            scheduled_requests: ScheduledRequests,
            new_tensors_device: Optional[SampleStateTensors] = None,
            *,
            microbatch_id: int | None = None) -> Optional[dict[str, object]]:
        """Run a model batch with routing capture and stream ordering."""
        track_gate_widths = (
            getattr(self, "speculation_gate", None) is not None
            and self.enable_spec_decode
            and not self.speculation_permanently_disabled
            and self.model_engine.spec_config.spec_dec_mode.use_one_engine()
            and get_force_num_accepted_tokens_float() != 0.0)
        if track_gate_widths:
            # Overlap can prepare another step before this batch updates the gate.
            # Count received IDs only up to the width before local padding.
            scheduled_requests.gate_draft_lens = {
                req.py_request_id:
                (req.py_received_draft_len if req.py_received_draft_len
                 is not None else req.py_real_draft_len)
                for req in scheduled_requests.generation_requests
                if not req.is_dummy
            }
        self._maybe_record_hang_diagnostic_phase(
            "forward_call",
            scheduled_requests,
            forward_completion="clear",
        )
        ExpertStatistic.set_iter(self.iter_counter)
        if not self.is_warmup:
            # Warmup expert placement: counters on / a placement round / freeze, on every rank
            # at the same step, before this forward is enqueued.
            moe_warmup_placement_step(self.iter_counter)
        # Router Replay (R3): the capturer is owned by the model engine (None
        # when the feature is off or for engines that do not support it).
        route_capture = self.model_engine.route_capture
        if route_capture is not None:
            route_capture.set_iter(self.iter_counter)
            if not self.is_warmup:
                if self._route_cache_capacity is None:
                    if self.enable_kv_cache_reuse:
                        self._route_cache_capacity = int(
                            self.get_kv_cache_capacity().get("maxNumTokens",
                                                             0)) or -1
                    else:
                        self._route_cache_capacity = 0
                cap = self._route_cache_capacity
                route_capture.prepare(scheduled_requests,
                                      getattr(
                                          getattr(self, 'kv_cache_manager',
                                                  None), 'tokens_per_block', 0),
                                      shared_capacity=None if cap < 0 else cap)

        num_ctx_tokens = _scheduled_context_tokens(
            scheduled_requests.context_requests)
        adp_dummy_ctx_tokens, adp_dummy_gen_tokens = \
            self._compute_adp_dummy_tokens(scheduled_requests)
        self._iter_adp_dummy_ctx_tokens += adp_dummy_ctx_tokens
        self._iter_adp_dummy_gen_tokens += adp_dummy_gen_tokens

        @nvtx_range(
            f"[Executor] _forward_step {self.iter_counter}: {scheduled_requests.num_context_requests} ctx reqs, {num_ctx_tokens} ctx tokens, {scheduled_requests.num_generation_requests} gen reqs"
        )
        def forward(scheduled_requests, resource_manager, new_tensors_device,
                    cache_indirection_buffer):
            return self.model_engine.forward(
                scheduled_requests,
                resource_manager,
                new_tensors_device,
                cache_indirection_buffer=cache_indirection_buffer,
                enable_spec_decode=self.enable_spec_decode,
                runtime_draft_len=self.runtime_draft_len)

        oom_borrower = (getattr(self, "_oom_kv_borrower", None) if
                        self._is_kv_manager_v2 and not self.is_warmup else None)
        try:
            # Test-only fault injection: fail the Nth non-warmup forward step
            # (1-based, comma-separated list) so the forward-error survival
            # path can be exercised end to end on a real engine. Inert unless
            # TLLM_TEST_INJECT_FORWARD_FAIL_STEPS is set in the worker's
            # environment.
            inject_steps = os.environ.get("TLLM_TEST_INJECT_FORWARD_FAIL_STEPS")
            if inject_steps and not self.is_warmup:
                step = getattr(self, "_inject_forward_fail_step_counter", 0) + 1
                self._inject_forward_fail_step_counter = step
                if str(step) in inject_steps.split(","):
                    raise RuntimeError(
                        f"injected forward failure at forward step {step} "
                        "(TLLM_TEST_INJECT_FORWARD_FAIL_STEPS)")

            cache_indirection_buffer = self.sampler.get_cache_indirection()

            balancer = getattr(self, "_moe_load_balancer", None)
            if balancer is not None:
                _observe_scheduled_batch(balancer, scheduled_requests,
                                         num_ctx_tokens, self.is_warmup)

            # Run model forward on the execution stream for proper synchronization
            # with KVCacheTransferManager's onboard/offload operations. With the
            # loop on the execution stream both waits are program order.
            if not self._loop_on_execution_stream:
                self._stream_ordering_events[0].record(current_cuda_stream())
                self.execution_stream.wait_event(
                    self._stream_ordering_events[0])
            self._attach_encoder_output_to_execution_stream(scheduled_requests)
            if oom_borrower is not None:
                borrow_scope = use_kv_cache_borrower(oom_borrower)
            else:
                borrow_scope = nullcontext()
            with CudaStreamScope(self.execution_stream), borrow_scope:
                if custom_region_enabled(
                        "workflow") and torch.autograd._profiler_enabled():
                    # The enclosing forward scope owns batch metadata; the
                    # nested phase only marks the measured model interval.
                    with record_function_metadata_scope(
                            _forward_phase_scope_name(
                                num_ctx_tokens,
                                scheduled_requests.num_generation_requests),
                            "workflow"):
                        outputs = forward(scheduled_requests,
                                          self.resource_manager,
                                          new_tensors_device,
                                          cache_indirection_buffer)
                else:
                    outputs = forward(scheduled_requests, self.resource_manager,
                                      new_tensors_device,
                                      cache_indirection_buffer)
                if isinstance(outputs, dict):
                    self.runtime_draft_len = outputs.pop(
                        "runtime_draft_len", self.runtime_draft_len)
                if track_gate_widths:
                    # DSpark can produce a wider block than this forward verified.
                    scheduled_requests.gate_verify_draft_len = self.runtime_draft_len
                self._maybe_record_hang_diagnostic_phase(
                    "forward_returned",
                    scheduled_requests,
                    forward_completion="record",
                )
                self._mark_cross_kv_projection_consumed(scheduled_requests)
                # Ahead of the sampler event, which a KV send of these
                # requests waits for.
                if self._finish_inforward_snapshots:
                    self.kv_cache_manager.finish_inforward_snapshots(
                        scheduled_requests)

            # Ensure the default stream waits for execution_stream to complete
            # before downstream operations use the outputs.
            if not self._loop_on_execution_stream:
                self._stream_ordering_events[1].record(self.execution_stream)
                current_cuda_stream().wait_event(
                    self._stream_ordering_events[1])

            if self._is_kv_manager_v2:
                # The outputs go along for a manager that advances history by
                # what the forward itself kept, before the host has read it.
                self.kv_cache_manager.update_forward_resources(
                    scheduled_requests,
                    wait_for_input_copy=self._wait_for_model_engine_input_copy,
                    forward_outputs=outputs
                    if isinstance(outputs, dict) else None)

            self._kv_connector_wait_for_save()
            if route_capture is not None:
                route_capture.finish_forward()  # R3: disarm between forwards

            self._maybe_record_hang_diagnostic_phase("forward_complete",
                                                     scheduled_requests)
            # Only executed work can clear a capacity stall. Admission votes
            # may remove every locally scheduled row before forward runs.
            if (self._is_kv_manager_v2 and not self.is_warmup
                    and outputs is not None
                    and any(not req.is_dummy
                            for req in scheduled_requests.all_requests())):
                self._scheduler_progress_since_vote = True

        except SegmentReplayError:
            # The rank-crash watchdog releases peers waiting for this rank's generation.
            raise
        except Exception as e:
            self._maybe_record_hang_diagnostic_phase("forward_error",
                                                     scheduled_requests)
            if route_capture is not None:
                # R3: the forward did not complete -- drop the armed capture so
                # the next iteration does not inherit this step's layout.
                route_capture.abort_forward()
            traceback.print_exc()
            error_msg = str(e)
            logger.error(
                f"Encountered an error in forward function: {error_msg}")
            if self.enable_attention_dp and self.kv_connector_manager is not None:
                # Layer hooks and wait_for_save can fail after submitting DMA.
                # Peers may be in model collectives. _event_loop_wrapper arms start_rank_crash_kill_watchdog and
                # hard_kill_on_rank_crash; these propagate MPI abort/SIGKILL to
                # unblock peers without another connector collective. TP1 has
                # no peers and retains its unsafe executor until process exit.
                self._kv_connector_fail(error_msg)
            self._handle_errors(error_msg)
            return None
        finally:
            if oom_borrower is not None:
                pool_gen = self.kv_cache_manager.pool_generation
                if pool_gen != self._last_kv_pool_generation:
                    self._last_kv_pool_generation = pool_gen
                    self._kv_cache_capacity = self._read_kv_cache_capacity()

        # Observe completed chunks before overlap advances their positions.
        if (self._on_context_chunk_end is not None and num_ctx_tokens
                and not self.is_warmup):
            # Intermediate pipeline stages can complete without local logits.
            if outputs is None and (microbatch_id is None
                                    or self.dist.is_last_pp_rank):
                return None
            chunks = [
                req for req in scheduled_requests.context_requests
                if not req.is_dummy and req.context_chunk_size > 0
            ]
            if chunks:
                self._on_context_chunk_end(chunks)
        return outputs

    def _update_generation_requests_that_will_complete_next_iteration(
            self, generation_requests: list[LlmRequest]):
        """ Update the generation requests that will complete next iteration.

        If overlap scheduling is enabled, we need update the state of generation requests that will complete next iteration
        and adjust the exclude_last_generation_logits flag accordingly.
        """
        for request in generation_requests:
            # will_complete_next_iteration is rarely true, so test it first.
            if request.will_complete_next_iteration(
            ) and request.state != LlmRequestState.GENERATION_COMPLETE:
                request.set_exclude_last_generation_logits(False)
                request.state = LlmRequestState.GENERATION_TO_COMPLETE

    def _release_multimodal_resources(self, request: LlmRequest) -> None:
        """Release this request's cache entries and discard unused MM data."""
        # Termination also sees request-like objects without MM fields, such
        # as disaggregation transfer requests.
        state = getattr(request, "py_mm_encoder_state", None)
        if state is not None:
            cache_keys = state.pop_all_cache_keys()
            request.py_mm_encoder_state = None
            encoder_cache = self.model_engine.mm_encoder_cache
            if encoder_cache is None:
                raise RuntimeError("MM request state requires an encoder cache")
            for cache_key in cache_keys:
                encoder_cache.release(cache_key)

        params = getattr(request, "py_multimodal_params", None)
        if params is not None:
            params.encoder_event = None
            params.multimodal_input = None
        mm_data = getattr(request, "py_multimodal_data", None)
        if mm_data:
            strip_mm_data_for_generation(mm_data)

    def _update_request_states_tp(self, scheduled_requests: ScheduledRequests):
        # handle potential attention dp dummy requests
        self._terminate_attention_dp_dummy_requests()

        for request in scheduled_requests.context_requests:
            if request.state != LlmRequestState.GENERATION_COMPLETE:  # skip failed requests
                request.py_last_context_chunk = (
                    request.context_current_position,
                    request.context_current_position +
                    request.context_chunk_size)
                request.move_to_next_context_chunk()
                if (self._is_kv_manager_v2
                        and request.py_mm_encoder_state is not None):
                    release_consumed_mm_items(
                        request, self.model_engine.mm_encoder_cache)
            if request.context_remaining_length == 0:
                # Prefill is done for this request; drop pinned encoder outputs
                # (multimodal_embedding) and raw pre-encoder tensors that multimodal models stashed
                # on `py_multimodal_data`. Without this, encoder inputs and outputs for multi-modal
                # requests stay pinned on GPU through the full decode lifetime and can lead to OOMs
                # at high concurrency.
                self._release_multimodal_resources(request)
                if not self.disable_overlap_scheduler and request.will_complete_next_iteration(
                ):
                    request.set_exclude_last_generation_logits(False)
                    request.state = LlmRequestState.GENERATION_TO_COMPLETE
                else:
                    request.state = LlmRequestState.GENERATION_IN_PROGRESS

    @nvtx_range("_update_request_states")
    def _update_request_states(self, scheduled_requests: ScheduledRequests):
        cp_config = self.dist.cp_config
        # A cp_type takes effect only with context parallelism on.
        if 'cp_type' in cp_config and self.dist.cp_size > 1:
            cp_type = cp_config['cp_type']
            if cp_type in (CpType.HELIX, CpType.ULYSSES):
                # Take the usual route with _update_request_states_tp().
                pass
            else:
                raise NotImplementedError(
                    f'Unsupported cp type {cp_type.name}.')
        self._update_request_states_tp(scheduled_requests)

    def _sample_in_graph(self, model_outputs) -> None:
        """Sample at the tail of the model's forward graph.

        Invoked by the engine right after the LM head, inside the graph capture
        region, so the sampling kernels of a graph-capturable tier belong to the
        forward graph. The tier and its buffers were staged before the forward
        by stage_in_graph_sampling; a batch that resolved to FULL makes this a
        no-op and is sampled eagerly by _sample_async instead.
        """
        self.sampler.sample_in_graph(model_outputs,
                                     self.sampler.current_sample_type)

    @nvtx_range("_sample_async")
    @record_workflow_scope("trtllm::sampling")
    def _sample_async(self, scheduled_batch,
                      batch_outputs) -> SampleState | None:
        """Handle model outputs and submit asynchronous token sampling."""
        self._maybe_record_hang_diagnostic_phase("sampling", scheduled_batch)
        try:
            if batch_outputs is not None:
                num_context_logits_prefix_sum = [0]
                prefix_sum = 0
                num_context_tokens = 0
                context_logits_handled = batch_outputs.get(
                    "context_logits_handled", False)
                for request in scheduled_batch.context_requests:
                    context_chunk_size = request.context_chunk_size
                    prefix_sum += context_logits_rows(
                        request, context_logits_handled=context_logits_handled)
                    num_context_logits_prefix_sum.append(prefix_sum)
                    num_context_tokens += context_chunk_size

                beam_width = self.sampler.beam_width(
                    scheduled_batch.all_requests())

                # A forward that sampled greedy tokens in place of the logits
                # returns no logits; no request of such a batch asks for them.
                HandleLogits()(scheduled_batch.context_requests,
                               scheduled_batch.generation_requests,
                               batch_outputs.get("logits"),
                               beam_width,
                               num_context_logits_prefix_sum,
                               context_logits_handled=context_logits_handled,
                               full_context_logits=batch_outputs.get(
                                   FULL_CONTEXT_LOGITS_KEY))

                HandleAdditionalOutputs()(scheduled_batch.context_requests,
                                          scheduled_batch.generation_requests,
                                          batch_outputs, beam_width,
                                          num_context_tokens)

                sample_state = self.sampler.sample_async(
                    scheduled_batch, batch_outputs,
                    num_context_logits_prefix_sum)
                self._maybe_record_hang_diagnostic_phase(
                    "sampling_returned", scheduled_batch)
                return sample_state
            self._maybe_record_hang_diagnostic_phase("sampling_skipped",
                                                     scheduled_batch)
        except Exception as e:
            self._maybe_record_hang_diagnostic_phase("sampling_error",
                                                     scheduled_batch)
            traceback.print_exc()
            error_msg = str(e)
            logger.error(f"Encountered an error in sampling: {error_msg}")
            self._handle_errors(error_msg)

    @nvtx_range("_setup_sampler_step")
    @torch.inference_mode()
    def _setup_sampler_step(self, requests: ScheduledRequests):
        try:
            return self.sampler.setup_sampler_step(requests)
        except Exception as e:
            traceback.print_exc()
            error_msg = str(e)
            logger.error(f"Encountered an error in sampling: {error_msg}")
            self._handle_errors(error_msg)

    def _apply_sample_results(
            self,
            sample_state: SampleState,
            resource_manager: Optional[ResourceManager] = None) -> None:
        """Apply sampled tokens, non-finite flags, and spec-decode stats once."""
        self.sampler.update_requests(sample_state, resource_manager)
        failing = self._nonfinite_failing_ids(sample_state)
        for request in sample_state.requests if failing else ():
            if request.py_request_id in failing:
                request.py_nonfinite_logits = True
        self._accumulate_spec_dec_stats(sample_state)

    @nvtx_range("_update_requests")
    @record_workflow_scope("trtllm::update_requests")
    def _update_requests(self,
                         sample_state: SampleState,
                         resource_manager: Optional[ResourceManager] = None):
        """Apply sampled results and route sampling errors to the executor."""
        try:
            self._apply_sample_results(sample_state, resource_manager)
        except Exception as e:
            traceback.print_exc()
            error_msg = str(e)
            logger.error(f"Encountered an error in sampling: {error_msg}")
            self._handle_errors(error_msg)

    @staticmethod
    def _nonfinite_failing_ids(sample_state: Optional[SampleState]) -> Set[int]:
        """Ids of a batch's requests that _handle_nonfinite_logits fails.

        The sequences of an n>1 request share one client result, so those
        sampled in the batch with a flagged one fail with it; a sibling outside
        the batch may still own a connector load, which must not be failed
        from here. None after a sampling error, which failed the batch already.
        """
        if sample_state is None or not sample_state.nonfinite_requests:
            return set()
        group_ids = {
            r.parent_request_id if r.is_child else r.py_request_id
            for r in sample_state.nonfinite_requests
        }
        return {
            r.py_request_id
            for r in sample_state.requests
            if (r.parent_request_id if r.is_child else r.py_request_id
                ) in group_ids
        }

    def _handle_nonfinite_logits(self,
                                 sample_state: Optional[SampleState]) -> None:
        """Fail the requests a completed batch flagged non-finite (``SampleState.nonfinite_requests``).

        Call it where the batch's guided decoding failures are handled: after
        _update_requests and, with the overlap scheduler, after the next batch
        was sampled, so no in-flight sampling still uses a failed request's
        sampler resources.
        """
        failing = self._nonfinite_failing_ids(sample_state)
        if not failing:
            return
        # Caused by one request's inputs, not by server health: fail only
        # those requests and leave the error budget alone.
        failed = [
            r for r in sample_state.requests
            if r.py_request_id in failing and r in self.active_requests
        ]
        if not failed:
            return
        logger.warning(
            f"Failing request(s) {sorted(failing)}: non-finite logits or hidden states"
        )
        self._handle_errors(NONFINITE_LOGITS_ERROR,
                            requests=failed,
                            charge_budget=False)

    def _accumulate_spec_dec_stats(self, sample_state: SampleState) -> None:
        """Accumulate per-request spec-decode acceptance stats for one step.

        Runs right after Sampler.update_requests, which writes the paired
        (py_num_accepted_draft_tokens, py_num_draft_tokens_verified) counters
        for exactly the requests in sample_state. Consuming (and resetting)
        py_num_draft_tokens_verified here counts each verified step exactly
        once, immune to scheduling gaps, response-emission skips, and the
        samplers/drafters replacing py_draft_tokens with the next step's
        (padded) buffer before responses are handled.
        """
        requests = sample_state.requests
        if not requests:
            return
        max_draft_len = self.max_draft_len
        acc_mod = spec_host.get(spec_host.SPEC_HOST_ACCUMULATE_STATS_ENV_VAR)
        if acc_mod is not None:
            spec_host.log_engaged(
                "fast_accumulate_spec_stats",
                "PyExecutor._accumulate_spec_dec_stats",
            )
            acc_mod.fast_accumulate_spec_stats(requests, max_draft_len)
            return
        # Per-request hot loop: bound-type attribute reads are hoisted.
        for request in requests:
            drafted_step = request.py_num_draft_tokens_verified
            if drafted_step <= 0:
                continue
            request.py_num_draft_tokens_verified = 0
            py_num_accepted = request.py_num_accepted_draft_tokens
            # Clamp the drafted count to max_draft_len: with
            # tree-based drafting the request carries up to
            # max_total_draft_tokens draft tokens, but at most
            # max_draft_len (the max path length) of them can be accepted
            # in one step, so the acceptance-rate denominator counts paths,
            # not trees. No-op for linear chains (drafted_step <=
            # max_draft_len there).
            drafted = (min(drafted_step, max_draft_len)
                       if max_draft_len > 0 else drafted_step)
            request.py_total_draft_tokens += drafted
            request.py_total_accepted_draft_tokens += py_num_accepted
            # Grow rather than clamp. max_draft_len can exceed the arrays'
            # initial capacity under tree drafting, and truncating here would
            # silently drop every position past it -- leaving the arrays
            # unable to reconcile with py_total_accepted_draft_tokens, which
            # is exact. The Prometheus label-cardinality bound is enforced in
            # MetricsCollector, not here, so per-request accuracy and metrics
            # cardinality no longer share one constant.
            per_pos_drafted = request.py_per_pos_drafted
            if drafted_step > len(per_pos_drafted):
                per_pos_drafted.extend([0] *
                                       (drafted_step - len(per_pos_drafted)))
            for pos in range(drafted_step):
                per_pos_drafted[pos] += 1
            if py_num_accepted > 0:
                per_pos_accepted = request.py_per_pos_accepted
                if py_num_accepted > len(per_pos_accepted):
                    per_pos_accepted.extend(
                        [0] * (py_num_accepted - len(per_pos_accepted)))
                for pos in range(py_num_accepted):
                    per_pos_accepted[pos] += 1

    def _handle_errors(self,
                       error_msg: Optional[str] = None,
                       *,
                       requests: Optional[List[LlmRequest]] = None,
                       charge_budget: bool = True,
                       fatal_is_collective_aligned: bool = False) -> None:
        """Fail requests and optionally initiate shutdown on fatal errors.

        When ``charge_budget`` is True (the default), classifies the error
        via the error budget.  If deemed fatal (immediate-fatal pattern or
        budget exhausted), **all** active requests are failed and a shutdown
        is enqueued.  Otherwise only the requests in *requests* are failed.

        On the non-fatal (survivable) path, a request whose KV blocks are
        still read or written by an unpinned transfer is not failed here:
        its failure is parked and applied by
        ``_sweep_transfer_held_failures`` once the transfer releases the
        blocks (see ``_transfer_owns_request_blocks``).

        When ``charge_budget`` is False, the error is treated as a
        per-request failure unless the executor was already marked fatal by
        the caller. The error budget is not consumed. Use this for
        request-scoped errors (validation, KV-transfer timeout,
        guided-decoder) that should not affect server health, and for the
        cleanup phase of an already-classified fatal error.

        .. note::
            The ``charge_budget=False`` path reuses the full
            ``_handle_errors`` machinery (queue drain, response
            enqueue, terminate) even though it only needs to fail a
            single request.  A future improvement would be to extract
            a lightweight ``_fail_request(request, error_msg)`` helper
            for request-scoped failures, keeping ``_handle_errors``
            focused on system-level errors that may crash the engine.

        Args:
            error_msg: Human-readable error description.  Defaults to
                ``"error"`` when ``None``.
            requests: Subset of active requests to fail.  When ``None``
                (or when the error is fatal), all ``active_requests`` are
                failed.
            charge_budget: Whether to consume the error budget.  Set to
                False for request-scoped errors that should not affect
                server health.
        """
        error_responses: Dict[int, LlmResponse] = {}
        error_msg = error_msg or "error"
        connector = getattr(self, "kv_connector_manager", None)
        if self.enable_attention_dp and connector is not None:
            pending = connector.get_pending_transfer_requests()
            if self._kv_connector_failed or (pending and
                                             (requests is None
                                              or any(req.request_id in pending
                                                     for req in requests))):
                # Rank-local raise: _event_loop_wrapper arms the rank-crash
                # watchdog and hard_kill_on_rank_crash, propagating MPI abort
                # or SIGKILL so peers cannot remain stuck in collectives. TP1
                # instead retains DMA resources under a process-wide owner.
                self._kv_connector_fail(error_msg)
        multi_rank_adp = (self.enable_attention_dp
                          and self.dist.world_size != 1)
        # ``fatal_is_collective_aligned`` is set only by the synchronized caller
        # (the coordinator's handle_errors_synced, through fail_fatal after its
        # world allreduce), which
        # guarantees every ADP rank enters the fatal path in the same collective
        # order. Do NOT infer it from ``self._fatal_error is not None``: a
        # rank-local setter would then route into a tp_gather while peers are
        # elsewhere, recreating the desync this path exists to prevent.

        budget_fatal = (self._error_budget.consume(error_msg)
                        if charge_budget else False)
        is_fatal = self._fatal_error is not None or budget_fatal
        if budget_fatal and self._error_budget.budget < 1e-9:
            logger.error(f"Error budget exhausted "
                         f"(budget={self._error_budget.budget:.3f}), "
                         "treating as fatal")

        if is_fatal:
            if self._fatal_error is None:
                self._fatal_error = RuntimeError(f"Fatal error: {error_msg}")
            # Wake the response waiters, as a shutdown request does.
            mark_shutdown(self, getattr(self, "_response_channel", None))
            logger.error(
                f"Fatal error detected, initiating shutdown: {error_msg}")
            requests = None
            # Publish parked failures with everything else. Group-owned GEN
            # receives still pass through physical retirement below.
            self._held_transfer_failures().clear()

            # Drain waiting_queue so that queued-but-not-yet-activated
            # requests don't get picked up on the next iteration.
            # These are RequestQueueItems (not yet LlmRequests), so we
            # fail them via error responses.  Buffer all responses and
            # call _enqueue_responses once after the loop so every rank
            # enters the same number of collectives (attention-DP /
            # gather-all modes use collective gathers internally).
            waiting_responses: List[Tuple[int, LlmResponse]] = []
            if self._early_host_work or self._overlap_ctx_finish_first:
                # The drain consumes control items too. Close admission now,
                # but leave the shutdown marker for the next rank broadcast.
                self.executor_request_queue.close_admission()
            queued = drain_queued_items(self.waiting_queue,
                                        self.executor_request_queue)
            if self._early_host_work or self._overlap_ctx_finish_first:
                queued = itertools.chain(queued, self.request_accumulated)
                self.request_accumulated = []
            for item in queued:
                if (self.gather_all_responses
                        or self.dist.rank == 0) and item.request is not None:
                    waiting_responses.append(
                        (item.id,
                         LlmResponse(request_id=item.id,
                                     error_msg=error_msg,
                                     client_id=getattr(item.request,
                                                       'client_id', None))))
            # Items staged for post-launch admission left the queue but are
            # not active yet; fail them here too. Staged items are this rank's
            # own, so every rank answers for its items (the gather collects).
            staged, self._postlaunch_items = self._postlaunch_items or [], []
            for item in staged:
                if item.request is not None:
                    waiting_responses.append(
                        (item.id,
                         LlmResponse(request_id=item.id,
                                     error_msg=error_msg,
                                     client_id=getattr(item.request,
                                                       'client_id', None))))

            if not multi_rank_adp:
                if waiting_responses:
                    self._enqueue_responses(waiting_responses)
                    logger.info(
                        f"Drained {len(waiting_responses)} queued requests "
                        "on fatal error")
            elif fatal_is_collective_aligned:
                # Synchronized fatal: every ADP rank enters this drain gather
                # together, so issue it even when this rank has no queued
                # responses, to stay peer-aligned.
                self._enqueue_responses(waiting_responses)

        failed_requests = (list(self.active_requests)
                           if requests is None else requests)
        if not is_fatal:
            # Async work enqueued before the failure -- the model engine's
            # input H2D copy in particular -- can still be reading the failed
            # requests' host-side buffers, and the frees below rewrite host
            # page metadata in place. Wait for the copy before releasing
            # anything. Skipped on the fatal path: the executor exits instead
            # of reusing resources, and a wedged device must not block the
            # teardown.
            try:
                self._wait_for_model_engine_input_copy()
            except Exception as copy_wait_error:
                logger.warning("Input-copy wait before error cleanup failed: "
                               f"{copy_wait_error}")

            # A KV transfer that still reads or writes a request's blocks
            # without holding a pin (a generation-side receive, a pipelined
            # chunk before the final send) makes freeing unsafe: the blocks
            # would be reallocated while the fabric touches them. Park those
            # failures; _sweep_transfer_held_failures fails them once the
            # transfer lets go. Pinned sends (in the async transfer manager)
            # fail now and have only their free deferred by
            # _terminate_request.
            held_requests = [
                request for request in failed_requests
                if self._transfer_owns_request_blocks(request)
            ]
            # A held context request's pipelined send never gets its last
            # chunk. Cancel it so the send reaper retires the session once
            # its writes drain; a session retired here no longer holds it.
            for request in held_requests:
                if getattr(request, "is_context_only_request", False) is True:
                    self.disagg.request_cancellation(request)
            held_requests = [
                request for request in held_requests
                if self._transfer_owns_request_blocks(request)
            ]
            if held_requests:
                held_ids = {id(request) for request in held_requests}
                failed_requests = [
                    request for request in failed_requests
                    if id(request) not in held_ids
                ]
                parked = self._held_transfer_failures()
                for request in held_requests:
                    parked.setdefault(id(request), (request, error_msg))
                logger.warning(
                    f"Deferring failure of {len(held_requests)} request(s) "
                    "whose KV blocks a transfer still owns")
        # The sequences of an n>1 request share one client result, which the
        # first error response ends; a second one crashes the response path.
        for request in failed_requests:
            req_id = request.py_request_id
            request.py_request_termination_requested = True
            if is_fatal:
                self.disagg.retain_fatal_gen_receive(request)
            request.state = LlmRequestState.GENERATION_COMPLETE
            # A context request failing before its first chunk completed has
            # written no KV. Tag it so the V1 KV-cache release skips the
            # block-reuse store: the legacy releaseBlocks fallback would
            # otherwise publish the unwritten blocks under the prompt's keys,
            # corrupting later requests that share the prefix. getattr
            # defaults keep non-LlmRequest objects (e.g. the disagg
            # coordinator's TransferRequest) untagged.
            if (getattr(request, "context_remaining_length", 0) > 0 and getattr(
                    request, "context_current_position", None) == 0):
                request.py_kv_reuse_poisoned = True
            # A failure parked earlier is the outcome; a later error does not
            # replace it.
            held = self._held_transfer_failures().pop(id(request), None)
            group = getattr(request, "py_sequence_group", None)
            if group is not None:
                if group.error_sent:
                    continue
                group.error_sent = True
                if group.size > 1:
                    # Its surviving sequences retire in _handle_responses.
                    self._ended_sequence_groups()[id(group)] = group
            group_id = (request.parent_request_id if getattr(
                request, "is_child", False) else req_id)
            # The group answers under its parent's id, which callers await.
            error_responses[group_id] = LlmResponse(
                request_id=group_id,
                error_msg=error_msg if held is None else held[1],
                client_id=request.py_client_id,
                ends_sequence_group=group is not None and group.size > 1)
        if requests is None:
            parked = self._held_transfer_failures()
            if parked:
                held_ids = {id(request) for request, _ in parked.values()}
                self.active_requests = [
                    request for request in self.active_requests
                    if id(request) in held_ids
                ]
            else:
                self.active_requests.clear()
        else:
            self.active_requests = [
                request for request in self.active_requests
                if request not in failed_requests
            ]
        defer_termination = False
        publish_immediately = False
        if is_fatal:
            if multi_rank_adp:
                if fatal_is_collective_aligned:
                    # Synchronized fatal: all ranks agree and march through the
                    # aligned publish/terminate collectives together, so publish
                    # here instead of diverging.
                    publish_immediately = True
                else:
                    # A novel rank-local fatal can be observed by one ADP rank
                    # before its peers reach their next collective. Do not issue
                    # tp_gather here: it would desynchronize the group exactly
                    # like a rank-local non-fatal response. Skip the gather and
                    # raise below; the distributed supervisor tears down peers.
                    logger.error(
                        "Skipping rank-local fatal response gather under ADP")
            else:
                publish_immediately = True
        elif multi_rank_adp:
            # Under attention DP, _enqueue_responses performs a tp_gather
            # that every rank must enter in the same order. Non-fatal errors
            # (e.g. a failed disagg KV transfer) are observed by a single
            # rank, so enqueueing here would pair this rank's gather against
            # a different collective on its peers — typically the per-step
            # tp_allgather(batch_size) — corrupting both sides. Buffer the
            # responses instead; every rank flushes the buffer together at
            # _flush_pending_transfer_responses.
            self._pending_transfer_responses.extend(error_responses.items())
            self._pending_response_terminations.extend(failed_requests)
            defer_termination = True
        else:
            # Without multi-rank ADP there is no rank-divergent collective, so
            # publish the error immediately.
            publish_immediately = True

        if publish_immediately:
            # A fatal executor exits before the next normal flush; a non-ADP
            # executor has no rank-divergent collective. Both can publish the
            # current errors plus any previously buffered terminal responses.
            pending = self._pending_transfer_responses
            self._pending_transfer_responses = []
            pending_terminations = self._pending_response_terminations
            self._pending_response_terminations = []
            self._publish_responses_and_terminate(
                pending + list(error_responses.items()), pending_terminations)

        if not defer_termination:
            for request in failed_requests:
                self._terminate_request(request)

        if self._fatal_error is not None:
            self.executor_request_queue.enqueue_shutdown_request()
            if multi_rank_adp and not fatal_is_collective_aligned:
                # Only a novel rank-local fatal raises to force local teardown;
                # a synchronized fatal has already published in lockstep and
                # tears down every rank together via is_shutdown.
                # _event_loop_wrapper arms the crash watchdog and then
                # reports it if it is an out-of-memory error.
                raise self._fatal_error

        # Started only now, after the error responses are out, and built on
        # its own thread: a report takes time, and neither the clients nor
        # this loop (and the TP peers at its next collective) wait for it.
        # An out-of-memory error that reaches here escaped its caller,
        # whether PyTorch or native code (cuBLAS, NCCL, C++ pools) failed to
        # allocate. A no-op when the monitor is off, the error is unrelated,
        # or the monitor follows another executor.
        monitor_triggers.notify_error(error_msg,
                                      owner=getattr(self,
                                                    "_memory_monitor_token",
                                                    None),
                                      background=True)

    def _has_pending_response(self, request: LlmRequest) -> bool:
        # A sequence group's error is buffered under its parent's id.
        keys = {request.py_request_id}
        if getattr(request, "is_child", False):
            keys.add(request.parent_request_id)
        return any(req_id in keys
                   for req_id, _ in self._pending_transfer_responses)

    def _can_release_allocation(self, request: LlmRequest) -> bool:
        """Whether execution owners permit allocation release; PP consensus is separate.

        Load ownership is checked independently of load-cancellation registration.
        Legacy connector-only saves pin detached blocks and allow early teardown;
        V2 saves and transceiver sends retain the request's allocation itself.
        """
        if self._is_preemption_pending(request):
            return False
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None and connector.has_pending_load(request):
            return False
        if (getattr(self, "_is_kv_manager_v2", False)
                or getattr(self, "kv_cache_transceiver", None) is not None):
            transfers = getattr(self, "async_transfer_manager", None)
            if (transfers is not None and request.py_request_id
                    in transfers.requests_in_transfer()):
                return False
        return True

    def _can_release_request(self, request: LlmRequest) -> bool:
        """Whether allocation and response owners permit terminal teardown."""
        return (self._can_release_allocation(request)
                and not self._has_pending_response(request))

    def _terminate_request(self,
                           request: LlmRequest,
                           *,
                           for_recompute: bool = False) -> None:
        """Record terminal intent and release once all owners permit teardown.

        The coordinator retries retained receives, connector completion retries
        loads and preemption saves, and the final transfer claim retries saves
        and sends. Staged responses retry after publication. PP consensus calls
        `_on_disagg_pp_termination`; its agreement survives any remaining owner.
        """
        if request.py_request_terminated:
            return
        request.py_request_termination_requested = True
        if self.disagg.defer_gen_termination(request) is True:
            return
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None:
            connector.release_unstarted_prefix_loads(request)
            if connector.defer_load_termination(request):
                return
        if self._has_pending_response(request):
            # A second transfer owner can finish before the first owner's
            # staged response is flushed. Keep routing until that publication.
            if not any(req is request
                       for req in self._pending_response_terminations):
                self._pending_response_terminations.append(request)
            return
        if not self._can_release_request(request):
            return
        # Dummy requests don't participate in disagg KV cache transfers,
        # so they must bypass the PP termination handler to avoid stale
        # sequences in the KV cache manager (the handler delays removal,
        # but the dummy ID is reused every iteration).
        if (self._disagg_pp_termination_handler is not None
                and not request.is_dummy_request
                and not request.py_request_pp_termination_agreed):
            self._disagg_pp_termination_handler.terminate(request)
        elif for_recompute:
            self._do_terminate_request(request, for_recompute=True)
        else:
            self._do_terminate_request(request)

    def _free_request_resources(self,
                                request: LlmRequest,
                                *,
                                for_recompute: bool = False) -> None:
        """Release execution resources without removing response routing."""
        route_capture = getattr(getattr(self, "model_engine", None),
                                "route_capture", None)
        if request.py_request_resources_released:
            if not for_recompute and route_capture is not None:
                route_capture.free(request.py_request_id)
            return
        connector = getattr(self, "kv_connector_manager", None)
        if (self.enable_attention_dp and connector is not None
                and connector.has_pending_transfers(request.request_id)):
            self._kv_connector_fail(
                f"Attempted to release request {request.request_id} with pending DMA"
            )
        self.sampler.release_request(request)
        self.resource_manager.free_resources(request)
        if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
            with disagg_diagnostics.suppress_diagnostic_errors():
                if request.is_context_only_request:
                    disagg_diagnostics.emit_request_event(
                        "ctx_source_kv_released",
                        request,
                        side="ctx",
                        rank=self.global_rank,
                        dist=self.dist,
                        prompt_tokens=request.prompt_len,
                        state=request.state.name,
                        source_kv_request_owned=False,
                    )
        self._prefetched_request_ids.discard(request.py_request_id)
        self.disagg.forget_request(request)
        for engine in (self.model_engine, self.draft_model_engine):
            release = getattr(getattr(engine, "model", None),
                              "release_request_state", None)
            if release is not None:
                release(request.py_request_id)
        if route_capture is not None:
            if for_recompute:
                route_capture.prepare_recompute(request.py_request_id)
            else:
                route_capture.free(request.py_request_id)
        request.py_request_resources_released = True

    def _do_terminate_request(self,
                              request: LlmRequest,
                              *,
                              for_recompute: bool = False) -> None:
        if request.py_request_terminated:
            return
        if not self._can_release_request(request):
            if (request.py_request_pp_termination_agreed
                    and self._can_release_allocation(request)):
                # PP peers release their allocations at consensus. Buffered
                # responses retain routing until publication, but not KV slots.
                if for_recompute:
                    self._free_request_resources(request, for_recompute=True)
                else:
                    self._free_request_resources(request)
            self._terminate_request(request)
            return
        if for_recompute:
            self._free_request_resources(request, for_recompute=True)
        else:
            self._free_request_resources(request)
        # Cancellation and request-scoped failures can terminate before the
        # normal post-prefill release point, including with a partial buffer.
        self._release_multimodal_resources(request)
        # Finished requests can remain in the last batch. Generation no longer
        # needs the retained MRoPE delta, including its CUDA IPC storage.
        if request.is_finished:
            if getattr(request, "py_mrope_position_delta", None) is not None:
                request.py_mrope_position_delta = None
            mm_data = getattr(request, "py_multimodal_data", None)
            if mm_data:
                mm_data.clear()
        if getattr(request, "py_encoder_output", None) is not None:
            request.py_encoder_output = None
            request.py_encoder_output_ready_event = None
        self._retire_request_id_if_unowned(request)
        request.py_request_terminated = True

    def _retire_request_id_if_unowned(self, request: LlmRequest) -> None:
        """Retire an ID after overlapping work and transfer claims have ended."""
        if request.is_dummy or request.py_request_id_release_notified:
            return
        if self._overlap_request_id_holds.get(id(request), 0):
            self._overlap_deferred_request_id_releases[id(request)] = request
            return
        transfers = getattr(self, "async_transfer_manager", None)
        if (transfers is not None
                and request.py_request_id in transfers.requests_in_transfer()):
            return
        self._notify_request_id_retirement(request)
        request.py_request_id_release_notified = True

    def _notify_request_id_retirement(self, request: LlmRequest) -> None:
        """Report local retirement and release an eligible response route."""
        group = getattr(request, "py_sequence_group", None)
        group_retired = (
            group is not None
            and (request.is_finished
                 or request.state == LlmRequestState.DISAGG_TRANS_ERROR)
            and (group.size == 1 or group.retire(request.py_request_id)))
        group_ended_and_retired = group_retired and group.error_sent is True
        if group_ended_and_retired:
            self._ended_sequence_groups().pop(id(group), None)
        release_queue = group is None or group.size == 1 or group_retired
        # Rank zero removes a multi-rank route with the final reservation.
        release_local_route = (
            (self.dist.rank == 0 and self.dist.world_size == 1)
            or (self.gather_all_responses and self.dist.rank != 0))
        if release_queue and release_local_route:
            key = (request.parent_request_id if getattr(
                request, "is_child", False) else request.py_request_id)
            self._response_channel.release(key)
            if (group_ended_and_retired and self.gather_all_responses
                    and self.dist.rank != 0):
                if self._staged_responses:
                    self._staged_retirements = [*self._staged_retirements, key]
                else:
                    self._response_channel.retire(key)
        parent_id = request.parent_request_id if request.is_child else None
        if self.enable_attention_dp and self.dist.pp_size > 1:
            self._pending_pp_request_id_releases.append(
                (request.py_request_id, parent_id))
            return
        cp_replicated = (self.dist.cp_size > 1 if self.enable_attention_dp else
                         self.dist.world_size > 1)
        if not cp_replicated and self.dist.rank == 0:
            self._release_request_id_on_admitting_rank(request.py_request_id,
                                                       parent_id)
        else:
            self._pending_request_id_releases.append(
                (request.py_request_id, parent_id))

    def _release_request_id_on_admitting_rank(self, request_id: int,
                                              parent_id: Optional[int]) -> None:
        if self._staged_responses:
            self._staged_request_id_releases.append((request_id, parent_id))
            return
        retired_parent_id = self.executor_request_queue.release_request_id(
            request_id,
            parent_id,
            response_channel=(self._response_channel
                              if self.dist.world_size > 1 else None))
        if retired_parent_id is not None:
            self._response_channel.retire(retired_parent_id)

    def _on_disagg_pp_termination(self, request: LlmRequest) -> None:
        """Finish a PP-synchronized termination and any deferred recompute."""
        request_id = request.py_request_id
        # A buffered response can retain routing after allocation release.
        # The completed vote stays valid while remaining owners drain.
        request.py_request_pp_termination_agreed = True
        if request_id not in self._pending_recompute_pause_ids:
            self._do_terminate_request(request)
            return

        should_recompute = (any(active_request is request
                                for active_request in self.active_requests)
                            and not request.is_finished)
        if should_recompute:
            self._free_request_resources(request, for_recompute=True)
            self._pause_recompute_request(request)
        else:
            # Cancellation or failure made this request terminal while its
            # recompute teardown was waiting for PP consensus.
            self._do_terminate_request(request)

        self._pending_recompute_pause_ids.remove(request_id)
        self.inflight_req_ids.erase(request_id)

    def _is_request_in_transmission(self, request) -> bool:
        """Check if a request's KV cache may still be read by the fabric.

        The request state only tracks the compute phase. Under pipelined
        transfer a chunk can be in flight while the request is still being
        prefilled, so the transceiver's own ownership record has to be
        consulted as well.
        """
        if (request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
                or request.state
                == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS):
            return True
        return (self.kv_cache_transceiver is not None
                and self.kv_cache_transceiver.has_inflight_transfer(request))

    def _transfer_owns_request_blocks(self, request) -> bool:
        """Whether a KV transfer still touches this request's blocks unpinned.

        Context sends that reached ``start_transfer`` pinned their blocks (the
        async transfer manager holds the claim), so failing the request now is
        safe. Everything else in transmission -- a generation-side receive, a
        pipelined chunk before the final send -- has the fabric reading or
        writing unpinned blocks, so freeing must wait for the transfer.
        """
        if getattr(self, "kv_cache_transceiver", None) is None:
            return False
        try:
            if not self._is_request_in_transmission(request):
                return False
        except Exception:
            # Non-LlmRequest objects (e.g. the disagg coordinator's
            # TransferRequest) can flow through _handle_errors; they own no
            # KV blocks of their own.
            return False
        transfers = getattr(self, "async_transfer_manager", None)
        return not (transfers is not None and getattr(
            request, "py_request_id", None) in transfers.requests_in_transfer())

    def _ended_sequence_groups(self) -> Dict[int, SequenceGroupState]:
        """Sequence groups whose error was sent and not every sequence retired, by id.

        Holding the group keeps its id from being reused while listed. Lazy,
        like ``_held_transfer_failures``.
        """
        ended = getattr(self, "_ended_groups", None)
        if ended is None:
            ended = self._ended_groups = {}
        return ended

    def _held_transfer_failures(self) -> Dict[int, Tuple[LlmRequest, str]]:
        """Parked transfer-held failures, created on first touch.

        Lazy so partially constructed executors (tests build shells with
        object.__new__ that skip __init__) can run the error and loop
        paths without pre-seeding the field.
        """
        held = getattr(self, "_transfer_held_failures", None)
        if held is None:
            held = self._transfer_held_failures = {}
        return held

    def _sweep_transfer_held_failures(self) -> None:
        """Fail parked requests once no transfer owns their blocks.

        Runs after the disagg polls and before scheduling so a request whose
        transfer completed this iteration is failed before it can be admitted
        to a batch.
        """
        parked = self._held_transfer_failures()
        if not parked:
            return
        for key, (request, error_msg) in list(parked.items()):
            if request not in self.active_requests:
                # Another path (transfer-error consensus, cancellation,
                # shutdown) already finished this request.
                del parked[key]
                continue
            if self._transfer_owns_request_blocks(request):
                continue
            del parked[key]
            self._handle_errors(error_msg,
                                requests=[request],
                                charge_budget=False)

    def _retiring_gen_model_ids(self,
                                requests: Iterable[LlmRequest]) -> set[int]:
        """Exclude cancelled model-idle GEN candidates from admission and first-token success."""
        tc = getattr(self, "kv_cache_transceiver", None)
        if tc is None or self.disagg.supports_group_receive_cancellation is not True:
            return set()
        closed_wires = tc.closed_gen_admission_ids()
        return {
            req.py_request_id
            for req in requests if req.state in (
                LlmRequestState.DISAGG_GENERATION_INIT,
                LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
            ) and tc.supports_idle_request_cancellation(req) is True and (
                req.py_kv_receive_cancel_outcome is not None
                or get_unique_rid(req) in closed_wires)
        }

    def _context_first_harvest_ids(self) -> set[int]:
        """Identify cancelled CTX work that the previous batch still owns.

        Returns:
            Request IDs to exclude from scheduling, not to retire here.
        """
        previous = getattr(self, "previous_batch", None)
        if (previous is None or self.kv_cache_transceiver is None
                or self.dist.pp_size != 1
                or getattr(self, "is_encoder_decoder", False)
                or getattr(self, "_mm_encoder_item_scheduling_enabled", False)):
            return set()
        # The ordinary prefill scheduler handles both text and multimodal chunks.
        cancelled = set(self.canceled_req_ids)
        held = set()
        for req in previous.scheduled_requests.context_requests:
            cancel_id = req.parent_request_id if req.is_child else req.py_request_id
            if (cancel_id in cancelled and req.is_context_only_request
                    and self.supports_logical_context_cancellation(req)):
                held.add(req.py_request_id)
        return held

    def _cancelled_disagg_model_request_ids(self) -> set[int]:
        """Identify qualified model work whose next scheduling is cancelled.

        This is an admission decision, not permission to finish or free a
        request. The active list continues to own requests while their prior
        model batch or transfer accesses settle.

        Returns:
            Executor request IDs excluded from further model scheduling.
        """
        if (not getattr(self, "canceled_req_ids", None)
                or self.kv_cache_transceiver is None or self.dist.pp_size != 1):
            return set()
        replicated_gen_cancel = self.disagg.requires_gen_cancellation_consensus
        if self._kv_connector_moves_kv and not replicated_gen_cancel:
            return set()
        restricted_model = (
            getattr(self, "is_encoder_decoder", False)
            or getattr(self, "_mm_encoder_item_scheduling_enabled", False))
        cancel_ids = set(self.canceled_req_ids)
        model_ids = set()
        for request in self.active_requests:
            cancel_id = (request.parent_request_id
                         if request.is_child else request.py_request_id)
            replicated_gen = replicated_gen_cancel and request.is_generation_only_request
            if (cancel_id not in cancel_ids or
                ((restricted_model or request.py_multimodal_params is not None)
                 and not replicated_gen)
                    or not (request.is_context_only_request
                            or request.is_generation_only_request)):
                continue
            if request.state not in (LlmRequestState.CONTEXT_INIT,
                                     LlmRequestState.GENERATION_IN_PROGRESS):
                # A pending receive cancellation closes future KV admission and
                # decode too, even before the request has entered a model batch.
                if not (request.is_generation_only_request and
                        (self.disagg.supports_group_receive_cancellation
                         or self.kv_cache_transceiver.
                         supports_no_context_gen_cancellation(request) is True)
                        and self.kv_cache_transceiver.
                        supports_idle_request_cancellation(request) is True
                        and request.state in (
                            LlmRequestState.DISAGG_GENERATION_INIT,
                            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
                        )):
                    continue
            if (self.kv_cache_transceiver.supports_idle_request_cancellation(
                    request) is True or replicated_gen):
                model_ids.add(request.py_request_id)
        return model_ids

    def _cancel_waiting_disagg_requests(
            self, new_requests: List[LlmRequest]) -> List[LlmRequest]:
        """Progress qualified cancellations without submitting another batch.

        Requests in the previous batch remain at its post-sampler boundary,
        including context chunks that produce no sampled tokens. Other model
        requests can retire here without waiting for a new forward to run.
        Transfer-only requests can be cancelled before peer readiness admits
        more work, but stay rooted until the transceiver authorizes retirement.
        Responses and termination use the existing rank-synchronized flush.

        Args:
            new_requests: Requests activated in this scheduling iteration.

        Returns:
            Newly activated requests that were not retired by cancellation.
        """
        if self.kv_cache_transceiver is None:
            return new_requests
        replicated_gen_cancel = self.disagg.requires_gen_cancellation_consensus
        if self._kv_connector_moves_kv and not replicated_gen_cancel:
            # A connector owns its requests' cancellation, except where the
            # replicated GEN consensus runs: those requests retire only through
            # the rank vote, which this rank must join even with a connector.
            return new_requests
        if not self.canceled_req_ids and not replicated_gen_cancel:
            return new_requests

        supports_idle_cancel = self.kv_cache_transceiver.supports_idle_request_cancellation
        cancel_queued = supports_idle_cancel() is True
        cancelled_ids = set(self.canceled_req_ids)
        if cancel_queued:
            self.waiting_queue.remove_by_ids(cancelled_ids)
        new_ids = {req.py_request_id for req in new_requests}
        cancelled_model_ids = self._cancelled_disagg_model_request_ids()
        previous_batch = getattr(self, "previous_batch", None)
        previous_ids = ({
            req.py_request_id
            for req in previous_batch.scheduled_requests.all_requests()
        } if previous_batch is not None else set())
        cancelled_model_ids.difference_update(previous_ids)
        ready_to_cancel = []
        retired_ids = set()
        failed_ids = set()
        handled_cancel_ids = set()
        for request in self.active_requests:
            cancel_id = (request.parent_request_id
                         if request.is_child else request.py_request_id)
            if cancel_id not in cancelled_ids or request.is_finished:
                continue
            context_waiting = (
                request.is_context_only_request
                and (request.py_request_id in new_ids or request.state
                     == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER))
            generation_waiting = (
                request.is_generation_only_request and request.state in (
                    LlmRequestState.DISAGG_GENERATION_INIT,
                    LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
                    LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
                    LlmRequestState.DISAGG_TRANS_ERROR,
                ))
            model_cancelled = request.py_request_id in cancelled_model_ids
            legacy_gen_waiting = replicated_gen_cancel and (generation_waiting
                                                            or model_cancelled)
            if legacy_gen_waiting and request.py_request_id in previous_ids:
                continue
            if (not (context_waiting or generation_waiting or model_cancelled)
                    or (supports_idle_cancel(request) is not True
                        and not legacy_gen_waiting)):
                continue
            if model_cancelled and not self._try_cancel_request(request):
                continue
            if (legacy_gen_waiting
                    and getattr(self, "kv_connector_manager", None) is not None
                    and not self._try_cancel_request(request)):
                # A connector still holds asynchronous work for this request (a
                # pending load termination or preemption). Its retirement must
                # wait for the connector hooks, exactly like local cancellation
                # would, but the consensus batch vote still runs below.
                continue
            if (generation_waiting
                    and id(request) in self._held_transfer_failures()):
                # Progress retirement without replacing the earlier executor error.
                if self.disagg.request_cancellation(request, failed=True):
                    request.state = LlmRequestState.DISAGG_TRANS_ERROR
                continue
            outcome = (self.disagg.cancel_gen_logically(request) if
                       generation_waiting else ReceiveCancellation.NOT_HANDLED)
            if outcome is ReceiveCancellation.FAILED:
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
            logically_cancelled = outcome is ReceiveCancellation.CANCELLED
            # Even an unsubmitted CTX request may be in the transceiver's
            # peer-info wait set. Cancel there before a late ready can revive it.
            if not logically_cancelled and not self.disagg.request_cancellation(
                    request):
                continue
            ready_to_cancel.append(request)

        if replicated_gen_cancel:
            ready_to_cancel, propagated_ids, completed_ids = (
                self.disagg.align_gen_cancellation(ready_to_cancel,
                                                   self.active_requests,
                                                   self.canceled_req_ids))
            self.canceled_req_ids[:] = sorted(propagated_ids)
        else:
            completed_ids = set()

        for request in ready_to_cancel:
            cancel_id = (request.parent_request_id
                         if request.is_child else request.py_request_id)
            handled_cancel_ids.add(cancel_id)
            if request.state == LlmRequestState.DISAGG_TRANS_ERROR:
                # Keep the failure outcome. The pending cancel must no longer
                # block the coordinator's rank-synchronized error cleanup.
                failed_ids.add(request.py_request_id)
                continue
            if (getattr(request, "py_kv_transfer_timed_out", False)
                    or getattr(request, "py_kv_transfer_committed_cause",
                               None) is not None):
                # Count a committed transfer outcome; the client still sees a
                # cancellation.
                self.disagg.record_cancelled_transfer_outcome(request)
            request.py_kv_transfer_timed_out = False
            request.finish_by_reason(FinishReason.CANCELLED)
            request.decoding_iter = request.py_decoding_iter
            if self._kv_connector_moves_kv:
                # A KV-moving connector may hold a save against the blocks this
                # request has filled; give it the same finish handshake the
                # post-batch cancellation path runs before pages are freed.
                self._start_connector_async_save(request)
            response = prepare_response(request, publish_metadata=True)
            if response is not None:
                self._pending_transfer_responses.append(
                    (request.py_request_id, response))
            self._pending_response_terminations.append(request)
            retired_ids.add(request.py_request_id)

        if not cancel_queued:
            self.waiting_queue.remove_by_ids(handled_cancel_ids | completed_ids)
        self.active_requests[:] = [
            req for req in self.active_requests
            if req.py_request_id not in retired_ids
        ]
        active_cancel_ids = {
            req.parent_request_id if req.is_child else req.py_request_id
            for req in self.active_requests
            if req.py_request_id not in failed_ids
        }
        # Items staged for post-launch admission are neither queued nor active
        # yet; keep their cancellations for the pass that sees them active.
        active_cancel_ids.update(item.id
                                 for item in self._postlaunch_items or ())
        self.canceled_req_ids[:] = [
            request_id for request_id in self.canceled_req_ids
            if request_id not in completed_ids and (
                request_id in active_cancel_ids or
                (not cancel_queued and request_id not in handled_cancel_ids))
        ]
        return [
            req for req in new_requests if req.py_request_id not in retired_ids
        ]

    def _progress_context_cancellations(
            self, new_requests: List[LlmRequest]) -> List[LlmRequest]:
        """Cancel qualified model-idle CTX work without waiting for its I/O.

        Retained transfers are visited even after their context result was
        emitted. A previous overlap batch still owns model work and reaches
        the ordinary post-forward cancellation boundary instead.

        Args:
            new_requests: Requests activated before this scheduling boundary.

        Returns:
            Newly activated requests that remain eligible for scheduling.
        """
        if (not self.canceled_req_ids or self.kv_cache_transceiver is None
                or getattr(self, "kv_connector_manager", None) is not None):
            return new_requests
        previous = getattr(self, "previous_batch", None)
        model_owned = ({
            id(req)
            for req in previous.scheduled_requests.all_requests()
        } if previous is not None else set())
        cancelled = set(self.canceled_req_ids)
        transfers = self.async_transfer_manager.requests_in_transfer()
        candidates = {id(req): req for req in self.active_requests}
        candidates.update({id(req): req for req in transfers.values()})
        completed = set()
        deferred = set()
        removed = set()
        for request in candidates.values():
            cancel_id = (request.parent_request_id
                         if request.is_child else request.py_request_id)
            if (cancel_id not in cancelled
                    or not self.disagg.supports_logical_context_cancellation(
                        request)):
                continue
            if (id(request) in model_owned or request.py_request_id in getattr(
                    self, "inflight_req_ids", ())):
                deferred.add(cancel_id)
                continue
            if not self.disagg.request_logical_context_cancellation(request):
                deferred.add(cancel_id)
                continue
            completed.add(cancel_id)
            if (request not in self.active_requests
                    or request.state in (LlmRequestState.GENERATION_COMPLETE,
                                         LlmRequestState.DISAGG_TRANS_ERROR)):
                # Its prior result is immutable; only transfer obligations
                # remain. The reaper, not this notification, retires them.
                continue
            if (getattr(request, "py_kv_transfer_timed_out", False)
                    or getattr(request, "py_kv_transfer_committed_cause",
                               None) is not None):
                # Count a committed transfer outcome; the client still sees a
                # cancellation.
                self.disagg.record_cancelled_transfer_outcome(request)
            request.py_kv_transfer_timed_out = False
            request.finish_by_reason(FinishReason.CANCELLED)
            response = prepare_response(request, publish_metadata=True)
            if response is not None:
                self._pending_transfer_responses.append(
                    (request.py_request_id, response))
            self._pending_response_terminations.append(request)
            removed.add(id(request))
        self.active_requests[:] = [
            req for req in self.active_requests if id(req) not in removed
        ]
        self.canceled_req_ids[:] = [
            rid for rid in self.canceled_req_ids
            if rid not in completed or rid in deferred
        ]
        # This profile is PP1/non-ADP. All TP ranks reach this same boundary;
        # a request with a transfer claim remains protected at termination.
        if removed:
            self._flush_pending_transfer_responses()
        return [req for req in new_requests if id(req) not in removed]

    def _try_cancel_request(self, request: LlmRequest) -> bool:
        """Check if a request can be canceled and attempt cancellation if needed.

        Returns:
            bool: True if the request can be canceled (either successfully cancelled or doesn't need cancellation).
        """
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None:
            connector.release_unstarted_prefix_loads(request)
            if connector.defer_load_termination(request):
                return False
            if self._is_preemption_pending(request):
                # Finishing it now would be undone: the victim's pages are
                # released by the completion that ends the preemption, which
                # then puts it back in context state to be re-prefilled. Held
                # here, the cancellation outlives that and is applied to the
                # request the completion hands back.
                return False
        if self.enable_attention_dp and connector is not None and connector.has_pending_transfers(
                request.request_id):
            # The generic worker API cannot cancel DMA. Defer cancellation
            # until get_finished confirms that the blocks are no longer used.
            return False
        if self.kv_cache_transceiver is None:
            return True

        if (request.is_generation_only_request
                and id(request) in self._held_transfer_failures()
                and self.kv_cache_transceiver.
                supports_idle_request_cancellation(request) is True):
            if self.disagg.request_cancellation(request, failed=True):
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
            return False

        # KV-moving connectors can read destination pages when cancellation
        # finishes the request. Keep that handoff behind physical retirement.
        outcome = (self.disagg.cancel_gen_logically(request)
                   if not self._kv_connector_moves_kv else
                   ReceiveCancellation.NOT_HANDLED)
        if outcome is ReceiveCancellation.CANCELLED:
            return True
        if outcome is ReceiveCancellation.PENDING:
            return False
        if outcome is ReceiveCancellation.FAILED:
            request.state = LlmRequestState.DISAGG_TRANS_ERROR
            # The local destination may already be safe while a TP peer is
            # retaining an accessor. Preserve failure until that access ends.
            return self.disagg.request_cancellation(request)
        if (connector is None
                and self.disagg.supports_logical_context_cancellation(request)):
            if request.py_request_id in getattr(self, "inflight_req_ids", ()):
                return False
            return self.disagg.request_logical_context_cancellation(request)

        async_transfer_manager = getattr(self, "async_transfer_manager", None)
        if (getattr(request, "is_context_only_request", False) is True
                and async_transfer_manager is not None and request.py_request_id
                in async_transfer_manager.requests_in_transfer()):
            if self.disagg.inflight_cancel_active():
                self.disagg.request_cancellation(request)
            return False

        if not self._is_request_in_transmission(request):
            if (request.state == LlmRequestState.DISAGG_GENERATION_INIT
                    and self.kv_cache_transceiver.
                    supports_no_context_gen_cancellation(request) is True):
                # Even a session-free INIT may own cache-manager admission work.
                return self.disagg.request_cancellation(request)
            return True

        if self.disagg.inflight_cancel_active():
            self.disagg.request_cancellation(request)
            return False

        return self.disagg.request_cancellation(request)

    @nvtx_range("_handle_canceled_requests")
    def _handle_canceled_requests(self):
        if len(self.canceled_req_ids) == 0:
            return

        # Create set from list of canceled request ids to speed up canceled test
        canceled_req_ids_set = set(self.canceled_req_ids)

        # Remove canceled requests from the waiting queue
        self.waiting_queue.remove_by_ids(canceled_req_ids_set)

        still_pending_canceled_ids = []
        # The consensus vote needs a transceiver to retire against. Without one no
        # transfer can outlive the local request, so the local finish below is
        # the complete cancellation path (fixture and connector-only executors).
        consensus = (self.kv_cache_transceiver is not None
                     and self.disagg.requires_gen_cancellation_consensus)
        if consensus:
            # Keep cancellation IDs even without a local request until the
            # loop-head vote has checked the other ranks.
            still_pending_canceled_ids.extend(canceled_req_ids_set)
        ready_to_cancel = []
        for request in self.active_requests:
            req_id = request.py_request_id if not request.is_child else request.parent_request_id
            if req_id not in canceled_req_ids_set:
                continue

            if (getattr(request, "is_generation_only_request", False)
                    and consensus):
                still_pending_canceled_ids.append(req_id)
                continue

            if (self.kv_cache_transceiver is not None and
                    self.disagg.supports_logical_context_cancellation(request)
                    and request.state in (LlmRequestState.GENERATION_COMPLETE,
                                          LlmRequestState.DISAGG_TRANS_ERROR)):
                if not self.disagg.request_logical_context_cancellation(
                        request):
                    still_pending_canceled_ids.append(req_id)
                continue

            is_cancelled = self._try_cancel_request(request)
            if is_cancelled:
                ready_to_cancel.append(request)
            else:
                still_pending_canceled_ids.append(req_id)

        aligned = ready_to_cancel
        aligned_ids = {request.py_request_id for request in aligned}
        still_pending_canceled_ids.extend(
            request.parent_request_id if request.is_child else request.
            py_request_id for request in ready_to_cancel
            if request.py_request_id not in aligned_ids)
        for request in aligned:
            if (self._kv_connector_moves_kv
                    and (getattr(request, "py_kv_receive_cancel_outcome",
                                 None) is ReceiveCancellation.FAILED
                         or getattr(request, "py_kv_receive_cancel_disposition",
                                    None) is ReceiveCancellation.FAILED)):
                # Retirement permits error cleanup, not a save of the failed KV.
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
                continue
            if (request.state == LlmRequestState.DISAGG_TRANS_ERROR
                    and request.is_generation_only_request
                    and self.kv_cache_transceiver is not None and
                ((not self._kv_connector_moves_kv and self.kv_cache_transceiver.
                  supports_idle_request_cancellation(request) is True) or
                 (getattr(self, "kv_connector_manager", None) is None
                  and getattr(self.kv_cache_transceiver, "_agent_recovery",
                              False) is True))):
                # Drop the pending cancel so synchronized error cleanup
                # can report the committed failure without rewriting it.
                continue
            # Mark requests as finished, then, we reuse all existing code
            # to clean up the KV cache resources.
            if (getattr(request, "py_kv_transfer_timed_out", False)
                    or getattr(request, "py_kv_transfer_committed_cause",
                               None) is not None):
                # Count a committed transfer outcome; the client still sees a
                # cancellation.
                self.disagg.record_cancelled_transfer_outcome(request)
            request.py_kv_transfer_timed_out = False
            request.finish_by_reason(FinishReason.CANCELLED)
            request.decoding_iter = request.py_decoding_iter
            if self._kv_connector_moves_kv:
                # A request cancelled mid-prefill can have a connector save
                # outstanding against the blocks it has filled so far, and
                # the response pass below frees them as soon as it sees this
                # request finished.
                self._start_connector_async_save(request)
                self._attach_cancel_ctx_phase_params(request)

        # Clear list of requests marked for cancellation and add back those that failed to cancel.
        self.canceled_req_ids.clear()
        if consensus:
            self.canceled_req_ids.extend(sorted(
                set(still_pending_canceled_ids)))
        else:
            self.canceled_req_ids.extend(still_pending_canceled_ids)

    @nvtx_range("_enqueue_responses")
    def _enqueue_responses(self, responses: Iterable[Tuple[int, LlmResponse]]):
        merged, self._merged_transfer_flush = self._merged_transfer_flush, None
        if merged is None:
            self._gather_and_publish_responses(responses)
            return
        # A merged transfer flush: its responses go first in the gather and its
        # requests terminate after the gather has published them.
        self._gather_and_publish_responses(merged[0] + list(responses))
        for request in merged[1]:
            self._terminate_request(request)

    def _gather_and_publish_responses(self,
                                      responses: Iterable[Tuple[int,
                                                                LlmResponse]]):
        self._maybe_record_hang_diagnostic_phase("enqueueing_responses")
        if 0 not in self.dist.mapping.tp_group and not self.gather_all_responses:
            self._maybe_record_hang_diagnostic_phase("response_enqueue_skipped")
            return

        # Normalise to a list before the gather so an empty batch always
        # reaches the transport as `[]` (the CUDA object path's empty-list
        # sentinel is type-exact); inert for the lists callers pass today.
        responses = list(responses)

        if self.enable_attention_dp and self.dist.world_size != 1:
            releases = (self._cp_ready_request_id_releases if self.dist.cp_size
                        > 1 else self._pending_request_id_releases)
            if not self.gather_all_responses:
                # vars(): worker_main sets the hook on the instance, which a Mock stand-in is not.
                packer = vars(self).get("peer_response_packer")
                if packer and self.dist.rank != 0 and responses:
                    responses = packer(responses)
            if releases:
                responses.extend((request_id, _RequestIdRetired(parent_id))
                                 for request_id, parent_id in releases)
            if not self.gather_all_responses:
                responses_list = self.dist.tp_gather(responses)
            else:
                responses_list = self.dist.allgather(responses)
            releases.clear()
            if self.dist.rank == 0 or self.gather_all_responses:
                gather_responses = []
                retired = []
                if responses_list is not None:
                    for resp in responses_list:
                        if resp is None:
                            continue
                        if not isinstance(resp, (list, tuple)):
                            # A non-list contribution means the TP collective
                            # was matched against a *different* collective on
                            # a peer rank (collectives pair by call order, not
                            # by type). A common mismatch partner is the
                            # per-step tp_allgather(batch_size), which makes
                            # the stray payload an int. The gathered data is
                            # corrupt on every rank, so fail fast instead of
                            # raising an opaque TypeError below or silently
                            # enqueueing garbage responses.
                            raise RuntimeError(
                                f"_enqueue_responses: TP collective desync — "
                                f"gathered a {type(resp).__name__} "
                                f"instead of a response list. A peer rank "
                                f"entered a different collective (e.g. "
                                f"tp_allgather(batch_size)); check for "
                                f"per-rank-divergent callers of "
                                f"_enqueue_responses.")
                        first_release = len(resp)
                        while (first_release and isinstance(
                                resp[first_release - 1][1], _RequestIdRetired)):
                            first_release -= 1
                        if first_release != len(resp):
                            retired.extend(
                                (request_id, release.parent_request_id)
                                for request_id, release in resp[first_release:])
                            gather_responses.extend(resp[:first_release])
                        else:
                            gather_responses.extend(resp)
                    responses = gather_responses
        if logger.is_debug_enabled():
            logger.debug(
                f'after gather, rank = {self.dist.rank}, responses = {responses}'
            )

        if self.dist.rank == 0 or self.gather_all_responses:
            # Look up the result queues now: a staged response is published after
            # its request may have terminated, which drops the request's queue.
            routed = self._response_channel.route(
                responses) if responses else []
            # Every response waiter waits for a response or for shutdown, and
            # shutdown wakes the waiters itself, so an empty batch is neither
            # routed nor delivered: delivering it would only wake them.
            if routed:
                if self._stage_responses:
                    if self._staged_responses:
                        self._staged_responses.extend(routed)
                    else:
                        self._staged_at = self._loop_iteration
                        self._staged_responses = routed
                else:
                    self._response_channel.deliver(routed)
            if (self.enable_attention_dp and self.dist.world_size != 1
                    and self.dist.rank == 0):
                for request_id, parent_id in retired:
                    self._release_request_id_on_admitting_rank(
                        request_id, parent_id)
            if routed and self._stage_responses:
                self._maybe_record_hang_diagnostic_phase("responses_staged")
                return
        self._maybe_record_hang_diagnostic_phase("responses_enqueued")

    def _flush_staged_responses(self):
        """Publish the staged responses in order, with one notify."""
        if self._staged_responses:
            staged, self._staged_responses = self._staged_responses, []
            self._response_channel.deliver(staged)
            if self._staged_retirements:
                retired, self._staged_retirements = self._staged_retirements, []
                for key in retired:
                    self._response_channel.retire(key)
            if self._staged_request_id_releases:
                releases, self._staged_request_id_releases = (
                    self._staged_request_id_releases, [])
                for request_id, parent_id in releases:
                    self._release_request_id_on_admitting_rank(
                        request_id, parent_id)

    def _start_response_staging_iteration(self):
        """Top of an overlap-loop pass: whether this pass stages its responses, and
        publish those that must not wait longer: all of them when this rank has no
        active request (the request fetch may block), and any held through a whole pass."""
        self._loop_iteration += 1
        self._stage_responses = (self.client_io_during_gpu_wait
                                 or self._stage_responses_enabled)
        if self._staged_responses and (not self.active_requests
                                       or self._loop_iteration - self._staged_at
                                       > 1):
            self._flush_staged_responses()

    def wait_for_r0_io_window(self) -> None:
        """Defer worker I/O only while the busy overlap loop launches work."""
        if (self._r0_io_gate is not None and not self.is_shutdown
                and self.active_requests and not self._fetch_may_block
                and self.previous_batch is not None):
            self._r0_io_gate.wait()

    def wait_for_intake_window(self) -> None:
        """Called on the request-intake thread between receiving a request and
        parsing it: returns once the overlap loop waits on the GPU, or at once when
        waiting could stall the request (shutdown, no active request, a fetch that
        may block, or no GPU wait started within INTAKE_WAIT_BOUND_S)."""
        bound_s = self.INTAKE_WAIT_BOUND_S
        deadline = time.monotonic() + bound_s
        while True:
            now = time.monotonic()
            if (self.is_shutdown or self._intake_window.is_set()
                    or not self.active_requests or self._fetch_may_block
                    or now - self._intake_window_started > bound_s
                    or now >= deadline):
                return
            self._intake_window.wait(deadline - now)

    @staticmethod
    def _should_track_unique_tokens(
        kv_cache_manager: Optional[BaseResourceManager],
        draft_kv_cache_manager: Optional[BaseResourceManager],
        cross_kv_cache_manager: Optional[BaseResourceManager],
        kv_cache_transceiver: Optional[KvCacheTransceiver],
    ) -> bool:
        """Whether admitted requests must build C++ UniqueToken vectors.

        KVCacheManagerV2 keys block reuse on raw prompt token views rather than
        LlmRequest unique tokens (and cross-attention encoder unique tokens are
        populated independently of ``mTrackUniqueTokens``). Tracking remains
        enabled whenever any V1 KV cache manager or a transceiver that reads
        unique tokens is active.
        """
        if any(not isinstance(manager, KVCacheManagerV2)
               for manager in (kv_cache_manager, draft_kv_cache_manager,
                               cross_kv_cache_manager) if manager is not None):
            return True
        return (kv_cache_transceiver is not None
                and kv_cache_transceiver.reads_unique_tokens)

    @nvtx_range("_handle_first_token_response")
    def _handle_first_token_response(self,
                                     scheduled_batch,
                                     ride_transfer_flush: bool = False):
        """Return the first generated token of newly received disagg requests.

        With ``ride_transfer_flush`` the caller's ``_flush_pending_transfer_responses``
        later in this iteration, before any later token of these requests, delivers
        them: under multi-rank attention DP that spares a response gather.
        """
        new_responses = []
        for req in scheduled_batch.generation_requests:
            # A batch index: the request's first step ran in an earlier overlap-loop pass.
            if req.py_decoding_iter == 1 and req.py_batch_idx is None:
                logger.debug(
                    f'Send first token response for request {req.py_request_id}'
                )
                response = prepare_response(
                    req, include_latest_logits=self._has_prepended_logits(req))
                if response is None:
                    continue
                new_responses.append((req.py_request_id, response))

        if (ride_transfer_flush and self.enable_attention_dp
                and self.dist.world_size != 1):
            self._pending_transfer_responses.extend(new_responses)
            return
        self._enqueue_responses(new_responses)

    @nvtx_range("_emit_first_token_responses")
    def _emit_first_token_responses(
            self,
            prev_scheduled_requests,
            skip_request_ids: Optional[Set[int]] = None):
        """Emit first-token responses ahead of `_sample_async` to reduce
        TTFT. Termination, cleanup, and perf stats remain in
        `_handle_responses`. Only invoked when
        `enable_early_first_token_response` is set.

        Requests in `skip_request_ids` get no first-token response: their
        guided decoding failed in this batch, and `_process_previous_batch`
        answers them with the error instead.
        """
        new_responses = []
        for request in prev_scheduled_requests.all_requests():
            if request.py_decoding_iter != 1:
                continue
            if skip_request_ids and request.py_request_id in skip_request_ids:
                continue
            if request.is_attention_dp_dummy or request.is_cuda_graph_dummy:
                continue
            # Terminal response is issued by `_handle_responses`; an
            # early-emitted response is never final.
            if request.is_finished:
                continue

            logger.debug(
                f'Send first token response for request {request.py_request_id}'
            )

            response = prepare_response(
                request,
                publish_metadata=True,
                include_latest_logits=(
                    self.should_exclude_last_generation_logits
                    and request.py_return_generation_logits),
            )
            if response is None:
                continue
            new_responses.append((request.py_request_id, response))

        self._enqueue_responses(new_responses)
        self._flush_staged_responses()

    def _should_emit_response(self,
                              request: LlmRequest,
                              emit_first_iter: bool = True,
                              first_gen_emit: bool = False) -> bool:
        """Whether ``_handle_responses`` emits a response for ``request`` now.

        Emit on finish, first generation content, the configured initial
        iterations and periodic flushes. Stagger only periodic streaming
        flushes. Early emission can already have sent iteration one.
        """
        decoding_iter = request.py_decoding_iter
        if request.is_finished:
            return True
        if decoding_iter == 1:
            # The early-emit prototype issues the (non-terminal) iter-1
            # response from `_emit_first_token_responses`; suppress it here.
            return emit_first_iter
        if (self.first_content_emit_iters > 1
                and 1 < decoding_iter <= self.first_content_emit_iters):
            return True
        if first_gen_emit:
            return True
        if (self.stream_interval > 1 and self._stagger_stream_interval
                and request.streaming):
            # Mix strided attention-DP request IDs before taking the interval.
            decoding_iter += (request.py_request_id * 2654435761) >> 16
        return decoding_iter % self.stream_interval == 0

    def _create_request_response(
            self,
            request: LlmRequest,
            gpu_times_cache: Dict[tuple, tuple],
            *,
            include_latest_logits: bool = False) -> Optional[LlmResponse]:
        """Create ``request``'s response for ``_handle_responses`` and first-token finish.

        When ``include_latest_logits`` is True, no overlapping forward appended
        an extra logits row. Streaming requests snapshot the latest row; finished
        non-streaming requests clear ``exclude_last_generation_logits`` on the
        request so the final response keeps every stored row.
        """
        if request.return_perf_metrics:
            # Response creation may finalize and copy scalar ctx GPU totals.
            self.perf_manager.compute_batch_gpu_times(
                [request], gpu_times_cache=gpu_times_cache)
        unexclude_latest = (include_latest_logits
                            and request.py_return_generation_logits)
        if unexclude_latest and not request.streaming and request.is_finished:
            # No overlapping forward appended an extra logits row, so keep
            # every stored row in the final non-streaming snapshot.
            request.set_exclude_last_generation_logits(False)
        return prepare_response(
            request,
            include_latest_logits=unexclude_latest and request.streaming,
        )

    @nvtx_range("_handle_responses")
    @record_workflow_scope("trtllm::handle_responses")
    def _handle_responses(self,
                          emit_first_iter: bool = True,
                          handled_inflight_ids: Optional[Iterable[int]] = None,
                          *,
                          include_latest_logits: bool = False,
                          protected: Optional[Set[int]] = None):
        """Publish ready responses and retire completed requests.

        Args:
            emit_first_iter: Whether iteration-1 responses are emitted here.
            handled_inflight_ids: Under PP, inflight ids of the microbatch
                being handled; they leave ``inflight_req_ids`` after this call.
            include_latest_logits: True when no overlapping forward appended a
                logits row since this batch. Passes through to response creation
                and clears ``exclude_last_generation_logits`` on finished
                non-streaming requests.
            protected: Object IDs of prepared requests that have not run yet.
        """
        new_responses = []
        requests_to_terminate = []
        # Requests terminated by the coordinator's context reap (DISAGG_CONTEXT_COMPLETE);
        # included in the return value for stats but not re-terminated here.
        requests_finished_by_transfer = []
        new_active_requests = []
        timed_out_requests = []
        if logger.is_debug_enabled():
            logger.debug(
                f'------before _handle_responses, rank = {self.dist.rank}, output = {self.active_requests}'
            )

        # Usually empty, which leaves the loop below untouched.
        ended_survivors = (self._take_ended_group_survivors(
            handled_inflight_ids, protected)
                           if self._ended_sequence_groups() else [])
        batch_token_time = self.perf_manager.get_timestamp()
        gpu_times_cache = {}
        check_preemption = self._has_pending_preemption()
        perf_metrics_enabled = self.perf_manager.enabled

        for request in self.active_requests:
            if protected is not None and id(request) in protected:
                new_active_requests.append(request)
                continue
            req_id = request.py_request_id
            # no responses for dummy request, and finish it
            if request.is_attention_dp_dummy:
                requests_to_terminate.append(request)
                continue

            # A victim parked mid-preemption reads as finished here.
            # Responding would hand the client a final response for a request
            # about to re-prefill, and dropping it from active_requests would
            # leave _resume_preempted_request nothing to put back.
            if check_preemption and self._is_preemption_pending(request):
                new_active_requests.append(request)
                continue

            # Check if a generation request needs cleanup due to KV cache transfer timeout.
            if request.py_kv_transfer_timed_out:
                if self.disagg.inflight_cancel_active():
                    if (request.is_disagg_generation_transmission_in_progress
                            or request.state
                            == LlmRequestState.DISAGG_TRANS_ERROR):
                        new_active_requests.append(request)
                    else:
                        # The transfer completed after the deadline but before
                        # cancellation won the race. Fail the request without
                        # touching the now-quiesced transfer buffer.
                        timed_out_requests.append(request)
                    continue

                # Retired by the coordinator's poll: its retry loop owns the
                # cancellation and multi-rank ADP defers the response to the
                # loop-head error vote; re-cancelling here would desync that
                # vote.
                if request.state == LlmRequestState.DISAGG_TRANS_ERROR:
                    new_active_requests.append(request)
                    continue

                is_cancelled = self.disagg.request_cancellation(request,
                                                                failed=True)
                if is_cancelled:
                    # _handle_errors enters response collectives under ADP.
                    # Defer it until the rank-uniform vote below.
                    timed_out_requests.append(request)
                else:
                    # Legacy transceivers cannot cancel every in-flight
                    # transfer. Keep polling instead of dropping ownership of
                    # the request and its KV resources.
                    new_active_requests.append(request)
                continue

            # Nothing below changes the request's state before the response.
            is_generation_only = request.is_generation_only_request
            is_finished = request.is_finished
            if is_generation_only and not is_finished:
                # If request is in transmission, so we don't need to emit a response
                # Also, for the first iteration with overlap, we should skip since first
                # token has already been emitted previously
                if request.is_disagg_generation_transmission_in_progress or (
                        not self.disable_overlap_scheduler
                        and getattr(request, "py_csa2_remote_tail_mode", None)
                        != "destination" and request.py_decoding_iter <= 1):
                    if perf_metrics_enabled:
                        self.perf_manager.append_step_metrics(
                            request,
                            self.iter_counter,
                            batch_token_time=batch_token_time)
                    new_active_requests.append(request)
                    continue

            publish_execution_metadata(request)

            # append_step_metrics returns immediately while metrics are off.
            if perf_metrics_enabled:
                self.perf_manager.append_step_metrics(
                    request,
                    self.iter_counter,
                    batch_token_time=batch_token_time)

            # Ensure C++ perf metrics (lastTokenTime, etc.) are always updated
            # independently of whether append_step_metrics early-returned.
            # This is critical for E2E latency computation in tracing/Prometheus.
            if request.return_perf_metrics and request.py_decoding_iter >= 1:
                request.update_perf_metrics(self.iter_counter)

            request_done = False
            if is_finished:
                # Guard the engine lookup -- minimal executors (unit tests)
                # may have no engine.
                route_capture = getattr(getattr(self, "model_engine", None),
                                        "route_capture", None)
                if route_capture is not None:
                    route_capture.attach_routes(request)  # R3: append routes
            # A generation-only request's first streamed content must not wait
            # for stream_interval after the context-side first token.
            first_gen_emit = (is_generation_only
                              and not request.py_gen_first_emitted)
            should_emit = self._should_emit_response(request, emit_first_iter,
                                                     first_gen_emit)
            # A non-streaming request yields no result until it finishes
            # (LlmRequest::createResult), so creating a response for it on
            # every earlier step only costs a native call. Requests that
            # return perf metrics keep the call: it finalizes their ctx GPU
            # totals.
            if (should_emit and not is_finished and not request.streaming
                    and not request.return_perf_metrics):
                should_emit = False
            if should_emit:
                response = self._create_request_response(
                    request,
                    gpu_times_cache,
                    include_latest_logits=include_latest_logits)
                if response:
                    if first_gen_emit:
                        request.py_gen_first_emitted = True
                    request_done = is_finished
                    new_responses.append((req_id, response))

            if request_done:
                # PP=1-only early termination; release_transfer completes it
                # once the request's final transfer claim is released.
                force_terminate_for_partial_reuse = (
                    self.force_terminate_ctx_for_partial_reuse)
                if request.is_disagg_context_complete_state:
                    # Already terminated by the coordinator's context reap;
                    # track for stats only to avoid double-free (nvbug/5961736).
                    requests_finished_by_transfer.append(request)
                elif force_terminate_for_partial_reuse:
                    requests_to_terminate.append(request)
                elif not request.is_disagg_context_transmission_state:
                    requests_to_terminate.append(request)
            else:
                new_active_requests.append(request)

        # A request can finish in the iteration of its first token: sample
        # it before it leaves active_requests.
        first_token_timer = getattr(self, "_first_token_timer", None)
        if first_token_timer is not None and requests_to_terminate:
            first_token_timer.observe(requests_to_terminate, time.monotonic())
        self.active_requests.clear()
        self.active_requests.extend(new_active_requests)
        # Request should be terminated after enqueueing response to ensure we can enqueue response successfully.
        self._publish_responses_and_terminate(
            new_responses, [*requests_to_terminate, *ended_survivors])
        # Under multi-rank ADP the coordinator defers the error response to
        # its synced drain; an in-place tp_allgather here would desync
        # (reached from per-rank-divergent gates).
        self.disagg.fail_timed_out(timed_out_requests)
        return (requests_to_terminate + requests_finished_by_transfer +
                ended_survivors)

    def _take_ended_group_survivors(
            self,
            handled_inflight_ids: Optional[Iterable[int]],
            protected: Optional[Set[int]] = None) -> List[LlmRequest]:
        """Take the surviving sequences of ended groups out of ``active_requests``.

        A group's error ended its client result, so a survivor emits nothing
        more; the caller terminates the returned ones. A sequence in context
        transmission stays until the transfer completes, and one the context
        reap already terminated stays for its stats. One whose pipelined
        send still reads its blocks unpinned has the send cancelled and stays,
        parked for the held-failure sweep, until the transfer lets go. One
        with an inflight step other than the handled one stays, and so under
        PP does one still in prefill, whose queued chunks carry no inflight
        id; it retires once its last chunk's microbatch is handled.

        Args:
            handled_inflight_ids: Under PP, inflight ids of the microbatch
                being handled; None outside PP.
            protected: Object IDs of prepared requests that have not run yet.

        Returns:
            The survivors to terminate, marked complete.
        """
        ended_groups = self._ended_sequence_groups()
        pp = handled_inflight_ids is not None
        inflight = getattr(self, "inflight_req_ids", ())
        handled = set(handled_inflight_ids or ())
        survivors = []
        remaining = []
        for request in self.active_requests:
            if ((protected is not None and id(request) in protected)
                    or id(getattr(request, "py_sequence_group",
                                  None)) not in ended_groups
                    or request.is_disagg_context_transmission_state
                    or request.is_disagg_context_complete_state
                    or (request.py_request_id in inflight
                        and request.py_request_id not in handled)
                    or (pp and request.is_context_init_state)):
                remaining.append(request)
                continue
            if self._transfer_owns_request_blocks(request):
                if getattr(request, "is_context_only_request", False) is True:
                    self.disagg.request_cancellation(request)
                if self._transfer_owns_request_blocks(request):
                    self._held_transfer_failures().setdefault(
                        id(request), (request, "sequence group failed"))
                    remaining.append(request)
                    continue
            request.state = LlmRequestState.GENERATION_COMPLETE
            survivors.append(request)
        self.active_requests[:] = remaining
        return survivors

    def _await_any_response(self,
                            timeout: Optional[float] = None
                            ) -> List[LlmResponse]:
        return self._response_channel.await_any(
            timeout, is_shutdown=lambda: self.is_shutdown)

    def _await_single_response(
            self,
            id: int,
            timeout: Optional[float] = None) -> List[LlmResponse]:
        return self._response_channel.await_single(
            id,
            timeout,
            is_shutdown=lambda: self.is_shutdown,
            # The shutdown wake can reach a waiter before the loop records its
            # error, or before a fatal error's responses are published.
            read_error=lambda: self.execution_error,
            mark_error_delivered=self._mark_loop_error_delivered)

    def _mark_loop_error_delivered(self, error: BaseException) -> None:
        # The mark lets the rank-crash kill stand down, so only the loop's recorded error may set it.
        if error is self._event_loop_error:
            self._event_loop_error_delivered.set()

    def _terminate_requests(self,
                            requests_to_terminate: Iterable[LlmRequest],
                            *,
                            for_recompute: bool = False) -> None:
        # todo: support work with self.inflight_req_ids.
        #       Currently, self.inflight_req_ids is not updated.
        for req in requests_to_terminate:
            if for_recompute:
                self._terminate_request(req, for_recompute=True)
            else:
                self._terminate_request(req)

    def _pause_requests(self, requests_to_pause: Iterable[LlmRequest]) -> None:
        for req in requests_to_pause:
            req.pause(self.max_input_len)
            req.reset_teardown_state(clear_terminal_intent=True)

    def _pause_recompute_request(self, req: LlmRequest) -> None:
        req.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)

    def _terminate_recompute_paused_requests(
            self, scheduled_batch: ScheduledRequests) -> None:
        requests = scheduled_batch.recompute_paused_requests
        if not requests:
            return
        for req in requests:
            if (self._disagg_pp_termination_handler is not None
                    and not req.is_dummy_request):
                request_id = req.py_request_id
                self._pending_recompute_pause_ids.add(request_id)
                self.inflight_req_ids.insert(request_id)
                self._disagg_pp_termination_handler.terminate(req)
            else:
                self._free_request_resources(req, for_recompute=True)

    def _pause_recompute_paused_requests(
            self, scheduled_batch: ScheduledRequests) -> None:
        requests = scheduled_batch.recompute_paused_requests
        if not requests:
            return
        for req in requests:
            should_recompute = (
                req.py_request_id not in self._pending_recompute_pause_ids
                and any(active_request is req
                        for active_request in self.active_requests)
                and not req.is_finished)
            if should_recompute:
                self._pause_recompute_request(req)

    def _check_helix_schedule_consistency(
            self, scheduled_batch: ScheduledRequests) -> None:
        """Raise unless every aggregated helix CP rank scheduled the same batch.

        Each rank runs its own scheduler, so the ranks agree only while every
        decision reads rank-invariant inputs; a divergence would otherwise show
        up as a hang or corrupt KV in the next CP collective. Every rank raises
        together, since each compares the same gathered summaries. A paired
        draft pool is not CP-sharded, so its committed depth is compared too:
        ranks that reuse different draft prefixes draft from different K/V.

        Only the non-PP executor loops run it: with pipeline parallelism the
        first rank schedules and broadcasts the result. Set
        TLLM_HELIX_AGG_CHECK_SCHEDULE on every rank, since a rank without it
        skips the gather and the others wait on it.
        """
        draft_caches = (self.draft_kv_cache_manager.kv_cache_map
                        if self.enable_joint_kv_cache_reuse else {})

        def draft_committed_tokens(request: LlmRequest) -> Optional[int]:
            kv_cache = draft_caches.get(request.py_request_id)
            return None if kv_cache is None else kv_cache.num_committed_tokens

        summary = (
            tuple((r.py_request_id, r.context_current_position,
                   r.context_chunk_size, r.prompt_len, r.total_input_len_cp,
                   draft_committed_tokens(r))
                  for r in scheduled_batch.context_requests),
            tuple((r.py_request_id, r.py_helix_decode_group_index)
                  for r in scheduled_batch.generation_requests),
            tuple(r.py_request_id for r in scheduled_batch.paused_requests),
            tuple(r.py_request_id
                  for r in scheduled_batch.recompute_paused_requests),
        )
        summaries = self.dist.cp_allgather(summary)
        # Context requests must carry the full prompt: a per-rank slice would
        # under-size the global ledger.
        sliced = [
            request_id
            for request_id, _, _, prompt_len, total_len, _ in summaries[0][0]
            if prompt_len != total_len
        ]
        if sliced or any(s != summaries[0] for s in summaries[1:]):
            per_rank = "\n".join(
                f"  cp_rank {cp_rank} (ctx, gen, paused, recompute_paused): {s}"
                for cp_rank, s in enumerate(summaries))
            raise RuntimeError(
                "Aggregated helix CP ranks disagree on the schedule"
                f" (context requests without the full prompt: {sliced}):\n"
                f"{per_rank}")

    def _add_inflight_ids(self, scheduled_requests: ScheduledRequests):
        """Add request IDs of current sampling requests to self.inflight_req_ids.

        Non-final context chunks should not be added to the inflight set, so the scheduler can keep scheduling
        further context chunks while earlier ones are in the PP pipeline.
        Only requests that sample new tokens should be added to the inflight set since their next iteration depends
        on these new tokens, so they should be skipped in the scheduler until the new tokens are generated.
        This includes context requests that finish context phase and generation requests.

        The inserted ids are recorded on ``scheduled_requests`` so the paired
        ``_remove_inflight_ids`` erases exactly what was added, rather than
        re-deriving the set from a batch that has changed in between. An id left
        behind is not recoverable: the scheduler skips inflight ids, so the
        request is never scheduled again while still holding its KV blocks and
        sequence slot.

        This is load-bearing, not defensive. In this loop the next step is
        ``resource_manager.prepare_resources``, which runs
        ``ResourceManager.maybe_fit_token_budget`` at its end -- and that can
        shrink a context request out of ``context_requests_last_chunk``. By
        removal time the batch no longer agrees with what was inserted here.
        """
        added: List[int] = []
        for req in scheduled_requests.context_requests_last_chunk:
            logger.debug(
                f"Context request with ID {req.request_id} added to DECODER model inflight set"
            )
            self.inflight_req_ids.insert(req.request_id)
            added.append(req.request_id)
        for req in scheduled_requests.generation_requests:
            logger.debug(
                f"Generation request with ID {req.request_id} added to DECODER model inflight set"
            )
            self.inflight_req_ids.insert(req.request_id)
            added.append(req.request_id)
        scheduled_requests.added_inflight_req_ids = added

    def _add_promoted_inflight_ids(
            self, scheduled_requests: ScheduledRequests) -> None:
        """Add the last context chunks ``prepare_resources`` promoted after ``_add_inflight_ids``.

        KV cache reuse can make a chunk the last one in ``prepare_resources``,
        after the batch's ids were added; such a request must stay inflight
        until its microbatch is handled, like any other last chunk.
        """
        if not scheduled_requests.context_requests_last_chunk:
            return
        added = scheduled_requests.added_inflight_req_ids
        already_added = set(added)
        for req in scheduled_requests.context_requests_last_chunk:
            if req.request_id not in already_added:
                self.inflight_req_ids.insert(req.request_id)
                added.append(req.request_id)

    def _remove_inflight_ids(self, scheduled_requests: ScheduledRequests):
        """Remove the request IDs this batch added to self.inflight_req_ids.

        Erases the ids recorded by ``_add_inflight_ids`` rather than re-deriving
        them from the batch, which may have been trimmed since (see there).
        """
        for req_id in scheduled_requests.added_inflight_req_ids:
            logger.debug(
                f"Request with ID {req_id} removed from DECODER model inflight set"
            )
            self.inflight_req_ids.erase(req_id)
        scheduled_requests.added_inflight_req_ids = []

    def reset_prefix_cache(self):
        # Invalidate routes after the native V2 clear returns, even when a
        # later reset step fails. A precondition rejection keeps them intact.
        route_capture = getattr(getattr(self, "model_engine", None),
                                "route_capture", None)
        clear_routes_in_manager = (route_capture is not None and isinstance(
            self.kv_cache_manager, KVCacheManagerV2))
        if clear_routes_in_manager:
            open_ids = list(getattr(self.kv_cache_manager, "kv_cache_map", ()))
            self.kv_cache_manager.reset_reuse_state(
                on_cleared=lambda: route_capture.clear_shared(open_request_ids=
                                                              open_ids))
        else:
            self.kv_cache_manager.reset_reuse_state()
        if self.enable_joint_kv_cache_reuse:
            self.draft_kv_cache_manager.reset_reuse_state()
        if route_capture is not None and not clear_routes_in_manager:
            route_capture.clear_shared()

    def invalidate_v1_prefix_cache_for_sleep(
            self, tags: List[ExecutorMemoryType]) -> None:
        """Invalidate V1 reuse metadata before destructive KV-cache sleep."""
        if (self._is_kv_manager_v2 or not self.enable_kv_cache_reuse
                or ExecutorMemoryType.KV_CACHE not in tags):
            return

        from tensorrt_llm._torch.virtual_memory import RestoreMode

        restore_mode = self.llm_args.sleep_config.restore_modes[
            ExecutorMemoryType.KV_CACHE]
        if restore_mode in (RestoreMode.NONE, RestoreMode.MEMSET):
            self.reset_prefix_cache()

    def invalidate_multimodal_encoder_cache(self) -> None:
        """Clear weight-derived MM outputs after request lifetimes quiesce."""
        live_request_ids = [
            request.py_request_id for request in self.active_requests
            if request.py_mm_encoder_state is not None and any(
                cache_key is not None
                for cache_key in request.py_mm_encoder_state.item_cache_keys)
        ]
        if live_request_ids:
            raise RuntimeError(
                "cannot update weights with live multimodal cache references: "
                f"request_ids={live_request_ids}")
        self.model_engine.invalidate_multimodal_encoder_cache()

    # Request states in which the KV cache is owned by a disaggregated
    # transfer rather than by the local scheduler.
    _DISAGG_TRANSFER_BOUND_STATES = frozenset({
        LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS,
        LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        LlmRequestState.DISAGG_GENERATION_INIT,
        LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
    })

    def _is_disagg_transfer_bound(self, request: LlmRequest) -> bool:
        """True if ``request`` must not be terminated/paused by a KV recompute.

        Blocks pinned by an asynchronous send (cache transceiver or KV
        connector) are always bound. With a cache transceiver every
        context-only request is treated as bound, deliberately broader than
        necessary (a request still mid-prefill could be re-prefilled), so
        that a context engine's recompute reduces to ``reset_prefix_cache``;
        the cost is a few requests keeping old-weight KV, as with
        ``recompute_kv=False``. Every generation-only request is bound as
        well: pausing one would re-prefill its whole prompt on the decode
        engine (the C++ ``pause`` path warns about exactly this), and under
        load those paused requests are not rescheduled until the engine runs
        dry, which stalls the client past its timeout. A generation-only
        request therefore finishes its current turn on the cache it already
        holds, as with ``recompute_kv=False``. Any other request in a
        ``DISAGG_*`` transfer state is bound as a safety net; in practice
        those states are only ever entered by context-only or
        generation-only requests, so that branch is belt-and-braces.
        """
        transfer_manager = getattr(self, "async_transfer_manager", None)
        if (transfer_manager is not None and request.py_request_id
                in transfer_manager.requests_in_transfer()):
            return True
        if getattr(self, "kv_cache_transceiver", None) is None:
            return False
        if _request_flag(request, "is_context_only_request"):
            return True
        if _request_flag(request, "is_generation_only_request"):
            return True
        return request.state in self._DISAGG_TRANSFER_BOUND_STATES

    def recompute_active_requests(self) -> None:
        """Discard live request caches so they are rebuilt with current weights.

        This method is intended to run inside :meth:`control_action` after a
        non-draining weight update. A prefix-cache reset alone is insufficient:
        active requests still own KV and recurrent-state caches computed with
        the previous weights, and completing those requests can register stale
        blocks in the reuse pool after the reset.

        Preserve already generated tokens by pausing each request. The normal
        scheduler then treats those tokens as context and prefills them again
        before decoding resumes.

        Under PD disaggregation, context-only and generation-only requests
        are left untouched (see :meth:`_is_disagg_transfer_bound`): a
        context-only request that has finished its prefill still has to hand
        its blocks to the cache transceiver (pausing it frees blocks the
        transfer still references and the ctx executor loop dies in
        ``_send_kv_async`` with ``unordered_map::at``), and a generation-only
        request would have to re-prefill its whole prompt on the decode
        engine, where it starves behind the running decodes. Both keep the
        cache computed with the previous weights for the remainder of their
        current turn, exactly as ``recompute_kv=False`` would treat every
        request. A request whose KV connector load is already dispatched is
        left untouched the same way, since the load still owns its pages. The
        reuse-tree reset below drops the blocks released so far;
        requests left untouched may still register their old-weight blocks
        for reuse when they finish (inert on hybrid engines, whose release
        path stores no attention blocks; a residual staleness hazard on
        non-hybrid engines with block reuse). On a disaggregated engine the
        recompute thus reduces to ``reset_prefix_cache``; aggregated engines
        recompute every request as before.

        Must run at a control-action boundary: ``_handle_control_request``
        retires the overlap loop's in-flight batch on every rank before the
        action fires (see ``_retire_inflight_batch_for_control``), so
        everything here is rank-local and issues no TP collectives. Consuming
        an in-flight batch here instead would gather on some attention-DP
        ranks only and deadlock the engine.

        Not supported with pipeline parallelism (``pp_size > 1``): the PP
        microbatch ring keeps batches in flight across the control action, and
        a PP-synchronized termination is deferred until all stages agree, so
        the pause below would re-admit a request whose termination is still
        pending. Raises ``NotImplementedError`` in that case.

        Encoder-decoder models raise ``NotImplementedError`` because pending
        encoder steps can publish old-weight outputs after a reset and
        unconsumed published outputs survive until re-encoding.
        """
        if self.dist.pp_size > 1:
            raise NotImplementedError(
                "recompute_active_requests does not support pipeline "
                f"parallelism (pp_size={self.dist.pp_size}).")
        if self.is_encoder_decoder:
            raise NotImplementedError(
                "recompute_active_requests does not support encoder-decoder models."
            )
        if self.previous_batch is not None:
            raise RuntimeError(
                "recompute_active_requests requires a quiescent executor (no "
                "in-flight batch); call it from within control_action(), "
                "which retires the in-flight batch on every rank first.")

        connector = getattr(self, "kv_connector_manager", None)
        requests_to_recompute = []
        transfer_bound = []
        load_bound = []
        for request in self.active_requests:
            if self._is_disagg_transfer_bound(request):
                transfer_bound.append(request)
                continue
            if connector is not None:
                connector.release_unstarted_prefix_loads(request)
                if connector.has_pending_load(request):
                    # A dispatched load still owns the request's pages and may
                    # write to them, so they cannot be freed until it finishes.
                    load_bound.append(request)
                    continue
            requests_to_recompute.append(request)
        logger.info(
            f"recompute_active_requests: recomputing {len(requests_to_recompute)} "
            f"of {len(self.active_requests)} active request(s)")
        if transfer_bound:
            logger.info(
                "recompute_active_requests: leaving "
                f"{len(transfer_bound)} disaggregated transfer-bound request(s) "
                "untouched (their KV cache keeps the previous weights): "
                f"{[r.py_request_id for r in transfer_bound[:8]]}")
        if load_bound:
            logger.info(
                "recompute_active_requests: leaving "
                f"{len(load_bound)} request(s) with an in-flight KV connector "
                "load untouched (their KV cache keeps the previous weights): "
                f"{[r.py_request_id for r in load_bound[:8]]}")

        # The same teardown an immediate recompute pause does (see
        # ``_resume_preempted_request``): free the execution resources, then
        # reset the request for a re-prefill. Terminating instead would pop
        # the request's response routing (its Ray result wait queue) and release
        # its multimodal inputs, neither of which a continuing request can lose.
        for request in requests_to_recompute:
            self._free_request_resources(request, for_recompute=True)
            self._pause_recompute_request(request)

        # free_resources() may register old-weight blocks for reuse. Clear the
        # reuse tree after the recomputed requests have released their caches.
        # Requests left untouched (disaggregated ctx-only / gen-only) may still
        # register blocks when they finish later, see _is_disagg_transfer_bound.
        self.reset_prefix_cache()

    def _handle_guided_decoder_errors(
            self, scheduled_batch: ScheduledRequests,
            failed_requests: Optional[List[Tuple[int, str]]]):
        """Handle errors that occurred during guided decoding.

        Args:
            scheduled_batch: The batch the failed requests belong to
            failed_requests: List of (request_id, error_message) tuples for failed requests,
                           or None if no failures occurred
        """
        if not failed_requests:
            return

        failed_req_id_to_err = {req_id: err for req_id, err in failed_requests}

        for request in scheduled_batch.all_requests():
            error_msg = failed_req_id_to_err.pop(request.py_request_id, None)
            if error_msg is None:
                continue
            self._handle_errors(error_msg,
                                requests=[request],
                                charge_budget=False)
        for req_id, error_msg in failed_req_id_to_err.items():
            logger.warning(
                f"Guided decoding failure of request {req_id} has no request in its batch: {error_msg}"
            )

    def _failed_request_ids(self, batch_state: BatchState) -> Set[int]:
        """Requests of a synchronized batch that get an error instead of a first token.

        Those are its capturable guided decoding failures and its requests
        with non-finite logits; _process_previous_batch fails them.
        """
        return {
            req_id
            for req_id, _ in self._take_capturable_guided_failures(batch_state)
        } | self._nonfinite_failing_ids(batch_state.sample_state)

    def _capturable_guided_batch_id(self) -> Optional[int]:
        """Number of the batch last handed to the capturable guided decoder; None without one."""
        decoder = self.capturable_guided_decoder
        return None if decoder is None else decoder.last_added_batch_id

    def _take_capturable_guided_failures(
            self, batch_state: BatchState) -> List[Tuple[int, str]]:
        """Take the capturable guided decoding failures of a synchronized batch, once.

        Call it only after _update_requests has synchronized on the batch's
        sampler event; see _handle_capturable_guided_decoder_errors. The
        result is kept on the batch state so that the early first-token
        emission and _process_previous_batch see the same failures.
        """
        if batch_state.guided_failures is None:
            decoder = self.capturable_guided_decoder
            if decoder is None or batch_state.guided_batch_id is None:
                batch_state.guided_failures = []
            else:
                batch_state.guided_failures = decoder.take_failed_requests(
                    batch_state.guided_batch_id)
        return batch_state.guided_failures

    def _handle_capturable_guided_decoder_errors(
            self, scheduled_requests: ScheduledRequests,
            completed_batch_id: Optional[int]) -> None:
        """Fail the requests whose capturable guided decoding failed in a completed batch.

        CapturableGuidedDecoder (one-model speculative decoding) runs its
        build as CUDA host functions, which report failures through a queue
        on the decoder. Call this for a batch after _update_requests has
        synchronized on its sampler event and before its responses are
        handled: the failures of that batch and of earlier ones are complete
        by then, later ones stay queued, so every rank fails a request in the
        same iteration and before any response for that step.

        Args:
            scheduled_requests: The completed batch
            completed_batch_id: Its number from
                CapturableGuidedDecoder.last_added_batch_id, recorded after
                its forward; None when the batch had no such decoder
        """
        decoder = self.capturable_guided_decoder
        if decoder is None or completed_batch_id is None:
            return
        self._handle_guided_decoder_errors(
            scheduled_requests,
            decoder.take_failed_requests(completed_batch_id))
