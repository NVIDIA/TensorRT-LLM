# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import atexit
import dataclasses
import datetime
import math
import os
import sys
import threading
import time
import traceback
from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from enum import IntEnum
from queue import Queue
from types import SimpleNamespace
from typing import (TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Literal,
                    NoReturn, Optional, Tuple, Union)

import torch
from strenum import StrEnum

from tensorrt_llm.llmapi import DisaggScheduleStyle

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._utils import (CUASSERT, customized_gc_thresholds,
                                 get_steady_clock_now_in_seconds,
                                 global_mpi_size, is_trace_enabled, mpi_comm,
                                 mpi_disabled, nvtx_range,
                                 set_thread_local_mpi_comm, trace_func)
from tensorrt_llm.bindings.executor import (DisServingRequestStats,
                                            FinishReason, InflightBatchingStats,
                                            IterationStats, KvCacheStats,
                                            RequestStage, RequestStats,
                                            RequestType, SpecDecodingStats,
                                            StaticBatchingStats)
from tensorrt_llm.bindings.internal.batch_manager import (LlmRequestType,
                                                          ReqIdsSet)
from tensorrt_llm.executor.request import TruncateKVCacheRequest
from tensorrt_llm.inputs.multimodal import strip_mm_data_for_generation
from tensorrt_llm.inputs.registry import get_multimodal_encoder_item_metadata
from tensorrt_llm.llmapi.llm_args import (CapacitySchedulerPolicy,
                                          ExecutorMemoryType, PeftCacheConfig,
                                          WaitingQueuePolicy)
from tensorrt_llm.llmapi.utils import \
    _reapply_current_thread_affinity_to_all_threads
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfPagesError
from tensorrt_llm.tools.profiler.host_profile_tools.host_profiler import \
    host_profiler_context

from .. import adp_groups
from ..disaggregation.base.transfer import get_unique_rid
from ..disaggregation.kv_cache_transceiver import KvCacheTransceiver
from ..disaggregation.orchestration.admission import \
    DisaggTransferAdmissionController
from ..disaggregation.orchestration.coordinator import (
    DisaggTransferCoordinator, NoopDisaggCoordinator, attach_ctx_usage,
    is_gen_only_no_context_benchmark, transfer_window_bypass_eligible)
from ..disaggregation.orchestration.pp_lagged_consensus import (
    PPDisaggLaggedConsensus, create_pp_disagg_lagged_consensus,
    pp_disagg_lagged_consensus_refusal, pp_disagg_lagged_consensus_requested)
from ..disaggregation.orchestration.pp_termination import (
    DisaggPPTerminationHandler, LaggedDisaggPPTerminationHandler)
from ..disaggregation.orchestration.transfer_manager import AsyncTransferManager
from ..disaggregation.pp_context_server import (pp_context_server_auto,
                                                pp_context_server_environ)
from ..disaggregation.pp_dflash_context import (PP_DFLASH_CONTEXT_ENV,
                                                pp_dflash_context_enabled)
from ..distributed import Distributed
from ..distributed.communicator import ReduceOp
from ..models.modeling_multimodal_mixin import \
    maybe_prefetch_mm_encoder_for_next_iter
from ..models.modeling_utils import DecoderModelForCausalLM
from ..modules.decoder_layer import DecoderLayer
from ..moe.expert_statistic import ExpertStatistic
from ..speculative.drafter import Drafter
from ..speculative.interface import disagg_first_step_draft_tokens
from ..speculative.spec_sampler_base import SampleStateTensorsSpec
from ..speculative.speculation_gate import SpeculationGate
from ..speculative.utils import update_draft_len
from . import hang_dump as _hang_dump
from . import host_phase_timer as _host_phase_timer
from . import host_stall_sampler as _host_stall_sampler
from . import serving_jit as _serving_jit
from .adp_iter_stats import ADPIterStatsBuffer
from .connectors.kv_cache_connector import KvCacheConnectorManager
from .connectors.kv_cache_layout import build_kv_cache_layout_v2
from .connectors.landing_gate import (IN_PASS_HARD_ENV, IN_PASS_LOADS_ENV,
                                      IN_PASS_MAX_ENV, IN_PASS_WATCHDOG_ENV,
                                      make_gate)
from .disagg_adapter import PyExecutorEffects, PyExecutorRequestRegistry
from .dwdp import DwdpManager
from .error_classification import ErrorBudget
from .executor_affinity import EXECUTOR_PIN_ENV, maybe_pin_executor_thread
from .executor_request_queue import (PREFIX_LOAD_COMPLETION_REQUEST_ID,
                                     ExecutorRequestQueue,
                                     RequestAdmissionState, RequestQueueItem)
from .gpu_keepalive import GpuKeepalive
from .guided_decoder import GuidedDecoder
from .handle_additional_outputs import HandleAdditionalOutputs
from .handle_logits import HandleLogits
from .hang_detector import (HangDetector, all_ranks_crashed,
                            hard_kill_on_rank_crash, propagate_hard_kill,
                            start_rank_crash_kill_watchdog)
from .hang_diagnostics import create_executor_hang_diagnostics
from .head_split_plan import build_plan as build_head_split_plan
from .head_split_plan import owner_ratio as head_split_owner_ratio
from .head_split_plan import planner_from_env as head_split_planner_from_env
from .head_split_plan import rank_row as head_split_rank_row
from .head_split_plan import splittable as head_split_splittable
from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from .kv_cache.longchain_protect import \
    conversation_key as longchain_conversation_key
from .kv_cache.longchain_protect import \
    parse_config as parse_longchain_protect_config
from .kv_cache.mamba_cache_manager import (BaseMambaCacheManager,
                                           MixedMambaHybridCacheManager)
from .kv_cache.store_admit_gate import StoreAdmitGate
from .kv_cache.subagent_idle_drop import chain_key as subagent_idle_chain_key
from .kv_cache.subagent_idle_drop import \
    parse_triggers as parse_subagent_idle_drop_triggers
from .kv_cache_stats import append_kv_cache_iteration_stats
from .llm_request import (ADP_PAD_RESERVE_REQUEST_ID,
                          ATTENTION_DP_DUMMY_REQUEST_ID, ExecutorRequest,
                          LlmRequest, LlmRequestState, LlmResponse,
                          MultimodalEncoderRequestError, get_draft_token_length,
                          initialize_multimodal_encoder_request,
                          is_multimodal_encoder_ready, probe_fast_input_tokens,
                          rewind_context_after_cache_drop)
from .min_batch_wait import min_batch_waiter_from_env
from .model_engine import ModelEngine
from .perf_metrics_manager import PerfMetricsManager
from .pp_admission import (ADMISSION_REPORT_KEY, Candidate, PPAdmissionLedger,
                           ScheduledChunk, StageSnapshot, age_lead_first)
from .pp_async_depth import (PPHostLookahead, create_pp_host_lookahead,
                             resolve_pp_async_depth)
from .pp_ctx_diag import PP_CTX_DIAG_ENV, PPCtxDiag, pp_ctx_diag_enabled
from .pp_ctx_diag import requested_settings as requested_pp_ctx_diag_settings
from .pp_fork_coherent import FORK_COHERENT_ENV
from .pp_fork_coherent import MESSAGE_ATTR as PP_FORK_MESSAGE_ATTR
from .pp_fork_coherent import ForkCoherence, fork_coherent_requested
from .pp_ring import (executed_microbatch_offset, last_rank_due_relay_slot,
                      relay_lag, resolve_num_micro_batches)
from .pp_spec_relay import (compact_spec_relay_enabled,
                            encode_compact_spec_relay,
                            expand_compact_spec_relay, is_compact_spec_relay,
                            relay_payload_bytes)
# yapf: disable
from .pp_stage_agree import (MAX_LOGGED_DISAGREEMENTS, MAX_LOGGED_PINS,
                             PP_FOLLOWER_EARLY_RELEASE_ENV, PP_OPT_MESSAGE_ATTR,
                             PP_STAGE_AGREE_ENV, RESERVED_DEPTH_ATTR,
                             PPOptimisticAdmission, PPStageAgreement,
                             is_poisoned, is_waiting_context,
                             is_waiting_first_chunk,
                             pp_adopt_leader_schedule_enabled,
                             pp_follower_early_release_enabled,
                             pp_follower_early_release_requested,
                             pp_stage_agree_requested,
                             pp_stage_agree_spf_order_enabled, probe_lag,
                             requested_age_lead_iterations,
                             requested_max_reserved, requested_spf_aged_slots,
                             requested_spf_max_wait_iterations, reserved_depth,
                             set_poisoned, set_reserved_depth)
# yapf: enable
from .pp_utils import (MpiProgressPump, PPCommTag, get_with_mpi_progress,
                       make_mpi_progress_exit_hook, make_mpi_progress_pump)
from .profiling import PROFILE_START_STOP_ENV_VAR_NAME, PyExecutorProfileManager
from .profiling import load_iteration_indexes as _load_iteration_indexes
from .request_utils import (RequestBroadcaster, attach_py_objects_to_requests,
                            derive_attention_dp_per_rank_request_cap,
                            get_from_waiting_queue, merge_requests)
from .resource_manager import (NoFreeSlotsError, ResourceManager,
                               ResourceManagerType, request_context)
from .runtime_hooks import runtime_hooks_of
from .sampler import (AsyncWorkerMixin, Sampler, SamplerEvent, SampleState,
                      SampleStateTensors)
from .scheduler import (RequestScheduler, ScheduledRequests,
                        SerializableSchedulerOutput, WaitingQueue,
                        create_waiting_queue)
# yapf: disable
from .scheduler.adp_router import (CTX_LATE_BIND_ENV, GEN_FIT_BIND_ENV,
                                   ADPRouter, ConversationAwareADPRouter,
                                   DefaultADPRouter, GenFitCost,
                                   count_retiring_requests, ctx_late_bind_park,
                                   ctx_late_bind_slots, gen_fit_bind,
                                   gen_fit_bind_max_rounds,
                                   gen_fit_room_of_gate, late_bind_room,
                                   predict_bind_ranks, unplaced_requests)
# yapf: enable
from .scheduler.scheduler_v2 import note_page_release

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from ..moe.fused_moe.communication.base import CheckpointableCommunication

_UNBOUNDED_STATS_MAX_LEN = -1

# A busy fetch (timeout 0) skips the batch_wait_timeout_ms wait while the
# executor already holds context work for the next step (a waiting request that
# is not generation-only, or an active request still in CONTEXT_INIT): the wait
# then only delays that step.
# Installed as ExecutorRequestQueue.skip_batch_wait_when. Armed process-wide by
# arm_ctx_batch_wait_skip (targets that opt in); kill switch
# TRTLLM_M31_DISABLE_CTX_BATCH_WAIT_SKIP=1.
_CTX_BATCH_WAIT_SKIP_KILLED = os.environ.get(
    "TRTLLM_M31_DISABLE_CTX_BATCH_WAIT_SKIP", "0") == "1"
# MSO: no target arms it yet, so TRTLLM_CTX_BATCH_WAIT_SKIP=1 arms it too.
_CTX_BATCH_WAIT_SKIP = (os.environ.get("TRTLLM_CTX_BATCH_WAIT_SKIP", "0") == "1"
                        and not _CTX_BATCH_WAIT_SKIP_KILLED)


def arm_ctx_batch_wait_skip() -> None:
    """Skip the batch wait on busy fetches while context work is held, in this process, unless killed."""
    global _CTX_BATCH_WAIT_SKIP
    _CTX_BATCH_WAIT_SKIP = not _CTX_BATCH_WAIT_SKIP_KILLED


# Sentinel of PyExecutor._pp_fork_state (TLLM_PP_STAGE_AGREE_FORK_COHERENT).
_PP_FORK_UNSET = object()


class _ADPForwardIntent(IntEnum):
    # MAX reduction gives context precedence when ADP ranks have mixed work.
    NONE = 0
    GENERATION = 1
    CONTEXT = 2


def _stats_buffer_is_unbounded(max_stats_len: int) -> bool:
    return max_stats_len == _UNBOUNDED_STATS_MAX_LEN


# Iteration stats record device memory use. Each torch.cuda.mem_get_info() is
# an RM control ioctl that takes the driver lock; on nodes where another process
# holds that lock in periodic bursts it blocks for tens of ms, and a stalled rank
# delays every rank at the next collective. The reading is therefore taken on a
# background thread, every _MEMINFO_INTERVAL_S, and the stats record gets the
# latest value (at most that interval plus one call old). One reader per
# process: an executor process drives one device.
_MEMINFO_INTERVAL_S = 1.0


class _AsyncMemInfoReader:
    """Refreshes torch.cuda.mem_get_info(device) every interval on a daemon thread."""

    def __init__(self, device: int, interval_s: float):
        self._device = device
        self._interval_s = interval_s
        self._stop = threading.Event()
        # One blocking reading up front, so the first record has a value.
        self.latest: Tuple[int, int] = torch.cuda.mem_get_info(device)
        self._thread = threading.Thread(target=self._run,
                                        name="iter-stats-meminfo",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self.latest = torch.cuda.mem_get_info(self._device)
            except RuntimeError as e:
                # The CUDA context is going away (process exit); keep the last reading.
                logger.debug(f"iteration-stats meminfo reader stopped: {e}")
                return

    def stop(self) -> None:
        self._stop.set()


_async_meminfo_reader: Optional[_AsyncMemInfoReader] = None


def _iter_stats_mem_get_info() -> Tuple[int, int]:
    """torch.cuda.mem_get_info() for the iteration stats record, read on a background thread.

    The first call takes one blocking reading and starts the reader; later calls never
    issue the ioctl themselves.
    """
    global _async_meminfo_reader
    if _async_meminfo_reader is None:
        _async_meminfo_reader = _AsyncMemInfoReader(torch.cuda.current_device(),
                                                    _MEMINFO_INTERVAL_S)
    return _async_meminfo_reader.latest


# Environment variable to enable PyTorch profiler tracing.
# Set to a path to save detailed tracing of PyTorch operations.
PROFILE_TRACE_ENV_VAR_NAME = "TLLM_TORCH_PROFILE_TRACE"

# A failed backend may still hold raw DMA pointers. Outer worker shutdown drops
# its engine reference and runs GC, so ownership must outlive that worker.
_failed_kv_connector_executors: dict[int, "PyExecutor"] = {}

NATIVE_WATCHDOG_ENV = "TLLM_EXECUTOR_NATIVE_WATCHDOG_S"

# Liveness: consecutive forward-vetoed iterations after which the overlap
# loop drains its previous batch on every rank; see _veto_drain_due. Default 0
# (never: the stock loop).
VETO_DRAIN_ITERS_ENV = "TLLM_VETO_DRAIN_ITERS"
DEFAULT_VETO_DRAIN_ITERS = 0

# Set to 1 on a CONTEXT-ONLY server under attention DP with the overlap loop (the prefill role of a disaggregated
# deployment; default off): the loop's response gathers of an iteration become one. Each gather is a full barrier of
# the attention-DP ranks (safe_gather: an MPI_Allgather of the payload lengths, then Gatherv), and a context iteration
# had three (3 x 21-25 ms of _enqueue_responses per ~640 ms step). The first-token responses
# (before the forward; none on a context-only server) are held instead of gathered, the pending-transfer flush after
# the forward is not issued, and both go out with the iteration's response gather (_handle_responses); the requests the
# flush would terminate are terminated right after that gather published their responses. The role decides, so every
# rank of the instance issues the same collectives in the same order. See _enqueue_responses.
ONE_RESPONSE_GATHER_ENV = "TLLM_ADP_CTX_ONE_RESPONSE_GATHER"
ONE_RESPONSE_GATHER_REPORT_S = 60.0
#: The deployment's per-role declaration (ctx | gen | agg). ONE_RESPONSE_GATHER_ENV
#: acts only where it says ctx (see one_response_gather_refusal).
DEPLOYMENT_ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"


def one_response_gather_refusal(
        enable_attention_dp: bool, disable_overlap_scheduler: bool,
        kv_cache_transceiver: Optional[KvCacheTransceiver]) -> Optional[str]:
    """Why ONE_RESPONSE_GATHER_ENV=1 must not act on this executor, or None: it is for a context-only server of a
    disaggregated deployment (attention DP, the overlap loop, a KV cache transceiver, DEPLOYMENT_ROLE_ENV=ctx); on a
    generation server it would hold first-token responses for an iteration."""
    role = os.environ.get(DEPLOYMENT_ROLE_ENV, "")
    if not enable_attention_dp:
        return "attention DP is off (no response gather to merge)"
    if disable_overlap_scheduler:
        return "the overlap loop is off"
    if kv_cache_transceiver is None:
        return "no KV cache transceiver (not a disaggregated server)"
    if role != "ctx":
        return f"{DEPLOYMENT_ROLE_ENV}={role or '<unset>'}, not ctx (a generation or aggregated server)"
    return None


def veto_drain_iters_from_env() -> int:
    return int(os.environ.get(VETO_DRAIN_ITERS_ENV, DEFAULT_VETO_DRAIN_ITERS))


@dataclasses.dataclass
class _KvConnectorTransferDeadline:
    expires_at: float
    reason: str = "Timed out waiting for an ADP KV connector transfer"


# Environment variable to control the benchmark disagg fill target.
BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME = "TLLM_BENCHMARK_REQ_QUEUES_SIZE"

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


# Environment variable to control which ranks print step logging.
# Format: comma-separated rank IDs, e.g. "0,1,3", or "all" for all ranks.
# Default: "0" (only rank 0 prints, matching existing behavior).
PROFILE_LOG_RANKS_ENV_VAR_NAME = "TLLM_PROFILE_LOG_RANKS"

# TLLM_CTX_PAIRS_LOG=1 (diagnostic, default off): every rank logs, for each forward with context chunks, the exact attention
# work it was scheduled -- chunks, tokens and sum over its chunks of n_i * (prefix_i + n_i / 2) (query x key pairs of a causal
# chunk over its cached prefix) -- for the served ctx step model. Decision-time quantities only; no effect on
# scheduling.
_CTX_PAIRS_LOG = os.environ.get("TLLM_CTX_PAIRS_LOG", "0") == "1"
# DWDP-DEEP: with TRTLLM_DWDP_JIT_FORM_LAYERS, skip the late formation while the forward in flight carries a non-final
# prompt chunk (its next chunk fills the next pass anyway).
_JIT_EXEMPT_CHUNKED = os.environ.get("TRTLLM_DWDP_JIT_EXEMPT_CHUNKED",
                                     "0") == "1"

# C++ LlmRequest.pause() requires a prompt-length cap. Recompute pause should
# replay all generated tokens in PyTorch instead of inheriting TRT build-time
# max_input_len truncation.
_UNBOUNDED_PAUSE_MAX_INPUT_LEN = 0x7fffffff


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


def _sleep_wakeup_ack_ready(comm, source: int, tag: _SleepWakeupTag) -> bool:
    """Return whether an ACK is ready without blocking on recv."""
    if hasattr(comm, "iprobe"):
        return comm.iprobe(source=source, tag=tag)
    if hasattr(comm, "Iprobe"):
        return comm.Iprobe(source=source, tag=tag)
    raise RuntimeError(
        "_sleep_wakeup_comm does not support nonblocking ACK probe")


def _recv_sleep_wakeup_ack_until(comm,
                                 source: int,
                                 deadline: float,
                                 expected_op_id: Optional[str] = None,
                                 expected_phase: Optional[str] = None) -> dict:
    """Receive a sleep/wakeup ACK before an absolute monotonic deadline."""
    while True:
        if _sleep_wakeup_ack_ready(comm, source, _SleepWakeupTag.ACK):
            ack = comm.recv(source=source, tag=_SleepWakeupTag.ACK)
            if (expected_op_id is not None
                    and ack.get("op_id") != expected_op_id):
                logger.warning(
                    f"Ignoring stale sleep/wakeup ACK from rank {source} for "
                    f"op_id={ack.get('op_id')} (expected op_id={expected_op_id})."
                )
                continue
            ack_phase = ack.get("phase")
            if (expected_phase is not None and ack_phase is not None
                    and ack_phase != expected_phase):
                logger.warning(
                    f"Ignoring stale sleep/wakeup ACK from rank {source} for "
                    f"phase={ack_phase} (expected phase={expected_phase}).")
                continue
            return ack
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out waiting for sleep/wakeup ACK from rank {source} "
                f"by deadline {deadline:.6f}")
        time.sleep(_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S)


def _recv_sleep_wakeup_ack(comm, source: int, timeout_s: float) -> dict:
    """Receive a sleep/wakeup ACK with a bounded nonblocking poll loop."""
    return _recv_sleep_wakeup_ack_until(comm, source,
                                        time.monotonic() + timeout_s)


# Queue-gated decode cap on a disaggregated generation worker (opt-in, default off).
# TLLM_GEN_BURST_GATE=1 with TLLM_GEN_BURST_BASE=B (< max_batch_size) runs the worker at B decode rows and raises the
# cap to TLLM_GEN_BURST_MHI (default: max_batch_size) while the waiting queue (requests not yet admitted to a sequence
# slot; replicated on every TP rank) holds >= TLLM_GEN_BURST_QTHR requests. The cap returns to B once the queue holds
# <= TLLM_GEN_BURST_QOFF (default 0); rows above B then drain as they finish (no new request is started while more
# than the cap are decoding, none is paused). The engine must be built for MHI rows (max_batch_size >= MHI, CUDA graph
# batch_sizes up to MHI, max_num_tokens >= MHI x (1 + max_draft_len)). Length-blind: reads the waiting-queue length and
# the count of decoding rows only (no prompt or output length). Unset TLLM_GEN_BURST_GATE: no change.
GEN_BURST_GATE_ENV = "TLLM_GEN_BURST_GATE"


class _GenBurstCap:
    """State of the queue-gated decode cap (see the comment above). Decisions use rank-replicated state only."""

    LOG_S = 60.0

    def __init__(self, engine_cap: int, environ=None):
        env = os.environ if environ is None else environ

        def _int(name, default):
            raw = env.get(name, "").strip()
            return default if not raw else int(raw)

        self.engine_cap = engine_cap
        self.base = _int("TLLM_GEN_BURST_BASE", engine_cap)
        self.m_hi = _int("TLLM_GEN_BURST_MHI", engine_cap)
        self.q_thr = _int("TLLM_GEN_BURST_QTHR", 4)
        self.q_off = _int("TLLM_GEN_BURST_QOFF", 0)
        if not 1 <= self.base <= self.m_hi <= engine_cap:
            raise ValueError(
                f"{GEN_BURST_GATE_ENV}: need 1 <= BASE ({self.base}) <= MHI ({self.m_hi}) <= "
                f"max_batch_size ({engine_cap})")
        if self.q_thr < 1 or self.q_off < 0 or self.q_off >= self.q_thr:
            raise ValueError(
                f"{GEN_BURST_GATE_ENV}: need QTHR >= 1 and 0 <= QOFF < QTHR, got "
                f"{self.q_thr} / {self.q_off}")
        self.high = False
        self.cap = self.base
        # Counters (logged every LOG_S s): iterations seen / in high mode, transitions, max queue, max rows.
        self.iters = 0
        self.high_iters = 0
        self.raises = 0
        self.max_queue = 0
        self.max_rows = 0
        self._last_log = time.monotonic()

    def describe(self) -> str:
        return (
            f"base {self.base}, m_hi {self.m_hi} (engine {self.engine_cap}), q_thr {self.q_thr}, "
            f"q_off {self.q_off}")

    def update(self, queue_len: int, decoding_rows: int) -> int:
        """One iteration: returns the decode-row cap (admission and forward) for this iteration."""
        self.iters += 1
        self.max_queue = max(self.max_queue, queue_len)
        self.max_rows = max(self.max_rows, decoding_rows)
        if not self.high and queue_len >= self.q_thr:
            self.high = True
            self.raises += 1
        elif self.high and queue_len <= self.q_off:
            self.high = False
        if self.high:
            self.high_iters += 1
            self.cap = self.m_hi
        else:
            # Rows above the base drain as they finish; none is paused. The cap only falls while low (a first-token
            # request that the scheduler orders ahead of a decoding row cannot ratchet it back up).
            self.cap = max(self.base, min(self.cap, decoding_rows))
        return self.cap

    def maybe_log(self, rank: int) -> None:
        now = time.monotonic()
        if rank != 0 or now - self._last_log < self.LOG_S:
            return
        self._last_log = now
        logger.info(
            f"[gen-burst-cap] {self.describe()}: iters {self.iters}, high {self.high_iters}, raises "
            f"{self.raises}, max queue {self.max_queue}, max decoding rows {self.max_rows}, now high "
            f"{self.high} cap {self.cap}")


def _adp_route_cap(executor,
                   new_requests: Optional[List[RequestQueueItem]] = None
                   ) -> int:
    """Per-rank request cap of attention-DP routing for ``executor``.

    ``max_num_active_requests`` plus the attention-DP prefetch seats. With
    ``new_requests`` given and a router that does not tell request types
    apart, the seats count only when every request is generation-only.
    """
    base = executor.max_num_active_requests
    cap = getattr(executor, "_adp_rank_request_cap", base)
    if (new_requests is None or cap == base
            or executor.adp_router.defers_requests):
        return cap
    if all(item.request is not None and not item.child_req_ids
           and getattr(item.request, "request_type",
                       None) == RequestType.REQUEST_TYPE_GENERATION_ONLY
           for item in new_requests):
        return cap
    return base


def _strip_py_multimodal_data_post_prefill(request: LlmRequest) -> None:
    """Drop encoder outputs and raw inputs after prefill or early termination.

    Wraps `strip_mm_data_for_generation` and mutates the shared `request.py_multimodal_data`
    in-place so the `LlmRequest`'s multimodal tensors actually get freed (unlike
    `MultimodalParams.strip_for_generation`, which rebinds a per-forward-call wrapper's attribute
    and leaves the request's dict untouched).
    """
    mm_data = getattr(request, "py_multimodal_data", None)
    if mm_data:
        strip_mm_data_for_generation(mm_data)
    # Drop the per-item encoder state alongside the dict clear above. The
    # state and the published `multimodal_embedding` are two references to
    # one embedding buffer, so both have to go for the GPU memory to be
    # freed -- and a request stripped mid-encode only has the state's.
    # Clearing it is also the byte-budget release: the scheduler derives
    # occupancy from live states, so this request stops counting next tick.
    request.py_mm_encoder_state = None


@contextmanager
def _distributed_warmup_guard(dist: Distributed,
                              mapping: Mapping) -> Iterator[None]:
    """Arm the rank-crash watchdog when warmup fails on a subset of ranks.

    Warmup runs from ``PyExecutor.__init__``, before the executor loop and so
    before ``_event_loop_wrapper`` arms this watchdog itself. A rank that
    raises here leaves every peer blocked in a warmup collective it will
    never join, until that peer's own HangDetector times out.

    The watchdog's grace period is what keeps the failure diagnosable: the
    worker's setup/RPC error path reports the exception before the abort
    tears the world down, and ``TLLM_RANK_CRASH_HARD_KILL_GRACE`` tunes it.

    ``SystemExit`` / ``KeyboardInterrupt`` are excluded for the same reason
    ``_event_loop_wrapper`` leaves them unarmed: they are teardown signals
    the launcher is already acting on, and an MPI_Abort on top would turn a
    clean Ctrl-C into exit 137.

    A SYMMETRIC crash -- every rank raising out of warmup, e.g. an OOM every
    rank hits at the same allocation -- arms no watchdog at all: the
    ``all_ranks_crashed`` probe proves nobody is stranded in a collective, so
    the error can propagate through the worker's setup/RPC path and the serve
    front end can tear the world down cleanly. This matters because the kill
    armed here (``error_delivered=None``) cannot be suppressed, and in the
    launcher-spawned (mgmn) deployment the rank processes host a persistent
    MPI task loop that legitimately outlives a failed engine.

    Peer count spans the model communicator and ``MPI.COMM_WORLD``: DWDP
    peers live only in the latter, while a TorchDist launch can have several
    model ranks in a single-process MPI world. The symmetric-crash probe only
    trusts a communicator that spans the whole peer count, so a DWDP mismatch
    falls back to arming the watchdog.
    """
    try:
        yield
    except Exception:
        if dist.world_size > 1 or mapping.dwdp_enabled:
            world = max(dist.world_size, global_mpi_size())
            if all_ranks_crashed(world):
                logger.error(
                    f"Warmup failed on all {world} ranks (symmetric crash): "
                    "no peer is stranded in a collective, so the cross-rank "
                    "hard kill is not armed and the error propagates to a "
                    "clean shutdown.")
            else:
                start_rank_crash_kill_watchdog(world, error_delivered=None)
        raise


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


#: The no-op context of an untimed hook (``_host_sub`` with the host phase timer off).
_NO_SUB = nullcontext()


def _host_sub(executor, name: str):
    """TLLM_HOST_PHASE_TIMING: a sub-timer of the current iteration's phase (host_phase_timer.HostPhaseTimer.sub) for
    one of the executor's hooks; a shared no-op context otherwise. A module function, so the loop stand-ins of the
    unit tests, which replace every ``self.<method>`` the loop calls, leave it alone."""
    ht = getattr(executor, "_ht_cur", None)
    return ht.sub(name) if ht is not None else _NO_SUB


def _host_laps(executor):
    """TLLM_HOST_PHASE_PREPARE_SUBS: the current iteration's ``Laps`` for the decoder runner's input preparation
    (host_phase_timer.HostPhaseTimer.laps), or None."""
    ht = getattr(executor, "_ht_cur", None)
    return ht.laps() if ht is not None else None


#: TLLM_HOST_PHASE_FORWARD_SUBS=1 (default off; with TLLM_HOST_PHASE_TIMING): the forward phase's pieces as sub-timers
#: -- forward.pre (from _forward_step's start to the model call: keep-alive, head-split plan, route capture, dummy
#: counts), forward.model (the model engine's forward), and inside it the decoder runner's forward.prepare_inputs (the
#: inputs and metadata) and forward.run (the model's launches: eager or the breakable graph, the KV connector's
#: per-layer hooks inside, which the connector times as layer_hooks.pre / layer_hooks.post). Read once; diagnostic only.
_FORWARD_SUBS = os.environ.get("TLLM_HOST_PHASE_FORWARD_SUBS", "0") == "1"


def _forward_sub(executor, name: str):
    """``_host_sub`` for the forward phase's pieces when _FORWARD_SUBS is on; the shared no-op context otherwise."""
    return _host_sub(executor, name) if _FORWARD_SUBS else _NO_SUB


#: TLLM_EXECUTOR_GC_FREEZE=1 (default off; read when warmup ends): once, at the end of the executor's warmup, a full
#: collection, then gc.freeze() (every object alive then -- the model, the KV cache manager, the pool's tables -- moves
#: to the permanent generation, so no later collection walks it) and generation 0's threshold raised to
#: TLLM_EXECUTOR_GC_GEN0 (default 50,000; the other generations' thresholds stay): fewer and shorter collections on the
#: executor thread while serving. Rank-local; nothing else changes.
GC_FREEZE_ENV = "TLLM_EXECUTOR_GC_FREEZE"
GC_GEN0_ENV = "TLLM_EXECUTOR_GC_GEN0"


def _freeze_gc_after_warmup(environ=os.environ,
                            gc_module=None) -> Optional[Tuple[int, int, int]]:
    """GC_FREEZE_ENV: collect, freeze and raise generation 0's threshold; the new thresholds, or None when off."""
    raw = (environ.get(GC_FREEZE_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{GC_FREEZE_ENV} must be 0 or 1, got {raw!r}")
    if raw == "0":
        return None
    gen0_raw = (environ.get(GC_GEN0_ENV, "") or "").strip()
    try:
        gen0 = int(gen0_raw) if gen0_raw else 50000
    except ValueError as exc:
        raise ValueError(
            f"{GC_GEN0_ENV} must be an integer, got {gen0_raw!r}") from exc
    if gen0 <= 0:
        raise ValueError(f"{GC_GEN0_ENV} must be positive, got {gen0}")
    if gc_module is None:
        import gc as gc_module
    gc_module.collect()
    gc_module.freeze()
    _, gen1, gen2 = gc_module.get_threshold()
    gc_module.set_threshold(gen0, gen1, gen2)
    return gen0, gen1, gen2


def _join_async_saves(executor, worker=None) -> None:
    """TRTLLM_KV_POOL_SAVE_ASYNC: before `executor`'s thread frees, slides or allocates pages, the save passes the
    pool's planner thread still has queued run and the KV cache manager's and the execution streams wait for their
    copies (MooncakeStoreConnectorWorker.join_async_saves), timed as the host timer's `save_join` sub (the planner's
    time the executor waits for). Nothing without the switch."""
    if worker is None:
        worker = getattr(getattr(executor, "kv_connector_manager", None),
                         "worker", None)
    join = getattr(worker, "join_async_saves", None)
    if join is None or not getattr(getattr(worker, "kv_pool", None),
                                   "save_async", False):
        return
    streams = [
        getattr(getattr(executor, "kv_cache_manager", None), "_stream", None),
        getattr(executor, "execution_stream", None)
    ]
    unique = [
        x for i, x in enumerate(streams)
        if x is not None and all(x is not y for y in streams[:i])
    ]
    if unique:
        with _host_sub(
                executor, "save_join"
        ):  # the host timer's sub: what the executor waits for the planner
            join(unique)


def _join_pending_page_reads(executor, requests) -> None:
    """The unified KV pool's landed-after-H2D mode: before `executor`'s thread frees or slides pages of `requests`,
    the KV cache manager's stream waits for their page reads still running on a pool loader stream (a load's
    read-back, MooncakeStoreConnectorWorker.join_pending_page_reads), so a released page's ready event comes after
    them. Nothing without such reads (the worker's O(1) check); a module function, so the executor stand-ins of the
    tests that bind PyExecutor methods need nothing for it."""
    worker = getattr(getattr(executor, "kv_connector_manager", None), "worker",
                     None)
    _join_async_saves(executor, worker)
    join = getattr(worker, "join_pending_page_reads", None)
    if join is None or not requests:
        return
    stream = (getattr(getattr(executor, "kv_cache_manager", None), "_stream",
                      None) or getattr(executor, "execution_stream", None))
    joined = join([request.py_request_id for request in requests], stream)
    if isinstance(
            joined, int
    ) and joined > 0:  # guard 5 at work: the stream waits for that many read-backs
        _note_pool_executor("page_read_joins", joined)


def _note_pool_executor(key: str, n: int = 1, pool=None) -> None:
    """The unified KV pool's landed-after-H2D guards, the executor's half, counted on the context pool's stats line
    (CtxPool.note_executor: guard_commit_unheld, verdict_restarts, page_read_joins). Only ever
    called in that mode; nothing for a pool without the counters."""
    if pool is None:
        from .kv_pool.ctx_side import active
        pool = active()
    note = getattr(pool, "note_executor", None)
    if note is not None:
        note(key, n)


#: The image whose KVCacheManagerV2 wrapper (kv_cache_manager_v2.py: built into the image, never overlaid) has the
#: in-pass admission and the held block commits (an earlier KV cache manager branch).
HELD_COMMITS_IMAGE = "held-commits-cpp"

#: TRTLLM_KV_POOL_CTX_NO_REUSE=1 (default off; the unified pool's "context only transfers"): a KV connector on
#: KVCacheManagerV2 is allowed with KV cache block reuse off when the context attention reads a served prefix from its
#: pages -- chunked prefill on (the attention's runtime features: the TRTLLM backend then runs paged context FMHA for
#: every context chunk) and not an MLA model (its cached-KV context path is not validated with reuse off). Anything
#: else is refused as without the switch. The KV cache manager itself is unchanged: with reuse off it matches and
#: commits nothing, and a connector-served prefix is all the cached KV a request has.
CTX_NO_REUSE_ENV = "TRTLLM_KV_POOL_CTX_NO_REUSE"


def _ctx_no_reuse_refusal(attn_runtime_features, mla: bool) -> Optional[str]:
    """Why CTX_NO_REUSE_ENV cannot let a connector run with block reuse off (None: it can)."""
    if attn_runtime_features is None:
        return "the model engine exposes no attention runtime features (chunked prefill cannot be confirmed)"
    if not getattr(attn_runtime_features, "chunked_prefill", False):
        return (
            "chunked prefill is off, so the context attention does not read the served prefix from its pages "
            "(set enable_chunked_prefill=True)")
    if mla:
        return "the model uses MLA, whose cached-KV context path is not validated with block reuse off"
    return None


def _kv_cache_manager_lacks(manager, needs) -> List[str]:
    """Which of `needs` the KV cache manager's class lacks: "in_pass" (``try_admit_early_prefix_load(in_pass=)``) or a
    method name (``commit_held``, ``commit_held_context``). Read off the class the image built in, at start."""
    import inspect
    cls = type(manager)
    missing = []
    for need in needs:
        if need == "in_pass":
            admit = getattr(cls, "try_admit_early_prefix_load", None)
            try:
                ok = admit is not None and "in_pass" in inspect.signature(
                    admit).parameters
            except (TypeError, ValueError):
                ok = False
            if not ok:
                missing.append("try_admit_early_prefix_load(in_pass=)")
        elif not callable(getattr(cls, need, None)):
            missing.append(need)
    return missing


#: The unified KV pool's landed-after-H2D mode: the commit hold (``py_commit_holds``) a request carries from the moment
#: its pool load goes out until that load's read-back verdict -- its blocks stay out of the reuse tree meanwhile.
VERDICT_HOLD = "verdict"


def _hold_commits(request, holder: str) -> None:
    """Add `holder` to the request's commit holds (KVCacheManagerV2.commit_held: no block commit while any remains)."""
    holds = getattr(request, "py_commit_holds", None)
    if not isinstance(holds, set):
        holds = request.py_commit_holds = set()
    holds.add(holder)


def _release_commit_hold(request, holder: str) -> bool:
    """Take `holder` off the request's commit holds; whether it was there."""
    holds = getattr(request, "py_commit_holds", None)
    if not isinstance(holds, set) or holder not in holds:
        return False
    holds.discard(holder)
    return True


def _drop_verdict_hold(request) -> None:
    """A path on which no read-back verdict comes for the request's pool load any more -- the load failed, the request
    restarts (a bad verdict, a failed in-pass load, the send gate's restart) or its resources go (a release, a
    cancellation): its VERDICT_HOLD goes too, or its blocks would never reach the reuse tree."""
    holds = getattr(request, "py_commit_holds", None)
    if isinstance(holds, set):
        holds.discard(VERDICT_HOLD)


#: The in-pass landing failure's restart reason (PyExecutor._restart_failed_landings' default).
_IN_PASS_LOAD_FAILED = "its in-pass load failed (watchdog or loader)"  # nosec B105
#: Set to 1 (default off) for an in-pass load's failure to restart its request with the pool: released as a restart
#: (the pool's keep=True, no `lost`, no tombstone) and offered a prefix once more instead of recomputing its prompt.
INPASS_RESTART_KEEPS_POOL_ENV = "TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL"
#: Restarts with the pool per request; past them, a further failure recomputes as before (no endless re-binding).
INPASS_RESTART_REUSE_MAX = 2


def _inpass_restart_keeps_pool() -> bool:
    return os.environ.get(INPASS_RESTART_KEEPS_POOL_ENV, "0").strip() == "1"


def _forget_pool_context_estimate(executor, request) -> None:
    """TRTLLM_KV_POOL: a request restarting from its prompt has the scheduler retake its memoized uncached-prompt
    estimate (KVCacheV2Scheduler.forget_pool_context_estimate: the whole prompt now; a no-op with the pool off)."""
    forget = getattr(getattr(executor, "scheduler", None),
                     "forget_pool_context_estimate", None)
    if callable(forget):
        forget(request.py_request_id)


def _needs_held_commits_image(what: str, missing) -> str:
    return (
        f"{what} needs the KVCacheManagerV2 wrapper of image {HELD_COMMITS_IMAGE} (kv_cache_manager_v2.py is built "
        f"into the image and never overlaid), but this image's lacks {', '.join(missing)}; refusing to start"
    )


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


@dataclasses.dataclass
class BatchStatePP(BatchState):
    microbatch_id: int = -1
    # TLLM_PP_STAGE_AGREE=1 only: request id -> end of the context chunk this
    # micro-batch ran, captured at launch (the live cursor moves on with the
    # chunks launched after it).
    context_chunk_ends: Optional[Dict[int, int]] = None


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


# MCB diagnostics (TRTLLM_MCB_DIAG=1, logging only): [MCB] pass / req lines on tp rank 0, see
# _mcb_pre_park / _mcb_post_park. Read once at import, like the scheduler's switch.
_MCB_DIAG = os.environ.get("TRTLLM_MCB_DIAG", "0") == "1"

#: The padding reserve's request id is ``llm_request.ADP_PAD_RESERVE_REQUEST_ID`` (imported above), next to
#: ``ATTENTION_DP_DUMMY_REQUEST_ID``: DFlash's slot map routes both to its dummy slot (``is_adp_pad_request_id``).
#: ``TRTLLM_ADP_PAD_RESERVE=1`` turns the reserve on (attention DP; default off: the stock pad).
#: Unset, it is on where the KV pool's generation side holds pages (write-back pull or pull_lazy): held
#: pages may fill a rank's pool, and a pad dummy short of its drafter block trips DFlash's device check;
#: ``0`` keeps it off there too. Any other positive integer N is read as on: one reserve serves every pad, because a
#: pad's use ends in the iteration that took it (``_update_request_states`` or the veto's roll-back run before the next
#: ``_prepare_and_schedule_batch``, overlap loop included), so at most one use is ever open; a use found still open is
#: counted ("reserve busy" on the pad-count line) and the pad falls back to a fresh dummy.
ADP_PAD_RESERVE_ENV = "TRTLLM_ADP_PAD_RESERVE"
#: Seconds between a rank's ``attention-DP pads`` INFO lines (only when a pad happened since the last one).
ADP_PAD_REPORT_S = 60.0
#: ``TLLM_ADP_PAD_WARN_PER_MIN`` (default 6): at most this many "Cannot allocate ADP pad dummy" warnings per rank and
#: minute; the others are counted ("warn_suppressed" on the ``attention-DP pads`` line). Without a limit a rank that
#: cannot pad logs one per iteration (5,300 in one minute).
ADP_PAD_WARN_PER_MIN_ENV = "TLLM_ADP_PAD_WARN_PER_MIN"
#: ``TLLM_ADP_PAD_PENDING_LOAD=1`` pads an attention-DP rank whose whole scheduled batch waits on
#: asynchronous KV prefix loads. The connector takes those requests out of the batch after the fleet agreed to forward,
#: which used to leave the rank empty and veto every rank's forward. Default off.
ADP_PAD_PENDING_LOAD_ENV = "TLLM_ADP_PAD_PENDING_LOAD"
#: ``TLLM_ADP_SKIP_IDLE_FORWARD=1`` (default off; the non-overlap loop only): when no rank's final batch holds a real
#: request -- every rank forwards only padding dummies, e.g. each one's requests all park on asynchronous prefix loads
#: and TLLM_ADP_PAD_PENDING_LOAD padded every rank (11 % of the context ranks' time in such forwards) --
#: the fleet skips the forward: ``_can_queue``'s allgather carries each rank's real rows (no other collective), and the
#: veto paths every skipped iteration takes already roll the pads back. Counted as "all idle" on the verdict line.
ADP_SKIP_IDLE_FORWARD_ENV = "TLLM_ADP_SKIP_IDLE_FORWARD"


def adp_skip_idle_forward(enable_attention_dp: bool) -> bool:
    """ADP_SKIP_IDLE_FORWARD_ENV: on only with attention DP (read identically on every rank)."""
    raw = (os.environ.get(ADP_SKIP_IDLE_FORWARD_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(
            f"{ADP_SKIP_IDLE_FORWARD_ENV} must be 0 or 1, got {raw!r}")
    return bool(enable_attention_dp) and raw == "1"


#: Seconds between the per-rank ``ADP forward verdicts`` INFO lines (attention DP only; default 0 = off).
ADP_VERDICT_REPORT_ENV = "TLLM_ADP_VERDICT_REPORT_S"
#: ``TLLM_KV_STEP_GUARD=1``: before ``_can_queue``'s allgather, take out of the batch every generation row whose KV
#: allocation does not cover this step's writes (``PyExecutor._guard_kv_step``). Default off.
KV_STEP_GUARD_ENV = "TLLM_KV_STEP_GUARD"
DEFAULT_ADP_VERDICT_REPORT_S = 0.0


def _queue_item_prompt_len(item) -> int:
    """A queue item's prompt tokens (0 when it carries none here)."""
    req = getattr(item, "request", None)
    tokens = getattr(req, "input_token_ids", None) if req is not None else None
    if tokens is None or len(tokens) == 0:
        tokens = getattr(req, "input_token_ids_array",
                         None) if req is not None else None
    return 0 if tokens is None else len(tokens)


def _queue_item_chain(item, tokens_per_block: int):
    """(chain hashes, max_end, disaggregated id) of a queued request as the KV connector hashes the bound request
    (mooncake_store.keys.BlockHashChain in its ReuseScope: the cache salt, text only), or None for one whose scope the
    queue item does not tell alike (LoRA, multimodal) or that carries no tokens here. The bound request's gate checks
    the chain against its own (CtxPool._check_early)."""
    req = getattr(item, "request", None)
    if req is None or getattr(req, "lora_config", None) is not None:
        return None
    if getattr(req, "multimodal_input", None) is not None:
        return None
    tokens = getattr(req, "input_token_ids", None)
    if tokens is None or len(tokens) == 0:
        tokens = getattr(req, "input_token_ids_array", None)
    if tokens is None or len(tokens) == 0:
        return None
    from .connectors.mooncake_store.keys import BlockHashChain, ReuseScope
    chain = BlockHashChain(
        tokens_per_block,
        scope=ReuseScope(cache_salt=getattr(req, "cache_salt", None)))
    hashes = list(chain.extend(tokens))
    params = getattr(req, "py_disaggregated_params", None)
    urid = getattr(params, "disagg_request_id",
                   None) if params is not None else None
    return hashes, (len(tokens) -
                    1) // tokens_per_block, None if urid is None else int(urid)


class PyExecutor:
    # Commit finished disaggregated-generation receives for reuse after the
    # step's forward is launched (RuntimeHooks.defer_gen_reuse_commit, or
    # TRTLLM_DEFER_GEN_REUSE_COMMIT=1).
    _defer_gen_reuse_commit = False
    # Attention-DP groups (adp_groups): stock defaults (no groups); __init__ sets them from
    # TRTLLM_ADPTP_ATTN_TP. Class-level so executors built without __init__ stay stock.
    _adp_group_tp = 1
    _adp_dp_rank = 0
    _adp_group_check = False
    # GB300 executor state (post-launch fetch budget, always-step, light attention-DP broadcast, fast request build,
    # early previous-batch, DWDP manager): class-level so executors built without __init__ run the default path.
    _rt_budget = None
    _always_step = False
    _adp_light_broadcast = False
    _fast_request_build = False
    _early_prev_batch = 0
    dwdp_manager = None
    # Minimum number of async micro batches for async PP execution.
    # This is a trade-off between memory usage and performance.
    # If the number of micro batches is too small, the executor will spend too much time in synchronization.
    # If the number of micro batches is too large, the executor will spend too much host memory (No additional GPU memory is required).
    # 1024 in-flight micro batches can avoid synchronization in most cases and keep host memory usage low.
    MIN_ASYNC_MICRO_BATCH_NUM = 1024
    # True while the overlap loop has armed KVCacheManagerV2's opt-in deferred
    # close (TRTLLM_KV_DEFER_CLOSE=1). Declared on the class so instances built
    # without running __init__ read it too.
    _kv_defer_close_armed = False
    # Cross-stage reuse agreement (TLLM_PP_STAGE_AGREE=1, pp_stage_agree.py) and
    # the first rank's request ids it holds out of the current scheduler pass.
    # Declared on the class so instances built without __init__ read them too.
    _pp_stage_agree: Optional[PPStageAgreement] = None
    _pp_stage_agree_held: frozenset = frozenset()
    _pp_stage_agree_exhausted_logged = False
    # Onboard-ahead of held first-chunk prefixes (TLLM_KV_ONBOARD_AHEAD, kv_cache/onboard_ahead.py):
    # built on the first step; False once the knob read found it off.
    _kv_onboard_ahead = None
    # TLLM_PP_STAGE_AGREE_EARLY_ACCEPT (pp_stage_agree.py): first rank only.
    _pp_agree_early = None
    # Optimistic admission (pp_stage_agree.py): every rank; off in this build.
    _pp_opt = None
    _pp_opt_fuzz = 0
    _pp_opt_fuzz_count = 0
    _pp_opt_fuzz_file = None
    # TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE and the session-lease load gate (TRTLLM_KV_SESSION_LEASE): __init__ sets
    # them; declared on the class so instances built without __init__ take the knob-off path.
    _gen_poll_skip_idle = False
    _gen_receive_admitted = False
    _gen_poll_skipped = 0
    _lease_load_sinks: tuple = ()
    # Admission back-pressure of a pipeline-parallel DFlash context server
    # (TRTLLM_PP_DFLASH_CONTEXT=1 with TLLM_PP_STAGE_AGREE=1, pp_admission.py):
    # the first rank's ledger of the followers' KV room (None when off), the
    # first chunks it holds out of the current scheduler pass for lack of room
    # on a follower, and whether it held one back. Declared on the class so
    # instances built without __init__ read them too.
    _pp_admission: Optional[PPAdmissionLedger] = None
    _pp_admission_held: frozenset = frozenset()
    # KV round trip (TRTLLM_KV_ROUND_TRIP=1, disaggregation/native/kv_round_trip/runtime.py):
    # the runtime (None when off) and the waiting first chunks it holds out of
    # the current scheduler pass while their conversation's chain returns.
    # Declared on the class so instances built without __init__ read them too.
    _kv_round_trip = None
    _round_trip_held: frozenset = frozenset()
    _pp_admission_blocked = False
    # Store tier admission gate (TLLM_KV_STORE_TIER_ADMIT_RESIDENT=1,
    # store_admit_gate.py): None until the first store prefetch reads the
    # knobs, then the gate (or None when off); the first PP rank uses it to
    # hold the first chunks whose store reads have not landed. Declared on the
    # class so instances built without __init__ read them too.
    _store_admit_gate: Optional[StoreAdmitGate] = None
    _store_admit_checked = False
    # Follower: host time spent building its pool snapshots, and how many.
    _pp_admission_snapshot_seconds = 0.0
    _pp_admission_num_snapshots = 0
    # Opt-in per-stage counters of the context path (TRTLLM_PP_CTX_DIAG=1,
    # pp_ctx_diag.py). Declared on the class so instances built without
    # __init__ read it too.
    _pp_ctx_diag: Optional[PPCtxDiag] = None
    # Host run-ahead of a non-last PP stage (TLLM_PP_ASYNC_DEPTH,
    # pp_async_depth.py); None keeps the one-behind synchronization. Declared
    # on the class so instances built without __init__ read it too.
    _pp_host_lookahead: Optional[PPHostLookahead] = None
    # Host run-ahead depth of the last PP stage (TLLM_PP_ASYNC_DEPTH); 1 keeps
    # the stock relay of the micro-batch run in the previous iteration.
    _pp_last_rank_async_depth = 1
    # Whether the PP context-server paths run in the automatic mode, and the
    # environment their knob readers read (pp_context_server.py; None reads
    # os.environ). Declared on the class so instances built without __init__
    # read them too.
    _pp_auto = False
    _pp_environ: Optional[Any] = None
    # Whether the last PP rank relays only the sampled rows of a SpecSampler
    # host state (TLLM_PP_COMPACT_SPEC_RELAY=1, pp_spec_relay.py). Declared on
    # the class so instances built without __init__ read it too.
    _pp_compact_spec_relay = False
    # rank 0's idle waker under the prefix pull (kv_cache/idle_waker.py), or None.
    # Declared on the class so instances built without __init__ read it too.
    _idle_waker = None
    # Whether this follower applies the released reservations of a schedule
    # message before adopting its batch (TLLM_PP_FOLLOWER_EARLY_RELEASE=1,
    # _pp_stage_agree_early_release), what it applied in the current
    # iteration, and how many applications it logged. Declared on the class so
    # instances built without __init__ read them too.
    _pp_follower_early_release = False
    _pp_early_released: Optional[Dict[int, tuple]] = None
    _pp_early_release_logs = 0
    _pp_early_release_in_batch_warned = False
    # Idle child-chain demotion (TLLM_KV_SUBAGENT_IDLE_DROP_S,
    # subagent_idle_drop.py): whether it runs on this rank, this rank's PP loop
    # pass count, and the keys the first rank demoted at the current pass, to
    # be stamped on its schedule message. Declared on the class so instances
    # built without __init__ read them too.
    _subagent_idle_drop_on = False
    _subagent_idle_pass = 0
    _subagent_idle_pending: Optional[List[str]] = None
    # Long-chain protection (TLLM_KV_LONGCHAIN_PROTECT_ISL,
    # longchain_protect.py): whether it runs on this rank, this rank's PP loop
    # pass count, and the operations the first rank applied at the current
    # pass, to be stamped on its schedule message. Declared on the class so
    # instances built without __init__ read them too.
    _longchain_protect_on = False
    _longchain_pass = 0
    _longchain_pending_ops: Optional[List[Tuple[str, str, int]]] = None
    # Whether this rank, when it schedules, sends its context chunks so the
    # other PP ranks run its batch (TLLM_PP_ADOPT_LEADER_SCHEDULE=1, implied by
    # TLLM_PP_STAGE_AGREE=1; _pp_adopt_leader_schedule). Declared on the class
    # so instances built without __init__ read it too.
    _pp_adopt_leader_chunks = False
    # PP disagg send / termination agreement without PP-group collectives
    # (TLLM_PP_DISAGG_LAGGED_CONSENSUS=1, disaggregation/orchestration/
    # pp_lagged_consensus.py). Declared on the class for the same reason.
    _pp_disagg_lag: Optional[PPDisaggLaggedConsensus] = None
    # Set by ``_init_disagg_pp_termination``; declared for the idle-pass hook.
    _disagg_pp_termination_handler = None
    # Post-launch generation admission state (see ``__init__``). Declared on
    # the class so instances built without __init__ read them too; there the
    # post-launch pass is off and every scheduling pass admits as before.
    _gen_admit_post_launch = False
    _gen_admit_post_launch_armed = False
    _post_launch_fetched = False
    _defer_gen_init_this_pass = False
    _gen_admit_chunk_tokens = 0
    _gen_free_chunk_tokens = 0
    # TLLM_PP_EARLY_KV_SEND=1:
    # a follower PP stage publishes each context-only request's KV as soon as
    # its own forward of the last chunk finished, instead of when it handles
    # the micro-batch (lag - 1 iterations after launch, k stage periods after
    # the first rank on stage k). Set by ``_init_pp_early_kv_send``.
    _pp_early_kv = False
    _pp_early_kv_pending: Optional[List[Any]] = None
    _pp_early_kv_stats: Optional[Dict[str, float]] = None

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
            enable_kv_pool_rebalance: bool = False) -> None:
        super(PyExecutor, self).__init__()
        # Opt-in (default off): interpreter GIL switch interval, in microseconds. Background store threads
        # (Mooncake save/load/probe) running Python bookkeeping can hold the GIL for up to the switch interval
        # (5 ms by default) each time this thread, which drops it at every CUDA/MPI call, wants it back.
        _switch_us = os.environ.get("TRTLLM_PY_SWITCH_INTERVAL_US", "")
        if _switch_us:
            sys.setswitchinterval(float(_switch_us) * 1e-6)
            logger.info(
                f"PyExecutor: GIL switch interval {float(_switch_us):g} us (TRTLLM_PY_SWITCH_INTERVAL_US)"
            )
        # Opt-in (default off): NVTX ranges inside the Mooncake store connector and the context admission path.
        if os.environ.get("TRTLLM_MC_NVTX", "0") == "1":
            from .connectors.mooncake_store import nvtx_probe
            nvtx_probe.install()
        # Opt-in (default off): skip the generation transfer-status poll until the first generation receive is
        # admitted. Under TP the poll is a rank-synchronized status round (two allgathers) every iteration, also on a
        # context-only server that never receives. Admission (receive_gen_init) takes the same requests on every rank,
        # so every rank skips alike; from the first admission on, every iteration polls as before.
        self._gen_poll_skip_idle = os.environ.get(
            "TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE", "0") == "1"
        self._gen_receive_admitted = False
        self._gen_poll_skipped = 0
        self._metrics: dict[str, float | dict[str, float]] = {}
        self.device_id = torch.cuda.current_device()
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
        logger.info(
            f"[PyExecutor] execution_stream initialized: {self.execution_stream}; "
            f"encoder_stream initialized: {self.encoder_stream}.")

        self.peft_cache_config = peft_cache_config

        self.iter_counter = 0
        # profile config
        _env_start_iters, _env_stop_iters = _load_iteration_indexes(
            PROFILE_START_STOP_ENV_VAR_NAME)
        # Convert to mutable sets so start_profile()/stop_profile() can
        # .add() runtime-configured iteration indices.
        # _load_iteration_indexes returns frozensets.
        self.profile_start_iters = set(_env_start_iters)
        self.profile_stop_iters = set(_env_stop_iters)

        # Runtime-configurable profiling state. Populated by start_profile()
        # when triggered via HTTP endpoints (e.g. trtllm-serve /start_profile)
        # or API calls. When these are None/False the _profiler() context
        # falls back to the environment-variable driven configuration.
        self._runtime_profile_trace_path: Optional[str] = None
        self._runtime_profile_activities: Optional[List[str]] = None
        self._runtime_profile_cuda_only: bool = False
        # Iteration markers added by the most recent runtime start_profile().
        # Tracked so stop_profile() can cancel a start that has not fired
        # yet (e.g. the caller stops before sending any requests) without
        # leaking a pending profile window that would start later.
        self._runtime_profile_pending_start_iter: Optional[int] = None
        self._runtime_profile_pending_stop_iter: Optional[int] = None

        # Mirrors the in-loop profile window state (maintained by
        # ``_profiler()``) so external callers can query whether a profile
        # is currently active. torch.profiler is not thread-safe so we do
        # NOT call .stop() from other threads; ``stop_profile()`` schedules
        # the iteration-scoped stop and (when triggered via an HTTP
        # handler) the server tickles the executor loop so the stop fires
        # even when the engine is otherwise idle.
        #
        # ``_profile_state_lock`` guards every read and write of
        # ``_profile_enabled`` AND of the pending markers /
        # ``_runtime_profile_*`` window fields above. Both the
        # re-entrancy guard in ``start_profile()`` and the
        # cancel-vs-schedule decision in ``apply_stop_config()`` depend
        # on that combined state, and they race against the executor
        # thread flipping the same fields inside ``profile_step``.
        self._profile_state_lock = threading.Lock()
        self._profile_enabled: bool = False

        # The profile-state machine (start/stop scheduling, broadcast
        # apply, per-iteration torch.profiler driver) lives in the
        # ``PyExecutorProfileManager``. ``PyExecutor`` keeps the state
        # fields above on ``self`` for backward-compat introspection;
        # the manager operates on those fields via a weakref.
        self._profile_manager = PyExecutorProfileManager(self)

        # related modules
        self.resource_manager = resource_manager
        self.model_engine = model_engine
        self._enable_adp_dummy_fixes = getattr(model_engine,
                                               "_enable_adp_dummy_fixes", False)
        self._enable_scheduler_aware_adp_dummy = getattr(
            model_engine, "_enable_scheduler_aware_adp_dummy", False)
        self._enable_non_overlap_adp_forward_intent = getattr(
            model_engine, "_enable_non_overlap_adp_forward_intent", False)
        # Compatibility checks and MultimodalScheduler wrapping live in
        # `create_py_executor_instance`; the executor only keeps the flag
        # its loop paths branch on.
        self._mm_encoder_item_scheduling_enabled = getattr(
            model_engine, "mm_encoder_item_scheduling_enabled", False)
        self.scheduler = scheduler
        self.enable_attention_dp = model_engine.enable_attention_dp
        # Pad a rank whose whole batch waits on async KV loads; per-rank forward-verdict counters.
        self._adp_pad_pending_load = (self.enable_attention_dp
                                      and os.environ.get(
                                          ADP_PAD_PENDING_LOAD_ENV, "0") == "1")
        self._adp_skip_idle_forward = adp_skip_idle_forward(
            self.enable_attention_dp)
        # TRTLLM_KV_POOL_EARLY_LOOKUP (kv_pool/ctx_side.EARLY_LOOKUP_ENV): a queued request's lookup from the rank
        # predicted to bind it (`_issue_early_lookups`); `_early_owner`: queue item id -> that rank, every rank alike.
        self._early_lookup = False
        self._early_owner: "OrderedDict[int, int]" = OrderedDict()
        if self.enable_attention_dp and os.environ.get(
                "TRTLLM_KV_POOL", "off").strip() not in ("", "off"):
            from .kv_pool.ctx_side import early_lookup_on
            self._early_lookup = early_lookup_on()
        self._adp_verdict_report_s = (float(
            os.environ.get(ADP_VERDICT_REPORT_ENV,
                           DEFAULT_ADP_VERDICT_REPORT_S))
                                      if self.enable_attention_dp else 0.0)
        self._kv_step_guard = os.environ.get(KV_STEP_GUARD_ENV, "0") == "1"
        if self._kv_step_guard:
            logger.info(
                f"KV step guard on ({KV_STEP_GUARD_ENV}=1): a generation row whose KV allocation does not "
                "cover its step leaves the batch (kv_step_short_rows, adp_pad_short; warned when non-zero)"
            )
        # The model's attention-DP context admission (runtime_hooks.ContextAdmission), or None.
        self._context_admission = (runtime_hooks_of(
            getattr(model_engine, "model", None)).context_admission
                                   if self.enable_attention_dp else None)
        # The model's real-row writer (runtime_hooks.ForwardRowsWriter), or None.
        self._forward_rows = runtime_hooks_of(
            getattr(model_engine, "model", None)).forward_rows
        # The model's context head-split sink (runtime_hooks.HeadSplitSink) under attention DP, or None: every rank adds
        # its forwarded chunks' row to the batch-size all-gather of _can_queue and builds the same plan before the forward.
        self._head_split = (runtime_hooks_of(
            getattr(model_engine, "model", None)).head_split
                            if self.enable_attention_dp else None)
        self._head_split_rows = None
        self._head_split_step = 0
        self._head_split_logged = 0
        self._head_split_stats = Counter()
        self._head_split_report_t = time.monotonic()
        # The plan's share-count rule (TLLM_HEAD_SPLIT_PLANNER: greedy = today's, search = planner v2); it travels in the
        # gathered row, so ranks that read different settings get no plan instead of different plans.
        self._head_split_planner = head_split_planner_from_env(
        ) if self._head_split is not None else 0
        # TLLM_HEAD_SPLIT_ROWS_LOG=<N>: log the gathered rows and the plan of every N-th forward (exact input for offline replay of the planner; 0 = only the first 10 plans)
        self._head_split_rows_every = int(
            os.environ.get("TLLM_HEAD_SPLIT_ROWS_LOG", "0") or 0)
        if self._head_split is not None:
            logger.info(
                "context head split on: the model takes a per-step plan (deep chunks above the step's mean "
                "global-attention work ship 2-KV-head shares to ranks below it), built on every attention-DP "
                "rank from the rows gathered with the forward's batch sizes; share-count planner "
                f"{'search' if self._head_split_planner & 1 else 'greedy'}"
                f"{', several shares per helper' if self._head_split_planner & 2 else ''} "
                "(TLLM_HEAD_SPLIT_PLANNER, TLLM_HEAD_SPLIT_MULTI)")
        self.dist = dist
        # TRTLLM_ALWAYS_STEP=1 (default off): this executor is one of several whose models step in lockstep (the
        # shared expert-parallel MoE of several TP groups): every iteration runs one forward -- a generation dummy
        # when nothing is scheduled -- and the request fetch never blocks. Tensor parallelism only.
        self._always_step = (os.environ.get("TRTLLM_ALWAYS_STEP", "0") == "1"
                             and not self.enable_attention_dp
                             and dist.pp_size == 1)
        # A lockstep executor started in warmup (the memory-profiling run) waits on an empty queue as a stock
        # executor does instead of stepping dummies. Its dummy requests end on the same step in every lockstep
        # executor, so no executor steps past the others, and its loop is parked in the request fetch when the main
        # thread clears is_warmup (a flag every rank of the group clears at its own time, which the fill gate's TP
        # collectives read). Set in start_worker.
        self._always_step_idle_run = False
        if self._always_step:
            logger.info("Lockstep stepping: a generation dummy runs when "
                        "nothing is scheduled")
        # Attention-DP groups (adp_groups, TRTLLM_ADPTP_ATTN_TP): the router routes to groups of
        # _adp_group_tp ranks, every rank of a group admits and schedules the same requests, and only the
        # group's first rank returns their responses. 1 = stock attention DP (or none).
        self._adp_group_tp = (adp_groups.group_attn_tp(dist.mapping)
                              if self.enable_attention_dp else 1)
        self._adp_dp_rank = (adp_groups.dp_rank(dist.mapping)
                             if self.enable_attention_dp else 0)
        self._adp_group_check = (self._adp_group_tp > 1
                                 and adp_groups.check_enabled())
        self.sampler = sampler
        # Opt-in in-graph sampling: let the engine sample inside its forward CUDA
        # graph. The sampler resolves each batch to a tier and stages the
        # buffers the in-graph step reads; the engine keys its graph cache on
        # the tier and calls back at the tail of the forward. Both hooks stay
        # unregistered (and the engine unchanged) unless the sampler implements
        # the protocol and the feature is enabled.
        if (getattr(model_engine, "enable_in_graph_sampling", False)
                and hasattr(sampler, "resolve_in_graph_sample_type")):
            model_engine.register_sample_type_resolver(
                sampler.resolve_in_graph_sample_type,
                sampler.stage_in_graph_sampling)
            model_engine.register_sample_in_graph_callable(
                self._sample_in_graph)
        self.drafter = drafter
        self.draft_model_engine = getattr(self.drafter, "draft_model_engine",
                                          None)
        self.guided_decoder = guided_decoder
        self.disable_overlap_scheduler = disable_overlap_scheduler
        # TLLM_ADP_CTX_ONE_RESPONSE_GATHER: one response gather per overlap-loop iteration on a context-only server
        # (decided once the KV cache transceiver is known, below).
        self._one_response_gather = False
        self._response_hold: List[Tuple[int, LlmResponse]] = []
        self._defer_response_gather = False
        self._one_gather_stats = Counter()
        self._one_gather_report_t = time.monotonic()
        self._one_gather_skipped_t: Optional[float] = None
        self.enable_kv_pool_rebalance = enable_kv_pool_rebalance
        # Iteration throttle for the KV pool rebalance check.  See
        # _can_pause_for_rebalance / _agreed_need_adjustment.
        self._rebalance_check_interval = KV_POOL_REBALANCE_CHECK_INTERVAL
        # Countdown of drain iterations remaining before a pipeline-parallel
        # rebalance can run; None when no rebalance is pending.  Only
        # _executor_loop_pp uses it -- see _start_pp_rebalance_drain.
        self._pp_rebalance_drain_iters: Optional[int] = None
        self.enable_early_first_token_response = enable_early_first_token_response
        # Opt-in (TRTLLM_EARLY_PREV_BATCH): in the overlap loop the previous batch (responses, KV sends) is processed
        # after the next forward has been queued; when that enqueue is paced by the GPU (DWDP weight prefetch) this
        # delays responses by most of a pass. 1 = process it before queueing the next forward if it has finished;
        # 2 = wait for it there; 3 = 1, else at the first DWDP layer boundary after it has finished.
        self._early_prev_batch = int(
            os.environ.get("TRTLLM_EARLY_PREV_BATCH", "0") or 0)
        self._early_prev_counts = [0, 0, 0]
        self._early_prev_hook_state = [False]
        # See _unsent_context_state (crash guard; default off).
        self._unsent_ctx_save_guard = os.environ.get(
            "TLLM_CTX_UNSENT_CONNECTOR_SAVE_GUARD", "0") == "1"
        self.virtual_memory_pools = virtual_memory_pools

        # enqueue and _fetch_new_requests used data
        self.active = True
        self.max_beam_width = max_beam_width
        self.max_draft_len = max_draft_len
        self.max_total_draft_tokens = max_total_draft_tokens
        self.llm_args = self.model_engine.llm_args
        self._kv_connector_config = self.llm_args.kv_connector_config
        self.max_stats_len = self.llm_args.max_stats_len
        self.max_num_tokens = self.llm_args.max_num_tokens
        self.print_log = self.llm_args.print_iter_log
        self.enable_iter_perf_stats = self.llm_args.enable_iter_perf_stats
        self.enable_iter_req_stats = self.llm_args.enable_iter_req_stats
        self.iter_perf_stats_interval = self.llm_args.iter_perf_stats_interval
        # Request counts not yet reported by an IterationStats record. They
        # accumulate across iterations skipped by iter_perf_stats_interval and
        # drain into the next emitted record, so sums over records stay exact.
        self._pending_num_new_active_requests = 0
        self._pending_num_completed_requests = 0
        self.stream_interval = self.llm_args.stream_interval
        self._defer_gen_reuse_commit = (
            runtime_hooks_of(self.model_engine.model).defer_gen_reuse_commit
            or os.environ.get("TRTLLM_DEFER_GEN_REUSE_COMMIT", "0") == "1")
        self.perf_manager = PerfMetricsManager(
            enabled=getattr(self.llm_args, 'return_perf_metrics', False),
            dp_rank=self.dist.tp_rank if self.enable_attention_dp else None)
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
        spec_config = getattr(self.model_engine, 'spec_config', None)
        if spec_config is not None:
            window = getattr(spec_config, 'acceptance_rate_window_size', None)
            threshold = getattr(spec_config, 'acceptance_rate_threshold', None)
            if window and threshold is not None:
                self.speculation_gate = SpeculationGate(window, threshold)

        # response used data
        self.response_lock = threading.Lock()
        self.response_cv = threading.Condition(self.response_lock)
        self.responses = {}
        self.result_wait_queues = {}
        # If the event-loop thread (PyExecutor._event_loop_wrapper) raises
        # an exception (e.g. KV cache OOM), it is stashed here and read by
        # two local consumers so they can surface it instead of hanging:
        #   - _await_single_response re-raises it as a RuntimeError, and
        #   - BaseWorker.AwaitResponseHelper (the bridge between this
        #     engine and per-request GenerationResult queues) reads it to
        #     broadcast an ErrorResponse to every pending request, waking
        #     callers parked in queue.get() / aqueue.get().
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
        self._is_kv_manager_v2 = isinstance(self.kv_cache_manager,
                                            KVCacheManagerV2)
        # Session-lease load gate (TRTLLM_KV_SESSION_LEASE_GATE_WAITING_OFF):
        # the lease sets fed this executor's waiting / active counts per step.
        self._lease_load_sinks = [
            m._session_leases
            for m in (self.kv_cache_manager, self.draft_kv_cache_manager)
            if getattr(getattr(m, "_session_leases", None), "gate", None)
            is not None
        ]
        self.enable_joint_kv_cache_reuse = (
            self._is_kv_manager_v2
            and self.kv_cache_manager.enable_joint_kv_cache_reuse)
        # V2 owns KV allocation, suspend, resume, and context finalization.
        # The executor skips the V1 terminate/pause paths and finalizes V2
        # context resources before transfer or response handling can terminate
        # a request.
        self._prefetched_request_ids: set[int] = set()
        # Store tier only: request id -> the KV cache its store pages were
        # prefetched through (None: a transient one).
        self._store_prefetched: dict[int, object] = {}
        self.enable_kv_cache_events = self.kv_cache_manager is not None and (
            self.kv_cache_manager.event_buffer_max_size > 0 or getattr(
                self.kv_cache_manager, "streaming_kv_events_enabled", False))
        self.enable_kv_cache_reuse = self.kv_cache_manager is not None and self.kv_cache_manager.enable_block_reuse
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
        # their KV transfer overlaps the running decode. The engine widened
        # its sequence-slot pool by the same amount; 0 unless opted in.
        self.disagg_gen_prefetch_requests = (getattr(
            model_engine, "disagg_gen_prefetch_requests",
            0) if kv_cache_transceiver is not None else 0)
        if self.disagg_gen_prefetch_requests > 0:
            logger.info(
                f"[PyExecutor] disaggregated generation KV prefetch: admitting "
                f"up to {self.disagg_gen_prefetch_requests} generation-only "
                f"requests beyond max_num_active_requests="
                f"{self.max_num_active_requests}; the forward batch is still "
                f"capped at max_batch_size")
        # Under attention DP the prefetch seats are per rank
        # (TLLM_DISAGG_GEN_PREFETCH_ADP=1): a rank may hold that many
        # generation-only requests beyond max_num_active_requests while the
        # scheduler still caps its forward batch at max_batch_size.
        self._adp_seat_extra = (self.disagg_gen_prefetch_requests
                                if self.enable_attention_dp else 0)
        engine_batch_size = getattr(model_engine, "batch_size",
                                    self.max_num_active_requests)
        if (self._adp_seat_extra > 0
                and self.max_num_active_requests < engine_batch_size):
            # The scheduler caps the forward batch at max_batch_size, which is
            # above the per-rank token-derived cap here; requests in the seats
            # could then push a decode step past max_num_tokens.
            logger.warning(
                f"[PyExecutor] attention-DP prefetch seats ignored: per-rank "
                f"max_num_active_requests={self.max_num_active_requests} is "
                f"below max_batch_size={engine_batch_size} (raise "
                f"max_num_tokens to max_batch_size * (1 + draft tokens))")
            self._adp_seat_extra = 0
        self._adp_rank_request_cap = (self.max_num_active_requests +
                                      self._adp_seat_extra)
        # Queue-gated decode cap (opt-in; see _GenBurstCap). Disaggregated generation workers without attention DP only.
        self._gen_burst_cap: Optional[_GenBurstCap] = None
        if os.environ.get(GEN_BURST_GATE_ENV, "0").strip() == "1":
            if (kv_cache_transceiver is None or self.enable_attention_dp
                    or not hasattr(self.scheduler, "max_num_requests")):
                raise ValueError(
                    f"{GEN_BURST_GATE_ENV}=1 needs a disaggregated generation worker without attention DP "
                    f"and a scheduler with max_num_requests (got {type(self.scheduler).__name__})"
                )
            self._gen_burst_cap = _GenBurstCap(self.max_num_active_requests)
            self.scheduler.max_num_requests = self._gen_burst_cap.cap
            logger.info(
                f"[gen-burst-cap] on: {self._gen_burst_cap.describe()}, prefetch seats "
                f"{self.disagg_gen_prefetch_requests}")
        self.active_requests: List[LlmRequest] = []
        self.expected_num_active_requests = 0
        # Buffer for responses staged by rank-divergent paths (disagg transfer
        # completion, ADP error handling). With ADP, _enqueue_responses does a
        # tp_gather collective; the owning DP rank has a response but the other
        # rank does not, causing a collective mismatch deadlock. Buffering the
        # responses and flushing them at a synchronised point in the executor
        # loop avoids the mismatch.
        self._pending_transfer_responses: List[Tuple[int, LlmResponse]] = []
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
        # The padding reserve (``_acquire_adp_pad_reserve``), the request that allocated its KV cache; None until
        # held, then held for good. ``_adp_pad_reserve_in_use`` is True while one pad uses it.
        self._adp_pad_reserve: Optional[LlmRequest] = None
        self._adp_pad_reserve_in_use = False
        self._adp_pad_reserve_takeovers = 0
        # Set by the pre-schedule pad when it leaves this iteration's generation pad to the reserve
        # (``_pad_attention_dp_dummy_request``); ``_pad_empty_attention_dp_batch`` then pads even a rank with no
        # active request. Pad counts by kind (``_note_adp_pad``), reported every ADP_PAD_REPORT_S.
        self._adp_pad_due = False
        self._adp_pads: Counter = Counter()
        self.async_transfer_manager = AsyncTransferManager(
            self.resource_manager,
            should_store_blocks=self.enable_disagg_partial_reuse_store)

        # Wire the transfer manager into the V2 scheduler's deadlock detector.
        if hasattr(self.scheduler, "set_async_transfer_manager"):
            self.scheduler.set_async_transfer_manager(
                self.async_transfer_manager)

        # Router is built after async_transfer_manager so KVCacheAwareADPRouter
        # can receive the transfer-manager reference at construction time.
        self.adp_router: ADPRouter = ADPRouter.create(
            dist=self.dist,
            has_seq_slot_headroom=getattr(model_engine,
                                          "_enable_overlap_headroom", False),
            kv_cache_manager=self.kv_cache_manager,
            attention_dp_config=self.llm_args.attention_dp_config,
            async_transfer_manager=self.async_transfer_manager,
            max_total_draft_tokens=self.max_total_draft_tokens,
            seat_extra=self._adp_seat_extra,
            generation_only_request_type=RequestType.
            REQUEST_TYPE_GENERATION_ONLY,
            enable_attention_dp=self.enable_attention_dp,
        )
        # Opt-in live per-rank timer of the GEN router's best fit
        # (TLLM_ADP_GEN_ROUTER_PLACE=bestfit); armed before warmup captures the
        # CUDA graphs, so its kernels are part of them.
        attach_model = getattr(self.adp_router, "attach_model", None)
        if attach_model is not None:
            attach_model(self.model_engine.model)
        if self._adp_group_tp > 1:
            # Attention-DP groups route over one collapsed state per group; only the group-safe routers
            # (adp_groups.GROUP_SAFE_ROUTERS) index their tables by group.
            why = adp_groups.router_mismatch(type(self.adp_router).__name__)
            if why is not None:
                raise ValueError(
                    f"{adp_groups.ENV}={self._adp_group_tp}: {why}")
        self._init_ctx_late_bind()
        self._init_gen_fit_bind()

        self.previous_batch: Optional[BatchState] = None
        # Consecutive forward-vetoed iterations, and the streak after which
        # the overlap loop drains its previous batch (see _veto_drain_due).
        self._veto_streak = 0
        self._veto_drain_iters = veto_drain_iters_from_env()
        self.has_previous_draft_tokens = False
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
        # The PP context-server knobs this executor reads
        # (disaggregation/pp_context_server.py): on a disaggregated server at
        # pipeline_parallel_size > 1 that sets none of them, the automatic
        # settings; otherwise the process environment.
        pp_layout = dict(pp_size=self.dist.pp_size,
                         disaggregated=kv_cache_transceiver is not None)
        self._pp_auto = pp_context_server_auto(**pp_layout)
        self._pp_environ = pp_context_server_environ(
            **pp_layout,
            tp_size=self.dist.tp_size,
            cp_size=self.dist.cp_size,
            enable_attention_dp=bool(self.enable_attention_dp))
        # Compact relay of SpecSampler host states (pp_spec_relay.py): only
        # the sending (last) rank reads it; every rank decodes both forms.
        self._pp_compact_spec_relay = compact_spec_relay_enabled(
            self._pp_environ)

        # list of requests in each PP micro batch
        # The synchronous relay retires each microbatch within its own
        # iteration, so pipeline-depth many slots suffice (more with the
        # opt-in TLLM_PP_RING_DEPTH, see pp_ring.py); the async relay thread
        # needs a large window to absorb its delivery lag.
        self.num_micro_batches = resolve_num_micro_batches(
            self.dist.pp_size,
            self.pp_async_broadcast_sample_state,
            self.MIN_ASYNC_MICRO_BATCH_NUM,
            environ=self._pp_environ)
        self.micro_batches: List[BatchStatePP
                                 | None] = [None] * self.num_micro_batches
        pp_lag = relay_lag(self.dist.pp_size, self.num_micro_batches,
                           self.pp_async_broadcast_sample_state)
        if self.dist.is_last_pp_rank:
            self._pp_last_rank_async_depth = resolve_pp_async_depth(
                self.dist.pp_size,
                self.pp_async_broadcast_sample_state,
                pp_lag,
                environ=self._pp_environ,
                warn=logger.warning)
            pp_async_depth = self._pp_last_rank_async_depth
        else:
            self._pp_host_lookahead = create_pp_host_lookahead(
                self.dist.pp_size,
                False,
                self.pp_async_broadcast_sample_state,
                pp_lag,
                environ=self._pp_environ,
                warn=logger.warning)
            pp_async_depth = (1 if self._pp_host_lookahead is None else
                              self._pp_host_lookahead.depth)
        # Opt-in (TLLM_PP_FOLLOWER_ASYNC_DEPTH): the non-first stages get
        # their own host run-ahead, so they adopt schedules (and answer reuse
        # proposals) closer to the first rank. Unset: as above.
        from .pp_async_depth import resolve_follower_async_depth
        follower_depth = (resolve_follower_async_depth(
            self.dist.pp_size, self.pp_async_broadcast_sample_state, pp_lag)
                          if self.dist.pp_rank != 0 else None)
        if follower_depth is not None:
            if self.dist.is_last_pp_rank:
                self._pp_last_rank_async_depth = follower_depth
                self._pp_host_lookahead = None
            else:
                self._pp_host_lookahead = (PPHostLookahead(follower_depth)
                                           if follower_depth > 1 else None)
            pp_async_depth = follower_depth
        if pp_async_depth > 1:
            logger.info(f"PP stage {self.dist.pp_rank}: host runs up to "
                        f"{pp_async_depth} micro-batches ahead of its device "
                        "(TLLM_PP_ASYNC_DEPTH).")
        self.send_handles = [None] * self.num_micro_batches
        # schedule handle for PP to propagate the first PP rank's schedule result
        self.send_schedule_handles = [None] * self.num_micro_batches
        self.send_expected_batch_num_handles = [None] * self.num_micro_batches
        self.unhandled_batch_counter = 0
        self.pp_scheduler_max_retry_count = int(
            os.environ.get("TLLM_PP_SCHEDULER_MAX_RETRY_COUNT", 10))
        # Opt-in cross-stage agreement on reused prefixes (pp_stage_agree.py).
        self._pp_stage_agree = self._create_pp_stage_agreement(
            kv_connector_manager)
        # Opt-in (TLLM_PP_STAGE_AGREE_EARLY_ACCEPT, pp_stage_agree.py):
        # the first rank reads the followers' reuse answers as soon as they
        # arrive instead of ``lag`` iterations later. None keeps the stock read.
        self._pp_agree_early = self._create_pp_agree_early()
        # Optimistic admission (pp_stage_agree.py; off in this build): the
        # first rank admits a first chunk without an agreement round; a stage
        # that cannot claim its prefix poisons it and every rank restarts it.
        self._pp_opt = self._create_pp_optimistic()
        # Opt-in admission back-pressure (pp_admission.py): the first rank
        # admits a new prompt only while every stage has KV room for it.
        self._pp_admission = self._create_pp_admission()
        # Opt-in, log-only per-stage counters of the context path
        # (pp_ctx_diag.py); after the agreement, which counts into them.
        self._pp_ctx_diag = self._create_pp_ctx_diag()
        # Opt-in (TLLM_PP_ADOPT_LEADER_SCHEDULE=1, implied by
        # TLLM_PP_STAGE_AGREE=1): the first rank sends its context chunks with
        # the schedule and the other ranks run exactly its batch
        # (_pp_adopt_leader_schedule). Off, the schedule's chunk fields are
        # None and each follower keeps its own pass.
        # In the automatic mode the adoption runs exactly where the agreement
        # does.
        self._pp_adopt_leader_chunks = (
            self._pp_stage_agree is not None
            if self._pp_auto else pp_adopt_leader_schedule_enabled(
                self.dist.pp_size, self._pp_environ))
        # Opt-in (TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1, on top of the above): the
        # first rank also sends the order in which its pass allocated the
        # chunks, and the other ranks adopt them in that order. Off, they adopt
        # in the batch order.
        from .pp_stage_agree import pp_adopt_in_admission_order_enabled
        self._pp_adopt_in_admission_order = (
            self._pp_stage_agree is not None
            if self._pp_auto else pp_adopt_in_admission_order_enabled(
                self.dist.pp_size, self._pp_environ))
        if self._pp_adopt_in_admission_order and hasattr(
                self.scheduler, "record_context_admission_order"):
            self.scheduler.record_context_admission_order = True
        # Opt-in (TLLM_PP_FOLLOWER_EARLY_RELEASE=1, on top of
        # TLLM_PP_STAGE_AGREE=1): a follower applies the schedule message's
        # dropped and lowered reservations before adopting its batch
        # (_pp_stage_agree_early_release). Off, it applies them after the
        # adoption only (_pp_stage_agree_answer).
        self._pp_follower_early_release = (
            self._pp_stage_agree is not None
            and self._pp_stage_agree.reuse_enabled
            and pp_follower_early_release_enabled(self.dist.pp_size,
                                                  self._pp_environ))
        if self._pp_follower_early_release and self.dist.pp_rank != 0:
            logger.info(
                f"{PP_FOLLOWER_EARLY_RELEASE_ENV}=1: PP stage "
                f"{self.dist.pp_rank} applies the reservations the first rank "
                "dropped or lowered before adopting its batch.")
        elif (not self._pp_follower_early_release and self.dist.pp_size > 1
              and not self._pp_auto
              and pp_follower_early_release_requested(self._pp_environ)):
            logger.warning(
                f"{PP_FOLLOWER_EARLY_RELEASE_ENV}=1 is ignored: it needs "
                f"{PP_STAGE_AGREE_ENV}=1 and block reuse.")
        # Opt-in (TLLM_KV_SUBAGENT_IDLE_DROP_S): the first rank demotes idle
        # child chains and stamps their keys on its schedule message; the other
        # stages demote the same keys at the same pass.
        self._subagent_idle_drop_on = self._init_subagent_idle_drop()
        # Opt-in (TLLM_KV_LONGCHAIN_PROTECT_ISL): every rank keeps long chains
        # pending at their context end; the first rank pins and releases them
        # and stamps the operations on its schedule message; the other stages
        # apply the same operations at the same pass.
        self._longchain_protect_on = self._init_longchain_protect()
        self.pp_multi_stream_sample = os.environ.get(
            "TRTLLM_PP_MULTI_STREAM_SAMPLE", "1") == "1"
        self.sample_stream = torch.cuda.Stream()
        self.finish_sample_event = torch.cuda.Event()
        # Set of request IDs that are currently in flight across all micro batches
        # or waiting for synchronized PP resource teardown. The scheduler avoids
        # these requests until their prior execution state is safe to reuse.
        self.inflight_req_ids = ReqIdsSet()
        self._pending_recompute_pause_ids: set[int] = set()
        # Opt-in (TRTLLM_DWDP_MIN_BATCH_WAIT=1): a bounded wait before scheduling a pass that would carry little new
        # work, while the forward in flight still runs. Single-rank overlap executors only: every rank would have to
        # wait identically, and without the overlap executor the GPU idles during any wait.
        self._min_batch_waiter = min_batch_waiter_from_env()
        if self._min_batch_waiter is not None and (
                self.dist.world_size > 1 or self.enable_attention_dp
                or self.disable_overlap_scheduler):
            logger.warning(
                "TRTLLM_DWDP_MIN_BATCH_WAIT is ignored: it needs a single-rank world and the overlap executor"
            )
            self._min_batch_waiter = None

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
            if getattr(self.model_engine, "_torch_compile_piecewise_cuda_graph",
                       False):
                raise NotImplementedError(
                    "Piecewise CUDA graph is not supported for "
                    "encoder-decoder models. Disable "
                    "torch_compile_config.enable_piecewise_cuda_graph.")
            if (getattr(self.model_engine, "cuda_graph_config", None)
                    is not None and getattr(self.model_engine, "spec_config",
                                            None) is not None):
                raise NotImplementedError(
                    "Speculative decoding with CUDA graph is not supported "
                    "for encoder-decoder models.")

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
        self.is_warmup = True

        self.execution_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.execution_stream), \
                _distributed_warmup_guard(self.dist, self.dist.mapping):
            self.model_engine.warmup(self.resource_manager)
            if self.draft_model_engine is not None:
                self.draft_model_engine.warmup(self.resource_manager)

        # Ensure the default stream waits for execution_stream to complete
        # before subsequent operations.
        torch.cuda.current_stream().wait_stream(self.execution_stream)
        self.encoder_launch_executor = (ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="encoder-launch")
                                        if self.is_encoder_decoder else None)
        self.pending_encoder_steps: List[PendingEncoderStep] = []
        if self.encoder_launch_executor is not None:
            # CUDA graph capture inherits per-thread CUDA library state. Capture
            # on the same single worker that owns every runtime encoder replay.
            self.encoder_stream.wait_stream(self.execution_stream)
            with _distributed_warmup_guard(self.dist, self.dist.mapping):
                self.encoder_launch_executor.submit(
                    self._warmup_encoder_cuda_graphs_enc_dec).result()

        self.is_warmup = False

        # Snapshot some cumulative KV cache counters so that stats reported to
        # users exclude blocks reused and missed during warmup dummy requests.
        if hasattr(self.kv_cache_manager, 'snapshot_warmup_baseline'):
            self.kv_cache_manager.snapshot_warmup_baseline()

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
        self.adp_ctx_waiting_iters_count = 0
        self.adp_ctx_batching_wait_iters_count = 0
        self.batch_wait_iters_count = 0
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
        #: TLLM_HOST_PHASE_TIMING=<window> (diagnostic, default off): host phase timing of the overlap loop, the
        #: critical window and the GPU step-start gap per iteration (host_phase_timer.py). None when off.
        self._host_timer = _host_phase_timer.from_env(rank=getattr(
            dist, "rank", 0),
                                                      dist=dist)
        if self._host_timer is not None:
            #: TLLM_HOST_STALL_SAMPLE_MS=<ms> (diagnostic): executor-thread stack samples of slow critical windows.
            self._host_timer.stall_sampler = _host_stall_sampler.from_env()
            self._host_timer.format_stall = _host_stall_sampler.format_samples
        #: The host timer of the current overlap-loop iteration (None outside one, in warm-up, or with it off): the
        #: KV connector's and the unified pool's hooks are timed as its sub-timers (``_host_sub``).
        self._ht_cur = None
        if self._host_timer is not None and kv_connector_manager is not None and hasattr(
                kv_connector_manager, "host_timer"):
            kv_connector_manager.host_timer = self._host_timer  # its per-layer hooks, timed in forward
        worker = getattr(kv_connector_manager, "worker",
                         None) if self._host_timer is not None else None
        if worker is not None and hasattr(worker, "host_timer"):
            worker.host_timer = self._host_timer  # its page-wait snapshots, timed in start_batch
        #: NATIVE_WATCHDOG_ENV: seconds without an executor
        #: iteration after which faulthandler prints every thread's stack,
        #: including threads frozen inside a native call with the GIL held,
        #: which the HangDetector (a Python thread) cannot report. Re-armed
        #: each iteration; set it below the HangDetector timeout. 0 = off.
        self._native_watchdog_s = float(
            os.environ.get(NATIVE_WATCHDOG_ENV, "0") or "0")
        self._native_watchdog_armed = False
        (self._hang_diagnostics, self._hang_diagnostic_forward_event
         ) = create_executor_hang_diagnostics(self.global_rank,
                                              self.hang_detector,
                                              torch.cuda.Event)
        #: TLLM_HANG_DUMP_S (hang_dump.py, default off): every thread's Python and native stack and the registered
        #: state once the HangDetector has gone that many seconds without a checkpoint (it is disarmed while the
        #: loop waits for requests), before anything aborts. None when off.
        self._hang_dump = _hang_dump.from_env(
            self.global_rank,
            self.hang_detector.seconds_since_checkpoint,
            progress=lambda: self.iter_counter)
        if self._hang_dump is not None:
            self._hang_dump.add_provider("executor", self._hang_dump_status)

        # request fetcher initialization
        self._set_global_steady_clock_offset()
        self.executor_request_queue = ExecutorRequestQueue(
            dist=self.dist,
            max_batch_size=max_batch_size,
            enable_iter_perf_stats=self.enable_iter_perf_stats,
            batch_wait_timeout_ms=self.batch_wait_timeout_ms,
        )
        if _CTX_BATCH_WAIT_SKIP:
            self.executor_request_queue.skip_batch_wait_when = self._holds_context_work
        # rank 0's idle wait while the prefix pull is on (kv_cache/idle_waker.py): one wake
        # token at a time, a pending inbox means "do not block", and the wait is bounded by a
        # heartbeat of HEARTBEAT_DEFAULT_S (1 s).
        self._idle_waker = None
        if self.dist.rank == 0:
            from .kv_cache import prefix_pull as _prefix_pull
            if _prefix_pull.prefix_pull_enabled():
                from .kv_cache import idle_waker as _idle_waker
                _q = self.executor_request_queue
                self._idle_waker = _idle_waker.IdleWaker(
                    request_queue=_q.request_queue,
                    enqueue_lock=_q.enqueue_lock,
                    make_token=lambda: RequestQueueItem(
                        PREFIX_LOAD_COMPLETION_REQUEST_ID,
                        finished_prefix_load_ids=[],
                        control_id=_idle_waker.WAKE_TOKEN_TAG),
                    is_active=lambda: _q.active,
                    pending_input=_prefix_pull.pending_input,
                    heartbeat_s=_idle_waker.HEARTBEAT_DEFAULT_S)
                # A PULL (owner) or reply (reader) wakes an executor that waits for requests.
                _prefix_pull.install_waker(self._prefix_pull_wake)
                logger.info(f"R1 idle: wake token + idle heartbeat "
                            f"{self._idle_waker.heartbeat_s:g} s on rank 0")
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
        self._adp_light_broadcast = self._adp_light_broadcast_enabled()
        self._fast_request_build = self._fast_request_build_enabled()
        from .rt_post_budget import \
            RtPostBudget  # TRTLLM_RT_POST_BUDGET_US (default off)
        self._rt_budget = RtPostBudget.create(self)
        self.request_broadcaster = RequestBroadcaster(
            self.dist,
            self.hang_detector,
            light_broadcast=self._adp_light_broadcast)

        # Waiting queue for requests that have been fetched but not yet scheduled
        self.waiting_queue: WaitingQueue = create_waiting_queue(
            waiting_queue_policy)

        self.control_request_barrier = threading.Event()
        self.control_action_done = threading.Event()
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
        self._adp_iter_stats = ADPIterStatsBuffer()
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

        self.kv_cache_transceiver = kv_cache_transceiver
        if kv_cache_transceiver is not None:
            self.hang_detector.register_status_provider(
                kv_cache_transceiver.get_status_dump)
        self._init_one_response_gather()
        cache_transceiver_config = getattr(self.llm_args,
                                           "cache_transceiver_config", None)
        max_tokens_in_buffer = getattr(cache_transceiver_config,
                                       "max_tokens_in_buffer", None)
        tokens_per_block = getattr(self.kv_cache_manager, "tokens_per_block",
                                   None)
        self._disagg_transfer_admission_controller = DisaggTransferAdmissionController(
            max_tokens_in_buffer, tokens_per_block)
        if (self.global_rank == 0
                and self._disagg_transfer_admission_controller.enabled()
                and transfer_window_bypass_eligible(self.kv_cache_transceiver,
                                                    self.dist,
                                                    self._is_kv_manager_v2)):
            logger.warning_once(
                f"[PyExecutor] Bypassing the executor transfer window "
                f"configured by max_tokens_in_buffer={max_tokens_in_buffer} "
                "for asynchronous Python generation with KV cache manager "
                "V2 and pp_size=1; "
                "scheduler KV cache capacity admission remains active.",
                key="disagg_transfer_window_bypass")
        self.is_benchmark_disagg = (self.benchmark_req_queues_size > 0
                                    and self.kv_cache_transceiver is not None)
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
        # Slow-start admission cap for benchmark disagg fill (see
        # _pop_from_waiting_queue).  0 = uninitialised; first throttled iter
        # seeds it to tp_size and each subsequent iter doubles it.
        self._fill_admit_cap: int = 0
        # Optional GPU keepalive for the fill gate (TRTLLM_GPU_KEEPALIVE=1).
        # Allocates nothing here; its device side is set up at its first tick.
        self._gpu_keepalive = GpuKeepalive.create_from_env(self.device_id)

        # Initialize disagg PP termination handler if needed
        self._init_disagg_pp_termination()
        self._init_kv_round_trip()
        self._init_pp_early_kv_send()

        if self.dist.pp_size > 1:
            self.event_loop = self._executor_loop_pp
        else:
            self.event_loop = self._executor_loop if self.disable_overlap_scheduler else self._executor_loop_overlap
        # Opt-in through the V2 scheduler (TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES).
        # Only the overlap loop has host time between a step's launch and the
        # wait on the previous one.
        self._context_admission_lookahead = bool(
            getattr(self.scheduler, "admission_lookahead_enabled", False))
        if self._context_admission_lookahead and (
                self.dist.pp_size > 1 or self.disable_overlap_scheduler
                or self.enable_attention_dp
                or self.kv_cache_transceiver is not None):
            self.scheduler.disable_admission_lookahead(
                "it runs only in the overlap executor loop of an aggregated "
                "server without attention DP")
            self._context_admission_lookahead = False
        # Post-launch admission: a disagg generation server fetches new
        # requests and admits its generation-init requests (KV allocation,
        # receive start) after the step's forward is queued instead of before
        # it. That host work then overlaps the queued forward and the previous
        # one instead of delaying the launch. Applies only where
        # _gen_admit_post_launch_supported() holds, and only on a generation
        # server: on a context-only server there is no generation-init work to
        # overlap, and moving the fetch after the launch only makes a request
        # that arrives during a step wait one more step (TTFT). The executor
        # does not know its disagg role up front (trtllm-serve's --server_role
        # stays in the HTTP server), so by default the pass is armed here and
        # turned on by the first generation-only request this executor fetches
        # (_enable_gen_admit_post_launch_on).
        post_launch_possible = self._init_gen_admit_post_launch()
        # Set by the post-launch pass: the next scheduling pass uses its fetch
        # and leaves generation-init admission to it.
        self._post_launch_fetched = False
        self._post_launch_new_requests: List[LlmRequest] = []
        self._defer_gen_init_this_pass = False
        # TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS=N (default 0 = off; needs the
        # post-launch pass): each post-launch pass grows generation-init KV by
        # at most N tokens in total, so a long prompt's allocation spreads over
        # several steps instead of delaying the next launch. Requests stay in
        # arrival order: a request still growing blocks the later ones.
        self._gen_admit_chunk_tokens = (self._gen_admit_chunk_tokens_from_env()
                                        if post_launch_possible else 0)
        # TRTLLM_DISAGG_GEN_FREE_CHUNK_TOKENS=N (default 0 = off; needs
        # TRTLLM_KV_DEFER_CLOSE=1): the post-launch flush of deferred closes
        # releases at most N tokens of capacity per step, so the release of a
        # long finished request spreads over several steps.
        self._gen_free_chunk_tokens = self._env_tokens(
            "TRTLLM_DISAGG_GEN_FREE_CHUNK_TOKENS")
        if self._gen_free_chunk_tokens and os.environ.get(
                "TRTLLM_KV_DEFER_CLOSE", "0") != "1":
            logger.warning("TRTLLM_DISAGG_GEN_FREE_CHUNK_TOKENS ignored: it "
                           "needs TRTLLM_KV_DEFER_CLOSE=1")
            self._gen_free_chunk_tokens = 0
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
        # Secondary MPI communicator and listener thread for multi-rank
        # sleep/wakeup control messages.  Both are None until start_worker()
        # calls Dup() (a collective) on the main thread.
        self._sleep_wakeup_comm = None
        self._sleep_wakeup_listener_thread: Optional[threading.Thread] = None
        # Serialises concurrent sleep/wakeup calls so that the control_action
        # + _sleep_wakeup_comm send/recv sequence is never interleaved.  Without
        # this, two concurrent RPC calls could both pass control_request_barrier
        # and race on the shared communicator, consuming the wrong ACKs.
        self._sleep_wakeup_lock = threading.Lock()

        self.kv_connector_manager = kv_connector_manager
        # Set by the executor creator when llm_args.store_host_donor is on;
        # released in shutdown().
        self.store_host_donor = None
        # Intra-worker shared L1 (TRTLLM_KV_L1_PEER, connectors/l1_peer):
        # started by _maybe_init_kv_connector_manager on every rank or none.
        self._l1_peer = None

        self._maybe_init_kv_connector_manager()
        # Gen relay (TRTLLM_MOONCAKE_STORE_GEN_RELAY=1, connectors/mooncake_store/gen_relay.py): on a generation
        # server, a finished request's leased prompt blocks the pool evicted are copied back out of its pages before
        # they are freed. None unless on (and only on a generation server).
        self._gen_relay = None
        if os.environ.get("TRTLLM_MOONCAKE_STORE_GEN_RELAY", "0") == "1":
            raise NotImplementedError(
                "TRTLLM_MOONCAKE_STORE_GEN_RELAY=1 needs a Mooncake store worker with the gen relay, which this branch "
                "does not carry")
        # The unified KV pool's generation side (TRTLLM_KV_POOL=unique|copy, kv_pool/gen_side.py): the blocks of a
        # received prompt the directory made this rank's are pre-copied to this machine's host arena before the decode
        # ends, and their pages are freed only once the directory confirmed the landing. None unless on (a generation
        # server).
        self._kv_pool_gen = None
        if os.environ.get("TRTLLM_KV_POOL_LAYOUT_OUT", "").strip():
            # Diagnostic (off unless set): this rank's pool layout into a file, the pool on or off -- used to start
            # the pool's movers from a run with the pool off.
            from .kv_pool.gen_side import write_layout
            write_layout(self)
        if os.environ.get("TRTLLM_KV_POOL", "off").strip() not in ("", "off"):
            from .kv_pool.gen_side import \
                create_for_executor as create_kv_pool_gen
            self._kv_pool_gen = create_kv_pool_gen(self)
            if self._kv_pool_gen is not None and hasattr(
                    self.scheduler, "set_page_holder"):
                # Held pages come back by themselves once their pre-copies land: not a scheduling deadlock.
                self.scheduler.set_page_holder(self._kv_pool_gen.holds_pages)
        # External KV pool hooks (TRTLLM_KV_HOOKS, kv_hooks.py; e.g. atrium); None when off.
        from . import kv_hooks
        self._kv_hooks = kv_hooks.load(self)
        # Bind-time prefetch (scheduler TRTLLM_SCHED_BIND_PREFETCH, engaged only when the scheduler accepted it) parks
        # its loads outside a batch: dispatch at the top of an iteration the loads a skipped batch start left behind
        # (_dispatch_parked_prefix_loads). Off by default.
        self._parked_load_dispatch = self._parked_load_dispatch_engaged(
            kv_connector_manager, self.scheduler)
        self._parked_load_dispatch_logged = False
        # In-pass prefix loads (TRTLLM_KV_CONNECTOR_IN_PASS_LOADS, default off): see _init_in_pass_loads.
        self._init_in_pass_loads()
        # The unified pool's landed-after-H2D mode holds block commits only with the image that honours the hold.
        self._check_pool_verdict_holds()
        connector_worker = getattr(kv_connector_manager, "worker", None)
        if self._hang_dump is not None and hasattr(connector_worker,
                                                   "loader_state"):
            # Host state first, then the CUDA queries (each provider gets its own deadline).
            self._hang_dump.add_provider("connector loads",
                                         connector_worker.loader_state)
            self._hang_dump.add_provider("connector streams",
                                         connector_worker.loader_streams)

        self.dwdp_manager = dwdp_manager

        if start_worker:
            self.start_worker()

    @property
    def metrics(self) -> dict[str, float | dict[str, float]]:
        """Return executor construction and model-engine startup metrics."""
        return self._metrics

    @property
    def _kv_connector_moves_kv(self) -> bool:
        """Whether an attached connector has any per-request work to do.

        A capacity-only connector transfers nothing, so both its hooks and the
        executor work surrounding them are no-ops.

        Read through `getattr` because some callers also run on the minimal
        executors unit tests assemble.
        """
        connector = getattr(self, "kv_connector_manager", None)
        return connector is not None and not connector.capacity_only

    @property
    def _head_split_regather(self) -> bool:
        """Whether the context head-split rows are gathered again after prepare_resources without a KV connector.

        The plan is built from the rows of the last _can_queue before the forward; only a connector that moves KV
        calls it after prepare_resources, so without one no plan is built (rows taken before the resources may not
        describe the forward). External KV pool hooks (kv_hooks.py, e.g. atrium) replace the connector: with them
        the executor gathers the rows once more after prepare_resources and plans from those. Off without hooks.
        """
        return (getattr(self, "_head_split", None) is not None
                and getattr(self, "_kv_hooks", None) is not None
                and not self._kv_connector_moves_kv)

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

            if self.kv_cache_manager is None:
                raise ValueError(
                    "KV Cache Connector requires a KV Cache Manager.")

            is_kv_cache_manager_v2 = isinstance(self.kv_cache_manager,
                                                KVCacheManagerV2)

            if self.enable_attention_dp and not is_kv_cache_manager_v2:
                raise NotImplementedError(
                    "KV connector attention data parallelism requires KVCacheManagerV2. "
                    "Set kv_cache_config.use_kv_cache_manager_v2=True.")

            from .connectors.registry import uses_connector

            context_only = getattr(self.kv_connector_manager, "context_only",
                                   False) is True
            # Union of our capacity_only / context_only exemption and PR #21270's:
            # mooncake-store saves only prompt blocks under speculative decoding.
            if (is_kv_cache_manager_v2 and self.max_draft_len > 0
                    and not capacity_only and not context_only
                    and not uses_connector(
                        getattr(self.llm_args, "kv_connector_config", None),
                        "mooncake-store")):
                raise NotImplementedError(
                    "KV Cache Connector is not supported with speculative "
                    "decoding. Rejected draft tokens "
                    "shrink a request's page list, and the freed slot goes to "
                    "whichever request allocates next. The connector is only "
                    "told about pages appended since the last report, so it "
                    "would keep addressing a slot another request now owns. "
                    "Disable speculative decoding, use a capacity-only "
                    "connector, or declare kv_connector_config.context_only "
                    "on a disaggregated context server.")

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

            if isinstance(self.kv_cache_manager, BaseMambaCacheManager):
                raise NotImplementedError(
                    "KV Cache Connector is not supported with Mamba / hybrid "
                    "linear-attention models. Mamba layers carry SSM state "
                    "rather than per-token KV blocks, so the connector's "
                    "per-layer load/save hooks have nothing meaningful to "
                    "transfer for those layers.")

            self.kv_connector_manager.configure_prefix_reservations(
                is_kv_cache_manager_v2
                and (scheduler_config is None
                     or scheduler_config.enable_prefix_aware_scheduling))

            if is_kv_cache_manager_v2:
                # A registered region is only a valid address while its page is
                # pinned to GPU. V2 migrates pages between cache tiers, and it
                # provisions a host tier by default, so reject any non-GPU tier
                # until the connector participates in migration. Read the
                # resolved tier list rather than KvCacheConfig.host_cache_size,
                # whose default of None is falsy but still yields a host tier.
                # A capacity-only connector has nothing for either rejection
                # to protect.
                if not capacity_only:
                    self._reject_non_gpu_cache_tiers(self.kv_cache_manager)
                    self._reject_connector_prefix_without_block_reuse(
                        self.kv_cache_manager,
                        getattr(self.model_engine, "attn_runtime_features",
                                None), self._model_is_mla())
                layout = build_kv_cache_layout_v2(self.kv_cache_manager)
                self.kv_connector_manager.reject_flat_only_scheduler(
                    len(layout.groups))
                window = (layout.groups[0].window_size
                          if len(layout.groups) == 1 else None)
                self.kv_connector_manager.warn_flat_scheduler_under_swa(window)
                self.kv_connector_manager.worker.register_kv_cache_layout(
                    layout)
                if os.environ.get("TRTLLM_KV_POOL_VICTIM", "").strip() == "1":
                    # Victim pages: the context pool's lender registers its
                    # readers' source now, before serving (kv_pool/victim_lender).
                    from .kv_pool.ctx_side import start_victim_lender
                    start_victim_lender(self.kv_cache_manager)
                if os.environ.get("TRTLLM_KV_POOL_CTX_COPY", "").strip() == "1":
                    # The readable ctx copy's source (the
                    # lender's when it lends), registered before serving.
                    from .kv_pool.ctx_side import start_ctx_copy
                    start_ctx_copy(self.kv_cache_manager)
                from .connectors.l1_peer import l1_peer_enabled
                if l1_peer_enabled():
                    # TRTLLM_KV_L1_PEER: export this rank's KV pools to the
                    # other ranks of the worker and map theirs (collective).
                    # TRTLLM_KV_L1_GLOBAL: also serve and load cross-worker
                    # prefixes named by the frontend's hints (one more
                    # collective: the side-channel endpoints).
                    from .connectors.l1_peer.global_settings import \
                        l1_global_enabled
                    if l1_global_enabled():
                        from .connectors.l1_peer.global_service import \
                            maybe_create_l1_global_service as \
                            maybe_create_l1_peer_service
                    else:
                        from .connectors.l1_peer.service import \
                            maybe_create_l1_peer_service
                    self._l1_peer = maybe_create_l1_peer_service(
                        kv_cache_manager=self.kv_cache_manager,
                        layout=layout,
                        connector_manager=self.kv_connector_manager,
                        adp_router=self.adp_router,
                        enable_attention_dp=self.enable_attention_dp,
                        world_size=self.dist.world_size,
                        mpi_disabled=self._disable_mpi,
                        rank=self.dist.tp_rank)
            else:
                kv_tensor = self.kv_cache_manager.get_unique_primary_pool()
                self.kv_connector_manager.worker.register_kv_caches(kv_tensor)

            # For each of our layers, we need to register the pre/post hooks.
            # These are used for methods like `wait_for_layer_load` and `save_kv_layer`.
            # A capacity-only connector has no per-layer work, so it is spared
            # a hook on every layer of every forward pass.
            if not capacity_only:
                for _name, module in self.model_engine.model.named_modules():
                    if isinstance(module, DecoderLayer):
                        module.register_forward_pre_hook(
                            self.kv_connector_manager.layer_pre_hook)
                        module.register_forward_hook(
                            self.kv_connector_manager.layer_post_hook)

            self.kv_connector_manager.wait_for_initialization()
            self._offer_connector_page_ready_source()

    def _offer_connector_page_ready_source(self) -> None:
        """Offer a connector worker that takes it (``set_page_ready_source``) the requests' page-storage snapshots.

        With TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES=1 the Mooncake store worker makes an asynchronous load wait only
        for the previous users of the pages it writes (each page's ready event in KVCacheManagerV2) instead of the
        executor's stream; the knob is the worker's, and it falls back to the stream event for any load this source
        cannot cover. None is offered for another KV cache manager, or with SWA scratch reuse (scratch slots have no
        page events): the worker then refuses the switch at start. Decision-neutral otherwise: the source only reads
        snapshots, on the executor thread.
        """
        worker = getattr(self.kv_connector_manager, "worker", None)
        set_source = getattr(worker, "set_page_ready_source", None)
        if set_source is None:
            return
        manager = self.kv_cache_manager
        kv_caches = getattr(manager, "kv_cache_map", None)
        if not isinstance(kv_caches, dict) or getattr(
                manager, "enable_swa_scratch_reuse", False):
            set_source(
                None)  # none to offer: the worker refuses the switch at start
            return

        def source(request_id, layer_group_ids):
            kv_cache = kv_caches.get(request_id)
            if kv_cache is None:
                return None
            return {
                group: kv_cache.get_page_storage_snapshot(group)
                for group in layer_group_ids
            }

        set_source(source)

    def _model_is_mla(self) -> bool:
        """Whether the served model uses MLA (its pretrained config, as the attention metadata reads it)."""
        from .config_utils import is_mla
        model_config = getattr(getattr(self.model_engine, "model", None),
                               "model_config", None)
        return bool(is_mla(getattr(model_config, "pretrained_config", None)))

    @staticmethod
    def _reject_connector_prefix_without_block_reuse(
            kv_cache_manager,
            attn_runtime_features=None,
            mla: bool = False,
            environ=os.environ) -> None:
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

        CTX_NO_REUSE_ENV=1 allows it where the served prefix is read from its pages: chunked prefill on (the context
        attention's paged path, `attn_runtime_features`) and not MLA (`mla`); refused as above otherwise.
        """
        if getattr(kv_cache_manager, "enable_block_reuse", True):
            return
        raw = (environ.get(CTX_NO_REUSE_ENV, "0") or "0").strip()
        if raw not in ("0", "1"):
            raise ValueError(f"{CTX_NO_REUSE_ENV} must be 0 or 1, got {raw!r}")
        if raw == "1":
            why = _ctx_no_reuse_refusal(attn_runtime_features, mla)
            if why is None:
                logger.info(
                    f"{CTX_NO_REUSE_ENV}=1: KV cache block reuse is off with a KV connector -- nothing is "
                    "matched or committed locally, and the context attention reads every connector-served "
                    "prefix from its pages (chunked prefill)")
                return
            raise NotImplementedError(
                "KV Cache Connector is not supported with KV cache block reuse disabled here: "
                f"{CTX_NO_REUSE_ENV}=1 allows it only when the context attention reads the served prefix from its "
                f"pages, and {why}.")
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
                "KvCacheConfig.disk_cache_size=0 to run GPU-only. (With "
                "kv_cache_compression_config, e.g. cold-page NVFP4, pages "
                "would also change format on the way to that tier; the "
                "connector stores only the device FP8 byte image, so the "
                "codec is inert when the GPU is the only tier.)")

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
            if not self.force_terminate_ctx_for_partial_reuse:
                self._terminate_request(request)

    def _flush_pending_transfer_responses(self):
        """Enqueue responses buffered by rank-divergent executor paths.

        Must be called at a point where ALL DP ranks execute in lockstep so
        that the tp_gather inside _enqueue_responses does not deadlock.
        """
        responses = self._pending_transfer_responses
        self._pending_transfer_responses = []
        requests_to_terminate = self._pending_response_terminations
        self._pending_response_terminations = []
        if responses or self.enable_attention_dp:
            # Even when this rank has no responses we must participate in the
            # collective when ADP is enabled so that the other rank's gather
            # can complete.
            self._enqueue_responses(responses)
        for request in requests_to_terminate:
            self._terminate_request(request)

    def _init_one_response_gather(self) -> None:
        """Decide TLLM_ADP_CTX_ONE_RESPONSE_GATHER once the KV cache transceiver is known (constructor). Every rank of
        the instance sees the same configuration, so all decide alike (no collective)."""
        if os.environ.get(ONE_RESPONSE_GATHER_ENV, "0") != "1":
            return
        refusal = one_response_gather_refusal(self.enable_attention_dp,
                                              self.disable_overlap_scheduler,
                                              self.kv_cache_transceiver)
        if refusal is not None:
            logger.error(
                f"{ONE_RESPONSE_GATHER_ENV}=1 ignored: {refusal}; every response gather of the overlap loop "
                "stays as it is")
            return
        self._one_response_gather = True
        logger.info(
            f"ctx response gathers per iteration: 1 ({ONE_RESPONSE_GATHER_ENV}=1, {DEPLOYMENT_ROLE_ENV}=ctx): the "
            "overlap loop holds its first-token responses and skips its pending-transfer flush; both go out with the "
            "iteration's response gather, and the flush's terminations run after it"
        )

    def _flush_pending_transfer_responses_in_loop(self):
        """The overlap loop's pending-transfer flush after the forward. Under TLLM_ADP_CTX_ONE_RESPONSE_GATHER it issues
        no gather on any rank: the buffered responses go out with the iteration's response gather (the next
        `_enqueue_responses` on every rank: `_handle_responses`' or its pairing call), which then terminates the
        buffered requests, as this flush would have."""
        if not getattr(self, "_one_response_gather", False):
            self._flush_pending_transfer_responses()
            return
        self._one_gather_stats["iterations"] += 1
        if self._pending_transfer_responses and self._one_gather_skipped_t is None:
            self._one_gather_skipped_t = time.monotonic()

    def _call_holding_responses(self, fn, *args):
        """Run one of the overlap loop's response steps. Under TLLM_ADP_CTX_ONE_RESPONSE_GATHER the responses it enqueues
        are held for the iteration's response gather instead of gathered here (no collective, on every rank alike)."""
        if not getattr(self, "_one_response_gather", False):
            return fn(*args)
        self._defer_response_gather = True
        try:
            return fn(*args)
        finally:
            self._defer_response_gather = False

    def _merge_held_responses(self, responses: List[Tuple[int, LlmResponse]]):
        """TLLM_ADP_CTX_ONE_RESPONSE_GATHER: this gather's payload = the held first-token responses, the buffered
        transfer responses, then the caller's (the order the three separate gathers delivered them in), and the requests
        to terminate once it has published them. Counted for the 60-s line."""
        held, self._response_hold = self._response_hold, []
        pending, self._pending_transfer_responses = self._pending_transfer_responses, []
        terminations, self._pending_response_terminations = self._pending_response_terminations, []
        st = self._one_gather_stats
        st["gathers"] += 1
        st["merged_transfer"] += len(pending)
        st["terminated_after"] += len(terminations)
        if self._one_gather_skipped_t is not None:
            delay_ms = 1000.0 * (time.monotonic() - self._one_gather_skipped_t)
            st["delay_ms"] += delay_ms
            st["delayed_gathers"] += 1
            st["delay_max_ms"] = max(st["delay_max_ms"], delay_ms)
            self._one_gather_skipped_t = None
        return held + pending + responses, terminations

    def _report_one_gather(self) -> None:
        """One INFO line per ONE_RESPONSE_GATHER_REPORT_S on rank 0 (TLLM_ADP_CTX_ONE_RESPONSE_GATHER). Decision-neutral."""
        now = time.monotonic()
        if now - self._one_gather_report_t < ONE_RESPONSE_GATHER_REPORT_S:
            return
        st = self._one_gather_stats
        if self.dist.rank == 0:
            it, n = st["iterations"], st["delayed_gathers"]
            logger.info(
                f"ctx response gathers per iteration: {st['gathers'] / max(1, it):.2f} over "
                f"{now - self._one_gather_report_t:.0f} s ({ONE_RESPONSE_GATHER_ENV}): loop iterations {it}, response "
                f"gathers {st['gathers']}, first-token responses held {st['held_first_token']}, transfer responses "
                f"merged {st['merged_transfer']} in {n} gathers (added delay mean {st['delay_ms'] / max(1, n):.1f} ms, "
                f"max {st['delay_max_ms']:.1f} ms), terminations after the gather {st['terminated_after']}"
            )
        st.clear()
        self._one_gather_report_t = now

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

    def _arm_native_watchdog(self) -> None:
        """Re-arm the native-stack watchdog for this iteration (NATIVE_WATCHDOG_ENV; no-op when off).

        faulthandler.dump_traceback_later runs on a C-level thread, so it still
        prints when every Python thread is stuck: each re-arm cancels the last.
        """
        dump = getattr(self, "_hang_dump", None)
        if dump is not None and dump.native:
            # TLLM_HANG_DUMP_S's GIL-free watchdog owns faulthandler's one timer (NATIVE_WATCHDOG_ENV is superseded).
            dump.tick()
            return
        seconds = getattr(self, "_native_watchdog_s", 0.0)
        if seconds <= 0:
            return
        import faulthandler
        if not self._native_watchdog_armed:
            self._native_watchdog_armed = True
            faulthandler.enable(all_threads=True)
            logger.info(
                f"executor native watchdog on: every thread's stack is printed "
                f"to stderr after {seconds:g} s without an iteration "
                f"({NATIVE_WATCHDOG_ENV}; first use, rank {self.dist.rank})")
        faulthandler.dump_traceback_later(seconds, repeat=False, exit=False)

    def _hang_dump_status(self) -> str:
        """TLLM_HANG_DUMP_S: the executor's side of a hang dump (its helper thread; the stream query may block)."""
        queued = getattr(
            getattr(getattr(self, "executor_request_queue", None),
                    "request_queue", None), "qsize", None)
        queued = f", request queue {queued()}" if queued is not None and self.dist.rank == 0 else ""
        stream = self.execution_stream
        return (
            f"iter {self.iter_counter}, active requests {len(self.active_requests)}{queued}, execution stream "
            f"{stream.cuda_stream:#x} idle {stream.query()}")

    def _disarm_native_watchdog(self) -> None:
        dump = getattr(self, "_hang_dump", None)
        if dump is not None and dump.native:
            dump.stop_native()
            return
        if getattr(self, "_native_watchdog_armed", False):
            import faulthandler
            faulthandler.cancel_dump_traceback_later()

    def _event_loop_wrapper(self) -> None:
        crashed = False
        self._event_loop_completed = False
        if os.environ.get(EXECUTOR_PIN_ENV, "0") == "1":
            # Opt-in (default off): dedicated cores for this thread; see executor_affinity.
            maybe_pin_executor_thread(
                getattr(getattr(self, "dist", None), "rank", -1),
                getattr(self, "device_id", None))
        try:
            # Skip line profiler during warmup/memory estimation phase to avoid
            # saving incomplete results that would be overwritten anyway
            enable_profiler = bool(os.environ.get(
                "TLLM_LINE_PROFILER_PATH")) and not self.is_warmup
            with host_profiler_context(enable=enable_profiler), \
                 customized_gc_thresholds(self.garbage_collection_gen0_threshold):
                # Worker ready (warm-up done): the idle GPU keepalive starts on every role (TRTLLM_GPU_KEEPALIVE=1;
                # gpu_keepalive.py). Rank-local, no collective.
                keepalive = getattr(self, "_gpu_keepalive", None)
                if keepalive is not None and not self.is_warmup and _serving_jit.warmup_enabled(
                ):
                    keepalive.warm(
                    )  # TLLM_MUSESPARK_ROUTER_WARMUP: its spin kernel loaded before serving
                if keepalive is not None and not self.is_warmup:
                    keepalive.start_idle(os.environ.get(DEPLOYMENT_ROLE_ENV,
                                                        ""))
                # TLLM_SERVING_JIT_DETECT=1 (serving_jit.py, default off): from here on every Triton specialization
                # first used in this process is logged and counted (run criterion: 0).
                if not self.is_warmup and _serving_jit.enabled():
                    _serving_jit.arm_from_env(self.global_rank)
                try:
                    self.event_loop()
                finally:
                    self._disarm_native_watchdog()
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
            # Armed BEFORE cleanup: cleanup can block without bound on a
            # send handle wedged by the crash, and a kill placed only after
            # it would never fire.
            watchdog = start_rank_crash_kill_watchdog(
                self.dist.world_size,
                error_delivered=self._event_loop_error_delivered,
            ) if crashed else None
            try:
                self._executor_loop_cleanup()
            finally:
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
        ended = getattr(self, "_is_warmup", False) and not value
        self._is_warmup = value
        if ended and getattr(self, "_gc_aligned", None) is None:
            # TLLM_EXECUTOR_GC_ALIGNED=1 (gc_aligned.py): freeze, disable, collect in the GPU-wait gap by iteration
            from .gc_aligned import GcAligned
            self._gc_aligned = GcAligned.from_env()
            if self._gc_aligned is not None:
                self._gc_aligned.start()
                self._gc_frozen = True  # (the aligned GC froze already: GC_FREEZE's own freeze is not run)
                gca = self._gc_aligned
                logger.info(
                    "TLLM_EXECUTOR_GC_ALIGNED=1: warmup over -- frozen, automatic GC off; collections "
                    f"in the GPU-wait gap by iteration ({gca.gen1_every} / {gca.gen2_every})"
                )
        if ended and not getattr(self, "_gc_frozen", False):
            frozen = _freeze_gc_after_warmup()
            if frozen is not None:
                self._gc_frozen = True
                logger.info(
                    f"{GC_FREEZE_ENV}=1: warmup over -- objects alive now frozen out of collection "
                    f"(gc.freeze), thresholds now {frozen}")
        # Set warmup flag in model engine to trigger torch compile and avoid moe load balancer statistics update
        self.model_engine.is_warmup = value
        if self.draft_model_engine is not None:
            self.draft_model_engine.is_warmup = value
        # DFlash disaggregated drafter state (TRTLLM_DFLASH_DISAGG_STATE=1): no staging captures for
        # warmup / estimation dummies, and boot captures released when warmup ends (no-op otherwise).
        from ..speculative.dflash import set_disagg_state_warmup
        set_disagg_state_warmup(value)

    def start_worker(self):
        with self.worker_lock:
            if not self.worker_started:
                self._always_step_idle_run = (getattr(self, "_always_step",
                                                      False) and self.is_warmup)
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

    def _record_sleep_wakeup_abort(self, control_id: str,
                                   error_msg: str) -> None:
        """Remember an early ABORT until the matching control request fires."""
        if not hasattr(self, "_sleep_wakeup_pending_abort_lock"):
            self._sleep_wakeup_pending_abort_lock = threading.Lock()
        if not hasattr(self, "_sleep_wakeup_pending_aborts"):
            self._sleep_wakeup_pending_aborts = {}
        with self._sleep_wakeup_pending_abort_lock:
            self._sleep_wakeup_pending_aborts[control_id] = error_msg

    def _pop_sleep_wakeup_abort(self,
                                control_id: Optional[str]) -> Optional[str]:
        """Pop a pending ABORT for a control request, if one arrived early."""
        if control_id is None:
            return None
        if not hasattr(self, "_sleep_wakeup_pending_abort_lock"):
            self._sleep_wakeup_pending_abort_lock = threading.Lock()
        if not hasattr(self, "_sleep_wakeup_pending_aborts"):
            self._sleep_wakeup_pending_aborts = {}
        with self._sleep_wakeup_pending_abort_lock:
            return self._sleep_wakeup_pending_aborts.pop(control_id, None)

    def enqueue_requests(
            self,
            requests: List[ExecutorRequest],
            result_wait_queue: "Optional[ActorHandle]" = None) -> List[int]:
        """
        Enqueue new requests
        """
        if getattr(self, "_kv_hooks", None) is not None:
            self._kv_hooks.on_enqueue(requests)
        req_ids = self.executor_request_queue.enqueue_requests(requests)
        if result_wait_queue is not None:
            with self.response_cv:
                for req_id in req_ids:
                    self.result_wait_queues[req_id] = result_wait_queue
        return req_ids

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
        self.executor_request_queue.enqueue_cancel_request(id)

    def shutdown(self) -> None:
        """
        Signals the server to shutdown.
        """
        self.executor_request_queue.enqueue_shutdown_request()
        self.shutdown_event.wait()
        if (self.enable_attention_dp and self.kv_connector_manager is not None
                and self.kv_connector_manager.get_pending_transfer_requests()):
            self._kv_connector_failed = True
        if self._kv_connector_failed:
            _failed_kv_connector_executors[id(self)] = self
            logger.error("KV connector failed; retaining DMA resources until "
                         "process exit. Process restart is required.")
        # Tear down any profile window an HTTP caller left open (i.e.
        # /start_profile without a matching /stop_profile).  Runs before the
        # hang-detector early return below so the leaked window is closed on
        # every shutdown path.  A no-op when the executor loop already
        # unwound its own profiling state.
        self._profile_manager.cleanup()
        if self.hang_detector.detected():
            # Early return here to avoid waiting for hanging threads.
            # Since `on_detected` has sent the error message as response,
            # this worker will be asked to shutdown immediately.
            # Since the whole process will shutdown after this `shutdown` call,
            # All threads and memory pools will be freed properly.
            logger.error("Hang detected, shutting down immediately.")
            # Stop the relay thread from probing while the hang detector
            # aborts MPI. A probe already in flight is not interrupted.
            self._pp_mpi_progress_stop.set()
            return
        self.worker_thread.join()
        if getattr(self, "_gen_relay", None) is not None:
            self._gen_relay.close()
        if getattr(self, "_kv_pool_gen", None) is not None:
            self._kv_pool_gen.close()
        if getattr(self, "_kv_hooks", None) is not None:
            from . import kv_hooks
            kv_hooks.shutdown()
            self._kv_hooks = None
        if self.kv_connector_manager is not None and not self._kv_connector_failed:
            self.kv_connector_manager.shutdown()
        if self.store_host_donor is not None:
            # The worker loop has exited; nothing in this process uses the
            # lent memory, so its registrations can be retired now.
            from .store_host_donor import close_active_donor
            close_active_donor()
            self.store_host_donor = None
        if self.dist.pp_size > 1:
            # The worker thread has exited, so no PP traffic needs progress.
            self._pp_mpi_progress_stop.set()
            self.executed_batch_queue.put(None)
            self.broadcast_sample_state_handler.join()
            # The relay thread exits through the sentinel without another
            # pump tick, so acknowledge the quiesce here; otherwise the exit
            # hook would wait out its full timeout.
            self._pp_mpi_progress_quiesced.set()
        # Signal non-rank-0 sleep/wakeup listener threads to exit.  This runs
        # after the worker thread has joined, which guarantees that the non-rank-0
        # executor loops have already processed the shutdown broadcast and are
        # no longer driving NCCL, so the send cannot deadlock.
        self._shutdown_sleep_wakeup_listeners()
        encoder_launch_executor = getattr(self, "encoder_launch_executor", None)
        if encoder_launch_executor is not None:
            encoder_launch_executor.shutdown(wait=True)
            self.encoder_launch_executor = None

        # Stop the sampler's async worker, if it was used
        if (isinstance(self.sampler, AsyncWorkerMixin)
                and self.sampler.async_worker_enabled()):
            self.sampler.async_worker_stop()

        self.worker_started = False
        if self._kv_connector_failed:
            # Thread/listener cleanup above is safe. Graph destruction, device
            # synchronization and allocator teardown can touch DMA-owned memory
            # or hang on a failed device, so retain the whole execution state.
            return
        # Release CUDA graphs before resource managers free their GPU memory.
        # Resource managers (e.g. SuffixAutomatonManager) allocate GPU workspace
        # that is referenced by raw pointers inside captured CUDA graphs.  If
        # the workspace is freed first (and returned to the driver via
        # empty_cache), the subsequent CUDA graph teardown can trigger a
        # device-wide cudaErrorIllegalAddress when the driver touches metadata
        # for the now-freed memory regions.
        for engine in (self.model_engine, self.draft_model_engine):
            if engine is not None and hasattr(engine, '_release_cuda_graphs'):
                engine._release_cuda_graphs()
        # Ensure graph destruction has fully completed on device before
        # resource managers start freeing GPU-backed workspaces.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for manager in self.resource_manager.resource_managers.values():
            if manager:
                manager.shutdown()
        # Note: do NOT call engine.cleanup() here. PyExecutor.shutdown() is
        # also invoked mid-init by configure_kv_cache_capacity() in
        # tensorrt_llm/_torch/pyexecutor/_util.py — the warmup pass calls
        # shutdown() and then immediately reads model_engine.model.model_config
        # to compute kv_cache_max_memory. cleanup() would set
        # model_engine.model = None, breaking that read with
        # `'NoneType' object has no attribute 'model_config'`.
        # The engine's __del__ still calls cleanup() at terminal teardown
        # (when the executor's reference is dropped), which is sufficient for
        # the GMS daemon registry eviction the cleanup hook was added for.
        del self.model_engine
        if self.draft_model_engine is not None:
            del self.draft_model_engine
        if self.virtual_memory_pools is not None:
            keys = list(self.virtual_memory_pools.keys())
            for key in keys:
                del self.virtual_memory_pools[key]
        if self.dwdp_manager is not None:
            self.dwdp_manager.__exit__(None, None, None)
            self.dwdp_manager = None

    def can_enqueue_requests(self) -> bool:
        """
        Indicates if the current process is allowed to enqueue requests
        """
        return self.executor_request_queue.can_enqueue_request()

    def begin_sleep_transition(self, tags: list[ExecutorMemoryType]) -> None:
        self.executor_request_queue.begin_sleep_transition(tag.value
                                                           for tag in tags)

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
        self.executor_request_queue.fail_sleep_wakeup_transition()

    def get_request_admission_state(self) -> RequestAdmissionState:
        return self.executor_request_queue.get_admission_state()

    def can_shutdown(self) -> bool:
        return self.executor_request_queue.can_enqueue_control_request()

    def get_latest_iteration_stats(self):
        """
        Returns the per-iterations statistics computed since last call to this method.
        Contains at most iter_stats_max_iterations iterations.
        """
        if self.enable_iter_perf_stats == False:
            return []

        latest_stats = (IterationStats(), None)
        with self.stats_lock:
            latest_stats = self.stats
            self.stats = []
        return latest_stats

    def get_kv_cache_capacity(self) -> dict:
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if kv_cache_manager is None:
            return {}

        kv_stats = kv_cache_manager.get_kv_cache_stats()
        max_num_blocks = getattr(kv_stats, "max_num_blocks", 0)
        tokens_per_block = getattr(kv_stats, "tokens_per_block", 0)

        if not max_num_blocks:
            max_num_blocks = getattr(kv_cache_manager, "blocks_in_primary_pool",
                                     0)
        if not max_num_blocks:
            max_num_blocks = kv_cache_manager.get_max_resource_count()
        if not tokens_per_block:
            tokens_per_block = getattr(kv_cache_manager, "tokens_per_block", 0)

        if not max_num_blocks or not tokens_per_block:
            return {}

        max_num_blocks = int(max_num_blocks)
        tokens_per_block = int(tokens_per_block)
        return {
            "maxNumBlocks": max_num_blocks,
            "tokensPerBlock": tokens_per_block,
            "maxNumTokens": max_num_blocks * tokens_per_block,
        }

    def get_latest_kv_cache_events(self):
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if not kv_cache_manager or not self.enable_kv_cache_events:
            return []

        events = kv_cache_manager.get_latest_events(0)
        return events

    def wait_shutdown(self):
        self.shutdown_event.wait()

    def enqueue_request(
            self,
            request: ExecutorRequest,
            result_wait_queue: "Optional[ActorHandle]" = None) -> int:
        """
        Enqueue a new request.
        """
        if getattr(self, "_kv_hooks", None) is not None:
            self._kv_hooks.on_enqueue([request])
        req_id = self.executor_request_queue.enqueue_request(request)
        if result_wait_queue is not None:
            with self.response_cv:
                self.result_wait_queues[req_id] = result_wait_queue
        return req_id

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
            len(self.waiting_queue) == 0 and not self._has_pending_connector_transfers()

    def _stop_processing_together(self) -> bool:
        """should_stop_processing, decided by the attention-DP ranks together once shutdown is requested.

        should_stop_processing looks at this rank's own requests and transfers only. Under attention DP a rank that
        is done must not leave the loop while a peer still has work (a context request still in transfer, say): the
        leaving rank's last _flush_pending_transfer_responses enters a tp_gather that pairs with the peer's next
        per-iteration collective (handle_errors_synced's vote, the rank-state gather), and the gathered payload is
        garbage -- a GB300 ctx smoke test crashed in _publish_responses on ints and hard-killed every rank. So
        once is_shutdown (the shutdown request is broadcast: every rank sees it in the same iteration) the ranks
        agree with one tp_allgather a check, and a rank that is done goes on as an idle ADP rank until all are.
        While serving (is_shutdown False) no collective is added.
        """
        if not self.is_shutdown:
            return False
        local = bool(self.should_stop_processing)
        if not (self.enable_attention_dp and self.dist.world_size != 1):
            return local
        return all(bool(x) for x in self.dist.tp_allgather(local))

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
                      activities: Optional[List[str]] = None) -> None:
        """Start iteration-scoped profiling.

        Mirrors the functionality of the ``TLLM_PROFILE_START_STOP`` /
        ``TLLM_TORCH_PROFILE_TRACE`` environment variables but is
        triggerable at runtime (e.g. via ``trtllm-serve``'s
        ``/start_profile`` HTTP endpoint).

        Args:
            output_dir: Directory where chrome traces are written. If
                ``None``, falls back to the ``TLLM_TORCH_PROFILER_DIR``
                environment variable and finally to ``/tmp``.
            num_steps: Number of iterations to profile. If ``None``,
                profiling runs until ``stop_profile`` is called.
            start_step: Additional iterations to skip before profiling
                starts (relative to the current iteration counter).
            activities: Subset of ``["CPU", "GPU", "CUDA_PROFILER"]``.

        See ``PyExecutorProfileManager.start_profile`` for the full
        state-machine contract.
        """
        return self._profile_manager.start_profile(
            output_dir=output_dir,
            num_steps=num_steps,
            start_step=start_step,
            activities=activities,
        )

    def stop_profile(self) -> None:
        """Schedule the in-progress runtime profiling to stop on the
        next executor iteration.

        See ``PyExecutorProfileManager.stop_profile`` for details.
        """
        return self._profile_manager.stop_profile()

    def _apply_profile_start_config(self, config: Dict) -> None:
        """Apply a broadcasted profile-start config on this rank.

        Forwards to ``PyExecutorProfileManager.apply_start_config``.
        Kept on ``PyExecutor`` so ``_handle_special_queue_items`` and
        unit tests that patch this name continue to work unchanged.
        """
        return self._profile_manager.apply_start_config(config)

    def _apply_profile_stop_config(self) -> bool:
        """Apply a broadcasted profile-stop on this rank.

        Forwards to ``PyExecutorProfileManager.apply_stop_config``.

        Returns:
            ``True`` when a pending start was cancelled before it
            fired, ``False`` when a stop iteration was scheduled.
        """
        return self._profile_manager.apply_stop_config()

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
        # Either via spec_resource_manager (two-model mode) or spec_config (one-model mode)
        spec_resource_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        has_spec_config = self.model_engine.spec_config is not None

        if spec_resource_manager is not None or has_spec_config:
            stats.specdec_stats = SpecDecodingStats()
            # Reset draft latency at the start of each iteration to prevent stale values
            # from previous iterations when speculation is disabled
            if self.drafter is not None and hasattr(self.drafter,
                                                    'last_draft_latency_ms'):
                self.drafter.last_draft_latency_ms = 0.0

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
            num_ctx_tokens += chunk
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
        scheduled_batch_stats: Optional[ScheduledBatchStats] = None
    ) -> IterationStats:
        stats.iter_latency_ms = iter_latency_ms
        scheduled_batch_stats = (scheduled_batch_stats or ScheduledBatchStats())

        stats.num_queued_requests = self.executor_request_queue.get_request_queue_size(
        )
        stats.num_completed_requests = num_completed_requests
        stats.max_num_active_requests = self.max_num_active_requests

        end, total_gpu_memory = _iter_stats_mem_get_info()
        stats.gpu_mem_usage = total_gpu_memory - end
        stats.cpu_mem_usage = 0
        stats.pinned_mem_usage = 0

        # NOTE: stats.iter was stamped at construction time in
        # _get_init_iter_stats. Do NOT re-stamp here from self.iter_counter
        # — under the overlap and PP schedulers this method runs in a later
        # loop than the one that built the batch, so the live counter would
        # mislabel the record.

        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if kv_cache_manager is not None:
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
            stats.kv_cache_stats = kv_stats_to_save

            # Collect per-iteration stats (with deltas) at configured interval.
            # Between calls, C++ deltas accumulate so the reported values cover multiple iterations.
            # Key the interval on the record's construction iteration, not
            # the live counter: under the overlap and PP schedulers this runs
            # in a later loop, and with iter_perf_stats_interval > 1 only
            # sampled construction iterations reach this point, so a check on
            # the live counter could never match.
            # Guard: only fetch once per record iteration.
            if (stats.iter % self._kv_iter_stats_interval == 0
                    and self._last_kv_iter_stats_fetch_iter != stats.iter):
                self._latest_kv_iter_stats = kv_cache_manager.get_iteration_stats(
                )
                self._last_kv_iter_stats_fetch_iter = stats.iter
            else:
                self._latest_kv_iter_stats = None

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

            # Get draft latency from drafter if available (only for two-model mode)
            # Only use draft latency if there were actually draft tokens in this iteration
            draft_latency_ms = 0.0
            if total_draft_tokens > 0 and self.drafter is not None and hasattr(
                    self.drafter, 'last_draft_latency_ms'):
                draft_latency_ms = getattr(self.drafter,
                                           'last_draft_latency_ms', 0.0)

            stats.specdec_stats.iter_latency_ms = draft_latency_ms

            # Calculate draft overhead
            stats.specdec_stats.draft_overhead = 0.0 if iter_latency_ms <= 0.0 else float(
                draft_latency_ms) / float(iter_latency_ms)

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

        # Normal requests waiting in the executor_request_queue that have
        # never been scheduled. Excludes non-normal control items
        # (shutdown/cancel) and items with a missing payload. Each queued
        # item is a RequestQueueItem wrapping an ExecutorRequest
        # (tle::Request). Requests are routed by request_type:
        #   - CONTEXT_AND_GENERATION (default) and CONTEXT_ONLY
        #     (disagg-prefill side) -> queued-context counters.
        #   - GENERATION_ONLY (disagg-decode side, awaiting KV transfer
        #     before they can start decoding) -> queued-gen counters.
        # On a non-disagg engine all items land in the context counters;
        # on a disagg-decode engine all items land in the gen counters.
        num_queued_context_requests = 0
        num_queued_ctx_tokens = 0
        num_queued_gen_requests = 0
        num_queued_gen_kv_tokens = 0
        for item in list(self.executor_request_queue.get_request_queue().queue):
            if not item.is_normal_request:
                continue
            if item.request is None:
                continue
            try:
                token_count = len(item.request.input_token_ids)
            except (AttributeError, TypeError) as e:
                # Unusual request shape with no usable token payload;
                # exclude from all queued counters so downstream consumers
                # see consistent per-request averages. Not expected on the
                # current API (ExecutorRequest construction requires a
                # non-empty input_token_ids), logged so future API drift
                # surfaces instead of being silently dropped.
                logger.warning(f"Excluding queued item {item.id} from queued "
                               f"counters: input_token_ids not readable "
                               f"({type(e).__name__})")
                continue
            if item.request.request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY:
                num_queued_gen_requests += 1
                num_queued_gen_kv_tokens += token_count
            else:
                num_queued_context_requests += 1
                num_queued_ctx_tokens += token_count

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

        return stats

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
        new_tokens_lens_list = (new_tokens_lens.tolist() if hasattr(
            new_tokens_lens, 'tolist') else list(new_tokens_lens))
        total_draft_tokens = 0
        total_accepted_tokens = 0
        for request in scheduled_batch.generation_requests:
            draft_len = request.num_draft_tokens
            if draft_len <= 0 or request.is_dummy:
                continue
            total_draft_tokens += draft_len
            total_accepted_tokens += request.py_num_accepted_draft_tokens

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
                           kv_iter_stats: Optional[Dict[int, object]] = None,
                           attention_dp_rank: Optional[int] = None,
                           host_step_time_ms: Optional[float] = None,
                           prev_device_step_time_ms: Optional[float] = None,
                           gpu_forward_time_ms: Optional[float] = None):
        """Append one iteration's finalized stats to the export buffer.

        The normal Attention-DP path fans out rank-local rows before calling
        this method; those calls pass ``attention_dp_rank`` and must not enter
        the collective all-rank gather below.

        Args:
            stats: Iteration-level stats.
            req_stats: Optional per-request stats.
            kv_iter_stats: Optional KV iteration stats captured with ``stats``.
            attention_dp_rank: Optional ADP rank for fanned-out rank-local rows.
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
        # Non-ADP appends immediately, so the latest KV stats belong to this
        # IterationStats. ADP appends later and passes the saved iter-matched
        # KV stats explicitly.
        if not self.enable_attention_dp:
            kv_iter_stats = self._latest_kv_iter_stats
            # Same reasoning for the per-loop timings: non-ADP captures them
            # at append time. ADP passes the values that were saved with the
            # IterationStats at queue time.
            if host_step_time_ms is None:
                host_step_time_ms = self._latest_host_step_time_ms
            if prev_device_step_time_ms is None:
                prev_device_step_time_ms = self._latest_prev_device_step_time_ms

        # Per-record indicator so consumers can interpret iterLatencyMS
        # without inspecting server config. iterLatencyMS spans ~2 loops
        # under "overlap" and a clean single loop under "non_overlap"; the
        # always-clean alternative is hostStepTimeMS.
        # PP (pp_size > 1) is structurally overlap-style regardless of
        # disable_overlap_scheduler: _executor_loop_pp queues a BatchStatePP
        # in iter N and _process_previous_batch_pp consumes it in a later
        # loop, so iterLatencyMS spans ~2 loops there too.
        is_overlap_like = (not self.disable_overlap_scheduler
                           or self.dist.pp_size > 1)
        scheduler_mode = "overlap" if is_overlap_like else "non_overlap"

        tp_size = getattr(self.dist, "tp_size", 1)
        gather_all_ranks = os.environ.get("TLLM_METRICS_ALL_RANKS", "0") == "1"
        if (gather_all_ranks and self.enable_iter_perf_stats and tp_size > 1
                and self.enable_attention_dp and attention_dp_rank is None):
            import json as _json
            local_dict = _json.loads(stats.to_json_str())
            if req_stats:
                local_dict["requestStats"] = [
                    _json.loads(r.to_json_str()) for r in req_stats
                ]
            append_kv_cache_iteration_stats(local_dict, kv_iter_stats)
            if host_step_time_ms is not None:
                local_dict["hostStepTimeMS"] = host_step_time_ms
            if prev_device_step_time_ms is not None:
                local_dict["prevDeviceStepTimeMS"] = prev_device_step_time_ms
            if gpu_forward_time_ms is not None:
                local_dict["gpuForwardTimeMS"] = gpu_forward_time_ms
            local_dict["schedulerMode"] = scheduler_mode
            local_dict["rank"] = self.dist.tp_rank
            # Buffer for _flush_iter_stats_synced; in-place tp_allgather would
            # desync (reached from per-rank-divergent gates).
            self._pending_iter_stats_dict = local_dict
            return

        # Legacy path: rank-0-only (single-rank or iter stats disabled).
        # Tuple layout (length is sniffed by _stats_serializer with
        # len() > N guards so older 4-tuples remain readable):
        #   [0] stats: IterationStats
        #   [1] req_stats: Optional[List[RequestStats]]
        #   [2] kv_iter_stats: Optional[Dict[int, KvCacheIterationStats]]
        #   [3] attention_dp_rank: Optional[int]
        #   [4] host_step_time_ms: Optional[float]
        #   [5] prev_device_step_time_ms: Optional[float]
        #   [6] scheduler_mode: "overlap" | "non_overlap"
        #   [7] gpu_forward_time_ms: Optional[float]
        with self.stats_lock:
            if (not _stats_buffer_is_unbounded(self.max_stats_len)
                    and len(self.stats) > self.max_stats_len):
                self.stats.pop(0)
            self.stats.append(
                (stats, req_stats, kv_iter_stats, attention_dp_rank,
                 host_step_time_ms, prev_device_step_time_ms, scheduler_mode,
                 gpu_forward_time_ms))

    def _process_iter_stats(
        self,
        finished_requests: list[LlmRequest],
        active_requests: List[LlmRequest],
        batch_state: BatchState,
        micro_batch_id: int = 0,
    ):
        """All ranks: build local stats; ADP queues them for later fanout."""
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

        # Snapshot per-loop profiler timings plus the batch-matched GPU
        # forward time. The FPM GPU value is read from CUDA events without
        # synchronizing here; the normal sampler/update path has already
        # established the required completion point for processed batches.
        host_step_time_ms = self._latest_host_step_time_ms
        prev_device_step_time_ms = self._latest_prev_device_step_time_ms
        gpu_forward_time_ms = self.perf_manager.try_compute_gpu_elapsed_time_ms(
            batch_state.gpu_forward_start_event,
            batch_state.gpu_forward_end_event)
        if batch_state.gpu_forward_events_from_perf_pool:
            self.perf_manager.release_forward_timing_events(
                batch_state.gpu_forward_start_event,
                batch_state.gpu_forward_end_event)

        req_stats = self._populate_req_stats(
            finished_requests, active_requests,
            batch_state.scheduled_requests) if (
                self.enable_iter_req_stats
                and self.enable_iter_perf_stats) else None

        stats = self._update_iter_stats(batch_state.iter_stats, iter_latency_ms,
                                        num_completed_requests,
                                        batch_state.scheduled_requests,
                                        micro_batch_id,
                                        batch_state.scheduled_batch_stats)
        if self.enable_attention_dp:
            self._adp_iter_stats.queue(
                stats,
                req_stats,
                kv_iter_stats=self._latest_kv_iter_stats,
                is_rank0=self.dist.rank == 0,
                host_step_time_ms=host_step_time_ms,
                prev_device_step_time_ms=prev_device_step_time_ms,
                gpu_forward_time_ms=gpu_forward_time_ms)
        else:
            self._append_iter_stats(
                stats,
                req_stats,
                host_step_time_ms=host_step_time_ms,
                prev_device_step_time_ms=prev_device_step_time_ms,
                gpu_forward_time_ms=gpu_forward_time_ms)

    def _executor_loop_cleanup(self):
        # Wake any waiters in await_responses BEFORE potentially-blocking
        # work below. If wait_on_pp_send_handles hangs (e.g. after a
        # crash leaves PP send handles in a bad state), the await loop
        # must not hang with it.
        with self.response_cv:
            self.is_shutdown = True
            self.response_cv.notify_all()
        self.shutdown_event.set()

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

        # TRTLLM_PP_REQ_SEND_DEPTH > 1 can leave several request-payload sends
        # in flight; wait on them too (a no-op at the default depth of 1).
        request_broadcaster = getattr(self, "request_broadcaster", None)
        if (request_broadcaster is not None
                and request_broadcaster.send_requests_queue.depth > 1):
            try:
                request_broadcaster.drain_pending_sends()
                logger.info(request_broadcaster.send_requests_queue.summary())
            except Exception:
                logger.error(
                    f"Error waiting on PP request sends during cleanup: "
                    f"{traceback.format_exc()}")

    def _pp_schedule_fields_on(self, agreement) -> bool:
        """Whether this rank's schedule messages carry the pipeline-parallel fields.

        True when one of their knobs is on here (TLLM_PP_ADOPT_LEADER_SCHEDULE,
        TLLM_PP_STAGE_AGREE, TLLM_PP_ADOPT_IN_ADMISSION_ORDER,
        TLLM_KV_SUBAGENT_IDLE_DROP_S, TLLM_KV_LONGCHAIN_PROTECT_ISL); otherwise
        the message is sent without them.
        """
        return bool(self._pp_adopt_leader_chunks or agreement is not None
                    or getattr(self, "_pp_adopt_in_admission_order", False)
                    or self._subagent_idle_drop_on
                    or self._longchain_protect_on)

    def _pp_schedule_and_propagate(self, microbatch_id: int):
        """The first PP rank schedules the requests and propagates the result to all other PP ranks."""

        # For TP/CP cases, the first rank schedules the requests.
        # For DP cases, the first PP rank schedules the requests.
        scheduled_batch = None
        serializable_schedule = None
        wait_for_disagg_gen_transfer_progress = False
        is_dp_broadcast = self.dist.tp_size > 1 and self.enable_attention_dp
        if self.dist.rank == 0 or (self.dist.is_first_pp_rank
                                   and is_dp_broadcast):
            scheduled_batch, fitting_disagg_gen_init_requests, num_fitting_reqs = self._schedule(
            )
            agreement = getattr(self, "_pp_stage_agree", None)
            if agreement is not None:
                self._pp_stage_agree_check_admitted(scheduled_batch)
            fitting_disagg_gen_init_requests, wait_for_disagg_gen_transfer_progress = (
                self.disagg.admit(fitting_disagg_gen_init_requests))
            reuse_proposals = (agreement.take_proposals()
                               if agreement is not None else None)
            opt_message = (self._pp_opt.take_message()
                           if self._pp_opt is not None else None)
            if self._pp_admission is not None:
                self._pp_admission_record(scheduled_batch, reuse_proposals)
            serializable_schedule = SerializableSchedulerOutput.from_scheduler_result(
                scheduled_batch,
                fitting_disagg_gen_init_requests,
                num_fitting_reqs,
                wait_for_disagg_gen_transfer_progress,
                record_context_chunks=self._pp_adopt_leader_chunks,
                record_first_chunks=agreement is not None,
                reuse_proposals=reuse_proposals,
                context_admission_order=self._pp_leader_admission_order(),
                subagent_idle_drops=self._take_subagent_idle_pending(),
                longchain_ops=self._take_longchain_pending_ops(),
                attach_pp_fields=self._pp_schedule_fields_on(agreement))
            fork_state = (self._pp_fork_state()
                          if agreement is not None else None)
            if fork_state is not None:
                # TLLM_PP_STAGE_AGREE_FORK_COHERENT: the first rank's fork
                # points ride with its proposals (instance attribute; the
                # message is unchanged without the knob).
                fork_points = fork_state.outgoing(reuse_proposals,
                                                  agreement.holds)
                if fork_points:
                    setattr(serializable_schedule, PP_FORK_MESSAGE_ATTR,
                            fork_points)
            if opt_message:
                # Optimistic admission: this pass's optimistic first
                # chunks and the verdicts resolved since the last message.
                setattr(serializable_schedule, PP_OPT_MESSAGE_ATTR, opt_message)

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

        if scheduled_batch is None:
            scheduled_batch, fitting_disagg_gen_init_requests, num_fitting_reqs = serializable_schedule.to_scheduler_result(
                self.active_requests)
            fork_state = self._pp_fork_state()
            if fork_state is not None:
                fork_state.incoming(
                    getattr(serializable_schedule, PP_FORK_MESSAGE_ATTR, None))
            wait_for_disagg_gen_transfer_progress = (
                serializable_schedule.wait_for_disagg_gen_transfer_progress)
            opt_message = getattr(serializable_schedule, PP_OPT_MESSAGE_ATTR,
                                  None)
            if self._pp_opt is not None:
                self._pp_opt.on_message(opt_message, self.iter_counter)
            elif opt_message:
                raise RuntimeError(
                    f"PP rank {self.dist.pp_rank}: the first rank admitted first "
                    f"chunks optimistically, but optimistic admission "
                    "is not on for this rank.")
        if self._pp_opt is not None:
            scheduled_batch.pp_opt_chunks = frozenset((opt_message
                                                       or {}).get("chunks", ()))
        return (scheduled_batch, fitting_disagg_gen_init_requests,
                num_fitting_reqs, wait_for_disagg_gen_transfer_progress)

    def _pp_retry_until_can_schedule(self, scheduled_batch):
        """
        If current rank cannot run the scheduled batch, it will retry following steps until it has enough KV cache resources or reach maximum retry count:
        1. Wait for cache transceiver to finish at least one cache transmission.
        2. Terminate requests that have finished context cache transmission.
        3. Check if current rank has enough KV cache resources to run the scheduled batch.

        With ``TLLM_PP_DISAGG_LAGGED_CONSENSUS=1`` step 1 is rank-local and
        releases nothing: sends complete and free their KV only in the lagged
        step at the top of the loop (``PPDisaggLaggedConsensus.step``). Without
        block reuse the retries then poll until
        ``TLLM_PP_SCHEDULER_MAX_RETRY_COUNT`` and raise; with block reuse it
        raises at once, as without the knob.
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
            # (rank-local under TLLM_PP_DISAGG_LAGGED_CONSENSUS=1, where it releases nothing).
            self.disagg.reap_context_sends(1)
            self.disagg.check_transfer_timeouts()
        else:
            raise RuntimeError(
                f"Reach maximum PP retry count ({self.pp_scheduler_max_retry_count}) but still cannot run first PP's schedule result. Please consider increasing the KV cache size by setting `free_gpu_memory_fraction` to a larger value. Or you can set `TLLM_PP_SCHEDULER_MAX_RETRY_COUNT` to a larger value to allow more retries."
            )

    def _init_kv_round_trip(self) -> None:
        """The KV round trip (``TRTLLM_KV_ROUND_TRIP=1``); after the PP lagged
        consensus, whose reports carry its release ordinals.

        Raises:
            ValueError: KV round trip is on and the deployment misses a requirement.
        """
        from ..disaggregation.native.kv_round_trip.config import \
            round_trip_enabled
        if not round_trip_enabled():
            return
        from ..disaggregation.native.kv_round_trip.runtime import \
            create_round_trip_runtime
        self._kv_round_trip = create_round_trip_runtime(self)

    def _round_trip_step(self) -> None:
        """KV round trip, once per iteration before scheduling: land, fence and refill on
        every rank, then the first rank's admission holds.

        With the PP stage agreement, the admission is told which requests the
        agreement has proposed or confirmed, so that its probe time budget
        never holds one of them (``_pp_stage_agree_exchange`` drops the
        agreement of those it does hold).
        """
        kv_round_trip = self._kv_round_trip
        if kv_round_trip is None:
            return
        kv_round_trip.ctx_step()
        if self.dist.pp_size > 1 and self.dist.rank != 0:
            return
        agreement = getattr(self, "_pp_stage_agree", None)
        agreed = (agreement.holds if agreement is not None
                  and agreement.reuse_enabled else None)
        self._round_trip_held = kv_round_trip.admission(
            (req
             for req in self.active_requests if is_waiting_first_chunk(req)),
            agreed)

    def _init_disagg_pp_termination(self) -> None:
        """The disagg PP termination handler and, with
        ``TLLM_PP_DISAGG_LAGGED_CONSENSUS=1``, the lagged send agreement.

        Raises:
            ValueError: the knob is set on a configuration it does not cover.
        """
        self._disagg_pp_termination_handler = None
        pp_disagg_lag = bool(
            self.dist.pp_size > 1 and self.kv_cache_transceiver
            and pp_disagg_lagged_consensus_requested(self._pp_environ))
        if pp_disagg_lag and self._pp_auto:
            # The automatic mode skips the agreement where it does not apply.
            missing = pp_disagg_lagged_consensus_refusal(
                dist=self.dist,
                transceiver=self.kv_cache_transceiver,
                enable_attention_dp=self.enable_attention_dp)
            if missing:
                logger.info(
                    f"PP stage {self.dist.pp_rank}: KV sends keep the PP-group "
                    "collectives; the lagged agreement needs " +
                    ", ".join(missing) + ".")
                pp_disagg_lag = False
        if self.dist.pp_size > 1 and self.enable_kv_cache_reuse and self.kv_cache_transceiver:
            if pp_disagg_lag:
                self._disagg_pp_termination_handler = LaggedDisaggPPTerminationHandler(
                    self._on_disagg_pp_termination)
            else:
                self._disagg_pp_termination_handler = DisaggPPTerminationHandler(
                    self.dist, self._on_disagg_pp_termination)
        if pp_disagg_lag:
            self._pp_disagg_lag = create_pp_disagg_lagged_consensus(
                dist=self.dist,
                transceiver=self.kv_cache_transceiver,
                lag=probe_lag(
                    relay_lag(self.dist.pp_size, self.num_micro_batches,
                              self.pp_async_broadcast_sample_state)),
                enable_attention_dp=self.enable_attention_dp,
                release_outcomes=lambda: self.disagg.reap_context_sends(0),
                termination_handler=self._disagg_pp_termination_handler,
                environ=self._pp_environ)

    # ------------------------------------------------------------------
    # TLLM_PP_EARLY_KV_SEND
    #
    # Why. Under the PP loop a stage sends a context-only request's KV in
    # ``_handle_executed_batch``, i.e. at its loop iteration ``lag - 1``
    # after the launch. Each follower host runs one stage period behind the
    # one before it (it synchronizes its own device), so stage k sends k
    # stage periods after the first rank emitted the response, and the
    # generation server's receive waits (pp_size - 1) stage periods for the
    # last stage: a size-independent ~0.3 s floor at 8k-token micro-batches.
    #
    # What. On a follower stage (pp_rank >= 1), once this stage's forward of
    # the micro-batch holding a request's last context chunk has finished on
    # the device (its sampler event), the request's context frontier is
    # committed (``_update_v2_context_resources`` for that request alone) and
    # its KV published to the transceiver (``respond_and_send_async``). The
    # request state the send sets is restored at once, and the rest of the
    # stock send (index-slot release, ``start_transfer``, the state, the
    # timeout clock) runs where it always ran, after ``_update_requests``.
    # The bytes are the same pages the stock send would read: the frontier
    # is committed (so a later rebase cannot move them) and the forward that
    # wrote them has completed. The first rank keeps the stock send: it
    # emits the response, so the generation peer cannot connect earlier, and
    # its own send gates the lagged settlement after every stage's handle.
    # ------------------------------------------------------------------
    def _init_pp_early_kv_send(self) -> None:
        raw = os.environ.get("TLLM_PP_EARLY_KV_SEND", "").strip()
        if raw in ("", "0"):
            return
        if raw != "1":
            raise ValueError(f"TLLM_PP_EARLY_KV_SEND={raw!r}: expected 0 or 1")
        if self.dist.pp_size <= 1:
            return
        transceiver = self.kv_cache_transceiver
        missing = []
        if not transceiver:
            missing.append("a KV cache transceiver (disaggregated server)")
        else:
            for name in ("respond_and_send_async", "cancel_request",
                         "has_retired_send_session", "has_inflight_transfer",
                         "_need_aux_transfer"):
                if not callable(getattr(transceiver, name, None)):
                    missing.append(
                        "the Python KV cache transceiver (transceiver_runtime: "
                        "PYTHON)")
                    break
            if getattr(transceiver, "pipeline_transfer_enabled", False):
                missing.append("no pipelined KV transfer")
            if getattr(transceiver, "_fp4_mla_bridge_enabled", False) is True:
                missing.append("no FP4 MLA ownership bridge")
        if self._pp_disagg_lag is None:
            missing.append(
                "TLLM_PP_DISAGG_LAGGED_CONSENSUS=1 (sends settle without "
                "PP-group collectives)")
        if not self._is_kv_manager_v2:
            missing.append("KV cache manager V2")
        if getattr(self, "_kv_connector_moves_kv", False):
            missing.append("no KV connector")
        for name in ("_registry", "_transfers", "_kv_cache_manager",
                     "_draft_kv_cache_manager"):
            if not hasattr(self.disagg, name):
                missing.append("the disagg transfer coordinator")
                break
        if missing:
            raise ValueError("TLLM_PP_EARLY_KV_SEND=1 requires " +
                             ", ".join(missing) + ".")
        if self.dist.pp_rank == 0:
            logger.info(
                "TLLM_PP_EARLY_KV_SEND=1: PP stage 0 keeps its KV send at the "
                "handled micro-batch (it emits the response); followers "
                "publish theirs when their forward finished.")
            return
        self._pp_early_kv = True
        self._pp_early_kv_pending = []
        self._pp_early_kv_stats = {
            "early": 0,
            "stock": 0,
            "retracted": 0,
            "lead_s": 0.0,
            "next_log": time.monotonic() + 60.0,
        }
        logger.info(
            f"TLLM_PP_EARLY_KV_SEND=1: PP stage {self.dist.pp_rank} of "
            f"{self.dist.pp_size} publishes each context-only request's KV "
            "once its own forward of the last chunk finished.")

    def _pp_early_kv_track(self, batch_state) -> None:
        """Launch hook: remember a micro-batch that holds last context chunks."""
        if batch_state.scheduled_requests.context_requests_last_chunk:
            batch_state.pp_early_kv_state = "pending"
            self._pp_early_kv_pending.append(batch_state)

    def _pp_early_kv_poll(self) -> None:
        """Publish the KV of every tracked micro-batch whose forward finished
        on this stage, oldest first (one stream: completion is in order)."""
        pending = self._pp_early_kv_pending
        while pending:
            batch_state = pending[0]
            if getattr(batch_state, "pp_early_kv_state", None) != "pending":
                pending.pop(0)
                continue
            event = getattr(batch_state.sample_state, "sampler_event", None)
            cuda_event = getattr(event, "cuda_event", None)
            if cuda_event is None or not cuda_event.query():
                break
            pending.pop(0)
            batch_state.pp_early_kv_state = "done"
            self._pp_early_kv_publish(batch_state)
        self._pp_early_kv_log()

    def _pp_early_kv_publish(self, batch_state) -> None:
        transceiver = self.kv_cache_transceiver
        cancel_pending = set(self.disagg._registry.canceled_request_ids())
        eligible = []
        for req in batch_state.scheduled_requests.context_requests_last_chunk:
            if (not req.is_context_only_request or req.is_child
                    or getattr(req, "is_dummy_request", False)
                    or req.is_finished_due_to_cancellation
                    or getattr(req, "py_pp_early_kv", None) is not None
                    or is_poisoned(req) or not req.is_context_finished
                    or req.py_beam_width != 1
                    or req.py_request_id in cancel_pending
                    or transceiver._need_aux_transfer(req)
                    or transceiver.has_retired_send_session(req)
                    or transceiver.has_inflight_transfer(req)):
                continue
            kv_cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
            if kv_cache is None or not kv_cache.is_active:
                continue
            eligible.append(req)
        if not eligible:
            return
        # Commit the frontier first, exactly as the handle-time update would:
        # a commit can rebase the request onto pages already in the tree, and
        # the send must read the pages it ends up with.
        sub_batch = ScheduledRequests()
        sub_batch.context_requests_last_chunk = list(eligible)
        self._update_v2_context_resources(sub_batch,
                                          batch_state.context_chunk_ends)
        now = time.perf_counter()
        for req in eligible:
            before = req.state
            transceiver.respond_and_send_async(req)
            # The stock send sets this state after _update_requests; keep the
            # sampler's view of the request unchanged until then.
            req.py_pp_early_kv = req.state
            req.py_pp_early_kv_t = now
            req.state = before
            self._pp_early_kv_stats["early"] += 1

    def _pp_early_kv_take(self, executed_batch) -> List[LlmRequest]:
        """Handle hook: stop tracking the batch; its early-published requests."""
        if getattr(executed_batch, "pp_early_kv_state", None) == "pending":
            executed_batch.pp_early_kv_state = "handled"
        return [
            req for req in
            executed_batch.scheduled_requests.context_requests_last_chunk
            if getattr(req, "py_pp_early_kv", None) is not None
        ]

    @staticmethod
    def _pp_early_kv_without(scheduled_requests, early) -> ScheduledRequests:
        """The batch's context requests minus the early-published ones (whose
        frontier is already committed), for the handle-time update."""
        skip = set(id(req) for req in early)
        view = ScheduledRequests()
        view.context_requests_chunking = list(
            scheduled_requests.context_requests_chunking)
        view.context_requests_last_chunk = [
            req for req in scheduled_requests.context_requests_last_chunk
            if id(req) not in skip
        ]
        return view

    def _pp_early_kv_complete(self, early: List[LlmRequest]) -> None:
        """The rest of the stock ``send_completed_context`` for the requests
        published early, at the point it always ran (after the sampler
        update). A request the stock rule would not have sent (cancelled, or
        finished at its first token by an end id) is retracted: the first
        rank decides alike and does not send it, so no peer can connect."""
        coordinator = self.disagg
        transceiver = self.kv_cache_transceiver
        cancel_pending = set(coordinator._registry.canceled_request_ids())
        now = time.perf_counter()
        stats = self._pp_early_kv_stats
        for req in early:
            sent_state = req.py_pp_early_kv
            stats["lead_s"] += now - getattr(req, "py_pp_early_kv_t", now)
            if (req.is_finished_due_to_cancellation
                    or req.py_request_id in cancel_pending
                    or transceiver.has_retired_send_session(req)
                    or not (req.is_context_finished
                            or req.is_finished_due_to_length)):
                transceiver.cancel_request(req)
                stats["retracted"] += 1
                continue
            for manager in (coordinator._kv_cache_manager,
                            coordinator._draft_kv_cache_manager):
                if hasattr(manager, "release_index_slot"):
                    manager.release_index_slot(req.py_request_id)
            coordinator._transfers.start_transfer(req)
            req.state = sent_state
            if transceiver.kv_transfer_timeout_ms is not None:
                req.py_kv_transfer_start_time = time.monotonic()

    def _pp_early_kv_log(self, final: bool = False) -> None:
        stats = self._pp_early_kv_stats
        if stats is None:
            return
        now = time.monotonic()
        if not final and now < stats["next_log"]:
            return
        stats["next_log"] = now + 60.0
        early = int(stats["early"])
        logger.info(
            f"[pp-early-kv] stage {self.dist.pp_rank}{' final' if final else ''}: "
            f"early {early} stock {int(stats['stock'])} retracted "
            f"{int(stats['retracted'])} mean lead "
            f"{1000.0 * stats['lead_s'] / max(1, early):.1f} ms")

    def _create_pp_stage_agreement(
        self,
        kv_connector_manager: Optional[KvCacheConnectorManager] = None
    ) -> Optional[PPStageAgreement]:
        """The cross-stage reuse agreement of ``TLLM_PP_STAGE_AGREE=1``, or None.

        Args:
            kv_connector_manager: the connector ``__init__`` was given; it is
                created before ``self.kv_connector_manager`` is assigned, so the
                argument is what tells this check about it.

        Raises:
            ValueError: the knob is set on a configuration it does not cover.
        """
        if self.dist.pp_size <= 1 or not pp_stage_agree_requested(
                self._pp_environ):
            return None
        missing = []
        if not self._is_kv_manager_v2:
            missing.append("KV cache manager V2")
        if self.dist.tp_size != 1 or self.dist.cp_size != 1:
            missing.append("tensor_parallel_size == context_parallel_size == 1")
        if self.enable_attention_dp:
            missing.append("no attention DP")
        if (kv_connector_manager is not None
                or getattr(self, "kv_connector_manager", None) is not None):
            # A connector-served prefix moves a first chunk's cursor past the
            # agreed depth (_settle_context_cursor), which no other stage sees.
            missing.append("no KV cache connector")
        managers = [self.kv_cache_manager]
        if getattr(self, "enable_joint_kv_cache_reuse", False):
            managers.append(self.draft_kv_cache_manager)
        for manager in managers:
            # The commit must stop at the chunk each stage handled, not at the
            # live cursor, which under PP is ahead of it (context_ends).
            if isinstance(manager, BaseMambaCacheManager):
                missing.append(
                    "no mamba-hybrid KV cache manager (" +
                    type(manager).__name__ +
                    " cannot stop its context commit at the handled chunk)")
            elif not getattr(manager, "_supports_pp_context_ends", False):
                missing.append(
                    "a KV cache manager whose update_context_resources takes "
                    "context_ends (" + type(manager).__name__ + " does not)")
        if missing and self._pp_auto:
            logger.info(
                f"PP stage {self.dist.pp_rank}: the pipeline stages run without "
                "the cross-stage reuse agreement; it needs " +
                ", ".join(missing) + ".")
            return None
        if missing:
            raise ValueError(f"{PP_STAGE_AGREE_ENV}=1 requires " +
                             ", ".join(missing) + ".")
        lag = probe_lag(
            relay_lag(self.dist.pp_size, self.num_micro_batches,
                      self.pp_async_broadcast_sample_state))
        max_reserved = requested_max_reserved(self._pp_environ)
        spf_kwargs = {}
        if pp_stage_agree_spf_order_enabled(self._pp_environ):
            # Parsed on every rank so a bad value fails everywhere; only the
            # first rank makes reservations, and only with block reuse.
            max_wait = requested_spf_max_wait_iterations(self._pp_environ)
            aged_slots = requested_spf_aged_slots(max_reserved,
                                                  self._pp_environ)
            age_lead = requested_age_lead_iterations(self._pp_environ)
            if self.enable_kv_cache_reuse and self.dist.rank == 0:
                spf_kwargs = dict(
                    uncached_estimate=self._pp_stage_agree_uncached_estimate,
                    max_wait_iterations=max_wait,
                    aged_slots=aged_slots,
                    age_lead_iterations=age_lead)
        agreement = PPStageAgreement(self.dist.pp_rank,
                                     self.dist.pp_size,
                                     lag,
                                     bool(self.enable_kv_cache_reuse),
                                     max_reserved=max_reserved,
                                     **spf_kwargs)
        spf = ""
        if agreement.spf_order:
            spf = (f", spf_order=on (max wait {agreement.max_wait_iterations} "
                   f"iterations, {agreement.aged_slots} aged slot(s)")
            if agreement.age_lead_iterations > 0:
                spf += (f", age lead {agreement.age_lead_iterations} "
                        "iterations")
            spf += ")"
        logger.info(
            f"{PP_STAGE_AGREE_ENV}=1: pipeline stages agree on reused prefixes "
            f"(stage {self.dist.pp_rank} of {self.dist.pp_size}, reports "
            f"received {lag} iterations after they are sent, at most "
            f"{agreement.max_reserved} reserved first chunks, block reuse "
            f"{'on' if agreement.reuse_enabled else 'off'}{spf}).")
        return agreement

    def _pp_admission_managers(self) -> list:
        """The KV cache managers whose pools a context chunk takes pages of."""
        managers = [self.kv_cache_manager]
        if getattr(self, "enable_joint_kv_cache_reuse", False):
            managers.append(self.draft_kv_cache_manager)
        return managers

    def _create_pp_admission(self) -> Optional[PPAdmissionLedger]:
        """The admission back-pressure of a pipeline-parallel DFlash context server, or None.

        On when ``TRTLLM_PP_DFLASH_CONTEXT=1`` (``pp_dflash_context_enabled``)
        and the stage agreement is on (``TLLM_PP_STAGE_AGREE=1``): each
        follower's report then also carries a snapshot of its KV pools, and the
        first rank admits a new prompt only while every follower has room for
        it (``pp_admission.py``). Every rank reads the same settings, so all
        ranks agree on it. Only the first rank uses the ledger.

        Raises:
            ValueError: a KV cache manager of this rank cannot report its pools.
        """
        if self.dist.pp_size <= 1 or not pp_dflash_context_enabled():
            return None
        if self._pp_stage_agree is None:
            logger.warning(
                f"{PP_DFLASH_CONTEXT_ENV}=1 without {PP_STAGE_AGREE_ENV}=1: the "
                "first PP rank admits context chunks against its own KV pools "
                "only, with no back-pressure from the other stages.")
            return None
        unsupported = [
            type(manager).__name__ for manager in self._pp_admission_managers()
            if not hasattr(manager, "pp_admission_snapshot")
        ]
        if unsupported and self._pp_auto:
            logger.info(
                "PP DFlash context server: no admission back-pressure from the "
                "other stages; it needs KV cache managers that report their "
                "pools (" + ", ".join(unsupported) + " does not).")
            return None
        if unsupported:
            raise ValueError(
                f"{PP_DFLASH_CONTEXT_ENV}=1 with {PP_STAGE_AGREE_ENV}=1 needs KV "
                "cache managers that report their pools (" +
                ", ".join(unsupported) + " does not).")
        if (getattr(self, "draft_kv_cache_manager", None) is not None
                and not getattr(self, "enable_joint_kv_cache_reuse", False)):
            logger.warning(
                f"{PP_DFLASH_CONTEXT_ENV}=1: the draft KV cache manager is "
                "separate and not paired with the target's, so the admission "
                "back-pressure does not see its pools; a stage can still fail "
                "to allocate the drafter's KV cache for a chunk.")
        max_chunk_tokens = getattr(self.scheduler, "max_num_tokens", None)
        if max_chunk_tokens is None:
            max_chunk_tokens = self.max_num_tokens
        logger.info(
            f"{PP_DFLASH_CONTEXT_ENV}=1: PP stage {self.dist.pp_rank} " +
            ("admits new prompts only while every stage has KV room for them"
             if self.dist.rank ==
             0 else "reports its KV pools to the first rank every iteration") +
            f" (context chunks of at most {max_chunk_tokens} tokens).")
        return PPAdmissionLedger(self.dist.pp_size, max_chunk_tokens)

    def _pp_admission_snapshot(self) -> Dict[str, Any]:
        """Follower: this stage's KV pools for its report (``pp_admission.py``)."""
        start = time.perf_counter()
        wire = StageSnapshot.merge([
            manager.pp_admission_snapshot()
            for manager in self._pp_admission_managers()
        ]).to_wire()
        self._pp_admission_snapshot_seconds += time.perf_counter() - start
        self._pp_admission_num_snapshots += 1
        return wire

    def _pp_admission_hold(self) -> None:
        """First rank: hold back the first chunks some stage has no KV room for.

        Runs after the stage agreement's step, before the scheduler pass. The
        candidates are the waiting first chunks the agreement lets through, in
        arrival order, each admitted at the depth every stage confirmed.
        """
        agreement = self._pp_stage_agree
        agreement_held = self._pp_stage_agree_held
        live = []
        waiting_first = []
        candidates = []
        for req in self.active_requests:
            live.append(req.py_request_id)
            if not is_waiting_first_chunk(req):
                continue
            waiting_first.append(req.py_request_id)
            if req.py_request_id in agreement_held:
                continue
            depth = (agreement.confirmed_depth(req.py_request_id)
                     if agreement.reuse_enabled else None)
            if depth is None:
                depth = req.context_current_position
            candidates.append(
                Candidate(req.py_request_id, depth,
                          req.prompt_len + get_draft_token_length(req)))
        if getattr(agreement, "age_lead_iterations", 0) > 0 and candidates:
            # Age lead: first chunks past the lead bound go first, in
            # their listed order (stable; the active list is in arrival order,
            # so this normally moves nothing). Fit test and head-of-line stop
            # are unchanged.
            candidates, moved = age_lead_first(
                candidates, lambda c: agreement.is_lead_aged(c.request_id))
            if moved and agreement.diag is not None:
                agreement.diag.age_lead_ledger(moved)
        held, line = self._pp_admission.hold(agreement.iteration, candidates,
                                             live, waiting_first)
        if line is not None:
            logger.info(line)
        for warning in self._pp_admission.take_warnings():
            logger.warning(warning)
        self._pp_admission_held = frozenset(held)
        self._pp_admission_blocked = self._pp_admission.blocked
        self._pp_ctx_diag_admission_holds(self._pp_admission_held)

    def _pp_admission_record(
            self, scheduled_batch,
            reuse_proposals: Optional[Dict[int, Optional[int]]]) -> None:
        """First rank: account the context chunks and the reuse proposals its
        schedule message carries (``PPAdmissionLedger.record``)."""
        chunks = []
        for req in scheduled_batch.context_requests:
            draft_tokens = get_draft_token_length(req)
            num_tokens = req.context_chunk_size
            if req.is_last_context_chunk:
                num_tokens += draft_tokens
            chunks.append(
                ScheduledChunk(req.py_request_id, req.context_current_position,
                               num_tokens, req.prompt_len + draft_tokens,
                               bool(req.is_first_context_chunk)))
        self._pp_admission.record(chunks, [
            depth
            for depth in (reuse_proposals or {}).values() if depth is not None
        ])

    def _pp_admission_failure_note(self) -> str:
        """What a follower that cannot adopt a chunk adds about the admission
        back-pressure (empty when it is off)."""
        if self._pp_admission is None:
            return ""
        per_level = [
            manager.available_pages_per_level()
            for manager in self._pp_admission_managers()
            if hasattr(manager, "available_pages_per_level")
        ]
        return (f" ({PP_DFLASH_CONTEXT_ENV}=1: the first rank admitted the "
                "prompt within the room this stage reported; this stage's KV "
                f"pools now: {self._pp_admission_snapshot()}; free plus "
                "evictable slots per manager, cache level (GPU first) and pool "
                f"group: {per_level}.)")

    def _create_pp_ctx_diag(self) -> Optional[PPCtxDiag]:
        """The per-stage context-path counters of ``TRTLLM_PP_CTX_DIAG=1``, or None.

        Hands them to the stage agreement, the scheduler and the KV cache
        managers, which count into them only while they hold them; the PP loop
        logs them (``_pp_ctx_diag_step``). Off without pipeline parallelism.

        Raises:
            ValueError: a ``TRTLLM_PP_CTX_DIAG_*`` setting is invalid.
        """
        if not pp_ctx_diag_enabled(self._pp_environ):
            return None
        if self.dist.pp_size <= 1:
            logger.warning(
                f"{PP_CTX_DIAG_ENV}=1 is ignored: it counts the context path "
                "of a pipeline-parallel executor.")
            return None
        diag = PPCtxDiag(self.dist.pp_rank, self.dist.pp_size,
                         **requested_pp_ctx_diag_settings(self._pp_environ))
        if self._pp_stage_agree is not None:
            self._pp_stage_agree.diag = diag
            if getattr(self._pp_stage_agree, "age_lead_iterations", 0) > 0:
                diag.enable_age_lead()
        for holder in (self.scheduler, self.kv_cache_manager,
                       getattr(self, "draft_kv_cache_manager", None)):
            if holder is not None and hasattr(type(holder), "ctx_diag"):
                holder.ctx_diag = diag
        logger.info(diag.config_line())
        return diag

    def _pp_ctx_diag_step(self, scheduled_batch) -> None:
        """Count this iteration's context chunks (``TRTLLM_PP_CTX_DIAG=1``) and
        log the counters when a line is due.

        Runs on every rank once the batch is final: after the first rank's
        pass, or after a follower adopted it, before the forward.
        """
        diag = self._pp_ctx_diag
        diag.record_context_chunks(scheduled_batch.context_requests
                                   if scheduled_batch is not None else ())
        if diag.due():
            logger.info(diag.line("periodic", self._pp_ctx_diag_queue()))

    def _pp_ctx_diag_queue(self) -> Dict[str, int]:
        """This rank's waiting context requests now, for a counters line.

        Also drops the counters' state of requests that are no longer active.
        """
        waiting_first = started = reserved = 0
        live = []
        for req in self.active_requests:
            live.append(req.py_request_id)
            if not is_waiting_context(req):
                continue
            if req.is_first_context_chunk:
                waiting_first += 1
                reserved += getattr(req, RESERVED_DEPTH_ATTR, None) is not None
            else:
                started += 1
        self._pp_ctx_diag.forget_except(live)
        return {
            "waiting_first": waiting_first,
            "started": started,
            "reserved": reserved,
            "agree_held": len(self._pp_stage_agree_held),
        }

    def _pp_ctx_diag_admission_holds(self, held: Iterable[int]) -> None:
        """Count the first chunks an admission back-pressure holds out of this
        iteration's scheduler pass (``TRTLLM_PP_CTX_DIAG=1``; a no-op otherwise).

        A first-rank back-pressure calls this once per iteration, after it
        decided its holds, with the request ids it holds (empty when none).
        """
        if self._pp_ctx_diag is not None:
            self._pp_ctx_diag.admission_holds(held)

    def _pp_stage_agree_uncached_estimate(self, req) -> int:
        """Uncached tokens of a waiting first chunk on this stage, at least 1
        (``TLLM_PP_STAGE_AGREE_SPF_ORDER=1``)."""
        return max(req.prompt_len - (self._pp_stage_reuse_probe(req) or 0), 1)

    def _pp_stage_reuse_probe(self, req) -> Optional[int]:
        """Prefix of ``req`` this stage could reuse, ignoring a claim it holds."""
        depth = self.kv_cache_manager.probe_context_reuse(req,
                                                          include_claimed=True)
        if depth is not None and self.enable_joint_kv_cache_reuse:
            draft_depth = self.draft_kv_cache_manager.probe_context_reuse(
                req, include_claimed=True)
            depth = None if draft_depth is None else min(depth, draft_depth)
        return depth

    def _kv_onboard_ahead_step(self) -> None:
        """TLLM_KV_ONBOARD_AHEAD (opt-in): onboard held first-chunk prefixes ahead of admission.

        See ``kv_cache/onboard_ahead.py``. Placement and timing only; reads which
        waiting first chunks hold a suspended cache, decides nothing else.
        """
        state = self._kv_onboard_ahead
        if state is None:
            if not self._is_kv_manager_v2:
                self._kv_onboard_ahead = False
                return
            from .kv_cache.onboard_ahead import OnboardAhead
            state = OnboardAhead.from_env(
                f"rank {self.dist.rank} pp_rank {self.dist.pp_rank}")
            self._kv_onboard_ahead = False if state is None else state
            if state is None:
                return
        managers = [self.kv_cache_manager]
        draft = getattr(self, "draft_kv_cache_manager", None)
        if draft is not None and draft is not self.kv_cache_manager and isinstance(
                draft, KVCacheManagerV2):
            managers.append(draft)
        state.step(
            managers,
            (req
             for req in self.active_requests if is_waiting_first_chunk(req)))

    def _pp_stage_agree_exchange(self) -> None:
        """First rank: one iteration of the cross-stage reuse agreement, before scheduling.

        Receives the follower reports sent ``lag`` iterations ago -- the relay
        already waited for every follower to get that far, so this does not
        block in steady state -- finishes the proposal rounds every follower
        answered, reserves and proposes new first chunks, and holds every
        first chunk whose depth is not yet confirmed on all stages. A follower
        does nothing here; it answers after adopting the schedule
        (``_pp_stage_agree_answer``).
        """
        agreement = self._pp_stage_agree
        if self.dist.rank != 0:
            return
        admission = self._pp_admission
        early = self._pp_agree_early
        if early is not None:
            # Early accept: accept the reuse answers of every report that has
            # arrived; each is still consumed at its due iteration below.
            early.poll(agreement.iteration, agreement.accept)
        if agreement.reuse_enabled or admission is not None:
            due = agreement.reports_due()
            if due is not None:
                for stage in agreement.follower_stages:
                    if early is not None:
                        report, accepted = early.take_due(stage, due)
                        if agreement.reuse_enabled and not accepted:
                            agreement.accept(stage, report, due)
                    else:
                        report = self.dist.recv_object(
                            stage, PPCommTag.STAGE_REUSE_REPORT)
                        if agreement.reuse_enabled:
                            agreement.accept(stage, report, due)
                    if admission is not None:
                        if report["iteration"] != due:
                            raise RuntimeError(
                                f"PP stage {stage} sent its report of iteration "
                                f"{report['iteration']}, but the first rank "
                                f"expected iteration {due}; the pipeline ranks "
                                "are out of step.")
                        admission.accept(stage, due,
                                         report.get(ADMISSION_REPORT_KEY))
        if agreement.reuse_enabled:
            if self._round_trip_held:
                self._pp_stage_agree_drop_round_trip_held()
            kv_cache_map = self.kv_cache_manager.kv_cache_map
            waiting_first = [
                req for req in self.active_requests
                if is_waiting_first_chunk(req)
                and req.py_request_id not in self._round_trip_held
            ]
            if early is not None:
                early.note_waiting(agreement.iteration,
                                   (req.py_request_id for req in waiting_first))
            if self._pp_opt is not None:
                self._pp_opt.control()
            self._pp_stage_agree_held = frozenset(
                agreement.step(
                    waiting_first,
                    self._pp_stage_agree_reserve,
                    lambda req: req.py_request_id in kv_cache_map,
                ))
            # After a sweep in which every waiting first chunk was refused
            # pages holding the only reservation, the V2 deadlock check counts
            # the held ones, so a pool that admits nothing still fails loudly.
            held_candidates = (len(self._pp_stage_agree_held)
                               if agreement.exhausted else 0)
            if held_candidates and not self._pp_stage_agree_exhausted_logged:
                self._pp_stage_agree_exhausted_logged = True
                logger.warning(
                    f"PP stage agreement: each of the {held_candidates} waiting "
                    "first chunk(s) was refused KV pages while holding the "
                    "only reservation; the scheduler's deadlock check now "
                    "counts them.")
            self.scheduler.stage_held_context_candidates = held_candidates
        if admission is not None:
            self._pp_admission_hold()
        if early is not None:
            early.maybe_log(logger.info)
        if self._pp_opt is not None:
            self._pp_opt.maybe_log(logger.info)
        agreement.advance()

    def _create_pp_optimistic(self) -> Optional[PPOptimisticAdmission]:
        """Every rank, optimistic admission (pp_stage_agree.py): the optimistic
        first-chunk admission, or None. Not enabled in this build: None.
        """
        return None

    def _create_pp_agree_early(self):
        """First rank, ``TLLM_PP_STAGE_AGREE_EARLY_ACCEPT`` (pp_stage_agree.py): the
        early reader of the followers' reports, or None (stock lagged read)."""
        from .pp_stage_agree import (PP_STAGE_AGREE_EARLY_ACCEPT_ENV,
                                     EarlyReports, early_accept_setting)
        requested, path = early_accept_setting(self._pp_environ)
        if not requested:
            return None
        agreement = self._pp_stage_agree
        if (agreement is None or self.dist.rank != 0
                or not agreement.reuse_enabled):
            if agreement is None:
                logger.warning(f"{PP_STAGE_AGREE_EARLY_ACCEPT_ENV} is ignored: "
                               "it needs TLLM_PP_STAGE_AGREE=1.")
            return None
        if self.dist.tp_size * self.dist.cp_size != 1:
            # The reports come from world ranks 1..pp_size-1 (as the stock
            # receive assumes); keep the stock path elsewhere.
            logger.warning(f"{PP_STAGE_AGREE_EARLY_ACCEPT_ENV} is ignored: "
                           "it needs tp_size = cp_size = 1.")
            return None
        from tensorrt_llm._utils import mpi_comm
        comm = mpi_comm()
        tag = int(PPCommTag.STAGE_REUSE_REPORT)
        early = EarlyReports(agreement.follower_stages,
                             lambda stage: comm.iprobe(source=stage, tag=tag),
                             lambda stage: self.dist.recv_object(
                                 stage, PPCommTag.STAGE_REUSE_REPORT),
                             control_path=path)
        logger.info(
            f"{PP_STAGE_AGREE_EARLY_ACCEPT_ENV}: the first rank accepts the "
            "followers' reuse answers as soon as they arrive (stock lag "
            f"{agreement.lag} iterations; "
            f"{'always on' if path is None else 'on while ' + path + ' exists'})."
        )
        return early

    def _pp_stage_agree_drop_round_trip_held(self) -> None:
        """First rank: end the agreement of the requests the KV round trip holds that it covers.

        The waiting list given to ``PPStageAgreement.step`` leaves out the
        requests the KV round trip admission holds. Every one of them that the agreement
        proposed or confirmed is dropped on every stage
        (``PPStageAgreement.drop_held``) and its reservation released here, so
        no stage keeps a reservation the agreement no longer counts.
        """
        dropped = self._pp_stage_agree.drop_held(self._round_trip_held)
        if not dropped:
            return
        dropped = set(dropped)
        for req in self.active_requests:
            if req.py_request_id in dropped:
                self._pp_stage_agree_release(req)

    def _pp_stage_agree_answer(self, scheduled_batch) -> None:
        """Follower: claim the depths the first rank proposed, and report them.

        Runs once per iteration after the follower adopted the schedule, so a
        reservation never competes with this iteration's chunks. The report is
        sent every iteration, empty or not, and the first rank receives it
        ``lag`` iterations later.
        """
        agreement = self._pp_stage_agree
        admission = self._pp_admission
        if agreement.reuse_enabled or admission is not None:
            if agreement.reuse_enabled:
                proposals = scheduled_batch.leader_reuse_proposals
                agreement.answer_proposals(
                    proposals,
                    {req.py_request_id: req
                     for req in self.active_requests} if proposals else {},
                    self._pp_stage_agree_reserve,
                    self._pp_stage_agree_release,
                    self._pp_stage_reuse_probe,
                    self.scheduler.reservation_leaves_chunk_room,
                )
            report = agreement.build_report()
            if admission is not None:
                # After this iteration's adoption and claims: the first rank
                # charges everything it scheduled after this iteration.
                report[ADMISSION_REPORT_KEY] = self._pp_admission_snapshot()
            # The first rank has received every report older than ``lag``
            # iterations; waiting on those never blocks.
            while len(agreement.pending_sends) > agreement.lag:
                agreement.pending_sends.popleft().wait()
            agreement.pending_sends.append(
                self.dist.isend_object(report, 0, PPCommTag.STAGE_REUSE_REPORT))
        agreement.advance()

    def _init_subagent_idle_drop(self) -> bool:
        """Whether this rank runs the idle child-chain demotion.

        On only when the stage agreement is on, the pipeline has more than one
        stage (the first rank's decision rides the PP schedule message), and
        the KV cache manager of every stage built the tracker
        (``TLLM_KV_SUBAGENT_IDLE_DROP_S``). A stage that refused would not
        apply the first rank's decisions, and without a deciding first rank
        the others would only hold references, so the stages agree with one
        allgather here. It runs only when the knob is set, which it is on
        every rank alike; unset, nothing is exchanged. A tracker built
        without the agreement is disabled.
        """
        if parse_subagent_idle_drop_triggers()[0] == 0:
            return False
        manager = self.kv_cache_manager
        local = bool(getattr(manager, "subagent_idle_drop_enabled", False))
        if self._pp_stage_agree is None or self.dist.pp_size <= 1:
            if local:
                logger.warning(
                    "[subagent_idle_drop] disabled on this executor: it needs "
                    f"{PP_STAGE_AGREE_ENV}=1 and pipeline parallelism.")
                manager.disable_subagent_idle_drop()
            return False
        stages = list(self.dist.pp_allgather(local))
        if all(stages):
            return True
        refused = [stage for stage, on in enumerate(stages) if not on]
        if local:
            logger.warning(
                "[subagent_idle_drop] disabled on this executor: the KV cache "
                f"manager of PP stage(s) {refused} did not enable it.")
            manager.disable_subagent_idle_drop()
        return False

    def _conversation_busy_keys(self, key_fn) -> List[str]:
        """Keys of the active and queued requests under ``key_fn`` (first rank).

        ``key_fn`` is a request key rule: the child-chain key (which needs a
        parent-session id) or the plain conversation key.
        """
        keys = []
        for req in self.active_requests:
            key = key_fn(req)
            if key is not None:
                keys.append(key)
        for item in self.waiting_queue:
            # A queued item holds the executor request: read its scheduling
            # parameters with the same key rules.
            request = getattr(item, "request", None)
            params = getattr(request, "py_scheduling_params", None)
            key = key_fn(
                SimpleNamespace(
                    py_subagent_affinity_id=getattr(params,
                                                    "subagent_affinity_id",
                                                    None),
                    py_conversation_params=getattr(request,
                                                   "py_conversation_params",
                                                   None)))
            if key is not None:
                keys.append(key)
        return keys

    def _subagent_idle_busy_keys(self) -> List[str]:
        """Chain keys of the active and queued requests (first rank).

        With the long-chain protection on, its pending and pinned chains count
        as busy too: the idle drop stamps and skips them.
        """
        keys = self._conversation_busy_keys(subagent_idle_chain_key)
        if self._longchain_protect_on:
            keys.extend(self.kv_cache_manager.longchain_protected_keys())
        return keys

    def _subagent_parent_busy_ids(self) -> List[str]:
        """Conversation ids of the active and queued requests (first rank).

        The parent-resume trigger matches them against the children's
        parent-session ids.
        """
        return self._conversation_busy_keys(longchain_conversation_key)

    def _subagent_idle_decide(self) -> None:
        """Count this PP loop pass; on the first rank, demote the idle chains.

        Their keys are stamped on this pass's schedule message
        (``_take_subagent_idle_pending``).
        """
        self._subagent_idle_pass += 1
        if self.dist.rank != 0:
            return
        manager = self.kv_cache_manager
        if getattr(manager, "subagent_parent_resume_enabled", False):
            # Opt-in (TLLM_KV_SUBAGENT_PARENT_RESUME_DROP_S): also demote the
            # idle children whose parent session sent its next request.
            self._subagent_idle_pending = manager.subagent_idle_drop_decide(
                self._subagent_idle_pass, self._subagent_idle_busy_keys,
                self._subagent_parent_busy_ids)
        else:
            self._subagent_idle_pending = manager.subagent_idle_drop_decide(
                self._subagent_idle_pass, self._subagent_idle_busy_keys)

    def _take_subagent_idle_pending(self) -> Optional[List[str]]:
        """First rank: the keys demoted at this pass, taken once."""
        keys = self._subagent_idle_pending
        self._subagent_idle_pending = None
        return keys

    def _subagent_idle_apply(self, scheduled_batch) -> None:
        """Follower: demote the chains the first rank demoted at this pass."""
        keys = scheduled_batch.leader_subagent_idle_drops
        if keys:
            self.kv_cache_manager.apply_subagent_idle_drops(
                keys, self._subagent_idle_pass)

    def _init_longchain_protect(self) -> bool:
        """Whether this rank runs the long-chain protection.

        On only when the stage agreement is on, the pipeline has more than one
        stage (the first rank's operations ride the PP schedule message), and
        the KV cache manager of every stage built the protector
        (``TLLM_KV_LONGCHAIN_PROTECT_ISL``). A stage that refused would not
        apply the first rank's operations, so the stages agree with one
        allgather here. It runs only when the knob is set, which it is on
        every rank alike; unset, nothing is exchanged. A protector built
        without the agreement is disabled.
        """
        if parse_longchain_protect_config() is None:
            return False
        manager = self.kv_cache_manager
        local = bool(getattr(manager, "longchain_protect_enabled", False))
        if self._pp_stage_agree is None or self.dist.pp_size <= 1:
            if local:
                logger.warning(
                    "[longchain_protect] disabled on this executor: it needs "
                    f"{PP_STAGE_AGREE_ENV}=1 and pipeline parallelism.")
                manager.disable_longchain_protect()
            return False
        stages = list(self.dist.pp_allgather(local))
        if all(stages):
            return True
        refused = [stage for stage, on in enumerate(stages) if not on]
        if local:
            logger.warning(
                "[longchain_protect] disabled on this executor: the KV cache "
                f"manager of PP stage(s) {refused} did not enable it.")
            manager.disable_longchain_protect()
        return False

    def _longchain_busy_keys(self) -> List[str]:
        """Conversation keys of the active and queued requests (first rank)."""
        return self._conversation_busy_keys(longchain_conversation_key)

    def _longchain_protect_step(self) -> None:
        """Count this PP loop pass; check the host floor; on the first rank,
        pin and release chains.

        The first rank's operations are stamped on this pass's schedule
        message (``_take_longchain_pending_ops``).
        """
        self._longchain_pass += 1
        manager = self.kv_cache_manager
        manager.longchain_protect_floor()
        if self.dist.rank != 0:
            return
        self._longchain_pending_ops = manager.longchain_protect_decide(
            self._longchain_pass, self._longchain_busy_keys)

    def _take_longchain_pending_ops(
            self) -> Optional[List[Tuple[str, str, int]]]:
        """First rank: the operations applied at this pass, taken once."""
        ops = self._longchain_pending_ops
        self._longchain_pending_ops = None
        return ops

    def _longchain_apply(self, scheduled_batch) -> None:
        """Follower: apply the operations the first rank applied at this pass."""
        ops = scheduled_batch.leader_longchain_ops
        if ops:
            self.kv_cache_manager.apply_longchain_protect_ops(
                ops, self._longchain_pass)

    def _pp_stage_agree_early_release(self, scheduled_batch) -> None:
        """Follower: apply the dropped and lowered reservations of the schedule
        message before adopting its batch (``TLLM_PP_FOLLOWER_EARLY_RELEASE=1``).

        The first rank applied them before its scheduler pass
        (``PPStageAgreement.step``, ``relieve``), so its pass admitted the batch
        without the released pages; applying them here as well lets this rank's
        own pass, its retry check and the adoption see the same released state
        (``PPStageAgreement.pre_release``). ``_pp_stage_agree_answer`` answers
        them afterwards without claiming again. Logs the first
        ``MAX_LOGGED_PINS`` iterations that released anything, with the pages
        freed and the pool's GPU utilization per pool group.
        """
        self._pp_early_released = None
        agreement = self._pp_stage_agree
        proposals = scheduled_batch.leader_reuse_proposals
        if not proposals:
            return
        in_batch = {
            req.py_request_id
            for req in scheduled_batch.context_requests
        }
        in_batch |= set(scheduled_batch.leader_first_context_chunks or ())
        pages = getattr(self.kv_cache_manager, "available_pages_per_level",
                        None)
        log = pages is not None and self._pp_early_release_logs < MAX_LOGGED_PINS
        before = pages() if log else None
        skipped = agreement.num_early_skipped_in_batch
        applied = agreement.pre_release(
            proposals, {req.py_request_id: req
                        for req in self.active_requests}, in_batch,
            self._pp_stage_agree_reserve, self._pp_stage_agree_release)
        if (agreement.num_early_skipped_in_batch > skipped
                and not self._pp_early_release_in_batch_warned):
            self._pp_early_release_in_batch_warned = True
            logger.warning(
                f"PP stage agreement: rank {self.dist.pp_rank} got a dropped or "
                "lowered reservation for a request in the same message's batch; "
                "it is left to the answer after the adoption.")
        if not applied:
            return
        self._pp_early_released = applied
        if not log:
            return
        self._pp_early_release_logs += 1
        after = pages()
        freed = [[a - b for b, a in zip(level_before, level_after)]
                 for level_before, level_after in zip(before, after)]
        utilization = getattr(self.kv_cache_manager,
                              "gpu_utilization_per_pool_group", None)
        moved = {
            request_id: f"{held}->{depth}"
            for request_id, (held, depth) in applied.items()
        }
        logger.info(
            f"PP stage agreement: rank {self.dist.pp_rank} released/lowered "
            f"reservation(s) {moved} before adopting the first rank's batch; "
            f"pages freed per cache level and pool group {freed}; GPU util per "
            "pool group now "
            f"{utilization() if utilization is not None else 'unknown'}.")

    # ------------------------------------------------------------------
    # Optimistic admission (pp_stage_agree.py)
    # ------------------------------------------------------------------
    def _pp_opt_adopt_first(self, req, position: int, chunk_size: int) -> bool:
        """Follower: adopt a first chunk the first rank admitted optimistically.

        Claims the prefix capped at the first rank's position; a shorter claim
        runs the chunk over unclaimed pages and poisons the request, which this
        iteration's report lists. ``_pp_opt_fuzz`` = N
        (test only): the last stage forces a short claim on every Nth such
        chunk with a reused prefix.
        """
        force = False
        if (self._pp_opt_fuzz and self.dist.is_last_pp_rank and position > 0
                and (self._pp_opt_fuzz_file is None
                     or os.path.exists(self._pp_opt_fuzz_file))):
            self._pp_opt_fuzz_count += 1
            force = self._pp_opt_fuzz_count % self._pp_opt_fuzz == 0
        set_poisoned(req, False)
        if force:
            adopted = self.scheduler.adopt_first_context_chunk(req,
                                                               position,
                                                               chunk_size,
                                                               optimistic=True,
                                                               force_short=True)
        else:
            adopted = self.scheduler.adopt_first_context_chunk(req,
                                                               position,
                                                               chunk_size,
                                                               optimistic=True)
        if adopted and is_poisoned(req):
            opt = self._pp_opt
            opt.num_poisoned_here += 1
            self._pp_stage_agree.add_poisoned(req.py_request_id)
            if opt.num_poisoned_here <= MAX_LOGGED_DISAGREEMENTS:
                logger.info(
                    f"PP stage agreement (optimistic): stage {self.dist.pp_rank} "
                    f"claimed less than position {position} for request "
                    f"{req.py_request_id}{' (fuzz)' if force else ''}; it runs "
                    "poisoned and restarts at its handle.")
        return adopted

    def _pp_opt_chain(self, scheduled_batch) -> None:
        """Follower, with TLLM_PP_EARLY_KV_SEND=1: pass this iteration's poisoned
        requests down the pipeline, right after the adoption.

        A stage after a poisoned one computes the request's KV from wrong
        hidden states without knowing it; it must not publish or commit that
        KV before the verdict. Each follower receives the set from the previous
        follower (stage 1 starts it), adds its own and sends it on, once per
        iteration that admitted a first chunk optimistically (every rank knows
        which from the schedule message). The previous follower sends right
        after its own adoption of the same iteration, which precedes this
        stage's forward of it, so the receive does not wait in steady state.
        """
        opt = self._pp_opt
        chunks = scheduled_batch.pp_opt_chunks
        mine = {
            req.py_request_id
            for req in scheduled_batch.context_requests
            if req.py_request_id in chunks and is_poisoned(req)
        }
        upstream = set()
        if self.dist.pp_rank >= 2:
            start = time.perf_counter()
            upstream = set(
                self.dist.recv_object(self.dist.prev_pp_rank,
                                      PPCommTag.STAGE_OPT_POISON))
            opt.chain_wait_s += time.perf_counter() - start
        if not self.dist.is_last_pp_rank:
            sends = self._pp_opt_chain_sends
            while len(sends) >= self.num_micro_batches:
                sends.popleft().wait()
            sends.append(
                self.dist.isend_object(sorted(mine | upstream),
                                       self.dist.next_pp_rank,
                                       PPCommTag.STAGE_OPT_POISON))
            opt.num_chain_msgs += 1
        if upstream:
            for req in scheduled_batch.context_requests:
                if req.py_request_id in upstream:
                    set_poisoned(req, True)

    def _pp_opt_settle(self, executed_batch) -> List[LlmRequest]:
        """Every rank, at the handle of a micro-batch: take its aborted optimistic
        first chunks out of the batch before anything reads them.

        The verdict of every optimistic first chunk is known here: the first
        rank took every report of the micro-batch's iteration at the top of
        this iteration, and its schedule message carried the verdict to every
        follower before this handle. An aborted request is set
        GENERATION_COMPLETE for the sampler update (it is skipped: no token,
        response or KV hand-off) and leaves the batch's context lists, so its
        chunk is neither committed for reuse nor sent; ``_pp_opt_restart``
        restarts it right after the update.
        """
        opt = self._pp_opt
        scheduled = executed_batch.scheduled_requests
        doomed = []
        for req in scheduled.context_requests:
            request_id = req.py_request_id
            if request_id in opt.unverified:
                raise RuntimeError(
                    f"PP rank {self.dist.pp_rank}: handling the optimistic first "
                    f"chunk of request {request_id} before its verdict "
                    "(optimistic admission needs the synchronous "
                    "relay's report lag).")
            if opt.take_abort(request_id):
                doomed.append(req)
            elif is_poisoned(req):
                raise RuntimeError(
                    f"PP rank {self.dist.pp_rank}: request {request_id} ran "
                    "poisoned here but its verdict did not abort it.")
        if not doomed:
            return doomed
        ids = {req.py_request_id for req in doomed}
        for req in doomed:
            req.state = LlmRequestState.GENERATION_COMPLETE
        views = [scheduled]
        sample_view = getattr(executed_batch.sample_state, "scheduled_requests",
                              None)
        if sample_view is not None and sample_view is not scheduled:
            views.append(sample_view)
        for view in views:
            for key in ("context_requests_chunking",
                        "context_requests_last_chunk"):
                setattr(view, key, [
                    req for req in getattr(view, key)
                    if req.py_request_id not in ids
                ])
        return doomed

    def _pp_opt_restart(self, doomed: List[LlmRequest]) -> None:
        """Every rank: restart the aborted optimistic first chunks from their prompt.

        Their pages go back uncommitted, an early KV send this stage published
        is cancelled (the first rank never responds for the request, so no peer
        connected), and each request is rewound to its first chunk. The first
        rank agrees it again with the stock protocol. One cancelled meanwhile
        is left to the cancellation path.
        """
        opt = self._pp_opt
        registry = getattr(self.disagg, "_registry", None)
        cancel_pending = (set(registry.canceled_request_ids())
                          if registry is not None else set())
        for req in doomed:
            request_id = req.py_request_id
            if getattr(req, "py_pp_early_kv", None) is not None:
                self.kv_cache_transceiver.cancel_request(req)
                req.py_pp_early_kv = None
            set_poisoned(req, False)
            alive = any(active is req for active in self.active_requests)
            if (not alive or req.is_finished_due_to_cancellation
                    or request_id in cancel_pending):
                opt.num_aborted_cancelled += 1
                if self.dist.rank == 0:
                    opt.release_held(request_id)
                continue
            req.py_reset_cause = "pp_optimistic"
            try:
                self._free_request_resources(req)
            finally:
                req.py_reset_cause = None
            req.reset_for_recompute(req.prompt_len)
            rewind_context_after_cache_drop(
                req, self.kv_cache_manager.tokens_per_block)
            if self.dist.rank == 0:
                opt.mark_pessimistic(request_id)
            opt.num_aborted += 1
            if opt.num_aborted <= MAX_LOGGED_DISAGREEMENTS:
                logger.info(
                    f"PP stage agreement (optimistic): request {request_id} "
                    f"aborted on stage {self.dist.pp_rank} (a stage could not "
                    "claim the first rank's prefix); restarted from its first "
                    "chunk, agreed again by the stock protocol.")

    def _pp_stage_agree_reserve(self, req, cap: Optional[int]) -> Optional[int]:
        """Reserve a first chunk's prefix on this rank (``reserve_first_context_chunk``).

        For the first ``MAX_LOGGED_PINS`` reservations it logs the pages the
        reservation took out of the free and evictable pages of every cache
        level, per pool group: what one reserved prefix pins on this stage,
        which differs between stages by their layer mix.
        """
        agreement = self._pp_stage_agree
        diag = self._pp_ctx_diag
        held = (getattr(req, RESERVED_DEPTH_ATTR, None)
                if diag is not None else None)
        pages = getattr(self.kv_cache_manager, "available_pages_per_level",
                        None)
        before = (pages() if pages is not None
                  and agreement.num_pin_logs < MAX_LOGGED_PINS else None)
        depth = self.scheduler.reserve_first_context_chunk(req, cap)
        fork_state = self._pp_fork_state()
        if fork_state is not None and depth is not None:
            manager = self.kv_cache_manager
            request_id = req.py_request_id
            fork_state.on_reserve(
                request_id, cap, lambda: manager.pp_fork_cell_value(request_id),
                lambda fork: manager.pp_apply_fork_point(req, fork))
        if diag is not None:
            diag.reservation_claimed(held, depth)
        if before is None or depth is None:
            return depth
        after = pages()
        agreement.num_pin_logs += 1
        pinned = [[b - a for b, a in zip(level_before, level_after)]
                  for level_before, level_after in zip(before, after)]
        num_held = sum(1 for other in self.active_requests
                       if getattr(other, RESERVED_DEPTH_ATTR, None) is not None)
        logger.info(
            f"PP stage agreement: reservation pins {sum(pinned[-1])} last-tier "
            f"page(s) on stage {self.dist.pp_rank} (request {req.py_request_id}, "
            f"depth {depth}, prompt {req.prompt_len} tokens; pinned per cache "
            f"level and pool group {pinned}; available after {after}; "
            f"{num_held} reservation(s) held on this stage).")
        return depth

    def _pp_fork_state(self):
        """``TLLM_PP_STAGE_AGREE_FORK_COHERENT=1`` (pp_fork_coherent.py): this
        rank's coherent fork-anchor state, or None. Built on first use; needs
        the stage agreement and a KV cache manager V2 that keeps fork cells
        (``TRTLLM_KV_SWA_FORK_ANCHOR=1``)."""
        state = getattr(self, "_pp_fork_coh", _PP_FORK_UNSET)
        if state is _PP_FORK_UNSET:
            state = None
            if fork_coherent_requested():
                if (getattr(self, "_pp_stage_agree", None) is not None
                        and self._is_kv_manager_v2
                        and getattr(self.kv_cache_manager, "_pp_fork_cells",
                                    None) is not None):
                    state = ForkCoherence.from_env(self.dist.pp_rank)
                else:
                    logger.warning(
                        f"{FORK_COHERENT_ENV}=1 is ignored: it needs "
                        "TLLM_PP_STAGE_AGREE=1, KV cache manager V2 and "
                        "TRTLLM_KV_SWA_FORK_ANCHOR=1 with SWA endpoint rewind.")
            self._pp_fork_coh = state
        return state

    def _pp_stage_agree_release(self, req) -> None:
        """Drop the stage-agreement reservation a waiting first chunk holds here."""
        if self._pp_ctx_diag is not None:
            self._pp_ctx_diag.reservation_released(
                getattr(req, RESERVED_DEPTH_ATTR, None))
        self.scheduler.release_context_admission(req)
        set_reserved_depth(req, None)

    def _pp_stage_agree_check_admitted(self, scheduled_batch) -> None:
        """First rank: keep only first chunks admitted at the depth every stage confirmed.

        A first chunk whose claim landed elsewhere -- its reservation was
        released by an earlier failed admission and the fresh claim found
        another depth -- leaves the batch and is agreed again; the followers
        still hold their reservations and re-claim on the next proposal. Logs
        the first few admitted chunks on which the stages disagreed;
        ``_pp_stage_agree_drain`` logs the totals.
        """
        agreement = self._pp_stage_agree
        if not agreement.reuse_enabled:
            return
        self._pp_stage_agree_undo_off_depth(scheduled_batch)
        self._pp_stage_agree_relieve(scheduled_batch)
        if self._pp_agree_early is not None:
            self._pp_agree_early_note_batch(scheduled_batch)

    def _pp_agree_early_note_batch(self, scheduled_batch) -> None:
        """Early accept, log-only: admitted first chunks' holds and the pass's token fill
        while other first chunks waited."""
        early = self._pp_agree_early
        iteration = self._pp_stage_agree.iteration - 1
        in_batch = set()
        tokens = 0
        for req in scheduled_batch.context_requests:
            in_batch.add(req.py_request_id)
            tokens += int(getattr(req, "context_chunk_size", 0) or 0)
            if is_waiting_first_chunk(req):
                early.note_admitted(iteration, req.py_request_id)
        tokens += len(scheduled_batch.generation_requests)
        queued = any(
            is_waiting_first_chunk(req) and req.py_request_id not in in_batch
            for req in self.active_requests)
        early.note_batch(tokens, int(self.max_num_tokens or 0), queued)

    def _pp_stage_agree_undo_off_depth(self, scheduled_batch) -> None:
        """First rank: take first chunks admitted off the confirmed depth out of the batch."""
        agreement = self._pp_stage_agree
        undone = []
        for req in scheduled_batch.context_requests:
            if not is_waiting_first_chunk(req):
                continue
            keep, line = agreement.check_admitted(
                req.py_request_id, req.context_current_position,
                req.context_current_position + req.context_chunk_size
                >= req.prompt_len)
            if line is not None:
                logger.info(line)
            if keep:
                set_reserved_depth(req, None)
            else:
                undone.append(req)
        if not undone:
            return
        for req in undone:
            logger.warning(
                f"PP stage agreement: the first rank claimed request "
                f"{req.py_request_id} at position {req.context_current_position}"
                f", not at the depth every stage confirmed; it leaves this "
                "batch and is agreed again.")
            self.scheduler.release_context_admission(req)
            set_reserved_depth(req, None)
        scheduled_batch.reset_context_requests([
            req for req in scheduled_batch.context_requests
            if all(req is not other for other in undone)
        ])

    def _pp_stage_agree_relieve(self, scheduled_batch) -> None:
        """First rank: give reservations back when its pass was under page pressure.

        Pressure is a pass that scheduled nothing while the KV pool refused
        pages, or one that preempted or paused a request
        (``PPStageAgreement.relieve``). The reservations given back are released
        here; the schedule message tells the followers to drop theirs.
        """
        agreement = self._pp_stage_agree
        waiting = {}
        refused = set()
        others = False
        for req in self.active_requests:
            if is_waiting_first_chunk(req):
                waiting[req.py_request_id] = req
                if getattr(req, "py_pp_page_refused", False):
                    req.py_pp_page_refused = False
                    refused.add(req.py_request_id)
            elif (is_waiting_context(req)
                  or getattr(req, "is_generation_in_progress_state", False)):
                others = True
        progressed = bool(scheduled_batch.context_requests
                          or scheduled_batch.generation_requests
                          or getattr(scheduled_batch, "encoder_requests", None))
        # A pass whose first chunks the admission back-pressure held back for
        # lack of room on a follower counts as refused too: the reservations
        # given back may be what fills that follower. Pages held by KV
        # transfers, connector loads or a deferred preemption come back when
        # those land, so such a pass is not stalled (as for the scheduler's
        # deadlock check).
        stalled = not progressed and bool(
            refused or self.scheduler.context_pages_refused_last_pass()
            or self._pp_admission_blocked
        ) and not self.scheduler.pages_return_pending(self.active_requests)
        preempted = bool(
            getattr(scheduled_batch, "paused_requests", None)
            or getattr(scheduled_batch, "recompute_paused_requests", None))
        given_back = agreement.relieve(
            stalled or preempted, stalled, refused, others, lambda request_id:
            self._pp_stage_agree_release(waiting[request_id]))
        if given_back and agreement.num_pressure_passes <= MAX_LOGGED_DISAGREEMENTS:
            logger.info(
                f"PP stage agreement: KV page pressure on the first rank "
                f"({'stalled pass' if stalled else 'preemption'}); gave back "
                f"the reservation(s) of request(s) {sorted(given_back)}, "
                f"reservation bound now {agreement.budget}.")

    def _pp_stage_agree_drain(self) -> None:
        """Match the reports still in flight when the PP loop ends."""
        agreement = self._pp_stage_agree
        admission = self._pp_admission
        if not agreement.reuse_enabled and admission is None:
            return
        if self.dist.rank == 0:
            early = self._pp_agree_early
            first = agreement.iteration - agreement.reports_in_flight()
            for iteration in range(first, agreement.iteration):
                for stage in agreement.follower_stages:
                    if early is not None:
                        # Early accept: buffered reports first (MPI order), then the
                        # stock blocking receive.
                        report, accepted = early.take_due(stage, iteration)
                        if agreement.reuse_enabled and not accepted:
                            agreement.accept(stage, report, iteration)
                        continue
                    report = self.dist.recv_object(stage,
                                                   PPCommTag.STAGE_REUSE_REPORT)
                    if agreement.reuse_enabled:
                        agreement.accept(stage, report, iteration)
            if early is not None:
                early.maybe_log(logger.info, final=True)
            if agreement.reuse_enabled:
                logger.info(agreement.summary())
            if admission is not None:
                logger.info(admission.summary())
        else:
            while agreement.pending_sends:
                agreement.pending_sends.popleft().wait()
            if self._pp_follower_early_release:
                logger.info(agreement.follower_summary())
            if admission is not None:
                logger.info(
                    f"PP admission back-pressure: PP stage {self.dist.pp_rank} "
                    f"built {self._pp_admission_num_snapshots} KV pool "
                    f"snapshot(s) in "
                    f"{self._pp_admission_snapshot_seconds * 1e3:.1f} ms of host "
                    "time.")

    def _schedulable_active_requests(self):
        """Active requests for the first rank's scheduler pass.

        Leaves out the first chunks the PP stage agreement holds until every
        stage has confirmed one reuse depth, those the admission back-pressure
        holds, and, with the opt-in store admission gate, those whose store
        reads have not landed; all requests otherwise.
        """
        if self._defer_gen_init_this_pass:
            # Admitted by the post-launch pass.
            init_state = LlmRequestState.DISAGG_GENERATION_INIT
            return [
                req for req in self.active_requests if req.state != init_state
            ]
        held = self._pp_stage_agree_held
        if self._pp_admission_held:
            held = held | self._pp_admission_held
        if self._round_trip_held:
            held = held | self._round_trip_held
        if self._store_admit_gate is not None and self.dist.rank == 0:
            store_held = self._store_admit_hold(held)
            if store_held:
                held = held | store_held
        if not held:
            return self.active_requests
        return [
            req for req in self.active_requests if req.py_request_id not in held
        ]

    def _pp_stage_agree_local_requests(self, scheduled_batch):
        """Active requests for a follower's own scheduler pass (stage agreement).

        Leaves out every waiting context request; the pass keeps the
        generation, disagg generation-init and encoder requests. Every context
        chunk the first rank scheduled is adopted at the first rank's position
        and size (``_pp_adopt_leader_schedule``): a first chunk from this
        stage's reservation (``adopt_first_context_chunk``), a later chunk by
        ``adopt_context_chunk``. A local pass that saw them would size them
        itself: it never sees the waiting first chunks (they must not be
        admitted locally, and a failed local admission would drop a
        reservation), so it can give a started prompt the token budget the
        first rank split with a first chunk, and the adoption keeps that larger
        allocation (a resize only grows), leaving the stage short of pages the
        first rank had. Without them each context request's allocation on this
        stage covers exactly the chunks the first rank scheduled.
        """
        del scheduled_batch  # every context chunk is adopted
        return [
            req for req in self.active_requests if not is_waiting_context(req)
        ]

    def _pp_no_retry_note(self, stage_agree: bool) -> str:
        """What a follower that cannot allocate the first rank's chunk reports, and
        why it does not wait.

        With the stage agreement every stage runs the same chunks from the same
        reused prefix, and the follower's own pass allocates no context chunk
        (``_pp_stage_agree_local_requests``), so the shortfall is this stage's
        room, not a different schedule: a smaller pool, more pages per token
        for this stage's layer mix, or reserved prefixes that pin more pages
        here than on the first rank. The note names the reservations this rank
        holds.

        Its pages free up only when finished context transfers are reaped. With
        the stock transceiver, reaping (``reap_context_sends``) runs its
        PP-group consensus, a collective the other ranks enter only from their
        own executed-batch handling: one rank looping on it alone
        desynchronizes the PP group (a middle stage deadlocks it). With
        ``TLLM_PP_DISAGG_LAGGED_CONSENSUS=1`` reaping is rank-local and releases
        nothing (releases come from the lagged step), so waiting would not help
        either.
        """
        if not stage_agree:
            return ""
        num_reserved = sum(
            1 for req in self.active_requests
            if getattr(req, RESERVED_DEPTH_ATTR, None) is not None)
        return (
            f" ({PP_STAGE_AGREE_ENV}=1: every stage runs the same chunks from "
            "the same reused prefix, so this stage has less free room than the "
            "first rank had: a smaller KV pool, a layer mix that needs more "
            "pages per token, or reserved prefixes that pin more pages here; "
            f"this rank holds {num_reserved} stage-agreement reservation(s). "
            "This rank does not retry by reaping context transfers, which "
            "would not free pages here in time.)")

    def _pp_leader_admission_order(self) -> Optional[List[int]]:
        """First rank: the order its last scheduler pass allocated context chunks in.

        ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1`` only; None otherwise. Taken once:
        the next pass records its own.
        """
        if not getattr(self, "_pp_adopt_in_admission_order", False):
            return None
        order = getattr(self.scheduler, "last_context_admission_order", None)
        self.scheduler.last_context_admission_order = None
        return order

    def _pp_context_adoption_order(self, scheduled_batch: ScheduledRequests):
        """The batch's context requests in the order this rank adopts their chunks.

        The batch order, unless the first rank sent its allocation order
        (``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1``). The batch order lists non-last
        chunks before last chunks, while the first rank's pass allocates them
        in its admission order (shortest prefill first, say: a reserved first
        chunk with a short remainder before the started prompt that takes the
        rest of the token budget). Allocating in another order changes no
        page count in total, but a KV cache resume is refused once the pool's
        utilization is above ``max_util_for_resume``, not when the pages run
        out: a follower that grows the started prompt first can be refused the
        resume the first rank was granted.
        """
        context_requests = list(scheduled_batch.context_requests)
        order = getattr(scheduled_batch, "leader_context_admission_order", None)
        if order is None:
            return context_requests
        index = {request_id: i for i, request_id in enumerate(order)}
        return sorted(context_requests,
                      key=lambda req: index.get(req.request_id, len(index)))

    def _pp_adopt_failure_detail(self, scheduled_batch: ScheduledRequests,
                                 req) -> str:
        """What a follower reports about its KV pool when it cannot adopt a chunk.

        ``TLLM_PP_ADOPT_IN_ADMISSION_ORDER=1`` or
        ``TLLM_PP_FOLLOWER_EARLY_RELEASE=1`` only (empty otherwise): the order
        the chunks were adopted in and this rank's pool state
        (``KVCacheManagerV2.admission_state``), which tells a refused resume
        (utilization above ``max_util_for_resume``) from pages that ran out;
        then the reservations this rank still holds deeper than the message
        proposes for them (none once they were applied before the adoption),
        and those it released or lowered before the adoption.
        """
        if not (getattr(self, "_pp_adopt_in_admission_order", False)
                or getattr(self, "_pp_follower_early_release", False)):
            return ""
        order = getattr(scheduled_batch, "leader_context_admission_order", None)
        state = getattr(self.kv_cache_manager, "admission_state", None)
        detail = (" [adoption order: " +
                  ("first rank's allocation order " +
                   str(order) if order is not None else "batch order") + "]")
        if state is not None:
            detail += f" [{state(req)}]"
        proposals = getattr(scheduled_batch, "leader_reuse_proposals",
                            None) or {}
        active_by_id = {
            other.py_request_id: other
            for other in self.active_requests
        }
        deeper = {}
        for request_id, depth in proposals.items():
            other = active_by_id.get(request_id)
            held = (getattr(other, RESERVED_DEPTH_ATTR, None)
                    if other is not None else None)
            if held is not None and (depth is None or depth < held):
                deeper[request_id] = (held, depth)
        detail += (" [reservations held deeper than this message's proposal: "
                   f"{deeper}; early-released this iteration: "
                   f"{getattr(self, '_pp_early_released', None) or {}}]")
        return detail

    def _pp_adopt_leader_schedule(self, scheduled_batch: ScheduledRequests,
                                  local_scheduler_output) -> None:
        """Make a non-first PP rank run exactly the batch the first rank scheduled.

        This rank forwards the batch received from the first rank, but its own
        scheduler pass (``local_scheduler_output``) is what sizes each context
        chunk and, with KV cache manager V2, allocates the KV pages. That pass
        sees this rank's KV pool, which differs from the first rank's whenever
        the stages hold different layers (sliding-window versus full
        attention, uneven partitions), so it can refuse, defer or resize a
        request the first rank scheduled, and admit one it did not. The
        forward then ran the request with whatever chunk size the local pass
        left -- a refused first chunk is rewound to the whole prompt -- and,
        under V2, without its pages.

        Every request on which the two passes agree is left untouched, so a
        rank whose pass reproduces the first rank's batch changes no state here.

        Opt-in: this does nothing unless the first rank sent its chunks, which
        it does only with ``TLLM_PP_ADOPT_LEADER_SCHEDULE=1`` or
        ``TLLM_PP_STAGE_AGREE=1`` (``pp_adopt_leader_schedule_enabled``).

        With ``TLLM_PP_STAGE_AGREE=1`` (``pp_stage_agree.py``) a chunk counts as
        agreed only when its position matches too: a first chunk the first rank
        admitted is adopted from this stage's reservation at the depth every
        stage confirmed, and any other chunk at another position raises. Without it, a chunk of the same
        size is not checked, so a stage that reused a different prefix runs the
        chunk at its own position.
        """
        leader_chunks = scheduled_batch.leader_context_chunks
        if leader_chunks is None:
            return
        stage_agree = self._pp_stage_agree is not None
        leader_first_chunks = (scheduled_batch.leader_first_context_chunks
                               or set())
        local_context = {
            req.request_id: req
            for req in local_scheduler_output.context_requests
        }
        local_generation = {
            req.request_id
            for req in local_scheduler_output.generation_requests
        }
        if self._is_kv_manager_v2:
            # Only the V2 scheduler allocates while scheduling (V1 sizes the
            # cache from the batch in prepare_resources). Undo what the local
            # pass allocated for requests outside the batch first, as the first
            # rank never allocated it, so the batch's requests can use the pages.
            leader_generation = {
                req.request_id
                for req in scheduled_batch.generation_requests
            }
            for req in local_scheduler_output.generation_requests:
                if req.request_id not in leader_generation:
                    self.kv_cache_manager.revert_allocate_generation(req)
                    if self.enable_joint_kv_cache_reuse:
                        self.draft_kv_cache_manager.revert_allocate_generation(
                            req)
            for req in local_context.values():
                if req.request_id in leader_chunks:
                    position, chunk_size = leader_chunks[req.request_id]
                    if not req.is_first_context_chunk and not (
                            req.context_chunk_size == chunk_size and
                        (not stage_agree
                         or req.context_current_position == position)):
                        # The local pass sized this started prompt's chunk
                        # differently, so the loop below adopts it. Its local
                        # growth is undone first, before any chunk is adopted:
                        # the adoption only grows the cache, and a larger local
                        # chunk would keep pages the first rank gave to other
                        # requests of the batch.
                        self._revert_ctx_alloc([req])
                    continue
                if req.is_first_context_chunk:
                    self.scheduler.release_context_admission(req)
                else:
                    self._revert_ctx_alloc([req])
        for req in self._pp_context_adoption_order(scheduled_batch):
            position, chunk_size = leader_chunks[req.request_id]
            if (req.request_id in local_context
                    and req.context_chunk_size == chunk_size and
                (not stage_agree or req.context_current_position == position)):
                continue
            if (stage_agree and req.request_id in getattr(
                    scheduled_batch, "pp_opt_chunks", ())):
                # Optimistic admission: admitted without an
                # agreement round; claim here, poison if this stage falls short.
                adopted = self._pp_opt_adopt_first(req, position, chunk_size)
            elif stage_agree and req.request_id in leader_first_chunks:
                # The first rank admitted this first chunk at the depth every
                # stage confirmed: resume this stage's reservation there.
                adopted = self.scheduler.adopt_first_context_chunk(
                    req, position, chunk_size)
            else:
                if req.context_current_position != position:
                    raise RuntimeError(
                        f"PP rank {self.dist.pp_rank}: context request "
                        f"{req.request_id} is at position "
                        f"{req.context_current_position}, but the first PP rank "
                        f"scheduled its chunk from position {position}.")
                logger.debug(
                    f"PP rank {self.dist.pp_rank}: adopting the first rank's "
                    f"{chunk_size}-token context chunk of request "
                    f"{req.request_id}; the local pass "
                    f"{'sized it ' + str(req.context_chunk_size) if req.request_id in local_context else 'did not schedule it'}"
                )
                adopted = self.scheduler.adopt_context_chunk(req, chunk_size)
            if not adopted:
                raise RuntimeError(
                    f"PP rank {self.dist.pp_rank}: cannot allocate KV cache "
                    f"for the {chunk_size}-token context chunk of request "
                    f"{req.request_id} that the first PP rank scheduled; "
                    "increase this rank's KV cache size." +
                    self._pp_no_retry_note(stage_agree) +
                    self._pp_admission_failure_note() +
                    self._pp_adopt_failure_detail(scheduled_batch, req))
        if stage_agree:
            for req in scheduled_batch.context_requests:
                local_chunk = (req.context_current_position,
                               req.context_chunk_size)
                if local_chunk != tuple(leader_chunks[req.request_id]):
                    raise RuntimeError(
                        f"PP rank {self.dist.pp_rank}: context request "
                        f"{req.request_id} would run tokens "
                        f"[{local_chunk[0]}, {sum(local_chunk)}) but the first "
                        "PP rank ran "
                        f"[{leader_chunks[req.request_id][0]}, "
                        f"{sum(leader_chunks[req.request_id])}).")
        if not self._is_kv_manager_v2:
            return
        for req in scheduled_batch.generation_requests:
            if req.request_id in local_generation:
                continue
            if not self.scheduler.adopt_generation_step(req):
                raise RuntimeError(
                    f"PP rank {self.dist.pp_rank}: cannot allocate KV cache "
                    f"for the generation step of request {req.request_id} "
                    "that the first PP rank scheduled; increase this rank's "
                    "KV cache size.")

    def _executor_loop_pp(self):
        logger.debug(f"Starting executor loop for pp_rank {self.dist.pp_rank}")
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        microbatch_id = 0
        with self._profiler() as profile_step, self.hang_detector:
            iter_start_time = time.time()
            iter_stats = None
            while True:
                self.hang_detector.checkpoint()
                self._arm_native_watchdog()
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
                self._poll_gen_transfers()

                iter_stats = self._init_iter_stats_if_sampled(len(new_requests))

                self._acquire_adp_pad_reserve()
                self._pad_attention_dp_dummy_request()

                self._prefetch_store_pages_for_context_requests()

                if self._pp_disagg_lag is not None:
                    # Lagged agreement on KV sends and terminations in place of
                    # the transceiver's PP-group collectives. Before the stage
                    # agreement: this step promotes the generation-first
                    # requests whose peers are ready, and the exchange must see
                    # them to hold their first chunks until every stage agreed.
                    self._pp_disagg_lag.step()

                if self._kv_round_trip is not None:
                    # After the lagged agreement (which carries its release
                    # ordinals) and before the stage agreement, which must not
                    # reserve the first chunks it holds.
                    self._round_trip_step()

                if self._subagent_idle_drop_on:
                    # After the fetch, so new requests count as busy, and
                    # before the exchange: the first rank demotes the idle
                    # child chains, whose keys ride this pass's schedule.
                    self._subagent_idle_decide()

                if self._longchain_protect_on:
                    # After the fetch, so new requests count as busy, and
                    # before the exchange: every rank checks the host floor,
                    # and the first rank pins and releases long idle chains,
                    # whose operations ride this pass's schedule.
                    self._longchain_protect_step()

                if self._pp_stage_agree is not None:
                    # The first rank reads the followers' answers so far and
                    # holds every first chunk whose depth is not confirmed.
                    self._pp_stage_agree_exchange()

                # Stage 0: first PP rank schedules requests and propagates the result to all other PP ranks.
                (scheduled_batch, fitting_disagg_gen_init_requests, _,
                 _) = self._pp_schedule_and_propagate(microbatch_id)
                if self.dist.rank != 0:
                    if self._subagent_idle_drop_on:
                        # Demote what the first rank demoted at this pass.
                        self._subagent_idle_apply(scheduled_batch)
                    if self._longchain_protect_on:
                        # Apply what the first rank applied at this pass.
                        self._longchain_apply(scheduled_batch)
                    if self._pp_follower_early_release:
                        # Release what the first rank released before its
                        # pass, so this rank's checks and adoption see it too.
                        self._pp_stage_agree_early_release(scheduled_batch)
                    # Retry until current rank can run first PP's schedule result.
                    self._pp_retry_until_can_schedule(scheduled_batch)
                    # Run scheduler locally because scheduler may change llm requests' state.
                    if hasattr(self.kv_cache_manager,
                               "prepare_expect_snapshot_points"):
                        self.kv_cache_manager.prepare_expect_snapshot_points(
                            self.active_requests)
                    local_active_requests = self.active_requests
                    if self._pp_stage_agree is not None:
                        local_active_requests = self._pp_stage_agree_local_requests(
                            scheduled_batch)
                    local_scheduler_output = self.scheduler.schedule_request(
                        local_active_requests, self.inflight_req_ids)
                    local_disagg_candidates = getattr(
                        local_scheduler_output,
                        "fitting_disagg_gen_init_requests", [])
                    self.disagg.revert_deferred_gen_init(
                        local_disagg_candidates,
                        fitting_disagg_gen_init_requests)
                    self._pp_adopt_leader_schedule(scheduled_batch,
                                                   local_scheduler_output)
                    if self._pp_stage_agree is not None:
                        # Claim the proposed depths and report them.
                        self._pp_stage_agree_answer(scheduled_batch)
                    if (self._pp_opt is not None and self._pp_early_kv
                            and scheduled_batch.pp_opt_chunks):
                        # Before any forward of this batch can publish KV.
                        self._pp_opt_chain(scheduled_batch)

                if self._pp_ctx_diag is not None:
                    self._pp_ctx_diag_step(scheduled_batch)

                if (self._mm_encoder_item_scheduling_enabled
                        and scheduled_batch.scheduled_mm_encoder_items):
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                    self._pause_recompute_paused_requests(scheduled_batch)

                # For requests that are fitting disagg gen init, also prepare resources for KV cache manager
                if fitting_disagg_gen_init_requests:
                    self._gen_receive_admitted = True
                self.disagg.receive_gen_init(fitting_disagg_gen_init_requests)
                self.disagg.poll_progress_when_idle()

                self.num_scheduled_requests = scheduled_batch.batch_size
                self.num_dummy_requests = sum(
                    1 for r in scheduled_batch.all_requests()
                    if r.is_attention_dp_dummy)
                self.num_unscheduled_requests = (len(self.active_requests) -
                                                 scheduled_batch.batch_size)
                if self._lease_load_sinks:
                    self._note_lease_load()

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
                    self._revert_gen_alloc(scheduled_batch)
                if not can_queue:
                    logger.debug(
                        f"microbatch {microbatch_id} cannot be queued, skipping"
                    )
                    self.micro_batches[microbatch_id] = None
                else:
                    logger.debug(f"microbatch {microbatch_id} can be queued")

                    if not self.pp_async_broadcast_sample_state:
                        # Drain the relay isends whose recv is due before this
                        # forward: rendezvous sends need this rank to keep
                        # entering MPI, and a forward blocked in a native call
                        # would starve the receiving rank.
                        diag = self._pp_ctx_diag
                        wait_start = (time.perf_counter()
                                      if diag is not None else 0.0)
                        self._drain_relay_sends_before_forward(microbatch_id)
                        if diag is not None:
                            diag.relay_drain_waited(time.perf_counter() -
                                                    wait_start)

                    self._add_inflight_ids(scheduled_batch)

                    self._prepare_disagg_gen_transmission_complete(
                        scheduled_batch)

                    self._handle_dynamic_draft_len(scheduled_batch)

                    self._maybe_record_hang_diagnostic_phase(
                        "preparing_resources", scheduled_batch)
                    self.resource_manager.prepare_resources(scheduled_batch)
                    self._l1_scheduling_gate(False)

                    # The generation requests that do not have batch_idx
                    # need to be in front of the batch due to the assumptions
                    # made in model_engine.py::_forward_step. This is only important
                    # for disaggregated serving. For non-disaggregated serving,
                    # the generation requests always have batch_idx.
                    scheduled_batch.generation_requests = sorted(  # stable sort
                        scheduled_batch.generation_requests,
                        key=lambda req: int(req.py_batch_idx is not None),
                    )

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

                    # Chunk ends before the forward step advances the cursors.
                    context_chunk_ends = None
                    if self._pp_stage_agree is not None:
                        context_chunk_ends = {
                            req.py_request_id:
                            req.context_current_position +
                            req.context_chunk_size
                            for req in scheduled_batch.context_requests
                        }

                    # Stage 1.1: Async forward (all ranks) and decoding pass (last rank only)
                    # Per-iteration step[...] scope. Appears in Kineto traces
                    # under the user_annotation / gpu_user_annotation
                    # categories so trtllm-serve /start_profile output exposes
                    # per-iteration boundaries to downstream trace viewers.
                    # Elided entirely when no profile window is active.
                    if not self.dist.is_last_pp_rank:
                        with torch.cuda.nvtx.range(
                                f"_forward_step_inter_pp pp_rank {self.dist.pp_rank}"
                        ), self._step_scope(scheduled_batch):
                            sample_state = self._forward_step_inter_pp(
                                scheduled_batch, gpu_forward_start,
                                gpu_forward_end)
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
                                    scheduled_batch)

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

                            guided_decoder_failed_requests = None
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
                                    name: tensor.clone()
                                    for name, tensor in batch_outputs.items()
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

                            # Handle guided decoder errors after _sample_async to avoid state conflicts.
                            # If called before, failed requests would be marked as GENERATION_COMPLETE,
                            # causing _sample_async to fail when accessing context_chunk_size property.
                            self._handle_guided_decoder_errors(
                                scheduled_batch, guided_decoder_failed_requests)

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
                        microbatch_id=microbatch_id,
                        context_chunk_ends=context_chunk_ends,
                    )

                    self.micro_batches[microbatch_id] = batch_state
                    if self._pp_early_kv:
                        self._pp_early_kv_track(batch_state)

                if self._kv_onboard_ahead is not False:
                    # After this iteration's forward is queued: move the held
                    # prefixes of the oldest waiting first chunks onto the GPU,
                    # so their admission does not wait for the copies.
                    self._kv_onboard_ahead_step()

                # Stage 1.2: Sync sampler for previous microbatch to start new sample state comm chain.
                # For last PP rank, we must synchronize the previous batch
                # since we need to broadcast its sample state soon afterwards in the same iteration.
                # For other PP ranks, we can delay the synchronization if the current batch cannot be queued.
                previous_batch = self.previous_batch
                if can_queue:
                    self.previous_batch = batch_state
                lookahead = self._pp_host_lookahead
                if lookahead is not None:
                    # Non-last stage with TLLM_PP_ASYNC_DEPTH > 1: synchronize
                    # only the micro-batches beyond the run-ahead depth, so
                    # the host can queue several forwards ahead of the device.
                    if can_queue:
                        for due_batch in lookahead.launched(batch_state):
                            self._sync_sampler_event(due_batch)
                elif self._pp_last_rank_async_depth > 1:
                    # Last stage with TLLM_PP_ASYNC_DEPTH > 1: each micro-batch
                    # is synchronized right before its relay in stage 2.
                    pass
                elif (self.dist.is_last_pp_rank
                      or can_queue) and previous_batch is not None:
                    self._sync_sampler_event(previous_batch)

                if self._pp_early_kv:
                    # After this stage's sampler sync: publish the KV of every
                    # tracked micro-batch whose forward finished here.
                    self._pp_early_kv_poll()

                # Stage 2: Enqueue sample state for executed batch to ring broadcast it in background thread asynchronously.
                # send/recv chain: (pp_size - 1) -> 0 -> 1 -> ... -> (pp_size - 2)
                # intermediate ranks: send/recv sample state for next microbatch to allow overlap
                lag = relay_lag(self.dist.pp_size, self.num_micro_batches,
                                self.pp_async_broadcast_sample_state)
                if self._pp_last_rank_async_depth > 1:
                    offset = executed_microbatch_offset(
                        True,
                        lag,
                        last_rank_depth=self._pp_last_rank_async_depth)
                else:
                    offset = executed_microbatch_offset(
                        self.dist.is_last_pp_rank, lag)
                executed_microbatch_id = (microbatch_id +
                                          offset) % self.num_micro_batches
                executed_batch = self.micro_batches[executed_microbatch_id]
                if executed_batch is not None:
                    if self._pp_last_rank_async_depth > 1:
                        self._sync_sampler_event(executed_batch)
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
                self._progress_disagg_when_idle(executed_batch_num)
                self._progress_recompute_pause_termination_if_idle(
                    executed_batch_num)

                # Stage 3.4: Rebalance the KV pools once the drain started at
                # the top of some earlier iteration has emptied the ring.
                if self._is_kv_manager_v2:
                    self._maybe_finish_pp_rebalance()

                if not can_queue and self._pp_ring_is_drained():
                    self.disagg.pace_idle()

                # Stage 4: March forward in microbatch slots
                microbatch_id = (microbatch_id + 1) % self.num_micro_batches
                self.iter_counter += 1

            if self._pp_stage_agree is not None:
                self._pp_stage_agree_drain()
            if self._pp_opt is not None:
                while self._pp_opt_chain_sends:
                    self._pp_opt_chain_sends.popleft().wait()
                self._pp_opt.maybe_log(logger.info, final=True)
            if self._pp_ctx_diag is not None:
                logger.info(
                    self._pp_ctx_diag.line("final", self._pp_ctx_diag_queue()))
            if self._pp_disagg_lag is not None:
                self._pp_disagg_lag.drain()
            if self._pp_early_kv:
                self._pp_early_kv_log(final=True)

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
                        active_control_id = getattr(self, "_active_control_id",
                                                    None)
                        if op_id is None:
                            release_control_request = False
                        else:
                            if (not self.control_request_barrier.is_set()
                                    or active_control_id != op_id):
                                self._record_sleep_wakeup_abort(
                                    op_id, error_msg)
                                release_control_request = False
                            abort_acknowledged = True
                        logger.warning(f"Sleep/wakeup listener: {error_msg}")
                    elif action in (_SleepWakeupAction.PREPARE,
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
                            torch.cuda.synchronize()
                            if action == _SleepWakeupAction.PREPARE:
                                # Prepared means this rank is quiesced and
                                # ready to commit, but VMM state is unchanged.
                                has_mnnvl_resources = (
                                    self._has_mnnvl_checkpoint_resources(tags))
                                release_control_request = False
                            elif target_action == _SleepWakeupAction.SLEEP:
                                self._run_mnnvl_checkpoint_resources(
                                    target_action, tags)
                                release_with_tag(*tags)
                                torch.cuda.synchronize()
                                gc.collect()
                                torch.cuda.empty_cache()
                            elif target_action == _SleepWakeupAction.WAKEUP:
                                materialize_with_tag(*tags)
                                torch.cuda.synchronize()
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
                except (KeyError, TypeError, ValueError, RuntimeError,
                        TimeoutError, torch.OutOfMemoryError) as exc:
                    error_msg = (f"rank {self.dist.rank} '{action}' failed: "
                                 f"{exc}\n{traceback.format_exc()}")
                    logger.error(f"Sleep/wakeup listener: {error_msg}")
                finally:
                    # Always ACK so rank-0 does not deadlock; carry error
                    # details so rank-0 can raise after all ranks respond.
                    # If an exception bypassed the narrow except above (e.g.,
                    # MemoryError, SystemError), detect it via sys.exc_info()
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
                    self._sleep_wakeup_comm.send(
                        ack,
                        dest=0,
                        tag=_SleepWakeupTag.ACK,
                    )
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
        diag = self._pp_ctx_diag

        # What this rank relays: the received object, forwarded unchanged, or
        # (last rank) its own host state, compacted when opted in.
        wire = None
        if not self.dist.is_last_pp_rank:
            # Receive tokens from previous pp rank (w.r.t model forward direction)
            wait_start = time.perf_counter() if diag is not None else 0.0
            with nvtx_range("recv_sample_state"):
                wire, py_result_diffs = self.dist.recv_object(
                    src=self.dist.prev_pp_rank,
                    tag=tag,
                )
            if diag is not None:
                diag.relay_recv_waited(time.perf_counter() - wait_start)
            # A compact wire (pp_spec_relay.py) is decoded whatever this
            # rank's own setting, so mixed settings across ranks are safe.
            sample_state.host = (expand_compact_spec_relay(wire, requests)
                                 if is_compact_spec_relay(wire) else wire)

            for request, py_result_diff in zip(requests, py_result_diffs):
                request.py_result.apply_diff(py_result_diff)

        self.executed_batch_response_queue.put(executed_batch)

        # Send tokens to next pp rank (w.r.t model forward direction)
        # Second last rank does not need to since last rank has original decoded tokens
        if not self.dist.is_second_last_pp_rank:
            py_result_diffs = []
            for request in requests:
                diff = request.py_result.get_diff()
                py_result_diffs.append(diff)
                request.py_result.reset_diff()
            if self.dist.is_last_pp_rank:
                wire = sample_state.host
                if self._pp_compact_spec_relay:
                    compact = encode_compact_spec_relay(wire, requests)
                    if compact is not None:
                        wire = compact
            if diag is not None:
                diag.relay_sent(is_compact_spec_relay(wire),
                                relay_payload_bytes(wire))
            self.wait_on_pp_send_handles(self.send_handles, microbatch_id)
            with nvtx_range("send_sample_state"):
                self.send_handles[microbatch_id] = self.dist.isend_object(
                    (wire, py_result_diffs),
                    dest=self.dist.next_pp_rank,
                    tag=tag,
                )

    def _progress_disagg_when_idle(self, executed_batch_num: int) -> None:
        """PP loop: on a pass that handled no executed batch, run what
        ``_handle_executed_batch`` runs once per batch to end KV transfers.

        With the stage agreement or the lagged send agreement on, the first
        rank can hold every waiting first chunk while the pages it waits for
        are pinned by context sends that never finish (their generation peer
        is gone). Nothing then runs, so the transfer timeout must be checked
        on idle passes too, or those pages never come back. Flagging is
        rank-local; the cancel follows on a later pass (the lagged step's
        release or ``poll_progress_when_idle``) and is retried while a write
        is still in flight.

        The termination call matters only with the stage agreement alone:
        the stock vote ring then frees the cancelled requests, and it needs
        idle passes to advance. Every rank takes this branch on the same pass
        (``executed_batch_num`` is the count the first rank broadcast), so
        the ring stays matched. With the lagged send agreement the call is a
        no-op and the lagged decision frees the requests. A pending recompute
        pause drives the ring itself
        (``_progress_recompute_pause_termination_if_idle``), so it is not run
        here then.
        """
        if executed_batch_num != 0 or (self._pp_stage_agree is None
                                       and self._pp_disagg_lag is None):
            return
        self.disagg.check_transfer_timeouts(only_with_context_sends=True)
        handler = self._disagg_pp_termination_handler
        if handler is not None and not self._pending_recompute_pause_ids:
            handler.terminate_pending_requests()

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
                # Optimistic admission: poisoned first chunks leave
                # the batch before anything reads them, then restart.
                opt_aborted = (self._pp_opt_settle(executed_batch)
                               if self._pp_opt is not None else [])
                self._update_requests(executed_batch.sample_state)
                if opt_aborted:
                    self._pp_opt_restart(opt_aborted)
                if self.speculation_gate is not None:
                    self._update_batch_acceptance_rate(
                        executed_batch.scheduled_requests,
                        executed_batch.sample_state,
                        iteration_id=self.iter_counter)

                scheduled_requests = executed_batch.scheduled_requests
                # TLLM_PP_EARLY_KV_SEND: requests this follower stage already
                # published (frontier committed); empty when the knob is off.
                early_kv = (self._pp_early_kv_take(executed_batch)
                            if self._pp_early_kv else [])
                if self._is_kv_manager_v2:
                    # Finalize V2 context KV before disagg transfer/response
                    # handling can terminate the request.
                    self._update_v2_context_resources(
                        self._pp_early_kv_without(scheduled_requests, early_kv)
                        if early_kv else scheduled_requests,
                        getattr(executed_batch, "context_chunk_ends", None))
                if self.kv_cache_transceiver:
                    finished_ctx_reqs = scheduled_requests.context_requests_last_chunk
                    if early_kv:
                        self._pp_early_kv_complete(early_kv)
                        finished_ctx_reqs = [
                            req for req in finished_ctx_reqs
                            if getattr(req, "py_pp_early_kv", None) is None
                        ]
                    if self._pp_early_kv:
                        self._pp_early_kv_stats["stock"] += sum(
                            1 for req in finished_ctx_reqs
                            if req.is_context_only_request)
                    self._send_kv_async(finished_ctx_reqs)
                self._flush_pending_transfer_responses()
                self._handle_canceled_requests()

                finished_requests = self._handle_responses()
                # Complete ctx send sessions AFTER responses are created so
                # _handle_responses sees the request before it is terminated.
                self.disagg.reap_context_sends(0)
                sample_state_scheduled_requests = executed_batch.scheduled_requests
                attn_metadata = getattr(self.model_engine, 'attn_metadata',
                                        None)
                kv_cache_dtype_byte_size = getattr(self.model_engine,
                                                   'kv_cache_dtype_byte_size',
                                                   None)
                self.resource_manager.update_resources(
                    sample_state_scheduled_requests, attn_metadata,
                    kv_cache_dtype_byte_size)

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

    def _sync_sampler_event(self, batch_state: BatchStatePP) -> None:
        """PP loop: wait on the host until ``batch_state``'s forward (and sampling) finished."""
        diag = self._pp_ctx_diag
        wait_start = time.perf_counter() if diag is not None else 0.0
        with nvtx_range("sync_previous_sampler_event"):
            batch_state.sample_state.sampler_event.synchronize()
        if diag is not None:
            diag.sampler_sync_waited(time.perf_counter() - wait_start)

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
        matching recv only ``num_micro_batches - 2`` iterations later (the
        synchronous relay lags by the ring depth, ``pp_size`` unless
        TLLM_PP_RING_DEPTH deepened it), when its executed-microbatch cursor
        reaches that slot. Waiting on such a slot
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
        due_microbatch_id = last_rank_due_relay_slot(
            microbatch_id,
            relay_lag(self.dist.pp_size, self.num_micro_batches, False),
            self.num_micro_batches)
        self.wait_on_pp_send_handles(self.send_handles, due_microbatch_id)

    def _handle_dynamic_draft_len(self,
                                  scheduled_batch: ScheduledRequests) -> None:
        """Synchronize draft length and buffers before preparing resources."""
        update_draft_len(self.model_engine,
                         scheduled_batch,
                         speculation_permanently_disabled=self.
                         speculation_permanently_disabled)

    @nvtx_range("_can_queue")
    def _veto_drain_due(self, can_queue: bool) -> bool:
        """Whether the overlap loop drains its previous batch under a forward veto.

        `_can_queue` is a TP-wide verdict (an allgather of batch sizes), so a rank
        with work skips the forward whenever any rank has nothing to run, and the
        overlap loop holds that rank's previous batch -- whose forward did run --
        for the next iteration that queues. While the veto persists nothing
        releases what that batch holds: its context requests' responses, their
        KV send registration, their pages (a full pool once kept the veto up
        for ten minutes until the transfer timeout). After
        `TLLM_VETO_DRAIN_ITERS` consecutive vetoed iterations (default 0 = never)
        every rank processes its previous batch under the veto, as an empty rank
        already does. The streak follows the global verdict, so every rank
        decides alike and the response gathers stay paired. A veto shorter than
        that leaves the loop exactly as it was.
        """
        # Read with defaults: executors assembled without __init__ (the loop-transcript harness) start at none.
        if can_queue:
            self._veto_streak = 0
            return False
        self._veto_streak = getattr(self, "_veto_streak", 0) + 1
        limit = getattr(self, "_veto_drain_iters", None)
        if limit is None:
            limit = self._veto_drain_iters = veto_drain_iters_from_env()
        due = limit > 0 and self._veto_streak >= limit
        if due and self.previous_batch is not None:
            logger.warning_once(
                f"forward vetoed for {self._veto_streak} consecutive iterations (an attention-DP rank "
                f"cannot form a batch); draining the previous batch so its responses, KV sends and pages "
                f"are not held ({VETO_DRAIN_ITERS_ENV}={limit})",
                key="f3_veto_drain")
        return due

    def _can_queue(self, scheduled_batch, idle_skip: bool = False):
        """``(can_queue, can_queue_this_rank)``. ``idle_skip`` (ADP_SKIP_IDLE_FORWARD_ENV, the non-overlap loop's two
        checks): the allgathered row also carries this rank's real rows (``_real_rows``), and a fleet whose ranks
        hold none -- only padding dummies everywhere -- does not queue (``_last_all_idle``)."""

        # can_queue_this_rank is for case that the batch is not empty on this rank, but empty on other ranks
        # For bs == 1, we cannot pad dummy request to make the batch non-empty since it will cause the batch size to be 2.
        # 1 for dummy request, 1 for the yet-to-complete but not-yet-updated request.
        self._last_all_idle = False
        if self.enable_attention_dp:
            # getattr: minimal executors (test stubs, subclasses built without __init__) have no sink
            head_split = getattr(self, "_head_split", None)
            row = [scheduled_batch.batch_size]
            if idle_skip:
                row.append(PyExecutor._real_rows(scheduled_batch))
            first_split_column = len(row)
            if head_split is not None:
                # The batch this rank forwards if every rank can queue (the last call before the forward runs after the
                # KV connector took out the chunks that wait on a prefix load).
                # The kernel runs only a pure context forward: no generation request (an attention-DP gen dummy
                # included) and no dummy context request.
                ctx = scheduled_batch.context_requests
                pure = (not getattr(scheduled_batch, "generation_requests", ())
                        and not any(getattr(r, "is_dummy", False) for r in ctx))
                row += head_split_rank_row(
                    ctx, head_split, pure,
                    getattr(self, "_head_split_planner", 0))
            # getattr: stand-in executors that bind this method see stock ADP.
            group_check = getattr(self, "_adp_group_check", False)
            if group_check:
                # Attention-DP groups: every rank of a group must have scheduled the same batch (same requests,
                # same tokens); a divergence would silently corrupt the group's tensor-parallel attention.
                row.append(
                    adp_groups.batch_signature(
                        (req.py_request_id, req.get_num_tokens(0),
                         int(req.get_last_tokens(0)))
                        for req in scheduled_batch.all_requests()))
            gathered = self.dist.tp_allgather_int64(row)
            tp_batch_sizes = gathered[:, 0].tolist()
            if group_check:
                bad = adp_groups.diverged_groups(gathered[:, -1].tolist(),
                                                 self._adp_group_tp)
                if bad:
                    raise RuntimeError(
                        f"attention-DP groups {bad} scheduled different batches on their ranks "
                        f"({adp_groups.ENV}={self._adp_group_tp}); signatures {gathered[:, -1].tolist()}"
                    )
            if head_split is not None:
                self._head_split_rows = gathered[:, first_split_column:(
                    -1 if group_check else None)].tolist()
            # Kept for the forward-verdict counters (_note_forward_verdict): no second gather.
            self._last_tp_batch_sizes = tp_batch_sizes
            can_queue = 0 not in tp_batch_sizes
            if idle_skip and can_queue and max(gathered[:, 1].tolist()) == 0:
                # Every rank would forward only padding dummies: nothing real anywhere, so no forward (the veto
                # paths roll the pads back; parked loads come back through the request queue, not the forward).
                can_queue = False
                self._last_all_idle = True
            can_queue_this_rank = scheduled_batch.batch_size > 0
        else:
            can_queue = can_queue_this_rank = scheduled_batch.batch_size > 0

        return can_queue, can_queue_this_rank

    @staticmethod
    def _real_rows(scheduled_batch) -> int:
        """The requests of this rank's batch that are not padding dummies (attention-DP dummies, the padding
        reserve's, CUDA graph padding): what a forward would compute for anyone."""
        return sum(1 for r in scheduled_batch.all_requests() if not any(
            getattr(r, name, False) is True
            for name in ("is_dummy", "is_attention_dp_dummy",
                         "py_from_adp_pad_reserve")))

    def _revert_gen_alloc(self, scheduled_batch):
        """Revert KV cache capacity growth when the batch is skipped.

        With attention DP, can_queue=False means another rank has an empty
        batch so no forward pass will run.  The V2 scheduler already grew
        each generation request's KV cache capacity during scheduling;
        revert that growth so it does not accumulate across skipped
        iterations and overflow the host page-index buffer.

        Only applies to KV cache manager V2 + scheduler V2, because the V2
        scheduler allocates KV cache capacity during scheduling, before the
        can_queue check.  V1 allocates in prepare_resources() after the
        can_queue check, so no revert is needed.
        """
        self._revert_gen_alloc_of(scheduled_batch.generation_requests)

    def _revert_gen_alloc_of(self, requests) -> None:
        """``_revert_gen_alloc`` for these generation requests."""
        if self._is_kv_manager_v2:
            for req in requests:
                # The empty-batch padding dummy joins after scheduling, so its
                # capacity was never grown; reverting would shrink it.
                if getattr(req, "py_skip_gen_alloc_revert", False):
                    continue
                self.kv_cache_manager.revert_allocate_generation(req)
                if self.enable_joint_kv_cache_reuse:
                    self.draft_kv_cache_manager.revert_allocate_generation(req)

    def _guard_kv_step(self, scheduled_batch: ScheduledRequests) -> None:
        """Take out of this rank's batch every generation row whose KV allocation does not cover this step
        (``TLLM_KV_STEP_GUARD=1``; nothing otherwise).

        A generation row writes this step's ``1 + D`` tokens from position ``N - 1`` (``N`` its
        ``max_beam_num_tokens``, ``D`` its draft tokens), so its cache must hold ``N + D`` tokens. The capacity is
        read from the KV cache manager on the host, not from the device block table: the default V2 backend maps an
        unallocated page to page 0, so a short row would write into another request's page with no error; the
        verdict is the same on both table backends. Under the overlap scheduler ``N`` is the host's, at most the
        device's, so a row flagged here is short for certain.

        Runs once the batch is final and before ``_can_queue``'s allgather. A short real row stays queued: it leaves
        the batch, its capacity growth is reverted and the scheduler takes it again next iteration
        (``kv_step_short_rows``). A short padding row is dropped and rolled back as a vetoed pad is
        (``adp_pad_short``); a batch left empty goes to the fleet-wide empty-batch veto. One pass reads two integers
        per row; only short rows are touched. Not under helix or a manager whose KV compression owns the history,
        where a row's capacity is not its token count.
        """
        if not getattr(self, "_kv_step_guard", False):
            return
        gen = scheduled_batch.generation_requests
        manager = self.kv_cache_manager
        kv_cache_map = getattr(manager, "kv_cache_map", None)
        if (not gen or not isinstance(kv_cache_map, dict)
                or getattr(manager, "_has_cp_helix", False) is True or getattr(
                    manager, "kv_compression_manages_history", False) is True):
            return
        caches = list(map(kv_cache_map.get, [req.py_request_id for req in gen]))
        short = [
            i for i, (req, cache) in enumerate(zip(gen, caches))
            if cache is not None and cache.capacity < req.max_beam_num_tokens +
            len(req.py_draft_tokens or ())
        ]
        if not short:
            return
        details = [
            (gen[i].py_request_id, caches[i].capacity,
             gen[i].max_beam_num_tokens + len(gen[i].py_draft_tokens or ()))
            for i in short
        ]
        dropped = set(short)
        scheduled_batch.generation_requests = [
            req for i, req in enumerate(gen) if i not in dropped
        ]
        pads, real = [], []
        for i in short:
            req = gen[i]
            is_pad = req.is_attention_dp_dummy or getattr(
                req, "py_from_adp_pad_reserve", False) is True
            (pads if is_pad else real).append(req)
        self._revert_gen_alloc_of(real)
        for pad in pads:
            if pad is getattr(self, "_pending_adp_dummy_request", None):
                self._pending_adp_dummy_request = None
            self._roll_back_adp_dummy(pad)
        before = (getattr(self, "_kv_step_short_rows",
                          0), getattr(self, "_adp_pad_short", 0))
        self._kv_step_short_rows = before[0] + len(real)
        self._adp_pad_short = before[1] + len(pads)
        after = (self._kv_step_short_rows, self._adp_pad_short)
        if any(b == 0 < a or a // 1000 > b // 1000
               for b, a in zip(before, after)):
            logger.warning(
                f"KV step guard: kv_step_short_rows={after[0]} adp_pad_short={after[1]} -- generation rows whose KV "
                f"allocation does not cover this step's writes were taken out of the batch (this step: "
                f"(request id, capacity, tokens needed) = {details[:8]}); real rows stay queued, padding rows were "
                f"dropped")

    def _update_v2_context_resources(self,
                                     scheduled_batch,
                                     context_ends=None) -> None:
        """Commit one context frontier to target and draft caches.

        ``context_ends`` (request id -> end of the chunk the batch ran) stops the
        frontier at the handled chunks instead of the live cursors
        (TLLM_PP_STAGE_AGREE=1); None keeps the cursors.
        """
        _join_pending_page_reads(self, scheduled_batch.context_requests)
        if context_ends is None:
            self.kv_cache_manager.update_context_resources(scheduled_batch)
            if self.enable_joint_kv_cache_reuse:
                self.draft_kv_cache_manager.update_context_resources(
                    scheduled_batch)
            return
        self.kv_cache_manager.update_context_resources(
            scheduled_batch, context_ends=context_ends)
        if self.enable_joint_kv_cache_reuse:
            self.draft_kv_cache_manager.update_context_resources(
                scheduled_batch, context_ends=context_ends)

    def _finalize_adp_dummy_allocation(self, can_queue: bool) -> None:
        """Commit or roll back this iteration's tentative ADP dummy.

        Dummy allocation is rank-local, while ``can_queue`` is a TP-wide
        decision. If one rank cannot allocate its dummy, peers that succeeded
        must release theirs before retrying or the fixed dummy request ID leaks
        cache resources on every skipped iteration.

        Only paths that register a pending dummy are affected; the others leave
        ``_pending_adp_dummy_request`` unset and no-op here.
        """
        dummy_request = self._pending_adp_dummy_request
        self._pending_adp_dummy_request = None
        if dummy_request is not None and can_queue and getattr(
                dummy_request, "py_pending_load_pad", False) is True:
            self._adp_pending_load_pads = getattr(
                self, "_adp_pending_load_pads", 0) + 1  # a forwarded pad
        if dummy_request is None or can_queue:
            return
        self._roll_back_adp_dummy(dummy_request)

    def _roll_back_adp_dummy(self, dummy_request: LlmRequest) -> None:
        """Undo an attention-DP padding dummy that will not be forwarded: give back what it took and drop it from
        ``active_requests`` (``_finalize_adp_dummy_allocation``, ``_guard_kv_step``)."""
        if getattr(dummy_request, "py_from_adp_pad_reserve", False) is True:
            # Give back what this use took (a sequence slot, if resources
            # were prepared); the reserve's KV cache stays for the next pad.
            self.active_requests.remove(dummy_request)
            PyExecutor._release_adp_pad_reserve_use(self, dummy_request)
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
        self.active_requests.remove(dummy_request)

    def _revert_ctx_alloc(self, dropped_context_requests):
        """Revert V2 context KV growth for requests deferred after scheduling."""
        for req in dropped_context_requests:
            if not self.kv_cache_manager.revert_allocate_context(req):
                note_page_release("revert_freed_dropped_batch", req)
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
        if getattr(self.kv_cache_manager, "store_level", None) is not None:
            self._prefetch_store_tier_context_requests(max_prefetch)
            return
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

    def _prefetch_store_tier_context_requests(self, max_prefetch: int) -> None:
        """Store tier: prefetch the first chunks without a KV cache through a
        transient cache, and those holding a stage-agreement reservation
        through the reservation's own cache (once per reservation)."""
        from .kv_cache.store_tier import select_store_prefetch
        gate = self._store_admit_gate_for_prefetch()
        if gate is not None:
            max_prefetch = max(max_prefetch, gate.probe_reqs)
        fresh, held = select_store_prefetch(self.active_requests,
                                            self.kv_cache_manager.kv_cache_map,
                                            self._store_prefetched,
                                            max_prefetch, reserved_depth)
        if gate is None or self.dist.rank != 0:
            if fresh:
                self.kv_cache_manager.prefetch_for_context_tokens(fresh)
            for req, _ in held:
                self.kv_cache_manager.prefetch_held_context(req.py_request_id)
            return
        # The first rank brackets each prefetch with the store's enqueued-read
        # counter: a request whose prefetch enqueued reads waits for them. The
        # last reading also refreshes the gate for this pass's agreement step.
        now = time.monotonic()
        progress = self.kv_cache_manager.store_read_progress()
        for req in fresh:
            self.kv_cache_manager.prefetch_for_context_tokens([req])
            after = self.kv_cache_manager.store_read_progress()
            gate.note_prefetch(req.py_request_id, progress[0], after[0], now)
            progress = after
        for req, _ in held:
            self.kv_cache_manager.prefetch_held_context(req.py_request_id)
            after = self.kv_cache_manager.store_read_progress()
            gate.note_prefetch(req.py_request_id, progress[0], after[0], now)
            progress = after
        gate.observe(*progress)

    def _store_admit_gate_for_prefetch(self) -> Optional[StoreAdmitGate]:
        """The store admission gate the knobs ask for, read once.

        Every rank reads it (its larger prefetch window applies on every
        stage); only the first PP rank holds requests with it. Pipeline
        parallelism only: the other loops schedule on every rank, where a hold
        from one rank's store counters would split the ranks' schedules.
        """
        if self._store_admit_checked:
            return self._store_admit_gate
        self._store_admit_checked = True
        gate = StoreAdmitGate.from_env()
        dist = getattr(self, "dist", None)
        if gate is not None and (self._dist_size(dist, "pp_size") < 2
                                 or self._dist_size(dist, "tp_size") > 1):
            logger.warning(
                "[store_admit] TLLM_KV_STORE_TIER_ADMIT_RESIDENT=1 needs "
                "pipeline_parallel_size > 1 and tensor_parallel_size 1 (one "
                "rank schedules); the gate stays off.")
            gate = None
        if gate is not None:
            agreement = self._pp_stage_agree
            if self.dist.rank == 0 and agreement is not None:
                agreement.deprioritize = gate.is_pending
            logger.info(f"[store_admit] on: rank {self.dist.rank} prefetches "
                        f"up to {gate.probe_reqs} waiting first chunks per "
                        f"pass; the first rank holds one at most "
                        f"{gate.max_hold_s:g} s for its store reads.")
        self._store_admit_gate = gate
        return gate

    def _store_admit_hold(self, held_elsewhere: frozenset) -> frozenset:
        """First rank: the waiting first chunks the store admission gate keeps
        out of this pass (their prefetched store reads have not landed)."""
        gate = self._store_admit_gate
        progress = self.kv_cache_manager.store_read_progress()
        if progress is None:
            return frozenset()
        gate.observe(*progress)
        waiting_first = []
        has_started_prompt = False
        # A started prompt whose previous chunk is still in an in-flight
        # micro-batch cannot run a chunk in this pass (the scheduler skips
        # in-flight requests), so it does not keep the gate closed.
        inflight = self.inflight_req_ids
        for req in self.active_requests:
            if is_waiting_first_chunk(req):
                waiting_first.append(req.py_request_id)
            elif (is_waiting_context(req)
                  and req.py_request_id not in held_elsewhere
                  and req.py_request_id not in inflight):
                has_started_prompt = True
        now = time.monotonic()
        held = gate.hold(waiting_first, held_elsewhere, has_started_prompt, now)
        line = gate.maybe_summary(now)
        if line is not None:
            agreement = self._pp_stage_agree
            deprioritized = (agreement.num_deprioritized
                             if agreement is not None else 0)
            logger.info(f"{line} deprioritized={deprioritized}")
        return held

    def _prefetch_store_pages_for_context_requests(self) -> None:
        """PP loop: move store-tier pages of upcoming context requests to the host tier.

        Only with an attached store tier (TLLM_KV_STORE_TIER) on the KV cache manager, which
        only KVCacheManagerV2 has. Each stage moves its own pages, so the stages have nothing
        to agree on.
        """
        if not self._is_kv_manager_v2:
            return
        if getattr(self.kv_cache_manager, "store_level", None) is None:
            return
        self._prefetch_for_context_requests()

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
            force_terminate_ctx_for_partial_reuse=getattr(
                self, "force_terminate_ctx_for_partial_reuse", False),
            admission_controller=getattr(
                self, "_disagg_transfer_admission_controller", None),
            is_kv_manager_v2=is_kv_manager_v2,
            defer_unready_gen_receives=defer_unready_gen_receives)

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
                fail-fast path uses ``(all_fetched, terminal_no_fit)``.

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
            True when every TP+CP rank has fetched its full benchmark queue and
            at least one rank has an INIT request that cannot fit KV capacity
            and has no transfer progress that can unblock it; otherwise False.
        """
        if (self.benchmark_req_queues_size <= 0 or self.is_warmup
                or not self._benchmark_fill_phase_active):
            return False

        local_has_stuck = any(req.is_disagg_generation_init_state
                              for req in self.active_requests)
        local_all_fetched = (self.num_fetch_requests
                             >= self.benchmark_req_queues_size)
        local_terminal_no_fit = (local_has_stuck and
                                 not scheduler_fitting_disagg_gen_init_requests
                                 and not wait_for_disagg_gen_transfer_progress)
        local_status = (local_all_fetched, local_terminal_no_fit)

        all_rank_status = self._allgather_model_parallel_status(local_status)
        all_ranks_fetched = all(status[0] for status in all_rank_status)
        any_rank_terminal_no_fit = any(status[1] for status in all_rank_status)
        return all_ranks_fetched and any_rank_terminal_no_fit

    def _l1_scheduling_gate(self, hold: bool) -> None:
        """TRTLLM_KV_L1_GLOBAL: no cross-worker pin is taken from the capacity
        scheduler's plan through prepare_resources (it would take pages the
        scheduler planned with); a no-op otherwise. Never held across the
        request fetch, so an idle or waiting rank never blocks pins."""
        gate = getattr(getattr(self, "_l1_peer", None), "hold_scheduling_gate",
                       None)
        if gate is not None:
            gate(hold)

    def _poll_gen_transfers(self) -> None:
        """disagg.poll_gen_transfers, skipped while no generation receive was ever admitted
        (TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE=1; TP only, see __init__)."""
        if self._gen_poll_skip_idle and not self._gen_receive_admitted:
            if self._gen_poll_skipped == 0:
                mapping = self.dist.mapping
                if mapping.enable_attention_dp or mapping.pp_size != 1:
                    raise RuntimeError(
                        "TRTLLM_DISAGG_GEN_STATUS_SKIP_IDLE=1 needs TP without attention DP and pp_size 1 "
                        f"(attention DP {mapping.enable_attention_dp}, pp_size {mapping.pp_size})"
                    )
                logger.info(
                    f"[GEN_STATUS_SKIP_IDLE] engaged on rank {self.dist.rank}: generation transfer-status polls "
                    "are skipped until the first generation receive is admitted"
                )
            if getattr(self.kv_cache_transceiver, "_ever_had_recv_session",
                       False):
                raise RuntimeError(
                    "[GEN_STATUS_SKIP_IDLE] a generation receive session exists without an admission seen by the "
                    "executor; skipping the status poll would desynchronize the ranks"
                )
            self._gen_poll_skipped += 1
            return
        self.disagg.poll_gen_transfers()

    def _prepare_and_schedule_batch(
            self
    ) -> tuple[Optional[ScheduledRequests], Optional[IterationStats]]:
        # TRTLLM_KV_CLOSE_ASYNC: no scheduling read of the KV manager overlaps a queued close, so every TP rank
        # schedules from the same pool and radix tree (kv_cache_manager_v2 ``kv_fence``; a no-op with the knob off). The rebalance path reads the native manager only after wrapped
        # manager calls (adjust) or through a rank-0 broadcast (need_adjustment).
        kv_fence = getattr(getattr(self, "kv_cache_manager", None), "kv_fence",
                           None)
        if kv_fence is not None:
            kv_fence("step")
        # Released here too, for an iteration that skipped prepare_resources.
        self._l1_scheduling_gate(False)
        self._release_unused_connector_reservations()
        self._poll_encoder_steps()
        # Post-launch admission: the previous iteration's
        # post-launch pass already fetched and admitted; this pass schedules
        # without generation-init requests.
        self._defer_gen_init_this_pass = self._post_launch_fetched
        if self._post_launch_fetched:
            new_requests = self._post_launch_new_requests
            self._post_launch_new_requests = []
            self._post_launch_fetched = False
        elif self._rt_budget is not None and self._rt_budget.owns_fetch():
            new_requests = self._rt_budget.take_new(
            )  # fetched in the post-launch slot
        else:
            new_requests = self._fetch_and_activate_new_requests()
            if self._rt_budget is not None:
                new_requests = self._rt_budget.take_new() + new_requests
        if getattr(self, "_min_batch_waiter",
                   None) is not None and not self.should_stop_processing:
            new_requests = new_requests + self._min_batch_wait()
        if self._stop_processing_together():
            self._kv_connector_drain_shutdown()
            return None, None

        self._handle_control_request()

        self.disagg.prepare_context_schedulable(new_requests)
        self._poll_gen_transfers()
        self.disagg.check_transfer_timeouts()
        if self._kv_round_trip is not None:
            self._round_trip_step()

        iter_stats = self._init_iter_stats_if_sampled(len(new_requests))

        self._acquire_adp_pad_reserve()
        self._pad_attention_dp_dummy_request(defer_gen_pad_to_reserve=True)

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
            self.model_engine.enable_spec_decode = self.use_spec_decode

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
            # two-model normalization so scheduling reserves the correct token budget.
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

        # Probe at enqueue: one agreement (collective, every TP rank) on every probe enqueued so far, this pass's
        # fetch included, before any lookup of this pass.
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None and not self.enable_attention_dp:
            agree = getattr(connector, "agree_store_probes", None)
            if agree is not None:
                agree(self.iter_counter)

        self._l1_scheduling_gate(True)
        scheduled_batch, scheduler_fitting_disagg_gen_init_requests, _ = self._schedule(
        )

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
            # Prepare KV cache manager resources only for requests admitted
            # into the transfer window this iteration.
            if admitted_disagg_gen_init_requests:
                self._gen_receive_admitted = True
            self.disagg.receive_gen_init(admitted_disagg_gen_init_requests)

            self.disagg.poll_progress_when_idle()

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
                # Fail all active and waiting requests on every rank so every
                # client receives an error instead of hanging.
                self._handle_errors(error_msg, requests=self.active_requests)
                return None, None

        # The batch is final for this rank; _can_queue's allgather comes next.
        self._guard_kv_step(scheduled_batch)
        self.num_scheduled_requests = scheduled_batch.batch_size
        self.num_dummy_requests = sum(1 for r in scheduled_batch.all_requests()
                                      if r.is_attention_dp_dummy)
        self.num_unscheduled_requests = (len(self.active_requests) -
                                         scheduled_batch.batch_size)
        if self._lease_load_sinks:
            self._note_lease_load()
        logger.debug(
            f'has {len(self.active_requests)} active_requests, '
            f'scheduled {scheduled_batch.num_encoder_requests} encoder requests, '
            f'{scheduled_batch.num_context_requests} context requests and '
            f'{scheduled_batch.num_generation_requests} generation requests')
        self._kv_pool_note_iteration()
        return scheduled_batch, iter_stats

    def _kv_pool_note_iteration(self) -> None:
        """The unified KV pool's readout (TRTLLM_KV_POOL on a context rank; nothing otherwise): once scheduling
        allocated this iteration's pages, each GPU pool group's page counts and the requests holding KV (active plus
        in transfer) go to the context pool's stats (kv_pool/ctx_side.CtxPool.note_iteration). Read-only."""
        on = getattr(self, "_kv_pool_readout", None)
        if on is None:
            from .kv_pool import POOL_ENV
            on = self._kv_pool_readout = os.environ.get(
                POOL_ENV, "off").strip() not in ("", "off")
        if not on:
            return
        from .kv_pool.ctx_side import active
        pool = active()
        if pool is None:
            return
        from .kv_cache.kv_cache_manager_v2 import GPU_LEVEL
        transfers = getattr(self, "async_transfer_manager", None)
        in_transfer = len(
            transfers.requests_in_transfer()) if transfers is not None else 0
        pool.note_iteration(self.kv_cache_manager, GPU_LEVEL,
                            len(self.active_requests) + in_transfer)

    def _kv_pool_restart_bad_verdicts(self) -> None:
        """The unified KV pool's landed-after-H2D mode (CtxPool.landed_after_h2d, guards 3 and 5): at
        the top of every iteration, before scheduling, each request whose load's read-back verdict came in good since
        the last one (`take_good_verdicts`) lets go of its commit hold (VERDICT_HOLD, `_kv_pool_hold_verdicts`) and
        what it computed is committed for reuse; each whose verdict came back bad (`take_bad_verdicts`) recomputes from
        its prompt with no pool offer (`_restart_failed_landings`). One in the batch still in flight is held first
        (`py_restart_pending`: the scheduler skips it) and restarts at the first iteration after that batch was
        processed. Nothing without the mode; O(1) when no verdict came in."""
        pending = getattr(self, "_kv_pool_restart_pending", None)
        if pending is None:
            from .kv_pool import POOL_ENV
            if os.environ.get(POOL_ENV, "off").strip() in ("", "off"):
                self._kv_pool_restart_pending = False
                return
            pending = self._kv_pool_restart_pending = {}
        if pending is False:
            return
        from .kv_pool.ctx_side import active
        pool = active()
        take = getattr(pool, "take_bad_verdicts",
                       None) if pool is not None else None
        if take is None or not getattr(pool, "landed_after_h2d", False):
            return
        good = getattr(pool, "take_good_verdicts", lambda: [])()
        if good:
            wanted = set(good)
            for request in self.active_requests:
                if request.py_request_id not in wanted:
                    continue
                if _release_commit_hold(request, VERDICT_HOLD):
                    # Guard 3: what it computed so far reaches the reuse tree now (nothing while another holder,
                    # an unsettled in-pass landing, remains: its settle commits then).
                    with _host_sub(self, "verdicts.commit"):
                        self.kv_cache_manager.commit_held_context(request)
                else:  # its verdict came with no hold on its commits: its blocks may have reached the tree first
                    _note_pool_executor("guard_commit_unheld", pool=pool)
        bad = take()
        if bad:
            wanted = set(bad)
            for request in self.active_requests:
                if request.py_request_id in wanted and not isinstance(
                        getattr(request, "py_restart_pending", None), str):
                    holds = getattr(request, "py_commit_holds", None)
                    if not (isinstance(holds, set) and VERDICT_HOLD in holds):
                        _note_pool_executor("guard_commit_unheld", pool=pool)
                    request.py_restart_pending = "its pool load's read-back verdict was bad"
                    pending[request.py_request_id] = request
        if not pending:
            return
        previous = getattr(self, "previous_batch", None)
        in_flight = ({
            r.py_request_id
            for r in previous.scheduled_requests.all_requests()
        } if previous is not None else set())
        ready = [r for rid, r in pending.items() if rid not in in_flight]
        for request in ready:
            self._restart_for_bad_verdict(request)

    def _kv_pool_hold_verdicts(self) -> None:
        """The unified KV pool's landed-after-H2D mode (guard 3), right after a batch start or a parked-load dispatch
        handed loads to the connector worker: each request whose pool load just went out computes over it before its
        read-back verdict -- an in-pass one in this pass, a parked one once the load reported at its H2D -- so its
        block commits are held (VERDICT_HOLD in py_commit_holds) until the verdict: a good one lets go
        (`_kv_pool_restart_bad_verdicts`), and every path on which none comes takes it off -- the recompute after a
        failed load (`_restart_failed_connector_loads`), after a bad verdict or a failed in-pass load and the send
        gate's restart (`_restart_failed_landings`), a release or cancellation (`_free_request_resources`). Nothing
        without the mode (the worker queues no ids then)."""
        take = getattr(getattr(self.kv_connector_manager, "worker", None),
                       "take_verdict_loads", None)
        rids = take() if take is not None else None
        if not isinstance(
                rids, list
        ) or not rids:  # (a stand-in worker's automatic attribute is no list)
            return
        wanted = set(rids)
        for request in self.active_requests:
            if request.py_request_id in wanted:
                _hold_commits(request, VERDICT_HOLD)

    def restart_for_bad_verdict(self, request: LlmRequest, reason: str) -> None:
        """The pool's send gate (kv_pool/ctx_side.SendGate, its `restart`): a request it held for its verdict, now
        bad, recomputes instead of failing (landed-after-H2D, guard 5). Executor thread."""
        if not isinstance(getattr(request, "py_restart_pending", None), str):
            request.py_restart_pending = reason
        self._restart_for_bad_verdict(request)

    def _restart_for_bad_verdict(self, request: LlmRequest) -> None:
        pending = getattr(self, "_kv_pool_restart_pending", None)
        if isinstance(pending, dict):
            pending.pop(request.py_request_id, None)
        why = request.py_restart_pending
        request.py_restart_pending = None
        _note_pool_executor("verdict_restarts"
                            )  # (take_bad_verdicts' and the send gate's alike)
        self._restart_failed_landings([request], why)

    def _kv_pool_after_launch(self) -> None:
        """The unified KV pool's gap after a launch (TRTLLM_KV_POOL on a context rank; nothing otherwise): past this
        iteration's launch -- after the deferred closes, never inside a step -- the context pool's tree
        sample walks one chain once a minute (kv_pool/ctx_side.CtxPool.after_launch). Read-only."""
        on = getattr(self, "_kv_pool_gap", None)
        if on is None:
            from .kv_pool import POOL_ENV
            on = self._kv_pool_gap = os.environ.get(
                POOL_ENV, "off").strip() not in ("", "off")
        if not on:
            return
        from .kv_pool.ctx_side import active
        pool = active()
        if pool is None:
            return
        from .kv_cache.kv_cache_manager_v2 import GPU_LEVEL
        pool.after_launch(self.kv_cache_manager, GPU_LEVEL)

    def _note_lease_load(self) -> None:
        """Feed this step's active / waiting counts to the session-lease load gate."""
        active = len(self.active_requests)
        for leases in self._lease_load_sinks:
            leases.note_load(active, self.num_unscheduled_requests,
                             self.max_batch_size)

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

    @staticmethod
    def _parked_load_dispatch_engaged(kv_connector_manager, scheduler) -> bool:
        """Whether the scheduler accepted the mode that parks prefix loads outside a batch: bind-time prefetch
        (TRTLLM_SCHED_BIND_PREFETCH)."""
        return kv_connector_manager is not None and getattr(
            scheduler, "_bind_prefetch", False) is True

    def _init_in_pass_loads(self) -> None:
        """In-pass prefix loads (IN_PASS_LOADS_ENV=1, default off; connectors/landing_gate.py).

        Under bind-time prefetch a request whose prefix loads from the pool parks for the pass that binds it. With this
        on, a request bound to a rank that would otherwise idle computes its first chunk in its bind pass instead (at
        most IN_PASS_MAX_ENV per pass): its load goes out at the batch start with a landing-gate ticket, and before
        its first decoder layer (or a captured forward's graph launch) the host waits until the pass's loads are
        issued -- their copies enqueued, their completion events recorded -- and the stream then waits on those
        events (only dependencies CUDA sees; an earlier GPU-side counter wait could hang). A load nobody
        claimed within IN_PASS_WATCHDOG_ENV seconds is failed; one claimed but not issued within IN_PASS_HARD_ENV
        seconds dumps every thread's stack and the load state, then aborts (``_landing_hang``). Once the pass
        completed, each such request is settled (``_update_requests_settling_landings``): landed, its blocks are
        committed for reuse (held back until then); failed, nothing of it is stored, handed off or committed and it
        restarts with no connector offer. Refused (one WARNING line and a flag on the context pool's stats line, prefix
        loads park as before; ``_refuse_switch``) unless: a prefix-reserving connector, attention DP, bind-time
        prefetch accepted by the scheduler, PP 1, a worker with a landing gate that accepts (Mooncake store: page waits
        on, loader threads, no shared L1), no torch.compile prefill; the switches that work through it
        (IN_PASS_WHEN_BUSY_ENV, FETCH_AT_BIND_ENV) are refused with it. On an image whose KVCacheManagerV2 wrapper
        lacks the in-pass admission and the held commits (HELD_COMMITS_IMAGE has them) it refuses to start.
        """
        self._landing_gate = None
        if os.environ.get(IN_PASS_LOADS_ENV, "0") != "1":
            self._refuse_in_pass_dependents(f"{IN_PASS_LOADS_ENV}=1 is not set")
            return
        connector = getattr(self, "kv_connector_manager", None)
        worker = getattr(connector, "worker", None)
        reasons = []
        if not self._kv_connector_moves_kv or not getattr(
                connector, "prefix_reservations_enabled", False):
            reasons.append("no KV connector with prefix reservations")
        if not self.enable_attention_dp:
            reasons.append(
                "attention DP is required (a rank's loads are its own)")
        if not getattr(self, "_parked_load_dispatch", False):
            reasons.append(
                "bind-time prefetch (TRTLLM_SCHED_BIND_PREFETCH=1, accepted by the scheduler) is required"
            )
        if self.dist.pp_size != 1:
            reasons.append("pipeline parallelism")
        if not hasattr(self.scheduler, "enable_in_pass_loads"):
            reasons.append("the scheduler cannot keep a load in its bind pass")
        refusals = getattr(worker, "in_pass_load_refusals", None)
        if refusals is None or not hasattr(worker, "set_landing_gate"):
            reasons.append("the connector worker has no landing gate")
        else:
            reasons += refusals()
        if getattr(self.model_engine, "_torch_compile_enabled", False):
            reasons.append(
                "torch.compile prefill (decoder-layer hooks may not run)")
        if reasons:
            self._refuse_switch(IN_PASS_LOADS_ENV, reasons,
                                "prefix loads park as before")
            self._refuse_in_pass_dependents(
                f"{IN_PASS_LOADS_ENV}=1 was refused")
            return
        missing = _kv_cache_manager_lacks(
            self.kv_cache_manager,
            ("in_pass", "commit_held", "commit_held_context"))
        if missing:
            raise RuntimeError(
                _needs_held_commits_image(f"{IN_PASS_LOADS_ENV}=1", missing))
        cap = int(os.environ.get(IN_PASS_MAX_ENV, "") or 2)
        watchdog_s = float(os.environ.get(IN_PASS_WATCHDOG_ENV, "") or 2.0)
        hard_s = float(os.environ.get(IN_PASS_HARD_ENV, "") or 60.0)
        if cap < 1 or watchdog_s <= 0 or hard_s <= watchdog_s:
            raise ValueError(
                f"{IN_PASS_MAX_ENV} must be >= 1 and 0 < {IN_PASS_WATCHDOG_ENV} < {IN_PASS_HARD_ENV}, got {cap}, "
                f"{watchdog_s} and {hard_s}")
        gate = make_gate(cap_per_pass=cap,
                         watchdog_s=watchdog_s,
                         hard_s=hard_s,
                         on_hang=self._landing_hang)
        worker.set_landing_gate(gate)
        connector.set_landing_gate(gate)
        self.scheduler.enable_in_pass_loads(cap)
        runner = getattr(getattr(self.model_engine, "_runner", None),
                         "breakable_cuda_graph_runner", None)
        if runner is not None:
            runner.pre_replay = connector.before_graph_replay
        self._landing_gate = gate
        logger.info(
            f"{IN_PASS_LOADS_ENV}=1: a request bound to a rank with no other context work computes in its bind pass "
            f"over its prefix load in flight (at most {cap} per pass); before its first decoder layer"
            f"{' or its graph launch' if runner is not None else ''} the host waits until the loads are issued and the "
            f"stream waits on their completion events; a load nobody claimed within {watchdog_s:g} s fails and its "
            f"request restarts, one claimed but not issued within {hard_s:g} s dumps and aborts"
        )

    def _refuse_switch(self, env: str, reasons, fallback: str) -> None:
        """A load-path switch set to 1 that cannot take effect on this rank: one WARNING line at start and, through the
        connector worker (``note_refused_switch``), a flag on the context pool's stats line, so a readout can tell."""
        worker = getattr(getattr(self, "kv_connector_manager", None), "worker",
                         None)
        note = getattr(worker, "note_refused_switch", None)
        if note is not None:
            note(env, list(reasons), fallback)
        else:
            logger.warning(
                f"{env}=1 refused ({'; '.join(reasons)}); {fallback}")

    def _refuse_in_pass_dependents(self, why: str) -> None:
        """IN_PASS_WHEN_BUSY_ENV and FETCH_AT_BIND_ENV work only through in-pass loads: set without them, refused."""
        from .connectors.landing_gate import (FETCH_AT_BIND_ENV,
                                              IN_PASS_WHEN_BUSY_ENV)
        for env in (IN_PASS_WHEN_BUSY_ENV, FETCH_AT_BIND_ENV):
            if os.environ.get(env, "0").strip() == "1":
                self._refuse_switch(
                    env, [f"it works only through in-pass loads, and {why}"],
                    "nothing of it runs")

    def _check_pool_verdict_holds(self) -> None:
        """The unified KV pool's landed-after-H2D mode (its CtxPool.landed_after_h2d) holds each in-pass request's
        block commits until its load's read-back verdict (``py_commit_holds``); only the KVCacheManagerV2 wrapper of
        HELD_COMMITS_IMAGE honours that hold -- elsewhere the blocks would reach the reuse tree before their verdict.
        On such an image it refuses to start. Nothing with the pool off."""
        from .kv_pool import POOL_ENV
        if os.environ.get(POOL_ENV, "off").strip() in ("", "off"):
            return
        from .kv_pool.ctx_side import active
        pool = active()
        if pool is None or not getattr(pool, "landed_after_h2d", False):
            return
        missing = _kv_cache_manager_lacks(
            self.kv_cache_manager, ("commit_held", "commit_held_context"))
        if missing:
            raise RuntimeError(
                _needs_held_commits_image(
                    "the unified pool's landed-after-H2D mode", missing))

    def _landing_hang(self, text: str) -> None:
        """IN_PASS_HARD_ENV: a claimed in-pass load was not issued in time. Every thread's Python and native stack and
        the load, gate and stream state go to stderr (hang_dump.py, whether or not TLLM_HANG_DUMP_S is on), then the
        process aborts loudly: its ranks are stuck in this forward's collectives either way."""
        logger.error(
            f"FATAL rank {self.dist.rank}: {text}; dumping, then aborting")
        dump = getattr(self, "_hang_dump", None)
        if dump is None:
            dump = _hang_dump.HangDump(
                self.global_rank,
                float("inf"),
                lambda: None,
                pyspy=os.environ.get(_hang_dump.HANG_DUMP_PYSPY_ENV) or None,
                start=False)
            dump.add_provider("executor", self._hang_dump_status)
            connector_worker = getattr(
                getattr(self, "kv_connector_manager", None), "worker", None)
            if hasattr(connector_worker, "loader_state"):
                dump.add_provider("connector loads",
                                  connector_worker.loader_state)
                dump.add_provider("connector streams",
                                  connector_worker.loader_streams)
        dump.dump(text)
        os.abort()

    @property
    def _in_pass_gate(self):
        """The landing gate of in-pass prefix loads, or None (read through `getattr`: the minimal executors unit tests
        assemble never run `_init_in_pass_loads`)."""
        return getattr(self, "_landing_gate", None)

    def _update_requests_settling_landings(
            self,
            scheduled_requests: ScheduledRequests,
            sample_state: SampleState,
            resource_manager: Optional[ResourceManager] = None) -> None:
        """``_update_requests`` for a pass that may have computed over in-flight loads (in-pass prefix loads).

        Its sampler event first: once the pass completed, each in-pass load it computed over has its outcome (the
        forward waited for the release that follows it). A landed request's blocks are committed for reuse now (held
        back by ``update_context_resources``). A failed one computed over pages its prefix never reached: it leaves
        the batch before anything reads it -- the sampler skips it (GENERATION_COMPLETE for the update, positions
        kept), so no token, response, KV hand-off or connector save follows (its saves already queued are dropped by
        the worker) -- and right after the update it restarts: resources freed (its blocks were never committed),
        rewound to its first chunk, no connector offer. One whose cancellation was waiting for its load leaves the
        batch the same way and is finished by the connector's termination path instead of restarting.
        """
        failed = []
        if self._in_pass_gate is not None:
            failed = self._settle_landing_requests(scheduled_requests,
                                                   sample_state)
        self._update_requests(sample_state, resource_manager)
        if failed:
            self._restart_failed_landings(failed)

    def _settle_landing_requests(self, scheduled_requests: ScheduledRequests,
                                 sample_state: SampleState) -> List[LlmRequest]:
        requests = [
            req for req in scheduled_requests.context_requests
            if getattr(req, "py_landing_ticket", None) is not None
        ]
        if not requests:
            return []
        event = getattr(sample_state, "sampler_event", None)
        if event is not None:
            event.synchronize()
        else:
            torch.cuda.current_stream().synchronize()
        landed, failed, dropped = self.kv_connector_manager.settle_landings(
            requests)
        for req in landed:
            self.kv_cache_manager.commit_held_context(req)
        if failed or dropped:
            doomed = {req.py_request_id for req in failed + dropped}
            for req in failed + dropped:
                req.state = LlmRequestState.GENERATION_COMPLETE
            for key in ("context_requests_chunking",
                        "context_requests_last_chunk"):
                setattr(scheduled_requests, key, [
                    req for req in getattr(scheduled_requests, key)
                    if req.py_request_id not in doomed
                ])
        return failed

    def _drop_landings(self, scheduled_batch: ScheduledRequests,
                       previous_batch) -> None:
        """A forward raised: this batch, and the previous one the overlap loop drops with it, are never settled. Their
        in-pass loads are retired once they have an outcome (``KvCacheConnectorManager.drop_landings``)."""
        if self._in_pass_gate is None:
            return
        requests = list(scheduled_batch.context_requests)
        if previous_batch is not None:
            requests += previous_batch.scheduled_requests.context_requests
        self.kv_connector_manager.drop_landings(requests)

    def _restart_failed_landings(self,
                                 failed: List[LlmRequest],
                                 why: str = _IN_PASS_LOAD_FAILED) -> None:
        """Requests whose computed KV cannot be used -- an in-pass load that failed, a pool load whose read-back
        verdict came back bad (`_kv_pool_restart_bad_verdicts`) -- recompute from their prompt: their pages go back,
        their pass outputs, KV and saves are discarded, and no connector load serves them again (`mark_no_offer`).

        INPASS_RESTART_KEEPS_POOL_ENV (default off), an in-pass load's failure only (not a bad verdict): the request
        runs again under the same id with the pool -- its pages are freed as a restart (`py_pool_restart`: the
        pool's `release(keep=True)` returns its grants and keeps its write target, so the directory is told no `lost`
        and a fresh lookup is answered, not "gone") and the connector offers it a prefix once more
        (`offer_once_more`); at most INPASS_RESTART_REUSE_MAX times per request, then it recomputes as before -- unless
        its load failed at a cut (the pool's CUT_BY_COST_ENV, `restart_makes_progress`): that restart resumes below
        the block it could not use, every later cut lower still, so it keeps the pool. Without that,
        a bind wait that timed out failed an in-pass load, the restart was released in full (its state
        was not CONTEXT_INIT any more), its id tombstoned, and every later lookup answered gone: 680 k-token
        prompts recomputed whole, turn after turn."""
        from .llm_request import rewind_context_after_cache_drop
        connector = self.kv_connector_manager
        keep_pool = why == _IN_PASS_LOAD_FAILED and _inpass_restart_keeps_pool()
        pool = None
        if keep_pool:
            from .kv_pool.ctx_side import active
            pool = active()
        for request in failed:
            cut = pool is not None and pool.restart_makes_progress(
                request.request_id)
            reuse = keep_pool and (getattr(request, "py_pool_restarts", 0)
                                   < INPASS_RESTART_REUSE_MAX or cut)
            request.py_pool_restart = reuse  # read by the pool's release: a restart, not an end
            # read by the connector's ledger: what this run computed is thrown away, and why
            request.py_reset_cause = "in_pass" if why == _IN_PASS_LOAD_FAILED else "verdict"
            try:
                self._free_request_resources(
                    request
                )  # (takes VERDICT_HOLD off: no verdict comes for that load now)
            finally:
                request.py_pool_restart = False
                request.py_reset_cause = None
            # Nothing was handed off (the sampler skipped it, or the pool's send gate held it): back to the prompt,
            # at its first chunk.
            request.reset_for_recompute(request.prompt_len)
            rewind_context_after_cache_drop(
                request, self.kv_cache_manager.tokens_per_block)
            request.py_num_connector_matched_tokens = 0
            if reuse:
                request.py_pool_restarts = getattr(request, "py_pool_restarts",
                                                   0) + 1
                connector.offer_once_more(request)
            else:
                connector.mark_no_offer(request)
            _forget_pool_context_estimate(self, request)
            logger.warning(
                f"request {request.py_request_id}: {why}: its pass outputs, KV and saves are discarded and it "
                + ("runs again with the pool's prefix (a fresh lookup)"
                   if reuse else "recomputes"))

    def _dispatch_parked_prefix_loads(self) -> None:
        """Bind-time prefetch (scheduler TRTLLM_SCHED_BIND_PREFETCH, default off): a load the scheduler accepted
        and parked is handed to the connector's worker at that pass's batch start. When that start did
        not happen (a vetoed forward, a gate retry, a dropped companion request), dispatch it here, at the top of the
        next iteration, the way a vetoed batch start does: build the metadata of an empty batch (it lists every
        undispatched prefix load), bind it, mark the loads dispatched, start them, and undo the metadata's save listing
        (no forward follows). Rank-local: the scheduler enables bind-time prefetch only under attention DP or one rank."""
        if not getattr(self, "_parked_load_dispatch",
                       False) or not self._kv_connector_moves_kv:
            return
        connector = self.kv_connector_manager
        if not connector.has_undispatched_prefix_loads():
            return
        if self._in_pass_gate is not None:
            connector.park_kept_prefix_loads(
            )  # kept in a bind pass whose batch start did not run
        connector.build_scheduler_output(ScheduledRequests(),
                                         self.kv_cache_manager)
        connector.handle_metadata()
        connector.mark_prefix_loads_dispatched()
        connector.worker.start_load_kv(torch.cuda.current_stream())
        self._kv_pool_hold_verdicts()
        connector.revert_unforwarded_saves()
        if not self._parked_load_dispatch_logged:
            self._parked_load_dispatch_logged = True
            logger.info(
                "bind-time prefetch: dispatched parked prefix loads whose batch start did not run "
                "(first occurrence on this rank)")

    def _mcb_pre_park(self, scheduled_batch):
        """MCB diagnostics (TRTLLM_MCB_DIAG=1, logging only): the context requests the scheduler admitted, before
        the connector parks the ones whose prefix loads asynchronously."""
        now = time.time()
        pre = []
        for req in scheduled_batch.context_requests:
            d = getattr(req, "py_mcb", None)
            if d is None:
                d = req.py_mcb = {"tf": now, "np": 0, "nk": 0, "ntok": 0}
            if "ts1" not in d:
                d["ts1"] = now
                d["pos0"] = req.context_current_position
            pre.append((req, req.context_chunk_size))
        return now, pre

    def _mcb_post_park(self, scheduled_batch, pre):
        """MCB diagnostics: one [MCB] pass line per scheduled batch and one [MCB] req line per request when its
        last context chunk is dispatched (logging only; never raises). Times in the req line are seconds after
        tf (the executor fetched the request): ts1 first admitted, tp last parked for an async pool load, tr the
        executor saw that load land, tc1 first chunk forwarded, tl last chunk forwarded."""
        try:
            from .scheduler import scheduler_v2 as _mcb_sv2
            now, pre_list = pre
            log = self.dist.tp_rank == 0
            kept = {
                req.py_request_id
                for req in scheduled_batch.context_requests
            }
            parked_n = parked_tok = fwd_n = fwd_tok = 0
            for req, chunk in pre_list:
                d = req.py_mcb
                if req.py_request_id in kept:
                    fwd_n += 1
                    fwd_tok += chunk
                    if "tc1" not in d:
                        d["tc1"] = now
                    d["np"] += 1
                    d["ntok"] += chunk
                    if req.is_last_context_chunk and log:
                        tf = d["tf"]
                        rel = lambda k: f"{d[k] - tf:.3f}" if k in d else "-"  # noqa: E731
                        logger.info(
                            f"[MCB] req id={req.py_request_id} it={self.iter_counter} tf={tf:.3f} ts1={rel('ts1')} "
                            f"tp={rel('tp')} tr={rel('tr')} tc1={rel('tc1')} tl={now - tf:.3f} np={d['np']} "
                            f"nk={d['nk']} prompt={req.prompt_len} pos0={d.get('pos0', -1)} "
                            f"served={getattr(req, 'py_connector_served_position', 0) or 0} ntok={d['ntok']} "
                            f"rid={d.get('rid', -1)}")
                else:
                    parked_n += 1
                    parked_tok += chunk
                    d["nk"] += 1
                    d["tp"] = now
            if not log:
                return
            ctx_init = loading = other = 0
            for req in self.active_requests:
                st = req.state
                if st == LlmRequestState.CONTEXT_INIT:
                    ctx_init += 1
                elif st == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
                    loading += 1
                else:
                    other += 1
            c = _mcb_sv2.MCB_LAST_PASS.get("c") or {}
            extra = " ".join(f"{k}={v}" for k, v in sorted(c.items()))
            logger.info(
                f"[MCB] pass it={self.iter_counter} t={now:.3f} act={len(self.active_requests)} ctx_init={ctx_init} "
                f"loading={loading} other={other} sched={len(pre_list)} parked={parked_n} parked_tok={parked_tok} "
                f"fwd={fwd_n} fwd_tok={fwd_tok} gen={len(scheduled_batch.generation_requests)} {extra}"
            )
        except Exception as e:  # noqa: BLE001 - diagnostics must never break the executor loop
            logger.warning(f"[MCB] diag error {type(e).__name__}: {e}")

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
            # MSO base has no conditional (remote-tail) attention-DP phases, so
            # no rank is ever phase-idle here.
            waiting = bool(loading_context and scheduled_batch.batch_size == 0)
            if error is None:
                try:
                    self._kv_connector_terminate_requests(synchronize=False)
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
                    waiting = bool(loading_context
                                   and scheduled_batch.batch_size == 0)
                    if waiting:
                        # A parked request whose load failed was restarted
                        # without KV pages; the scheduler admits it again.
                        loading_context = [
                            req for req in loading_context
                            if getattr(req, "py_connector_load_failed", False)
                            is not True
                        ]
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
                            self._pad_empty_attention_dp_batch(scheduled_batch)
                            if scheduled_batch.batch_size:
                                self.resource_manager.prepare_resources(
                                    scheduled_batch,
                                    publish_connector_output=False)
                        waiting = (scheduled_batch.batch_size == 0
                                   and bool(loading_context))
                        batch_changed = scheduled_batch.batch_size > 0
                    if batch_changed and not waiting:
                        # Replace the compute plan after cancellation or restore
                        # without allocating surviving contexts' pages again.
                        self.kv_connector_manager.build_scheduler_output(
                            scheduled_batch, self.kv_cache_manager)
                        self.kv_connector_manager.handle_metadata()
                        self.kv_connector_manager.mark_prefix_loads_dispatched()
                        self.kv_connector_manager.worker.start_load_kv(
                            torch.cuda.current_stream())
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            phase_idle = False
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
        if self._kv_connector_moves_kv:
            loading_context = ([
                req for req in scheduled_batch.context_requests
                if self.kv_connector_manager.has_pending_load(req)
            ] if self.enable_attention_dp else [])
            self.kv_connector_manager.take_scheduled_requests_pending_load(
                scheduled_batch)
            if self.enable_attention_dp and scheduled_batch.batch_size == 0:
                # Async restores can empty a batch after the usual ADP padding
                # and resource preparation. Keep ready owners computing while
                # this owner's worker makes progress on the restore.
                self._pad_empty_attention_dp_batch(scheduled_batch)
                if scheduled_batch.batch_size:
                    self.resource_manager.prepare_resources(
                        scheduled_batch, publish_connector_output=False)
            self.kv_connector_manager.handle_metadata()
            self.kv_connector_manager.mark_prefix_loads_dispatched()
            self.kv_connector_manager.worker.start_load_kv(
                torch.cuda.current_stream())

            return loading_context
        return []

    def _kv_connector_terminate_requests(
            self,
            *,
            synchronize: bool = True,
            wait_for_pending: bool = False) -> bool:
        self._gen_relay_release()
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
            failed = self.kv_connector_manager.take_failed_async_load_requests()
            if failed:
                self._recover_failed_async_loads(failed)
            for req in self.kv_connector_manager.take_finished_load_terminations(
            ):
                self._finish_connector_load_termination(req)
            if self._in_pass_gate is not None:
                restarts = self.kv_connector_manager.take_landing_restarts()
                if restarts:
                    self._restart_failed_landings(restarts)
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

    def _recover_failed_async_loads(self, failed_ids: set[int]) -> None:
        """Recompute only requests whose source was absent before the first GET.

        The manager has already removed their loading ownership. Ambiguous
        native/CUDA failures never arrive here: the worker retains ownership
        and propagates its sticky error through the existing fleet error vote.
        """
        for request_id in failed_ids:
            req = self.kv_connector_manager.finished_async_loading_requests.pop(
                request_id, None)
            if req is None:
                # Cancellation can have consumed the finished transfer first.
                continue
            if self.kv_connector_manager.has_pending_load(req):
                raise RuntimeError(
                    "Failed asynchronous load still owns destination pages")
            self.kv_connector_manager.worker.drop_bound_saves({request_id})
            self.kv_cache_manager.free_resources(req)
            if isinstance(self.draft_kv_cache_manager, KVCacheManagerV2):
                self.draft_kv_cache_manager.free_resources(req)
            rewind_context_after_cache_drop(
                req, self.kv_cache_manager.tokens_per_block)
            req.py_connector_load_failed = True
            req.state = LlmRequestState.CONTEXT_INIT
            logger.warning(
                f"M0340_ASYNC_RESTART request={request_id} reason=source_absent_before_get"
            )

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

    def _gen_relay_release(self) -> None:
        """Free the pages of requests the gen relay is done with (its copy completed, or it let them go), and of those
        whose pre-copied blocks all landed (TRTLLM_KV_POOL; its `release_ready` is also the pre-copy's step tick, and
        with TRTLLM_KV_POOL_GEN_RELEASE_BUDGET_MS hands back at most a step's close budget of them). The pool hears
        how long terminating them took (their KV cache closes, unless deferred past the next launch)."""
        relay = getattr(self, "_gen_relay", None)
        if relay is not None:
            for request in relay.release_ready():
                self._terminate_request(request)
        pool_gen = getattr(self, "_kv_pool_gen", None)
        if pool_gen is not None:
            released = pool_gen.release_ready()
            if released:
                started = time.perf_counter()
                for request in released:
                    self._terminate_request(request)
                pool_gen.note_close_work(
                    time.perf_counter() - started,
                    deferred=bool(getattr(self, "_kv_defer_close_armed",
                                          False)))

    def _finish_connector_load_termination(self, request: LlmRequest) -> None:
        """Finish a cancelled load or reclaim a load whose error was reported."""
        defer_termination = False
        if not request.is_finished:
            request.py_kv_transfer_timed_out = False
            request.finish_by_reason(FinishReason.CANCELLED)
            request.decoding_iter = request.py_decoding_iter
            response = request.create_response(False, self.dist.rank)
            if response is not None:
                response.result.cached_tokens = request.cached_tokens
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

    def _resume_preempted_request(self, request: LlmRequest) -> bool:
        """Complete a preemption whose connector saves have now retired.

        A preempted request is handed to the connector the same way a finished
        one is, so both come back through `get_finished` and only the KV cache
        manager knows which is which.

        Returns True when *request* was preempted rather than finished, in
        which case its pages are now released and it is back in context state
        awaiting a re-prefill.
        """
        if not self._is_kv_manager_v2:
            return False
        if not self.kv_cache_manager.try_complete_preemption(request):
            return False
        # The same teardown an immediate recompute pause does. Pausing alone
        # would clear py_seq_slot while SeqSlotManager still owned the slot,
        # and the next schedule would trip its assertion.
        request.py_reset_cause = "paused"  # (the connector's ledger: its prefill so far is thrown away)
        try:
            self._free_request_resources(request)
        finally:
            request.py_reset_cause = None
        self._pause_recompute_request(request)
        return True

    def _min_batch_wait(self) -> List[LlmRequest]:
        """Wait (bounded) for landed prefix loads and new arrivals before scheduling a small pass.

        Returns the requests fetched while waiting; the caller treats them like this iteration's other new requests.
        """
        fetched: List[LlmRequest] = []

        def refresh():
            self._kv_connector_terminate_requests()
            if self.should_stop_processing:
                return
            fetched.extend(self._fetch_and_activate_new_requests())

        self._min_batch_waiter.run(self._ready_context_tokens,
                                   self._min_batch_work_expected, refresh)
        return fetched

    def _ready_context_tokens(self) -> int:
        """New context tokens the next pass could carry now (an upper bound).

        A first-chunk request not admitted yet counts with its whole remaining prompt (capped at one chunk): its
        cache hit is unknown until admission, and over-counting only shortens the wait.
        """
        cap = self.max_num_tokens or (1 << 30)
        view = self._min_batch_pool_view()
        if view is not None:
            cand = [
                r for r in self.active_requests
                if r.state == LlmRequestState.CONTEXT_INIT
                and r.request_id not in self.inflight_req_ids
            ]
            out = view(cand,
                       kv_cache_manager=self.kv_cache_manager,
                       context_init_state=LlmRequestState.CONTEXT_INIT.value,
                       cap=cap)
            if out is not None:
                ready, self._min_batch_pool_coming = out
                return int(ready)
        total = 0
        for req in self.active_requests:
            if (req.state != LlmRequestState.CONTEXT_INIT
                    or req.request_id in self.inflight_req_ids):
                continue
            total += min(int(req.context_remaining_length), cap)
            if total >= cap:
                break
        return min(total, cap)

    def _min_batch_pool_view(self):
        """TRTLLM_DWDP_MIN_BATCH_POOL_VIEW=1 (default off): the external KV pool's ``ready_view`` hook (e.g. atrium),
        so the waiter counts landed new tokens and waits for landings in flight; None otherwise."""
        if os.environ.get("TRTLLM_DWDP_MIN_BATCH_POOL_VIEW", "0") != "1":
            return None
        hooks = getattr(self, "_kv_hooks", None)
        return getattr(hooks, "ready_view", None) if hooks is not None else None

    def _min_batch_work_expected(self) -> bool:
        """Whether more work can show up within a short wait: a prefix load in flight or a queued request."""
        if self.should_stop_processing:
            return False
        if self._min_batch_pool_view() is not None and getattr(
                self, "_min_batch_pool_coming", 0) > 0:
            return True  # (the pool's landings in flight, counted by the last _ready_context_tokens)
        connector = getattr(self, "kv_connector_manager", None)
        loads = getattr(connector, "_prefix_loads",
                        None) if connector is not None else None
        if loads and any(
                getattr(load, "is_async", False) for load in loads.values()):
            return True
        return (self.executor_request_queue.get_request_queue_size() > 0
                or len(self.waiting_queue) > 0)

    def _kv_connector_wait_for_save(self):
        if self._kv_connector_moves_kv:
            if self._in_pass_gate is not None:
                self.kv_connector_manager.end_landing_pass()
            worker = self.kv_connector_manager.worker
            worker.wait_for_save(torch.cuda.current_stream())
            self.kv_connector_manager.confirm_forwarded_saves()
            if getattr(worker, "requires_execution_stream_wait", False):
                # Copy-on-save: the save copies were ordered on the current
                # stream, and the KV cache manager reuses pages on the
                # execution stream (resumes, the next forward), after them.
                self.execution_stream.wait_stream(torch.cuda.current_stream())

    def _is_benchmark_disagg_fill_complete(
            self,
            scheduled_batch: ScheduledRequests,
            local_transfer_progress: bool = False) -> bool:
        """State-based fill-complete predicate for benchmark disagg mode.

        The gate opens when all three conditions hold globally:

        (A) The executor has fetched at least ``benchmark_req_queues_size``
            requests cumulatively.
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
        # model-parallel ranks cannot diverge in collective order.
        local_all_fetched = (self.num_fetch_requests
                             >= self.benchmark_req_queues_size)
        if not local_all_fetched:
            if self.dist.rank == 0:
                logger.debug(
                    f"Benchmark disagg fill: fetching "
                    f"{self.num_fetch_requests}/{self.benchmark_req_queues_size}"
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
        if not self.is_warmup and not can_forward:
            transfer_made_progress = self._benchmark_gen_transfer_made_progress(
            )
            can_forward = self._is_benchmark_disagg_fill_complete(
                scheduled_batch, transfer_made_progress)
            transfer_made_progress = self._benchmark_transfer_progress_global
            keepalive = getattr(self, "_gpu_keepalive", None)
            if can_forward:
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
        every completion regardless of how the runtime reported it.
        """
        completed_ids = {
            get_unique_rid(req)
            for req in self.active_requests
            if req.is_disagg_generation_transmission_complete
        }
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
        if made_progress:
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

    def _emit_initial_stats(self) -> None:
        """Emit a startup stats snapshot so that cache_config_info is
        immediately available to external metric scrapers (e.g. the
        Kubernetes Inference Gateway EPP) before any inference request."""
        if not self.enable_iter_perf_stats:
            return
        stats = self._get_init_iter_stats(0, 0)
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if kv_cache_manager is not None:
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
            ``context_chunk_size``).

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
        if num_ctx == 0:
            label = f"step[DECODE bs={num_gen}]"
        else:
            total_toks = 0
            for req in scheduled_batch.context_requests:
                total_toks += int(getattr(req, "context_chunk_size", 0) or 0)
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

        ``_profile_enabled`` is read without ``_profile_state_lock`` on
        purpose: this is a per-iteration fast path, and the worst case is
        that a window that just opened or closed is reflected one
        iteration late in the trace. Taking the lock here would put a
        mutex in the hot loop to buy nothing.

        Returns:
            A context manager -- ``nullcontext()`` when no profile window
            is active, otherwise a ``record_function`` for this iteration.
        """
        if not self._profile_enabled:
            return nullcontext()
        return torch.profiler.record_function(
            self._build_step_scope_label(scheduled_batch, phase))

    def _executor_loop(self) -> None:
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        with self._profiler() as profile_step, self.hang_detector:
            sample_state = None
            iter_start_time = time.time()
            iter_stats = None
            can_forward = not self.is_benchmark_disagg
            while True:
                self.hang_detector.checkpoint()
                self._arm_native_watchdog()
                profile_step()
                if self.enable_iter_perf_stats:
                    iter_start_time = time.time()

                if self._resource_governor_enabled:
                    self._sync_and_process_resource_governor_queue()

                if self._is_kv_manager_v2 and self._can_pause_for_rebalance():
                    self._maybe_rebalance_kv_pools()

                self.disagg.handle_errors_synced()
                self._dispatch_parked_prefix_loads()
                self._kv_pool_restart_bad_verdicts()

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
                        self._revert_gen_alloc(scheduled_batch)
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

                if (self._mm_encoder_item_scheduling_enabled
                        and scheduled_batch.scheduled_mm_encoder_items):
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                    self._pause_recompute_paused_requests(scheduled_batch)
                else:
                    self._terminate_requests(scheduled_batch.paused_requests)
                    self._pause_requests(scheduled_batch.paused_requests)

                finished_requests = []
                sample_state = None
                scheduled_batch_stats = None
                gpu_forward_start = None
                gpu_forward_end = None
                gpu_forward_events_from_perf_pool = False

                idle_skip = getattr(self, "_adp_skip_idle_forward", False)
                can_queue, _ = self._can_queue(scheduled_batch, idle_skip)
                first_can_queue = can_queue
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
                    self._l1_scheduling_gate(False)

                if self._kv_connector_moves_kv:
                    self.kv_connector_manager.handle_metadata()

                if can_queue and self._kv_connector_moves_kv:
                    # Connector preparation can change the batch. Its status
                    # vote also supplies the updated fleet queue decision.
                    # Without a KV-moving connector can_queue is left as the
                    # base computed it.
                    _mcb_pre = self._mcb_pre_park(
                        scheduled_batch) if _MCB_DIAG else None
                    can_queue, _ = self._kv_connector_start_batch(
                        scheduled_batch)
                    if _mcb_pre is not None:
                        self._mcb_post_park(scheduled_batch, _mcb_pre)
                elif self._kv_connector_moves_kv:
                    can_queue, _ = self._can_queue(scheduled_batch, idle_skip)
                    if not can_queue:
                        # The metadata bound above will not be saved: undo its save listing.
                        self.kv_connector_manager.revert_unforwarded_saves()
                        if self._in_pass_gate is not None:
                            self.kv_connector_manager.revert_unforwarded_landing(
                            )
                elif can_queue and self._head_split_regather:
                    # KV pool hooks, no connector: the head-split rows of the batch as it will forward
                    can_queue, _ = self._can_queue(scheduled_batch, idle_skip)
                self._note_forward_verdict(scheduled_batch, first_can_queue,
                                           can_queue)

                if not can_queue:
                    self._revert_gen_alloc(scheduled_batch)
                self._finalize_adp_dummy_allocation(can_queue)

                if not can_queue and scheduled_batch.encoder_requests:
                    self._run_encoder_step(scheduled_batch.encoder_requests)

                if can_queue:
                    # init_disagg_gen_requests must be before drafter loop, otherwise draft requests do not have initialized matchers.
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
                        # add_batch must be called again to restore to target requests with updated draft tokens.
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
                    with self._step_scope(scheduled_batch):
                        if scheduled_batch.encoder_requests:
                            self._submit_encoder_step(
                                scheduled_batch.encoder_requests)

                        with self.perf_manager.record_perf_events(
                                gpu_forward_start,
                                gpu_forward_end) as fwd_timing:
                            if self.dwdp_manager is not None:
                                self.dwdp_manager.prefetch_first_layers()
                            batch_outputs = self._forward_step(scheduled_batch)
                        self.disagg.commit_deferred_gen_receives()
                        self._kv_pool_after_launch()

                        # None: _forward_step hit an exception and
                        # _handle_errors already failed the affected requests
                        # and enqueued their error responses. Skip this
                        # iteration's sampling and bookkeeping.
                        if batch_outputs is None:
                            self._drop_landings(scheduled_batch, None)
                        if batch_outputs is not None:
                            self._maybe_prefetch_next_iter_mm_encoders(
                                scheduled_batch)

                            guided_decoder_failed_requests = None
                            if self.guided_decoder is not None:
                                guided_decoder_failed_requests = self.guided_decoder.execute(
                                    batch_outputs['logits'])

                            with self.perf_manager.record_perf_events(
                                    None, gpu_sample_end) as sample_timing:
                                sample_state = self._sample_async(
                                    scheduled_batch, batch_outputs)

                    if batch_outputs is not None:
                        if self.perf_manager.enabled:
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
                                spec_metadata = getattr(self.model_engine,
                                                        'spec_metadata', None)
                                spec_resource_mgr.process_and_save(
                                    scheduled_batch, spec_metadata)

                        self._update_request_states(scheduled_batch)
                        self._update_requests_settling_landings(
                            scheduled_batch, sample_state,
                            self.resource_manager)
                        if self.speculation_gate is not None:
                            self._update_batch_acceptance_rate(
                                scheduled_batch,
                                sample_state,
                                iteration_id=self.iter_counter)

                        if self._is_kv_manager_v2:
                            # Finalize V2 context KV before disagg transfer/response
                            # handling can terminate the request.
                            self._update_v2_context_resources(scheduled_batch)
                        self._send_kv_async(scheduled_batch.all_requests())

                        self._handle_canceled_requests()
                        finished_requests = self._handle_responses()
                        # Complete ctx send sessions AFTER responses are created so
                        # _handle_responses sees the request before it is terminated.
                        self.disagg.reap_context_sends(0)
                        # Compute GPU times after _handle_responses creates metric entries
                        # (safe in non-overlap mode: no next iteration to overwrite events)
                        self.perf_manager.compute_batch_gpu_times(
                            scheduled_batch.all_requests())
                        attn_metadata = getattr(self.model_engine,
                                                'attn_metadata', None)
                        kv_cache_dtype_byte_size = getattr(
                            self.model_engine, 'kv_cache_dtype_byte_size', None)
                        self.resource_manager.update_resources(
                            scheduled_batch, attn_metadata,
                            kv_cache_dtype_byte_size)
                        if self.enable_kv_cache_events:
                            self._add_kv_cache_events()
                    else:
                        # Healthy attention-DP peers still enter the
                        # _handle_responses gather this rank just skipped, and
                        # collectives pair by call order, so enter it with an
                        # empty response list to keep the group aligned. No-op
                        # without attention DP.
                        self._enqueue_responses([])

                # Drain timeout buffer outside ``if can_queue`` so the synced
                # collective fires every iter regardless of future restructuring.
                self.disagg.handle_timeouts_synced()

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

    def _handle_control_request(self):
        """Fire the next pending control action at the next step boundary.

        drain=True  (default): wait until ``active_requests`` and
            ``waiting_queue`` are empty — exclusive engine access.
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

        pending = self.control_requests[0]

        if pending.control_requires_drain and (
                len(self.active_requests) != 0 or len(self.waiting_queue) != 0
                or self._has_pending_connector_transfers()):
            # drain=True: keep the sentinel parked until the engine drains.
            return

        logger.debug(f"[control_action] firing control request "
                     f"drain={pending.control_requires_drain} "
                     f"active_requests={len(self.active_requests)} "
                     f"waiting_queue={len(self.waiting_queue)}")
        if self._kv_defer_close_armed:
            # The action must not run while a finished request's cache is
            # still open: its close() commits the last block and frees pages.
            self.kv_cache_manager.flush_deferred_closes()
        # Quiesce the device before the action mutates GPU state. Under the
        # overlap scheduler a previous batch's forward/sample kernels may still
        # be in flight, so an in-place update_weights reload (or sleep/wakeup
        # freeing memory) could race with kernels still reading those tensors.
        torch.cuda.synchronize()
        self.control_requests.pop(0)
        control_id = getattr(pending, "control_id", None)
        self._active_control_id = control_id
        pending_abort = self._pop_sleep_wakeup_abort(control_id)
        if pending_abort is not None:
            logger.warning(
                f"[control_action] skipping aborted control request {control_id}: "
                f"{pending_abort}")
            self.control_request_barrier.set()
            self.control_request_barrier.clear()
            self._active_control_id = None
            return
        self.control_request_barrier.set()
        self.control_action_done.wait()
        self.control_action_done.clear()
        self._active_control_id = None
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
        suggests, and the dominant term is the pre-existing
        ``torch.cuda.current_stream().synchronize()`` below rather than anything
        this agreement adds -- a check that decides *not* to rebalance, which
        skips that sync, costs 0.1-1.5 ms.

        Note the cooldown couples too: ``adjust()`` stamps
        ``_last_adjustment_time`` unconditionally, so a rank dragged into a peer's
        rebalance has its own 120s clock reset by it.  That keeps the group's
        cadence aligned rather than letting N ranks each rebalance on their own
        schedule, at the price of deferring a need that arises immediately
        afterwards by up to one cooldown.

        The extra collective costs one allgather per check, and the check is
        already throttled to one iteration in
        ``KV_POOL_REBALANCE_CHECK_INTERVAL``, against the ``tp_allgather`` that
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
        """Drain ``previous_batch`` so its _KVCache instances are quiescent.

        No-op when ``previous_batch is None`` -- i.e., always a no-op in
        the non-overlap loop, since that loop never sets previous_batch.
        In the overlap loop this fires when the rebalance hook catches a
        pending in-flight iteration; we consume it inline so suspend can
        safely run.

        Mirrors the inline sequence in ``_executor_loop_overlap`` that
        handles ``previous_batch``.  Unlike the inline code we are not
        guarded by ``should_process_previous_batch``: the rebalance gate
        already excludes the multi-rank-divergence cases that flag exists
        to handle.
        """
        if self.previous_batch is None:
            return
        self._update_requests_settling_landings(
            self.previous_batch.scheduled_requests,
            self.previous_batch.sample_state)
        self._send_kv_async(
            self.previous_batch.scheduled_requests.all_requests())
        self._flush_pending_transfer_responses()
        self._process_previous_batch()
        self.perf_manager.compute_batch_gpu_times(
            self.previous_batch.scheduled_requests.all_requests())
        self.previous_batch = None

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

        torch.cuda.current_stream().synchronize()
        self._consume_previous_batch_for_rebalance()
        if self._kv_defer_close_armed:
            self.kv_cache_manager.flush_deferred_closes()
        self._rebalance_kv_pools_now()

    def _rebalance_kv_pools_now(self) -> None:
        """Suspend every active request, ``adjust()``, resume.

        The caller guarantees quiescence -- no forward may be in flight and
        no _KVCache may be mid-update -- because ``adjust()`` moves pages
        underneath whatever holds them.
        """
        mgr = self.kv_cache_manager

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

        for req in paused:
            mgr.resume_request(req)
        self._resume_padding_dummies_after_rebalance(mgr, paused_dummies)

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

        torch.cuda.current_stream().synchronize()
        if self.pp_multi_stream_sample:
            # Sampling for the last microbatch runs on its own stream; its
            # writes must land before pages move underneath them.
            self.sample_stream.synchronize()
        self._rebalance_kv_pools_now()
        self._pp_rebalance_drain_iters = None

    def _suspend_padding_dummies_for_rebalance(
            self, mgr: KVCacheManagerV2) -> List[Tuple[int, LlmRequest]]:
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

        Returns the ``(draft_len, dummy)`` pairs that were suspended.
        """
        runner = getattr(self.model_engine, "cuda_graph_runner", None)
        if runner is None:
            return []
        suspended: List[Tuple[int, LlmRequest]] = []
        for draft_len, dummy in runner.padding_dummy_requests.items():
            if mgr.is_request_active(dummy.py_request_id):
                mgr.suspend_request(dummy)
                suspended.append((draft_len, dummy))
        return suspended

    def _resume_padding_dummies_after_rebalance(
            self, mgr: KVCacheManagerV2,
            suspended: List[Tuple[int, LlmRequest]]) -> None:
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
        for draft_len, dummy in suspended:
            if mgr.resume_request(dummy):
                continue
            logger.warning(
                "Could not resume the CUDA graph padding dummy request "
                f"(draft_len={draft_len}) after a KV pool rebalance; "
                "releasing it and falling back to lazy re-creation.")
            runner.release_padding_dummy(self.resource_manager, draft_len)

    @contextmanager
    def control_action(self,
                       *,
                       drain: bool = True,
                       control_id: Optional[str] = None):
        """Run an action at a scheduler step boundary.

        drain=True  (default): block until ``active_requests`` and
                               ``waiting_queue`` are empty before yielding.
        drain=False: yield at the next step boundary without draining.
                     In-flight requests keep their KV caches across the
                     action; same-batch requests fetched after the sentinel
                     are parked until the ``with`` block exits.
        """

        if self.dist.rank == 0:
            self.executor_request_queue.enqueue_control_request(
                drain=drain, control_id=control_id)

        self.control_request_barrier.wait()

        try:
            yield self
        finally:
            self.control_action_done.set()
            self.control_request_barrier.clear()

    def _wait_for_model_engine_input_copy(self):
        wait_for_input_copy = getattr(self.model_engine, "wait_for_input_copy",
                                      None)
        if wait_for_input_copy is not None:
            wait_for_input_copy()

    def _gen_admit_post_launch_supported(self) -> bool:
        """Whether post-launch admission applies to this executor.

        The pass runs in the overlap loop of a disagg server with tensor
        parallelism only (every rank fetches and admits the same requests at
        the same point of the loop), on KVCacheManagerV2, outside the gen-only
        benchmark mode (which has no generation-init receive), and not on a
        server declared context-only (``llm_args.context_only``). It is
        turned on by the first generation-only request.
        """
        llm_args = getattr(self, "llm_args", None)
        return (self.kv_cache_transceiver is not None
                and not self.disable_overlap_scheduler
                and self.dist.pp_size == 1 and not self.enable_attention_dp
                and self._is_kv_manager_v2
                and hasattr(self.kv_cache_manager, "prepare_disagg_gen_init")
                and not is_gen_only_no_context_benchmark()
                and getattr(llm_args, "context_only", False) is not True)

    def _init_gen_admit_post_launch(self) -> bool:
        """Set the post-launch gate at init; True if the pass may ever run.

        Armed (turned on by the first generation-only request); off where
        ``_gen_admit_post_launch_supported()`` fails.
        """
        supported = self._gen_admit_post_launch_supported()
        mode = "auto" if supported else "off"
        self._gen_admit_post_launch = mode == "on"
        self._gen_admit_post_launch_armed = mode == "auto"
        return mode != "off"

    def _enable_gen_admit_post_launch_on(
            self, new_requests: List[LlmRequest]) -> None:
        """Turn the armed post-launch pass on at the first generation-only request.

        Called with the requests one fetch activated, which are the same on
        every rank of a tensor-parallel server (the only kind the pass runs
        on), so every rank turns it on in the same iteration. The pass this
        fetch belongs to schedules and admits as before; the post-launch pass
        runs from this iteration's launch on. Once on, it stays on.
        """
        if not any(
                getattr(req, "is_generation_only_request", False) is True
                for req in new_requests):
            return
        self._gen_admit_post_launch_armed = False
        self._gen_admit_post_launch = True
        logger.info(f"rank {self.dist.rank}: post-launch generation admission "
                    "on (first generation-only request)")

    @staticmethod
    def _env_tokens(name: str) -> int:
        """Non-negative integer env knob (0 when unset or invalid)."""
        raw = os.environ.get(name, "0")
        try:
            return max(0, int(raw))
        except ValueError:
            logger.warning(f"{name}={raw!r} ignored: not an integer")
            return 0

    def _flush_deferred_closes_after_launch(self, can_queue: bool) -> None:
        """Post-launch flush of deferred closes (TRTLLM_KV_DEFER_CLOSE=1).

        With TRTLLM_DISAGG_GEN_FREE_CHUNK_TOKENS and a queued forward to cover
        it, the flush releases a bounded amount of capacity per step; without
        a queued forward, it drains the queue.
        """
        manager = self.kv_cache_manager
        budget = self._gen_free_chunk_tokens if can_queue else 0
        if budget:
            manager.flush_deferred_closes(budget)
        else:
            manager.flush_deferred_closes()

    def _gen_admit_chunk_tokens_from_env(self) -> int:
        """Tokens of generation-init KV one post-launch pass may allocate (0 = unbounded)."""
        raw = os.environ.get("TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS", "0")
        try:
            tokens = int(raw)
        except ValueError:
            logger.warning(
                f"TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS={raw!r} ignored: not an integer"
            )
            return 0
        if tokens <= 0:
            return 0
        if not hasattr(self.kv_cache_manager, "prepare_disagg_gen_init_step"):
            logger.warning(
                "TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS ignored: the KV "
                "cache manager has no stepped generation-init path")
            return 0
        logger.info(
            f"TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS={tokens}: post-launch "
            "generation-init allocation grows by at most this many "
            "tokens per step")
        return tokens

    @nvtx_range("_gen_admit_after_launch")
    def _gen_admit_after_launch(self) -> None:
        """Fetch new requests and admit generation-init requests post-launch.

        Runs once this step's forward is queued and before the wait on the
        previous step. The next
        scheduling pass then skips its own fetch and leaves
        DISAGG_GENERATION_INIT requests out of the scheduler, so each request
        is fetched and admitted exactly once, by the same steps the scheduler
        takes: KV allocation for the full prompt (``prepare_disagg_gen_init``),
        then transfer-window admission and the receive start.
        """
        self._post_launch_new_requests.extend(
            self._fetch_and_activate_new_requests())
        self._post_launch_fetched = True
        if self.should_stop_processing:
            return
        init_state = LlmRequestState.DISAGG_GENERATION_INIT
        pending = [
            req for req in self.active_requests if req.state == init_state
            and req.py_request_id not in self.inflight_req_ids
        ]
        if not pending:
            return
        # Allocation rewrites host page-index rows; wait for the queued step's
        # input copy first, as scheduling does.
        self._wait_for_model_engine_input_copy()
        fitting = self._prepare_gen_init_in_order(pending)
        admitted, _ = self.disagg.admit(fitting)
        self.disagg.receive_gen_init(admitted)

    def _prepare_gen_init_in_order(
            self, pending: List[LlmRequest]) -> List[LlmRequest]:
        """Allocate KV for generation-init requests in arrival order.

        With the generation-init fit gate (TLLM_KV_DISAGG_GEN_FIT_GATE) this
        is one gate pass, as in the scheduler: a resident generation request
        without an active cache, or a refused request, blocks every later
        generation-init of the pass.
        """
        manager = self.kv_cache_manager
        gate = getattr(manager, "disagg_gen_fit_gate", None)
        if self._gen_admit_chunk_tokens > 0:
            return self._prepare_gen_init_stepped(pending, gate)
        if gate is None:
            return [
                req for req in pending if manager.prepare_disagg_gen_init(req)
            ]
        gate.begin_pass(
            sum(1 for req in self.active_requests
                if req.is_generation_in_progress_state
                and not req.is_generation_to_complete_state
                and not manager.is_request_active(req.py_request_id)))
        fitting = []
        try:
            for req in pending:
                if gate.pass_blocked:
                    gate.note_fifo_blocked()
                elif manager.prepare_disagg_gen_init(req):
                    fitting.append(req)
                else:
                    gate.note_refused(req.py_request_id)
        finally:
            gate.end_pass()
        return fitting

    def _prepare_gen_init_stepped(self, pending: List[LlmRequest],
                                  gate) -> List[LlmRequest]:
        """``_prepare_gen_init_in_order`` under a per-pass allocation budget.

        TRTLLM_DISAGG_GEN_ADMIT_CHUNK_TOKENS: the pass grows generation-init
        caches in arrival order by at most that many tokens in total. A request
        whose target does not fit the remaining budget grows by what is left
        and ends the pass; it continues in the next pass and every later
        generation-init waits behind it, as behind a refusal (FIFO). With the
        fit gate, the gate is consulted once per request, when its cache is
        created; a growing request already holds its cache.
        """
        manager = self.kv_cache_manager
        budget = self._gen_admit_chunk_tokens
        fitting = []
        if gate is not None:
            gate.begin_pass(
                sum(1 for req in self.active_requests
                    if req.is_generation_in_progress_state
                    and not req.is_generation_to_complete_state
                    and not manager.is_request_active(req.py_request_id)))
        try:
            for req in pending:
                if budget <= 0 or (gate is not None and gate.pass_blocked):
                    if gate is not None:
                        gate.note_fifo_blocked()
                    continue
                status, grown = manager.prepare_disagg_gen_init_step(
                    req, budget)
                budget -= grown
                if status is True:
                    fitting.append(req)
                elif status is None:
                    budget = 0
                elif gate is not None:
                    gate.note_refused(req.py_request_id)
        finally:
            if gate is not None:
                gate.end_pass()
        return fitting

    @nvtx_range("_lookahead_admit_context")
    def _lookahead_admit_context(self,
                                 scheduled_batch: ScheduledRequests) -> None:
        """Let the V2 scheduler prepare the next context pass's admissions now.

        Runs once this step's forward is queued and before the wait on the
        previous step, on host time that wait would otherwise leave idle; see
        ``ContextAdmissionLookahead``. Like scheduling, admission rewrites host
        page-index rows, so before its first change it waits for the queued
        step's input copy.
        """
        self.scheduler.lookahead_admit_context(
            self.active_requests,
            self.inflight_req_ids,
            scheduled_batch.generation_requests,
            before_first_change=self._wait_for_model_engine_input_copy)

    def _step_loop_stream(self):
        """The stream the overlap loop's thread makes current.

        ``nullcontext()`` (the thread's own current stream) unless the model's
        runtime hooks declare ``step_loop_on_execution_stream``; then the
        execution stream, so the sampler and the next step's input preparation
        queue behind the forward on one stream (see ``RuntimeHooks``).
        """
        model = getattr(self.model_engine, "model", None)
        if model is not None and runtime_hooks_of(
                model).step_loop_on_execution_stream:
            logger.info(
                "[PyExecutor] overlap loop runs on the execution stream "
                f"{self.execution_stream} (runtime hook).")
            return torch.cuda.stream(self.execution_stream)
        return nullcontext()

    def _inflight_has_open_chunk(self) -> bool:
        """True if the batch in flight holds a context chunk that is not its prompt's last one. Its requests were moved
        to their next chunk right after that forward was launched (_update_request_states), so a non-final chunk shows
        as context left to compute."""
        prev = self.previous_batch
        if prev is None or prev.scheduled_requests is None:
            return False
        for req in prev.scheduled_requests.context_requests:
            if req.state != LlmRequestState.GENERATION_COMPLETE and req.context_remaining_length > 0:
                return True
        return False

    def _executor_loop_overlap(self) -> None:
        torch.cuda.set_device(self.device_id)
        # ensure the context is created, otherwise, some MPI calls will fail.
        CUASSERT(cudart.cudaSetDevice(self.device_id))
        self._kv_defer_close_armed = (
            self._is_kv_manager_v2
            and self.kv_cache_manager.arm_deferred_close(True))
        with self._step_loop_stream(), self._profiler(
        ) as profile_step, self.hang_detector:
            iter_start_time = time.time()
            iter_stats = None
            target_inputs = None
            previous_tensors_device = None
            can_forward = not self.is_benchmark_disagg
            while True:
                self.hang_detector.checkpoint()
                self._arm_native_watchdog()
                profile_step()
                if self.enable_iter_perf_stats:
                    iter_start_time = time.time()
                ht = getattr(self, "_host_timer", None)
                if ht is not None and self.is_warmup:
                    ht = None
                self._ht_cur = ht  # (the sub-timers of the hooks this iteration calls: _host_sub)
                if ht is not None:
                    ht.begin(self.iter_counter)
                    if getattr(
                            ht, "gil", False
                    ):  # TLLM_HOST_PHASE_GIL=1 (0.1-0.2 ms a step with other Python threads)
                        with ht.sub("gil_probe"):
                            time.sleep(
                                0
                            )  # how long the executor thread waits to get the GIL back

                if self._resource_governor_enabled:
                    self._sync_and_process_resource_governor_queue()

                if self._is_kv_manager_v2 and self._can_pause_for_rebalance():
                    self._maybe_rebalance_kv_pools()

                self.disagg.handle_errors_synced()
                with _host_sub(self, "parked_dispatch"):
                    self._dispatch_parked_prefix_loads()
                with _host_sub(self, "verdicts"):
                    self._kv_pool_restart_bad_verdicts()

                # Need to wait for the copy of previous iteration before
                # modifying any host memory copied to GPU. Scheduler V2
                # modifies the host page table, so wait before scheduling.
                # This wait is also needed for legacy scheduler, but it can
                # be pushed later, e.g. before DecoderRunner._prepare_inputs().
                if self.dwdp_manager is not None and getattr(
                        self.dwdp_manager, "jit_form_enabled", False):
                    # TRTLLM_DWDP_JIT_FORM_LAYERS: form the next batch near the end of the forward in flight.
                    # TRTLLM_DWDP_JIT_EXEMPT_CHUNKED=1: not while that forward carries a non-final chunk of a prompt.
                    if not (_JIT_EXEMPT_CHUNKED
                            and self._inflight_has_open_chunk()):
                        self.dwdp_manager.wait_near_end()
                with _host_sub(self, "input_copy_wait"):
                    self._wait_for_model_engine_input_copy()
                if ht is not None:
                    ht.mark("head")
                scheduled_batch, iter_stats = self._prepare_and_schedule_batch()
                if ht is not None:
                    ht.mark("schedule")

                if scheduled_batch is None:
                    self._flush_pending_transfer_responses()
                    self._event_loop_completed = True
                    break

                can_forward, should_retry = self._check_benchmark_disagg_gate(
                    scheduled_batch, can_forward)
                if should_retry:
                    self._release_unused_connector_reservations()
                    if self._is_kv_manager_v2:
                        self._revert_gen_alloc(scheduled_batch)
                        self._terminate_recompute_paused_requests(
                            scheduled_batch)
                        self._pause_recompute_paused_requests(scheduled_batch)
                    self._finalize_adp_dummy_allocation(False)
                    self._flush_pending_transfer_responses()
                    continue

                if (self._mm_encoder_item_scheduling_enabled
                        and scheduled_batch.scheduled_mm_encoder_items):
                    self._forward_multimodal_encoder_step(scheduled_batch)

                if self._is_kv_manager_v2:
                    self._terminate_recompute_paused_requests(scheduled_batch)
                else:
                    self._terminate_requests(scheduled_batch.paused_requests)

                gpu_forward_events_from_perf_pool = False
                early_prev_done = False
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
                if ht is not None:
                    ht.mark("can_queue")
                first_can_queue = can_queue
                self._release_unused_connector_reservations(
                    scheduled_batch if can_queue else None)

                if can_queue:
                    self._prepare_disagg_gen_transmission_complete(
                        scheduled_batch)

                    has_draft_batch = self.drafter is not None and self.previous_batch is not None and self.use_spec_decode and self.drafter.should_forward_draft_model(
                        scheduled_batch)
                    # Reset the draft tokens to avoid preparing resources for the draft model.
                    if self.drafter is not None and self.use_spec_decode and not has_draft_batch:
                        self.use_spec_decode = False
                        # We are not running the draft model. Remove the draft tokens and turn off spec
                        # decode so that the requests get handled correctly.
                        # One corner case: when we have at least one context request, we have to keep spec
                        # dec on. This ensures that we capture hidden states for requests that haven't done
                        # prefill yet.
                        self.use_spec_decode = False
                        self.model_engine.enable_spec_decode = scheduled_batch.num_context_requests > 0
                        if not self.model_engine.enable_spec_decode:
                            for request in scheduled_batch.all_requests():
                                request.py_draft_tokens = []

                    self._handle_dynamic_draft_len(scheduled_batch)

                    self._maybe_record_hang_diagnostic_phase(
                        "preparing_resources", scheduled_batch)
                    with _host_sub(self, "prepare_resources"):
                        self.resource_manager.prepare_resources(scheduled_batch)
                    self._l1_scheduling_gate(False)

                if self._kv_connector_moves_kv:
                    with _host_sub(self, "handle_metadata"):
                        self.kv_connector_manager.handle_metadata()

                if can_queue and self._kv_connector_moves_kv:
                    # Reuse the connector vote after preparation, preserving
                    # local readiness for processing the previous batch.
                    # Without a KV-moving connector can_queue and
                    # can_queue_this_rank are left as the base computed them.
                    _mcb_pre = self._mcb_pre_park(
                        scheduled_batch) if _MCB_DIAG else None
                    can_queue, can_queue_this_rank = self._kv_connector_start_batch(
                        scheduled_batch)
                    if _mcb_pre is not None:
                        self._mcb_post_park(scheduled_batch, _mcb_pre)
                elif self._kv_connector_moves_kv:
                    can_queue, can_queue_this_rank = self._can_queue(
                        scheduled_batch)
                    if not can_queue:
                        # The metadata bound above will not be saved: undo its save listing.
                        self.kv_connector_manager.revert_unforwarded_saves()
                        if self._in_pass_gate is not None:
                            self.kv_connector_manager.revert_unforwarded_landing(
                            )
                elif can_queue and self._head_split_regather:
                    # KV pool hooks, no connector: the head-split rows of the batch as it will forward
                    can_queue, can_queue_this_rank = self._can_queue(
                        scheduled_batch)
                self._note_forward_verdict(scheduled_batch, first_can_queue,
                                           can_queue)

                if not can_queue:
                    self._revert_gen_alloc(scheduled_batch)
                self._finalize_adp_dummy_allocation(can_queue)
                if ht is not None:
                    ht.mark("resources")

                if not can_queue and scheduled_batch.encoder_requests:
                    self._run_encoder_step(scheduled_batch.encoder_requests)

                # If the batch is not empty on this rank, but empty on other ranks,
                # we need to delay the update of the previous batch's sample state,
                # and let the later iteration to update it. Unless the veto
                # persists: then every rank drains its previous batch now
                # (_veto_drain_due), or its requests' responses, KV sends
                # and pages wait for a forward that may never come.
                drain_previous_batch = self._veto_drain_due(can_queue)
                should_process_previous_batch = (can_queue
                                                 or not can_queue_this_rank
                                                 or drain_previous_batch)
                if can_queue:

                    # The generation requests that do not have batch_idx
                    # need to be in front of the batch due to the assumptions
                    # made in model_engine.py::_forward_step. This is only important
                    # for disaggregated serving. For non-disaggregated serving,
                    # the generation requests always have batch_idx.
                    scheduled_batch.generation_requests = sorted(  # stable sort
                        scheduled_batch.generation_requests,
                        key=lambda req: int(req.py_batch_idx is not None),
                    )

                    if self.kv_cache_transceiver:
                        # Return the first token to the client (held for the iteration's response gather under
                        # TLLM_ADP_CTX_ONE_RESPONSE_GATHER)
                        with _host_sub(self, "ctx_gate"):
                            self._call_holding_responses(
                                self._handle_first_token_response,
                                scheduled_batch)

                    # init_disagg_gen_requests must be before engine forward, where the prev_seq_slot is updated.
                    if self.guided_decoder is not None and self.kv_cache_transceiver:
                        self.guided_decoder.add_batch(scheduled_batch)
                        self.guided_decoder.init_disagg_gen_requests()

                    previous_tensors = self.previous_batch and self.previous_batch.sample_state
                    # If there are previous draft tokens, we need to update the target requests to accept some draft tokens.
                    # When there's any accepted tokens, we can't directly use the previous batch's outputs in this iteration for the target model,
                    # so we'll set the target model's input to None and skip updating the target requests after target model forward.
                    use_previous_draft_tokens = self.has_previous_draft_tokens

                    target_inputs = None

                    if has_draft_batch:
                        self.execution_stream.wait_stream(
                            torch.cuda.current_stream())
                        with torch.cuda.stream(self.execution_stream):
                            target_inputs = self._handle_speculative_decoding(
                                scheduled_batch, previous_tensors,
                                previous_tensors_device)
                        torch.cuda.current_stream().wait_stream(
                            self.execution_stream)

                    # Use the draft_model's outputs if we've launched the draft model.
                    # Otherwise, use the previous batch's outputs.
                    if (target_inputs is not None
                            and target_inputs.next_draft_tokens
                            is not None) or use_previous_draft_tokens:
                        previous_tensors_device = target_inputs
                    else:
                        previous_tensors_device = self.previous_batch and self.previous_batch.sample_state and self.previous_batch.sample_state.device

                    scheduled_batch_stats = (
                        self._collect_scheduled_batch_stats(scheduled_batch)
                        if iter_stats is not None else None)

                    early_prev_hook = False
                    if (self._early_prev_batch and not has_draft_batch
                            and self._previous_batch_early_eligible()):
                        if self._previous_batch_ready_or_wait():
                            self._process_previous_batch_early()
                            early_prev_done = True
                        elif self._early_prev_batch == 3 and self.dwdp_manager is not None:
                            early_prev_hook = self._arm_previous_batch_layer_hook(
                            )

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

                    if ht is not None:
                        ht.mark("pre_forward")
                        ht.note_batch(
                            getattr(r, "py_request_id", id(r))
                            for r in scheduled_batch.generation_requests)
                        if ht.gap_probe is not None:
                            ht.gap_probe.record_start(self.iter_counter)
                    with self.perf_manager.record_perf_events(
                            gpu_forward_start, gpu_forward_end) as fwd_timing:
                        with self._step_scope(scheduled_batch):
                            if self.dwdp_manager is not None:
                                self.dwdp_manager.prefetch_first_layers()
                            try:
                                batch_outputs = self._forward_step(
                                    scheduled_batch, previous_tensors_device)
                            finally:
                                if early_prev_hook:
                                    early_prev_done = self._disarm_previous_batch_layer_hook(
                                    )
                    if ht is not None:
                        ht.mark("forward")
                        ht.note_launch()
                    self.disagg.commit_deferred_gen_receives()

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
                        # In-pass loads of this batch and the dropped previous one: never settled, retired once their
                        # loads have an outcome (their passes release on their own).
                        self._drop_landings(
                            scheduled_batch,
                            None if early_prev_done else self.previous_batch)
                        prev = self.previous_batch
                        if (prev is not None
                                and prev.gpu_forward_events_from_perf_pool
                                and not early_prev_done):
                            self.perf_manager.release_forward_timing_events(
                                prev.gpu_forward_start_event,
                                prev.gpu_forward_end_event)
                        self.previous_batch = None
                        self.has_previous_draft_tokens = False
                        target_inputs = None
                        previous_tensors_device = None
                        if gpu_forward_events_from_perf_pool:
                            self.perf_manager.release_forward_timing_events(
                                gpu_forward_start, gpu_forward_end)
                            gpu_forward_events_from_perf_pool = False
                    else:
                        self._maybe_prefetch_next_iter_mm_encoders(
                            scheduled_batch)

                if self._rt_budget is not None and self._rt_budget.on():
                    # Preadmit (fetch + gen-init allocation), closes, _kv_pool_after_launch within the budget
                    self._rt_budget.post_slot(can_queue)
                else:
                    if self._kv_defer_close_armed:
                        # Close the caches of requests that finished in the
                        # previous iteration here, after this iteration's forward
                        # step is queued and before waiting for the previous one.
                        self._flush_deferred_closes_after_launch(can_queue)
                    self._kv_pool_after_launch()
                    if (can_queue and self._gen_admit_post_launch
                            and self.active_requests):
                        self._gen_admit_after_launch()

                if can_queue and self._context_admission_lookahead:
                    self._lookahead_admit_context(scheduled_batch)

                if (self.previous_batch is not None
                        and should_process_previous_batch
                        and not early_prev_done):
                    gca = getattr(self, "_gc_aligned", None)
                    if gca is not None:  # TLLM_EXECUTOR_GC_ALIGNED: collect while the previous step's GPU runs
                        sev = getattr(self.previous_batch.sample_state,
                                      "sampler_event", None)
                        cev = getattr(sev, "cuda_event", sev)
                        gca.in_gap(self.iter_counter,
                                   lambda: cev is not None and not cev.query())
                        if self.iter_counter % 1000 == 0:
                            logger.info(
                                f"gc-aligned rank {self.dist.rank} iter {self.iter_counter}: {gca.stats()}"
                            )
                    if ht is not None:
                        # Wait here, on the event _update_requests waits on, to time the wait apart from the update.
                        ht.mark("update")
                        prev_event = getattr(self.previous_batch.sample_state,
                                             "sampler_event", None)
                        if prev_event is not None:
                            prev_event.synchronize()
                        ht.mark("wait")
                        ht.note_wait_done()
                    self._update_requests_settling_landings(
                        self.previous_batch.scheduled_requests,
                        self.previous_batch.sample_state)
                    # Turning off speculative decoding when Acceptance Rate is low.
                    # In overlap scheduler path, it will do an extra iter with spec decode on.
                    if self.speculation_gate is not None:
                        self._update_batch_acceptance_rate(
                            self.previous_batch.scheduled_requests,
                            self.previous_batch.sample_state,
                            iteration_id=self.iter_counter)

                    self._send_kv_async(
                        self.previous_batch.scheduled_requests.all_requests())

                    # The previous forward is done, so a receive admitted
                    # this iteration (its fence recorded behind that forward)
                    # can start now rather than at the next iteration's poll.
                    # Rank-local; a no-op unless receive fences are polled.
                    self.disagg.publish_ready_gen_receives()

                if self.enable_early_first_token_response:
                    if self.previous_batch is not None and should_process_previous_batch:
                        # Early first-token emission. Must run after
                        # `_update_requests` (so `py_decoding_iter` is current)
                        # and `_send_kv_async` (so disagg ctx state has advanced).
                        self._call_holding_responses(
                            self._emit_first_token_responses,
                            self.previous_batch.scheduled_requests)
                    else:
                        # Pair the attention-DP gather invoked by
                        # `_emit_first_token_responses` on the active branch.
                        self._call_holding_responses(self._enqueue_responses,
                                                     [])

                # Flush outside the conditional so that all DP ranks
                # participate in the tp_gather collective even when
                # should_process_previous_batch differs between ranks
                # (under TLLM_ADP_CTX_ONE_RESPONSE_GATHER: merged into the
                # iteration's response gather, see the method).
                self._flush_pending_transfer_responses_in_loop()

                if self.drafter is not None and self.use_spec_decode and should_process_previous_batch:
                    # Cleanup previous draft resources used in the draft model
                    self.drafter.cleanup_previous_draft_resources()

                if self._is_kv_manager_v2:
                    self._pause_recompute_paused_requests(scheduled_batch)
                else:
                    self._pause_requests(scheduled_batch.paused_requests)
                if ht is not None:
                    ht.mark("mid")

                if can_queue:
                    guided_decoder_failed_requests = None
                    with self.perf_manager.record_perf_events(
                            None, gpu_sample_end) as sample_timing:
                        with self._step_scope(scheduled_batch, phase="sample"):
                            if self.guided_decoder is not None:
                                # add_batch must be called again to have updated new tokens.
                                self.guided_decoder.add_batch(scheduled_batch)
                                guided_decoder_failed_requests = self.guided_decoder.execute(
                                    batch_outputs['logits'])

                            sample_state = self._sample_async(
                                scheduled_batch, batch_outputs)
                    if ht is not None and ht.gap_probe is not None:
                        ht.gap_probe.record_end()

                    assert sample_state is not None, "Sampling failed"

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
                        with _host_sub(self, "context_update"):
                            self._update_v2_context_resources(scheduled_batch)

                if ht is not None:
                    ht.mark("sample")
                if early_prev_done:
                    pass  # processed (and its responses enqueued) before or while this iteration's forward was queued
                elif self.previous_batch is not None and should_process_previous_batch:
                    self._commit_kv_cache_stats(
                        self.previous_batch.scheduled_requests)
                    # _process_previous_batch may terminate requests or resize
                    # generation KV caches, both of which can mutate V2 page
                    # indices used by the current batch's input preparation.
                    self._wait_for_model_engine_input_copy()
                    self._process_previous_batch()
                    self.perf_manager.compute_batch_gpu_times(
                        self.previous_batch.scheduled_requests.all_requests())
                else:
                    self._enqueue_responses([])
                if ht is not None:
                    ht.mark("process_prev")

                # Drain buffers from the (per-rank-divergent)
                # _process_previous_batch above; rank-symmetric companion to
                # the _enqueue_responses([]) call in the else branch.
                self.disagg.handle_timeouts_synced()
                self._flush_iter_stats_synced()

                # Call set_exclude_last_generation_logits after _process_previous_batch.
                # If set before, the response of a request may be incorrect, as it will
                # use the wrong indices for generation logits when streaming is enabled.
                if can_queue:
                    self._update_generation_requests_that_will_complete_next_iteration(
                        scheduled_batch.generation_requests)

                if can_queue:
                    if self.perf_manager.enabled:
                        self.perf_manager.save_timing_to_requests(
                            scheduled_batch.all_requests(), gpu_forward_start,
                            gpu_forward_end, gpu_sample_end,
                            fwd_timing.start_time, fwd_timing.end_time,
                            sample_timing.start_time, sample_timing.end_time)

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
                        gpu_forward_events_from_perf_pool)
                elif not can_queue_this_rank or drain_previous_batch:
                    # If the batch is empty on this rank, we need to clear the previous batch.
                    # A drained previous batch was processed above, as on an empty rank.
                    self.previous_batch = None

                self.disagg.check_transfer_timeouts(
                    only_with_context_sends=True)

                if not self.enable_attention_dp:
                    with _host_sub(self, "connector_terminate"):
                        self._kv_connector_terminate_requests()

                if not can_queue:
                    self.disagg.pace_idle()

                if ht is not None:
                    ht.mark("tail")
                    ht.end()
                self.iter_counter += 1
        if self._kv_defer_close_armed:
            self._kv_defer_close_armed = False
            self.kv_cache_manager.arm_deferred_close(False)

    @nvtx_range("_accept_draft_tokens")
    def _accept_draft_tokens(
        self, scheduled_batch: ScheduledRequests,
        target_outputs: SampleStateTensors,
        target_inputs: Optional[SampleStateTensors]
    ) -> Tuple[SampleStateTensorsSpec, Optional[torch.Tensor]]:
        """
        Prepare target device inputs after computing draft token acceptance.

        This function:
        1. If draft tokens exist: compares sampled tokens with draft tokens to compute acceptance
        2. If no draft tokens: directly uses the first sampled token
        3. Creates new_tokens by extracting accepted tokens per request

        Args:
            scheduled_batch: The scheduled requests
            target_outputs: Contains new_tokens [max_draft_len + 1, batch_size, beam_width]
                                or [1, batch_size, beam_width] if no draft tokens
            target_inputs: Contains next_draft_tokens [batch_size, max_draft_len]
        Returns:
            Tuple of:
            - SampleStateTensorsSpec with new_tokens set to accepted tokens,
              new_tokens_lens and next_draft_tokens set to None
            - num_accepted_tokens: [batch_size] tensor with acceptance counts per request,
              or None if no draft tokens
        """
        has_draft_tokens = target_inputs is not None and isinstance(
            target_inputs, SampleStateTensorsSpec
        ) and target_inputs.next_draft_tokens is not None
        target_tokens = target_outputs.new_tokens  # [max_draft_len + 1, batch_size, beam_width] or [1, batch_size, beam_width]
        new_tokens = torch.zeros_like(target_tokens)

        # Squeeze the beam dimension (beam_width=1 for greedy or single beam)
        target_tokens = target_tokens.squeeze(
            -1)  # [max_draft_len + 1, batch_size] or [1, batch_size]

        batch_size = target_tokens.shape[1]
        device = target_tokens.device
        # Compute number of accepted tokens per request
        num_accepted_tokens = torch.zeros(batch_size,
                                          dtype=torch.int32,
                                          device=device)

        if has_draft_tokens:
            # Draft tokens exist, compute acceptance
            draft_tokens = target_inputs.next_draft_tokens  # [batch_size, max_draft_len]
            max_draft_len = draft_tokens.shape[1]

            # Compute number of accepted tokens per request
            # Generation requests: compare with draft tokens to find acceptance
            num_contexts = scheduled_batch.num_context_requests
            if batch_size > num_contexts:
                # Use .T to transpose: [max_draft_len + 1, num_gens] -> [num_gens, max_draft_len + 1]
                gen_target_tokens = target_tokens[:,
                                                  num_contexts:].T  # [num_gens, max_draft_len + 1]

                # Compare draft tokens with target tokens to find acceptance
                # Use cumprod to find the first rejection point
                draft_tokens_gen = draft_tokens[
                    num_contexts:, :].int()  # [num_gens, max_draft_len]
                num_accepted_tokens[num_contexts:] += torch.cumprod(
                    (draft_tokens_gen == gen_target_tokens[:, :max_draft_len]
                     ).int(),
                    dim=-1).sum(dim=1)

            # Vectorized extraction using advanced indexing (no GPU-CPU sync)
            # Use num_accepted_tokens as indices to gather the right tokens
            batch_indices = torch.arange(batch_size, device=device)
            new_tokens[0, :, 0] = target_tokens[num_accepted_tokens,
                                                batch_indices]
        else:
            # No draft tokens to accept, just use the first (and only) sampled token
            batch_indices = torch.arange(batch_size, device=device)
            new_tokens[0, :, 0] = target_tokens[0, batch_indices]

        # Create the updated SampleStateTensorsSpec
        # new_tokens_lens and next_draft_tokens are left as None
        result_tensors = SampleStateTensorsSpec(
            new_tokens=new_tokens,
            log_probs=target_outputs.log_probs,
            new_tokens_lens=None,
            next_draft_tokens=None)

        # Copy logits if available
        if hasattr(target_outputs, 'logits'):
            result_tensors.logits = target_outputs.logits

        return result_tensors, num_accepted_tokens

    def _previous_batch_early_eligible(self) -> bool:
        """TRTLLM_EARLY_PREV_BATCH: the previous batch may be processed before this iteration's forward has been
        fully queued when it holds only context requests on a single-rank executor (no generation-side state
        reads the next batch's metadata)."""
        prev = self.previous_batch
        return not (prev is None or prev.sample_state is None
                    or self.enable_attention_dp
                    or self.enable_early_first_token_response
                    or self.dist.tp_size != 1 or self.dist.pp_size != 1
                    or prev.scheduled_requests.generation_requests or getattr(
                        prev.sample_state, "sampler_event", None) is None)

    def _previous_batch_done(self) -> bool:
        ev = self.previous_batch.sample_state.sampler_event
        try:
            return ((not ev.worker_futures or all(f.done()
                                                  for f in ev.worker_futures))
                    and ev.cuda_event.query()
                    and (ev.side_stream_event is None
                         or ev.side_stream_event.query()))
        except Exception:  # noqa: BLE001
            return False

    def _count_early_prev(self, k: int) -> None:
        c = self._early_prev_counts
        c[k] += 1
        if sum(c) % 500 == 1:
            logger.info(
                f"TRTLLM_EARLY_PREV_BATCH={self._early_prev_batch}: previous batch processed before the "
                f"forward {c[0]}, during it {c[2]}, after it {c[1]} times")

    def _previous_batch_ready_or_wait(self) -> bool:
        """Mode 1 / 3: the previous batch has finished; mode 2: wait for it (its forward is already queued)."""
        ready = self._early_prev_batch == 2 or self._previous_batch_done()
        if ready:
            self._count_early_prev(0)
        elif self._early_prev_batch != 3 or self.dwdp_manager is None:
            self._count_early_prev(1)
        return ready

    def _arm_previous_batch_layer_hook(self) -> bool:
        """Mode 3 (DWDP): while this forward is being queued (the host waits on the weight prefetch between
        layers), process the previous batch at the first layer boundary after it has finished."""
        stream = torch.cuda.current_stream()
        self._early_prev_hook_state = [False]

        def hook():
            st = self._early_prev_hook_state
            if st[0] or not self._previous_batch_done():
                return
            st[0] = True
            with torch.cuda.stream(stream):
                self._process_previous_batch_early()

        self.dwdp_manager.set_layer_hook(hook)
        return True

    def _disarm_previous_batch_layer_hook(self) -> bool:
        self.dwdp_manager.set_layer_hook(None)
        done = self._early_prev_hook_state[0]
        self._count_early_prev(2 if done else 1)
        return done

    def _process_previous_batch_early(self):
        """The overlap loop's post-forward processing of the previous batch, run before queueing this forward
        (ported to the Atrium loop: in-pass landings are settled as in the loop's own path)."""
        prev = self.previous_batch
        self._update_requests_settling_landings(prev.scheduled_requests,
                                                prev.sample_state)
        if self.speculation_gate is not None:
            self._update_batch_acceptance_rate(prev.scheduled_requests,
                                               prev.sample_state,
                                               iteration_id=self.iter_counter)
        self._send_kv_async(prev.scheduled_requests.all_requests())
        self.disagg.publish_ready_gen_receives()
        self._commit_kv_cache_stats(prev.scheduled_requests)
        self._wait_for_model_engine_input_copy()
        self._process_previous_batch()
        self.perf_manager.compute_batch_gpu_times(
            prev.scheduled_requests.all_requests())

    def _process_previous_batch(self):
        self._handle_canceled_requests()
        # Skip iter-1 emission when `_emit_first_token_responses` already
        # handled it.
        finished_requests = self._handle_responses(
            emit_first_iter=not self.enable_early_first_token_response)
        scheduled_requests = self.previous_batch.scheduled_requests
        attn_metadata = getattr(self.model_engine, 'attn_metadata', None)
        kv_cache_dtype_byte_size = getattr(self.model_engine,
                                           'kv_cache_dtype_byte_size', None)
        pool_gen = getattr(self, "_kv_pool_gen", None)
        if pool_gen is not None:
            # TRTLLM_KV_POOL: no resize of a cache the pool gave pages back of
            # (it waits for this batch first; one left out here is counted).
            scheduled_requests = pool_gen.update_batch(scheduled_requests)
        self.resource_manager.update_resources(scheduled_requests,
                                               attn_metadata,
                                               kv_cache_dtype_byte_size)
        if self.enable_kv_cache_events:
            self._add_kv_cache_events()

        if self.enable_iter_perf_stats:
            self._process_iter_stats(finished_requests, self.active_requests,
                                     self.previous_batch)

    def _forward_step_inter_pp(self,
                               scheduled_batch,
                               gpu_forward_start=None,
                               gpu_forward_end=None) -> SampleState:
        with self.perf_manager.record_perf_events(gpu_forward_start,
                                                  gpu_forward_end):
            self._forward_step(scheduled_batch)
        sampler_event = torch.cuda.Event()
        sampler_event.record()
        self._update_request_states(scheduled_batch)
        sampling_requests = scheduled_batch.context_requests_last_chunk + scheduled_batch.generation_requests
        return self.sampler.SampleState(
            requests=sampling_requests,
            sampler_event=SamplerEvent(cuda_event=sampler_event),
            runtime_draft_len=self.model_engine.runtime_draft_len,
        )

    def _validate_token_id_range(self, request: LlmRequest) -> None:
        model = self.model_engine.model
        if not hasattr(model, "lm_head"):
            return

        num_embeddings = model.lm_head.num_embeddings
        end_id = request.py_end_id
        if end_id is not None and (end_id < -1 or end_id >= num_embeddings):
            raise ValueError(f"EndId ({end_id}) is not within acceptable range "
                             f"[-1, {num_embeddings}).")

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

            if not request.check_token_id_range(num_embeddings):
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
        # Compare worst-case, beam-aware demand against every supported KV
        # pool. Reject requests that can never fit so they fail cleanly instead
        # of stalling the scheduler forever.
        for resource_type, required_blocks, primary_capacity in (
                self.resource_manager.get_request_kv_block_budgets(request)):
            if required_blocks > primary_capacity:
                raise ValueError(
                    f"{resource_type.value} requires {required_blocks} KV cache "
                    f"blocks to complete the request, which exceeds its "
                    f"GPU-primary capacity of {primary_capacity} blocks "
                    f"(prompt_len={request.orig_prompt_len}, "
                    f"max_new_tokens={request.max_new_tokens}, "
                    f"beam_width={request.py_beam_width}).")

    def _validate_request(self, request: LlmRequest):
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

        # Perform sampler-specific validation
        self.sampler.validate_request(request)

        # Check if request has enough budget
        self._validate_request_budget(request)

        # Model-specific multimodal admission checks: rejecting here fails
        # only this request; the same condition raised inside forward is
        # handled batch-wide.
        mm_data = getattr(request, 'py_multimodal_data', None)
        if mm_data:
            validate_mm = getattr(self.model_engine.model,
                                  'validate_multimodal_request_data', None)
            if validate_mm is not None:
                validate_mm(mm_data)

    def _adp_light_broadcast_enabled(self) -> bool:
        """Whether the attention-DP request broadcast sends light requests (TLLM_ADP_LIGHT_BROADCAST=1).

        Default off: unset, every rank receives and unpickles every full new request, as in the image. When on,
        rank 0 broadcasts a light view of each new request (the fields that admission and placement read on
        every rank) and, once the router has placed the admitted requests, sends each full request only to the
        rank it is placed on (RequestBroadcaster). It applies to attention DP over MPI without PP or CP, with a
        router that places by token counts (DefaultADPRouter, ConversationAwareADPRouter); the KV-cache-aware
        router (and the kv_prefix placement, needs_prefix_matches) read the prompt tokens on every rank, so under
        them the full broadcast stays. The decision depends
        on configuration only, so every rank takes the same path; set the variable identically on every rank of
        a server. (The int32 LlmRequest build is not part of it.)
        """
        if os.environ.get("TLLM_ADP_LIGHT_BROADCAST", "0") != "1":
            return False
        enabled = (self.enable_attention_dp and self.dist.world_size > 1
                   and not self.dist.has_pp and self.dist.cp_size == 1
                   and not self._disable_mpi and type(self.adp_router)
                   in (DefaultADPRouter, ConversationAwareADPRouter)
                   and not self.adp_router.needs_prefix_matches)
        if self.dist.rank == 0:
            if enabled:
                logger.info(
                    "TLLM_ADP_LIGHT_BROADCAST: the attention-DP request "
                    "broadcast sends light requests; each full request goes "
                    f"to the rank it is placed on ({type(self.adp_router).__name__})"
                )
            else:
                logger.warning(
                    "TLLM_ADP_LIGHT_BROADCAST is set but the full attention-DP "
                    "request broadcast is used: the light broadcast needs "
                    "attention DP over MPI without PP or CP and a "
                    "DefaultADPRouter or ConversationAwareADPRouter without "
                    "kv_prefix placement "
                    f"(router: {type(self.adp_router).__name__})")
        return enabled

    def _fast_request_build_enabled(self) -> bool:
        """Whether new LlmRequests take the prompt as an int32 array (TLLM_INT32_REQUEST_BUILD=1).

        Default off. When set, every rank first builds a small LlmRequest that way (probe_fast_input_tokens, which
        needs those bindings) and the results are all-gathered: the array build is used only if it works on every
        rank, so all ranks build the same way and a failure (e.g. the image's bindings) becomes one warning, not an
        exception. The LlmRequest is the same either way.
        """
        if os.environ.get("TLLM_INT32_REQUEST_BUILD", "0") != "1":
            return False
        error = probe_fast_input_tokens()
        errors = self.dist.allgather(error) if self.dist.world_size > 1 else [
            error
        ]
        failures = [(rank, e) for rank, e in enumerate(errors) if e is not None]
        if self.dist.rank == 0:
            if failures:
                logger.warning(
                    "TLLM_INT32_REQUEST_BUILD: the int32 array build of new "
                    f"LlmRequests failed its startup check on {len(failures)} "
                    f"rank(s) (rank {failures[0][0]}: {failures[0][1]}); every "
                    "rank uses the list build")
            else:
                logger.info(
                    "TLLM_INT32_REQUEST_BUILD: new LlmRequests take the "
                    "prompt as an int32 array")
        return not failures

    def _holds_context_work(self) -> bool:
        """Whether the next step already has context work without new requests:
        a waiting request that is not generation-only, or an active request
        still in CONTEXT_INIT."""
        return any(item.request.request_type !=
                   RequestType.REQUEST_TYPE_GENERATION_ONLY
                   for item in self.waiting_queue) or any(
                       request.is_context_init_state
                       for request in self.active_requests)

    def _prefix_pull_wake(self) -> None:
        """Any thread (TLLM_KV_PREFIX_PULL): one loop iteration on every rank when rank 0 waits
        on its request queue. A prefix-load completion that names no load rides the request
        broadcast and every rank drops it (no-op); nothing is queued while the queue holds
        items (the loop is iterating then)."""
        r1 = self._idle_waker
        if r1 is not None:
            # one queued wake token at a time (cleared when a fetch dequeues it),
            # independent of the other items the queue holds.
            r1.wake()
            return
        q = self.executor_request_queue
        rq = q.request_queue
        if not q.active or not rq.empty():
            return
        with q.enqueue_lock:
            rq.put(
                RequestQueueItem(PREFIX_LOAD_COMPLETION_REQUEST_ID,
                                 finished_prefix_load_ids=[]))

    def _fetch_and_enqueue_requests(self, waiting_queue: WaitingQueue,
                                    total_num_live_requests: int) -> None:
        """Fetch requests from request_queue and enqueue to waiting_queue."""
        connector = self.kv_connector_manager
        connector_adp = connector is not None and getattr(
            connector, "enable_attention_dp", False) is True
        if connector_adp:
            # Attention DP: each rank owns its reservations, so it retires its
            # own completed prefix loads here, before this iteration schedules;
            # rank 0 broadcasts none (its ids name nothing on other ranks).
            if connector.prefix_reservations_enabled and connector.has_pending_loads(
            ):
                self._defer_connector_load_cancellations()
                with _host_sub(self, "landing_poll"):
                    landed = connector.apply_local_prefix_load_completions()
                if landed:
                    self._restart_failed_connector_loads()
        control_pending = len(self.control_requests) != 0
        # ADP polls owner-local completions before routing. All owners must
        # skip this broadcast together while a control request drains. TP
        # still needs the broadcast to deliver rank-zero prefix completions.
        if control_pending and (self.enable_attention_dp or not (
                connector is not None and connector.prefix_reservations_enabled
                and connector.has_pending_loads())):
            return

        # Calculate timeout. Never wait once the shutdown sentinel has been
        # consumed: no further item will arrive to wake a blocking get(), so
        # blocking would keep the loop from reaching the
        # `should_stop_processing` check that ends it, deadlocking shutdown()
        # on `shutdown_event`.
        idle = (total_num_live_requests == 0 and len(waiting_queue) == 0
                and not self.is_shutdown
                and not self._has_pending_connector_transfers()
                and (not getattr(self, "_always_step", False)
                     or getattr(self, "_always_step_idle_run", False)))
        if idle and self._kv_defer_close_armed:
            # No forward step is coming to flush the caches of the requests
            # that just finished, so close them before waiting: the next
            # request then sees their pages and last blocks when scheduled.
            self.kv_cache_manager.flush_deferred_closes()
        dump = getattr(self, "_hang_dump", None)
        if idle and dump is not None:
            # Every rank waits for requests below (rank 0 on its queue, the others in the request broadcast): a wait,
            # not a stall, for TLLM_HANG_DUMP_S's GIL-free watchdog (re-armed once the broadcast returns).
            dump.pause_native()
        if idle:
            # In Ray path (TLLM_DISABLE_MPI=1), use a periodic heartbeat timeout so rank 0
            # reaches the broadcast path regularly to prevent trtllm-serve timeout when idle.
            timeout = datetime.timedelta(
                seconds=1200) if self._disable_mpi else None
        else:
            timeout = datetime.timedelta(0)

        # Fetch requests from rank 0
        new_requests = []
        if self.dist.rank == 0 and not control_pending:
            # Process accumulated requests that were queued during control request handling.
            if len(self.request_accumulated) != 0:
                new_requests.extend(self.request_accumulated)
                self.request_accumulated.clear()
                # Reset timeout to 0 to avoid hanging when no new requests are available
                timeout = datetime.timedelta(0)
            r1 = self._idle_waker
            if r1 is None:
                with self.hang_detector.pause():
                    new_requests.extend(
                        self.executor_request_queue.get_from_request_queue(
                            timeout))
            else:
                # an idle wait never blocks past the heartbeat and never blocks while a
                # prefix-pull message waits in the inbox; the stats line is rank 0's evidence.
                idle_waker_wait = idle and (timeout is None
                                            or timeout.total_seconds() > 0)
                if idle_waker_wait:
                    timeout = r1.idle_timeout(timeout)
                r1_items = []
                r1_t0 = time.monotonic()
                try:
                    with self.hang_detector.pause():
                        r1_items = self.executor_request_queue.get_from_request_queue(
                            timeout)
                finally:
                    r1.after_fetch(r1_items, idle_waker_wait,
                                   time.monotonic() - r1_t0)
                new_requests.extend(r1_items)
                r1.maybe_log(logger.info)

        if connector is not None and not self.enable_attention_dp and self.dist.rank == 0:
            completed = connector.take_finished_prefix_loads()
            if completed:
                # Apply completions even when a shutdown or control item stops
                # consumption of the rest of this request envelope.
                new_requests.insert(
                    0,
                    RequestQueueItem(PREFIX_LOAD_COMPLETION_REQUEST_ID,
                                     finished_prefix_load_ids=completed))

        # Broadcast requests and handle Python objects. RequestBroadcaster probes
        # the request count first and can skip the heavy payload broadcast on
        # empty iterations.
        new_requests, py_request_objects = self.request_broadcaster.broadcast(
            new_requests)
        if dump is not None:
            dump.resume_native()
        if new_requests:
            # Served work is coming (pool loads, admission): stop the idle keepalive now, not at the forward.
            keepalive = getattr(self, "_gpu_keepalive", None)
            if keepalive is not None:
                keepalive.yield_for_work()

        # Validate and filter requests
        new_requests = self._handle_special_queue_items(new_requests)

        # Attach Python objects to requests
        if py_request_objects and (self.dist.tp_size > 1 or self.dist.has_pp
                                   or self.dist.cp_size
                                   > 1) and self.dist.rank > 0:
            attach_py_objects_to_requests(new_requests, py_request_objects)

        waiting_queue.add_requests(new_requests)
        return new_requests

    #: EARLY_LOOKUP_ENV: queue item ids whose predicted rank is kept (oldest dropped first).
    _EARLY_OWNER_CAP = 65536

    def _issue_early_lookups(self, items, all_rank_states, room) -> None:
        """EARLY_LOOKUP_ENV (every rank, the same queue items and states): predict the rank late binding will bind each
        new queued request to (adp_router.predict_bind_ranks), remember it, and on that rank queue the request's
        directory lookup now, from the chain its queue item hashes to (`_queue_item_chain`), so the reply arrives
        while it waits in the queue. Items this rank cannot hash are counted (early_skipped)."""
        from .kv_pool import ctx_side
        pool = ctx_side.active()
        if pool is None:
            return
        owners = predict_bind_ranks(all_rank_states, room,
                                    [(item.id, _queue_item_prompt_len(item))
                                     for item in items])
        me = self.dist.tp_rank
        mine, skipped = [], 0
        for item in items:
            owner = owners.get(int(item.id))
            if owner is None:
                continue
            self._early_owner[int(item.id)] = owner
            if owner == me:
                mine.append(item)
        while len(self._early_owner) > self._EARLY_OWNER_CAP:
            self._early_owner.popitem(last=False)
        tpb = int(getattr(pool, "tokens_per_block", 0) or 0)
        for item in mine:
            made = _queue_item_chain(item, tpb) if tpb > 0 else None
            if made is None:
                skipped += 1
                continue
            hashes, max_end, urid = made
            pool.early_lookup(int(item.id), urid, hashes, max_end)
        if skipped:
            pool.note_early_skipped(skipped)

    def _settle_early_owners(self, all_ranks_new_requests) -> None:
        """EARLY_LOOKUP_ENV, after the (identical) placement: a request bound to another rank than predicted is counted
        there (gate_hold_outstanding_misbound: its gate asks as without the switch) and its early state goes from the
        predicted rank (drop_early)."""
        from .kv_pool import ctx_side
        pool = ctx_side.active()
        me = self.dist.tp_rank
        misbound = 0
        for rank, placed in all_ranks_new_requests.items():
            for item in placed:
                owner = self._early_owner.pop(int(item.id), None)
                if owner is None or owner == rank:
                    continue
                if rank == me:
                    misbound += 1
                if owner == me and pool is not None:
                    pool.drop_early(int(item.id))
        if misbound and pool is not None:
            pool.note_early_misbound(misbound)

    def _get_request_admission_capacity(self) -> int:
        """Return the maximum number of distinct requests admitted at once."""
        if self.enable_attention_dp:
            # Per attention-DP rank, or per attention group (adp_groups).
            return (self.dist.tp_size // getattr(self, "_adp_group_tp", 1) *
                    _adp_route_cap(self))
        gbc = getattr(self, "_gen_burst_cap", None)
        if gbc is not None:
            # Queue-gated cap: it replaces max_batch_size; the prefetch seats ride on top as without it.
            return gbc.cap + getattr(self, "disagg_gen_prefetch_requests", 0)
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
            request = item.request
            if (item.child_req_ids or request is None
                    or getattr(request, "request_type", None)
                    != RequestType.REQUEST_TYPE_GENERATION_ONLY):
                cut = idx
                break
        if cut < len(new_requests):
            waiting_queue.prepend_requests(new_requests[cut:])
        return new_requests[:cut]

    def _configure_benchmark_req_queues_size(self) -> None:
        """Clamp the benchmark fill target to the request admission ceiling."""
        requested_fill_target = int(
            os.environ.get(BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME, 0))
        admission_capacity = self._get_request_admission_capacity()
        self.benchmark_req_queues_size = min(requested_fill_target,
                                             admission_capacity)

        if (requested_fill_target > self.benchmark_req_queues_size
                and self.dist.rank == 0):
            logger.warning(
                f"[PyExecutor] {BENCHMARK_REQ_QUEUES_SIZE_ENV_VAR_NAME} "
                f"requested fill target {requested_fill_target} exceeds the "
                f"executor request admission capacity {admission_capacity}; "
                f"using effective fill target "
                f"{self.benchmark_req_queues_size} to prevent an unreachable "
                f"benchmark disagg fill gate.")

    def _apply_mm_encoder_admission(
            self, waiting_queue: WaitingQueue,
            new_requests: List[RequestQueueItem]) -> List[RequestQueueItem]:
        """Apply MM encoder item/token budgets to capacity-admitted requests.

        Active requests consume this iteration's encoder budget first. New
        requests then preserve waiting-queue FCFS order: once the head request
        cannot make encoder progress, all later requests are deferred and
        prepended to the waiting queue.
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

        for request in self.active_requests:
            state = request.py_mm_encoder_state
            if state is None or is_multimodal_encoder_ready(request):
                continue
            consume_pending(state.encoder_token_lengths,
                            state.pending_item_indices())

        admitted = []
        deferred = []
        blocked = False
        for queue_item in new_requests:
            if blocked:
                deferred.append(queue_item)
                continue
            mm_data = getattr(queue_item.request, "py_multimodal_data", None)
            try:
                item_metadata = (get_multimodal_encoder_item_metadata(mm_data)
                                 if isinstance(mm_data, dict) else None)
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

    def _init_ctx_late_bind(self) -> None:
        """Fair queueing for context admission (TLLM_ADP_CTX_LATE_BIND=<U>, attention DP, default off).

        New requests stay in the waiting queue every rank shares, in arrival
        order, and are bound to a rank only while it holds fewer than U
        unstarted context requests (adp_router.is_unstarted_context): each
        round pops at most the summed room and the router places at most a
        rank's room on it; a request no rank can take goes back to the front
        of the queue. Every rank computes the same pop and placement from the
        allgathered rank states, so the shared queue stays identical.
        """
        self._ctx_late_bind = (ctx_late_bind_slots()
                               if self.enable_attention_dp else 0)
        #: TLLM_ADP_CTX_LATE_BIND_PARK: parked loads off the room, at most this many parked per rank (0: they count)
        self._ctx_late_bind_park = ctx_late_bind_park(
        ) if self._ctx_late_bind else 0
        self._late_bind_held_iters = 0
        self._late_bind_iters = 0
        self._late_bind_requeued = 0
        self._late_bind_max_waiting = 0
        self._late_bind_first_hold_logged = False
        if not self._ctx_late_bind:
            return
        if isinstance(self.adp_router, ConversationAwareADPRouter):
            if self.dist.rank == 0:
                logger.warning(
                    f"{CTX_LATE_BIND_ENV}={self._ctx_late_bind} is set but "
                    "conversation-affinity routing is on; late binding is off")
            self._ctx_late_bind = 0
            self._ctx_late_bind_park = 0
            return
        if self.dist.rank == 0:
            logger.info(
                f"{CTX_LATE_BIND_ENV}={self._ctx_late_bind}: fair queueing for "
                "context admission on: new requests stay in the shared "
                "waiting queue (arrival order) and are bound to a rank only "
                f"while it holds fewer than {self._ctx_late_bind} unstarted "
                f"context requests ({type(self.adp_router).__name__})" +
                (f"; requests parked on a prefix load or bind take no room, a rank holding "
                 f"{self._ctx_late_bind_park} parked takes none (TLLM_ADP_CTX_LATE_BIND_PARK)"
                 if self._ctx_late_bind_park else ""))

    def _init_gen_fit_bind(self) -> None:
        """Fit-aware late binding on the generation server (TLLM_ADP_GEN_FIT_BIND=1, attention DP, default off).

        Installs on the held-KV router (TLLM_ADP_ROUTE_BY_HELD_KV=1) the
        rank's KV room (``_gen_fit_room``: pages a new request may still take
        under the gen-init headroom gate) and the per-request page cost; the
        router then binds a request only to a rank where it fits now, the rest
        waiting at the front of the shared queue (adp_router, GEN_FIT_BIND_ENV).
        Every rank reads the same knob and configuration, so every rank makes
        the same decision; when one precondition is missing the knob is off on
        every rank (rank 0 says why) and placement is unchanged.
        """
        self._gen_fit_active = False
        self._gen_fit_requeued = 0
        self._gen_fit_rounds_held = 0
        self._gen_fit_first_hold_logged = False
        if not gen_fit_bind():
            return
        router = getattr(self, "adp_router", None)
        why = None
        if not self.enable_attention_dp:
            why = "attention DP is off"
        elif type(router) is not DefaultADPRouter or not getattr(
                getattr(router, "_knobs", None), "held_kv", False):
            why = "it needs the default router with TLLM_ADP_ROUTE_BY_HELD_KV=1"
        elif getattr(self, "_ctx_late_bind", 0):
            why = f"{CTX_LATE_BIND_ENV} (context late binding) is on"
        elif getattr(self.dist, "has_cp_helix", False):
            why = "helix context parallelism is on"
        cost = None if why else self._gen_fit_cost()
        if why is None and cost is None:
            why = (
                "the scheduler has no gen-init headroom gate (KV cache "
                "manager v2 with TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS > 0)")
        if why is not None:
            if self.dist.rank == 0:
                logger.warning(f"{GEN_FIT_BIND_ENV}=1 is set but {why}; "
                               "fit-aware late binding is off")
            return
        router.gen_fit = cost
        router.gen_fit_max_rounds = gen_fit_bind_max_rounds()
        router.kv_room_fn = self._gen_fit_room
        self._gen_fit_active = True
        if self.dist.rank == 0:
            logger.info(
                f"{GEN_FIT_BIND_ENV}=1: fit-aware late binding on the "
                "generation server: a new request is bound only to a rank "
                "whose KV pool can admit it now (held-KV key among those); "
                "the rest wait at the front of the shared queue; one unbound "
                f"for {router.gen_fit_max_rounds} rounds reserves the roomiest "
                f"rank until it is bound; page cost {cost}")

    def _gen_fit_cost(self) -> Optional[GenFitCost]:
        """The per-request page cost of fit-aware late binding, from the KV
        cache manager and the scheduler's gen-init growth reserve (None when
        the scheduler has no such gate)."""
        reserve = int(
            getattr(self.scheduler, "_gen_growth_reserve_tokens", 0) or 0)
        if reserve <= 0 or not hasattr(self.scheduler, "_gen_init_headroom"):
            return None
        mgr = self.kv_cache_manager
        tpb = int(getattr(mgr, "tokens_per_block", 0) or 0)
        if tpb <= 0:
            return None
        draft = max(int(getattr(self, "max_draft_len", 0) or 0), 0)
        extra = int(
            getattr(mgr, "_kv_alloc_extra_tokens",
                    getattr(mgr, "num_extra_kv_tokens", 0)) or 0)
        # The gate's growth reserve of one full-attention life cycle:
        # ceil((reserve + draft) / tpb) + 1 pages.
        growth_pages = -(-(reserve + draft) // tpb) + 1
        return GenFitCost(tokens_per_block=tpb,
                          extra_tokens=draft + extra,
                          growth_pages=growth_pages)

    def _gen_fit_room(self, active_requests) -> Tuple[int, int]:
        """This rank's ``(kv_room_pages, kv_room_slots)`` for fit-aware late
        binding: the scheduler's gen-init headroom gate over the requests
        holding KV here, with every request bound here and still waiting for
        admission committed as if admitted, then ``gen_fit_room_of_gate``.
        With the unified KV pool's dirty-byte budget
        (TRTLLM_KV_POOL_KEEP_BUDGET=1, pull and pull_lazy) the pages that
        come back here within TRTLLM_KV_POOL_FIT_ETA_S (1 s) count as room
        too: held requests ready to close (the host has their blocks) and the
        pulls in flight the directory expects to land by then
        (``fit_reclaim_pages``); held pages awaiting a pull not issued yet
        never do. ``(-1, -1)`` (unknown: no filter on this rank) when the
        gate is not available this pass."""
        build = getattr(self.scheduler, "_gen_init_headroom", None)
        if build is None:
            return -1, -1
        try:
            gate = build(active_requests)
        except Exception as err:  # a placement hint, never a new failure
            if not getattr(self, "_gen_fit_room_error_logged", False):
                self._gen_fit_room_error_logged = True
                logger.warning(f"{GEN_FIT_BIND_ENV}: KV room unavailable "
                               f"({err!r}); this rank is not filtered")
            return -1, -1
        if gate is None:
            return -1, -1
        mgr = self.kv_cache_manager
        extra = int(
            getattr(mgr, "_kv_alloc_extra_tokens",
                    getattr(mgr, "num_extra_kv_tokens", 0)) or 0)
        for req in active_requests:
            if req.state == LlmRequestState.DISAGG_GENERATION_INIT:
                draft = get_draft_token_length(req)
                gate.commit(req, req.prompt_len + draft + extra, draft)
        draft = max(int(getattr(self, "max_draft_len", 0) or 0), 0)
        pages, slots = gen_fit_room_of_gate(gate, gate.cap + draft)
        pool = getattr(self, "_kv_pool_gen", None)
        if pool is not None and getattr(pool, "keep_budget", False):
            from .kv_pool.gen_side import fit_eta_s
            pages += pool.fit_reclaim_pages(fit_eta_s())
        hooks = getattr(self, "_kv_hooks", None)
        if hooks is not None and hasattr(hooks,
                                         "reclaimable_pages") and pages >= 0:
            # admission counts in-flight KV only: full-attention pages an external pool holds for no running
            # request come back on demand (on_kv_deficit)
            pages += int(
                min((hooks.reclaimable_pages(pg)
                     for pg in gate.free if any(w is None
                                                for w in gate.windows[pg])),
                    default=0))
        return pages, slots

    def _kv_pool_fit_need(self, unplaced, all_rank_states,
                          active_requests) -> None:
        """TRTLLM_KV_POOL_GEN_FIT_NEED=1 (the unified KV pool's pull_lazy, and
        pull with TRTLLM_KV_POOL_KEEP_BUDGET=1; default off): fit-aware late
        binding left ``unplaced`` unbound -- they
        fit on no rank's KV room. Such a request never reaches the gen-init
        gate, so it reports no need, and pull_lazy's watermark (10 % free)
        never pulls the keepers it waits behind (every rank between 10 % free
        and its size: it waits forever). The rank ``GenFitRound.reserve``'s rule
        picks (the most room, then the fewest requests, then the lowest rank,
        from the allgathered states: the same on every rank) runs its gen-init
        gate's refusal for the oldest unbound request; the gate's ``on_deficit``
        hands its missing pages and free pages to the pool's
        ``report_deficit``, as a refused admission's. The other ranks do
        nothing; no collective."""
        pool = getattr(self, "_kv_pool_gen", None)
        if pool is None or not getattr(pool, "fit_need", False) or not unplaced:
            return
        from types import SimpleNamespace
        known = [s for s in all_rank_states if s.kv_room_pages >= 0]
        if not known:
            return
        pick = min(known,
                   key=lambda s:
                   (-s.kv_room_pages, s.num_active_requests, s.rank))
        if pick.rank != self.dist.tp_rank:
            return
        build = getattr(self.scheduler, "_gen_init_headroom", None)
        if build is None:
            return
        try:
            gate = build(active_requests)
        except Exception:  # a hint for the pool, never a new failure
            return
        if gate is None:
            return
        mgr = self.kv_cache_manager
        extra = int(
            getattr(mgr, "_kv_alloc_extra_tokens",
                    getattr(mgr, "num_extra_kv_tokens", 0)) or 0)
        for req in active_requests:
            if req.state == LlmRequestState.DISAGG_GENERATION_INIT:
                d = get_draft_token_length(req)
                gate.commit(req, req.prompt_len + d + extra, d)
        draft = max(int(getattr(self, "max_draft_len", 0) or 0), 0)
        item = unplaced[0]
        request = getattr(item, "request", None)
        prompt = int(getattr(request, "num_input_tokens", 0) or 0) or len(
            getattr(request, "input_token_ids", None) or ())
        max_new = getattr(request, "max_tokens", None)
        waiting = SimpleNamespace(
            py_request_id=int(getattr(item, "id", -1)),
            py_max_new_tokens=max_new if isinstance(max_new, int) else None,
            prompt_len=prompt,
            get_num_tokens=lambda beam=0: prompt)
        gate.on_deficit = pool.report_deficit
        if gate.refusal(waiting, prompt + draft + extra, draft) is not None:
            pool.note_fit_need()

    def _note_gen_fit(self, num_unplaced: int, room: List[int]) -> None:
        """Fit-aware late binding engagement: first hold (INFO), then a
        summary every 2,000 rounds that held requests back."""
        if num_unplaced <= 0:
            return
        self._gen_fit_rounds_held += 1
        self._gen_fit_requeued += num_unplaced
        if self.dist.rank != 0:
            return
        if not self._gen_fit_first_hold_logged:
            self._gen_fit_first_hold_logged = True
            logger.info(f"{GEN_FIT_BIND_ENV}: first hold: {num_unplaced} "
                        "request(s) fit on no rank yet and wait unbound; "
                        f"KV room (pages) per rank {room}")
        elif self._gen_fit_rounds_held % 2000 == 0:
            logger.info(f"{GEN_FIT_BIND_ENV}: {self._gen_fit_rounds_held} "
                        "rounds held requests back; requests put back "
                        f"{self._gen_fit_requeued}; KV room (pages) per rank "
                        f"now {room}")

    def _note_late_bind(self, room: List[int], num_waiting: int,
                        num_popped: int, num_requeued: int) -> None:
        """Late-binding engagement: first hold (INFO), then a summary every 2,000 fetch rounds that held work."""
        self._late_bind_iters += 1
        held = num_waiting - num_popped + num_requeued
        if held > 0:
            self._late_bind_held_iters += 1
            self._late_bind_requeued += num_requeued
            self._late_bind_max_waiting = max(self._late_bind_max_waiting, held)
        if self.dist.rank != 0:
            return
        if held > 0 and not self._late_bind_first_hold_logged:
            self._late_bind_first_hold_logged = True
            logger.info(
                f"{CTX_LATE_BIND_ENV}: first hold: {held} request(s) stay in "
                f"the shared waiting queue; room per rank {room}")
        if self._late_bind_iters % 2000 == 0 and self._late_bind_held_iters:
            logger.info(
                f"{CTX_LATE_BIND_ENV}: {self._late_bind_held_iters} of "
                f"{self._late_bind_iters} fetch rounds held requests back; "
                f"max waiting {self._late_bind_max_waiting}; put back "
                f"{self._late_bind_requeued}; room per rank now {room}")

    def _pop_from_waiting_queue(
        self,
        waiting_queue: WaitingQueue,
        total_num_active_requests: int,
        all_ranks_num_active_requests: Optional[List[int]] = None,
        late_room: Optional[List[int]] = None,
    ) -> List[RequestQueueItem]:
        """Pop requests from waiting_queue based on available capacity."""
        # (getattr: executors built without __init__, as in unit-test harnesses, have no gate)
        gbc = getattr(self, "_gen_burst_cap", None)
        if gbc is not None:
            # Queue-gated cap: one gate update per iteration from rank-replicated state (waiting-queue length,
            # decoding rows), before admission; the scheduler's forward budget follows the same cap.
            decoding_rows = sum(
                1 for r in self.active_requests
                if r.state == LlmRequestState.GENERATION_IN_PROGRESS)
            self.scheduler.max_num_requests = gbc.update(
                len(waiting_queue), decoding_rows)
            gbc.maybe_log(self.dist.rank)
        admission_capacity = self._get_request_admission_capacity()

        max_new_requests = admission_capacity - total_num_active_requests
        if gbc is not None:
            max_new_requests = max(0, max_new_requests)
        if late_room is not None:
            # Late binding: no more than the ranks can still be bound this round.
            max_new_requests = min(max_new_requests, sum(late_room))

        # Benchmark disagg fill-phase admission throttle (slow-start ramp).
        if (self.is_benchmark_disagg and self._benchmark_fill_phase_active
                and not self.is_warmup):
            if self._fill_admit_cap == 0:
                # One per attention-DP rank (per attention group, adp_groups).
                self._fill_admit_cap = (self.dist.tp_size //
                                        getattr(self, "_adp_group_tp", 1))
            else:
                self._fill_admit_cap = min(self._fill_admit_cap * 2,
                                           admission_capacity)
            max_new_requests = min(max_new_requests, self._fill_admit_cap)

        new_requests = get_from_waiting_queue(
            waiting_queue,
            max_new_requests,
            enable_attention_dp=self.enable_attention_dp,
            max_num_active_requests=(_adp_route_cap(self)
                                     if self.enable_attention_dp else
                                     self.max_num_active_requests),
            all_ranks_num_active_requests=all_ranks_num_active_requests)
        if (new_requests and not self.enable_attention_dp
                and getattr(self, "disagg_gen_prefetch_requests", 0) > 0):
            new_requests = self._limit_prefetch_admission(
                waiting_queue, new_requests, total_num_active_requests)
        if (not new_requests or
                not getattr(self, "_mm_encoder_item_scheduling_enabled", False)
                or self.enable_attention_dp):
            return new_requests
        return self._apply_mm_encoder_admission(waiting_queue, new_requests)

    @nvtx_range("_fetch_new_requests")
    def _fetch_new_requests(
            self, waiting_queue: WaitingQueue,
            active_requests: List[LlmRequest]) -> List[LlmRequest]:
        """Fetch new requests and return LlmRequests ready for execution."""
        # 1. Gather rank states and calculate total_num_active_requests
        if self.enable_attention_dp:
            # NOTE: gather_all_rank_states is called here (before step 3)
            # because _pop_from_waiting_queue needs all_ranks_num_active_requests
            # from the allgather result. Moving it to step 5 would require an
            # extra allgather. When introducing new router implementations
            # (e.g. KV-cache-aware) that need new_requests to gather additional
            # info, the allgather position may need to be revisited.

            # The rank-state allgather is always required for ADP routing.
            # When iteration stats are enabled, piggyback this rank's oldest
            # pending payload and use the gathered states below to fan out or
            # clear stats once every rank is aligned.
            iter_stats_payload = (self._adp_iter_stats.next_payload()
                                  if self.enable_iter_perf_stats else None)
            connector_error: Optional[str] = None
            connector_pending = 0
            if self._kv_connector_moves_kv:
                try:
                    self._kv_connector_terminate_requests(synchronize=False)
                except Exception as exc:
                    connector_error = f"{type(exc).__name__}: {exc}"
                connector_pending = len(
                    self.kv_connector_manager.get_pending_transfer_requests())
                connector_pending += len(self._pending_response_terminations)
            all_rank_states = self.adp_router.gather_all_rank_states(
                active_requests,
                iter_stats_payload=iter_stats_payload,
                num_connector_transfers=connector_pending,
                connector_poll_failed=connector_error is not None)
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
            if getattr(self, "_kv_hooks", None) is not None:
                self._kv_hooks.on_rank_states(all_rank_states)
            if self.enable_iter_perf_stats:
                for record in self._adp_iter_stats.finalize(
                        all_rank_states, is_rank0=self.dist.rank == 0):
                    self._append_iter_stats(
                        record.stats,
                        record.req_stats,
                        kv_iter_stats=record.kv_iter_stats,
                        attention_dp_rank=record.attention_dp_rank,
                        host_step_time_ms=record.host_step_time_ms,
                        prev_device_step_time_ms=record.
                        prev_device_step_time_ms,
                        gpu_forward_time_ms=record.gpu_forward_time_ms)
            # Attention-DP groups: route and admit over one state per group (its first rank's; the ranks of a
            # group hold the same requests), re-keyed to group indices (the routers key their output by
            # state.rank). Stock attention DP: the gathered list unchanged.
            route_states = adp_groups.route_states(all_rank_states,
                                                   self._adp_group_tp)
            all_ranks_num_active_requests = [
                s.num_active_requests for s in route_states
            ]
            total_num_active_requests = sum(all_ranks_num_active_requests)
            total_num_live_requests = total_num_active_requests + sum(
                s.num_retiring_requests for s in route_states)
        else:
            total_num_active_requests = len(active_requests) + (
                self._rt_budget.staged_count()
                if self._rt_budget is not None else 0)  # staged requests
            total_num_live_requests = total_num_active_requests
            all_ranks_num_active_requests = None
            all_rank_states = None
            route_states = None

        # 2. Fetch and enqueue to waiting queue
        enqueued = self._fetch_and_enqueue_requests(waiting_queue,
                                                    total_num_live_requests)

        # 3. Pop requests from waiting queue
        # (getattr: executors built without __init__, as in unit-test harnesses, have late binding off)
        late_slots = getattr(self, "_ctx_late_bind", 0)
        if (enqueued and late_slots and all_rank_states is not None
                and getattr(self, "_early_lookup", False)):
            # Before the pop: a request bound this very round still asks ahead of its gate.
            self._issue_early_lookups(
                enqueued, all_rank_states,
                late_bind_room(all_rank_states, late_slots,
                               getattr(self, "_ctx_late_bind_park", 0)))
        late_room = (late_bind_room(all_rank_states, late_slots,
                                    getattr(self, "_ctx_late_bind_park", 0))
                     if late_slots and all_rank_states is not None else None)
        num_waiting = len(waiting_queue)
        new_requests = self._pop_from_waiting_queue(
            waiting_queue, total_num_active_requests,
            all_ranks_num_active_requests, late_room)

        # A router that can leave requests unplaced stamps and counts only the
        # ones it placed, after routing (steps 4 and 5 below).
        defers = self.enable_attention_dp and self.adp_router.defers_requests

        # 4. Update performance metrics (before DP scheduling to clear all start_times)
        if not defers and self.enable_iter_perf_stats and self.dist.rank == 0:
            self._update_new_active_requests_queue_latency(new_requests)

        # 5. Update total fetch counter (used by benchmark disagg gating)
        if not defers:
            self.num_fetch_requests += len(new_requests)

        # 6. Schedule requests across ranks (DP only)
        if self.enable_attention_dp:
            # Intra-worker shared L1 (TRTLLM_KV_L1_PEER): its 30 s line reports this round's host time.
            l1_peer = getattr(self, "_l1_peer", None)
            round_started = time.perf_counter() if l1_peer is not None else 0.0
            # Symmetric skip — after _pop_from_waiting_queue all ranks see identical new_requests.
            if self.adp_router.needs_prefix_matches and new_requests:
                self.adp_router.gather_prefix_matches(new_requests)

            if late_room is None:
                if defers:
                    # A generation-only benchmark runs no forward, and so frees no
                    # KV, until its whole batch is resident: a deferred request
                    # would wait forever there, so the router places it and the
                    # insufficient-KV check reports a real shortfall. Every rank
                    # holds the same fill-phase flag.
                    self.adp_router.place_unfit = bool(
                        getattr(self, "is_benchmark_disagg", False) and getattr(
                            self, "_benchmark_fill_phase_active", False))
                    all_ranks_new_requests, self.expected_num_active_requests, \
                        deferred = self.adp_router.route_requests(
                            route_states, new_requests, _adp_route_cap(self))
                    if deferred:
                        # Back to the head of the queue in their order; every rank
                        # applies the same prepend, so the queues stay identical.
                        waiting_queue.prepend_requests(deferred)
                    placed = [
                        req for reqs in all_ranks_new_requests.values()
                        for req in reqs
                    ]
                    if self.enable_iter_perf_stats and self.dist.rank == 0:
                        self._update_new_active_requests_queue_latency(placed)
                    self.num_fetch_requests += len(placed)
                else:
                    all_ranks_new_requests, self.expected_num_active_requests = \
                        self.adp_router.route_requests(
                            route_states, new_requests,
                            _adp_route_cap(self, new_requests))
                if getattr(self, "_gen_fit_active", False):
                    # Fit-aware late binding: a request that fits on no rank
                    # yet goes back to the front of the shared queue, in
                    # order (every rank does the same).
                    unplaced = unplaced_requests(new_requests,
                                                 all_ranks_new_requests)
                    if unplaced:
                        waiting_queue.prepend_requests(unplaced)
                        self.num_fetch_requests -= len(unplaced)
                        self._kv_pool_fit_need(unplaced, all_rank_states,
                                               active_requests)
                    self._note_gen_fit(
                        len(unplaced),
                        [s.kv_room_pages for s in all_rank_states])
            else:
                all_ranks_new_requests, self.expected_num_active_requests = \
                    self.adp_router.route_requests(
                        all_rank_states, new_requests,
                        self.max_num_active_requests, rank_room=late_room)
                # A request no rank had room for goes back to the front of the
                # shared queue, in order (every rank does the same).
                unplaced = unplaced_requests(new_requests,
                                             all_ranks_new_requests)
                if unplaced:
                    waiting_queue.prepend_requests(unplaced)
                    self.num_fetch_requests -= len(unplaced)
                self._note_late_bind(late_room, num_waiting, len(new_requests),
                                     len(unplaced))
            if l1_peer is not None:
                # Right after the (identical) placement and before anything
                # allocates: donors pin, targets expect their routes.
                l1_peer.on_routed(all_ranks_new_requests,
                                  self.adp_router._match_len)
                if new_requests:
                    l1_peer.stats.add_phase("round",
                                            time.perf_counter() - round_started,
                                            len(new_requests))
            if self._adp_light_broadcast:
                # The full requests reach the ranks they are placed on.
                self.request_broadcaster.deliver_placed_requests(
                    all_ranks_new_requests)
            new_requests_cur_rank = all_ranks_new_requests[
                self._adp_dp_rank if self._adp_group_tp > 1 else self.dist.tp_rank]  # yapf: disable
            if getattr(self, "_early_owner", None):
                self._settle_early_owners(all_ranks_new_requests)

            all_new_flat = [
                req for reqs in all_ranks_new_requests.values() for req in reqs
            ]
            if not self._enable_non_overlap_adp_forward_intent:
                self._update_adp_dummy_role(all_new_flat)

            # Update per-rank counter for DP
            self.num_fetch_requests_cur_rank += len(new_requests_cur_rank)

            new_requests = new_requests_cur_rank

        # 7. Merge requests (generation-only requests staged within the post-launch budget)
        _rt_ready = []
        if self._rt_budget is not None:
            new_requests, _rt_ready = self._rt_budget.stage(new_requests)
        _rt_merged = merge_requests(new_requests,
                                    cp_config=self.dist.cp_config,
                                    cp_rank=self.dist.cp_rank,
                                    cp_size=self.dist.cp_size,
                                    exclude_last_generation_logits=self.
                                    _should_exclude_last_generation_logits(),
                                    fast_input_tokens=self._fast_request_build)
        return _rt_merged + _rt_ready if _rt_ready else _rt_merged

    def _handle_special_queue_items(
            self,
            new_requests: List[RequestQueueItem]) -> List[RequestQueueItem]:
        """Handle special signals."""
        accepted_new_requests = []
        finished_prefix_load_ids = []
        for idx, req_item in enumerate(new_requests):
            if req_item.is_prefix_load_completion_request:
                finished_prefix_load_ids.extend(
                    req_item.finished_prefix_load_ids)
            elif req_item.is_shutdown_request:
                self.is_shutdown = True
                break
            elif req_item.is_canceled_request:
                self.canceled_req_ids.append(req_item.id)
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
            else:
                accepted_new_requests.append(req_item)

        if finished_prefix_load_ids:
            self._defer_connector_load_cancellations()
            self.kv_connector_manager.finish_prefix_loads(
                finished_prefix_load_ids)
            self._restart_failed_connector_loads()
        return accepted_new_requests

    def _restart_failed_connector_loads(self) -> None:
        """Drop the allocation of every request whose connector prefix load failed.

        The decision reached every rank in the same order (TP: the leader's
        request broadcast; attention DP: the owner alone), and no transfer is
        still writing those pages (the tracker waited for every rank's load to
        end). The pages were never committed for reuse (a parked request runs
        no forward), so freeing them discards what the failed load left. The
        request is rewound to its first chunk and rescheduled; the connector
        offers it nothing again, so it recomputes the prefix.
        """
        connector = self.kv_connector_manager
        take = getattr(connector, "take_failed_load_requests", None)
        if take is None:
            return
        failed = take()
        if not isinstance(failed, (list, tuple)) or not failed:
            return
        from .llm_request import rewind_context_after_cache_drop
        for request in failed:
            self.kv_cache_manager.free_resources(request)
            _drop_verdict_hold(
                request
            )  # a failed pool load gets no verdict: the recompute commits
            rewind_context_after_cache_drop(
                request, self.kv_cache_manager.tokens_per_block)
            # Nothing of the failed load is used any more.
            request.py_num_connector_matched_tokens = 0
            # free_resources reset the connector's request state; keep it off
            # the connector for the retry.
            connector.mark_no_offer(request)
            _forget_pool_context_estimate(self, request)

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

    def _fetch_and_activate_new_requests(self) -> List[LlmRequest]:

        def _respond_if_invalid(request: LlmRequest) -> bool:
            """Immediately fail invalid request.

            Return True if invalid request was encountered and
            handled.
            """
            try:
                self._validate_request(request)
                if self._mm_encoder_item_scheduling_enabled:
                    initialize_multimodal_encoder_request(
                        request,
                        max_num_tokens=self.model_engine.encoder_max_num_tokens,
                        max_output_bytes=self.model_engine.
                        mm_encoder_output_budget_bytes,
                        bytes_per_encoder_embedding=getattr(
                            self.model_engine,
                            "bytes_per_mm_encoder_embedding",
                            0,
                        ))
                return False
            except Exception as e:
                self._handle_errors(str(e),
                                    requests=[request],
                                    charge_budget=False)
                return True

        new_requests_cur_rank = self._fetch_new_requests(
            self.waiting_queue, self.active_requests)

        validated_requests = [
            request for request in new_requests_cur_rank
            if not _respond_if_invalid(request)
        ]
        if getattr(self, "_kv_hooks", None) is not None and validated_requests:
            self._kv_hooks.on_new_requests(validated_requests)

        # Probe at enqueue (TRTLLM_MOONCAKE_STORE_PROBE_AT_ENQUEUE, TP only): the requests entering the active set this
        # pass (the same on every rank, in the same order) get their store probes now, so a request admitted in this
        # very pass finds its agreement; a request that waited in the queue is probed when it leaves it, not on arrival.
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None and not self.enable_attention_dp and validated_requests:
            enqueue = getattr(connector, "enqueue_store_probes", None)
            if enqueue is not None:
                enqueue(validated_requests, self.iter_counter)

        if self._gen_admit_post_launch_armed and validated_requests:
            self._enable_gen_admit_post_launch_on(validated_requests)
        self.active_requests.extend(validated_requests)
        if _MCB_DIAG:
            _mcb_now = time.time()
            for request in validated_requests:
                request.py_mcb = {"tf": _mcb_now, "np": 0, "nk": 0, "ntok": 0}
        return validated_requests

    def _add_kv_cache_events(self):
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        if not kv_cache_manager:
            return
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
        num_scheduled_tokens = sum(
            [len(req.get_tokens(0))
             for req in context_requests]) + num_scheduled_generation_requests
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
        - The number of scheduled tokens (both context and generation) is smaller than `self.batch_wait_max_tokens_ratio * self.max_num_tokens`
        - The number of waiting iterations is smaller than `self.batch_wait_timeout_iters`.
        """

        num_scheduled_tokens = self._compute_scheduled_tokens(
            context_requests, generation_requests)

        should_waiting = self.batch_wait_iters_count < self.batch_wait_timeout_iters and num_scheduled_tokens < self.batch_wait_max_tokens_ratio * self.max_num_tokens
        if should_waiting:
            self.batch_wait_iters_count += 1
            return []

        self.batch_wait_iters_count = 0
        return context_requests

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
        batch into an eager batch of nine or more requests.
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
                self.model_engine._get_encoder_cuda_graph_batch_sizes(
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

        num_scheduled_tokens = sum(request.encoder_output_len
                                   for request in encoder_requests)
        num_scheduled_tokens += sum(1 + request.num_draft_tokens
                                    for request in generation_requests)
        has_decoder_work = bool(context_requests or generation_requests)
        if not has_decoder_work:
            has_decoder_work = any(
                request.request_id in self.inflight_req_ids
                and request.state != LlmRequestState.ENCODER_INIT
                for request in self.active_requests)
        should_wait = (has_decoder_work and self.encoder_batch_wait_iters_count
                       < self.batch_wait_timeout_iters and num_scheduled_tokens
                       < self.batch_wait_max_tokens_ratio * self.max_num_tokens)
        if should_wait:
            self.encoder_batch_wait_iters_count += 1
            return []

        self.encoder_batch_wait_iters_count = 0
        return encoder_requests

    def _get_ctx_mla_kv_len_cap(self):
        """Cap on the summed context attended-KV length (total_kv_len) per forward step, cached.

        The KV-cache estimator is the single decision point: it reserves context-MLA workspace only when
        cached tokens can grow it past the profiled floor, and carries the exact token cap that reserve
        covers onto the KV manager as `fp8_ctx_mla_kv_len_cap` (`min(L_cap, budget/(k+w))`). The scheduler
        reads that decision directly rather than re-deriving it from pool layout, which V2 overstates
        (`blocks_in_primary_pool` forwards `get_page_index_upper_bound`, not the available-page count).
        A carried value of None -- no affected MLA workspace or no reservation needed -- means no admission
        cap is applied. A carried 0 is a real cap (a budget so
        tight the reserve covers under one token), not "no cap", so it must not be collapsed into None.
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

        Only the memory budget can produce a cap this small: the reserve is clamped to
        `budget * w / (k + w)` (`get_mla_context_workspace_reserve`) and the cap is that reserve divided
        by `w`, while the `fp8_context_mla_kv_len_cap` override is floored at `max_seq_len`
        (`get_mla_context_workspace_kv_len_cap`). So the override is never the cause, and raising it is
        never the fix -- point at the budget instead.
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
        The first request is always kept: it attends at most `max_seq_len` and at most its pool, both covered
        by the cap, so one request always fits and forward progress is guaranteed. Deferred requests stay
        active and retry next iteration, mirroring `_waiting_requests`.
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

    @nvtx_range("_schedule")
    def _schedule(self):
        self._maybe_record_hang_diagnostic_phase("scheduling",
                                                 forward_completion="clear")
        _join_async_saves(
            self
        )  # the scheduler allocates pages: the last passes' save copies first
        if hasattr(self.kv_cache_manager, "prepare_expect_snapshot_points"):
            self.kv_cache_manager.prepare_expect_snapshot_points(
                self.active_requests)

        if getattr(self, "enable_attention_dp", False) and getattr(
                self.scheduler, "ctx_cost_dynamic", False) is True:
            # Dynamic equal-cost budget (TLLM_V2_CTX_COST_DYNAMIC, default off): every
            # rank exchanges its fill estimate and sets the same rule's budget for this pass. Every rank runs
            # _schedule every iteration under attention DP, so the collective is symmetric. The same gathered list
            # gives every rank the step max M for the lockstep stop-reason counter, which acts inside
            # schedule_request below, rank-local and with no
            # collective of its own, so every rank still reaches the collectives that follow (ADP balancing
            # allgather, context-admission hook, _can_queue batch sizes) in the same order whatever it scheduled.
            # NVTX sub-ranges of _schedule (decision-neutral): the fill-estimate exchange is a pickled
            # all-gather (a barrier of the attention-DP ranks), measured apart from the scheduler's own Python.
            with nvtx_range("_schedule.fill_allgather"):
                estimate = self.scheduler.estimate_pass_ctx_fill(
                    self.active_requests)
                self.scheduler.set_pass_cost_budget(
                    self.dist.tp_allgather(list(estimate)))

        with nvtx_range("_schedule.schedule_request"):
            scheduler_output = self.scheduler.schedule_request(
                self._schedulable_active_requests(), self.inflight_req_ids)

        scheduled_encoder_requests = scheduler_output.encoder_requests
        should_batch_encoder_requests = (self.is_encoder_decoder
                                         and not self.enable_attention_dp
                                         and self.enable_batch_waiting)
        if should_batch_encoder_requests:
            scheduled_encoder_requests = self._waiting_encoder_requests(
                scheduler_output.encoder_requests,
                scheduler_output.context_requests,
                scheduler_output.generation_requests)

        scheduled_context_requests = scheduler_output.context_requests
        if self.enable_attention_dp and self.attention_dp_enable_balance:
            with nvtx_range("_schedule.adp_balance"):
                scheduled_context_requests = self._balance_adp_requests(
                    scheduler_output.context_requests,
                    scheduler_output.generation_requests)
        admission = getattr(self, "_context_admission", None)
        if self.enable_attention_dp and admission is not None:
            # Every rank, every schedule, after balancing: the model may hold context requests.
            with nvtx_range("_schedule.admission"):
                scheduled_context_requests = admission.admit(
                    self, scheduled_context_requests, scheduler_output)

        # If no generation requests, no need to wait, to avoid dead waiting
        should_check_waiting = (not self.is_encoder_decoder
                                and not self.enable_attention_dp
                                and self.enable_batch_waiting
                                and len(scheduler_output.context_requests) > 0
                                and len(
                                    scheduler_output.generation_requests) > 0)
        if should_check_waiting:
            # With KV cache manager V2, scheduling has already grown context request KV cache capacity. Requests dropped
            # for batch waiting still occupy KV cache and may reduce the batch size available for generation requests.
            scheduled_context_requests = self._waiting_requests(
                scheduler_output.context_requests,
                scheduler_output.generation_requests)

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

        scheduled_requests = ScheduledRequests()
        scheduled_requests.encoder_requests = scheduled_encoder_requests
        scheduled_requests.reset_context_requests(scheduled_context_requests)
        scheduled_requests.generation_requests = scheduler_output.generation_requests
        scheduled_requests.paused_requests = scheduler_output.paused_requests
        scheduled_requests.scheduled_mm_encoder_items = (
            scheduler_output.scheduled_mm_encoder_items)
        scheduled_requests.recompute_paused_requests = scheduler_output.recompute_paused_requests

        self._maybe_record_hang_diagnostic_phase("scheduled",
                                                 scheduled_requests)

        return scheduled_requests, scheduler_output.fitting_disagg_gen_init_requests, num_fitting

    def _forward_multimodal_encoder_step(
            self, scheduled_requests: ScheduledRequests) -> None:
        """Run scheduler-selected MM encoder work before LLM resources."""
        scheduled_items = scheduled_requests.scheduled_mm_encoder_items
        if not scheduled_items:
            return
        try:
            self.model_engine.forward_multimodal_encoder_items(
                self.active_requests, scheduled_items)
        except MultimodalEncoderRequestError as e:
            error_msg = str(e)
            logger.error(f"Encountered an error in multimodal encoder forward: "
                         f"{error_msg}\n{traceback.format_exc()}")

            failed_request_ids = set(scheduled_items)
            failed_requests = [
                request for request in self.active_requests
                if request.request_id in failed_request_ids
            ]

            # Capacity scheduling may already have placed requests whose last
            # pending item was selected into this iteration's context batch.
            # Remove the failed owners before the LLM forward; unrelated
            # context and generation work remains intact.
            scheduled_requests.reset_context_requests([
                request for request in scheduled_requests.context_requests
                if request.request_id not in failed_request_ids
            ])
            scheduled_requests.scheduled_mm_encoder_items = None

            self._handle_errors(error_msg,
                                requests=failed_requests,
                                charge_budget=False)

    # ---------------------------------------------------------------
    # Encoder-decoder support: encoder iteration in the executor loop.
    #
    # At a scheduling pass, the scheduler may admit encoder-init requests
    # alongside decoder-context and generation requests.  It returns them in
    # disjoint buckets:
    #
    #   * encoder requests (``LlmRequestState.ENCODER_INIT``), which run
    #     through ``ModelEngine.forward_encoder`` on this iteration.
    #     After scatter, they transition to ``CONTEXT_INIT`` and are
    #     re-admitted by the *next* iteration's scheduler pass for the
    #     decoder context step.
    #
    #   * decoder-context requests (``CONTEXT_INIT`` and disagg-gen-init),
    #     which flow through the normal decoder IFB step.
    #
    # The invariant is that encoder and decoder context never share one
    # micro-batch; this preserves the cross-KV lifecycle and the
    # dual-pool budget.
    # ---------------------------------------------------------------
    def _warmup_encoder_cuda_graphs_enc_dec(self) -> None:
        """Capture encoder graphs on the worker used for runtime replay."""
        warmup = getattr(
            self.model_engine,
            "_warmup_encoder_cuda_graphs_enc_dec",
            None,
        )
        if not callable(warmup):
            return

        torch.cuda.set_device(self.device_id)
        with torch.cuda.stream(self.encoder_stream):
            warmup(self.resource_manager)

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

        ready_event = torch.cuda.Event()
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
        """Slice packed encoder hidden states into per-request tensors.

        Stores the slice for each request in ``req.py_encoder_output``
        as a temporary GPU buffer (consumed by the first decoder
        context step), and transitions the request from
        ``ENCODER_INIT`` to ``CONTEXT_INIT`` so the next scheduler
        iteration admits it on the decoder side.

        ``py_skip_cross_kv_projection`` is initialized to ``False`` so
        the *first* decoder context step projects K/V from
        ``encoder_output`` and writes the cross-KV pool; the decoder
        step flips it to ``True`` for later steps and chunks.
        """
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
        """Hand encoder-produced tensors over to the execution stream.

        Per-request encoder output tensors are produced on the dedicated
        ``encoder_stream`` and consumed by the decoder forward on
        ``execution_stream``. Cross-stream correctness is guaranteed by
        the scheduler:
        ``drop_decoder_context_requests_waiting_for_encoder_output`` excludes
        any ``CONTEXT_INIT`` request whose ``py_encoder_output_ready_event``
        has not completed, so by the time a request reaches this point the
        encoder kernels for that request are already done. No
        ``wait_event`` is therefore needed on the execution stream.

        Two pieces of bookkeeping remain that this helper performs:

        * ``record_stream`` is called on the encoder-output tensor so the
          PyTorch caching allocator knows the storage is still in use on
          the execution stream and must not be reused until the decoder
          forward releases it.
        * The spent ``py_encoder_output_ready_event`` is cleared so it
          cannot be queried again on a later iteration.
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
                                   token_nums: Optional[List[int]]) -> bool:
        """Check the full dummy allocation before entering rank-local code.

        V1's dummy allocator historically checked only that one block was
        free. Generation dummies also reserve draft tokens, so that check can
        still let the C++ batch allocation fail after a peer rank has
        succeeded.
        """
        token_num = (token_nums[0] if token_nums is not None else 1 +
                     self.max_total_draft_tokens)
        mapping = getattr(self.kv_cache_manager, "mapping", None)
        has_cp_helix = getattr(mapping, "has_cp_helix", None)
        if callable(has_cp_helix) and has_cp_helix():
            token_num = max(token_num, 2)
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

        Once the fill phase completes and the gate opens, the flag is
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
        if not self._benchmark_fill_phase_active or self.is_warmup:
            return False

        logger.info(f"Skipped adding dummy requests: "
                    f"num_fetch_requests={self.num_fetch_requests}, "
                    f"num_schedulable_requests={num_schedulable_requests}")
        return True

    def _update_adp_dummy_role(self, candidates: List[LlmRequest]) -> None:
        if not self.enable_attention_dp or self.kv_cache_transceiver is None:
            return
        has_ctx = False
        has_gen = False
        for req in candidates:
            rt = getattr(req, "llm_request_type", None)
            if rt == LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY:
                has_ctx = True
            elif rt == LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY:
                has_gen = True
        # Prefer the CTX role when both types are present this iteration so the
        # dummy follows the same request lifecycle as ranks doing real context
        # work.
        if has_ctx:
            self._adp_dummy_is_gen = False
        elif has_gen:
            self._adp_dummy_is_gen = True

    def _adp_pad_reserve_enabled(self) -> bool:
        on = getattr(self, "_adp_pad_reserve_on", None)
        if on is None:
            env = os.environ.get(ADP_PAD_RESERVE_ENV, "").strip()
            pool = getattr(self, "_kv_pool_gen", None)
            holding = pool is not None and getattr(
                pool, "writeback", None) in ("pull", "pull_lazy")
            wanted = env == "1" or (env == "" and holding)
            on = (bool(getattr(self, "enable_attention_dp", False)) and wanted
                  and PyExecutor._adp_pad_reserve_supported(self))
            self._adp_pad_reserve_on = on
            if on and env == "":
                logger.info(
                    f"attention-DP pad reserve on: the KV pool's generation side holds pages (write-back "
                    f"{pool.writeback}); {ADP_PAD_RESERVE_ENV}=0 keeps it off")
        return on

    def _adp_pad_reserve_supported(self) -> bool:
        """Whether one KV cache can serve every pad: each use must leave it as it was.

        KVCacheManagerV2 does -- the V2 scheduler never grows a dummy appended after scheduling, its
        ``prepare_resources`` does nothing for generation requests, and ``update_resources`` rewinds a dummy by 0 -- but
        V1's ``prepare_resources`` adds a token per use, and the draft, cross and compression managers keep KV of their
        own under the request id. Logs the reason once when unsupported.
        """
        reason = None
        resource_manager = getattr(self, "resource_manager", None)
        if not getattr(self, "_is_kv_manager_v2", False):
            reason = "the KV cache manager is not KVCacheManagerV2"
        elif resource_manager is None:
            reason = "no resource manager"
        else:
            managers = getattr(resource_manager, "resource_managers", None)
            present = [
                resource_type.name for resource_type in (
                    ResourceManagerType.DRAFT_KV_CACHE_MANAGER,
                    ResourceManagerType.CROSS_KV_CACHE_MANAGER,
                    ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
                if isinstance(managers, dict)
                and managers.get(resource_type) is not None
            ]
            if present:
                reason = f"{', '.join(present)} keeps KV of its own under the request id"
        if reason is not None:
            logger.info(f"attention-DP pad reserve off: {reason}")
        return reason is None

    def _adp_free_pages(self) -> str:
        """Free / total GPU pages per pool group, for the log; '?' when the manager does not report them."""
        try:
            from .kv_cache.kv_cache_manager_v2 import GPU_LEVEL
            stats = self.kv_cache_manager._get_storage_statistics(GPU_LEVEL)
            return ", ".join(f"{pg}: {st.available}/{st.total}"
                             for pg, st in enumerate(stats))
        except Exception:  # a log line only
            return "?"

    def _acquire_adp_pad_reserve(self) -> None:
        """Hold one generation padding dummy's KV cache on this attention-DP rank, for good.

        ``_can_queue`` vetoes the forward pass on every rank when any rank
        schedules an empty batch, and ``_pad_empty_attention_dp_batch`` cannot
        help a rank whose pool cannot allocate even the dummy: one full rank
        then freezes the whole attention-DP group (completion handling and
        ``_update_request_states`` run only under ``if can_queue``), as it did
        on a context server and on a generation server. The
        reserve is that dummy's allocation -- ``add_dummy_requests`` with the
        empty-batch pad's own arguments, plus its speculative slot -- made
        once under ``ADP_PAD_RESERVE_REQUEST_ID`` and never freed. It keeps its
        pages and its IndexMapper slot whatever the pool does, and it stays
        active, so neither a full pool, nor saturated IndexMapper slots, nor
        ``resume``'s utilization gate (``max_util_for_resume``) can stop a pad
        from using it (``_take_adp_pad_reserve_as_dummy``); each use gives back
        only what the use took (``_release_adp_pad_reserve_use``). It costs the
        pool exactly the dummy's footprint and changes a decision only within
        that footprint of full. Called before each iteration's padding until it
        is held. Off without attention DP, unless ``TRTLLM_ADP_PAD_RESERVE=1``, or
        where one KV cache cannot serve every pad
        (``_adp_pad_reserve_supported``); never in warmup.
        """
        if (getattr(self, "_adp_pad_reserve", None) is not None
                or getattr(self, "is_warmup", False)
                or not PyExecutor._adp_pad_reserve_enabled(self)):
            return
        reserve_ids = [ADP_PAD_RESERVE_REQUEST_ID]
        try:
            reserved = self.kv_cache_manager.add_dummy_requests(
                request_ids=reserve_ids,
                token_nums=None,
                is_gen=True,
                prepare_resource=True,
                max_num_draft_tokens=self.max_total_draft_tokens,
            )
        except (OutOfPagesError, NoFreeSlotsError):
            reserved = None
        if not reserved:
            return
        reserve = reserved[0]
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            try:
                spec_resource_manager.add_dummy_requests(reserve_ids)
            except NoFreeSlotsError:
                self.kv_cache_manager.free_resources(reserve)
                return
        self._adp_pad_reserve = reserve
        self._adp_pad_reserve_in_use = False
        if not getattr(self, "_adp_pad_reserve_logged", False):
            self._adp_pad_reserve_logged = True
            logger.info(
                f"attention-DP pad reserve held for good (request id {ADP_PAD_RESERVE_REQUEST_ID}, a generation dummy "
                f"of {1 + self.max_total_draft_tokens} tokens); free/total GPU pages per pool group after it: "
                f"{PyExecutor._adp_free_pages(self)}")

    def _take_adp_pad_reserve_as_dummy(self) -> Optional[LlmRequest]:
        """One use of the reserve as this iteration's padding dummy.

        A fresh generation dummy request under the reserve's id -- the request the pad would have built, but with no
        allocation: its KV cache is the reserve's. Fresh, so it carries nothing a previous forward set on a request.
        None when no reserve is held or a use is still open.
        """
        if getattr(self, "_adp_pad_reserve", None) is None:
            return None
        if getattr(self, "_adp_pad_reserve_in_use", False):
            PyExecutor._note_adp_pad(self, "reserve_busy")
            return None
        kv_cache_map = getattr(self.kv_cache_manager, "kv_cache_map", None)
        if isinstance(kv_cache_map, dict):
            kv_cache = kv_cache_map.get(ADP_PAD_RESERVE_REQUEST_ID)
            if kv_cache is None or not kv_cache.is_active:
                logger.error(
                    f"attention-DP pad reserve lost its KV cache ({'freed' if kv_cache is None else 'inactive'}); "
                    f"this pad cannot use it")
                if kv_cache is None:
                    self._adp_pad_reserve = None  # re-acquired once the pool allows
                return None
        uses = self.kv_cache_manager.add_dummy_requests(
            request_ids=[ADP_PAD_RESERVE_REQUEST_ID],
            token_nums=None,
            is_gen=True,
            prepare_resource=False,
            max_num_draft_tokens=self.max_total_draft_tokens,
        )
        if not uses:
            return None
        use = uses[0]
        use.py_from_adp_pad_reserve = True
        self._adp_pad_reserve_in_use = True
        self._adp_pad_reserve_takeovers = getattr(
            self, "_adp_pad_reserve_takeovers", 0) + 1
        taken = self._adp_pad_reserve_takeovers
        if taken == 1:
            logger.info(
                f"attention-DP pad reserve used as the padding dummy (first use; the counts are on the "
                f"'attention-DP pads' line); free/total GPU pages per pool group: {PyExecutor._adp_free_pages(self)}"
            )
        return use

    def _release_adp_pad_reserve_use(self, request: LlmRequest) -> None:
        """End one use of the reserve: give back what the use took -- its sequence slot, any PEFT state -- and keep
        the KV cache and speculative slot under the reserve's id for the next pad. Once per use: every use shares the
        id, so a repeated termination must not free a later use's slot."""
        if getattr(request, "py_adp_pad_reserve_released", False) is True:
            return
        request.py_adp_pad_reserve_released = True
        managers = getattr(getattr(self, "resource_manager", None),
                           "resource_managers", None)
        if isinstance(managers, dict):
            kept = (ResourceManagerType.KV_CACHE_MANAGER,
                    ResourceManagerType.SPEC_RESOURCE_MANAGER)
            for resource_type, manager in reversed(list(managers.items())):
                if resource_type not in kept and manager is not None and hasattr(
                        manager, "free_resources"):
                    manager.free_resources(request)
        prefetched = getattr(self, "_prefetched_request_ids", None)
        if prefetched is not None:
            prefetched.discard(request.py_request_id)
        self._adp_pad_reserve_in_use = False

    def _note_adp_pad(self, kind: str) -> None:
        """Count one padding outcome of this rank (``reserve``: a use of the reserve; ``fresh``: a newly allocated
        dummy; ``none``: the rank needed a pad and has none, so the fleet's forward is vetoed; ``reserve_busy``: the
        reserve's previous use was still open). Every ADP_PAD_REPORT_S, if anything was counted, one INFO line gives
        the counts since the last line and in all; a "none" or "reserve_busy" also logs a warning on its first time."""
        pads = getattr(self, "_adp_pads", None)
        if pads is None:
            pads = self._adp_pads = Counter()
        pads[kind] += 1
        if kind in ("none", "reserve_busy") and pads[kind] == 1:
            logger.warning(
                f"attention-DP pad: first '{kind}' on this rank (reserve held "
                f"{getattr(self, '_adp_pad_reserve', None) is not None}); free/total GPU pages per pool "
                f"group: {PyExecutor._adp_free_pages(self)}")
        now = time.monotonic()
        last = getattr(self, "_adp_pad_report_t", None)
        if last is None:
            self._adp_pad_report_t, self._adp_pads_reported = now, Counter()
            return
        if now - last < ADP_PAD_REPORT_S:
            return
        window = pads - self._adp_pads_reported
        self._adp_pad_report_t, self._adp_pads_reported = now, Counter(pads)
        kinds = ("reserve", "fresh", "none", "reserve_busy", "warn_suppressed")
        logger.info(
            f"attention-DP pads in {now - last:.0f} s: " +
            ", ".join(f"{k} {window[k]}" for k in kinds) + "; in all: " +
            ", ".join(f"{k} {pads[k]}" for k in kinds) +
            f"; free/total GPU pages per pool group: {PyExecutor._adp_free_pages(self)}"
        )

    def _pad_warning(self, message: str) -> None:
        """A padding warning a rank may hit every iteration: at most ADP_PAD_WARN_PER_MIN_ENV of them per minute are
        logged (the last one says so), the others counted as "warn_suppressed" (``_note_adp_pad``'s line)."""
        limit = getattr(self, "_adp_pad_warn_limit", None)
        if limit is None:
            raw = (os.environ.get(ADP_PAD_WARN_PER_MIN_ENV, "") or "6").strip()
            limit = self._adp_pad_warn_limit = max(0, int(raw))
        now = time.monotonic()
        window = getattr(self, "_adp_pad_warn_window", None)
        if window is None or now - window[0] >= 60.0:
            window = self._adp_pad_warn_window = [now, 0]
        if window[1] < limit:
            window[1] += 1
            tail = (
                f" (at most {limit} such warnings a minute; the rest are counted as warn_suppressed on the "
                f"'attention-DP pads' line)" if window[1] == limit else "")
            logger.warning(message + tail)
            return
        pads = getattr(self, "_adp_pads", None)
        if pads is None:
            pads = self._adp_pads = Counter()
        pads["warn_suppressed"] += 1

    @nvtx_range("_pad_attention_dp_dummy_request")
    def _pad_attention_dp_dummy_request(self,
                                        defer_gen_pad_to_reserve: bool = False):
        """Pad an idle attention-DP rank with a role-matched dummy request.

        ``defer_gen_pad_to_reserve`` is set by ``_prepare_and_schedule_batch``, whose ``_pad_empty_attention_dp_batch``
        runs after the scheduler. There, when the padding reserve is on and the dummy would be a generation dummy, no
        dummy is allocated here: ``_adp_pad_due`` makes the post-schedule pad pad this rank's empty batch with a use of
        the reserve, even with no active request. A fresh dummy needs ``KvCache::resume``, which KVCM v2 refuses while
        the pool is above ``max_util_for_resume``, so on a full pool it fails exactly when the rank must pad; the
        reserve is already resumed. The pipeline-parallel loop has no post-schedule pad and pads here as before.
        """
        self._adp_pad_due = False
        if not self.enable_attention_dp:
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
            # to HangDetector-abort.
            logger.warning(
                f"routable active_requests "
                f"({num_routable_active_requests}) exceeds "
                f"expected_num_active_requests "
                f"({expected_num_active_requests}); tolerating (a busy rank "
                f"needs no attention-DP dummy).")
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

        reserve_pads = (defer_gen_pad_to_reserve and self._adp_dummy_is_gen
                        and PyExecutor._adp_pad_reserve_enabled(self))
        if reserve_pads and getattr(self, "_adp_pad_reserve", None) is not None:
            self._adp_pad_due = True
            return
        # The reserve is on but not held (not yet allocated, or lost): should the dummy below fail too, the
        # post-schedule pad tries again (a dummy that is added makes it a no-op: the dummy id is a singleton).
        self._adp_pad_due = reserve_pads

        dummy_request_ids = [ATTENTION_DP_DUMMY_REQUEST_ID]
        token_nums = None
        if not self._adp_dummy_is_gen and self.kv_cache_transceiver is not None:
            # The dummy only needs a non-empty context request to enter the
            # context lifecycle and collectives. max_num_tokens is a batch-wide
            # scheduling limit; using it as one synthetic prompt performs a
            # full max-sized prefill on every idle ADP rank. Helix raises this
            # minimum to two tokens in the KV manager and capacity check.
            token_nums = [1]

        if not self._has_adp_dummy_kv_capacity(token_nums):
            if not self._adp_pad_due:
                PyExecutor._note_adp_pad(self, "none")
            logger.warning_once(
                "Unable to fit the complete attention-DP dummy KV allocation; "
                "skipping this forward iteration and retrying",
                key="attention_dp_dummy_insufficient_kv_capacity")
            return

        if (not self._enable_adp_dummy_fixes
                or self.kv_cache_transceiver is None):
            try:
                dummy_requests = self.kv_cache_manager.add_dummy_requests(
                    request_ids=dummy_request_ids,
                    token_nums=token_nums,
                    is_gen=self._adp_dummy_is_gen,
                    prepare_resource=True,
                    max_num_draft_tokens=self.max_total_draft_tokens,
                )
            except OutOfPagesError:
                dummy_requests = None
            if not dummy_requests:
                # Both KV cache managers report allocation failure by returning
                # None, expecting the caller to retry on a later iteration. An
                # empty batch is safe here because _can_queue() allgathers batch
                # sizes, so every rank skips the forward pass together.
                if not self._adp_pad_due:
                    PyExecutor._note_adp_pad(self, "none")
                logger.warning_once(
                    "Cannot allocate the attention DP pad dummy request; this "
                    "rank schedules an empty batch and the fleet will retry.",
                    key="adp_pad_dummy_alloc_failed")
                return
            llm_request = dummy_requests[0]
            PyExecutor._note_adp_pad(self, "fresh")
            llm_request.is_attention_dp_dummy = True
            spec_resource_manager = self.resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER)
            if spec_resource_manager is not None:
                spec_resource_manager.add_dummy_requests(dummy_request_ids)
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
                prepare_resource=True,
                max_num_draft_tokens=self.max_total_draft_tokens,
            )
        except OutOfPagesError:
            dummy_requests = None
        if not dummy_requests:
            if not self._adp_pad_due:
                PyExecutor._note_adp_pad(self, "none")
            PyExecutor._pad_warning(
                self,
                "Cannot allocate ADP pad dummy; rank schedules an empty batch and the fleet will retry."
            )
            return

        dummy_request = dummy_requests[0]
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if spec_resource_manager is not None:
            try:
                spec_resource_manager.add_dummy_requests(dummy_request_ids)
            except NoFreeSlotsError:
                self.kv_cache_manager.free_resources(dummy_request)
                return

        assert dummy_request is not None
        PyExecutor._note_adp_pad(self, "fresh")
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
        `_balance_adp_requests`. A generation dummy is used rather than the
        context dummy the pre-schedule path would pick, since this rank is empty
        precisely because it is short of KV cache. Not reached under pipeline
        parallelism, which does not call `_prepare_and_schedule_batch`.

        The padding reserve, when held and free, is the pad: it takes no
        page and needs no ``resume``, so a full pool cannot refuse it. A fresh
        dummy is allocated only without a free reserve. A rank with no active
        request is padded here when the pre-schedule pad left its generation
        pad to the reserve (``_adp_pad_due``), so an idle rank on a full pool
        pads as well.
        """
        if not (self.enable_attention_dp or self._always_step):
            return
        admission = getattr(self, "_context_admission", None)
        if not self._always_step and admission is not None and admission.idle_hold(
                self):
            return  # the model's context admission holds every rank idle: no forward
        if scheduled_batch is None:
            return
        parking = 0
        if scheduled_batch.batch_size != 0:
            # A batch whose every request the KV connector will park on an async prefix load is
            # empty by the time the fleet's second can_queue check runs; pad it now, like an empty batch.
            parking = PyExecutor._scheduled_pending_load_count(
                self, scheduled_batch)
            if parking == 0 or parking < scheduled_batch.batch_size:
                return
        if not self._always_step:
            # (always-step: an empty batch is padded unconditionally, so the shared-EP groups keep their lockstep)
            if self.expected_num_active_requests <= 0:
                return
            # A rank without active requests is padded here only when the pre-schedule pad left its generation pad to
            # the reserve or could not allocate it (``_adp_pad_due``); otherwise that pad already decided. With a KV
            # connector, a canceled load can remove the last local request during recovery while peers still need
            # this owner to take part in the forward, so such a rank pads as well.
            if (not self.active_requests
                    and not getattr(self, "_adp_pad_due", False)
                    and getattr(self, "kv_connector_manager", None) is None):
                return
            # This path also pads a rank that already holds active requests, so it
            # must respect the cap that `_pad_attention_dp_dummy_request` asserts
            # against. A rank at the cap is not starved anyway.
            if len(self.active_requests) >= _adp_route_cap(self):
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
        dummy_request_ids = [ATTENTION_DP_DUMMY_REQUEST_ID]
        # The reserve first -- it holds this very dummy's KV cache for good, so the pad takes no page and needs no
        # resume; a fresh dummy only when no reserve is held or its use is still open.
        reserve_use = PyExecutor._take_adp_pad_reserve_as_dummy(self)
        dummy_requests = [reserve_use] if reserve_use is not None else None
        has_capacity = True
        if not dummy_requests:
            has_capacity = self._has_adp_dummy_kv_capacity(None)
        if not dummy_requests and has_capacity:
            try:
                # Degrade to an empty batch rather than propagate: the ranks have
                # yet to agree on can_queue, so a rank-local raise would strand the
                # peers in the collectives that follow.
                dummy_requests = self.kv_cache_manager.add_dummy_requests(
                    request_ids=dummy_request_ids,
                    token_nums=None,
                    is_gen=True,
                    prepare_resource=True,
                    max_num_draft_tokens=self.max_total_draft_tokens,
                )
            except (OutOfPagesError, NoFreeSlotsError):
                dummy_requests = None
        if not dummy_requests:
            PyExecutor._note_adp_pad(self, "none")
            if not has_capacity:
                logger.warning_once(
                    "attention-DP rank scheduled an empty batch and cannot afford "
                    "even a padding dummy; the forward pass is vetoed fleet-wide "
                    "this iteration",
                    key="attention_dp_empty_batch_no_pad_capacity")
            else:
                logger.warning_once(
                    "Could not allocate the attention-DP empty-batch padding "
                    "dummy; retrying next iteration",
                    key="attention_dp_empty_batch_pad_alloc_failed")
            return

        dummy_request = dummy_requests[0]
        spec_resource_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.SPEC_RESOURCE_MANAGER)
        if (spec_resource_manager is not None and getattr(
                dummy_request, "py_from_adp_pad_reserve", False) is not True):
            try:
                spec_resource_manager.add_dummy_requests(dummy_request_ids)
            except NoFreeSlotsError:
                self.kv_cache_manager.free_resources(dummy_request)
                PyExecutor._note_adp_pad(self, "none")
                return

        PyExecutor._note_adp_pad(
            self, "reserve" if getattr(dummy_request, "py_from_adp_pad_reserve",
                                       False) is True else "fresh")
        dummy_request.is_attention_dp_dummy = True
        # Never grown by the V2 scheduler, so `_revert_gen_alloc` must skip it.
        dummy_request.py_skip_gen_alloc_revert = True
        self.active_requests.append(dummy_request)
        scheduled_batch.generation_requests.append(dummy_request)
        # Let `_finalize_adp_dummy_allocation` roll this back if the fleet still
        # cannot queue: no forward runs then, so the usual dummy teardown in
        # `_handle_responses` is not reached this iteration.
        self._pending_adp_dummy_request = dummy_request
        if parking:
            # Counted when the fleet forwards with it (_finalize_adp_dummy_allocation), not when a veto rolls it back.
            dummy_request.py_pending_load_pad = True
            if not getattr(self, "_adp_pending_load_pad_logged", False):
                self._adp_pending_load_pad_logged = True
                logger.info(
                    f"attention-DP pending-load pad: the {parking} scheduled request(s) of this rank all wait on "
                    f"asynchronous KV prefix loads; the rank forwards a generation dummy instead of vetoing every "
                    f"rank's forward ({ADP_PAD_PENDING_LOAD_ENV}=1, first use; counts on the 'ADP forward verdicts' "
                    f"line)")

    def _scheduled_pending_load_count(
            self, scheduled_batch: ScheduledRequests) -> int:
        """Requests of this rank's scheduled batch that the KV connector will park on an asynchronous prefix load
        (``KvCacheConnectorManager.count_scheduled_requests_pending_load``); 0 unless ``TLLM_ADP_PAD_PENDING_LOAD=1``
        and the connector moves KV."""
        if not getattr(self, "_adp_pad_pending_load", False) or not getattr(
                self, "_kv_connector_moves_kv", False):
            return 0
        return self.kv_connector_manager.count_scheduled_requests_pending_load(
            scheduled_batch)

    def _note_forward_verdict(self, scheduled_batch: ScheduledRequests,
                              first_can_queue: bool, can_queue: bool) -> None:
        """Per-rank counters of the attention-DP forward verdict, one record per iteration.

        Called once per iteration after the final ``can_queue``. The wall time between two calls is charged to the
        earlier verdict, so 'veto wall' is the time the fleet spent in iterations vetoed while some rank had work.
        Uses the batch sizes ``_can_queue`` already gathered (no collective). Every ``TLLM_ADP_VERDICT_REPORT_S``
        seconds (default 0 = off) one INFO line per rank reports and resets the counts.
        """
        period = getattr(self, "_adp_verdict_report_s", 0.0)
        if not period:
            return
        now = time.monotonic()
        st = getattr(self, "_adp_verdicts", None)
        if st is None:
            st = self._adp_verdicts = {
                "since": now,
                "last": None,
                "last_wasted": False
            }
        if st["last"] is not None:
            dt = now - st["last"]
            st["wall"] = st.get("wall", 0.0) + dt
            if st["last_wasted"]:
                st["veto_wall"] = st.get("veto_wall", 0.0) + dt
        st["last"] = now
        st["iters"] = st.get("iters", 0) + 1
        sizes = getattr(self, "_last_tp_batch_sizes", None) or []
        all_idle = getattr(self, "_last_all_idle",
                           False) is True and not can_queue
        work = bool(sizes) and max(
            sizes
        ) > 0 and not all_idle  # an all-idle skip: only pads anywhere, no work
        st["last_wasted"] = (not can_queue) and work
        if all_idle:
            st["veto_all_idle"] = st.get("veto_all_idle", 0) + 1
        real = ([
            r for r in self.active_requests if not r.is_attention_dp_dummy
        ] if not can_queue or scheduled_batch.num_context_requests else [])
        if not can_queue:
            key = "veto_second" if first_can_queue else "veto_first"
            st[key] = st.get(key, 0) + 1
            if work:
                st["veto_work"] = st.get("veto_work", 0) + 1
            if scheduled_batch.batch_size == 0:
                if first_can_queue:
                    why = "async_load_admission"
                elif not real:
                    # A pad dummy that the scheduler did not schedule leaves the rank as empty as an idle one.
                    why = ("dummy_not_scheduled" if any(
                        r.is_attention_dp_dummy
                        for r in self.active_requests) else "idle")
                elif all(r.is_disagg_generation_transmission_in_progress
                         for r in real):
                    why = "all_parked"
                else:
                    why = "nothing_fitted"
                st["empty_" + why] = st.get("empty_" + why, 0) + 1
        elif scheduled_batch.num_context_requests:
            st["ctx_steps"] = st.get("ctx_steps", 0) + 1
            st["ctx_tokens"] = st.get("ctx_tokens", 0) + sum(
                r.context_chunk_size for r in scheduled_batch.context_requests
                if not r.is_attention_dp_dummy)
            waiting = len(real) - sum(1 for r in scheduled_batch.all_requests()
                                      if not r.is_attention_dp_dummy)
            if waiting > 0:
                st["ctx_wait_steps"] = st.get("ctx_wait_steps", 0) + 1
                parked = sum(1 for r in real
                             if r.is_disagg_generation_transmission_in_progress)
                if parked >= waiting:
                    st["ctx_wait_parked"] = st.get("ctx_wait_parked", 0) + 1
        if now - st["since"] < period:
            return

        def g(k):
            return st.get(k, 0)

        steps = g("ctx_steps")
        # ADP_SKIP_IDLE_FORWARD_ENV only: without the knob the line is the one it always was.
        idle = f"all idle {g('veto_all_idle')}; " if getattr(
            self, "_adp_skip_idle_forward", False) else ""
        pads = getattr(self, "_adp_pending_load_pads", 0)
        self._adp_pending_load_pads = 0
        logger.info(
            f"ADP forward verdicts over {now - st['since']:.0f} s: {g('iters')} iterations; vetoed "
            f"{g('veto_first') + g('veto_second')} (first check {g('veto_first')}, after the async-load removal "
            f"{g('veto_second')}; {idle}{g('veto_work')} while a rank had work, {st.get('veto_wall', 0.0):.1f} s of "
            f"{st.get('wall', 0.0):.1f} s wall); pending-load pads {pads}; empty here at a veto: idle {g('empty_idle')}, "
            f"async-load admission {g('empty_async_load_admission')}, all parked {g('empty_all_parked')}, nothing fitted "
            f"{g('empty_nothing_fitted')}, dummy not scheduled {g('empty_dummy_not_scheduled')}; ctx steps {steps}, {g('ctx_tokens')} tokens "
            f"({g('ctx_tokens') / steps if steps else 0:.0f}/step), {g('ctx_wait_steps')} with requests waiting here "
            f"({g('ctx_wait_parked')} only on async loads)")
        self._adp_verdicts = {
            "since": now,
            "last": now,
            "last_wasted": st["last_wasted"]
        }

    @nvtx_range("_prepare_disagg_gen_resources")
    def _prepare_disagg_gen_resources(self, requests: List[LlmRequest]) -> None:
        """Prepare resource-manager state for gen-init requests about to
        receive their KV cache; the coordinator calls this right before it
        starts the receive."""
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

        # These requests skip the context branch of _prepare_tp_inputs (their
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

    @nvtx_range("_prepare_disagg_gen_transmission_complete")
    def _prepare_disagg_gen_transmission_complete(self, scheduled_batch):
        # Commits still deferred from a step whose loop did not run them.
        self.disagg.commit_deferred_gen_receives()
        cache_trans_complete_requests = self.disagg.completed_gen_receives(
            scheduled_batch)
        if not cache_trans_complete_requests:
            return
        requests = ScheduledRequests()
        requests.context_requests_last_chunk = cache_trans_complete_requests
        self.resource_manager.resource_managers[
            ResourceManagerType.SEQ_SLOT_MANAGER].prepare_resources(requests)
        self._setup_sampler_step(requests)
        # KDA fused-verify replay caches: the ctx->gen state transfer
        # populates only the base mamba conv/ssm pools; with one-model
        # spec decoding (e.g. SA) the first forward for these requests
        # takes the fused verify path, which reads the per-slot
        # kda_conv_* replay caches instead of the conv pool. Seed them
        # from the transferred conv states before the first step
        # (otherwise the recurrent state is permanently contaminated by
        # a zero/stale conv window; K3 SA-in-disagg GSM8K -0.6pp).
        if self.model_engine.enable_spec_decode:
            kv_mgr = self.resource_manager.resource_managers.get(
                ResourceManagerType.KV_CACHE_MANAGER)
            seed = getattr(kv_mgr, 'seed_kda_replay_caches_for_disagg_gen',
                           None)
            if seed is not None:
                seed([
                    req.py_request_id for req in cache_trans_complete_requests
                ])

        for req in scheduled_batch.generation_requests:
            # Re-checked per request: the sampler setup above may have failed
            # and terminated the request, leaving nothing to finish.
            if not self.disagg.try_finish_gen_receive(
                    req, defer_commit=self._defer_gen_reuse_commit):
                continue
            pool_gen = getattr(self, "_kv_pool_gen", None)
            if pool_gen is not None:
                # TRTLLM_KV_POOL: the prompt KV arrived; its full blocks' pages are registered for the pre-copy.
                pool_gen.on_received(req, self.kv_cache_manager)
            if getattr(self, "_kv_hooks", None) is not None:
                self._kv_hooks.on_kv_received(req)
            req.decoding_iter = 1
            req.py_decoding_iter = 1
            first_gen_tokens = req.context_phase_params.first_gen_tokens
            ctx_draft_tokens = req.context_phase_params.draft_tokens
            if not ctx_draft_tokens and self.model_engine.enable_spec_decode:
                # CTX has no speculative decoding — fill dummy draft tokens
                # so model_engine builds the correct input shape (1 + draft_len
                # tokens per gen request). Dummies will be rejected on verify,
                # and the draft model will produce real tokens for next step.
                ctx_draft_tokens = [0
                                    ] * self.model_engine.max_total_draft_tokens
            if ctx_draft_tokens and getattr(self.model_engine,
                                            "enable_spec_decode", False):
                # Either handoff (the CTX placeholders, e.g. a DFlash block
                # worker's [0] * K, or the fill above): no drafter proposed
                # them on this server and the slot's draft-prob row is not
                # theirs, so under rejection sampling they are verified against
                # the one-hot placeholder row, see
                # DISAGG_FIRST_STEP_NO_DRAFT_ENV_VAR.
                spec_config = getattr(self.model_engine, "spec_config", None)
                ctx_draft_tokens = disagg_first_step_draft_tokens(
                    req, ctx_draft_tokens, spec_config is not None
                    and spec_config.use_rejection_sampling)
            req.py_draft_tokens = [] if ctx_draft_tokens is None else ctx_draft_tokens
            beam_width = req.py_beam_width
            if not self._update_sampler_state_for_disagg_gen_request(
                    req, beam_width, first_gen_tokens):
                continue
            for beam in range(0, beam_width):
                req.add_new_token(first_gen_tokens[beam], beam)

            self._maybe_prepend_logprobs_and_logits(req, beam_width)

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
                beam_idx for beam_idx in range(beam_width)
                if first_gen_tokens[beam_idx] == end_id
            ]
            if finished_beams:
                pending_harvest = beam_search_store.pending_harvest
                pending_harvest[seq_slot,
                                torch.tensor(finished_beams,
                                             device=pending_harvest.device,
                                             dtype=torch.long)] = True
        return True

    @staticmethod
    def _maybe_attach_ctx_usage(request: LlmRequest, response):
        """Surface gen-first ctx usage (delivered via the KV-transfer aux
        buffer in RxSession.unpack_aux) onto the response so the postprocessor
        adopts the context-side prompt/cached token accounting."""
        attach_ctx_usage(request, response)

    def _maybe_prepend_logprobs_and_logits(self, req, beam_width):
        """Prepend logprobs and generation logits for first_gen_tokens
        if transferred from prefill."""
        disagg_params = getattr(req, 'py_disaggregated_params', None)
        if disagg_params is None:
            return

        if getattr(disagg_params, 'first_gen_log_probs', None) is not None:
            if beam_width != 1:
                pass
            else:
                req.py_result.append_log_probs(
                    [disagg_params.first_gen_log_probs])

        if getattr(disagg_params, 'first_gen_logits', None) is not None:
            if beam_width != 1:
                logger.warning(
                    "Skipping first_gen_logits prepend for "
                    "request %s: beam_width=%s is not supported.",
                    req.py_request_id, beam_width)
            else:
                device = torch.device('cuda', self.device_id)
                for logits_tensor in disagg_params.first_gen_logits:
                    req.py_result.append_generation_logits(
                        logits_tensor.to(device))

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
        self.disagg.send_completed_context(scheduled_requests)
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
                keep_state = self._unsent_context_state(req)
                self.async_transfer_manager.start_transfer(req)
                if keep_state is not None:
                    req.state = keep_state

    def _unsent_context_state(self,
                              req: LlmRequest) -> Optional[LlmRequestState]:
        """The state a context-only request the transceiver never sent keeps under a connector save (crash guard).

        A context-only request that ended during prefill (cancelled, or on a stop token) is never handed to the
        transceiver, so it has no context phase params. ``start_transfer`` pins its pages for the connector's saves,
        which may still read them, but also moves it to DISAGG_CONTEXT_TRANS_IN_PROGRESS, and building its response
        in that state fails in C++ ``createResult`` on the missing params ("bad optional access"), which kills the
        context instance (a simpler fix skips the save, which here would free pages a
        save may still be reading). Keeping the request's own state answers it as an ordinary finished request while
        its pages stay pinned in the transfer manager until the last save lands. Returns None when the request was
        sent (or the transceiver owns its state), or unless TLLM_CTX_UNSENT_CONNECTOR_SAVE_GUARD=1 (default off).
        """
        if not getattr(self, "_unsent_ctx_save_guard",
                       False) or self.kv_cache_transceiver is None:
            return None
        if not req.is_context_only_request or req.context_phase_params is not None:
            return None
        if req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS:
            return None
        return req.state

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
        for req in requests:
            if req.is_finished:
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
        `_prepare_inputs` then picks up the cached embedding and the mixin
        consume site waits on the recorded CUDA event.

        Shared between `_executor_loop` (non-overlap) and
        `_executor_loop_overlap`. `self.previous_batch` is always None in
        non-overlap mode, so the second union term is a no-op there.
        """
        model = getattr(self.model_engine, "model", None)
        if model is None:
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
        max_prefetch_ahead = (
            self.llm_args.multimodal_config.encoder_side_stream_max_ahead)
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

    def _take_head_split_plan(self):
        """The head-split plan of the forward about to run, from the rows the last _can_queue gathered (consumed here), or
        None. Every attention-DP rank forwards on the same iterations, so the step counter and the plan agree on all
        ranks; a forward without gathered rows gets None and does not count (model warm-up never reaches _forward_step).
        Without a KV connector that moves KV the only _can_queue runs before prepare_resources, so its rows may not
        describe the forward: no plan then, unless KV pool hooks gather them again after prepare_resources
        (_head_split_regather)."""
        rows, self._head_split_rows = self._head_split_rows, None
        if rows is None:
            return None
        self._head_split_step += 1
        plan = (build_head_split_plan(self._head_split_step, rows,
                                      self._head_split)
                if self._kv_connector_moves_kv or self._head_split_regather else
                None)
        self._note_head_split(rows, plan)
        every = getattr(self, "_head_split_rows_every", 0)
        periodic = every > 0 and self._head_split_step % every == 0 and self.dist.rank == 0
        if periodic and plan is None:
            logger.info(
                f"context head split: step {self._head_split_step} rows {rows} -> no plan"
            )
        elif plan is not None and (self._head_split_logged < 10 or periodic):
            self._head_split_logged += 1
            logger.info(
                f"context head split: step {plan.step} rows {rows} -> chunks "
                f"{[(c.owner_rank, c.req_id, c.prefix_len, c.new_len) for c in plan.chunks]} shares "
                f"{[(s.owner_rank, s.helper_rank, s.first_kv_head) for s in plan.shares]} digest {plan.digest}"
            )
        return plan

    def _note_head_split(self, rows, plan) -> None:
        """Engagement counters of the head-split plan, one INFO line per 60 s on rank 0 (the plan is the same on every
        rank): forwards with gathered rows, plans built, owners, shares, steps declined because a rank above the mean had a
        call the fused kernel may not run, steps where a rank above the mean was skipped because its deepest chunk is not
        worth splitting (head_split_plan.splittable), and split owners charged a ratio above 1 (head_split_plan.owner_ratio
        at the owner's kept-head count) with their mean ratio. Decision-neutral."""
        st = self._head_split_stats
        st["forwards"] += 1
        total = sum(int(r[4]) for r in rows)
        above = [r for r in rows if total > 0 and len(rows) * int(r[4]) > total]
        if any(not int(r[3]) for r in above):
            st["declined"] += 1
        if any(
                int(r[3]) and not head_split_splittable(r[1], r[2])
                for r in above):
            st["skipped"] += 1
        if plan is not None:
            st["plans"] += 1
            st["owners"] += len(plan.chunks)
            st["shares"] += len(plan.shares)
            pairs = Counter(
                (s_.owner_rank, s_.helper_rank) for s_ in plan.shares)
            if len(pairs) != len(
                    plan.shares
            ):  # multi-share: shares beyond the first of their (owner, helper) pair
                st["multi_plans"] += 1
                st["multi_shares"] += len(plan.shares) - len(pairs)
            heads = int(rows[0][6])
            for c in plan.chunks:
                sent = sum(
                    1 for s_ in plan.shares
                    if s_.owner_rank == c.owner_rank and s_.req_id == c.req_id)
                ratio = head_split_owner_ratio(rows[c.owner_rank],
                                               heads - 2 * sent)
                if ratio > 1.0:
                    st["charged"] += 1
                    st["charged_ratio"] += ratio
        now = time.monotonic()
        if now - self._head_split_report_t < 60.0:
            return
        if self.dist.rank == 0:
            logger.info(
                f"context head split over {now - self._head_split_report_t:.0f} s: forwards {st['forwards']}, "
                f"plans built {st['plans']}, owners {st['owners']}, shares {st['shares']}, declined "
                f"{st['declined']} (a rank above the mean with a call the fused kernel may not run), skipped "
                f"{st['skipped']} (a rank above the mean whose deepest chunk is not worth splitting), owners "
                f"charged a ratio > 1: {st['charged']} (mean "
                f"{st['charged_ratio'] / max(1, st['charged']):.3f})" +
                (f", multi-share plans {st['multi_plans']} ({st['multi_shares']} repeated shares)"
                 if getattr(self, "_head_split_planner", 0) & 2 else ""))
        st.clear()
        self._head_split_report_t = now

    def _log_ctx_pairs(self, scheduled_requests: ScheduledRequests) -> None:
        """TLLM_CTX_PAIRS_LOG: this rank's scheduled context work of this forward (see the module constant)."""
        chunks = tokens = deepest = 0
        pairs = 0.0
        for req in scheduled_requests.context_requests:
            if getattr(req, "is_dummy", False):
                continue
            start, n = int(req.context_current_position), int(
                req.context_chunk_size)
            chunks += 1
            tokens += n
            pairs += n * (start + n / 2.0)
            deepest = max(deepest, start)
        logger.info(
            f"ctx pairs: iter {self.iter_counter} rank {self.dist.rank} chunks {chunks} tokens {tokens} "
            f"pairs {int(pairs)} max_prefix {deepest}")

    def _forward_step(
        self,
        scheduled_requests: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None
    ) -> Optional[dict[str, object]]:
        forward_t0 = time.perf_counter() if _FORWARD_SUBS else None
        if forward_t0 is not None:  # the runner's own pieces (forward.prepare_inputs / forward.run), once
            runner = getattr(self.model_engine, "_runner", None)
            if runner is not None and getattr(runner, "host_sub", None) is None:
                runner.host_sub = lambda name, executor=self: _host_sub(
                    executor, name)
                runner.host_laps = lambda executor=self: _host_laps(executor)
        # Before any GPU work of the step: no idle-keepalive chunk may run alongside a forward (it waits for the
        # chunks in flight and restarts the idle clock; gpu_keepalive.yield_for_work). Rank-local.
        keepalive = getattr(self, "_gpu_keepalive", None)
        if keepalive is not None:
            keepalive.yield_for_work()
        self._maybe_record_hang_diagnostic_phase(
            "forward_call",
            scheduled_requests,
            forward_completion="clear",
        )
        # First, before anything that can fail on one rank: the head-split step counter must advance on every rank.
        head_split = getattr(self, "_head_split", None)
        if head_split is not None:
            head_split.set_plan(self._take_head_split_plan())
        if _CTX_PAIRS_LOG and scheduled_requests.context_requests:
            self._log_ctx_pairs(scheduled_requests)
        ExpertStatistic.set_iter(self.iter_counter)
        # Pre-forward hooks a model registered (pre_forward_hooks.py; e.g. shared-EP valid
        # rows, the online-EPLB census): host side, before this step's graph replay or eager forward.
        from .pre_forward_hooks import HOOKS as _PRE_FORWARD_HOOKS
        from .pre_forward_hooks import run as _run_pre_forward_hooks
        if _PRE_FORWARD_HOOKS:
            _me = self.model_engine
            _tok = (_me.get_runtime_tokens_per_gen_step(_me.runtime_draft_len)
                    if getattr(_me, "enable_spec_decode", False) else 1)
            _run_pre_forward_hooks(scheduled_requests, int(_tok))
        # Router Replay (R3): the capturer is owned by the model engine (None
        # when the feature is off or for engines that do not support it).
        route_capture = getattr(self.model_engine, "route_capture", None)
        if route_capture is not None:
            route_capture.set_iter(self.iter_counter)
            if not self.model_engine.is_warmup:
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

        num_ctx_tokens = sum(req.context_chunk_size
                             for req in scheduled_requests.context_requests)
        adp_dummy_ctx_tokens, adp_dummy_gen_tokens = \
            self._compute_adp_dummy_tokens(scheduled_requests)
        self._iter_adp_dummy_ctx_tokens += adp_dummy_ctx_tokens
        self._iter_adp_dummy_gen_tokens += adp_dummy_gen_tokens

        @nvtx_range(
            f"[Executor] _forward_step {self.iter_counter}: {scheduled_requests.num_context_requests} ctx reqs, {num_ctx_tokens} ctx tokens, {scheduled_requests.num_generation_requests} gen reqs"
        )
        def forward(scheduled_requests, resource_manager, new_tensors_device,
                    cache_indirection_buffer):
            # getattr: minimal executors (test stubs, subclasses built without __init__) have no writer
            forward_rows = getattr(self, "_forward_rows", None)
            if forward_rows is not None:
                forward_rows.before_forward(scheduled_requests)
            return self.model_engine.forward(
                scheduled_requests,
                resource_manager,
                new_tensors_device,
                cache_indirection_buffer=cache_indirection_buffer)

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

            # Run model forward on the execution stream for proper synchronization
            # with KVCacheTransferManager's onboard/offload operations.
            self.execution_stream.wait_stream(torch.cuda.current_stream())
            self._attach_encoder_output_to_execution_stream(scheduled_requests)
            with torch.cuda.stream(self.execution_stream):
                ht = getattr(self, "_ht_cur",
                             None) if forward_t0 is not None else None
                if ht is not None:
                    ht.note_sub("forward.pre", time.perf_counter() - forward_t0)
                with _forward_sub(self, "forward.model"):
                    outputs = forward(scheduled_requests, self.resource_manager,
                                      new_tensors_device,
                                      cache_indirection_buffer)
                self._maybe_record_hang_diagnostic_phase(
                    "forward_returned",
                    scheduled_requests,
                    forward_completion="record",
                )
                self._mark_cross_kv_projection_consumed(scheduled_requests)

            # Ensure the default stream waits for execution_stream to complete
            # before downstream operations use the outputs.
            torch.cuda.current_stream().wait_stream(self.execution_stream)

            with _host_sub(self, "wait_for_save"):
                self._kv_connector_wait_for_save()
            if getattr(self, "_min_batch_waiter", None) is not None:
                self._min_batch_waiter.record_forward(
                    torch.cuda.current_stream())
            if route_capture is not None:
                route_capture.finish_forward()  # R3: disarm between forwards

            self._maybe_record_hang_diagnostic_phase("forward_complete",
                                                     scheduled_requests)

            return outputs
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

    def _update_generation_requests_that_will_complete_next_iteration(
            self, generation_requests: list[LlmRequest]):
        """ Update the generation requests that will complete next iteration.

        If overlap scheduling is enabled, we need update the state of generation requests that will complete next iteration
        and adjust the exclude_last_generation_logits flag accordingly.
        """
        kv_round_trip = self._kv_round_trip
        for request in generation_requests:
            if request.state != LlmRequestState.GENERATION_COMPLETE and request.will_complete_next_iteration(
            ):
                request.set_exclude_last_generation_logits(False)
                request.state = LlmRequestState.GENERATION_TO_COMPLETE
                if kv_round_trip is not None:
                    # KV round trip: announce the return now, so the context side copies
                    # the prompt pages during the request's last iteration.
                    kv_round_trip.gen_early_ready(request)
            elif kv_round_trip is not None and request.state != LlmRequestState.GENERATION_COMPLETE:
                # KV round trip (KvRoundTripConfig.early_return_iters): a fixed-length request
                # announces its return a few iterations before its last.
                kv_round_trip.gen_maybe_early_return(request,
                                                     self.max_draft_len + 1)

    def _update_request_states_tp(self, scheduled_requests: ScheduledRequests):
        # handle potential attention dp dummy request
        if self.active_requests and self.active_requests[
                -1].is_attention_dp_dummy:
            request = self.active_requests[-1]
            request.state = LlmRequestState.GENERATION_COMPLETE
            self.inflight_req_ids.erase(request.py_request_id)
            self._terminate_request(request)
            self.active_requests.remove(request)

        for request in scheduled_requests.context_requests:
            if request.state != LlmRequestState.GENERATION_COMPLETE:  # skip failed requests
                request.py_last_context_chunk = (
                    request.context_current_position,
                    request.context_current_position +
                    request.context_chunk_size)
                request.move_to_next_context_chunk()
            if request.context_remaining_length == 0:
                # Prefill is done for this request; drop pinned encoder outputs
                # (multimodal_embedding) and raw pre-encoder tensors that multimodal models stashed
                # on `py_multimodal_data`. Without this, encoder inputs and outputs for multi-modal
                # requests stay pinned on GPU through the full decode lifetime and can lead to OOMs
                # at high concurrency.
                _strip_py_multimodal_data_post_prefill(request)
                if not self.disable_overlap_scheduler and request.will_complete_next_iteration(
                ):
                    request.set_exclude_last_generation_logits(False)
                    request.state = LlmRequestState.GENERATION_TO_COMPLETE
                else:
                    request.state = LlmRequestState.GENERATION_IN_PROGRESS

    @nvtx_range("_update_request_states")
    def _update_request_states(self, scheduled_requests: ScheduledRequests):
        cp_config = self.dist.cp_config
        if 'cp_type' in cp_config:
            cp_type = cp_config['cp_type']
            if cp_type == CpType.HELIX:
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
    def _sample_async(self, scheduled_batch,
                      batch_outputs) -> SampleState | None:
        self._maybe_record_hang_diagnostic_phase("sampling", scheduled_batch)
        try:
            if batch_outputs is not None:
                num_context_logits_prefix_sum = [0]
                prefix_sum = 0
                num_context_tokens = 0
                for request in scheduled_batch.context_requests:
                    context_chunk_size = request.context_chunk_size
                    prefix_sum += context_chunk_size if request.py_return_context_logits else 1
                    num_context_logits_prefix_sum.append(prefix_sum)
                    num_context_tokens += context_chunk_size

                beam_width = self.sampler.beam_width(
                    scheduled_batch.all_requests())

                HandleLogits()(scheduled_batch.context_requests,
                               scheduled_batch.generation_requests,
                               batch_outputs["logits"], beam_width,
                               num_context_logits_prefix_sum,
                               self.sampler.is_generation_model())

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

    @nvtx_range("_update_requests")
    def _update_requests(self,
                         sample_state: SampleState,
                         resource_manager: Optional[ResourceManager] = None):
        try:
            self.sampler.update_requests(sample_state, resource_manager)
            self._accumulate_spec_dec_stats(sample_state)
        except Exception as e:
            traceback.print_exc()
            error_msg = str(e)
            logger.error(f"Encountered an error in sampling: {error_msg}")
            self._handle_errors(error_msg)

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
        requests = getattr(sample_state, 'requests', None)
        if not requests:
            return
        for request in requests:
            drafted_step = getattr(request, 'py_num_draft_tokens_verified', 0)
            if drafted_step <= 0:
                continue
            request.py_num_draft_tokens_verified = 0
            py_num_accepted = request.py_num_accepted_draft_tokens
            # Mirror C++ LlmRequest::updateNumTokensPerIteration, which
            # clamps the drafted count to getMaxDraftPathLen(): with
            # tree-based drafting the request carries up to
            # max_total_draft_tokens draft tokens, but at most
            # max_draft_len (the max path length) of them can be accepted
            # in one step, so the acceptance-rate denominator counts paths,
            # not trees. No-op for linear chains (drafted_step <=
            # max_draft_len there).
            drafted = (min(drafted_step, self.max_draft_len)
                       if self.max_draft_len > 0 else drafted_step)
            request.py_total_draft_tokens += drafted
            request.py_total_accepted_draft_tokens += py_num_accepted
            # Grow rather than clamp. max_draft_len can exceed the arrays'
            # initial capacity under tree drafting, and truncating here would
            # silently drop every position past it -- leaving the arrays
            # unable to reconcile with py_total_accepted_draft_tokens, which
            # is exact. The Prometheus label-cardinality bound is enforced in
            # MetricsCollector, not here, so per-request accuracy and metrics
            # cardinality no longer share one constant.
            if drafted_step > len(request.py_per_pos_drafted):
                request.py_per_pos_drafted.extend(
                    [0] * (drafted_step - len(request.py_per_pos_drafted)))
            if py_num_accepted > len(request.py_per_pos_accepted):
                request.py_per_pos_accepted.extend(
                    [0] * (py_num_accepted - len(request.py_per_pos_accepted)))
            for pos in range(drafted_step):
                request.py_per_pos_drafted[pos] += 1
            for pos in range(py_num_accepted):
                request.py_per_pos_accepted[pos] += 1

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
            self.is_shutdown = True
            logger.error(
                f"Fatal error detected, initiating shutdown: {error_msg}")
            requests = None

            # Drain waiting_queue so that queued-but-not-yet-activated
            # requests don't get picked up on the next iteration.
            # These are RequestQueueItems (not yet LlmRequests), so we
            # fail them via error responses.  Buffer all responses and
            # call _enqueue_responses once after the loop so every rank
            # enters the same number of collectives (attention-DP /
            # gather-all modes use collective gathers internally).
            waiting_responses: List[Tuple[int, LlmResponse]] = []
            while self.waiting_queue:
                item = self.waiting_queue.pop_request()
                if (self.gather_all_responses
                        or self.dist.rank == 0) and item.request is not None:
                    waiting_responses.append(
                        (item.id,
                         LlmResponse(request_id=item.id,
                                     error_msg=error_msg,
                                     client_id=getattr(item.request,
                                                       'client_id', None))))
            # Also drain executor_request_queue so items already queued
            # but not yet fetched by the main loop are not scheduled
            # after the CUDA context is corrupted.  Safe to use empty()
            # here because is_shutdown is True and the queue's active
            # flag is about to be set False, so no new items arrive.
            raw_queue = self.executor_request_queue.get_request_queue()
            while not raw_queue.empty():
                item = raw_queue.get_nowait()
                if item.is_shutdown_request:
                    continue
                if ((self.gather_all_responses or self.dist.rank == 0)
                        and item.request is not None):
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
        pool_tag = getattr(self, "_kv_pool_gen", None) is not None
        for request in failed_requests:
            req_id = request.py_request_id
            request.state = LlmRequestState.GENERATION_COMPLETE
            if pool_tag:
                # TRTLLM_KV_POOL: why this request's KV is freed (the generation side's free-path audit counts it).
                request.py_kv_pool_free_reason = "error"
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
            error_responses[req_id] = LlmResponse(
                request_id=req_id,
                error_msg=error_msg,
                client_id=request.py_client_id)
        if requests is None:
            self.active_requests.clear()
        else:
            self.active_requests = [
                request for request in self.active_requests
                if request not in requests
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
            self._enqueue_responses(pending + list(error_responses.items()))
            for request in pending_terminations:
                self._terminate_request(request)

        if not defer_termination:
            for request in failed_requests:
                self._terminate_request(request)

        if self._fatal_error is not None:
            self.executor_request_queue.enqueue_shutdown_request()
            if multi_rank_adp and not fatal_is_collective_aligned:
                # Only a novel rank-local fatal raises to force local teardown;
                # a synchronized fatal has already published in lockstep and
                # tears down every rank together via is_shutdown.
                raise self._fatal_error

    def _terminate_request(self, request: LlmRequest) -> None:
        if getattr(request, "py_from_adp_pad_reserve", False) is True:
            # One use of the padding reserve ends; its KV cache is kept.
            PyExecutor._release_adp_pad_reserve_use(self, request)
            return
        relay = getattr(self, "_gen_relay", None)
        if relay is not None and relay.take(request, self.kv_cache_manager):
            # The gen relay holds its pages until it copied what the pool evicted; `_gen_relay_release` ends it.
            return
        pool_gen = getattr(self, "_kv_pool_gen", None)
        if pool_gen is not None and pool_gen.take(request,
                                                  self.kv_cache_manager):
            # TRTLLM_KV_POOL: held until every pre-copied block of it landed; `_gen_relay_release` ends it. Only its
            # KV pages stay: its sequence slot, drafter and PEFT resources go now (held finished requests
            # kept their slots, and a completed receive then raised NoFreeSlotsError).
            self._free_held_request_extras(request)
            return
        connector = getattr(self, "kv_connector_manager", None)
        if connector is not None:
            connector.release_unstarted_prefix_loads(request)
            if connector.defer_load_termination(request):
                return
            transfers = getattr(self, "async_transfer_manager", None)
            if (self._is_kv_manager_v2 and transfers is not None and
                    request.py_request_id in transfers.requests_in_transfer()):
                return
        # Dummy requests don't participate in disagg KV cache transfers,
        # so they must bypass the PP termination handler to avoid stale
        # sequences in the KV cache manager (the handler delays removal,
        # but the dummy ID is reused every iteration).
        if (self._disagg_pp_termination_handler is not None
                and not request.is_dummy_request):
            self._disagg_pp_termination_handler.terminate(request)
        else:
            self._do_terminate_request(request)

    def _free_held_request_extras(self, request: LlmRequest) -> None:
        """TRTLLM_KV_POOL: a request the generation pool holds keeps only its KV cache pages. Every other resource
        manager frees it now, in free_resources' order -- as a context hand-off's start_transfer does -- and once: its
        release (`_free_request_resources`) then frees the pages alone. A manager that is the KV cache manager under
        another name (a drafter sharing it) is left to that release."""
        if getattr(request, "py_kv_pool_extras_freed", False):
            return
        kv_cache_manager = self.resource_manager.resource_managers.get(
            ResourceManagerType.KV_CACHE_MANAGER)
        for resource_type, resource_manager in reversed(
                self.resource_manager.resource_managers.items()):
            if (resource_type == ResourceManagerType.KV_CACHE_MANAGER
                    or resource_manager is None
                    or resource_manager is kv_cache_manager
                    or not hasattr(resource_manager, "free_resources")):
                continue
            resource_manager.free_resources(request)
        request.py_kv_pool_extras_freed = True

    def _free_request_resources(self, request: LlmRequest) -> None:
        """Release execution resources without removing response routing."""
        connector = getattr(self, "kv_connector_manager", None)
        # Connector first: executors without one (incl. test doubles built without __init__) take the base path.
        if (connector is not None and self.enable_attention_dp
                and connector.has_pending_transfers(request.request_id)):
            self._kv_connector_fail(
                f"Attempted to release request {request.request_id} with pending DMA"
            )
        _join_pending_page_reads(self, [request])
        if getattr(request, "py_kv_pool_extras_freed", False):
            # TRTLLM_KV_POOL: released by the generation pool -- its hold freed everything else already.
            self.resource_manager.resource_managers[
                ResourceManagerType.KV_CACHE_MANAGER].free_resources(request)
        else:
            self.resource_manager.free_resources(request)
        self._prefetched_request_ids.discard(request.py_request_id)
        # Only the store tier fills this map; without one it stays empty.
        store_prefetched = getattr(self, "_store_prefetched", None)
        if store_prefetched:
            store_prefetched.pop(request.py_request_id, None)
        if self._store_admit_gate is not None:
            self._store_admit_gate.discard(request.py_request_id)
        self.disagg.forget_request(request.py_request_id)
        _drop_verdict_hold(
            request
        )  # the unified pool: a verdict still pending for its load never comes now

    def _do_terminate_request(self, request: LlmRequest) -> None:
        # Only a terminated request's cache may close late; preemption and
        # recompute pauses release theirs through other paths, at once.
        with (self.kv_cache_manager.deferring_closes()
              if self._kv_defer_close_armed else nullcontext()):
            self._free_request_resources(request)
        # Cancellation and request-scoped failures can terminate before the
        # normal post-prefill release point, including with a partial buffer.
        _strip_py_multimodal_data_post_prefill(request)
        if self.gather_all_responses or self.dist.rank == 0:
            self.result_wait_queues.pop(request.py_request_id, None)

    def _on_disagg_pp_termination(self, request: LlmRequest) -> None:
        """Finish a PP-synchronized termination and any deferred recompute."""
        request_id = request.py_request_id
        if request_id not in self._pending_recompute_pause_ids:
            self._do_terminate_request(request)
            return

        should_recompute = (any(active_request is request
                                for active_request in self.active_requests)
                            and not request.is_finished)
        if should_recompute:
            self._free_request_resources(request)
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

        async_transfer_manager = getattr(self, "async_transfer_manager", None)
        if (getattr(request, "is_context_only_request", False) is True
                and async_transfer_manager is not None and request.py_request_id
                in async_transfer_manager.requests_in_transfer()):
            if self.disagg.inflight_cancel_active():
                self.disagg.request_cancellation(request)
            return False

        if not self._is_request_in_transmission(request):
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
        for request in self.active_requests:
            req_id = request.py_request_id if not request.is_child else request.parent_request_id
            if req_id not in canceled_req_ids_set:
                continue

            is_cancelled = self._try_cancel_request(request)
            if is_cancelled:
                # Mark requests as finished, then, we reuse all existing code
                # to clean up the KV cache resources.
                request.py_kv_transfer_timed_out = False
                request.finish_by_reason(FinishReason.CANCELLED)
                if getattr(self, "_kv_pool_gen", None) is not None:
                    request.py_kv_pool_free_reason = "cancelled"
                request.decoding_iter = request.py_decoding_iter
                if self._kv_connector_moves_kv:
                    # A request cancelled mid-prefill can have a connector save
                    # outstanding against the blocks it has filled so far, and
                    # the response pass below frees them as soon as it sees this
                    # request finished.
                    self._start_connector_async_save(request)
            else:
                still_pending_canceled_ids.append(req_id)

        # Clear list of requests marked for cancellation and add back those that failed to cancel.
        self.canceled_req_ids.clear()
        self.canceled_req_ids.extend(still_pending_canceled_ids)

    @nvtx_range("_enqueue_responses")
    def _enqueue_responses(self, responses: Iterable[Tuple[int, LlmResponse]]):
        """Publish responses (a gather of the attention-DP ranks to rank 0). Under TLLM_ADP_CTX_ONE_RESPONSE_GATHER: held
        while the overlap loop runs a step through `_call_holding_responses`; otherwise merged with what is held and
        buffered (`_merge_held_responses`), published in ONE gather, and the buffered requests terminated after it."""
        # getattr: executors assembled without __init__ (test harnesses) run the default path.
        if not getattr(self, "_one_response_gather", False):
            self._publish_responses(responses)
            return
        responses = list(responses)
        if self._defer_response_gather:
            if responses:
                self._response_hold.extend(responses)
                self._one_gather_stats["held_first_token"] += len(responses)
            return
        responses, terminations = self._merge_held_responses(responses)
        self._publish_responses(responses)
        # As _flush_pending_transfer_responses: terminated only after the gather published their responses.
        for request in terminations:
            self._terminate_request(request)
        self._report_one_gather()

    def _publish_responses(self, responses: Iterable[Tuple[int, LlmResponse]]):
        self._maybe_record_hang_diagnostic_phase("enqueueing_responses")
        if 0 not in self.dist.mapping.tp_group and not self.gather_all_responses:
            self._maybe_record_hang_diagnostic_phase("response_enqueue_skipped")
            return

        if self.enable_attention_dp and self.dist.world_size != 1:
            group_tp = getattr(self, "_adp_group_tp", 1)
            if (group_tp > 1 and getattr(self, "_adp_dp_rank", 0) * group_tp
                    != self.dist.tp_rank):
                # Attention-DP groups: the group's other ranks produced the same responses; only its first rank
                # delivers them (each rank still enters the collective).
                responses = []
            if not self.gather_all_responses:
                responses_list = self.dist.tp_gather(responses)
            else:
                responses_list = self.dist.allgather(responses)
            if self.dist.rank == 0 or self.gather_all_responses:
                gather_responses = []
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
                        gather_responses.extend(resp)
                    responses = gather_responses
        logger.debug(
            f'after gather, rank = {self.dist.rank}, responses = {responses}')

        if self.dist.rank == 0 or self.gather_all_responses:
            with self.response_cv:
                for req_id, resp in responses:
                    if req_id in self.responses.keys():
                        self.responses[req_id].append(resp)
                    else:
                        self.responses.update({req_id: [resp]})
                    # (TODO: joyang) There are other types of responses, we need to sort out.
                    if type(
                            resp
                    ) == LlmResponse and req_id in self.result_wait_queues and self.result_wait_queues[
                            req_id] is not None:
                        self.result_wait_queues[req_id].put_response.remote(
                            resp.client_id, resp)
                self.response_cv.notify_all()
        self._maybe_record_hang_diagnostic_phase("responses_enqueued")

    @nvtx_range("_handle_first_token_response")
    def _handle_first_token_response(self, scheduled_batch):
        new_responses = []
        for req in scheduled_batch.generation_requests:
            if req.py_decoding_iter == 1:
                logger.debug(
                    f'Send first token response for request {req.py_request_id}'
                )
                # Snapshot prepended first_gen_logits for the response:
                #
                # 1. generation_logits is not stored on LlmResult; every
                #    access goes through __getattr__ -> PyResult property
                #    -> LogitsStorage, re-reading shared mutable state.
                # 2. All streaming responses reference the same PyResult,
                #    so later tokens mutate what earlier responses would
                #    read.
                # 3. With the overlap scheduler, exclude_last_generation_logits
                #    is True, which would hide the prepended logits since
                #    they are the only entry at this point.
                #
                # WAR: read the logits now (bypassing exclusion), then set
                # the tensor directly on LlmResult as an instance attribute.
                # This shadows __getattr__ so the consumer always gets the
                # correct, frozen logits.
                has_prepended_logits = self._has_prepended_logits(req)
                logits_snapshot = (req.py_result.get_latest_logits_unexcluded()
                                   if has_prepended_logits else None)
                response = req.create_response(False, self.dist.rank)
                if logits_snapshot is not None and response is not None:
                    response.result.generation_logits = logits_snapshot
                new_responses.append((req.py_request_id, response))

        self._enqueue_responses(new_responses)

    @nvtx_range("_emit_first_token_responses")
    def _emit_first_token_responses(self, prev_scheduled_requests):
        """Emit first-token responses ahead of `_sample_async` to reduce
        TTFT. Termination, cleanup, and perf stats remain in
        `_handle_responses`. Only invoked when
        `enable_early_first_token_response` is set.
        """
        new_responses = []
        for request in prev_scheduled_requests.all_requests():
            if request.py_decoding_iter != 1:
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

            request.draft_tokens = request.py_draft_tokens if get_draft_token_length(
                request) > 0 else []
            request.decoding_iter = request.py_decoding_iter

            # Snapshot first-token logits before `exclude_last_generation_logits`
            # would hide them; only the first logits chunk is appended at this
            # point. Same approach as in `_handle_first_token_response`.
            logits_snapshot = None
            if (self.should_exclude_last_generation_logits
                    and request.py_return_generation_logits):
                logits_snapshot = request.py_result.get_latest_logits_unexcluded(
                )

            response = request.create_response(False, self.dist.rank)
            if response is None:
                continue
            response.result.cached_tokens = request.cached_tokens
            self._maybe_attach_ctx_usage(request, response)
            if logits_snapshot is not None:
                response.result.generation_logits = logits_snapshot
            new_responses.append((request.py_request_id, response))

        self._enqueue_responses(new_responses)

    @nvtx_range("_handle_responses")
    def _handle_responses(self, emit_first_iter: bool = True):
        new_responses = []
        requests_to_terminate = []
        # Requests terminated by the coordinator's context reap (DISAGG_CONTEXT_COMPLETE);
        # included in the return value for stats but not re-terminated here.
        requests_finished_by_transfer = []
        new_active_requests = []
        timed_out_requests = []
        logger.debug(
            f'------before _handle_responses, rank = {self.dist.rank}, output = {self.active_requests}'
        )

        batch_token_time = self.perf_manager.get_timestamp()
        gpu_times_cache = {}

        for request in self.active_requests:
            req_id = request.py_request_id
            # no responses for dummy request, and finish it
            if request.is_attention_dp_dummy:
                requests_to_terminate.append(request)
                continue

            # A victim parked mid-preemption reads as finished here.
            # Responding would hand the client a final response for a request
            # about to re-prefill, and dropping it from active_requests would
            # leave _resume_preempted_request nothing to put back.
            if self._is_preemption_pending(request):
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

                is_cancelled = self.disagg.request_cancellation(request)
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

            if request.is_generation_only_request and not request.is_finished:
                # If request is in transmission, so we don't need to emit a response
                # Also, for the first iteration with overlap, we should skip since first
                # token has already been emitted previously
                if request.is_disagg_generation_transmission_in_progress or (
                        not self.disable_overlap_scheduler
                        and request.py_decoding_iter <= 1):
                    self.perf_manager.append_step_metrics(
                        request,
                        self.iter_counter,
                        batch_token_time=batch_token_time)
                    new_active_requests.append(request)
                    continue

            request.draft_tokens = request.py_draft_tokens or []
            request.decoding_iter = request.py_decoding_iter

            self.perf_manager.append_step_metrics(
                request, self.iter_counter, batch_token_time=batch_token_time)

            # Ensure C++ perf metrics (lastTokenTime, etc.) are always updated
            # independently of whether append_step_metrics early-returned.
            # This is critical for E2E latency computation in tracing/Prometheus.
            if request.return_perf_metrics and request.py_decoding_iter >= 1:
                request.update_perf_metrics(self.iter_counter)

            request_done = False
            if request.is_finished:
                # Guard the engine lookup -- minimal executors (unit tests)
                # may have no engine.
                route_capture = getattr(getattr(self, "model_engine", None),
                                        "route_capture", None)
                if route_capture is not None:
                    route_capture.attach_routes(request)  # R3: append routes
            should_emit = (request.py_decoding_iter == 1 or request.is_finished
                           or request.py_decoding_iter % self.stream_interval
                           == 0)
            # The early-emit prototype issues the (non-terminal) iter-1
            # response from `_emit_first_token_responses`; suppress it here.
            if (not emit_first_iter and request.py_decoding_iter == 1
                    and not request.is_finished):
                should_emit = False
            if should_emit:
                if request.return_perf_metrics:
                    # Response creation may finalize and copy scalar ctx GPU totals.
                    self.perf_manager.compute_batch_gpu_times(
                        [request], gpu_times_cache=gpu_times_cache)
                response = request.create_response(False, self.dist.rank)
                if response:
                    request_done = request.is_finished
                    response.result.cached_tokens = request.cached_tokens
                    self._maybe_attach_ctx_usage(request, response)
                    response.result.per_pos_drafted = request.py_per_pos_drafted
                    response.result.per_pos_accepted = request.py_per_pos_accepted
                    if request.py_total_draft_tokens > 0:
                        # Backfills RequestPerfMetrics.speculative_decoding on
                        # the client side; the C++ section is only populated
                        # by updateNumTokensPerIteration, which the PyTorch
                        # flow never calls.
                        response.result.spec_dec_totals = (
                            request.py_total_accepted_draft_tokens,
                            request.py_total_draft_tokens)
                    new_responses.append((req_id, response))

            if request_done:
                # PP=1-only early termination; the coordinator's release_transfer
                # gates on the same flag so the request terminates exactly once.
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

        self.active_requests.clear()
        self.active_requests.extend(new_active_requests)
        # Request should be terminated after enqueueing response to ensure we can enqueue response successfully.
        self._enqueue_responses(new_responses)
        for request in requests_to_terminate:
            self._terminate_request(request)
        # Under multi-rank ADP the coordinator defers the error response to
        # its synced drain; an in-place tp_allgather here would desync
        # (reached from per-rank-divergent gates).
        self.disagg.fail_timed_out(timed_out_requests)
        return requests_to_terminate + requests_finished_by_transfer

    def _await_any_response(self,
                            timeout: Optional[float] = None
                            ) -> List[LlmResponse]:

        def any_responses_ready():
            return len(self.responses) > 0 or self.is_shutdown

        responses = []
        with self.response_cv:
            self.response_cv.wait_for(any_responses_ready, timeout=timeout)
            for req_id, response in self.responses.items():
                responses += response
            self.responses = {}

        return responses

    def _await_single_response(
            self,
            id: int,
            timeout: Optional[float] = None) -> List[LlmResponse]:
        with self.response_cv:

            def key_has_response():
                # Wake on shutdown too so that an event-loop crash
                # cannot trap callers here forever (nvbug 6038228).
                return id in self.responses or self.is_shutdown

            self.response_cv.wait_for(key_has_response, timeout=timeout)
            if id in self.responses:
                return self.responses.pop(id)
            if self.is_shutdown:
                # The event-loop thread terminated before producing a
                # response for this request. Re-raise the original
                # exception (if any) so callers see a meaningful error
                # instead of hanging here or hitting a KeyError below.
                error = self._event_loop_error
                if error is not None:
                    # The caller is about to see the original exception, so
                    # the crash is reportable without killing the world.
                    self._event_loop_error_delivered.set()
                    raise RuntimeError(
                        f"Event loop terminated with error: {error}") from error
                raise RuntimeError(
                    f"Event loop shut down before a response was received "
                    f"for request {id}.")
            # Timed out without shutdown. Return [] to match the
            # documented timeout contract used by _await_any_response and
            # the other executor-API timeouts; the pre-fix code raised a
            # bare KeyError on this path, which all known callers had to
            # defend against anyway.
            return []

    def _terminate_requests(
            self, requests_to_terminate: Iterable[LlmRequest]) -> None:
        # todo: support work with self.inflight_req_ids.
        #       Currently, self.inflight_req_ids is not updated.
        for req in requests_to_terminate:
            self._terminate_request(req)

    def _pause_requests(self, requests_to_pause: Iterable[LlmRequest]) -> None:
        for req in requests_to_pause:
            req.pause(self.max_input_len)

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
                req.py_reset_cause = "paused"  # (the connector's ledger: its prefill so far is thrown away)
                try:
                    self._free_request_resources(req)
                finally:
                    req.py_reset_cause = None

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

    def _handle_speculative_decoding(
            self, scheduled_batch, previous_tensors,
            target_inputs) -> Optional[SampleStateTensorsSpec]:
        with request_context(is_draft=self.draft_model_engine is not None,
                             scheduled_requests=scheduled_batch):
            target_outputs = self.previous_batch.sample_state and self.previous_batch.sample_state.device
            assert target_outputs is not None, "target_outputs should not be None"
            new_target_inputs, num_accepted_tokens_device = self._accept_draft_tokens(
                scheduled_batch=scheduled_batch,
                target_inputs=target_inputs,
                target_outputs=target_outputs)

            self.drafter.generate_draft_tokens_with_overlap(
                scheduled_batch, self.resource_manager,
                previous_tensors.device if previous_tensors else None,
                new_target_inputs, num_accepted_tokens_device)

            # Pad draft tokens to the max draft length for CUDA graph compatibility
            self.has_previous_draft_tokens = new_target_inputs is not None and new_target_inputs.next_draft_tokens is not None

        return new_target_inputs

    def reset_prefix_cache(self):
        self.kv_cache_manager.reset_reuse_state()
        if self.enable_joint_kv_cache_reuse:
            self.draft_kv_cache_manager.reset_reuse_state()
        # R3: invalidate cached routes together with the KV reuse state. Guard the
        # engine lookup too -- minimal executors (unit tests) may have no engine.
        route_capture = getattr(getattr(self, "model_engine", None),
                                "route_capture", None)
        if route_capture is not None:
            route_capture.clear_shared()

    def _handle_guided_decoder_errors(
            self, scheduled_batch: ScheduledRequests,
            failed_requests: Optional[List[Tuple[int, str]]]):
        """Handle errors that occurred during guided decoding.

        Args:
            scheduled_batch: The current batch of scheduled requests
            failed_requests: List of (request_id, error_message) tuples for failed requests,
                           or None if no failures occurred
        """
        if not failed_requests:
            return

        failed_req_id_to_err = {req_id: err for req_id, err in failed_requests}

        for request in scheduled_batch.all_requests():
            if request.py_request_id not in failed_req_id_to_err:
                continue
            error_msg = failed_req_id_to_err[request.py_request_id]
            self._handle_errors(error_msg,
                                requests=[request],
                                charge_budget=False)
