# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import atexit
import os
import queue
import socket
import sys
import threading
import time
import traceback
import types
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Union,
    get_args,
    get_origin,
)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import zmq
from pydantic import BaseModel
from torch.distributed.constants import default_pg_timeout

from tensorrt_llm import _visual_gen_work_log as work_log
from tensorrt_llm._torch.distributed.initialization import init_torch_distributed
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._torch.visual_gen.batching import (
    BatchInfo,
    DynamicBatchScheduler,
    NonBlockingBatchCollector,
    split_batch_output,
)
from tensorrt_llm._torch.visual_gen.memory_monitor import MemoryReportGatherer, WorkerMemoryMonitor
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm.bindings.BuildInfo import check_cuda_architecture_supported
from tensorrt_llm.bindings.internal import start_coordinator_watchdog
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.llmapi.utils import configure_cpu_affinity
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import VisualGenArgs

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.params import VisualGenParams


# Timeouts (seconds) for the client-side coordinator.
POLL_TIMEOUT = 0.01
AWAIT_TIMEOUT = 0.05
THREAD_TIMEOUT = 5.0
WORKER_TIMEOUT = 2.0
EXT_WORKER_TEARDOWN_TIMEOUT = 30.0
WORKER_SPAWN_SHUTDOWN_TIMEOUT = 5.0
# TLLM_VISUAL_GEN_CLIENT_WAKE=1: the background loop of DiffusionRemoteClient waits for traffic (a
# readable response or an enqueued request) instead of polling the request queue and the
# response socket with POLL_TIMEOUT each.
_CLIENT_WAKE_ENV = "TLLM_VISUAL_GEN_CLIENT_WAKE"
# TLLM_VISUAL_GEN_CLIENT_SEND_WAIT_MS=N: while the background loop waits for traffic,
# ``enqueue_requests`` returns when the loop has sent the requests to the workers, or after N ms.
_CLIENT_SEND_WAIT_ENV = "TLLM_VISUAL_GEN_CLIENT_SEND_WAIT_MS"
# A dedicated CPU group keeps request completion signals separate from model collectives.
# A healthy rank may wait through a long video decode on a peer, so use the
# same timeout as the executor's other distributed rendezvous.
REQUEST_FAILURE_TIMEOUT = 10.0

# Module-local seams keep lifecycle tests from monkeypatching process-wide
# module objects used by unrelated threads and tests.
_Event = threading.Event
_Thread = threading.Thread
_get_mp_context = mp.get_context
_register_atexit = atexit.register
_get_process_id = os.getpid
_start_coordinator_watchdog = start_coordinator_watchdog


@contextmanager
def _request_completion_rendezvous(
    executor: "DiffusionExecutor", ce_uses_before: int
) -> Iterator[None]:
    """Agree on CE request completion before rank 0 publishes an output handle."""
    world_size = getattr(executor, "world_size", 1)
    context = getattr(executor.pipeline, "_ulysses_ce_context", None)
    if (
        not isinstance(world_size, int)
        or world_size < 2
        or not getattr(context, "has_live_transport", False)
    ):
        yield
        return

    group = getattr(executor, "_request_status_group", None)
    if group is None:
        try:
            group = dist.new_group(backend="gloo", timeout=default_pg_timeout)
            executor._request_status_group = group
        except Exception as e:
            raise CeTransportUnrecoverableError(
                "Could not create the Ulysses CE request status group; restart the process group."
            ) from e

    def agree(failed: bool, *, fatal: bool = False) -> None:
        # A prepared auto plan can still take NCCL for this request. A peer
        # failure retires the group only if CE began or a rank is already fatal.
        ce_used = getattr(executor.pipeline, "ulysses_ce_use_count", 0) != ce_uses_before
        status = torch.tensor([int(failed), int(ce_used or fatal)], dtype=torch.int32)
        try:
            if failed:
                dist.set_timeout(timedelta(seconds=REQUEST_FAILURE_TIMEOUT), group)
            try:
                dist.all_reduce(status, group=group)
            finally:
                if failed:
                    dist.set_timeout(default_pg_timeout, group)
        except Exception as e:
            raise CeTransportUnrecoverableError(
                "Ulysses CE request completion agreement failed; restart the process group."
            ) from e
        failed_ranks, retire = status.tolist()
        if failed_ranks:
            if retire:
                raise CeTransportUnrecoverableError(
                    "Ulysses CE request failed on this or another rank; restart the process group."
                )
            if not failed:
                raise RuntimeError("Ulysses request failed on another rank")

    try:
        yield
    except Exception as exc:
        agree(failed=True, fatal=isinstance(exc, CeTransportUnrecoverableError))
        raise
    else:
        agree(failed=False)


# Default cap on the size of the iteration-stats snapshot buffer used by the
# /metrics endpoint.  Mirrors the LLM ``iter_stats_max_iterations`` default.
_DEFAULT_ITER_STATS_MAX = 1000


def _reap_worker_process(process: mp.Process) -> bool:
    worker_pid = process.pid
    if worker_pid is None:
        return False
    process.join(timeout=WORKER_TIMEOUT)
    if process.is_alive():
        logger.warning(f"DiffusionClient: Terminating worker {worker_pid} with SIGTERM")
        process.terminate()
        process.join(timeout=WORKER_TIMEOUT)
        if process.is_alive():
            logger.warning(f"DiffusionClient: Force killing worker {worker_pid} with SIGKILL")
            process.kill()
            process.join(timeout=WORKER_TIMEOUT)
    return True


class _WorkerProcessSpawner:
    """Spawn workers off the signal-handling thread and reap late starts."""

    def __init__(self, processes: List[mp.Process]):
        self._processes = processes
        self._spawn_cancelled = _Event()
        self._spawn_complete = _Event()
        self._thread_entered = _Event()
        self._reap_locks = {id(process): threading.Lock() for process in processes}
        self._reaped_process_ids: Set[int] = set()
        self._spawn_error: Optional[BaseException] = None
        self._thread = _Thread(
            target=self._run,
            name="visualgen-worker-process-spawner",
            daemon=True,
        )

    def start(self) -> None:
        try:
            self._thread.start()
        except BaseException as e:
            # A main-thread signal can interrupt Thread.start() after the OS
            # thread exists but before start() returns. Give that thread a
            # chance to publish its entry before declaring the batch inert.
            self._thread_entered.wait(timeout=THREAD_TIMEOUT)
            if not self._thread_entered.is_set():
                self._spawn_error = e
                self._spawn_complete.set()
            raise

    def cancel_spawn(self) -> None:
        self._spawn_cancelled.set()

    def wait_for_spawn(self, timeout: Optional[float] = None, *, raise_error: bool = True) -> bool:
        if not self._spawn_complete.wait(timeout=timeout):
            if raise_error:
                raise TimeoutError(
                    f"VisualGen worker process spawn did not complete within {timeout:.0f}s"
                )
            return False
        if raise_error and self._spawn_error is not None:
            raise self._spawn_error
        return True

    def reap_started_processes(self) -> None:
        for process in self._processes:
            process_id = id(process)
            with self._reap_locks[process_id]:
                if process_id in self._reaped_process_ids:
                    continue
                if _reap_worker_process(process):
                    self._reaped_process_ids.add(process_id)

    def _run(self) -> None:
        try:
            self._thread_entered.set()
            for process in self._processes:
                if self._spawn_cancelled.is_set():
                    break
                process.start()
        except BaseException as e:
            self._spawn_error = e
            logger.error(f"VisualGen worker process spawn failed: {e}")
        finally:
            self._thread_entered.set()
            self._spawn_complete.set()
            # Process.start() may publish its pid after shutdown's bounded
            # wait. Reap that late worker before this short-lived thread exits.
            if self._spawn_cancelled.is_set():
                self.reap_started_processes()


class _IterationStatsTracker:
    """Visual-gen analog of the LLM iteration-stats producer.

    Mirrors the LLM /metrics shape where it makes sense (``numActiveRequests``,
    ``numQueuedRequests``) so any downstream consumer that already parses the
    LLM /metrics shape can read VisualGen /metrics with minimal code changes.

    Snapshots are produced on lifecycle events (request enqueued, request sent
    to workers, response received) rather than on a fixed cadence, so a
    consumer always sees the transitions between idle / queued / active states
    even between rapid-fire calls to ``/metrics``.
    """

    def __init__(self, maxlen: int = _DEFAULT_ITER_STATS_MAX):
        self._iter = 0
        self._buffer: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        # Set of request ids that have been pushed onto the worker queue but
        # not yet completed (received their final response).  Tracking by id
        # (instead of just a counter) makes ``record_request_completed``
        # idempotent under duplicate completion events and keeps
        # ``currentRequestId`` valid when responses arrive out of order with
        # respect to dispatch order.
        self._active_request_ids: Set[int] = set()
        # Insertion order of active ids; we use the most-recently-added id as
        # the "current" request when the previous current request completes
        # while others remain in flight.  ``deque`` lets us pop from either
        # end in O(1) and preserve ordering across out-of-order completions.
        self._active_order: deque = deque()
        # Most-recently-sent in-flight request id; ``None`` when idle.
        self._current_request_id: Optional[int] = None
        # Cumulative diffusion-step count since the current request started.
        # Reset to 0 when a new request becomes the current one and frozen
        # once that request completes (becomes a stable post-mortem value
        # until the next request begins).
        self._current_steps_processed = 0
        # Per-request step index for the in-flight request; ``None`` when
        # idle or when no step-progress signal is available from the
        # underlying pipeline.
        self._current_request_step_idx: Optional[int] = None

    def _snapshot_locked(self, num_queued_requests: int) -> Dict:
        """Build a snapshot dict (caller must hold ``self._lock``)."""
        self._iter += 1
        return {
            "iter": self._iter,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "numQueuedRequests": int(num_queued_requests),
            "numActiveRequests": len(self._active_request_ids),
            "currentStepsProcessed": int(self._current_steps_processed),
            "currentRequestId": self._current_request_id,
            "currentRequestStepIdx": self._current_request_step_idx,
        }

    def record_enqueue(self, num_queued_requests: int) -> None:
        """Append a snapshot reflecting an enqueue event."""
        with self._lock:
            self._buffer.append(self._snapshot_locked(num_queued_requests))

    def record_request_started(self, request_id: int, num_queued_requests: int) -> None:
        """Append a snapshot reflecting a request being dispatched to workers."""
        with self._lock:
            if request_id not in self._active_request_ids:
                self._active_request_ids.add(request_id)
                self._active_order.append(request_id)
            # The most-recently-dispatched request becomes the "current" one
            # for step-progress reporting; reset step state to match.
            self._current_request_id = request_id
            self._current_steps_processed = 0
            self._current_request_step_idx = None
            self._buffer.append(self._snapshot_locked(num_queued_requests))

    def record_request_completed(self, request_id: int, num_queued_requests: int) -> None:
        """Append a snapshot reflecting a request completion.

        Idempotent: a duplicate completion event for the same ``request_id``
        is a no-op for the active count and current-request state, so the
        active count cannot underflow and an unrelated in-flight request's
        state is never disturbed.
        """
        with self._lock:
            if request_id in self._active_request_ids:
                self._active_request_ids.discard(request_id)
                # Lazy removal from the ordering deque -- we filter stale
                # entries when picking a fallback "current" id below.
                if self._current_request_id == request_id:
                    # Drop the completed id; preserve currentStepsProcessed
                    # as a post-mortem read for the next snapshot poller.
                    self._current_request_id = None
                    self._current_request_step_idx = None
                    # Fall back to the most-recently-dispatched still-active
                    # request, if any, so out-of-order completions don't
                    # spuriously park ``currentRequestId`` at None while
                    # other requests are still in flight.
                    while self._active_order:
                        candidate = self._active_order[-1]
                        if candidate in self._active_request_ids:
                            self._current_request_id = candidate
                            break
                        self._active_order.pop()
            self._buffer.append(self._snapshot_locked(num_queued_requests))

    def record_step(self, request_id: int, step_idx: int, num_queued_requests: int) -> None:
        """Append a snapshot for a per-step diffusion progress event.

        Currently no pipeline emits step callbacks, but the hook is kept for
        forward-compatibility so a future pipeline integration can populate
        ``currentRequestStepIdx`` and ``currentStepsProcessed`` accurately
        without re-shaping the buffer protocol.
        """
        with self._lock:
            if self._current_request_id == request_id:
                self._current_request_step_idx = int(step_idx)
                self._current_steps_processed = int(step_idx) + 1
            self._buffer.append(self._snapshot_locked(num_queued_requests))

    def drain(self) -> List[Dict]:
        """Return all buffered snapshots and clear the buffer."""
        with self._lock:
            stats = list(self._buffer)
            self._buffer.clear()
            return stats

    def current_snapshot(self, num_queued_requests: int) -> Dict:
        """Return a single snapshot of the *current* state (no buffering)."""
        with self._lock:
            return self._snapshot_locked(num_queued_requests)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def get_ip_address() -> str:
    """Get local IP address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


# VisualGenArgs fields that the startup line records. ``model``, ``revision`` and the
# LoRA adapter location stay out of it.
_LOGGED_ARGS_FIELDS = (
    "attention_config",
    "batching_config",
    "cache_config",
    "compilation_config",
    "cpu_offload_config",
    "cuda_graph_config",
    "enable_layerwise_nvtx_marker",
    "parallel_config",
    "pipeline_config",
    "quant_config",
    "torch_compile_config",
    "vae_config",
)


# What the startup line shows in place of a value that is not from a fixed set.
_LOG_HIDDEN = "<hidden>"


def _is_closed(annotation: Any) -> bool:
    """Whether every value of ``annotation`` comes from a fixed set: a ``Literal``, an ``Enum``,
    or a number or ``bool``, also inside ``Optional`` or ``Union``."""
    origin = get_origin(annotation)
    if origin is Literal:
        return True
    if origin is Annotated:
        return _is_closed(get_args(annotation)[0])
    if origin in (Union, types.UnionType):
        return all(_is_closed(arg) for arg in get_args(annotation) if arg is not type(None))
    return isinstance(annotation, type) and issubclass(annotation, (Enum, bool, int, float))


def _is_numeric(value: Any) -> bool:
    """Whether ``value`` holds only numbers, ``bool`` and ``None``, also in nested lists."""
    if isinstance(value, (list, tuple)):
        return all(_is_numeric(item) for item in value)
    return value is None or isinstance(value, (bool, int, float))


def _log_value(value: Any, annotation: Any) -> Any:
    """The startup line's JSON value of one setting.

    A typed model shows field by field. A number, ``bool``, ``None`` or a list of them shows as
    it is, and so does a value of a ``Literal`` or an ``Enum``. A dict or any other list shows
    as its number of entries, and any other value as ``_LOG_HIDDEN``: those can hold paths and
    other free-form text.
    """
    if isinstance(value, BaseModel):
        return {
            name: _log_value(getattr(value, name), info.annotation)
            for name, info in type(value).model_fields.items()
        }
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        if not _is_numeric(list(value)):
            return len(value)
        return [_log_value(item, None) for item in value]
    if isinstance(value, Enum) and isinstance(value.value, (str, int, float)):
        return value.value
    if isinstance(value, str) and _is_closed(annotation):
        return value
    if _is_numeric(value):
        return value
    return _LOG_HIDDEN


def visual_gen_args_log_record(args: VisualGenArgs) -> Dict[str, Any]:
    """The settings that the ``visual_gen_args`` startup line records.

    The record holds the fields in ``_LOGGED_ARGS_FIELDS``, each shown as ``_log_value`` gives
    it. Free-form text does not appear at any depth. A LoRA adapter shows as enabled, without
    its location.
    """
    fields = type(args).model_fields
    record = {
        name: _log_value(getattr(args, name), fields[name].annotation)
        for name in _LOGGED_ARGS_FIELDS
    }
    record["runtime_lora_enabled"] = args.runtime_lora_config is not None
    return record


def _output_media_record(output: PipelineOutput) -> Dict[str, Any]:
    """The size, frame count and frame rate of the media one request gets back.

    A pipeline can change what a request asked for (Wan I2V rounds the frame count and sets
    its own frame rate), so the denoise line reads them from the output.
    """
    video = output.video
    if isinstance(video, torch.Tensor) and video.dim() == 5:
        _, num_frames, height, width, _ = video.shape
        record = {"width": width, "height": height, "num_frames": num_frames}
        # Without a rate of its own, the output is saved at the requested one.
        if output.frame_rate is not None:
            record["fps"] = output.frame_rate
        return record
    image = output.image
    if isinstance(image, torch.Tensor) and image.dim() == 4:
        _, height, width, _ = image.shape
        return {"width": width, "height": height}
    return {}


def _detect_external_launch() -> Optional[Tuple[int, int, int, str, int]]:
    """Detect whether the process was launched by an external distributed launcher.

    Checks for torchrun (``RANK`` + ``WORLD_SIZE``) and then SLURM
    (``SLURM_PROCID`` + ``SLURM_NTASKS``).  Returns a
    ``(rank, local_rank, world_size, master_addr, master_port)`` tuple when a
    multi-process launcher is detected (world_size > 1), or ``None`` for
    single-process / single-node ``mp.Process`` mode.
    """
    # torchrun / torchelastic sets RANK and WORLD_SIZE
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            master_addr = os.environ.get("MASTER_ADDR")
            if master_addr is None:
                raise RuntimeError(
                    "MASTER_ADDR must be set for multi-node torchrun runs. "
                    "Add --master-addr=<node0-ip> to your torchrun command, or set "
                    "MASTER_ADDR in the environment before launching."
                )
            master_port = int(os.environ.get("MASTER_PORT", 29500))
            return rank, local_rank, world_size, master_addr, master_port

    # SLURM: srun --ntasks-per-node=GPUS_PER_NODE sets SLURM_PROCID / SLURM_NTASKS
    if "SLURM_PROCID" in os.environ and "SLURM_NTASKS" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        if world_size > 1:
            local_rank = int(os.environ.get("SLURM_LOCALID", rank))
            master_addr = os.environ.get("MASTER_ADDR")
            if master_addr is None:
                raise RuntimeError(
                    "MASTER_ADDR must be set for multi-node SLURM runs. "
                    "Add to your sbatch script:\n"
                    "  MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)"
                )
            master_port = int(os.environ.get("MASTER_PORT", 29500))
            return rank, local_rank, world_size, master_addr, master_port

    return None


def _cuda_memory_logging_enabled() -> bool:
    """Whether per-request CUDA peak-memory logging is enabled.

    This is a development-only knob exposed as an environment variable
    (rather than a public ``VisualGenArgs`` field) to keep the engine
    config surface clean, mirroring the nsys trace knob
    ``TLLM_PROFILE_VISUAL_GEN_START_STOP``.
    """
    return os.environ.get("TLLM_VISUAL_GEN_LOG_CUDA_MEMORY", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _client_wakes_on_traffic() -> bool:
    """Whether ``TLLM_VISUAL_GEN_CLIENT_WAKE`` makes the client loop wait for traffic.

    The streaming client always waits for traffic. A development knob, as
    ``TLLM_VISUAL_GEN_LOG_CUDA_MEMORY`` is.
    """
    return os.environ.get(_CLIENT_WAKE_ENV, "0").strip().lower() in ("1", "true", "yes")


def _client_send_wait_seconds() -> float:
    """Return the ``TLLM_VISUAL_GEN_CLIENT_SEND_WAIT_MS`` value in seconds, zero when it is unset.

    Raises:
        ValueError: The value is not a non-negative number.
    """
    raw = os.environ.get(_CLIENT_SEND_WAIT_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        wait_ms = float(raw)
    except ValueError:
        wait_ms = -1.0
    if not 0.0 <= wait_ms < float("inf"):
        raise ValueError(f"{_CLIENT_SEND_WAIT_ENV} must be a non-negative number, got {raw!r}")
    return wait_ms / 1000.0


@dataclass
class DiffusionRequest:
    """Request for diffusion inference.

    Generation parameters live in the optional ``params`` object
    (a :class:`~tensorrt_llm.visual_gen.params.VisualGenParams` instance).
    When ``params`` is ``None`` (the default), the executor creates a
    ``VisualGenParams()`` and fills it with pipeline-specific defaults
    before calling ``pipeline.run_inference()``.
    """

    request_id: int
    prompt: List[str]
    params: Optional["VisualGenParams"] = None
    prepared_inputs: Dict[str, Any] = field(default_factory=dict, repr=False)
    # Set only between the two ends of the coordinator -> rank0 hop; see
    # ``refs_to_shm``.
    ref_handles: Optional[List[Dict[str, Any]]] = field(default=None, repr=False)
    # Set only while the request is in flight on the rank0 -> N-rank hop; see
    # ``DiffusionExecutor._broadcast_request``.
    ref_sizes: Optional[List[int]] = field(default=None, repr=False)
    batch_info: Optional[BatchInfo] = None
    # The coordinator has already decided whether this worker call is a batch.
    _batching_finalized: bool = field(default=False, repr=False)

    def refs_to_shm(self) -> None:
        """Move reference payloads into shared memory, in place (producer side).

        Only the coordinator -> rank0 hop travels as handles: rank0 restores the
        bytes before broadcasting, because a shared-tensor handle is consumed
        exactly once and minting one for N ranks would free the block N-1 times.
        """
        if self.params is None:
            return
        self.ref_handles = handles = []
        for slot in ("image_reference", "video_reference", "audio_reference"):
            for index, ref in enumerate(getattr(self.params, slot, None) or []):
                # A read-only view: the one copy happens inside from_tensor(),
                # which is what moves the payload into shared memory.
                buffer = torch.frombuffer(ref.content, dtype=torch.uint8)
                handles.append(
                    {
                        "slot": slot,
                        "index": index,
                        "handle": SharedTensorContainer.from_tensor(buffer).dump_to_dict(),
                    }
                )
                ref.content = b""
        if not handles:
            self.ref_handles = None

    def refs_from_shm(self) -> None:
        """Restore reference payloads from shared memory, in place (consumer side).

        Each handle is taken independently so one that cannot be rebuilt does
        not strand the blocks behind it.
        """
        failures = []
        for entry in self.ref_handles or []:
            try:
                ref = getattr(self.params, entry["slot"])[entry["index"]]
                container = SharedTensorContainer.from_dict(entry["handle"])
                ref.content = container.get_local_view().numpy().tobytes()
            except Exception as exc:
                failures.append(f"{entry['slot']}[{entry['index']}]: {exc}")
        self.ref_handles = None
        if failures:
            raise RuntimeError(
                "failed to restore reference payloads from shared memory: " + "; ".join(failures)
            )


@dataclass
class DiffusionResponse:
    """Response with model-specific output.

    Attributes:
        request_id: Unique identifier for the request.
        output: Generated media as :class:`PipelineOutput` with the
            model-specific fields populated. Set to ``None`` on the error
            path; on the READY signal it carries a ``dict`` instead.
        error_msg: Error message if generation failed.
        error_type: Failure class when ``error_msg`` is set: ``"client"``
            (unusable request content → 400 / ``ValueError``), ``"capacity"``
            (valid request does not fit the deployment → 503 /
            ``MemoryError``), or ``None`` for unclassified runtime failures
            (500 / ``RuntimeError``).
        generation: Wall-clock time the executor measured around request
            preparation and the engine's inference call (host
            ``time.perf_counter()``), in seconds. Default ``0.0`` so the
            dataclass round-trips through pickling across worker/client; the
            error path leaves it at ``0.0``.
    """

    request_id: int
    output: Optional[PipelineOutput] = None
    error_msg: Optional[str] = None
    error_type: Optional[str] = None
    generation: float = 0.0


class DiffusionExecutor:
    """Execution engine for diffusion models running in worker processes."""

    # Rank 0: what each request of the current pipeline call got back, by request id, for its
    # denoise line. None outside a request.
    _output_media: Optional[Dict[int, Dict[str, Any]]] = None

    def __init__(
        self,
        request_queue_addr: str,
        response_queue_addr: str,
        device_id: int,
        visual_gen_args: "VisualGenArgs",
        req_hmac_key: Optional[bytes] = None,
        resp_hmac_key: Optional[bytes] = None,
        in_client_process: bool = False,
        report_addr: Optional[str] = None,
        report_hmac_key: Optional[bytes] = None,
        sender_failure_callback: Optional[Callable[[str], None]] = None,
    ):
        self.request_queue_addr = request_queue_addr
        self.response_queue_addr = response_queue_addr
        self.device_id = device_id
        self.visual_gen_args = visual_gen_args
        self.resp_hmac_key = resp_hmac_key
        self.in_client_process = in_client_process
        self._sender_failure_callback = sender_failure_callback
        self._sender_failure_event = threading.Event()

        self.pipeline = None  # initialized in _load_pipeline
        self.requests_ipc = None
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self._request_status_group = None
        self.response_queue = queue.Queue()
        self.sender_thread = None
        if self.world_size > 1:
            report_info = [(report_addr, report_hmac_key) if self.rank == 0 else (None, None)]
            dist.broadcast_object_list(report_info, src=0)
            report_addr, report_hmac_key = report_info[0]
        self.memory_monitor = WorkerMemoryMonitor(
            device_id,
            self.rank,
            self.world_size,
            report_addr=report_addr,
            report_hmac_key=report_hmac_key,
        )

        # Only rank 0 handles IPC
        if self.rank == 0:
            logger.info(f"Worker {device_id}: Connecting to request queue")
            self.requests_ipc = ZeroMqQueue(
                (request_queue_addr, req_hmac_key),
                is_server=False,
                socket_type=zmq.PULL,
                use_hmac_encryption=True,
            )
            self.sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
            self.sender_thread.start()

        self._load_pipeline()

    def _sender_loop(self):
        """Background thread for sending responses."""
        logger.info(f"Worker {self.device_id}: Connecting to response queue")
        responses_ipc = None
        try:
            responses_ipc = ZeroMqQueue(
                (self.response_queue_addr, self.resp_hmac_key),
                is_server=False,
                socket_type=zmq.PUSH,
                use_hmac_encryption=True,
            )
            while True:
                resp = self.response_queue.get()
                if resp is None:
                    break
                responses_ipc.put(resp)
        except Exception as e:
            if self._sender_failure_callback is None:
                # A separate worker process, or an external worker with CE
                # handoffs, must stop the whole rank after a lost response.
                _exit_failed_worker(e)
            else:
                # The external rank-zero worker shares the application process.
                # Wake its receive loop and report the failure to the coordinator.
                failure = f"DiffusionClient: response sender failed: {e}"
                logger.error(failure)
                traceback.print_exc()
                try:
                    self._sender_failure_callback(failure)
                finally:
                    self._sender_failure_event.set()
        finally:
            if responses_ipc is not None:
                if responses_ipc.socket:
                    responses_ipc.socket.setsockopt(zmq.LINGER, 0)
                responses_ipc.close()

    def _load_pipeline(self):
        """
        Load pipeline using proper flow:
        VisualGenArgs → PipelineLoader → DiffusionModelConfig → AutoPipeline → BasePipeline
        """
        logger.info(f"Worker {self.device_id}: Loading pipeline")

        try:
            with self.memory_monitor.startup():
                args = self.visual_gen_args
                loader = PipelineLoader(args, device=f"cuda:{self.device_id}")
                self.pipeline = loader.load(
                    skip_warmup=args.compilation_config.skip_warmup,
                )
                self.memory_monitor.claim_weights(self.pipeline)

        except Exception as e:
            logger.error(f"Worker {self.device_id}: Failed to load pipeline: {e}")
            raise

        try:
            self.memory_monitor.arm()
            logger.info(f"Worker {self.device_id}: Pipeline ready")
            if self.rank == 0:
                # The record describes the load; failing to write it must not fail the load.
                try:
                    self._log_engine()
                except Exception as e:
                    logger.warning(f"Worker {self.device_id}: visual_gen_engine not written: {e!r}")

            # Sync all workers
            dist.barrier()

            # Send READY signal with pipeline metadata for the client.
            if self.rank == 0:
                logger.info(f"Worker {self.device_id}: Sending READY")
                self.response_queue.put(
                    DiffusionResponse(request_id=-1, output=self._ready_payload())
                )
        except BaseException:
            self.memory_monitor.release()
            raise

    def _ready_payload(self) -> Dict[str, Any]:
        """What the READY signal tells the client about the loaded pipeline."""
        return {
            "status": "READY",
            "default_generation_params": self.pipeline.default_generation_params,
            "extra_param_specs": self.pipeline.extra_param_specs,
            "supports_image_edit": self.pipeline.supports_image_edit,
            "supports_dynamic_batching": self.pipeline.supports_dynamic_batching,
            "ref_slot_specs": self.pipeline.ref_slot_specs,
        }

    def _broadcast_request(self, req: Optional[DiffusionRequest]) -> Optional[DiffusionRequest]:
        """Send one request from rank0 to every rank.

        Reference payloads ride as raw uint8 tensors alongside the request
        rather than inside it, because ``broadcast_object_list`` pickles the
        object into a tensor first and that copy dominates the collective.
        """
        payloads = []
        if self.rank == 0 and req is not None:
            # Take the payloads out before the object is pickled, and leave their
            # sizes behind so the peers can size their receive buffers.
            for slot in ("image_reference", "video_reference", "audio_reference"):
                for ref in getattr(req.params, slot, None) or []:
                    payloads.append(ref.content)
                    ref.content = b""
            req.ref_sizes = [len(p) for p in payloads]

        obj_list = [req]
        dist.broadcast_object_list(obj_list, src=0)
        req = obj_list[0]
        if req is None:
            return None

        if self.rank == 0:
            # Read-only views: the src rank only reads its buffer.
            buffers = [torch.frombuffer(p, dtype=torch.uint8) for p in payloads]
        else:
            buffers = [torch.empty(n, dtype=torch.uint8) for n in req.ref_sizes or []]
        for buffer in buffers:
            dist.broadcast(buffer, src=0)

        if self.rank != 0:
            payloads = [b.numpy().tobytes() for b in buffers]

        refs = [
            ref
            for slot in ("image_reference", "video_reference", "audio_reference")
            for ref in getattr(req.params, slot, None) or []
        ]
        if len(refs) != len(payloads):
            # zip() would silently leave the tail of either side behind, and
            # clearing ref_sizes below would erase the evidence.
            raise ValueError(f"expected {len(refs)} reference payloads, got {len(payloads)}.")
        for ref, payload in zip(refs, payloads):
            ref.content = payload
        req.ref_sizes = None
        return req

    def serve_forever(self):
        """Main execution loop."""
        config = self.visual_gen_args.batching_config
        scheduler = DynamicBatchScheduler(
            max_batch_size=config.max_batch_size,
            max_queue_delay_ms=config.max_queue_delay_ms,
        )
        batching_enabled = (
            self.pipeline.supports_dynamic_batching and self.visual_gen_args.cache_config is None
        )
        if config.max_batch_size > 1 and not batching_enabled:
            logger.warning(
                "Dynamic batching is inactive: the pipeline must support request batching "
                "and cache_config must be unset. Requests will run independently."
            )
        while True:
            req = None
            if self.rank == 0:
                req = scheduler.next_request(
                    self._receive_request,
                    self._poll_requests,
                    enabled=batching_enabled,
                )
                if req is not None:
                    req.refs_from_shm()
                if self._sender_failure_event.is_set():
                    req = None
                logger.info(f"Worker {self.device_id}: Request available")

            # Skipped at world_size 1: with no peer, the object broadcast would
            # still serialize the whole request to a tensor before finding out.
            if self.world_size > 1:
                req = self._broadcast_request(req)

            if req is None:
                logger.info(f"Worker {self.device_id}: Shutdown signal received")
                if self.rank == 0 and self.sender_thread:
                    self.response_queue.put(None)
                    self.sender_thread.join()
                break

            logger.info(f"Worker {self.device_id}: Processing request {req.request_id}")
            if req.batch_info is not None:
                logger.info(
                    f"Dynamic batch: requests={req.batch_info.request_ids}, "
                    f"images={sum(req.batch_info.sample_counts)}"
                )
            self._run_request(req)

    def _run_request(self, req: DiffusionRequest) -> None:
        """Run one pipeline call, then log what it did for each of its requests."""
        self.pipeline.denoise_progress = []
        self._output_media = {}
        try:
            self.process_request(req)
        finally:
            try:
                if self.rank == 0:
                    self._log_denoise(req)
            except Exception as e:
                # The record describes the request; failing to write it must not stop the loop.
                logger.warning(f"Worker {self.device_id}: visual_gen_denoise not written: {e!r}")
            finally:
                self.pipeline.denoise_progress = None
                self._output_media = None

    def _log_engine(self) -> None:
        """One ``visual_gen_engine`` line: the settings the loaded pipeline runs with.

        ``dit_dtypes`` are the dtypes of the transformers' floating-point parameters as loaded.
        For a quantized or cast checkpoint, they can differ from the dtype the config requests.
        ``quant_algo``, ``quant_algos`` and the attention fields come from the loaded pipeline's
        configs. These include the values that a checkpoint or pipeline sets at load when the
        server config leaves them unset.
        """
        args = self.visual_gen_args
        pipeline = self.pipeline
        pipeline_config = pipeline.pipeline_config
        attention = pipeline_config.attention
        components = list(getattr(pipeline, "transformer_components", None) or ())
        quant_algos = {}
        for name in components:
            model_config = pipeline_config.model_configs.get(name)
            quant = (model_config or pipeline_config).quant_config
            quant_algos[name] = _log_value(quant.quant_algo, None)
        dtypes = set()
        for name in components:
            module = getattr(pipeline, name, None)
            if isinstance(module, torch.nn.Module):
                dtypes.update(
                    str(p.dtype).removeprefix("torch.")
                    for p in module.parameters()
                    if p.is_floating_point()
                )
        engine = {
            "pipeline": type(pipeline).__name__,
            "world_size": self.world_size,
            "ulysses_size": args.parallel_config.ulysses_size,
            "tp_size": args.parallel_config.tp_size,
            "cfg_size": args.parallel_config.cfg_size,
            "dit_dtypes": sorted(dtypes),
            "attention_backend": attention.backend,
            "quant_algo": _log_value(pipeline_config.quant_config.quant_algo, None),
            "quant_algos": quant_algos,
            "quant_attention": attention.quant_attention_config is not None,
            "sparse_attention": attention.sparse_attention_config is not None,
            "step_cache": args.cache_config is not None,
            "lora": args.runtime_lora_config is not None,
            "cpu_offload": bool(args.cpu_offload_config.enable),
            "torch_compile": bool(args.torch_compile_config.enable),
            "cuda_graphs": bool(args.cuda_graph_config.enable),
        }
        logger.info(work_log.format_work_record(work_log.ENGINE_TAG, engine))

    def _log_denoise(self, req: DiffusionRequest) -> None:
        """Write one ``visual_gen_denoise`` line for each request of the pipeline call.

        Each line gives the request's parameters and completed denoise steps. Its
        ``request_id`` is the id that the server logged for the job.
        Size, frame count and frame rate come from the request's output when it has one
        (``from_output``), so they match the media that the client receives.
        Otherwise, as after a failure, they are the request's values after defaults.
        """
        params = req.params
        loops = self.pipeline.denoise_progress or []
        requested = {
            "width": params.width,
            "height": params.height,
            "num_frames": params.num_frames,
            "fps": params.frame_rate,
        }
        steps = {
            "num_inference_steps": params.num_inference_steps,
            "completed": sum(completed for completed, _ in loops),
            # Unknown (null) when a loop over steps without a length stopped early.
            "total": None if any(t is None for _, t in loops) else sum(t for _, t in loops),
            "loops": len(loops),
        }
        output_media = self._output_media or {}
        # A merged batch runs the first request's params, but each request keeps its own seed.
        if req.batch_info:
            seeds = zip(req.batch_info.request_ids, req.batch_info.seeds, strict=True)
        else:
            seeds = ((req.request_id, params.seed),)
        for request_id, seed in seeds:
            media = output_media.get(request_id, {})
            record = {
                "request_id": request_id,
                "seed": seed,
                **requested,
                **media,
                "from_output": bool(media),
                **steps,
            }
            logger.info(work_log.format_work_record(work_log.DENOISE_TAG, record))

    def _receive_request(self) -> Optional[DiffusionRequest]:
        if self._sender_failure_callback is None:
            return self.requests_ipc.get()
        while not self._sender_failure_event.is_set():
            try:
                return self.requests_ipc.get(timeout=POLL_TIMEOUT)
            except queue.Empty:
                pass
        return None

    def _poll_requests(self, timeout: float) -> bool:
        if self._sender_failure_callback is None:
            return self.requests_ipc.poll(timeout)
        # Keep batch collection interruptible if its configured delay is long.
        deadline = time.monotonic() + timeout
        while not self._sender_failure_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self.requests_ipc.poll(0)
            if self.requests_ipc.poll(min(remaining, POLL_TIMEOUT)):
                return True
        return False

    def _merge_defaults(self, req: DiffusionRequest):
        """Fill ``None`` fields in *req.params* with pipeline-specific defaults.

        Merges both universal defaults (from ``default_generation_params``)
        and extra_param defaults (from ``extra_param_specs``). ``req.params``
        is expected to be a concrete :class:`VisualGenParams`; defaults are
        materialized at the :class:`VisualGen.generate_async` enqueue site.
        """
        params = req.params
        # Universal field defaults
        for field_name, default_value in self.pipeline.default_generation_params.items():
            if hasattr(params, field_name) and getattr(params, field_name) is None:
                if (
                    params.image_reference
                    and getattr(self.pipeline, "derive_output_size_from_reference", False) is True
                    and field_name in ("height", "width")
                ):
                    continue
                setattr(params, field_name, default_value)
                # Marks it as a pipeline default rather than caller intent, so
                # request-dependent defaults stay re-resolvable; assigning the
                # field re-marks it.
                # Assumes model_fields_set is the live __pydantic_fields_set__, not a
                # copy; TestDefaultMarksThroughRealPath fails loudly if that changes.
                params.model_fields_set.discard(field_name)

        # Extra param defaults — fill all declared keys so infer() can use direct access
        specs = self.pipeline.extra_param_specs
        if specs:
            if params.extra_params is None:
                params.extra_params = {}
            for key, spec in specs.items():
                if key not in params.extra_params:
                    params.extra_params[key] = spec.default

    def process_request(self, req: DiffusionRequest):
        """Run one pipeline call and respond to every original request."""
        request_ids = req.batch_info.request_ids if req.batch_info else (req.request_id,)
        pending_request_ids = deque(request_ids)
        ce_uses_before = getattr(self.pipeline, "ulysses_ce_use_count", 0)
        log_cuda_memory = _cuda_memory_logging_enabled()
        outputs: List[PipelineOutput] = []
        response_media: Dict[int, Dict[str, Any]] = {}
        published_response_count = 0
        if log_cuda_memory:
            self._reset_cuda_peak_memory_stats()
        try:
            responses: List[DiffusionResponse] = []
            with _request_completion_rendezvous(self, ce_uses_before):
                self._merge_defaults(req)
                # Include request preparation in executor-side generation latency.
                # Model-specific preparation runs before the warmup lookup so it
                # can resolve shape-dependent request fields such as output size.
                generation_start = time.perf_counter()
                self.pipeline.prepare_request(req)
                cache_key = self.pipeline.request_warmup_cache_key(req)
                cache_key_is_resolved = all(value is not None for value in cache_key)
                if (
                    cache_key_is_resolved
                    and self.pipeline._warmed_up_shapes
                    and cache_key not in self.pipeline._warmed_up_shapes
                ):
                    if self.pipeline._uses_blockwise_cuda_graphs():
                        # Block graphs are captured only during warmup.
                        slower = (
                            "It runs without CUDA graphs, and its first request is also slower "
                            "due to torch.compile recompilation."
                        )
                    else:
                        slower = (
                            "First request with this shape will be slower due to "
                            "torch.compile recompilation or CUDA graph capture."
                        )
                    logger.warning(
                        f"Requested shape {cache_key} was not warmed up. {slower} "
                        f"Warmed-up shapes: {self.pipeline._warmed_up_shapes}"
                    )
                output = self.pipeline.run_inference(req)
                if log_cuda_memory:
                    self._log_cuda_peak_memory(req.request_id)
                generation = time.perf_counter() - generation_start  # seconds

                if self.rank == 0:
                    outputs = (
                        split_batch_output(output, req.batch_info) if req.batch_info else [output]
                    )
                    # CUDA IPC handles are invalid within the producing process, so
                    # a same-process client takes the media via in-process handoff.
                    # Build the entire batch before publishing any handle. If a later
                    # handoff fails after CE ran, this worker must exit; an earlier
                    # published CUDA IPC handle would then lose its producer.
                    for request_id, request_output in zip(request_ids, outputs, strict=True):
                        # Record media shape before the handoff replaces tensors with handles.
                        media = (
                            _output_media_record(request_output)
                            if self._output_media is not None
                            else {}
                        )
                        try:
                            request_output.to_handle(local=self.in_client_process)
                        except Exception as e:
                            request_output.release_handles()
                            if getattr(self.pipeline, "ulysses_ce_use_count", 0) != ce_uses_before:
                                raise
                            logger.error(f"Worker {self.device_id}: Output handoff failed: {e}")
                            response = DiffusionResponse(
                                request_id=request_id,
                                error_msg=str(e),
                                error_type=self.pipeline.classify_request_failure(e),
                            )
                        else:
                            response_media[request_id] = media
                            response = DiffusionResponse(
                                request_id=request_id,
                                output=request_output,
                                generation=generation,
                            )
                        responses.append(response)
            if self.rank == 0:
                for response in responses:
                    self.response_queue.put(response)
                    published_response_count += 1
                    pending_request_ids.popleft()
                    if response.output is not None and self._output_media is not None:
                        self._output_media[response.request_id] = response_media[
                            response.request_id
                        ]
        except Exception as e:
            if self.rank == 0:
                for request_output in outputs[published_response_count:]:
                    try:
                        request_output.release_handles()
                    except Exception as cleanup_error:
                        logger.warning(
                            f"Worker {self.device_id}: Output cleanup failed: {cleanup_error}"
                        )
            original_error = e
            if (
                not isinstance(e, CeTransportUnrecoverableError)
                and getattr(self.pipeline, "ulysses_ce_use_count", 0) != ce_uses_before
            ):
                e = CeTransportUnrecoverableError(
                    f"Request failed after Ulysses CE began: {e}; restart the process group."
                )
            if log_cuda_memory:
                self._log_cuda_peak_memory(req.request_id)
            logger.error(f"Worker {self.device_id}: Error: {e}")
            logger.error(traceback.format_exc())
            if self.rank == 0:
                for request_id in pending_request_ids:
                    self.response_queue.put(
                        DiffusionResponse(
                            request_id=request_id,
                            error_msg=str(e),
                            error_type=self.pipeline.classify_request_failure(e),
                        )
                    )
            if isinstance(e, CeTransportUnrecoverableError):
                # A live rank cannot safely reuse this group. Exiting the worker
                # makes the coordinator retire its peers before another request.
                if e is not original_error:
                    raise e from original_error
                raise
            # After the error response is queued: the report takes a while.
            self.memory_monitor.report_error(e)

    def _reset_cuda_peak_memory_stats(self) -> None:
        """Reset CUDA peak memory stats for this worker if CUDA is available."""
        if not torch.cuda.is_available():
            return

        try:
            torch.cuda.reset_peak_memory_stats(self.device_id)
        except RuntimeError as e:
            logger.warning(
                f"Worker {self.device_id} rank {self.rank}: "
                f"Unable to reset CUDA peak memory stats: {e}"
            )

    def _log_cuda_peak_memory(self, request_id: int) -> None:
        """Log peak CUDA memory observed for one request."""
        if not torch.cuda.is_available():
            return

        try:
            peak_allocated = torch.cuda.max_memory_allocated(self.device_id)
            logger.info(
                f"Worker {self.device_id} rank {self.rank}: "
                f"Request {request_id} peak CUDA memory: {peak_allocated / 2**30:.2f} GiB"
            )
        except RuntimeError as e:
            logger.warning(
                f"Worker {self.device_id} rank {self.rank}: "
                f"Unable to log CUDA peak memory for request {request_id}: {e}"
            )


def _exit_failed_worker(error: Exception) -> None:
    """Terminate when a worker cannot safely complete an in-flight request."""
    logger.error(f"Worker failed: {error}")
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)


def run_diffusion_worker(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    request_queue_addr: Optional[str],
    response_queue_addr: Optional[str],
    visual_gen_args: "VisualGenArgs",
    log_level: str = "info",
    req_hmac_key: Optional[bytes] = None,
    resp_hmac_key: Optional[bytes] = None,
    local_rank: Optional[int] = None,
    in_client_process: bool = False,
    parent_pid: Optional[int] = None,
    use_client_store: bool = False,
    report_addr: Optional[str] = None,
    report_hmac_key: Optional[bytes] = None,
    executor_factory: Optional[Callable[..., DiffusionExecutor]] = None,
    sender_failure_callback: Optional[Callable[[str], None]] = None,
):
    """Entry point for worker process.

    ``in_client_process``: True only when this worker runs inside the client
    process. Declared by the launch site — never derive it from the
    environment here, the env writes below make every worker look external.

    ``use_client_store``: Connect to a coordinator-owned TCPStore at
    ``master_addr:master_port`` that stays alive until this worker exits.

    ``report_addr`` / ``report_hmac_key``: Coordinator ZMQ ROUTER endpoint and
    32-byte HMAC key for on-demand GPU memory reports. Rank 0 receives them from
    ``DiffusionRemoteClient`` and broadcasts them to non-zero ranks when
    ``world_size > 1``.

    ``executor_factory``: Builds the executor this worker runs; called with
    ``DiffusionExecutor``'s arguments. ``None`` builds a ``DiffusionExecutor``.

    ``sender_failure_callback``: External rank zero can report a non-CE
    response-channel failure to its in-process coordinator.
    """
    # This native watchdog starts before CUDA, distributed, or model
    # initialization and does not depend on the Python GIL. It follows the
    # coordinator process with a pidfd where available and otherwise polls the
    # parent relationship, regardless of which coordinator thread spawned this
    # worker.
    if parent_pid is not None:
        try:
            watchdog_warning = _start_coordinator_watchdog(parent_pid)
            if watchdog_warning is not None:
                logger.warning(f"VisualGen worker coordinator watchdog: {watchdog_warning}")
        except Exception as e:
            logger.error(f"VisualGen worker could not supervise its coordinator: {e}")
            raise

    try:
        # Set log level before any other work so loading logs are visible
        logger.set_level(log_level)

        # Setup distributed env — use PyTorch distributed, not MPI
        os.environ["TLLM_DISABLE_MPI"] = "1"
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        # Determine local_rank: explicit arg > LOCAL_RANK env > global rank.
        # In multi-node runs (torchrun / srun --ntasks-per-node) SLURM/torchelastic
        # sets LOCAL_RANK; in single-node mp.Process mode it equals the global rank.
        _local_rank = (
            local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", rank))
        )
        os.environ["LOCAL_RANK"] = str(_local_rank)

        # Use local_rank for device assignment so that each node's ranks map to
        # GPUs 0..gpus_per_node-1 rather than wrapping the global rank.
        device_id = _local_rank % torch.cuda.device_count() if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            torch.cuda.set_device(device_id)
            check_cuda_architecture_supported(device_id)
            try:
                configure_cpu_affinity(device_id)
            except Exception as e:
                logger.warning(
                    f"[rank {rank}] NUMA-aware CPU affinity setup failed: {e}. "
                    f"The worker will run without NUMA pinning, which may impact "
                    f"performance."
                )

        store = (
            dist.TCPStore(master_addr, master_port, is_master=False, timeout=default_pg_timeout)
            if use_client_store
            else None
        )
        init_torch_distributed(
            backend="cuda:nccl,cpu:gloo" if torch.cuda.is_available() else "gloo",
            store=store,
            init_method=None if store is not None else "env://",
            world_size=world_size,
            rank=rank,
            device_id=torch.device(f"cuda:{device_id}") if torch.cuda.is_available() else None,
        )

        if executor_factory is None:
            executor_factory = DiffusionExecutor
        executor_kwargs = dict(
            request_queue_addr=request_queue_addr,
            response_queue_addr=response_queue_addr,
            device_id=device_id,
            visual_gen_args=visual_gen_args,
            req_hmac_key=req_hmac_key,
            resp_hmac_key=resp_hmac_key,
            in_client_process=in_client_process,
            report_addr=report_addr,
            report_hmac_key=report_hmac_key,
        )
        if sender_failure_callback is not None:
            executor_kwargs["sender_failure_callback"] = sender_failure_callback
        executor = executor_factory(**executor_kwargs)
        exit_process = False
        try:
            executor.serve_forever()
        except Exception as e:
            if (
                isinstance(e, CeTransportUnrecoverableError)
                and in_client_process
                and world_size > 1
            ):
                # This worker is a thread in external rank 0. Fail the process
                # before monitor cleanup can mask or delay a fatal CE error.
                exit_process = True
                _exit_failed_worker(e)
            raise
        finally:
            if not exit_process:
                executor.memory_monitor.release()
        if executor.pipeline is not None:
            executor.pipeline.cleanup()
        dist.destroy_process_group()

    except Exception as e:
        if isinstance(e, CeTransportUnrecoverableError) and in_client_process and world_size > 1:
            _exit_failed_worker(e)
        logger.error(f"Worker failed: {e}")
        traceback.print_exc()
        raise


class DiffusionRemoteClient:
    """Client proxy for remote DiffusionExecutor in worker processes.

    Internal coordinator-side counterpart to :class:`DiffusionExecutor`. Not
    part of the public ``tensorrt_llm.visual_gen`` API; the user-facing
    entry point is :class:`tensorrt_llm.visual_gen.VisualGen`, which resolves
    every request's seed before reaching :meth:`enqueue_requests`.

    Supports two launch modes:

    **Single-node (default)**
        ``VisualGen`` is called from an ordinary Python script.
        ``DiffusionRemoteClient`` spawns all worker processes locally via
        ``mp.Process`` with ``master_addr=127.0.0.1``. Each worker starts a
        native coordinator watchdog before model initialization and exits if
        this coordinator process dies. The watchdog uses a pidfd where
        available and falls back to low-frequency parent-PID polling. The
        coordinator also monitors worker liveness and terminates the remaining
        local ranks after one exits.

    **Multi-node (external launcher)**
        The script is launched by ``torchrun`` or ``srun --ntasks-per-node=GPUS``.
        Each rank runs the same script; ``RANK`` / ``WORLD_SIZE`` / ``MASTER_ADDR``
        / ``MASTER_PORT`` are already set in the environment.

        - Rank 0: becomes the request coordinator.  It creates the ZMQ server
          sockets and starts its own worker in a background thread, then returns
          to the caller so the user script can call ``generate()``.
        - Rank > 0: handled by ``VisualGen.__init__`` before this class is
          instantiated — they call ``run_diffusion_worker`` directly and exit
          via ``sys.exit(0)``.  These ranks never reach ``DiffusionRemoteClient``.

        The external launcher owns sibling-rank cleanup. ``torchrun`` monitors
        and terminates its worker group. ``srun`` deployments must enable
        ``KillOnBadExit`` or ``--kill-on-bad-exit`` to provide that guarantee.
    """

    # None until ``_init_ipc`` sets up the wait for traffic. Then the event is set when a
    # response may be readable or a request was enqueued, and the loop waits on it between passes.
    _traffic: Optional[asyncio.Event] = None

    # Set by ``__init__``. The longest time ``enqueue_requests`` waits for the background
    # loop to send the requests; zero means no wait.
    _send_wait_s: float = 0.0

    def _waits_for_traffic(self) -> bool:
        """Whether the background loop waits for traffic instead of polling with ``POLL_TIMEOUT``."""
        return _client_wakes_on_traffic()

    def _send_wait_seconds(self) -> float:
        """The longest time ``enqueue_requests`` waits for the background loop to send a request.

        The wait applies only when the loop waits for traffic. A polling loop can
        send a request up to ``POLL_TIMEOUT`` late.
        """
        return _client_send_wait_seconds() if self._waits_for_traffic() else 0.0

    def __init__(
        self,
        args: VisualGenArgs,
    ):
        self.args = args
        self.n_workers = args.parallel_config.n_workers
        self._rendezvous_store: dist.TCPStore | None = None
        # Read before the workers start, so that a bad value stops the engine at once.
        self._send_wait_s = self._send_wait_seconds()

        # --- Detect external launcher (torchrun / srun) ---
        ext = _detect_external_launch()
        # External rank 0 shares its process with the coordinator, so it does
        # not pass CUDA IPC handles across a worker lifetime boundary.
        self._ce_single_flight = (
            ext is None and getattr(args.parallel_config, "ulysses_head_plan", None) is not None
        )
        # One worker request can publish several original request responses.
        self._ce_pending_response_ids: Set[int] = set()
        self._ce_batch_collector = (
            NonBlockingBatchCollector(
                args.batching_config.max_batch_size,
                args.batching_config.max_queue_delay_ms,
            )
            if self._ce_single_flight
            and args.batching_config.max_batch_size > 1
            and args.cache_config is None
            else None
        )

        try:
            # Generate shared HMAC keys for IPC authentication and bind the
            # on-demand report gatherer before drawing inference ports so
            # find_free_port() cannot return the gatherer's bound port.
            # Single-node workers all live on loopback; multi-node external
            # launchers connect from sibling nodes over the cluster network.
            self.req_hmac_key = os.urandom(32)
            self.resp_hmac_key = os.urandom(32)
            self.report_hmac_key = os.urandom(32)
            report_bind = "tcp://127.0.0.1:*" if ext is None else "tcp://0.0.0.0:*"
            self._memory_report_gatherer: Optional[MemoryReportGatherer] = MemoryReportGatherer(
                report_bind, self.report_hmac_key, self.n_workers
            )

            if ext is None:
                # Single-node: coordinator spawns all workers locally
                # Setup distributed env
                self.master_addr = "127.0.0.1"
                # Bind before drawing ZMQ ports so they cannot reuse the rendezvous port.
                self._rendezvous_store = dist.TCPStore(
                    self.master_addr,
                    0,
                    is_master=True,
                    wait_for_workers=False,
                    timeout=default_pg_timeout,
                )
                self.master_port = self._rendezvous_store.port

                # Setup IPC addresses
                self.host_ip = get_ip_address()
                req_port, resp_port = find_free_port(), find_free_port()

                self.request_queue_addr = f"tcp://0.0.0.0:{req_port}"
                self.response_queue_addr = f"tcp://0.0.0.0:{resp_port}"
                self.req_addr_connect = f"tcp://{self.host_ip}:{req_port}"
                self.resp_addr_connect = f"tcp://{self.host_ip}:{resp_port}"

            else:
                # rank == 0 guaranteed — ranks 1..N-1 exited in VisualGen.__init__
                _, _, _, master_addr, master_port = ext
                req_port = find_free_port()
                resp_port = find_free_port()
                self.master_addr = master_addr
                self.master_port = master_port
                self.request_queue_addr = f"tcp://0.0.0.0:{req_port}"
                self.response_queue_addr = f"tcp://0.0.0.0:{resp_port}"
                self.req_addr_connect = f"tcp://{master_addr}:{req_port}"
                self.resp_addr_connect = f"tcp://{master_addr}:{resp_port}"

            report_host = "127.0.0.1" if ext is None else self.master_addr
            self.report_addr_connect = f"tcp://{report_host}:{self._memory_report_gatherer.port}"

            # IPC setup
            self.requests_ipc = None
            self.responses_ipc = None
            self.pending_requests = queue.Queue()
            self.completed_responses: Dict[int, DiffusionResponse] = {}
            # Request ids the caller has given up on (e.g., aresult timed out).
            # _store_response drops late-arriving responses for these ids so a
            # full PipelineOutput tensor does not pin in completed_responses for
            # the process lifetime.
            self._abandoned_request_ids: Set[int] = set()
            self._active_response_waiters: Dict[int, Set[asyncio.Task]] = {}
            self._waiter_exit_callbacks: Dict[int, List[Callable[[], None]]] = {}
            self._deferred_exit_callbacks: List[Callable[[], None]] = []
            # Iteration-stats tracker — populated on lifecycle events (enqueue,
            # request started, response received) and drained by
            # ``get_iteration_stats`` for the /metrics HTTP endpoint.  Mirrors
            # the LLM iteration-stats producer but with a visual-gen-shaped
            # payload.
            self._iter_stats = _IterationStatsTracker()

            # We'll create asyncio primitives in the background thread's event loop
            self._event_loop = None
            self.response_event = None
            self.lock = None
            self.shutdown_event = _Event()
            self.event_loop_ready = _Event()
            self._shutdown_lock = threading.Lock()
            self._shutdown_started = False
            self._shutdown_complete = _Event()
            self._shutdown_error: Optional[BaseException] = None
            self._shutdown_thread: Optional[threading.Thread] = None
            self.worker_processes: List[mp.Process] = []
            self._worker_spawner: Optional[_WorkerProcessSpawner] = None
            self._ext_worker_thread: Optional[threading.Thread] = None
            self._monitor_worker_liveness = False
            self._worker_failure: Optional[str] = None
            self._sender_failure_reason: Optional[str] = None
            self._request_to_send: Optional[DiffusionRequest] = None

            self.background_thread = _Thread(target=self._serve_forever_thread, daemon=True)

            # Pipeline metadata — populated by _wait_ready from the READY signal.
            self.default_generation_params: Dict = {}
            self.extra_param_specs: Dict = {}
            self.supports_image_edit: bool = False
            self.supports_dynamic_batching: bool = False
            self.ref_slot_specs: Dict = {}

            # --- Launch workers ---
            # multiprocessing installs its own timeout-less child joins at import
            # time. atexit is LIFO, so this callback must be registered afterward
            # and before startup can block or fail.
            _register_atexit(DiffusionRemoteClient._atexit_shutdown, weakref.ref(self))
        except BaseException:
            self._close_memory_report_gatherer()
            self._rendezvous_store = None
            raise

        try:
            self.background_thread.start()
            self.event_loop_ready.wait()

            if ext is None:
                logger.info(f"DiffusionClient: Launching {self.n_workers} workers")
                ctx = _get_mp_context("spawn")
                parent_pid = _get_process_id()
                for rank in range(self.n_workers):
                    p = ctx.Process(
                        target=run_diffusion_worker,
                        kwargs={
                            "rank": rank,
                            "world_size": self.n_workers,
                            "master_addr": self.master_addr,
                            "master_port": self.master_port,
                            "request_queue_addr": self.req_addr_connect,
                            "response_queue_addr": self.resp_addr_connect,
                            "visual_gen_args": self.args,
                            "req_hmac_key": self.req_hmac_key,
                            "resp_hmac_key": self.resp_hmac_key,
                            "report_addr": self.report_addr_connect,
                            "report_hmac_key": self.report_hmac_key,
                            "log_level": logger.level,
                            "local_rank": rank,
                            "parent_pid": parent_pid,
                            "use_client_store": True,
                            "executor_factory": self._executor_factory(),
                        },
                    )
                    self.worker_processes.append(p)

                # Process.start() can block during spawn bootstrap. Run the
                # finite spawn batch away from Python's signal-handling thread
                # so shutdown can remain bounded. This thread exits as soon as
                # spawning finishes; worker lifetime follows the coordinator
                # process through the native watchdog instead.
                self._worker_spawner = _WorkerProcessSpawner(self.worker_processes)
                self._worker_spawner.start()
                self._worker_spawner.wait_for_spawn()
                self._monitor_worker_liveness = True
            else:
                # External launch: rank 0 runs its own worker in a background thread.
                # Other nodes' workers are already running (they were launched by the
                # external launcher and will connect to our ZMQ server once it binds).
                rank, local_rank, _, master_addr, master_port = ext
                self._ext_worker_thread = _Thread(
                    target=run_diffusion_worker,
                    kwargs={
                        "rank": rank,
                        "world_size": self.n_workers,
                        "master_addr": master_addr,
                        "master_port": master_port,
                        "request_queue_addr": self.req_addr_connect,
                        "response_queue_addr": self.resp_addr_connect,
                        "visual_gen_args": self.args,
                        "req_hmac_key": self.req_hmac_key,
                        "resp_hmac_key": self.resp_hmac_key,
                        "report_addr": self.report_addr_connect,
                        "report_hmac_key": self.report_hmac_key,
                        "log_level": logger.level,
                        "local_rank": local_rank,
                        "in_client_process": True,
                        "executor_factory": self._executor_factory(),
                        "sender_failure_callback": (
                            self._report_sender_failure
                            if self.args.parallel_config.ulysses_head_plan is None
                            else None
                        ),
                    },
                    daemon=True,
                )
                # The in-process worker and an MP4 encode share this process's GPU work: select
                # the serial feed unless the operator exported a value (see
                # tensorrt_llm/media/encoding.py).
                os.environ.setdefault("TRTLLM_VIDEO_ENCODING_PIPE", "serial")
                self._ext_worker_thread.start()
                self._monitor_worker_liveness = True

            self._wait_ready()
        except BaseException:
            self.shutdown()
            raise

    # The executor a worker of this client runs.
    executor_class = DiffusionExecutor

    def _executor_factory(self) -> Callable[..., DiffusionExecutor]:
        """What a worker calls, with ``DiffusionExecutor``'s arguments, to build
        its executor. Picklable: it crosses to a spawned worker process."""
        return self.executor_class

    @staticmethod
    def _atexit_shutdown(
        self_ref: "weakref.ReferenceType[DiffusionRemoteClient]",
    ) -> None:
        instance = self_ref()
        if instance is not None:
            instance.shutdown()

    @staticmethod
    def _close_socket(ipc_queue):
        if ipc_queue and ipc_queue.socket:
            ipc_queue.socket.setsockopt(zmq.LINGER, 0)
            ipc_queue.close()

    def enqueue_requests(self, requests: List[DiffusionRequest]) -> List[int]:
        """Enqueue requests and return their IDs."""
        if self._worker_failure is not None:
            raise RuntimeError(self._worker_failure)

        req_ids = []
        sent_events = []
        for req in requests:
            if self._send_wait_s > 0:
                sent = threading.Event()
                self._get_sent_events()[req.request_id] = sent
                sent_events.append((req.request_id, sent))
            self.pending_requests.put(req)
            req_ids.append(req.request_id)
        # Record one snapshot per enqueue so a /metrics consumer sees the
        # queued-request transitions even if the dispatcher drains the queue
        # before the next poll.
        if req_ids:
            self._iter_stats.record_enqueue(self._queued_request_count())
            self._wake_loop()
        if sent_events:
            self._wait_sent(sent_events)
        return req_ids

    def _get_sent_events(self) -> Dict[int, threading.Event]:
        """The event of each request that ``enqueue_requests`` waits on, by request ID."""
        return self.__dict__.setdefault("_sent_events", {})

    def _wait_sent(self, sent_events: List[Tuple[int, threading.Event]]) -> None:
        """Wait until the background loop has sent each request, ``_send_wait_s`` at most in all.

        The caller does not hold the GIL while it waits, so the loop can send at once.
        A request that is not sent in this time stays in the queue, and the loop sends it later.
        """
        deadline = time.monotonic() + self._send_wait_s
        events = self._get_sent_events()
        for request_id, sent in sent_events:
            sent.wait(max(0.0, deadline - time.monotonic()))
            events.pop(request_id, None)

    def _wake_loop(self) -> None:
        """Any thread: the background loop has something new to send."""
        traffic = self._traffic
        if traffic is None:
            return  # the loop polls, or it is not waiting yet: its next pass sends what is queued
        try:
            self._event_loop.call_soon_threadsafe(traffic.set)
        except RuntimeError:
            pass  # the loop has closed: nothing is left to wake

    async def _wait_for_traffic(self) -> None:
        """Let the event loop run until a response may be readable, something was
        enqueued for this loop, or ``POLL_TIMEOUT`` passed. The timeout bounds
        how late a dead worker or the shutdown signal is noticed and a send the
        socket refused is retried."""
        traffic = self._traffic
        if traffic is None:
            await asyncio.sleep(0.001)
            return
        try:
            await asyncio.wait_for(traffic.wait(), timeout=POLL_TIMEOUT)
        except asyncio.TimeoutError:
            pass
        traffic.clear()

    def _get_active_response_waiters(self) -> Dict[int, Set[asyncio.Task]]:
        return self.__dict__.setdefault("_active_response_waiters", {})

    def _get_waiter_exit_callbacks(self) -> Dict[int, List[Callable[[], None]]]:
        return self.__dict__.setdefault("_waiter_exit_callbacks", {})

    def _get_deferred_exit_callbacks(self) -> List[Callable[[], None]]:
        return self.__dict__.setdefault("_deferred_exit_callbacks", [])

    def on_response_waiter_exit(self, request_id: int, callback: Callable[[], None]) -> None:
        """Invoke ``callback`` once active ``await_responses`` waiters for ``request_id`` exit.

        Must run on ``self._event_loop`` (for example via ``call_soon_threadsafe``).
        """
        active_waiters = self._get_active_response_waiters()
        if active_waiters.get(request_id):
            self._get_waiter_exit_callbacks().setdefault(request_id, []).append(callback)
            return

        # If a cancellation raced ahead of a newly scheduled ``await_responses``
        # task's first step, give that queued task one turn to enter or cancel
        # before concluding no waiter is active.
        loop = self._event_loop
        if loop is None or loop.is_closed() or not loop.is_running():
            callback()
            return

        deferred = self._get_deferred_exit_callbacks()
        deferred.append(callback)

        def _recheck() -> None:
            if callback not in deferred:
                return
            deferred.remove(callback)
            if active_waiters.get(request_id):
                self._get_waiter_exit_callbacks().setdefault(request_id, []).append(callback)
            else:
                callback()

        try:
            loop.call_soon(_recheck)
        except RuntimeError:
            if callback in deferred:
                deferred.remove(callback)
            callback()

    def _cleanup_response_waiters(self, timeout: float = 1.0) -> None:
        """Cancel active ``await_responses`` waiters before closing ``_event_loop``."""
        active_waiters = self.__dict__.get("_active_response_waiters")
        loop = self._event_loop
        if active_waiters:
            pending_tasks = {
                task for tasks in active_waiters.values() for task in tasks if not task.done()
            }
            for task in pending_tasks:
                task.cancel()
            if pending_tasks and loop is not None and not loop.is_closed():
                try:
                    loop.run_until_complete(
                        asyncio.wait_for(
                            asyncio.gather(*pending_tasks, return_exceptions=True),
                            timeout=timeout,
                        )
                    )
                except (asyncio.TimeoutError, RuntimeError):
                    pass
            active_waiters.clear()
        self._flush_waiter_exit_callbacks()

    def _flush_waiter_exit_callbacks(self) -> None:
        pending: List[Callable[[], None]] = []
        deferred = self.__dict__.get("_deferred_exit_callbacks")
        if deferred:
            pending.extend(deferred)
            deferred.clear()
        callbacks_by_id = self.__dict__.get("_waiter_exit_callbacks")
        if callbacks_by_id:
            for cbs in callbacks_by_id.values():
                pending.extend(cbs)
            callbacks_by_id.clear()
        for cb in pending:
            try:
                cb()
            except Exception:
                pass

    async def await_responses(
        self, request_ids: Union[int, List[int]], timeout: Optional[float] = None
    ) -> Union[DiffusionResponse, List[DiffusionResponse]]:
        """Wait for responses by request IDs.

        Args:
            request_ids: Single request ID or list of request IDs to wait for
            timeout: Maximum total wait time in seconds (None = wait indefinitely)

        Returns:
            Single response or list of responses (None if request timed out)
        """
        is_single = isinstance(request_ids, int)
        ids = [request_ids] if is_single else request_ids

        active_waiters = self._get_active_response_waiters()
        task = asyncio.current_task()
        if task is not None:
            for req_id in ids:
                active_waiters.setdefault(req_id, set()).add(task)

        try:
            if self._worker_failure is not None:
                responses = [
                    DiffusionResponse(request_id=req_id, error_msg=self._worker_failure)
                    for req_id in ids
                ]
                return responses[0] if is_single else responses

            start_time = time.time()
            results = {}

            while len(results) < len(ids):
                async with self.lock:
                    for req_id in ids:
                        if req_id in self.completed_responses:
                            results[req_id] = self.completed_responses.pop(req_id)

                # All responses collected
                if len(results) == len(ids):
                    break

                if self._worker_failure is not None:
                    for req_id in ids:
                        if req_id not in results:
                            results[req_id] = DiffusionResponse(
                                request_id=req_id,
                                error_msg=self._worker_failure,
                            )
                    break

                # Check if overall timeout exceeded
                if timeout is not None:
                    elapsed = time.time() - start_time
                    if elapsed >= timeout:
                        break
                    # Wait for remaining time or AWAIT_TIMEOUT, whichever is shorter
                    wait_time = min(timeout - elapsed, AWAIT_TIMEOUT)
                else:
                    wait_time = AWAIT_TIMEOUT

                try:
                    await asyncio.wait_for(self.response_event.wait(), timeout=wait_time)
                except asyncio.TimeoutError:
                    pass
                self.response_event.clear()

            out = [results.get(rid) for rid in ids]
            return out[0] if is_single else out
        finally:
            if task is not None:
                callbacks_by_id = self._get_waiter_exit_callbacks()
                to_notify: List[Callable[[], None]] = []
                for req_id in ids:
                    waiters = active_waiters.get(req_id)
                    if waiters is not None:
                        waiters.discard(task)
                        if not waiters:
                            active_waiters.pop(req_id, None)
                            to_notify.extend(callbacks_by_id.pop(req_id, ()))
                for cb in to_notify:
                    try:
                        cb()
                    except Exception:
                        pass

    def await_responses_sync(
        self, request_ids: Union[int, List[int]], timeout: Optional[float] = None
    ) -> Union[DiffusionResponse, List[DiffusionResponse]]:
        """Sync wrapper to await responses from the main thread."""
        if self._worker_failure is not None:
            is_single = isinstance(request_ids, int)
            ids = [request_ids] if is_single else request_ids
            responses = [
                DiffusionResponse(request_id=req_id, error_msg=self._worker_failure)
                for req_id in ids
            ]
            return responses[0] if is_single else responses

        future = asyncio.run_coroutine_threadsafe(
            self.await_responses(request_ids, timeout), self._event_loop
        )
        return future.result(timeout=timeout if timeout else None)

    def _init_ipc(self) -> bool:
        """Initialize IPC queues."""
        try:
            logger.info("DiffusionClient: Initializing IPC")
            self.requests_ipc = ZeroMqQueue(
                (self.request_queue_addr, self.req_hmac_key),
                is_server=True,
                socket_type=zmq.PUSH,
                use_hmac_encryption=True,
            )
            self.responses_ipc = ZeroMqQueue(
                (self.response_queue_addr, self.resp_hmac_key),
                is_server=True,
                socket_type=zmq.PULL,
                use_hmac_encryption=True,
            )
            if self._waits_for_traffic():
                self._traffic = asyncio.Event()
                self._responses_fd = self.responses_ipc.socket.getsockopt(zmq.FD)
                asyncio.get_running_loop().add_reader(self._responses_fd, self._traffic.set)
            logger.info("DiffusionClient: IPC ready")
            return True
        except Exception as e:
            logger.error(f"DiffusionClient: IPC init failed: {e}")
            return False

    def _send_shutdown(self):
        """Send shutdown signal."""
        logger.info("DiffusionClient: Sending shutdown signal")
        if self.requests_ipc:
            try:
                self.requests_ipc.put_nowait(None)
            except zmq.Again:
                logger.info("DiffusionClient: Worker request socket is no longer writable")
            finally:
                self._close_socket(self.requests_ipc)

    @staticmethod
    def _discard_unsent_request(request: Optional[DiffusionRequest]) -> None:
        if request is None:
            return
        try:
            # Rebuilding an unsent shared-memory handle releases its producer
            # reference. The restored request is discarded immediately.
            request.refs_from_shm()
        except RuntimeError as e:
            logger.warning(f"DiffusionClient: Failed to release request {request.request_id}: {e}")

    def _discard_ce_batch_candidates(self) -> None:
        collector = getattr(self, "_ce_batch_collector", None)
        if collector is not None:
            for request in collector.drain_unsent():
                self._discard_unsent_request(request)

    def _queued_request_count(self) -> int:
        collector = getattr(self, "_ce_batch_collector", None)
        held = collector.queued_request_count if collector is not None else 0
        return self.pending_requests.qsize() + held

    def _process_requests(self, max_requests: int = 1):
        """Send a bounded burst, or one prebatched CE-safe worker request."""
        req = None
        try:
            for index in range(max_requests):
                if getattr(self, "_ce_pending_response_ids", None):
                    break
                if self._request_to_send is None:
                    collector = getattr(self, "_ce_batch_collector", None)
                    if collector is not None and getattr(self, "supports_dynamic_batching", False):
                        ready, req = collector.try_next_request(self.pending_requests.get_nowait)
                        if not ready:
                            return
                    else:
                        first_wait = POLL_TIMEOUT if self._traffic is None else 0
                        req = self.pending_requests.get(timeout=first_wait if index == 0 else 0)
                    if req is None:
                        try:
                            self._send_shutdown()
                        finally:
                            self.shutdown_event.set()
                        return
                    self._request_to_send = req

                req = self._request_to_send
                logger.info(f"DiffusionClient: Sending request {req.request_id}")
                self.requests_ipc.put_nowait(req)
                self._request_to_send = None
                self._mark_ce_request_sent(req)
                request_ids = req.batch_info.request_ids if req.batch_info else (req.request_id,)
                if self._send_wait_s > 0:
                    events = self._get_sent_events()
                    for request_id in request_ids:
                        sent = events.pop(request_id, None)
                        if sent is not None:
                            sent.set()
                # The client tracks requests handed to workers as in flight.
                for request_id in request_ids:
                    self._iter_stats.record_request_started(
                        request_id, self._queued_request_count()
                    )
        except queue.Empty:
            pass
        except zmq.Again:
            # A PUSH socket becomes non-writable when its worker peer exits.
            # Keep the request at the head of the coordinator's dispatch path
            # and recheck worker state before the next retry.
            worker_failure = self._check_worker_liveness()
            if worker_failure is not None:
                self._abort_worker_group(worker_failure)
        except Exception as e:
            self._request_to_send = None
            logger.error(f"DiffusionClient: Error sending request: {e}")
            logger.error(traceback.format_exc())

    def _mark_ce_request_sent(self, req: DiffusionRequest) -> None:
        if getattr(self, "_ce_single_flight", False):
            self._ce_pending_response_ids = set(
                req.batch_info.request_ids if req.batch_info else (req.request_id,)
            )

    @staticmethod
    def _synchronize_ce_output_clones(output: PipelineOutput) -> None:
        # to_tensor() clones CUDA IPC views on this thread's current stream.
        # Keep the producer alive until those asynchronous reads have finished.
        devices = {
            value.device
            for value in vars(output).values()
            if isinstance(value, torch.Tensor) and value.is_cuda
        }
        for device in devices:
            torch.cuda.current_stream(device).synchronize()

    def _materialize_response(self, response: DiffusionResponse) -> None:
        output = response.output
        pending = getattr(self, "_ce_pending_response_ids", set())
        ce_request = response.request_id in pending
        if isinstance(output, PipelineOutput):
            try:
                output.to_tensor()
            finally:
                if ce_request:
                    self._synchronize_ce_output_clones(output)
        if ce_request:
            pending.remove(response.request_id)

    def _response_processing_failed(self, error: Exception) -> None:
        logger.error(f"DiffusionClient: Error processing response: {error}")
        if getattr(self, "_ce_pending_response_ids", None):
            self._ce_pending_response_ids.clear()
            self._abort_worker_group(f"DiffusionClient: CE output handoff failed: {error}")

    def _process_responses(self, max_responses: int = 1) -> bool:
        """Poll once, then drain a bounded burst of already-ready responses.

        The poll waits up to ``POLL_TIMEOUT`` unless the loop waits for traffic.
        Returns whether the burst ended at its bound, with more responses
        possibly ready.
        """
        first_wait = POLL_TIMEOUT if self._traffic is None else 0
        try:
            for index in range(max_responses):
                if not self.responses_ipc.poll(timeout=first_wait if index == 0 else 0):
                    return False
                response = self.responses_ipc.get()
                if isinstance(response, DiffusionResponse):
                    if response.request_id == -1:
                        logger.info("DiffusionClient: Received READY signal")

                    self._materialize_response(response)

                    # Schedule the lock acquisition and event setting in the event loop
                    asyncio.run_coroutine_threadsafe(
                        self._store_response(response), self._event_loop
                    )
        except Exception as e:
            self._response_processing_failed(e)
            return False
        return True

    async def _store_response(self, response: DiffusionResponse):
        """Store response in the completed_responses dict (async helper).

        Drops the response if the request id has been abandoned so that
        late-arriving responses for timed-out requests do not leak into
        ``completed_responses`` for the process lifetime.
        """
        async with self.lock:
            if response.request_id in self._abandoned_request_ids:
                self._abandoned_request_ids.discard(response.request_id)
                # The request was abandoned — still mark it complete in the
                # iteration-stats so ``numActiveRequests`` decrements.
                if response.request_id != -1:
                    self._iter_stats.record_request_completed(
                        response.request_id, self._queued_request_count()
                    )
                return
            self.completed_responses[response.request_id] = response
        # Record completion outside the asyncio lock to avoid blocking the
        # event loop on the (uncontended) tracker mutex.  The READY signal
        # uses request_id == -1 and is not tracked as a real request.
        if response.request_id != -1:
            self._iter_stats.record_request_completed(
                response.request_id, self._queued_request_count()
            )
        self.response_event.set()

    def get_iteration_stats(self) -> List[Dict]:
        """Return all buffered iteration-stats snapshots and clear the buffer.

        Each dict matches the shape documented for visual-gen ``/metrics``:
        ``iter``, ``timestamp``, ``numQueuedRequests``, ``numActiveRequests``,
        ``currentStepsProcessed``, ``currentRequestId``, ``currentRequestStepIdx``.
        Snapshots are appended on lifecycle events (enqueue, request started,
        response received) so the buffer is non-empty even between calls
        unless the executor has been completely idle.
        """
        return self._iter_stats.drain()

    def get_current_iteration_snapshot(self) -> Dict:
        """Return a single snapshot of the current state (no buffering)."""
        return self._iter_stats.current_snapshot(self._queued_request_count())

    def _close_memory_report_gatherer(
        self, reason: str = MemoryReportGatherer.SHUTTING_DOWN
    ) -> None:
        gatherer = getattr(self, "_memory_report_gatherer", None)
        if gatherer is not None:
            self._memory_report_gatherer = None
            gatherer.close(reason=reason)

    def get_memory_report(self, timeout: float = 30.0) -> list[dict]:
        """Gather one structured GPU memory report per worker rank, rank 0 first."""
        from tensorrt_llm._torch.memory.monitor.triggers import unavailable_report

        timeout = MemoryReportGatherer.validate_timeout(timeout)
        if self._worker_failure is not None:
            return [
                unavailable_report(rank, self._worker_failure) for rank in range(self.n_workers)
            ]
        gatherer = getattr(self, "_memory_report_gatherer", None)
        if gatherer is None:
            return [
                unavailable_report(rank, MemoryReportGatherer.SHUTTING_DOWN)
                for rank in range(self.n_workers)
            ]
        return gatherer.gather(timeout=timeout)

    async def abandon_request_id(self, request_id: int):
        """Mark a request id as abandoned and drop any cached response.

        Called from the result handle's timeout branch to prevent the
        executor from holding a full ``PipelineOutput`` for a request whose
        caller has stopped waiting. Handles both orderings:

        - Response already arrived between the timeout firing and the
          abandon call → ``pop`` releases it here.
        - Response arrives after the abandon call → ``_store_response``
          checks the abandoned set and drops it on arrival.
        """
        async with self.lock:
            self.completed_responses.pop(request_id, None)
            self._abandoned_request_ids.add(request_id)

    def _cleanup_ipc(self):
        """Cleanup IPC."""
        logger.info("DiffusionClient: Cleaning up IPC")
        if self._traffic is not None:
            self._event_loop.remove_reader(self._responses_fd)
            self._traffic = None
        self._discard_ce_batch_candidates()
        self._close_socket(self.requests_ipc)
        self._close_socket(self.responses_ipc)

    def _serve_forever_thread(self):
        """Background thread wrapper that creates and runs an event loop."""
        logger.info("DiffusionClient: Background thread started")

        # Create a new event loop for this thread
        self._event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._event_loop)

        # Create async primitives in this thread's event loop
        self.response_event = asyncio.Event()
        self.lock = asyncio.Lock()

        # Signal that the event loop is ready
        self.event_loop_ready.set()

        # Run the async serve_forever
        try:
            self._event_loop.run_until_complete(self._serve_forever())
        finally:
            self._cleanup_response_waiters()
            self._event_loop.close()
            logger.info("DiffusionClient: Background thread stopped")

    async def _serve_forever(self):
        """Background thread main loop (async version)."""
        if not self._init_ipc():
            return

        while not self.shutdown_event.is_set():
            worker_failure = self._check_worker_liveness()
            if worker_failure is not None:
                self._abort_worker_group(worker_failure)
            more = False
            if self._worker_failure is None:
                self._process_requests(max_requests=self.args.batching_config.max_batch_size)
                more = self._process_responses(
                    max_responses=self.args.batching_config.max_batch_size
                )
                if self._traffic is not None:
                    # A request still queued behind this pass's burst goes out in the
                    # next one; one the socket refused waits for the retry instead.
                    more = more or (
                        not getattr(self, "_ce_pending_response_ids", None)
                        and self._request_to_send is None
                        and not self.pending_requests.empty()
                    )
            if self._traffic is None:
                await asyncio.sleep(0.001)  # Yield control to allow other coroutines to run
            elif more:
                await asyncio.sleep(0)  # let other coroutines run, then go on
            else:
                await self._wait_for_traffic()

        if self._traffic is not None:
            # The responses read in the last pass are stored by coroutines
            # scheduled on this loop; they run before the loop is left.
            await asyncio.sleep(0.001)
        self._cleanup_ipc()

        # Keep the event loop available long enough for outstanding result
        # handles to retrieve the worker-failure response. Explicit or atexit
        # shutdown flips _shutdown_started, after which this thread exits
        # within one polling interval and remains bounded.
        while self._worker_failure is not None and not self._shutdown_started:
            await asyncio.sleep(POLL_TIMEOUT)

    def _report_sender_failure(self, reason: str) -> None:
        self._sender_failure_reason = reason
        try:
            self._event_loop.call_soon_threadsafe(self._abort_worker_group, reason)
        except RuntimeError:
            if not self._shutdown_started:
                logger.error(f"Could not notify the coordinator: {reason}")

    def _check_worker_liveness(self) -> Optional[str]:
        if (
            not self._monitor_worker_liveness
            or self._worker_failure is not None
            or self._shutdown_started
        ):
            return None

        dead_workers = []
        for process in self.worker_processes:
            if not process.is_alive():
                dead_workers.append((process.pid, process.exitcode))
        external_worker_dead = (
            self._ext_worker_thread is not None and not self._ext_worker_thread.is_alive()
        )
        if not dead_workers and not external_worker_dead:
            return None
        if external_worker_dead and getattr(self, "_sender_failure_reason", None) is not None:
            return self._sender_failure_reason

        if dead_workers:
            statuses = ", ".join(
                f"pid={worker_pid}, exitcode={exitcode}" for worker_pid, exitcode in dead_workers
            )
            detail = f"local worker processes exited: {statuses}"
        else:
            detail = "external-launch worker thread exited"
        return f"DiffusionClient: {detail}"

    def _abort_worker_group(self, worker_failure: str) -> None:
        """Record a terminal worker failure, then kill and reap the worker group."""
        if self._worker_failure is not None or self._shutdown_started:
            return

        self._worker_failure = worker_failure
        request_to_discard = self._request_to_send
        self._request_to_send = None
        logger.error(self._worker_failure)
        self.shutdown_event.set()
        self.response_event.set()
        self._close_memory_report_gatherer(reason=worker_failure)

        try:
            # A surviving rank may be blocked in a collective that can never
            # complete after another rank exits, so containment is immediate.
            for process in self.worker_processes:
                if process.is_alive():
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass

            worker_spawner = getattr(self, "_worker_spawner", None)
            if worker_spawner is not None:
                worker_spawner.reap_started_processes()
            else:
                for process in self.worker_processes:
                    _reap_worker_process(process)
        finally:
            self._discard_unsent_request(request_to_discard)
            self._discard_ce_batch_candidates()

    def shutdown(self):
        """Shutdown client and workers."""
        start_cleanup = False
        try:
            with self._shutdown_lock:
                if not self._shutdown_started:
                    self._shutdown_started = True
                    self._shutdown_error = None
                    self._shutdown_thread = _Thread(
                        target=self._perform_shutdown,
                        name="visualgen-shutdown",
                        daemon=True,
                    )
                    start_cleanup = True

            if start_cleanup:
                self._shutdown_thread.start()
        except BaseException:
            # Thread.start() may raise after the OS thread has begun running.
            # If it did not, allow a later explicit or atexit call to retry.
            if self._shutdown_thread is None or not self._shutdown_thread.is_alive():
                with self._shutdown_lock:
                    self._shutdown_started = False
            raise

        pending_error = None
        while not self._shutdown_complete.is_set():
            try:
                self._shutdown_complete.wait()
            except BaseException as e:
                # Python signal handlers always run on the main thread, even
                # when the kernel delivered the signal to another thread.
                # Keep waiting while the cleanup thread reaps non-daemon
                # multiprocessing children, then deliver the interruption.
                if pending_error is None:
                    pending_error = e

        if pending_error is not None:
            raise pending_error
        if self._shutdown_error is not None:
            raise self._shutdown_error

    def _perform_shutdown(self) -> None:
        """Run bounded shutdown work outside Python's signal-handling thread."""
        shutdown_error = None
        try:
            logger.info("DiffusionClient: Shutting down")
            self._close_memory_report_gatherer()

            worker_spawner = getattr(self, "_worker_spawner", None)
            if worker_spawner is not None:
                worker_spawner.cancel_spawn()
                # p.start() runs on the spawner thread and cannot be interrupted
                # by Python's main-thread signal handlers. Give the current
                # start a short bounded chance to finish, then reap every
                # registered process whose pid has been published.
                spawn_complete = worker_spawner.wait_for_spawn(
                    timeout=WORKER_SPAWN_SHUTDOWN_TIMEOUT,
                    raise_error=False,
                )
                if not spawn_complete:
                    logger.error(
                        "VisualGen worker spawn batch did not complete within "
                        f"{WORKER_SPAWN_SHUTDOWN_TIMEOUT:.0f}s during shutdown; "
                        "continuing to reap every worker with a published pid"
                    )

            self.pending_requests.put(None)
            self._wake_loop()

            if not self.background_thread.is_alive():
                self.event_loop_ready.wait(timeout=THREAD_TIMEOUT)
            if self.background_thread.is_alive():
                self.background_thread.join(timeout=THREAD_TIMEOUT)
                if self.background_thread.is_alive():
                    logger.warning("DiffusionClient: Force stopping background thread")
                    self.shutdown_event.set()
                    self.background_thread.join(timeout=1.0)
        except BaseException as e:
            shutdown_error = e
            logger.error(f"DiffusionClient: Error stopping coordinator thread: {e}")

        try:
            logger.info("DiffusionClient: Stopping workers")
            worker_spawner = getattr(self, "_worker_spawner", None)
            if worker_spawner is not None:
                worker_spawner.reap_started_processes()
            else:
                for process in self.worker_processes:
                    _reap_worker_process(process)

            # External-launch mode: the other ranks' destroy_process_group waits for rank 0's,
            # which runs in this daemon thread and dies with the interpreter if not joined.
            if self._ext_worker_thread is not None and self._ext_worker_thread.is_alive():
                self._ext_worker_thread.join(timeout=EXT_WORKER_TEARDOWN_TIMEOUT)
                if self._ext_worker_thread.is_alive():
                    raise RuntimeError(
                        "Rank 0 worker did not finish its teardown within "
                        f"{EXT_WORKER_TEARDOWN_TIMEOUT:.0f}s; the other ranks may hang in "
                        "destroy_process_group"
                    )
        except BaseException as e:
            if shutdown_error is None:
                shutdown_error = e
            logger.error(f"DiffusionClient: Error stopping workers: {e}")
        finally:
            self._close_memory_report_gatherer()
            self._rendezvous_store = None
            self._shutdown_error = shutdown_error
            self._shutdown_complete.set()

    def _wait_ready(self):
        """Wait for workers to be ready (sync wrapper for async operation)."""
        logger.info("DiffusionClient: Waiting for workers")

        future = asyncio.run_coroutine_threadsafe(self._wait_ready_async(), self._event_loop)
        try:
            future.result()
        except BaseException:
            future.cancel()
            self.shutdown()
            raise

    async def _wait_ready_async(self):
        """Wait for workers to be ready (async version).

        Polls indefinitely for the ready signal. Raises if any worker process
        dies during initialization.
        """
        if self._worker_failure is not None:
            raise RuntimeError(self._worker_failure)

        start_time = time.time()
        last_log_time = start_time
        log_interval = 300

        while True:
            if self._worker_failure is not None:
                raise RuntimeError(self._worker_failure)

            async with self.lock:
                if -1 in self.completed_responses:
                    ready_resp = self.completed_responses.pop(-1)
                    # Extract pipeline metadata from the READY payload.
                    payload = ready_resp.output
                    if isinstance(payload, dict):
                        self.default_generation_params = payload.get(
                            "default_generation_params", {}
                        )
                        self.extra_param_specs = payload.get("extra_param_specs", {})
                        self.supports_image_edit = bool(payload.get("supports_image_edit", False))
                        self.supports_dynamic_batching = bool(
                            payload.get("supports_dynamic_batching", False)
                        )
                        self.ref_slot_specs = payload.get("ref_slot_specs", {})
                    if self._worker_failure is not None:
                        raise RuntimeError(self._worker_failure)
                    elapsed = time.time() - start_time
                    logger.info(f"DiffusionClient: Workers ready ({elapsed:.1f}s)")
                    return

            worker_dead = any(not p.is_alive() for p in self.worker_processes)
            ext_dead = (
                self._ext_worker_thread is not None and not self._ext_worker_thread.is_alive()
            )
            if worker_dead or ext_dead:
                raise RuntimeError("DiffusionClient: Worker died during initialization")

            now = time.time()
            if now - last_log_time >= log_interval:
                elapsed = now - start_time
                logger.info(f"DiffusionClient: Still waiting for workers ({elapsed:.0f}s elapsed)")
                last_log_time = now

            try:
                await asyncio.wait_for(self.response_event.wait(), timeout=AWAIT_TIMEOUT)
            except asyncio.TimeoutError:
                pass
            self.response_event.clear()
