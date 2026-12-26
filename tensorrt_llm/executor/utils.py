# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import concurrent.futures
import ctypes
import hashlib
import os
import re
import secrets
import sys
import tempfile
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from queue import Empty, Queue
from typing import (TYPE_CHECKING, Any, Callable, List, NamedTuple, Optional,
                    TypeGuard, Union)

from strenum import StrEnum

from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.llmapi.utils import enable_llm_debug, logger_debug

from ..llmapi.utils import logger_debug
from ..logger import logger
from ..metrics.enums import RequestEventTiming
from .mpi_session import (MpiCommSession, MpiPoolSession, MpiSession,
                          RemoteMpiCommSessionClient)

if TYPE_CHECKING:
    from .._torch.pyexecutor.llm_request import LlmResponse, LlmResult
    from ..bindings import executor as tllm
    from ..llmapi.engine_client.postproc_worker import PostprocWorker
    from .logprobs import LogProbsResult
    from .zmq_wire.codec import ZmqStepResponse

    RawResponse = tllm.Response | LlmResponse | ZmqStepResponse


class LlmLauncherEnvs(StrEnum):
    # Spawn a process for the LLM-API Proxy
    TLLM_SPAWN_PROXY_PROCESS = "TLLM_SPAWN_PROXY_PROCESS"
    TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR = "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR"
    TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY = "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY"


_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY: bytes | None = None
_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def _scrub_process_env_value(key_name: str, value: str) -> None:
    if sys.platform != "linux":
        return

    libc = ctypes.CDLL(None, use_errno=True)
    libc.getenv.restype = ctypes.c_void_p
    value_ptr = libc.getenv(os.fsencode(key_name))
    if value_ptr:
        ctypes.memset(value_ptr, 0, len(os.fsencode(value)))


def _normalize_spawn_proxy_process_ipc_hmac_key(key: str) -> bytes:
    if not _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY_PATTERN.fullmatch(key):
        raise ValueError("IPC HMAC key must be a 64-character hex string.")

    try:
        key_bytes = bytes.fromhex(key)
    except ValueError as exc:
        raise ValueError(
            "IPC HMAC key must be a 64-character hex string.") from exc

    if len(key_bytes) != 32:
        raise ValueError("IPC HMAC key must be 32 bytes.")
    return key_bytes


def get_spawn_proxy_process_ipc_addr_env() -> str | None:
    ''' Get the IPC address for the spawn proxy process dynamically. '''
    return os.getenv(LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR)


def get_spawn_proxy_process_ipc_hmac_key_env() -> bytes:
    ''' Get the HMAC key for the spawn proxy process dynamically. '''
    global _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY
    if _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY is not None:
        return _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY

    env_name = LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.value
    key = os.environ.get(env_name)
    if key is None:
        raise RuntimeError(
            f"{LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY} is not set. "
            "HMAC encryption is required for IPC communication.")
    _scrub_process_env_value(env_name, key)
    os.environ.pop(env_name, None)

    _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY = (
        _normalize_spawn_proxy_process_ipc_hmac_key(key))
    return _SPAWN_PROXY_PROCESS_IPC_HMAC_KEY


def get_spawn_proxy_process_env() -> bool:
    ''' Get the environment variable for the spawn proxy process dynamically. '''
    return os.getenv(LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS) == "1"


def create_mpi_comm_session(
        n_workers: int) -> RemoteMpiCommSessionClient | MpiPoolSession:
    assert mpi_rank(
    ) == 0, f"create_mpi_comm_session must be called by rank 0, but it was called by rank {mpi_rank()}"
    if get_spawn_proxy_process_env():
        assert get_spawn_proxy_process_ipc_addr_env(
        ), f"{LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR} is not set."
        logger_debug(
            f"Using RemoteMpiPoolSessionClient to bind to external MPI processes at {get_spawn_proxy_process_ipc_addr_env()}\n",
            "yellow")
        hmac_key = get_spawn_proxy_process_ipc_hmac_key_env()
        return RemoteMpiCommSessionClient(
            addr=get_spawn_proxy_process_ipc_addr_env(), hmac_key=hmac_key)
    else:
        logger_debug(
            f"Using MpiCommSession to bind to external MPI processes\n",
            "yellow")
        return MpiCommSession(n_workers=n_workers)


def has_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class RequestError(RuntimeError):
    ''' The error raised when the request is failed. '''


class RequestRejectedError(RequestError):
    """The error raised when a request is invalid for this engine; a client error."""


def is_request_rejection(error: BaseException) -> bool:
    """Whether a request failed as a client error, here or on a remote engine.

    A remote (gRPC) engine refuses it with a non-fatal INVALID_ARGUMENT error.
    """
    return isinstance(error, RequestRejectedError) or (
        isinstance(error, RequestError)
        and not getattr(error, "engine_fatal", False)
        and getattr(error, "code_name", None) == "ERROR_CODE_INVALID_ARGUMENT")


# Machine-readable error code the OpenAI-compatible server attaches to
# over-length-prompt rejections (mirrors OpenAI's "context_length_exceeded").
CONTEXT_LENGTH_EXCEEDED_CODE = "context_length_exceeded"


def context_length_exceeded_message(max_context_length: int,
                                    num_prompt_tokens: int) -> str:
    """Client-facing message for a prompt that exceeds the model context.

    Mirrors OpenAI's wording so agent frameworks that pattern-match it (to
    trigger context compaction) work unchanged. Keep in sync with
    ``is_context_length_exceeded_message``.
    """
    return (
        f"This model's maximum context length is {max_context_length} tokens. "
        f"However, your messages resulted in {num_prompt_tokens} tokens. "
        "Please reduce the length of the messages.")


def check_prompt_capacity(num_prompt_tokens: int, max_prompt_len: int) -> None:
    """Raise ValueError with the context-length message for a prompt longer than max_prompt_len."""
    if num_prompt_tokens > max_prompt_len:
        raise ValueError(
            context_length_exceeded_message(
                max_context_length=max_prompt_len,
                num_prompt_tokens=num_prompt_tokens))


_CONTEXT_LENGTH_EXCEEDED_RE = re.compile(
    r"This model's maximum context length is (\d+) tokens\. "
    r"However, your messages resulted in (\d+) tokens\.")


def context_length_exceeded_counts(message: str) -> tuple[int, int] | None:
    """``(max_context_length, num_prompt_tokens)`` of a ``context_length_exceeded_message``.

    None if ``message`` contains none. Searched for like
    ``is_context_length_exceeded_message`` does.
    """
    match = _CONTEXT_LENGTH_EXCEEDED_RE.search(message)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def is_context_length_exceeded_message(message: str) -> bool:
    """True if ``message`` contains a ``context_length_exceeded_message``.

    Substring search rather than equality: the message may arrive wrapped in
    extra context, and some transports carry only the message, not the
    exception.
    """
    return bool(_CONTEXT_LENGTH_EXCEEDED_RE.search(message))


class EngineDeadError(RuntimeError):
    """Raised by pending and new requests once the engine is known dead.

    Sticky and engine-level (unlike the per-request ``RequestError``): when a
    worker process dies, every queued ``GenerationResult`` is unblocked with this
    error and every subsequent ``submit()`` raises it immediately, instead of
    blocking forever on a response queue whose producer is gone.
    """

    def __init__(self, root_cause: Optional[BaseException] = None):
        msg = "Engine has died"
        if root_cause is not None:
            msg += f": {type(root_cause).__name__}: {root_cause}"
        super().__init__(msg)
        self.root_cause = root_cause

    http_status: HTTPStatus = HTTPStatus.SERVICE_UNAVAILABLE


class ProcessPoolExecutorSession(MpiSession):
    # This process pool is introduced for better recoverable exceptions handling.
    # It replaces MpiPoolExecutor for single-gpu case.

    def __init__(self, n_workers: int, **kwargs):
        self.n_workers = n_workers
        self.mpi_pool = ProcessPoolExecutor(max_workers=self.n_workers,
                                            **kwargs)
        # Workers seen at shutdown. The pool forgets them there even when it
        # does not wait, and abort() must still be able to kill them.
        self._workers_at_shutdown = []

    def submit(self, task: Callable, *args,
               **kwargs) -> List[concurrent.futures.Future]:
        return [
            self.mpi_pool.submit(task, *args, **kwargs)
            for i in range(self.n_workers)
        ]

    def submit_sync(self, task: Callable, *args, **kwargs) -> List[Any]:
        futures = [
            self.mpi_pool.submit(task, *args, **kwargs)
            for i in range(self.n_workers)
        ]
        return [future.result() for future in futures]

    def shutdown(self, wait=True):
        self._workers_at_shutdown = self._workers()
        self.mpi_pool.shutdown(wait=wait)

    def _workers(self):
        return list((self.mpi_pool._processes
                     or {}).values()) or self._workers_at_shutdown

    def abort(self):
        # The counterpart of MPI_Abort: kill the workers rather than wait for
        # them, then drop the work they never started.
        for process in self._workers():
            process.kill()
        self.mpi_pool.shutdown(wait=False, cancel_futures=True)

    def abandon(self):
        # The engine is dead, so a worker may never return. Interpreter exit
        # joins the pool's manager thread, which waits on that worker, so
        # kill it rather than leave it behind.
        self.abort()


class ErrorResponse(NamedTuple):
    client_id: int
    # A RequestError subclass carries structured error fields (for example an
    # engine error code) to the caller; GenerationResult re-raises it as is.
    error_msg: str | RequestError
    request_id: int


class ResponseWrapper:
    """Wrapper of runtime response with optional outputs computed post runtime.

    Also carries ``RequestPerfMetrics`` alongside the response.
    """

    def __init__(self,
                 response: Union["PostprocWorker.Output", "RawResponse"],
                 logprobs: Optional["LogProbsResult"] = None,
                 request_perf_metrics: Optional[dict[str, float]] = None):
        self._response = response
        self.logprobs = logprobs
        self.request_perf_metrics = request_perf_metrics

    def __getattr__(self, name):
        response = object.__getattribute__(self, '_response')
        return getattr(response, name)

    def __getstate__(self):
        return (self._response, self.logprobs, self.request_perf_metrics)

    def __setstate__(self, state):
        self._response = state[0]
        self.logprobs = state[1]
        self.request_perf_metrics = state[2]


def _build_perf_metrics_dict(
    req_perf_metrics: "tllm.RequestPerfMetrics"
) -> dict[RequestEventTiming, float]:
    if not (req_perf_metrics and req_perf_metrics.timing_metrics):
        return {}
    metrics = {
        RequestEventTiming.ARRIVAL_TIME:
        req_perf_metrics.timing_metrics.arrival_time.total_seconds(),
        RequestEventTiming.FIRST_TOKEN_TIME:
        req_perf_metrics.timing_metrics.first_token_time.total_seconds(),
        RequestEventTiming.FIRST_SCHEDULED_TIME:
        req_perf_metrics.timing_metrics.first_scheduled_time.total_seconds(),
        RequestEventTiming.LAST_TOKEN_TIME:
        req_perf_metrics.timing_metrics.last_token_time.total_seconds(),
        RequestEventTiming.KV_CACHE_TRANSFER_START:
        req_perf_metrics.timing_metrics.kv_cache_transfer_start.total_seconds(),
        RequestEventTiming.KV_CACHE_TRANSFER_END:
        req_perf_metrics.timing_metrics.kv_cache_transfer_end.total_seconds(),
        RequestEventTiming.KV_CACHE_SIZE:
        req_perf_metrics.timing_metrics.kv_cache_size,
    }
    local_size = getattr(req_perf_metrics.timing_metrics,
                         "kv_cache_transfer_local_size", None)
    if local_size is not None:
        metrics[RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE] = local_size
    local_duration = getattr(req_perf_metrics.timing_metrics,
                             "kv_cache_transfer_local_duration", None)
    if local_duration is not None:
        metrics[RequestEventTiming.
                KV_CACHE_TRANSFER_LOCAL_DURATION] = local_duration
    return metrics


def is_wrapped_result(result: object) -> TypeGuard["LlmResult"]:
    """Identify the Python result wrapper without importing the PyTorch executor."""
    return hasattr(result, "_result")


def get_metrics_dict(
        response: "tllm.Response | LlmResponse"
) -> dict[RequestEventTiming, float]:
    req_perf_metrics = None
    res = response.result
    if res:
        if is_wrapped_result(res):
            if result := res.get_result():
                req_perf_metrics = result.request_perf_metrics
        else:
            req_perf_metrics = res.request_perf_metrics
    return _build_perf_metrics_dict(req_perf_metrics)


# Methods that are explicitly implemented for multi-rank MPI/IPC executor
# deployments and may be called via collective_rpc even when world_size > 1.
# sleep() and wakeup() coordinate across all ranks via a dedicated control
# communicator started in PyExecutor.start_worker(); rank-0 is the entry
# point, so routing through the rank-0 RPC shim is correct.
# get_memory_report() is answered by rank-0, which in the memory monitor's
# full mode gathers the other ranks' reports over its own communicator.
_MULTI_RANK_ALLOWED_METHODS: frozenset[str] = frozenset({
    "get_memory_report", "get_memory_status", "sleep", "wakeup",
    "forward_hot_reload_install", "forward_hot_reload_restore",
    "forward_hot_reload_status", "forward_hot_reload_hold",
    "forward_hot_reload_release", "forward_hot_reload_fence",
    "checkpoint_profile", "checkpoint_step", "checkpoint_fail_closed"
})


def _check_collective_rpc_guard(
    model_world_size: int,
    unique_reply_rank: Optional[int],
    target_ranks: Optional[Union[int, List[int]]],
    method: str = "",
) -> None:
    """Validate collective_rpc preconditions shared by IPC and RPC proxies.

    Args:
        model_world_size: Total number of GPU worker processes.
        unique_reply_rank: Must be ``None`` for this shim.
        target_ranks: Must be ``None`` for this shim.
        method: Name of the method being invoked; used to allow selected
            multi-rank-capable methods past the world_size guard.

    Raises:
        NotImplementedError: If ``model_world_size > 1`` and ``method`` is not
            in :data:`_MULTI_RANK_ALLOWED_METHODS`, or if
            ``unique_reply_rank`` or ``target_ranks`` are provided.
    """
    if model_world_size > 1 and method not in _MULTI_RANK_ALLOWED_METHODS:
        raise NotImplementedError(
            f"MPI collective_rpc does not support model_world_size > 1 for "
            f"method '{method}'; use the Ray executor for general multi-rank "
            "deployments, or use sleep()/wakeup() which handle multi-rank "
            "coordination internally.")
    if unique_reply_rank is not None or target_ranks is not None:
        raise NotImplementedError(
            "unique_reply_rank and target_ranks are not supported; "
            "this shim only reaches rank-0.")


@dataclass
class PostprocWorkerConfig:
    """The config for the postprocess worker."""
    num_postprocess_workers: int = 0
    postprocess_tokenizer_dir: Optional[str] = None
    # Dotted import path of the user post-processing hook, or
    # None. NOTE: distinct from ``PostprocParams.post_processor``, which is the
    # per-endpoint response *formatter* (a Callable), not this hook.
    post_processor_hook: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.num_postprocess_workers > 0


class IntraProcessQueue:
    ''' A Queue-like container for IPC within the same process. '''

    def __init__(self):
        self.queue = Queue()

    def put(self, obj: Any):
        self.queue.put(obj)

    def get(self, timeout=None) -> Any:
        return self.queue.get(timeout=timeout)

    def close(self):
        pass

    def drain(self) -> list:
        """Non-blocking drain: return all currently available messages."""
        results = []
        while True:
            try:
                results.append(self.queue.get_nowait())
            except Empty:
                break
        return results

    def poll(self, timeout=None) -> bool:
        with self.queue.not_empty:
            if self.queue._qsize() > 0:
                return True
            if timeout is not None and timeout > 0:
                self.queue.not_empty.wait(timeout=timeout)
                return self.queue._qsize() > 0
            return False


@dataclass(frozen=True, kw_only=True)
class SupervisedWorkerConfig:
    """Limit the MPI broadcast to worker settings without owner credentials."""

    bounded_send_timeout_ms: int = 1000
    sndhwm: int = 128
    rcvhwm: int = 128

    def __post_init__(self) -> None:
        for limit in (self.bounded_send_timeout_ms, self.sndhwm, self.rcvhwm):
            if type(limit) is not int or not 0 < limit < 2**31:
                raise ValueError(
                    "Send timeout and queue limits must be positive int32 values"
                )


_MAX_IPC_SOCKET_PATH_BYTES = 107


def _validate_ipc_socket_paths(endpoints: tuple[str, ...]) -> None:
    for addr in endpoints:
        if addr.startswith("ipc://"):
            path_bytes = addr[len("ipc://"):].encode("utf-8")
            if len(path_bytes) > _MAX_IPC_SOCKET_PATH_BYTES:
                raise ValueError(
                    "Supervised IPC socket path exceeds Linux 107-byte limit")


def supervised_request_shm_token(engine_epoch: str) -> str:
    """Derive a per-engine SHM token for supervised frontend request payloads."""
    digest = hashlib.sha256(engine_epoch.encode("utf-8")).hexdigest()[:16]
    return f"req_{digest}"


def supervised_dead_marker_name(engine_epoch: str) -> str:
    """Derive a per-engine dead-marker filename from the full engine epoch."""
    digest = hashlib.sha256(engine_epoch.encode("utf-8")).hexdigest()[:16]
    return f"engine_dead-{digest}"


@dataclass(frozen=True)
class SupervisedEngineConfig(SupervisedWorkerConfig):
    """Define the fixed lanes and credentials for one engine instance."""

    ipc_dir: str
    request_addr: str
    result_addrs: tuple[str, ...]
    control_addr: str
    hmac_key: bytes = field(repr=False)
    rpc_hmac_key: bytes = field(repr=False)
    owner_shutdown_addr: str
    owner_hmac_key: bytes = field(repr=False)
    engine_epoch: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.result_addrs, tuple) or not (1 <= len(
                self.result_addrs) <= MAX_NUM_FRONTENDS):
            raise ValueError("Invalid number of supervised result lanes")
        keys = (self.hmac_key, self.rpc_hmac_key, self.owner_hmac_key)
        if not all(isinstance(k, bytes) and k
                   for k in keys) or len(set(keys)) != 3:
            raise ValueError(
                "Data, RPC and owner keys must be distinct and nonempty")
        endpoints = (self.request_addr, *self.result_addrs, self.control_addr,
                     self.owner_shutdown_addr)
        if not self.ipc_dir or not self.engine_epoch or not all(
                isinstance(addr, str) and addr for addr in endpoints):
            raise ValueError("Missing supervised engine endpoint or epoch")
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("Supervised engine endpoints must be distinct")
        _validate_ipc_socket_paths(endpoints)
        if not Path(self.ipc_dir).is_absolute():
            raise ValueError("Supervised ipc_dir must be an absolute path")
        ipc_root = Path(self.ipc_dir).resolve()
        for addr in endpoints:
            if addr.startswith("ipc://"):
                sock_path = Path(addr[len("ipc://"):])
                if not sock_path.is_absolute():
                    raise ValueError(
                        "Supervised IPC endpoints must use absolute paths")
                if sock_path.parent.resolve() != ipc_root:
                    raise ValueError(
                        "Supervised IPC endpoints must reside in ipc_dir")

    @classmethod
    def allocate(cls,
                 num_lanes: int = 1,
                 ipc_dir: Optional[str] = None,
                 **limits) -> "SupervisedEngineConfig":
        """Allocate endpoints in a private directory for this instance."""
        if type(num_lanes
                ) is not int or not 1 <= num_lanes <= MAX_NUM_FRONTENDS:
            raise ValueError("Invalid number of supervised result lanes")
        SupervisedWorkerConfig(**limits)
        created_temp = False
        if ipc_dir is None:
            root = Path(tempfile.mkdtemp(prefix="eng-")).absolute()
            created_temp = True
        else:
            root = Path(ipc_dir).absolute()
        prefix = f"ipc://{root}"
        engine_epoch = secrets.token_hex(16)
        suffix = engine_epoch[:12]
        request_addr = f"{prefix}/request-{suffix}"
        result_addrs = tuple(f"{prefix}/r{i}-{secrets.token_hex(8)}"
                             for i in range(num_lanes))
        control_addr = f"{prefix}/control-{suffix}"
        owner_shutdown_addr = f"{prefix}/owner-{suffix}"
        try:
            if root.exists() and (root.stat().st_mode & 0o077):
                raise ValueError("Supervised IPC directory must be private")
            _validate_ipc_socket_paths((request_addr, *result_addrs,
                                        control_addr, owner_shutdown_addr))
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if root.stat().st_mode & 0o077:
                raise ValueError("Supervised IPC directory must be private")
        except Exception:
            if created_temp:
                try:
                    root.rmdir()
                except OSError:
                    pass
            raise
        return cls(ipc_dir=str(root),
                   request_addr=request_addr,
                   result_addrs=result_addrs,
                   control_addr=control_addr,
                   hmac_key=secrets.token_bytes(32),
                   rpc_hmac_key=secrets.token_bytes(32),
                   owner_shutdown_addr=owner_shutdown_addr,
                   owner_hmac_key=secrets.token_bytes(32),
                   engine_epoch=engine_epoch,
                   **limits)

    def worker_queues(
            self, status_addr: tuple[str,
                                     Optional[bytes]]) -> "WorkerCommIpcAddrs":
        lanes = [(addr, self.hmac_key) for addr in self.result_addrs]
        return WorkerCommIpcAddrs(
            request_queue_addr=(self.request_addr, self.hmac_key),
            worker_init_status_queue_addr=status_addr,
            result_queue_addr=lanes[0],
            frontend_result_queue_addrs=lanes,
            supervised_config=SupervisedWorkerConfig(
                bounded_send_timeout_ms=self.bounded_send_timeout_ms,
                sndhwm=self.sndhwm,
                rcvhwm=self.rcvhwm))


class WorkerCommIpcAddrs(NamedTuple):
    ''' IPC addresses (str) and HMAC keys (bytes) for communication with the worker processes. '''
    request_queue_addr: tuple[str, Optional[bytes]]
    worker_init_status_queue_addr: tuple[str, Optional[bytes]]
    result_queue_addr: tuple[str, Optional[bytes]]
    resource_governor_queue_addr: Optional[tuple[str, Optional[bytes]]] = None
    # Multi-frontend serving: one result lane per frontend. When set, the
    # rank0 worker BINDS the request queue (PULL) and routes responses to
    # these lanes; result_queue_addr then aliases lane 0 (the launcher).
    frontend_result_queue_addrs: Optional[list[tuple[str,
                                                     Optional[bytes]]]] = None
    supervised_config: Optional[SupervisedWorkerConfig] = None
    # Worker -> proxy ack channel for synchronous control requests
    # (currently: StartProfileRequest, StopProfileRequest). Lets the
    # HTTP /start_profile and /stop_profile handlers wait for the worker
    # to actually finish processing the request before returning, so the
    # documented "trace is on disk by the time /stop_profile returns
    # 200" contract holds in the IPC-proxy deployment too.


# Multi-frontend client_id namespacing: a FRONTEND_ID_BITS-wide frontend id
# sits just below the sign bit -- bit 63 stays clear so ids remain positive
# in signed-int64 contexts -- and the low bits carry the per-frontend
# request counter. A stray un-namespaced (small) id reads as frontend 0,
# the launcher.
FRONTEND_ID_BITS = 6
# Keep llm_args.num_serve_frontends le= in sync (it cannot import this
# module; test_multi_frontend_routing pins the two together).
MAX_NUM_FRONTENDS = 1 << FRONTEND_ID_BITS
FRONTEND_ID_SHIFT = 63 - FRONTEND_ID_BITS
FRONTEND_COUNTER_MASK = (1 << FRONTEND_ID_SHIFT) - 1


def get_frontend_id(client_id: Optional[int]) -> int:
    """Extract the originating frontend id from a namespaced client id."""
    if not isinstance(client_id, int):
        return 0
    return client_id >> FRONTEND_ID_SHIFT


def namespace_client_id(frontend_id: int, client_id: int) -> int:
    """Embed frontend_id in the top bits of a per-frontend client id."""
    return (frontend_id << FRONTEND_ID_SHIFT) | (client_id
                                                 & FRONTEND_COUNTER_MASK)


def frontend_lane_index(client_id: Optional[int], num_lanes: int) -> int:
    """The result-lane index for a response's originating frontend.

    None (e.g. ADP dummy requests) and out-of-range frontend ids go to
    lane 0, the launcher, which silently discards them like today.
    """
    frontend_id = get_frontend_id(client_id)
    return frontend_id if frontend_id < num_lanes else 0


def bucket_responses_by_frontend(responses: list,
                                 num_frontends: int) -> list[list]:
    """Bucket responses by frontend_lane_index of their client_id."""
    buckets = [[] for _ in range(num_frontends)]
    for rsp in responses:
        buckets[frontend_lane_index(rsp.client_id, num_frontends)].append(rsp)
    return buckets


def multi_frontend_request_addr(ipc_dir: str) -> str:
    """The request ingress bound by the rank0 worker; frontends PUSH-connect."""
    return f"ipc://{os.path.join(ipc_dir, 'request.sock')}"


def multi_frontend_result_addr(ipc_dir: str, frontend_id: int) -> str:
    """The result lane bound by a frontend; worker/postproc PUSH-connect."""
    return f"ipc://{os.path.join(ipc_dir, f'result_{frontend_id}.sock')}"


class PackedResponses(NamedTuple):
    """Final responses of one attention-DP rank, pickled once for the proxy.

    The leader forwards ``payload`` unopened and forgets ``client_ids``.
    """
    client_ids: list[int]
    payload: bytes


def is_llm_response(
        instance: object) -> TypeGuard["RawResponse | ResponseWrapper"]:
    # Avoid testing for "result", because an error bindings.executor.Response
    # throws when accessing its result property.
    return hasattr(instance, "has_error")


def print_alive_threads():
    assert enable_llm_debug(
    ), "print_alive_threads must be called with enable_llm_debug() enabled"

    # Print all alive threads for debugging
    alive_threads = [t for t in threading.enumerate() if t.is_alive()]
    logger.info(
        f'All alive threads after shutdown: {[t.name for t in alive_threads]}\n',
        "red")
    for t in alive_threads:
        logger.info(f'Thread {t.name} (daemon={t.daemon}) is still alive')
        # Get the stack trace for this thread
        stack = sys._current_frames().get(t.ident)
        if stack is not None:
            logger.info(f'Stack trace for thread {t.name}:')
            traceback.print_stack(stack, file=sys.stdout)
            logger.info('')
