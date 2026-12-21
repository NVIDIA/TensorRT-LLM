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
import atexit
import collections
import concurrent.futures
import contextlib
import json
import os
import pickle  # nosec B403
import secrets
import shutil
import sys
import tempfile
import threading
import time
import weakref
from copy import copy
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

import torch
import zmq
import zmq.asyncio

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._startup import _StartupTimer
from tensorrt_llm._startup_errors import (StartupErrorInfo,
                                          is_worker_startup_error,
                                          log_startup_error,
                                          wrap_worker_startup_error)
from tensorrt_llm.logger import logger

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ..._utils import customized_gc_thresholds, mpi_rank, nvtx_range_debug
# yapf: disable
from ...executor.direct_postproc import (OFFLOAD_REMOTE_ZMQ_HWM,
                                         assert_non_wildcard_tcp_endpoint,
                                         build_direct_dereg_fp_msg,
                                         build_direct_reg_fp_msg,
                                         derive_offload_keys,
                                         offload_tcp_keepalive_socket_options,
                                         poll_zmq_monitor_events,
                                         resolve_offload_bind_ip)
# yapf: enable
from ...executor.ipc import (FusedIpcQueue, HmacVerificationError, IpcQueue,
                             RawServeEngineFrame)
from ...executor.mpi_session import (MpiCommSession, MpiPoolSession, MpiSession,
                                     RemoteMpiCommSessionClient,
                                     validate_session_world_size)
from ...executor.request import (PROFILE_EXPORT_FAILED, PROFILE_START_TIMEOUT,
                                 PROFILE_STOP_TIMEOUT, PROFILE_STOP_TIMEOUT_S,
                                 CancellingRequest, GenerationRequest,
                                 StartProfileRequest, StopProfileRequest)
from ...executor.rpc import RPCClient
from ...executor.rpc.rpc_common import RPCError, get_unique_ipc_addr
# yapf: disable
from ...executor.utils import (EngineDeadError, ErrorResponse,
                               OffloadWorkerConfig, PackedResponses,
                               PostprocWorkerConfig, RequestError,
                               WorkerCommIpcAddrs, _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env, is_llm_response,
                               multi_frontend_request_addr,
                               multi_frontend_result_addr, namespace_client_id,
                               print_alive_threads, supervised_dead_marker_name,
                               supervised_request_shm_token)
# yapf: enable
from ...executor.worker import GenerationExecutorWorker, worker_main
from ...executor.worker_process_monitor import (WorkerProcessIdentity,
                                                WorkerProcessMonitor)
from ...executor.zmq_wire.transport import (StrictProtoWireError,
                                            get_zmq_wire_mode)
from ..llm_args import TorchLlmArgs
from ..thinking_budget import ThinkingBudgetLogitsProcessor
from ..tracer import enable_llm_tracer, get_tracer, global_tracer
from ..utils import (AsyncQueue, ManagedThread, _SyncQueue, enable_llm_debug,
                     logger_debug, print_colored)
from .executor import GenerationExecutor
from .postproc_worker import PostprocWorker
from .prompt_tail import PromptTailPolicy
from .result import GenerationResult, IterationResult

if TYPE_CHECKING:
    from ...executor.zmq_wire.control import ZmqControlClient
    from .frontend_postproc import FrontendPostprocPool
    from .zmq_wire import ProxyThinkingBudget

__all__ = [
    "GenerationExecutorProxy",
    "GenerationExecutorFrontendProxy",
]


class _RequestSendTimeoutError(TimeoutError):
    """Raised when a bounded request-queue send times out under backpressure."""


class OffloadNotReadyError(RuntimeError):
    """Request-scoped 503 when offloaded PostprocWorkers are not connected."""

    http_status = 503


class RequestQueueFullError(RuntimeError):
    """Request-scoped 503 when a bounded offload request writer is saturated."""

    http_status = 503


class _PrebuiltOffloadFrame:
    """Single-pickle authenticated frame for an unbatched bounded offload writer."""

    __slots__ = ("data", )

    def __init__(self, data: bytes) -> None:
        self.data = data


def _release_unsubmitted_request_exports(request: object) -> None:
    """Release local shared-tensor exports owned by a request rejected before send."""
    mm = getattr(request, "multimodal_params", None)
    dp = getattr(request, "disaggregated_params", None)
    if mm is None and dp is None:
        return
    try:
        from ..llm import _release_unsubmitted_exports
        _release_unsubmitted_exports(mm, dp)
    except Exception as exc:
        logger.warning(f"Failed to release exports for rejected request: {exc}")


class _RequestSender:
    """Batch a proxy's requests to the rank-0 worker on one background thread.

    Used only with ``TRTLLM_PROXY_BATCH_REQUESTS=1``. Callers pickle each
    request themselves and ``send`` the bytes, so a request is captured as it
    is when it is submitted, and one that cannot be pickled fails in its
    caller. The sender thread sends every payload queued since its previous
    send as one list in one HMAC-signed message, so a burst of requests costs
    the rank-0 worker one receive and one HMAC check instead of one per
    request; the worker then unpickles each payload. The thread starts on
    the first ``send``. From then on it is the only thread that writes to the
    request queue's socket, which is not thread-safe, and it also sends the
    worker's shutdown sentinel.

    With TLLM_ENGINE_PROTO_MODE=auto|strict, ``send`` also takes signed
    serve_engine.v1 frames (RawServeEngineFrame). Consecutive CLIENT_MESSAGE
    SubmitBatch frames sharing the same sub_tag are merged into a single signed
    SubmitBatch frame; other raw frames are sent individually in order with the
    pickled payloads around them.

    Trade-off: the sender thread must take the GIL before it can send. While
    the submitting thread keeps running Python, for example a busy
    trtllm-serve event loop, a lone request can wait up to the interpreter's
    switch interval (5 ms by default) before it is sent.
    """

    MAX_BATCH_SIZE = 1024

    def __init__(self,
                 request_queue: IpcQueue,
                 error_queue: Queue,
                 serve_engine_wire_mode: str = "off",
                 *,
                 batch_requests: bool = True,
                 max_pending: Optional[int] = None,
                 send_timeout_ms: Optional[int] = None,
                 on_send_timeout: Optional[Callable[[BaseException],
                                                    None]] = None,
                 bounded_offload: bool = False,
                 cancel_reserve: Optional[int] = None,
                 close_timeout_s: float = 4.0,
                 on_gen_disconnect: Optional[Callable[[], None]] = None):
        self._batch_requests = bool(batch_requests)
        self._batch_limit = self.MAX_BATCH_SIZE if batch_requests else 1
        self._request_queue = request_queue
        self._error_queue = error_queue
        self._serve_engine_wire_mode = serve_engine_wire_mode
        self._bounded_offload = bool(bounded_offload)
        self._max_pending = max_pending
        # Reserve an equal band of slots above ``max_pending`` for control/cancel
        # frames while still bounding total backlog under backpressure.
        self._max_total_pending: Optional[int] = (max_pending * 2 if max_pending
                                                  is not None else None)
        if self._bounded_offload:
            base_cap = max_pending if max_pending is not None else OFFLOAD_REMOTE_ZMQ_HWM
            self._cancel_reserve: Optional[int] = (
                cancel_reserve if cancel_reserve is not None else max(
                    base_cap * 2, OFFLOAD_REMOTE_ZMQ_HWM * 2))
        else:
            self._cancel_reserve = cancel_reserve
        self._close_timeout_s = float(close_timeout_s)
        self._on_gen_disconnect = on_gen_disconnect
        self._send_timeout_ms = send_timeout_ms
        self._on_send_timeout = on_send_timeout
        self._pending: collections.deque[Tuple[Union[bytes, RawServeEngineFrame,
                                                     _PrebuiltOffloadFrame],
                                               Optional[Callable[[], None]],
                                               Optional[object],
                                               bool]] = (collections.deque())
        self._pending_submissions = 0
        self._reserved_submissions = 0
        self._pending_keys: set[object] = set()
        self._cond = threading.Condition()
        self._closed = False
        self._submissions_closed = False
        self._send_sentinel = False
        # Set by the thread once it has drained the queue and will stop.
        self._stopping = False
        self._thread: Optional[threading.Thread] = None
        # Bound here because ``close`` can run from a finalizer during
        # interpreter teardown, when module globals may already be None.
        self._is_finalizing = sys.is_finalizing

    def close_submissions(self) -> None:
        """Stop accepting new generation submissions while keeping cancels open."""
        with self._cond:
            self._submissions_closed = True

    def try_reserve_submission(self) -> bool:
        """Atomically reserve one submission slot before admitting a request."""
        with self._cond:
            if self._closed or self._submissions_closed:
                return False
            if (self._max_pending is not None
                    and (self._pending_submissions + self._reserved_submissions)
                    >= self._max_pending):
                return False
            self._reserved_submissions += 1
            return True

    def release_reservation(self) -> None:
        """Release an unused submission slot reservation."""
        with self._cond:
            self._reserved_submissions = max(0, self._reserved_submissions - 1)

    @staticmethod
    def _invoke_on_drop(on_drop: Optional[Callable[[], None]]) -> None:
        if on_drop is None:
            return
        try:
            on_drop()
        except Exception as exc:
            logger.warning(
                f"_RequestSender on_drop cleanup callback failed: {exc}")

    def send(
        self,
        payload: Union[bytes, RawServeEngineFrame, _PrebuiltOffloadFrame],
        *,
        on_drop: Optional[Callable[[], None]] = None,
        is_submission: bool = False,
        dedup_key: Optional[object] = None,
        reserved_submission: bool = False,
    ) -> bool:
        """Queue a pickled request or a serve_engine.v1 frame for the worker.

        Payloads sent after ``close`` are dropped: the proxy is shutting down.
        When ``on_drop`` is supplied, it is called if the payload is rejected
        after ``close`` or fails to send on the background thread.

        Returns:
            True if queued for delivery, False if dropped because the sender is
            already closed.
        """
        with self._cond:
            if reserved_submission:
                self._reserved_submissions = max(0,
                                                 self._reserved_submissions - 1)
            if (dedup_key is not None and dedup_key in self._pending_keys
                    and not self._closed):
                duplicate = True
                dropped = False
            elif self._bounded_offload:
                pending_controls = len(
                    self._pending) - self._pending_submissions
                if (self._closed or (is_submission and self._submissions_closed)
                        or (is_submission and not reserved_submission
                            and self._max_pending is not None and
                            (self._pending_submissions +
                             self._reserved_submissions) >= self._max_pending)
                        or
                    (not is_submission and self._cancel_reserve is not None
                     and pending_controls >= self._cancel_reserve)):
                    duplicate = False
                    dropped = True
                else:
                    duplicate = False
                    dropped = False
            elif (self._closed or (is_submission and self._submissions_closed)
                  or (is_submission and self._max_pending is not None
                      and len(self._pending) >= self._max_pending)
                  or (not is_submission and self._max_total_pending is not None
                      and len(self._pending) >= self._max_total_pending)):
                duplicate = False
                dropped = True
            else:
                duplicate = False
                dropped = False

            if not duplicate and not dropped:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run,
                                                    daemon=True,
                                                    name="proxy_request_sender")
                    self._thread.start()
                self._pending.append(
                    (payload, on_drop, dedup_key, bool(is_submission)))
                if is_submission:
                    self._pending_submissions += 1
                if dedup_key is not None:
                    self._pending_keys.add(dedup_key)
                self._cond.notify()
        if duplicate:
            self._invoke_on_drop(on_drop)
            return True
        if dropped:
            self._invoke_on_drop(on_drop)
            return False
        return True

    def close(self,
              timeout: Optional[float] = None,
              *,
              send_sentinel: bool = False) -> bool:
        """Send everything queued, then stop the sender thread.

        With ``send_sentinel``, the thread also sends the worker's shutdown
        sentinel after the last payload, so the request queue keeps a single
        writer. Calls after the thread has stopped return at once. During
        interpreter finalization this returns without doing anything: the
        daemon thread can no longer run, the ZMQ context may be gone, and
        joining a thread there fails.

        Returns:
            Whether the caller still has to send the sentinel: true only if
            ``send_sentinel`` is set and the thread did not send it, because it
            never started or had already stopped.
        """
        if self._is_finalizing():
            return False
        with self._cond:
            self._closed = True
            thread = self._thread
            caller_sends_sentinel = send_sentinel and (thread is None
                                                       or self._stopping)
            self._send_sentinel = self._send_sentinel or send_sentinel
            self._cond.notify()
        if thread is not None:
            thread.join(timeout)
            if not thread.is_alive():
                with self._cond:
                    if self._thread is thread:
                        self._thread = None
        return caller_sends_sentinel

    def is_alive(self) -> bool:
        """Return whether the background sender thread is still running."""
        with self._cond:
            thread = self._thread
        return thread is not None and thread.is_alive()

    def _send_raw_bytes(self, data: bytes) -> None:
        if self._send_timeout_ms is None:
            self._request_queue.send_raw(data)
            return
        if not self._request_queue.send_raw_noblock(
                data, timeout_ms=self._send_timeout_ms):
            raise _RequestSendTimeoutError(
                f"Request send timed out after {self._send_timeout_ms} ms")

    def _abort_on_send_failure(
        self,
        exc: BaseException,
        failed_on_drops: List[Optional[Callable[[], None]]],
    ) -> None:
        for cb in failed_on_drops:
            self._invoke_on_drop(cb)
        with self._cond:
            self._closed = True
            self._stopping = True
            leftover = list(self._pending)
            self._pending.clear()
            self._pending_submissions = 0
            self._pending_keys.clear()
        for _, cb, _, _ in leftover:
            self._invoke_on_drop(cb)
        self._error_queue.put_nowait(exc)
        if self._on_send_timeout is not None:
            try:
                self._on_send_timeout(exc)
            except Exception as cb_exc:
                logger.warning(
                    f"_RequestSender send-failure callback failed: {cb_exc}")

    def _send_bounded_offload_raw(self, data: bytes,
                                  mon: Optional[zmq.Socket]) -> bool:
        """Send one signed frame to GEN without stalling shutdown past its deadline."""
        close_deadline: Optional[float] = None
        while True:
            if mon is not None and self._on_gen_disconnect is not None:
                for ev, _val in poll_zmq_monitor_events(mon):
                    if ev == zmq.EVENT_DISCONNECTED:
                        try:
                            self._on_gen_disconnect()
                        except Exception:
                            pass
            if self._request_queue.send_raw_noblock(data, timeout_ms=50):
                return True
            with self._cond:
                is_closed = self._closed
            if is_closed:
                if close_deadline is None:
                    close_deadline = time.monotonic() + self._close_timeout_s
                if time.monotonic() >= close_deadline:
                    return False

    def _run(self) -> None:
        mon: Optional[zmq.Socket] = None
        if self._bounded_offload:
            try:
                self._request_queue.setup_lazily()
                get_mon = getattr(self._request_queue, "get_monitor_socket",
                                  None)
                sock = getattr(self._request_queue, "socket", None)
                if self._on_gen_disconnect is not None:
                    if callable(get_mon):
                        mon = get_mon(zmq.EVENT_DISCONNECTED)
                    elif sock is not None:
                        mon = sock.get_monitor_socket(zmq.EVENT_DISCONNECTED)
            except Exception:
                mon = None
        send_sentinel = False
        drain_timed_out = False
        try:
            while True:
                if mon is not None and self._on_gen_disconnect is not None:
                    for ev, _val in poll_zmq_monitor_events(mon):
                        if ev == zmq.EVENT_DISCONNECTED:
                            try:
                                self._on_gen_disconnect()
                            except Exception:
                                pass
                with self._cond:
                    while not self._pending and not self._closed:
                        self._cond.wait(
                            timeout=0.05 if mon is not None else None)
                        if mon is not None and not self._pending:
                            break
                    if not self._pending:
                        if not self._closed:
                            continue
                        self._stopping = True
                        send_sentinel = self._send_sentinel
                        break
                    raw_frames: List[RawServeEngineFrame] = []
                    raw_on_drops: List[Optional[Callable[[], None]]] = []
                    prebuilt_frames: List[_PrebuiltOffloadFrame] = []
                    prebuilt_on_drops: List[Optional[Callable[[], None]]] = []
                    batch: List[bytes] = []
                    batch_on_drops: List[Callable[[], None]] = []
                    head = self._pending[0][0]
                    if isinstance(head, RawServeEngineFrame):
                        while (self._pending
                               and len(raw_frames) < self._batch_limit
                               and isinstance(self._pending[0][0],
                                              RawServeEngineFrame)):
                            item_frame, item_on_drop, item_key, item_is_sub = (
                                self._pending.popleft())
                            if item_is_sub:
                                self._pending_submissions = max(
                                    0, self._pending_submissions - 1)
                            if item_key is not None:
                                self._pending_keys.discard(item_key)
                            raw_frames.append(item_frame)
                            raw_on_drops.append(item_on_drop)
                    elif isinstance(head, _PrebuiltOffloadFrame):
                        item_frame, item_on_drop, item_key, item_is_sub = (
                            self._pending.popleft())
                        if item_is_sub:
                            self._pending_submissions = max(
                                0, self._pending_submissions - 1)
                        if item_key is not None:
                            self._pending_keys.discard(item_key)
                        prebuilt_frames.append(item_frame)
                        prebuilt_on_drops.append(item_on_drop)
                    else:
                        while (self._pending and len(batch) < self._batch_limit
                               and not isinstance(self._pending[0][0],
                                                  (RawServeEngineFrame,
                                                   _PrebuiltOffloadFrame))):
                            item_payload, item_on_drop, item_key, item_is_sub = (
                                self._pending.popleft())
                            if item_is_sub:
                                self._pending_submissions = max(
                                    0, self._pending_submissions - 1)
                            if item_key is not None:
                                self._pending_keys.discard(item_key)
                            batch.append(item_payload)
                            if item_on_drop is not None:
                                batch_on_drops.append(item_on_drop)
                if raw_frames:
                    merged_data: Optional[bytes] = None
                    if len(raw_frames) > 1:
                        zmq_q = getattr(self._request_queue, "queue",
                                        self._request_queue)
                        hmac_key = getattr(zmq_q, "hmac_key", None)
                        if hmac_key:
                            from .zmq_wire import merge_raw_submit_frames
                            try:
                                merged_data = merge_raw_submit_frames(
                                    raw_frames, hmac_key)
                            except Exception as merge_exc:
                                logger.warning(
                                    "Failed to merge serve_engine.v1 SubmitBatch "
                                    f"frames; sending individually: {merge_exc}"
                                )
                                merged_data = None
                    if merged_data is not None:
                        try:
                            self._send_raw_bytes(merged_data)
                        except TimeoutError as e:
                            self._abort_on_send_failure(e, raw_on_drops)
                            return
                        except Exception as e:
                            if self._on_send_timeout is not None:
                                self._abort_on_send_failure(e, raw_on_drops)
                                return
                            for cb in raw_on_drops:
                                self._invoke_on_drop(cb)
                            self._error_queue.put_nowait(e)
                    else:
                        for idx, frame in enumerate(raw_frames):
                            try:
                                self._send_raw_bytes(frame.data)
                            except TimeoutError as e:
                                self._abort_on_send_failure(
                                    e, raw_on_drops[idx:])
                                return
                            except Exception as e:
                                if self._on_send_timeout is not None:
                                    self._abort_on_send_failure(
                                        e, raw_on_drops[idx:])
                                    return
                                self._invoke_on_drop(raw_on_drops[idx])
                                self._error_queue.put_nowait(e)
                elif prebuilt_frames:
                    try:
                        sent_ok = self._send_bounded_offload_raw(
                            prebuilt_frames[0].data, mon)
                    except Exception as e:
                        for cb in prebuilt_on_drops:
                            self._invoke_on_drop(cb)
                        self._error_queue.put_nowait(e)
                        return
                    if not sent_ok:
                        drain_timed_out = True
                        for cb in prebuilt_on_drops:
                            self._invoke_on_drop(cb)
                        with self._cond:
                            self._stopping = True
                            leftover = list(self._pending)
                            self._pending.clear()
                            self._pending_submissions = 0
                            self._pending_keys.clear()
                        for _, cb, _, _ in leftover:
                            self._invoke_on_drop(cb)
                        logger.warning(
                            "Bounded offload request sender timed out draining "
                            f"queued frames during shutdown ({len(leftover) + 1} dropped)"
                        )
                        return
                elif self._bounded_offload:
                    try:
                        raw_batch = self._request_queue._prepare_data(batch)
                        sent_ok = self._send_bounded_offload_raw(raw_batch, mon)
                    except Exception as e:
                        for cb in batch_on_drops:
                            self._invoke_on_drop(cb)
                        self._error_queue.put_nowait(e)
                        return
                    if not sent_ok:
                        drain_timed_out = True
                        for cb in batch_on_drops:
                            self._invoke_on_drop(cb)
                        with self._cond:
                            self._stopping = True
                            leftover = list(self._pending)
                            self._pending.clear()
                            self._pending_submissions = 0
                            self._pending_keys.clear()
                        for _, cb, _, _ in leftover:
                            self._invoke_on_drop(cb)
                        logger.warning(
                            "Bounded offload request sender timed out draining "
                            f"batched frames during shutdown ({len(leftover) + 1} dropped)"
                        )
                        return
                else:
                    try:
                        self._request_queue.put(batch)
                    except Exception as e:
                        if self._on_send_timeout is not None:
                            self._abort_on_send_failure(e, batch_on_drops)
                            return
                        for cb in batch_on_drops:
                            self._invoke_on_drop(cb)
                        # The payloads are already serialized, so this is a transport
                        # error, which the proxy treats as fatal.
                        self._error_queue.put_nowait(e)
            if send_sentinel and not drain_timed_out:
                # A bare None, not a batch: the worker stops at a top-level None.
                try:
                    _send_shutdown_sentinel(self._request_queue,
                                            self._serve_engine_wire_mode)
                except Exception as e:
                    self._error_queue.put_nowait(e)
        finally:
            if mon is not None:
                try:
                    sock = getattr(self._request_queue, "socket", None)
                    if sock is not None:
                        sock.disable_monitor()
                except Exception:
                    pass
                try:
                    mon.close(linger=0)
                except Exception:
                    pass


def _send_shutdown_sentinel(request_queue: IpcQueue,
                            serve_engine_wire_mode: str) -> None:
    """Tell the rank-0 worker to stop reading requests."""
    if serve_engine_wire_mode == "off":
        request_queue.put_noblock(None, retry=4)
        return
    from ...executor.zmq_wire.worker_bridge import (
        dump_wire_stats_if_configured, send_shutdown_sentinel)
    try:
        delivered = send_shutdown_sentinel(
            request_queue, strict=(serve_engine_wire_mode == "strict"))
    finally:
        dump_wire_stats_if_configured()
    if not delivered:
        logger.warning(
            "Failed to deliver serve_engine.v1 shutdown sentinel on request "
            "queue; rank-0 worker may have already exited")
        return


def _create_request_sender(
    request_queue: IpcQueue,
    error_queue: Queue,
    serve_engine_wire_mode: str = "off",
    *,
    frontend_postproc: bool = False,
    max_pending: Optional[int] = None,
    send_timeout_ms: Optional[int] = None,
    on_send_timeout: Optional[Callable[[BaseException], None]] = None,
    bounded_offload: bool = False,
    cancel_reserve: Optional[int] = None,
    on_gen_disconnect: Optional[Callable[[], None]] = None,
) -> Optional[_RequestSender]:
    """Use one writer for batching, frontend postprocessing, strict-mode, and bounded offload."""
    batch_requests = os.getenv("TRTLLM_PROXY_BATCH_REQUESTS", "0") == "1"
    if not (batch_requests or frontend_postproc
            or serve_engine_wire_mode == "strict" or bounded_offload):
        return None
    return _RequestSender(request_queue,
                          error_queue,
                          serve_engine_wire_mode,
                          batch_requests=batch_requests,
                          max_pending=max_pending,
                          send_timeout_ms=send_timeout_ms,
                          on_send_timeout=on_send_timeout,
                          bounded_offload=bounded_offload,
                          cancel_reserve=cancel_reserve,
                          on_gen_disconnect=on_gen_disconnect)


def _serve_engine_postproc_config(
    config: PostprocWorkerConfig, serve_engine_wire_mode: str
) -> tuple[PostprocWorkerConfig, PostprocWorkerConfig]:
    """Keep wire-mode postprocessing on the frontend."""
    if serve_engine_wire_mode != "off" and config.enabled:
        return config, replace(config, num_postprocess_workers=0)
    return config, config


def _validate_serve_engine_prompt_tail(
        prompt_tail_tokens: Optional[int], serve_engine_wire_mode: str,
        peer_protocol_minor: Optional[int]) -> None:
    """Require a v1.2 peer for prompt-tail trimming in strict mode."""
    if (serve_engine_wire_mode == "strict" and prompt_tail_tokens
            and (peer_protocol_minor is None or peer_protocol_minor < 2)):
        raise ValueError(
            "gen_prompt_tail_tokens in strict mode requires protocol v1.2")


class GenerationExecutorProxy(GenerationExecutor):
    READY_SIGNAL = b"READY"
    WORKER_PROCESS_IDENTITIES_SIGNAL = b"WORKER_PROCESS_IDENTITIES"
    # Owns writes when the dispatcher can send requests or batching is enabled.
    _request_sender: Optional[_RequestSender] = None
    # Total wait for the worker futures in an orderly shutdown. Generous
    # enough for the teardown of a large engine.
    _WORKER_SHUTDOWN_TIMEOUT_S = 180.0
    _RESULT_RECV_TIMEOUT_S = 0.5
    _DISPATCH_DRAIN_TIMEOUT_S = 5.0
    _DISPATCH_STOP_TIMEOUT_S = 5.0
    # Set from gen_prompt_tail_tokens; None sends full prompts.
    _prompt_tail: Optional[PromptTailPolicy] = None
    # TLLM_ENGINE_PROTO_MODE mode, read once in __init__.
    _serve_engine_wire_mode: str = "off"
    # Frontend lane id (0 for the launcher proxy; 1..N-1 for attached frontends).
    _frontend_id: int = 0
    # Per-instance wire sequence tracking key (None for bare __new__() test instances).
    _wire_session_key: object = None
    # Per-engine response SHM token published by rank 0 in READY (swept on safe teardown).
    _worker_response_shm_token: Optional[str] = None
    # Set True if the OS process monitor observed rank 0 exit.
    _rank0_process_dead: bool = False
    # Handles whose per-row decode error was already logged (cleared on completion).
    _wire_decode_logged_handles: Optional[set[int]] = None
    # Deferred shutdown sentinel send error recorded in pre_shutdown() and
    # raised at the end of shutdown() after full resource teardown completes.
    _shutdown_sentinel_error: Optional[BaseException] = None
    doing_shutdown: bool = False
    _frontend_postproc_pool: Optional["FrontendPostprocPool"] = None
    _proto_control_client: Optional["ZmqControlClient"] = None
    _proto_admin_client: Optional["ZmqControlClient"] = None
    peer_protocol_minor: Optional[int] = None
    _engine_max_seq_len: Optional[int] = None
    _engine_cp_size: int = 1
    _engine_max_seq_len_counts_whole_sequence: bool = False
    _FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S = 5.0

    def __init__(
        self,
        worker_kwargs: dict,
        model_world_size: int = 1,
        mpi_session: Optional[MpiSession] = None,
        *,
        worker_cls: type = GenerationExecutorWorker,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        offload_frontend_config: Optional[dict] = None,
    ) -> None:
        # Set first: __del__ -> shutdown() reads these even if __init__ raises.
        self.workers_started = False
        self._request_sender = None
        self._multi_frontend_ipc_dir: Optional[str] = None
        self._worker_response_shm_token: Optional[str] = None
        self._rank0_process_dead: bool = False
        self._wire_decode_logged_handles: set[int] = set()
        self._shutdown_sentinel_error: Optional[BaseException] = None
        proxy_start = time.perf_counter()
        logger.info(f"[startup][pid={os.getpid()}] executor_proxy: start")
        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )
        self._serve_engine_wire_mode = get_zmq_wire_mode()
        if offload_frontend_config is not None and self._serve_engine_wire_mode != "off":
            raise ValueError(
                "offload_generation_frontend=True is incompatible with "
                f"TLLM_ENGINE_PROTO_MODE={self._serve_engine_wire_mode!r}; "
                "set TLLM_ENGINE_PROTO_MODE=off.")
        self._wire_session_key = object()
        if self._serve_engine_wire_mode != "off":
            from .zmq_wire import reset_proxy_wire_state
            reset_proxy_wire_state(0, session_key=self._wire_session_key)
        postproc_worker_config, worker_postproc_config = _serve_engine_postproc_config(
            postproc_worker_config, self._serve_engine_wire_mode)
        _llm_args = worker_kwargs.get("llm_args", None)
        prompt_tail = (_llm_args.gen_prompt_tail_tokens if isinstance(
            _llm_args, TorchLlmArgs) else None)
        self._engine_max_seq_len = getattr(_llm_args, "max_seq_len", None)
        _parallel_config = getattr(_llm_args, "parallel_config", None)
        self._engine_cp_size = (getattr(_parallel_config, "cp_size", None)
                                or getattr(_llm_args, "context_parallel_size",
                                           None) or 1)
        _cp_config = (getattr(_parallel_config, "cp_config", None)
                      or getattr(_llm_args, "cp_config", None))
        _cp_type = (_cp_config.get("cp_type") if isinstance(_cp_config, dict)
                    else getattr(_cp_config, "cp_type", None))
        _cp_name = getattr(_cp_type, "name", str(_cp_type)).upper()
        _kv_cache_config = getattr(_llm_args, "kv_cache_config", None)
        self._engine_max_seq_len_counts_whole_sequence = bool(
            self._engine_cp_size > 1
            and (_cp_name == "ULYSSES" or (_cp_name == "HELIX" and getattr(
                _kv_cache_config, "use_kv_cache_manager_v2", None) is True)))
        super().__init__(
            num_postprocess_workers=postproc_worker_config.
            num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_worker_config.
            postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor,
        )

        if self._serve_engine_wire_mode != "off":
            self._configure_frontend_postproc(postproc_worker_config)
        self.worker_cls = worker_cls
        self._admission_lock = threading.Lock()

        mpi_process_pre_spawned: bool = get_spawn_proxy_process_env()
        self._owns_mpi_session = mpi_session is None

        with _StartupTimer("mpi_session_setup"):
            if mpi_session is None:
                if mpi_process_pre_spawned:
                    logger_debug('create comm session ...\n', "yellow")
                    self.mpi_session = create_mpi_comm_session(model_world_size)
                else:
                    logger_debug('create pool session ...\n', "yellow")
                    self.mpi_session = MpiPoolSession(
                        n_workers=model_world_size)
            else:
                # submit() launches one worker task per pool worker, so an
                # external session must match the model's world size exactly;
                # fail loudly instead of starting the wrong number of executors.
                validate_session_world_size(mpi_session, model_world_size)
                logger_debug('using external mpi session ...\n', "yellow")
                self.mpi_session = mpi_session

        if isinstance(self.mpi_session,
                      (MpiCommSession, RemoteMpiCommSessionClient)):
            print_colored(
                f"rank {mpi_rank()} using MpiCommSession to bind to external MPI processes\n",
                "yellow")
        else:
            print_colored(
                f"rank {mpi_rank()} using MpiPoolSession to spawn MPI processes\n",
                "yellow")

        self._results: Dict[int, GenerationResult] = {}
        self._thinking_requests: dict[int, ProxyThinkingBudget] = {}
        self._thinking_lock = threading.Lock()
        # Sticky engine-dead flag: once a worker death is recorded, pending and
        # new requests fail fast with EngineDeadError instead of blocking on a
        # response queue whose producer is gone.
        self._engine_dead = False
        self._worker_confirmed_dead = False

        self.model_world_size = model_world_size

        from ..._torch.pyexecutor.forward_hot_reload import \
            propagate_startup_environment
        if _llm_args is not None:
            worker_kwargs = dict(
                worker_kwargs,
                llm_args=propagate_startup_environment(_llm_args,
                                                       copy_args=True),
            )
        self.garbage_collection_gen0_threshold = _llm_args.garbage_collection_gen0_threshold if _llm_args is not None else None
        self._enable_resource_governor = bool(
            getattr(_llm_args, "enable_resource_governor", False))
        if prompt_tail:
            self._prompt_tail = PromptTailPolicy(prompt_tail)
            logger.info(f"prompt tail trimming on, tail={prompt_tail}")

        # Multi-frontend serving: this launcher proxy owns the shared ipc
        # dir + HMAC key for the per-frontend endpoints (_setup_queues);
        # trtllm-serve hands them to the attached frontends via
        # multi_frontend_attach_info().
        self._num_frontends = (_llm_args.num_serve_frontends
                               if _llm_args is not None else 1)
        self._multi_frontend_hmac: Optional[bytes] = None
        if self._num_frontends > 1:
            if self._enable_resource_governor:
                raise ValueError(
                    "Multi-frontend serving does not support "
                    "enable_resource_governor: the resource-governor signal "
                    "only reaches the launcher frontend.")
            self._multi_frontend_ipc_dir = tempfile.mkdtemp(
                prefix="trtllm_frontends_")
            self._multi_frontend_hmac = os.urandom(32)

        self._offload_cfg: Optional[OffloadWorkerConfig] = None
        self._offload_ready_ep: Optional[dict] = None
        self._offload_attach: Optional[dict] = None
        self._offload_result_monitor: Optional[zmq.Socket] = None
        self._offload_result_peer_fds: set[int] = set()
        self._offload_result_had_peer: bool = False
        self._offload_result_saw_disconnect: bool = False
        self._offload_ready_lock: threading.Lock = threading.Lock()
        self._offload_ready_cached: bool = False
        self._offload_ready_checked_at: float = 0.0
        self._offload_ready_ttl_s: float = 0.25
        self._offload_session_nonce: Optional[str] = None
        self._offload_expected_ppw: int = 0
        self._is_remote_offload_frontend: bool = False
        self._uses_direct_meta_coordinator: bool = False
        self._direct_ppw_meta_queues: Optional[List[IpcQueue]] = None
        self._direct_meta_coordinator: Optional[
            _DirectMetaGrantCoordinator] = None
        self._direct_ppw_meta_lock: threading.Lock = threading.Lock()
        if offload_frontend_config and self._num_frontends > 1:
            if self._serve_engine_wire_mode != "off":
                self._cleanup_multi_frontend_ipc_dir()
                raise ValueError(
                    "Offloaded generation frontends are unsupported with "
                    f"TLLM_ENGINE_PROTO_MODE={self._serve_engine_wire_mode!r}; "
                    "set TLLM_ENGINE_PROTO_MODE=off.")
            if (not worker_postproc_config.enabled
                    or not offload_frontend_config.get("auth_key")):
                self._cleanup_multi_frontend_ipc_dir()
                raise ValueError(
                    "Offloaded generation frontends require num_postprocess_workers > 0 "
                    "and internal_request_auth_key.")
            raw_auth = offload_frontend_config["auth_key"]
            auth_b = raw_auth.encode("utf-8") if isinstance(
                raw_auth, str) else bytes(raw_auth)
            nonce = secrets.token_hex(16)
            raw_bind_host = offload_frontend_config.get("bind_host")
            bind_iface = offload_frontend_config.get("bind_interface")
            allow_lo = bool(offload_frontend_config.get("allow_loopback", True))
            static_gen_host = offload_frontend_config.get("static_gen_host")
            require_local = bool(
                offload_frontend_config.get("require_local_bind", not allow_lo))
            eff_bind_host = raw_bind_host
            if not allow_lo and isinstance(eff_bind_host, str):
                h_norm = eff_bind_host.strip().lower().strip("[]").rstrip(".")
                if h_norm in ("localhost", "::1") or h_norm.startswith("127."):
                    eff_bind_host = None
            ip = resolve_offload_bind_ip(
                bind_host=eff_bind_host,
                interface=bind_iface,
                allow_loopback=allow_lo,
                fallback_bind_host=static_gen_host,
                require_local_bind=require_local,
            )
            keys = derive_offload_keys(
                auth_b, nonce, worker_postproc_config.num_postprocess_workers)
            assert self._multi_frontend_ipc_dir is not None
            self._offload_cfg = OffloadWorkerConfig(
                endpoints_path=os.path.join(self._multi_frontend_ipc_dir,
                                            "offnode_endpoints.json"),
                direct_ppw_endpoints_file=os.path.join(
                    offload_frontend_config["dir"], ".offnode_ppw_direct.json"),
                bind_ip=ip,
                session_nonce=nonce,
                auth_key=auth_b,
                direct_ppw_hmac=keys.direct_ppw,
                ppw_feedin_hmacs=keys.ppw_feedins,
                deployment_id=offload_frontend_config.get("deployment_id"),
            )
            self._multi_frontend_hmac, self.hmac_key = keys.frontend, keys.rpc
            self.rpc_addr = f"tcp://{ip}:*"
            assert_non_wildcard_tcp_endpoint(self.rpc_addr)
        else:
            self.rpc_addr = get_unique_ipc_addr()
            self.hmac_key = os.urandom(32)

        worker_kwargs = dict(**worker_kwargs,
                             worker_queues=self._setup_queues(),
                             postproc_worker_config=worker_postproc_config,
                             is_llm_executor=False,
                             rpc_addr=self.rpc_addr,
                             hmac_key=self.hmac_key)

        self._control_addr = None
        if self._serve_engine_wire_mode != "off":
            self._control_addr = get_unique_ipc_addr()
            worker_kwargs["control_addr"] = self._control_addr

        if "log_level" not in worker_kwargs:
            worker_kwargs["log_level"] = logger.level

        self.dispatch_result_thread: Optional[ManagedThread] = None
        self.rpc_client: Optional[RPCClient] = None
        self._worker_process_monitor = WorkerProcessMonitor()
        logger.info(
            f"[startup][pid={os.getpid()}] executor_proxy/pre_worker_setup: "
            f"done in {time.perf_counter() - proxy_start:.3f}s (includes mpi_session_setup)"
        )
        self._start_executor_workers(worker_kwargs)
        logger.info(
            f"[startup][pid={os.getpid()}] executor_proxy/workers_ready: "
            f"elapsed={time.perf_counter() - proxy_start:.3f}s")

        if self._offload_cfg is not None:
            ep: dict = {}
            if isinstance(self._offload_ready_ep, dict):
                ep = self._offload_ready_ep
            else:
                try:
                    with open(self._offload_cfg.endpoints_path,
                              "r",
                              encoding="utf-8") as ep_handle:
                        ep = json.load(ep_handle)
                except (OSError, json.JSONDecodeError) as exc:
                    self._fail_initialization(
                        RuntimeError(
                            f"Failed to read offload endpoints: {exc}"), exc)
            missing_keys = [
                k for k in ("request_addr", "rpc_addr", "ppw_feedin_addrs")
                if not ep.get(k)
            ]
            if missing_keys:
                self._fail_initialization(
                    RuntimeError(
                        f"Incomplete offload READY endpoints; missing {missing_keys}"
                    ))
            self.rpc_addr = ep["rpc_addr"]
            self._offload_attach = {
                "mode":
                "classic",
                "offnode":
                True,
                "gen_ip":
                self._offload_cfg.bind_ip,
                "request_addr":
                ep["request_addr"],
                "launcher_result_addr":
                self.result_queue.address[0],
                "ppw_feedin_addrs":
                list(ep["ppw_feedin_addrs"]),
                "direct_postproc_active":
                bool(ep.get("direct_postproc_active", False)),
                "num_frontends":
                self._num_frontends,
                "model_world_size":
                self.model_world_size,
                "rpc_addr":
                self.rpc_addr,
                "prompt_tail_tokens":
                self._prompt_tail.tail if self._prompt_tail is not None else 0,
            }
            self._offload_session_nonce = self._offload_cfg.session_nonce
            self._offload_expected_ppw = len(ep["ppw_feedin_addrs"])
            self.request_queue = IpcQueue(
                (ep["request_addr"], self._multi_frontend_hmac),
                is_server=False,
                socket_type=zmq.PUSH,
                socket_options={
                    zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                    **offload_tcp_keepalive_socket_options(),
                },
                name="proxy_request_queue",
                **self._serve_engine_queue_kwargs())
            self._request_sender = _create_request_sender(
                self.request_queue,
                self._error_queue,
                self._serve_engine_wire_mode,
                max_pending=OFFLOAD_REMOTE_ZMQ_HWM,
                bounded_offload=True)

        # Create RPC client after workers are started (worker starts RPC server)
        self.rpc_client = RPCClient(
            self.rpc_addr,
            hmac_key=self.hmac_key,
            force_router=bool(self._offload_cfg is not None))
        try:
            if self._control_addr is not None:
                self._connect_control(self._control_addr, self.hmac_key)
            _validate_serve_engine_prompt_tail(prompt_tail,
                                               self._serve_engine_wire_mode,
                                               self.peer_protocol_minor)
        except (StrictProtoWireError, ValueError):
            try:
                self.shutdown()
            except Exception as exc:  # noqa: BLE001 - preserve the negotiation error
                logger.error(
                    f"Shutdown after control negotiation failed: {exc}")
            raise

        # Event used to wake the error monitor thread for a clean shutdown
        # instead of polling with sleep loops.
        self._shutdown_event = threading.Event()

        # Start a background thread that monitors for fatal errors (e.g. MPI
        # worker crash) and triggers shutdown even when no health checks or
        # generate() calls are in flight.
        self._error_monitor_thread = threading.Thread(
            target=self._error_monitor_loop,
            daemon=True,
            name="proxy_error_monitor")
        self._error_monitor_thread.start()

        # Single-thread executor that owns *all* profile-control IPC traffic
        # (``request_queue.put`` for StartProfile/StopProfile and
        # ``profile_ack_queue.get`` for the matching ack). Pinning these
        # ZMQ socket operations to one owning thread is required because:
        #
        #   * pyzmq sockets are not thread-safe; concurrent access from
        #     multiple threads — even one writer + one reader — is undefined
        #     behavior in libzmq.
        #   * The HTTP handler reaches us through ``asyncio.to_thread``,
        #     which does not pin to the same worker thread between calls,
        #     so back-to-back ``/start_profile`` and ``/stop_profile``
        #     could otherwise touch ``profile_ack_queue`` from two
        #     different threads.
        #
        # The HTTP handler still blocks on a Future returned by this
        # executor, so the synchronous "chrome trace is on disk by the
        # time /stop_profile returns 200" contract is preserved without
        # any ZMQ socket op leaking into the FastAPI thread pool.
        #
        # NOTE: ``request_queue`` is also written from ``submit()`` /
        # ``abort_request()`` on user-caller threads — that pre-existing
        # cross-thread access is out of scope for this change. The fix
        # here narrowly targets the new profile-control path.
        # With TRTLLM_PROXY_BATCH_REQUESTS=1, the ``_request_sender`` thread
        # writes the queue instead once it has started, shutdown sentinel
        # included.
        self._profile_control_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="proxy_profile_control")

        # MPI registers its joiner using threading._register_atexit if possible.
        # These functions run before atexit.register, so to avoid deadlock,
        # we have to notify workers to exit before MPI starts to wait them.
        try:
            threading._register_atexit(  # type: ignore[attr-defined]
                self.pre_shutdown)
        except AttributeError:
            atexit.register(self.pre_shutdown)

    def _configure_frontend_postproc(self,
                                     config: PostprocWorkerConfig) -> None:
        self.postproc_config = config
        self.num_postprocess_workers = config.num_postprocess_workers
        if config.enabled:
            from .frontend_postproc import FrontendPostprocPool
            self._frontend_postproc_pool = FrontendPostprocPool(config)

    def _connect_control(self, addr: str, hmac_key: bytes) -> None:
        from google.protobuf.message import DecodeError

        from ...contracts.engine.v1.bindings import PROTOCOL_MAJOR, control_pb2
        from ...executor.zmq_wire.control import ControlMethod, ZmqControlClient
        from ...executor.zmq_wire.transport import ServeEngineZmqError

        self._proto_control_client = ZmqControlClient(addr, hmac_key)
        # Without a confirmed handshake, restrict requests to the baseline.
        self.peer_protocol_minor = 1
        try:
            info = self._proto_control_client.call(ControlMethod.GET_INFO,
                                                   control_pb2.GetInfoRequest(),
                                                   timeout=1.0)
        except (OSError, RequestError, ServeEngineZmqError, DecodeError,
                zmq.ZMQError) as exc:
            self._proto_control_client.close()
            self._proto_control_client = None
            logger.warning(
                f"Unable to negotiate engine control protocol: {exc}")
            return
        assert isinstance(info, control_pb2.GetInfoResponse)
        if info.server.version.major != PROTOCOL_MAJOR:
            self._proto_control_client.close()
            self._proto_control_client = None
            raise StrictProtoWireError(
                f"Unsupported engine protocol major {info.server.version.major}"
            )
        # The client serializes round trips on its DEALER socket. Keep admin
        # round trips from blocking read-only RPCs in this frontend as well.
        self._proto_admin_client = ZmqControlClient(addr, hmac_key)
        self.peer_protocol_minor = info.server.version.minor
        if info.capabilities.model.max_seq_len:
            self._engine_max_seq_len = info.capabilities.model.max_seq_len
        if info.capabilities.parallel.cp:
            self._engine_cp_size = info.capabilities.parallel.cp

    def _close_frontend_services(self,
                                 error: Optional[EngineDeadError] = None
                                 ) -> None:
        pool = self._frontend_postproc_pool
        if pool is not None:
            if error is None:
                error = EngineDeadError(RuntimeError("Frontend shut down"))
            pool.shutdown(timeout=self._FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S,
                          error=error)
            # Requests with no responses yet never reached the pool.
            self._fail_results_once(list(self._results.values()),
                                    error,
                                    use_postproc_pool=True)
            self._frontend_postproc_pool = None
        if self._proto_admin_client is not None:
            self._proto_admin_client.close()
            self._proto_admin_client = None
        if self._proto_control_client is not None:
            self._proto_control_client.close()
            self._proto_control_client = None

    def _retire_postprocessed_result(self, client_id: int,
                                     result: GenerationResult) -> None:
        lock = getattr(self, "_thinking_lock", None)
        if lock is not None:
            with lock:
                thinking = self._thinking_requests.pop(client_id, None)
                active_id = (thinking.active_id
                             if thinking is not None else client_id)
                if self._results.get(active_id) is result:
                    self._results.pop(active_id, None)
                    if self._wire_decode_logged_handles is not None:
                        self._wire_decode_logged_handles.discard(active_id)
        elif self._results.get(client_id) is result:
            self._results.pop(client_id, None)
            if self._wire_decode_logged_handles is not None:
                self._wire_decode_logged_handles.discard(client_id)

    def _check_mpi_futures(self) -> bool:
        """Check if any MPI worker future has completed (crashed/exited).

        If a dead worker is found, records the fatal error and calls
        ``pre_shutdown()``.

        Returns:
            True if a dead worker was detected.
        """
        if not hasattr(self, 'mpi_futures') or not self.mpi_futures:
            return False
        for f in self.mpi_futures:
            if f.done():
                exc = f.exception() if not f.cancelled() else None
                error = exc or RuntimeError("MPI worker exited unexpectedly")
                self._set_fatal_error(error)
                if not self.doing_shutdown:
                    self.pre_shutdown()
                return True
        return False

    def _check_mpi_workers(self) -> bool:
        """Check OS process handles and MPI futures for worker death."""
        dead_worker = self._worker_process_monitor.find_dead_worker()
        if dead_worker is not None:
            if dead_worker.rank == 0:
                self._rank0_process_dead = True
            self._set_fatal_error(
                RuntimeError("MPI worker rank "
                             f"{dead_worker.rank} (pid {dead_worker.pid}) "
                             "exited unexpectedly"))
            if not self.doing_shutdown:
                self.pre_shutdown()
            return True
        return self._check_mpi_futures()

    def _drain_error_queue(self) -> bool:
        """Drain all queued errors, skipping per-request errors.

        Sets ``_fatal_error`` and calls ``pre_shutdown()`` on the first
        system-level error found.

        Returns:
            True if any items were drained from the queue.
        """
        drained = False
        while True:
            try:
                e = self._error_queue.get_nowait()
                self._error_queue.task_done()
                drained = True
                if isinstance(e, (str, RequestError)):
                    continue
                self._set_fatal_error(e)
                if not self.doing_shutdown:
                    self.pre_shutdown()
                break
            except Empty:
                break
        return drained

    def check_health(self) -> bool:
        """Check executor health including MPI worker liveness.

        Inlines the base ``check_health()`` logic instead of calling
        ``super().check_health()`` so that fatal queue items trigger
        ``pre_shutdown()`` (non-blocking) rather than ``shutdown()``
        (which blocks on ``f.result()`` for surviving MPI workers).

        Returns:
            True if the executor and all MPI workers are healthy.
        """
        if self.doing_shutdown or self._fatal_error is not None:
            return False

        if self._drain_error_queue():
            return self._fatal_error is None and not self.doing_shutdown

        if self._check_mpi_workers():
            return False

        return True

    @property
    def engine_dead(self) -> bool:
        """Whether the engine is known dead (a worker died or a fatal error was recorded).

        ``_mark_engine_dead`` can set the sticky flag before the fatal error
        is recorded, so check both.
        """
        return self._engine_dead or self._fatal_error is not None

    def _handle_send_timeout(self, error: BaseException) -> None:
        """Fail pending requests on bounded send timeout without unlinking live SHM.

        Unsent frames have already had their ``on_drop`` callbacks invoked by
        ``_RequestSender``. Earlier frames already accepted by ZMQ may still be
        read by a backpressured worker, so pending SHM cleanup waits until the
        worker is actually confirmed dead.
        """
        self._set_fatal_error(error, unlink_pending_shm=False)

    def _set_fatal_error(self,
                         error: BaseException,
                         *,
                         unlink_pending_shm: Optional[bool] = None) -> None:
        """Record the fatal error, then unblock every pending request.

        Extends the base behavior so that the instant a worker death is
        recorded (from the error monitor, a health check, or a crashed future),
        all pending GenerationResults fail fast with EngineDeadError rather than
        blocking forever on a response queue whose producer is gone.
        """
        if unlink_pending_shm is None:
            unlink_pending_shm = (
                not getattr(self, "_is_supervised", False)
                and not isinstance(error, _RequestSendTimeoutError))
        super()._set_fatal_error(error)
        self._mark_engine_dead(error, unlink_pending_shm=unlink_pending_shm)

    def _fail_results_once(self,
                           results: list,
                           error: object,
                           *,
                           use_postproc_pool: bool = True) -> int:
        """Deliver a terminal message to each result at most once across completion, death, and shutdown."""
        to_notify = []
        batch_seen: set[int] = set()
        with self._get_admission_lock():
            for result in results:
                result_key = id(result)
                if result_key in batch_seen or getattr(
                        result, "_proxy_terminal_error_notified", False):
                    continue
                batch_seen.add(result_key)
                try:
                    setattr(result, "_proxy_terminal_error_notified", True)
                except (AttributeError, TypeError):
                    pass
                to_notify.append(result)
        pool = self._frontend_postproc_pool if use_postproc_pool else None
        # Use put() (not put_nowait()) so the async _SyncQueue path also wakes
        # the awaiting event loop, not just the sync Queue path.
        for result in to_notify:
            try:
                if pool is not None:
                    pool.fail(result, error, self._retire_postprocessed_result)
                else:
                    result.queue.put(error)
            except AsyncQueue.EventLoopShutdownError:
                logger.debug(
                    f"Event loop closed for request {result.request_id}")
            except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                pass
        return len(to_notify)

    def _mark_engine_dead(self,
                          error: Optional[BaseException] = None,
                          *,
                          unlink_pending_shm: bool = True) -> None:
        """Set the sticky flag and push EngineDeadError onto pending results."""
        with self._get_admission_lock():
            already_dead = self._engine_dead
            self._engine_dead = True
            if unlink_pending_shm:
                self._worker_confirmed_dead = True
            pending_results = [] if already_dead else list(
                self._results.values())
        if not already_dead:
            dead_error = EngineDeadError(error)
            # Snapshot to avoid mutation-during-iteration; deduplicate across
            # both concurrent mapping transitions and subsequent shutdown().
            self._fail_results_once(pending_results,
                                    dead_error,
                                    use_postproc_pool=True)
            # Release the session's exit joins here, not at teardown: interpreter
            # exit joins non-daemon threads before any teardown code runs, so a
            # wedged pool manager thread must be deregistered while user code is
            # still alive. Non-destructive, hence safe for unowned sessions.
            release = getattr(getattr(self, 'mpi_session', None),
                              'release_exit_joins', None)
            if release is not None:
                try:
                    release()
                except Exception as e:  # noqa: BLE001 - best-effort cleanup
                    logger.debug(
                        f"MPI session exit-join release failed (ignored): {e!r}"
                    )
        # Unlink any outstanding request-side SHM segments only when the worker
        # is confirmed dead, never on transient transport send timeouts.
        if unlink_pending_shm:
            self._cleanup_proxy_pending_shm()

    def _handle_worker_death(self, error: BaseException) -> None:
        """Event-driven worker-death handler.

        Runs from the MPI future's done-callback thread the instant a worker
        process exits. Enqueues the error for the monitor loop to record (which
        drives pre_shutdown) and immediately broadcasts EngineDeadError to
        pending requests, so they fail fast without waiting for the next poll
        tick. Propagation is therefore no longer gated by the poll interval.
        """
        self._error_queue.put_nowait(error)
        self._mark_engine_dead(error)

    def _check_remote_worker_death(self) -> bool:
        """Poll a remote (pre-spawned) MPI session for forwarded worker deaths.

        Under ``TLLM_SPAWN_PROXY_PROCESS=1`` / ``trtllm-llmapi-launch`` the
        session is a ``RemoteMpiCommSessionClient`` whose ``submit()`` returns
        no futures, so the ``mpi_done_callback`` path never fires and
        ``_check_mpi_futures()`` has nothing to watch. The remote server
        forwards worker exceptions over its control socket instead
        (``RemoteWorkerDeath``); surface them here into the same fast-death
        path so this deployment mode gets identical EngineDeadError behavior.

        Returns:
            True if a dead worker was detected.
        """
        check = getattr(self.mpi_session, "check_worker_error", None)
        if check is None:
            return False
        try:
            error = check()
        except Exception as exc:  # noqa: BLE001 - monitor must not die
            logger.debug(f"check_worker_error failed (ignored): {exc!r}")
            return False
        if error is None:
            return False
        logger.error(f"Remote MPI worker death reported: {error!r}")
        self._handle_worker_death(error)
        self._set_fatal_error(error)
        if not self.doing_shutdown:
            self.pre_shutdown()
        return True

    def _error_monitor_loop(self) -> None:
        """Background thread that reaps a dead engine and drives pre_shutdown.

        Checks local MPI worker process handles and futures, remote-session
        worker-death notifications, and the error queue using the shared
        ``_check_mpi_workers()``, ``_check_remote_worker_death()`` and
        ``_drain_error_queue()`` helpers.

        Propagation to pending requests is event-driven via
        ``_handle_worker_death`` (the MPI future done-callback) where futures
        exist; for remote sessions it is bounded by this loop's poll interval.
        Uses ``_shutdown_event`` for clean wakeup instead of a sleep loop, so
        shutdown is immediate.
        """
        while not self.doing_shutdown and self._fatal_error is None:
            try:
                if self._check_mpi_workers():
                    logger.error("Error monitor: MPI worker crash detected, "
                                 "shutting down")
                    return

                if self._check_remote_worker_death():
                    logger.error(
                        "Error monitor: remote MPI worker death detected, "
                        "shutting down")
                    return

                self._drain_error_queue()
                if self._fatal_error is not None:
                    return
            except Exception as exc:
                logger.debug(f"Error monitor: unexpected exception (ignored): "
                             f"{exc!r}")

            # Backstop poll only; the latency-sensitive propagation path is
            # event-driven (see _handle_worker_death), so a coarse interval is
            # fine. Wakes immediately if _shutdown_event is set.
            self._shutdown_event.wait(timeout=5.0)

    def _serve_engine_queue_kwargs(self) -> dict[str, bool]:
        return dict(
            serve_engine_wire_enabled=self._serve_engine_wire_mode != "off",
            serve_engine_wire_strict=self._serve_engine_wire_mode == "strict")

    def _setup_queues(self) -> WorkerCommIpcAddrs:
        frontend_result_addrs = None
        offload_config = self._offload_cfg
        if self._num_frontends > 1 and offload_config is not None:
            hmac_key = self._multi_frontend_hmac
            bind_ep = f"tcp://{offload_config.bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(bind_ep)
            request_addr = (bind_ep, hmac_key)
            self.request_queue = self._request_sender = None
            self.result_queue = FusedIpcQueue(
                (bind_ep, hmac_key),
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL,
                recv_timeout=self._RESULT_RECV_TIMEOUT_S,
                socket_options=offload_tcp_keepalive_socket_options(),
                name="proxy_result_queue",
                **self._serve_engine_queue_kwargs())
            try:
                handshake_ev = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                                       zmq.EVENT_ACCEPTED)
                self._offload_result_monitor = (
                    self.result_queue.queue.get_monitor_socket(
                        handshake_ev | zmq.EVENT_ACCEPTED
                        | zmq.EVENT_DISCONNECTED))
            except Exception:
                self._offload_result_monitor = None
            frontend_result_addrs = [(self.result_queue.address[0], hmac_key)
                                     for _ in range(self._num_frontends)]
        elif self._num_frontends > 1:
            # The rank0 worker BINDS the request ingress (PULL) so every
            # frontend can PUSH-connect; each frontend (incl. this launcher,
            # frontend 0) binds its own result lane (PULL).
            ipc_dir = self._multi_frontend_ipc_dir
            hmac_key = self._multi_frontend_hmac
            request_addr = (multi_frontend_request_addr(ipc_dir), hmac_key)
            frontend_result_addrs = [(multi_frontend_result_addr(ipc_dir,
                                                                 i), hmac_key)
                                     for i in range(self._num_frontends)]
            self.request_queue = IpcQueue(request_addr,
                                          is_server=False,
                                          socket_type=zmq.PUSH,
                                          name="proxy_request_queue",
                                          **self._serve_engine_queue_kwargs())
            self._request_sender = _create_request_sender(
                self.request_queue,
                self._error_queue,
                self._serve_engine_wire_mode,
                frontend_postproc=self._frontend_postproc_pool is not None)
            self.result_queue = FusedIpcQueue(
                frontend_result_addrs[0],
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL,
                recv_timeout=self._RESULT_RECV_TIMEOUT_S,
                name="proxy_result_queue",
                **self._serve_engine_queue_kwargs())
        else:
            request_addr = None
            self.request_queue = IpcQueue(is_server=True,
                                          name="proxy_request_queue",
                                          **self._serve_engine_queue_kwargs())
            self._request_sender = _create_request_sender(
                self.request_queue,
                self._error_queue,
                self._serve_engine_wire_mode,
                frontend_postproc=self._frontend_postproc_pool is not None)
            # TODO[chunweiy]: Unify IpcQueue and FusedIpcQueue
            # Use PULL mode when enable_postprocess_parallel as there are
            # multiple senders from multiple processes.
            self.result_queue = FusedIpcQueue(
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL if self.enable_postprocess_parallel
                and self._frontend_postproc_pool is None else zmq.PAIR,
                recv_timeout=self._RESULT_RECV_TIMEOUT_S,
                name="proxy_result_queue",
                **self._serve_engine_queue_kwargs())
        self.worker_init_status_queue = IpcQueue(
            is_server=True,
            socket_type=zmq.ROUTER,
            name="worker_init_status_queue")
        self._resource_governor_queue = IpcQueue(
            is_server=True, name="proxy_resource_governor_queue"
        ) if self._enable_resource_governor else None
        # Worker -> proxy ack channel for synchronous control requests
        # (start_profile / stop_profile). Worker pushes a tuple
        # ``(kind, error_msg)`` after it has finished processing the
        # corresponding request; ``error_msg`` is non-None when
        # ``PyExecutor`` rejected the call (e.g. RequestError "already
        # in progress") so the proxy can re-raise. PAIR socket is fine
        # because the worker leader is the sole producer.
        # Created on first use, not here. Binding it at startup measurably
        # perturbs this process: with the queue created eagerly the disagg
        # /steady_clock_offset handshake takes 30-200 ms instead of 2-4 ms,
        # which is enough to break the causality assertion in
        # test_disaggregated_perf_metrics. Profiling is off in every normal
        # deployment, so the socket is pure cost there anyway.
        self.profile_ack_queue = None
        # Stats and KV events are now fetched via RPC, not IPC queues.
        return WorkerCommIpcAddrs(
            # A connect-mode queue has no bound .address; use the preset one.
            request_queue_addr=request_addr
            if request_addr is not None else self.request_queue.address,
            worker_init_status_queue_addr=self.worker_init_status_queue.address,
            result_queue_addr=self.result_queue.address,
            resource_governor_queue_addr=self._resource_governor_queue.address
            if self._resource_governor_queue is not None else None,
            frontend_result_queue_addrs=frontend_result_addrs,
            offload_config=offload_config,
        )

    def multi_frontend_attach_info(self) -> Optional[dict]:
        """The attach payload consumed by attached serving frontends.

        See GenerationExecutorFrontendProxy and commands/serve.py. Returns
        None unless multi-frontend mode is active.
        """
        if self._num_frontends <= 1:
            return None
        if self._offload_attach is not None:
            return dict(self._offload_attach)
        ipc_dir = self._multi_frontend_ipc_dir
        hmac_key = self._multi_frontend_hmac
        attach_info = {
            "mode":
            "classic",
            "request_addr":
            multi_frontend_request_addr(ipc_dir),
            "result_addrs": [
                multi_frontend_result_addr(ipc_dir, i)
                for i in range(self._num_frontends)
            ],
            "hmac_key":
            hmac_key.hex(),
            # Attached frontends must apply the same collective_rpc guard
            # as the launcher (see _check_collective_rpc_guard).
            "model_world_size":
            self.model_world_size,
            # Stats / KV events / disagg params RPC endpoint on the rank0
            # worker (ROUTER socket, natively multi-client).
            "rpc_addr":
            self.rpc_addr,
            "rpc_hmac_key":
            self.hmac_key.hex(),
            "prompt_tail_tokens":
            self._prompt_tail.tail if self._prompt_tail is not None else 0,
        }
        if self._control_addr is not None:
            attach_info["control_addr"] = self._control_addr
        return attach_info

    @property
    def resource_governor_queue(self):
        return self._resource_governor_queue

    def abort_request(self, request_id: int) -> None:
        """Abort a request by sending a cancelling request to the request queue.

        Args:
            request_id (int): The id of the request to abort.
        """
        # NOTE, it just sends a cancelling request to the request queue, but it
        # may take a while for the request to be cancelled in the worker and
        # send back a finished result.
        if not getattr(self, "_thinking_requests", None):
            sent = self._send_request(CancellingRequest(request_id))
        else:
            with self._thinking_lock:
                thinking = self._thinking_requests.get(request_id)
                if thinking is not None:
                    request_id = thinking.active_id
                sent = self._send_request(CancellingRequest(request_id))
                if thinking is not None and sent is not False:
                    thinking.aborted = True
        if sent is False:
            sender = getattr(self, "_request_sender", None)
            if (sender is not None and not getattr(sender, "_closed", False)
                    and not getattr(self, "_engine_dead", False)
                    and getattr(self, "_fatal_error", None) is None):
                if getattr(self, "doing_shutdown", False):
                    logger.warning(
                        f"Failed to queue cancellation for request {request_id} "
                        "during shutdown: request queue is saturated")
                else:
                    raise RuntimeError(
                        f"Failed to queue cancellation for request {request_id}: "
                        "request queue is saturated")

    # Per-call timeouts for the synchronous worker round-trip. The stop
    # path can take up to PROFILE_STOP_TIMEOUT_S while PyExecutor.stop_profile
    # waits for the trace to flush. The IPC timeout includes a 5s safety margin.
    _START_PROFILE_ACK_TIMEOUT_S = 60.0
    _STOP_PROFILE_ACK_TIMEOUT_S = PROFILE_STOP_TIMEOUT_S + 5.0

    def _wait_profile_ack(self, expected_kind: str, request_id: str,
                          timeout: float) -> None:
        """Block on the worker's ack queue for a profile control request.

        Waits for the worker to push an ack on ``profile_ack_queue``
        matching ``expected_kind`` ("start" or "stop") and ``request_id``, or until the
        cumulative ``timeout`` elapses across any number of stale-ack
        consumptions.

        Stale acks cannot complete the current request. An export failure
        from a timed-out stop is reported on the next successful stop,
        unless a successful start supersedes it. A matching successful
        start also clears the IDs of stops that previously timed out.

        Validation errors retain their type across IPC. Other rejections
        raise ``RuntimeError``. On ``stop`` timeout we raise ``RuntimeError``
        carrying ``PROFILE_STOP_TIMEOUT`` so callers (and HTTP ``/stop_profile``
        via 504) never mistake a slow flush for a completed trace on disk; on
        ``start`` timeout we raise ``RuntimeError`` carrying
        ``PROFILE_START_TIMEOUT`` so callers (and HTTP ``/start_profile`` via
        504) never observe a silent success.
        """
        timed_out_stop_ids: set[str] = getattr(self, "_timed_out_stop_ids",
                                               set())
        self._timed_out_stop_ids = timed_out_stop_ids
        self._late_stop_error: str | None = getattr(self, "_late_stop_error",
                                                    None)
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                ack = self.profile_ack_queue.get(timeout=remaining)
            except Empty:
                break
            if isinstance(ack, RawServeEngineFrame):
                from ...executor.zmq_wire.worker_bridge import \
                    decode_profile_ack_raw_frame
                ack = decode_profile_ack_raw_frame(
                    ack.data,
                    self.profile_ack_queue.hmac_key,
                    verify_hmac=False)
            kind, error, *rest = ack
            ack_id = rest[0] if len(rest) == 1 else None
            if kind != expected_kind or ack_id != request_id:
                if ack_id is not None:
                    if kind == "stop" and ack_id in timed_out_stop_ids:
                        timed_out_stop_ids.remove(ack_id)
                        if error is not None and str(error).startswith(
                                PROFILE_EXPORT_FAILED):
                            self._late_stop_error = str(error)
                    elif kind == "start" and error is None:
                        self._late_stop_error = None
                logger.warning(
                    f"Discarding stale profile ack for {kind!r} "
                    f"(request ID {ack_id!r}); "
                    f"waiting for {expected_kind!r} (request ID {request_id!r})."
                )
                continue
            if isinstance(error, ValueError):
                raise error
            if error is not None:
                raise RuntimeError(error)
            if expected_kind == "start":
                timed_out_stop_ids.clear()
                self._late_stop_error = None
            elif expected_kind == "stop" and self._late_stop_error is not None:
                late_error = self._late_stop_error
                self._late_stop_error = None
                raise RuntimeError(late_error)
            return
        logger.warning(
            f"{expected_kind}_profile: timed out waiting for worker ack "
            f"after {timeout:.1f}s.")
        if expected_kind == "stop":
            timed_out_stop_ids.add(request_id)
            raise RuntimeError(PROFILE_STOP_TIMEOUT)
        raise RuntimeError(PROFILE_START_TIMEOUT)

    def _ensure_profile_ack_queue(self):
        """Bind the ack channel, once, on first profile control request.

        Only ever called from ``_profile_control_executor``, which is a
        single thread, so no additional locking is needed.
        """
        if self.profile_ack_queue is None:
            self.profile_ack_queue = IpcQueue(
                is_server=True,
                name="proxy_profile_ack_queue",
                **self._serve_engine_queue_kwargs())
        return self.profile_ack_queue.address

    def _profile_control_call(self, kind: str, request, timeout: float) -> None:
        """Worker-side body of ``start_profile`` / ``stop_profile``.

        Runs on ``_profile_control_executor`` so all profile-related
        ZMQ socket ops (``request_queue.put`` and ``profile_ack_queue.get``
        via ``_wait_profile_ack``) happen on a single owning thread. With
        TRTLLM_PROXY_BATCH_REQUESTS=1 the request is put by
        ``_request_sender`` instead.
        """
        request.ack_addr = self._ensure_profile_ack_queue()
        if self._send_request(request) is False:
            raise RuntimeError(f"Failed to queue profile {kind} request: "
                               "request queue is closed or saturated")
        self._wait_profile_ack(kind, request.request_id, timeout)

    def _submit_profile_control(self, kind: str, request,
                                timeout: float) -> None:
        """Dispatch a profile-control request onto the owning thread.

        ``shutdown()`` drains and clears ``_profile_control_executor``, so a
        request arriving during or after teardown would otherwise fail with
        ``AttributeError`` on ``None``. Raise ``RuntimeError`` instead — the
        HTTP handlers already map it to a controlled response.

        ``pre_shutdown()`` flips ``doing_shutdown`` and sends the quit
        sentinel to the workers well before ``shutdown()`` clears the
        executor, so check that first: a request submitted in that window
        would otherwise block for the whole ack timeout waiting on workers
        that are already exiting.
        """
        if self.doing_shutdown:
            raise RuntimeError(
                f"{kind}_profile: the executor proxy is shutting down; "
                "profile control is unavailable.")
        executor = self._profile_control_executor
        if executor is None:
            raise RuntimeError(
                f"{kind}_profile: the executor proxy is shutting down or "
                "already shut down; profile control is unavailable.")
        executor.submit(self._profile_control_call, kind, request,
                        timeout).result()

    def start_profile(self,
                      output_dir=None,
                      num_steps=None,
                      start_step: int = 0,
                      activities=None,
                      *,
                      with_stack: bool = False,
                      record_shapes: bool = True,
                      profile_memory: bool = False,
                      profile_prefix: Optional[str] = None) -> None:
        """Forward runtime profiling start to the IPC worker process.

        Blocks until the worker has processed the request, then
        raises ``RuntimeError`` if ``PyExecutor`` rejected the start
        (e.g. a profile window is already active or pending) so the
        HTTP /start_profile endpoint can return 409.

        The actual ZMQ traffic (``request_queue.put`` +
        ``profile_ack_queue.get``) is dispatched onto
        ``_profile_control_executor`` — a single-thread executor — so the
        FastAPI thread-pool worker that called us never touches the
        ZMQ sockets directly. ``Future.result()`` re-raises any
        ``RuntimeError`` from ``_wait_profile_ack`` so the HTTP layer
        still sees worker rejections.
        """
        if self._proto_admin_client is not None:
            from ...contracts.engine.v1.bindings import common_pb2, control_pb2
            from ...executor.zmq_wire.control import (ControlMethod,
                                                      ZmqControlError)

            if (isinstance(start_step, bool) or not isinstance(start_step, int)
                    or start_step < 0 or start_step > 0xFFFFFFFF):
                raise ValueError(
                    "start_profile: start_step must be a non-negative uint32 integer."
                )
            if num_steps is not None and (isinstance(num_steps, bool)
                                          or not isinstance(num_steps, int)
                                          or num_steps < 1
                                          or num_steps > 0xFFFFFFFF):
                raise ValueError(
                    "start_profile: num_steps must be >= 1 and a uint32 integer if provided."
                )
            resolved_dir = None
            if output_dir is not None:
                try:
                    resolved_dir = os.fspath(output_dir)
                except TypeError as exc:
                    raise ValueError(
                        "start_profile: output_dir must be a non-empty string or path."
                    ) from exc
                if not isinstance(resolved_dir, str) or not resolved_dir:
                    raise ValueError(
                        "start_profile: output_dir must be a non-empty string or path."
                    )
            resolved_activities = None
            if activities is not None:
                if (not isinstance(activities, (list, tuple))
                        or not activities):
                    raise ValueError(
                        "start_profile: activities must be a non-empty list or tuple."
                    )
                if not all(isinstance(a, str) for a in activities):
                    raise ValueError(
                        "start_profile: activities entries must be strings.")
                resolved_activities = list(activities)
            if not isinstance(with_stack, bool):
                raise ValueError("start_profile: with_stack must be a bool.")
            if not isinstance(record_shapes, bool):
                raise ValueError("start_profile: record_shapes must be a bool.")
            if not isinstance(profile_memory, bool):
                raise ValueError(
                    "start_profile: profile_memory must be a bool.")
            if profile_prefix is not None and not isinstance(
                    profile_prefix, str):
                raise ValueError(
                    "start_profile: profile_prefix must be a string or None.")

            command = control_pb2.StartProfileCommand(
                output_dir=resolved_dir,
                num_steps=num_steps,
                start_step=start_step,
                activities=resolved_activities,
                with_stack=with_stack,
                record_shapes=record_shapes,
                profile_memory=profile_memory,
                profile_prefix=profile_prefix,
            )
            try:
                self._proto_admin_client.call(
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(start_profile=command),
                    timeout=self._START_PROFILE_ACK_TIMEOUT_S)
            except TimeoutError as exc:
                raise RuntimeError(PROFILE_START_TIMEOUT) from exc
            except ZmqControlError as exc:
                if exc.error.code == common_pb2.ERROR_CODE_INVALID_ARGUMENT:
                    raise ValueError(exc.error.message) from exc
                raise
            return
        request = StartProfileRequest(output_dir=output_dir,
                                      num_steps=num_steps,
                                      start_step=start_step,
                                      activities=activities,
                                      with_stack=with_stack,
                                      record_shapes=record_shapes,
                                      profile_memory=profile_memory,
                                      profile_prefix=profile_prefix)
        self._submit_profile_control("start", request,
                                     self._START_PROFILE_ACK_TIMEOUT_S)

    def stop_profile(self) -> None:
        """Forward runtime profiling stop to the IPC worker process.

        Blocks until the worker has finished flushing the chrome
        trace. This makes the IPC-proxy path match the in-process and
        RPC-proxy paths: by the time this method returns the trace
        file is on disk, so HTTP callers can reliably read it
        immediately after /stop_profile returns 200.

        Like ``start_profile``, the actual ZMQ traffic is dispatched
        onto ``_profile_control_executor`` so the calling thread never
        touches the ZMQ sockets.
        """
        if self._proto_admin_client is not None:
            from ...contracts.engine.v1.bindings import control_pb2
            from ...executor.zmq_wire.control import ControlMethod

            try:
                self._proto_admin_client.call(
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(
                        stop_profile=control_pb2.StopProfileCommand()),
                    timeout=self._STOP_PROFILE_ACK_TIMEOUT_S)
            except TimeoutError as exc:
                raise RuntimeError(PROFILE_STOP_TIMEOUT) from exc
            return
        self._submit_profile_control("stop", StopProfileRequest(),
                                     self._STOP_PROFILE_ACK_TIMEOUT_S)

    def _check_supervised_engine_dead_marker(self) -> Optional[BaseException]:
        marker = getattr(self, "_engine_dead_marker", None)
        if marker is None:
            return None
        raw_detail: Optional[str] = None
        try:
            if marker.exists():
                raw_detail = marker.read_text(encoding="utf-8",
                                              errors="replace").strip()
        except FileNotFoundError:
            raw_detail = None
        except OSError:
            return None
        if raw_detail is None:
            try:
                parent_exists = marker.parent.exists()
            except OSError:
                return None
            if parent_exists:
                return None
            # The controller deletes ipc_dir after teardown, which can also
            # happen after abandon() while rank 0 is still running. Wake
            # pending requests and stop polling, but do not mark rank 0 dead or
            # unlink queued request SHM; the controller sweeps request SHM once
            # rank 0 actually exits.
            self._ipc_dir_removed = True
            target_level = 1
            if getattr(self, "_supervised_dead_marker_level",
                       0) >= target_level:
                return None
            self._supervised_dead_marker_level = target_level
            err = RuntimeError(
                "Supervised engine IPC directory removed after shutdown")
            self._set_fatal_error(err, unlink_pending_shm=False)
            return err
        if not raw_detail:
            return None
        if raw_detail.startswith("unavailable:"):
            leader_dead = False
            target_level = 1
            detail = raw_detail[len("unavailable:"):].strip()
        elif raw_detail.startswith("leader_dead:"):
            leader_dead = True
            target_level = 2
            detail = raw_detail[len("leader_dead:"):].strip()
        else:
            leader_dead = False
            target_level = 1
            detail = raw_detail
        current_level = getattr(self, "_supervised_dead_marker_level", 0)
        if current_level >= target_level:
            return None
        self._supervised_dead_marker_level = target_level
        err = RuntimeError(detail or "Supervised engine worker died")
        self._set_fatal_error(err, unlink_pending_shm=leader_dead)
        return err

    def _close_offload_result_monitor(self) -> None:
        mon = getattr(self, "_offload_result_monitor", None)
        self._offload_result_monitor = None
        if mon is not None:
            try:
                rq = getattr(self, "result_queue", None)
                inner = getattr(rq, "queue", None)
                sock = getattr(inner, "socket", None)
                if sock is not None:
                    sock.disable_monitor()
            except Exception:
                pass
            try:
                mon.close(linger=0)
            except Exception:
                pass

    def invalidate_offload_readiness_cache(self) -> None:
        lock = getattr(self, "_offload_ready_lock", None)
        if lock is None:
            return
        with lock:
            self._offload_ready_cached = False
            self._offload_ready_checked_at = 0.0

    def check_offload_generation_ready(self,
                                       *,
                                       force_refresh: bool = False) -> bool:
        """Verify offloaded PPW feed-in ownership on GEN before admitting work."""
        offload_cfg = getattr(self, "_offload_cfg", None)
        is_remote_fe = bool(getattr(self, "_is_remote_offload_frontend", False))
        if offload_cfg is None and not is_remote_fe:
            return True
        if offload_cfg is not None:
            att = getattr(self, "_offload_attach", None) or {}
            if not att.get("ppw_feedin_addrs"):
                return True
            session_nonce = offload_cfg.session_nonce
        else:
            if getattr(self, "_offload_expected_ppw", 1) == 0:
                return True
            session_nonce = getattr(self, "_offload_session_nonce", None)

        lock = getattr(self, "_offload_ready_lock", None)
        ttl_s = float(getattr(self, "_offload_ready_ttl_s", 0.25))
        now = time.monotonic()
        if not force_refresh and lock is not None:
            with lock:
                if (self._offload_ready_cached
                        and (now - self._offload_ready_checked_at) < ttl_s):
                    return True

        rpc = getattr(self, "rpc_client", None)
        if rpc is None:
            self.invalidate_offload_readiness_cache()
            return False

        ok = False
        try:
            if session_nonce is not None:
                status = rpc.get_offload_feedin_status(session_nonce).remote(
                    timeout=0.5)
            else:
                status = rpc.get_offload_feedin_status().remote(timeout=0.5)
            if isinstance(status, dict) and bool(status.get("ready")):
                attach_epoch = int(getattr(self, "_attach_epoch", 0) or 0)
                if is_remote_fe and attach_epoch > 0:
                    ok = status.get("epoch") == attach_epoch
                else:
                    ok = True
        except Exception as exc:
            logger.debug(
                f"Offload feed-in readiness check failed (treating not ready): {exc}"
            )
            ok = False

        if lock is not None:
            with lock:
                self._offload_ready_cached = ok
                self._offload_ready_checked_at = time.monotonic() if ok else 0.0
        return ok

    def _check_offload_launcher_disconnects(self) -> None:
        """Fail outstanding launcher requests if their offloaded PPW disconnects."""
        mon = getattr(self, "_offload_result_monitor", None)
        if mon is None:
            return
        handshake_ev = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                               zmq.EVENT_ACCEPTED)
        for ev, val in poll_zmq_monitor_events(mon):
            if ev == zmq.EVENT_ACCEPTED:
                self._offload_result_peer_fds.add(val)
                self._offload_result_had_peer = True
            elif ev == handshake_ev:
                # EVENT_HANDSHAKE_SUCCEEDED carries status 0, not an FD.
                self._offload_result_had_peer = True
            elif ev == zmq.EVENT_DISCONNECTED:
                self._offload_result_peer_fds.discard(val)
                self._offload_result_saw_disconnect = True
                self.invalidate_offload_readiness_cache()

        if not self._results:
            self._offload_result_saw_disconnect = False
            return
        if not (self._offload_result_saw_disconnect or
                (self._offload_result_had_peer
                 and not self._offload_result_peer_fds)):
            return

        fail_all = not self._offload_result_peer_fds
        connected_flags: Optional[list[bool]] = None
        if not fail_all and self.rpc_client is not None:
            try:
                status = self.rpc_client.get_offload_feedin_status().remote(
                    timeout=0.5)
                if isinstance(status, dict) and isinstance(
                        status.get("connected"), list):
                    connected_flags = [bool(x) for x in status["connected"]]
                    if connected_flags and not any(connected_flags):
                        fail_all = True
            except Exception:
                connected_flags = None

        to_fail: list[tuple[int, GenerationResult]] = []
        with self._get_admission_lock():
            for cid in list(self._results.keys()):
                if fail_all:
                    res_obj = self._results.pop(cid, None)
                    if res_obj is not None:
                        to_fail.append((cid, res_obj))
                elif connected_flags:
                    wid = cid % len(connected_flags)
                    if not connected_flags[wid]:
                        res_obj = self._results.pop(cid, None)
                        if res_obj is not None:
                            to_fail.append((cid, res_obj))

        self._offload_result_saw_disconnect = False
        for cid, gen_result in to_fail:
            try:
                self._send_request(CancellingRequest(cid))
            except Exception:
                pass
            self._fail_results_once(
                [gen_result],
                ErrorResponse(
                    cid,
                    "Offloaded PostprocWorker disconnected before delivering final response",
                    gen_result.request_id,
                    should_abort=False,
                ),
                use_postproc_pool=False,
            )

    def dispatch_result_task(self) -> bool:
        # TODO[chunweiy]: convert the dispatch_result_task to async, that should
        # benefit from zmq.asyncio.Context
        try:
            if (getattr(self, "_is_supervised", False)
                    or getattr(self, "_offload_cfg", None) is not None):
                res = self.result_queue.get(timeout=0.1)
            else:
                res = self.result_queue.get()
        except Empty:
            if getattr(self, "_is_supervised", False):
                self._check_supervised_engine_dead_marker()
                if (getattr(self, "_worker_confirmed_dead", False)
                        or getattr(self, "_ipc_dir_removed", False)):
                    return False
            if getattr(self, "_offload_cfg", None) is not None:
                self._check_offload_launcher_disconnects()
            return True
        except Exception as exc:
            if getattr(self, "_offload_cfg", None) is not None:
                from ...executor.zmq_wire import transport as _wt
                if isinstance(exc, (HmacVerificationError, _wt.FrameAuthError,
                                    _wt.FrameFormatError)):
                    logger.warning(
                        f"Launcher dropped unauthenticated result frame: {exc}")
                    return True
            raise
        if res is None:
            return False  # shutdown the thread
        from_proto_frame = isinstance(res, RawServeEngineFrame)
        if from_proto_frame:
            row_errors: list[tuple[int, Exception]] = []
            from .zmq_wire import proxy_decode_raw_frame
            try:
                res = proxy_decode_raw_frame(res.data,
                                             self.result_queue.queue.hmac_key,
                                             frontend_id=self._frontend_id,
                                             results_map=self._results,
                                             session_key=getattr(
                                                 self, "_wire_session_key",
                                                 None),
                                             verify_hmac=False,
                                             failed_handles_out=row_errors)
            except EngineDeadError as dead_exc:
                cause = dead_exc.root_cause or dead_exc
                leader_dead = bool(
                    getattr(dead_exc, "_leader_confirmed_dead", False))
                self._set_fatal_error(cause, unlink_pending_shm=leader_dead)
                return not leader_dead
            if row_errors:
                logged_handles = self._wire_decode_logged_handles
                if logged_handles is None:
                    logged_handles = set()
                    self._wire_decode_logged_handles = logged_handles
                for bad_handle, row_exc in row_errors:
                    if bad_handle not in self._results:
                        continue
                    if bad_handle not in logged_handles:
                        logged_handles.add(bad_handle)
                        logger.error(
                            "Failed to decode serve_engine.v1 response row "
                            f"for request {bad_handle}: {row_exc}")
                    # Only send a cancel from the dispatcher thread when
                    # _request_sender serializes writes to request_queue.
                    if self._request_sender is not None:
                        try:
                            self.abort_request(bad_handle)
                        except Exception as abort_exc:
                            logger.debug(
                                f"Failed to abort request {bad_handle} after "
                                f"decode error (ignored): {abort_exc}")
            if res is None:
                if (getattr(self, "_is_supervised", False)
                        and not getattr(self, "doing_shutdown", False)):
                    self._set_fatal_error(
                        RuntimeError(
                            "Supervised engine closed result lane unexpectedly")
                    )
                return False  # shutdown sentinel
            if getattr(self, "_engine_dead", False):
                return True

        clear_pending_shm = None
        if not from_proto_frame and self._serve_engine_wire_mode != "off":
            from .zmq_wire import clear_proxy_pending_shm_handle
            clear_pending_shm = clear_proxy_pending_shm_handle

        frontend_postproc = getattr(self, "_frontend_postproc_pool", None)
        async_queues = []
        event_loop = None

        def process_res(res):
            client_id = res.client_id
            nonlocal event_loop
            nonlocal async_queues

            if clear_pending_shm is not None and client_id is not None:
                clear_pending_shm(self._frontend_id,
                                  int(client_id),
                                  session_key=self._wire_session_key)

            # The result may already be finalized and popped below — e.g. a
            # `terminate` verdict sent a final Output while the
            # engine still has in-flight responses (abort is async). Drop such
            # late responses instead of crashing with a KeyError.
            result = self._results.get(client_id)
            if result is None:
                release_undelivered_response(res)
                return
            thinking_requests = getattr(self, "_thinking_requests", None)
            thinking = thinking_requests.get(
                result.request_id) if thinking_requests else None
            if thinking is not None:
                dead_continuation_error: Optional[EngineDeadError] = None
                with self._thinking_lock:
                    if self._results.get(client_id) is not result:
                        release_undelivered_response(res)
                        return
                    res, cancel, continuation = thinking.consume(res)
                    if cancel:
                        cancel_sent = False
                        cancel_error: Optional[str] = None
                        try:
                            cancel_sent = self._send_request(
                                CancellingRequest(client_id)) is not False
                        except EngineDeadError as dead_exc:
                            dead_continuation_error = dead_exc
                        except (OSError, StrictProtoWireError,
                                zmq.ZMQError) as exc:
                            cancel_error = str(exc)
                        if (dead_continuation_error is None
                                and not cancel_sent):
                            if (getattr(self, "doing_shutdown", False)
                                    or getattr(self, "_engine_dead", False)):
                                return
                            res = ErrorResponse(
                                client_id,
                                cancel_error or
                                f"Failed to queue thinking-budget cancellation "
                                f"for request {client_id}: request queue is saturated",
                                result.request_id,
                            )
                            continuation = None
                    if continuation is not None:
                        next_id = self._get_next_client_id()
                        continuation.set_id(next_id)
                        self._results[next_id] = result
                        thinking.active_id = next_id
                        self._results.pop(client_id, None)
                        try:
                            if self._send_request(continuation) is False:
                                raise StrictProtoWireError(
                                    "Proxy request sender rejected continuation during shutdown"
                                )
                        except EngineDeadError as dead_exc:
                            # Restore client_id BEFORE popping next_id so a
                            # concurrent _mark_engine_dead() snapshot can never
                            # observe an empty mapping and miss waking result.
                            self._results[client_id] = result
                            thinking.active_id = client_id
                            self._results.pop(next_id, None)
                            dead_continuation_error = dead_exc
                        except (OSError, StrictProtoWireError,
                                zmq.ZMQError) as exc:
                            self._results[client_id] = result
                            thinking.active_id = client_id
                            self._results.pop(next_id, None)
                            res = ErrorResponse(client_id, str(exc),
                                                result.request_id)
                    if dead_continuation_error is None:
                        if res is None:
                            return
                        if (frontend_postproc is None and
                            (isinstance(res, ErrorResponse) or res.has_error()
                             or res.result.is_final)):
                            self._thinking_requests.pop(result.request_id, None)
                if dead_continuation_error is not None:
                    # Publish fatal state AFTER releasing _thinking_lock so lock
                    # acquisition order stays strictly _admission_lock -> _thinking_lock.
                    if (self._check_supervised_engine_dead_marker() is None
                            and not self._engine_dead):
                        self._set_fatal_error(
                            dead_continuation_error.root_cause
                            or dead_continuation_error,
                            unlink_pending_shm=False,
                        )
                    return
            if frontend_postproc is not None:
                frontend_postproc.submit(res, result,
                                         self._retire_postprocessed_result)
                return
            is_terminal = (isinstance(res, ErrorResponse)
                           or (is_llm_response(res) and
                               (res.has_error() or res.result.is_final))
                           or (isinstance(res, PostprocWorker.Output)
                               and res.is_final))
            if is_terminal:
                if (isinstance(res, (ErrorResponse, PostprocWorker.Output))
                        and getattr(res, "should_abort", False)
                        and not getattr(result, "_aborted", False) and
                    (self._request_sender is not None or getattr(
                        self, "_direct_meta_coordinator", None) is not None)):
                    result._aborted = True
                    try:
                        self.abort_request(client_id)
                    except Exception as abort_exc:
                        logger.debug(
                            f"Failed to abort request {client_id} after error "
                            f"response (ignored): {abort_exc}")
                self._results.pop(client_id, None)
                if self._wire_decode_logged_handles is not None:
                    self._wire_decode_logged_handles.discard(client_id)
                if not self._fail_results_once(
                    [result], res, use_postproc_pool=False):
                    release_undelivered_response(res)
                return
            queue = result.queue
            if isinstance(queue, _SyncQueue):
                queue.put_nowait(res)
                async_queues.append(queue)
                # all the loops are identical
                event_loop = event_loop or queue.loop
            else:
                queue.put(res)

        res = res if isinstance(res, list) else [res]

        keep_running = True
        try:
            for i in res:
                global_tracer().log_instant("IPC.get")
                if i is None:
                    keep_running = False
                elif keep_running:
                    if isinstance(i, PackedResponses):
                        # result_queue.get() authenticated the message that holds it.
                        for response in pickle.loads(i.payload):  # nosec B301
                            process_res(response)
                    else:
                        process_res(i)
                else:
                    if isinstance(i, PackedResponses):
                        try:
                            # result_queue.get() authenticated the message that holds it.
                            undelivered = pickle.loads(i.payload)  # nosec B301
                            if not isinstance(undelivered, list):
                                raise TypeError(
                                    f"Expected packed response list, got {type(undelivered).__name__}"
                                )
                        except Exception as error:  # noqa: BLE001 - preserve sentinel exit and remaining cleanup
                            logger.warning(
                                f"Failed to unpack undelivered responses after shutdown sentinel: {error}"
                            )
                            continue
                    else:
                        undelivered = (i, )
                    for response in undelivered:
                        try:
                            release_undelivered_response(response)
                        except Exception as error:  # noqa: BLE001 - preserve sentinel exit and remaining cleanup
                            logger.warning(
                                f"Failed to release undelivered response after shutdown sentinel: {error}"
                            )
        finally:
            if async_queues:
                try:
                    _SyncQueue.notify_many(event_loop, async_queues)
                except AsyncQueue.EventLoopShutdownError:
                    logger.warning(
                        "proxy.py: EventLoopShutdownError because event loop is not running"
                    )

        return keep_running

    # NOTE: _iteration_result_task, dispatch_stats_task, and dispatch_kv_cache_events_task
    # have been removed as stats and kv_events are now fetched via RPC directly.

    def _get_admission_lock(self) -> threading.Lock:
        lock = getattr(self, "_admission_lock", None)
        if lock is None:
            lock = self.__dict__.setdefault("_admission_lock", threading.Lock())
        return lock

    def _get_admission_cond(self) -> threading.Condition:
        cond = getattr(self, "_admission_cond", None)
        if cond is None:
            cond = self.__dict__.setdefault(
                "_admission_cond",
                threading.Condition(self._get_admission_lock()))
        return cond

    def _wait_inflight_submits(self, timeout: float = 1.0) -> None:
        get_cond = getattr(self, "_get_admission_cond", None)
        cond = (get_cond() if get_cond is not None else
                GenerationExecutorProxy._get_admission_cond(self))
        deadline = time.monotonic() + timeout
        with cond:
            while getattr(self, "_inflight_submits", 0) > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                cond.wait(timeout=remaining)

    def _on_dispatch_thread_exit(self) -> None:
        thread = getattr(self, "dispatch_result_thread", None)
        if getattr(self, "doing_shutdown",
                   False) or (thread is not None
                              and thread.stop_event.is_set()):
            self._finish_pending_requests()
        close_now = False
        with self._get_admission_lock():
            self._dispatcher_exited = True
            if getattr(self, "_result_queue_close_deferred", False):
                self._result_queue_close_deferred = False
                close_now = True
        if close_now:
            self._close_offload_result_monitor()
            self._finish_pending_requests()
            if getattr(self, "result_queue", None) is not None:
                self.result_queue.close()

    @staticmethod
    @contextlib.contextmanager
    def _dispatch_thread_context(
            proxy_ref: "weakref.ref[GenerationExecutorProxy]",
            gc_threshold: Optional[int]):
        with customized_gc_thresholds(gc_threshold):
            try:
                yield
            finally:
                proxy = proxy_ref()
                if proxy is not None:
                    proxy._on_dispatch_thread_exit()

    def _start_dispatch_threads(self):
        with self._get_admission_lock():
            if getattr(self, "doing_shutdown", False):
                raise RuntimeError("Executor is shutting down")
            if self.dispatch_result_thread is None:
                self._dispatcher_exited = False
                self._result_queue_close_deferred = False
                self.dispatch_result_thread = ManagedThread(
                    weakref.WeakMethod(self.dispatch_result_task),
                    error_queue=self._error_queue,
                    name="proxy_dispatch_result_thread",
                    context=self._dispatch_thread_context(
                        weakref.ref(self),
                        self.garbage_collection_gen0_threshold),
                )
                self.dispatch_result_thread.start()

        self._handle_background_error()

    def _finish_pending_requests(self) -> None:
        with self._get_admission_lock():
            if getattr(self, "_engine_dead", False):
                return
            results_map = getattr(self, "_results", None)
            if not results_map:
                return
            results = list(results_map.items())
            results_map.clear()
        for client_id, result in results:
            self._fail_results_once(
                [result],
                ErrorResponse(client_id, 'Executor proxy shut down', client_id),
                use_postproc_pool=False,
            )

    def _stop_dispatch_thread(self, *, drain: bool) -> bool:
        """Join the result dispatcher before its socket is closed.

        Returns True once the thread has exited (or was never started), and
        False if it is still alive so the caller skips closing the ZMQ socket
        from another thread.
        """
        thread = getattr(self, "dispatch_result_thread", None)
        if thread is None or not thread.is_alive():
            return True
        if thread is threading.current_thread():
            stop_fn = getattr(thread, "stop", None)
            if callable(stop_fn):
                stop_fn()
            logger.warning(
                "Result dispatcher cannot join itself during shutdown")
            return False
        if drain:
            thread.join(timeout=self._DISPATCH_DRAIN_TIMEOUT_S)
        if thread.is_alive():
            thread.stop()
            thread.join(timeout=self._DISPATCH_STOP_TIMEOUT_S)
        if thread.is_alive():
            logger.warning(
                "Result dispatcher did not stop within shutdown timeout; "
                "leaving result_queue open to avoid cross-thread ZMQ close")
            return False
        return True

    def _abort_owned_session(self, reason: BaseException) -> None:
        """Force the worker world down, but only if this proxy created it.

        An externally owned (shared) session must stay alive for its owner to
        tear down.
        """
        if self._owns_mpi_session:
            self.mpi_session.shutdown_abort(reason=reason)

    def _fail_initialization(self,
                             error: BaseException,
                             cause: Optional[BaseException] = None):
        """Ordered teardown for every initialization-failure path.

        Abort strictly before marking: shutdown_abort() escalates to
        MPI_Abort only if its own blocking shutdown() overruns the grace
        period, and _mark_engine_dead() -> release_exit_joins() marks the
        pool dead, which forces that shutdown() non-blocking. Marking first
        would defang the abort and leave wedged ranks holding their weights.
        Every initialization failure must come through here so the ordering
        cannot be violated from a side entrance. Marking runs even if the
        abort itself raises, so the engine-dead bookkeeping (and the original
        initialization error) cannot be lost to a teardown failure.
        """
        # The abort can end this process (MPI_Abort) before the error reaches
        # the LLM boundary, so the classified hint is logged first.
        error.__cause__ = cause
        log_startup_error(error, "LLM initialization failed")
        root_cause = cause if cause is not None else error
        try:
            self._abort_owned_session(root_cause)
        except Exception as abort_error:  # noqa: BLE001 - teardown must not mask the init failure
            logger.error(f"Session abort failed during initialization "
                         f"teardown (continuing): {abort_error!r}")
        finally:
            self._close_offload_result_monitor()
            self._set_fatal_error(root_cause)
            if not self.doing_shutdown:
                self.pre_shutdown()
        raise error from cause

    def _detect_worker_death_during_init(self) -> Optional[BaseException]:
        """Detect a worker death without recording or tearing anything down.

        The runtime checks (_check_mpi_workers, _check_remote_worker_death)
        mark the engine dead as a side effect of detection, and marking
        before the abort would defang it (see _fail_initialization), so the
        init wait loop needs detection kept separate from handling.
        """
        dead_worker = self._worker_process_monitor.find_dead_worker()
        if dead_worker is not None:
            return RuntimeInitError(
                f"MPI worker rank {dead_worker.rank} (pid {dead_worker.pid}) "
                "exited unexpectedly",
                reason="worker_died")
        for fut in self.mpi_futures:
            if fut.done():
                # exception() raises CancelledError on a cancelled future,
                # which would escape the init wait loop without the ordered
                # teardown; a cancelled worker future still means this rank
                # can never come up, so report it as a death instead.
                exc = fut.exception() if not fut.cancelled() else None
                return exc or RuntimeInitError("MPI worker exited unexpectedly",
                                               reason="worker_died")
        check = getattr(self.mpi_session, "check_worker_error", None)
        if check is None:
            return None
        try:
            return check()
        except Exception as exc:  # noqa: BLE001 - detection must not die
            logger.debug(f"check_worker_error failed (ignored): {exc!r}")
            return None

    def _start_executor_workers(self, worker_kwargs):

        self_ref = weakref.ref(self)

        def mpi_done_callback(future: concurrent.futures.Future):
            # This is called when the MPI worker is done, so future.exception()
            # will not block.
            if future.exception() is not None:
                if self_ := self_ref():
                    self_._handle_worker_death(future.exception())

        tracer_init_kwargs = get_tracer().init_kwargs if enable_llm_tracer(
        ) else None
        # Only the architectures a worker cannot find for itself, and only as
        # module names. Built-ins come from the worker's own static index, and
        # naming a module rather than sending the class keeps the worker's zoo
        # lazy -- a class in this payload would be resolved while unpickling,
        # importing its module in every worker whether or not it is ever used.
        from tensorrt_llm._torch.models.modeling_utils import \
            export_external_model_modules
        torch.cuda.Stream()

        # Strip the tokenizer from worker_kwargs to avoid MPI pickle failures.
        # Tokenizers using trust_remote_code=True reference classes in the
        # dynamic 'transformers_modules' namespace that cannot be deserialized
        # on remote MPI worker nodes.  The tokenizer is not needed by workers
        # (it is only consumed by the proxy / rank-0 leader).
        mpi_worker_kwargs = {
            k: v
            for k, v in worker_kwargs.items() if k != 'tokenizer'
        }
        worker_process_identities_signal = (
            self.WORKER_PROCESS_IDENTITIES_SIGNAL
            if self._can_monitor_worker_processes() else None)

        with _StartupTimer("worker_submit_to_ready") as startup_timer:
            with startup_timer.phase("worker_submit"):
                self.mpi_futures = self.mpi_session.submit(
                    worker_main,
                    **mpi_worker_kwargs,
                    worker_cls=self.worker_cls,
                    tracer_init_kwargs=tracer_init_kwargs,
                    _torch_external_model_modules=export_external_model_modules(
                    ),
                    ready_signal=GenerationExecutorProxy.READY_SIGNAL,
                    worker_process_identities_signal=
                    worker_process_identities_signal,
                )

            self.workers_started = True

            with startup_timer.phase("worker_initialization_wait"):
                status = self._wait_for_executor_workers_ready()

            ready_signal, error_trace = status[:2]
            if ready_signal != GenerationExecutorProxy.READY_SIGNAL:
                logger.error(
                    f"Executor worker initialization error: {error_trace}")
                # The worker classified the error before pickling dropped its
                # cause chain; carry that onto the error raised here.
                info = status[2] if len(status) > 2 and isinstance(
                    status[2], StartupErrorInfo) else None
                self._fail_initialization(
                    wrap_worker_startup_error("Executor worker returned error",
                                              info), ready_signal)
            if len(status) >= 4 and isinstance(status[3], str) and status[3]:
                self._worker_response_shm_token = status[3]
            if len(status) >= 5 and isinstance(status[4], dict):
                self._offload_ready_ep = status[4]

        # Register the fast-death callback only after the world reported
        # ready: on an already-completed future, add_done_callback() runs the
        # callback synchronously right here, and _handle_worker_death ->
        # _mark_engine_dead() would mark the pool dead BEFORE
        # _fail_initialization's abort, defanging the MPI_Abort escalation.
        # Until this point _detect_worker_death_during_init() covers worker
        # deaths.
        for fut in self.mpi_futures:
            fut.add_done_callback(mpi_done_callback)

    def _wait_for_executor_workers_ready(self) -> tuple:
        """Wait for worker readiness while monitoring published processes."""
        worker_processes_registered = False

        while True:
            if self.worker_init_status_queue.poll(1):
                status = self.worker_init_status_queue.get()
                # Send ACK to the worker
                self.worker_init_status_queue.put("ACK")
                logger.info("get signal from executor worker")

                signal = status[0]
                if signal == self.WORKER_PROCESS_IDENTITIES_SIGNAL:
                    if len(status) != 3:
                        raise RuntimeError(
                            "Executor worker returned invalid process identities"
                        )
                    self._register_worker_processes(status)
                    worker_processes_registered = True
                    continue

                # Backward compatibility for workers that only publish their
                # identities together with READY.
                if (signal == self.READY_SIGNAL
                        and not worker_processes_registered):
                    self._register_worker_processes(status)
                return status

            death = self._detect_worker_death_during_init()
            if death is not None:
                # A non-leader rank that fails here has no status queue, so its
                # peers stay blocked in the init collective still holding their
                # share of the weights. Raising alone leaks them until job end
                # and makes the next blocking shutdown() hang instead of
                # reporting this failure.
                if is_worker_startup_error(death):
                    # The rank raised its classified error, which already names
                    # the rank, stage and root cause.
                    self._fail_initialization(death)
                message = f"Executor worker died during initialization: {death}"
                logger.error(message)
                self._fail_initialization(RuntimeError(message), death)
            self._handle_background_error()

    def _register_worker_processes(self, status: tuple) -> None:
        """Register identities returned by locally spawned MPI workers.

        Test session reuse replaces this module's ``MpiPoolSession`` class
        reference with a factory, so identify pool-backed sessions by excluding
        the external communication session types.
        """
        if self._can_monitor_worker_processes() and len(status) >= 3:
            worker_process_identities: List[WorkerProcessIdentity] = status[2]
            self._worker_process_monitor.register(worker_process_identities)

    def _can_monitor_worker_processes(self) -> bool:
        """Return whether the session uses locally spawned MPI workers."""
        return not isinstance(
            self.mpi_session,
            (MpiCommSession, RemoteMpiCommSessionClient),
        )

    def _abort_all_requests(self):
        # The results can be finished during this loop, so self._results may be changed.
        for result in list(self._results.values()):
            result.abort()

    def pre_shutdown(self):
        if not self.workers_started:
            return
        logger_debug('Proxy.pre_shutdown...\n', "yellow")

        with self._get_admission_lock():
            if self.doing_shutdown:
                return
            self.doing_shutdown = True

        self._worker_process_monitor.close()

        # Wake the error monitor thread immediately so it exits cleanly
        if hasattr(self, '_shutdown_event'):
            self._shutdown_event.set()

        self._wait_inflight_submits()
        with self._get_admission_lock():
            self._shutdown_aborts_started = True
        sender = getattr(self, "_request_sender", None)
        if sender is not None and hasattr(sender, "close_submissions"):
            sender.close_submissions()
        self._abort_all_requests()

        # Notify surviving workers to quit.  Send the sentinel when:
        #   (a) ``mpi_futures`` is empty -- the
        #       ``RemoteMpiCommSessionClient`` case where workers run in a
        #       separate ``mgmn_leader_node`` process (used by
        #       ``trtllm-llmapi-launch``) and ``submit()`` returns ``[]``.
        #       Without this branch the sentinel would be silently dropped
        #       and the ``dispatch_result_thread`` would block forever on
        #       ``result_queue.get()``.
        #   (b) at least one tracked worker future is still alive (covers
        #       the in-process ``MpiPoolSession`` / ``MpiCommSession`` cases
        #       and the partial-crash scenario where some workers exited
        #       early).
        # The original ``all(not f.done() ...)`` was vacuously True for an
        # empty list and therefore covered case (a) by accident.  Switching
        # to bare ``any(...)`` to better handle partial crashes regressed
        # case (a); keep both behaviours explicit.
        send_sentinel = not self.mpi_futures or any(not f.done()
                                                    for f in self.mpi_futures)
        try:
            self._close_request_sender(send_sentinel=send_sentinel)
        except Exception as exc:
            # Record sentinel send error so shutdown() still runs full
            # resource teardown (sockets, IPC dir, wire state, MPI session)
            # before surfacing the error.
            if getattr(self, "_shutdown_sentinel_error", None) is None:
                self._shutdown_sentinel_error = exc
            logger.error(
                f"Failed to send shutdown sentinel during pre_shutdown: {exc}")

    def _check_supervised_send_allowed(self) -> None:
        """Lock-free pre-send check so callers holding _thinking_lock never invert lock order."""
        if not getattr(self, "_is_supervised", False):
            return
        if (self._engine_dead or self._fatal_error is not None
                or getattr(self, "_ipc_dir_removed", False)):
            raise EngineDeadError(self._fatal_error)
        marker = getattr(self, "_engine_dead_marker", None)
        if marker is None:
            return
        try:
            if marker.exists():
                raw_detail = marker.read_text(encoding="utf-8",
                                              errors="replace").strip()
                if raw_detail:
                    for prefix in ("leader_dead:", "unavailable:"):
                        if raw_detail.startswith(prefix):
                            raw_detail = raw_detail[len(prefix):].strip()
                            break
                    raise EngineDeadError(
                        RuntimeError(raw_detail
                                     or "Supervised engine worker died"))
            if not marker.parent.exists():
                raise EngineDeadError(
                    RuntimeError(
                        "Supervised engine IPC directory removed after shutdown"
                    ))
        except OSError:
            return

    def _send_request(
        self,
        request: object,
        *,
        reserved_submission: bool = False,
        pre_signed_reg: Optional[bytes] = None,
        pre_built_frame: Optional[bytes] = None,
    ) -> bool:
        """Send a request to the rank-0 worker.

        With TRTLLM_PROXY_BATCH_REQUESTS=1 the request is pickled here, on the
        caller's thread, and ``_request_sender`` batches the bytes; otherwise
        it is put on ``request_queue`` directly. Either way the worker receives
        the request as it is now, and a request that cannot be pickled raises
        here.

        With TLLM_ENGINE_PROTO_MODE=auto|strict the request is sent as a
        serve_engine.v1 frame instead when it can be encoded. Frontend
        postprocessing keeps PostprocParams local.

        Returns:
            True if the request was sent or queued for delivery, False if it was
            dropped by a closed ``_request_sender`` during shutdown.
        """
        if (getattr(self, "_is_remote_offload_frontend", False)
                and isinstance(request, GenerationRequest)
                and _request_has_local_multimodal_handles(request)):
            raise ValueError(
                "Cross-node offloaded GEN frontend cannot transmit node-local "
                "multimodal tensor handles to remote GEN")
        is_submission = isinstance(request, GenerationRequest)
        dedup_key: Optional[tuple[str,
                                  int]] = (("cancel", request.id) if isinstance(
                                      request, CancellingRequest) else None)
        sender_for_wire: object = self._request_sender
        if ((is_submission or dedup_key is not None)
                and self._request_sender is not None
                and hasattr(self._request_sender, "close_submissions")):
            parent_sender = self._request_sender

            class _SenderPolicyView:

                def send(self, payload, *, on_drop=None):
                    if reserved_submission:
                        return parent_sender.send(payload,
                                                  on_drop=on_drop,
                                                  is_submission=is_submission,
                                                  dedup_key=dedup_key,
                                                  reserved_submission=True)
                    return parent_sender.send(payload,
                                              on_drop=on_drop,
                                              is_submission=is_submission,
                                              dedup_key=dedup_key)

            sender_for_wire = _SenderPolicyView()
        wire_mode = self._serve_engine_wire_mode
        if wire_mode != "off":
            original_request = None
            if (self._frontend_postproc_pool is not None and is_submission
                    and request.postproc_params is not None):
                original_request = request
                request = copy(request)
                request.postproc_params = None
            from .zmq_wire import proxy_send_request
            pre_send_check = (self._check_supervised_send_allowed if
                              (is_submission and getattr(
                                  self, "_is_supervised", False)) else None)
            if proxy_send_request(self.request_queue,
                                  request,
                                  mode=wire_mode,
                                  frontend_id=getattr(self, "_frontend_id", 0),
                                  request_sender=sender_for_wire,
                                  session_key=getattr(self, "_wire_session_key",
                                                      None),
                                  peer_protocol_minor=self.peer_protocol_minor,
                                  original_request=original_request,
                                  shm_token=getattr(self, "_request_shm_token",
                                                    None),
                                  pre_send_check=pre_send_check):
                return True
            # In strict mode a False return only occurs when a closed
            # _RequestSender dropped the frame during shutdown; never fall back
            # to pickle.
            if wire_mode == "strict":
                return False
            if self._request_sender is not None and (
                    getattr(self._request_sender, "_closed", False) or
                (is_submission and getattr(self._request_sender,
                                           "_submissions_closed", False))):
                return False
        coord = getattr(self, "_direct_meta_coordinator", None)
        if getattr(self, "_uses_direct_meta_coordinator", False):
            if coord is None:
                return False
        if coord is not None:
            if isinstance(request, GenerationRequest):
                if pre_signed_reg is not None and pre_built_frame is not None:
                    return coord.submit_prepared_request(
                        request.id,
                        pre_signed_reg,
                        pre_built_frame,
                        self._results.get(request.id),
                        reserved_slot=reserved_submission,
                    )
                reg_msg = ("REG_FP_SYNC", *build_direct_reg_fp_msg(request)[1:])
                req_to_send = request
                if request.postproc_params is not None:
                    req_to_send = copy(request)
                    req_to_send.postproc_params = None
                raw_frame = self.request_queue._prepare_data(req_to_send)
                return coord.submit_request(request.id, reg_msg, raw_frame,
                                            self._results.get(request.id))
            if isinstance(request, CancellingRequest):
                return coord.cancel_request(request.id)
            raw_ctrl = self.request_queue._prepare_data(request)
            return coord.send_control_frame(raw_ctrl)
        dmq = getattr(self, "_direct_ppw_meta_queues", None)
        reg_msg = None
        req_to_send = request
        if dmq is not None and isinstance(request, GenerationRequest):
            if self._request_sender is not None:
                raise RuntimeError(
                    "Direct postproc metadata lanes cannot be combined with "
                    "a background request writer (_RequestSender)")
            reg_msg = build_direct_reg_fp_msg(request)
            if request.postproc_params is not None:
                req_to_send = copy(request)
                req_to_send.postproc_params = None

        def _rollback_reg_fp() -> None:
            with self._direct_ppw_meta_lock:
                cur_dmq = getattr(self, "_direct_ppw_meta_queues", None)
                if not cur_dmq:
                    return
                try:
                    cur_dmq[request.id % len(cur_dmq)].put(
                        build_direct_dereg_fp_msg(request.id))
                except Exception as exc:
                    logger.warning(
                        f"Failed to roll back direct PPW metadata for client {request.id}: {exc}"
                    )

        if self._request_sender is None:
            reg_sent = False
            raw_frame: Optional[bytes] = None
            if reg_msg is not None and dmq is not None:
                # Serialize the authenticated GEN frame once before publishing
                # REG_FP so pickling failures never leave orphaned metadata.
                prepare = getattr(self.request_queue, "_prepare_data", None)
                send_raw = getattr(self.request_queue, "send_raw", None)
                if callable(prepare) and callable(send_raw):
                    raw_frame = prepare(req_to_send)
                else:
                    pickle.dumps(req_to_send)
                with self._direct_ppw_meta_lock:
                    cur_dmq = getattr(self, "_direct_ppw_meta_queues", None)
                    if not cur_dmq:
                        return False
                    cur_dmq[request.id % len(cur_dmq)].put(reg_msg)
                reg_sent = True
            try:
                if raw_frame is not None:
                    self.request_queue.send_raw(raw_frame)
                else:
                    self.request_queue.put(req_to_send)
            except Exception:
                if reg_sent:
                    _rollback_reg_fp()
                raise
            return True
        if (getattr(self._request_sender, "_bounded_offload", False)
                and not getattr(self._request_sender, "_batch_requests", True)):
            payload: Union[bytes,
                           _PrebuiltOffloadFrame] = _PrebuiltOffloadFrame(
                               self.request_queue._prepare_data(req_to_send))
        else:
            payload = pickle.dumps(req_to_send,
                                   protocol=pickle.HIGHEST_PROTOCOL)
        if getattr(self._request_sender, "_closed", False):
            return False
        if hasattr(self._request_sender, "close_submissions"):
            if reserved_submission:
                accepted = self._request_sender.send(
                    payload,
                    is_submission=is_submission,
                    dedup_key=dedup_key,
                    reserved_submission=True)
            else:
                accepted = self._request_sender.send(
                    payload, is_submission=is_submission, dedup_key=dedup_key)
        else:
            accepted = self._request_sender.send(payload)
        return accepted is not False

    def _close_request_sender(self, send_sentinel: bool = False) -> None:
        """Stop the request sender, if any, then send the shutdown sentinel if asked.

        The sentinel follows every queued request. It is sent by the thread
        that has been writing ``request_queue``: the sender thread once it has
        started, the caller otherwise.
        """
        sender: Optional[_RequestSender] = getattr(self, "_request_sender",
                                                   None)
        if sender is not None:
            send_sentinel = sender.close(timeout=5.0,
                                         send_sentinel=send_sentinel)
        if send_sentinel and self.request_queue is not None:
            _send_shutdown_sentinel(self.request_queue,
                                    self._serve_engine_wire_mode)

    def _get_next_client_id(self) -> int:
        client_id = super()._get_next_client_id()
        if self._num_frontends > 1:
            # Lane 0 follows the same namespace rule as attached frontends
            # so a long-lived counter can never bleed into the frontend-id
            # bits (a no-op re-encode until the counter wraps).
            client_id = namespace_client_id(0, client_id)
        return client_id

    def _cleanup_multi_frontend_ipc_dir(self) -> None:
        """Remove the launcher-owned multi-frontend ipc directory.

        Unlinking ipc socket paths does not disturb established zmq
        connections; it only prevents new connects.
        """
        ipc_dir = getattr(self, "_multi_frontend_ipc_dir", None)
        if ipc_dir is not None:
            shutil.rmtree(ipc_dir, ignore_errors=True)
            self._multi_frontend_ipc_dir = None

    def _cleanup_proxy_pending_shm(self) -> None:
        if self._serve_engine_wire_mode != "off":
            session_key = getattr(self, "_wire_session_key", None)
            if session_key is not None:
                if sys is None or sys.is_finalizing():
                    return
                from .zmq_wire import cleanup_proxy_pending_shm
                cleanup_proxy_pending_shm(getattr(self, "_frontend_id", 0),
                                          session_key=session_key)

    def _reset_proxy_wire_state(self,
                                *,
                                unlink_pending_shm: bool = True) -> None:
        logged_handles = getattr(self, "_wire_decode_logged_handles", None)
        if logged_handles is not None:
            logged_handles.clear()
        if self._serve_engine_wire_mode != "off":
            session_key = getattr(self, "_wire_session_key", None)
            if session_key is not None:
                if sys is None or sys.is_finalizing():
                    return
                from .zmq_wire import reset_proxy_wire_state
                reset_proxy_wire_state(getattr(self, "_frontend_id", 0),
                                       session_key=session_key,
                                       unlink_pending_shm=unlink_pending_shm)

    def _sweep_worker_response_shm(self) -> None:
        token = getattr(self, "_worker_response_shm_token", None)
        if not token or self._serve_engine_wire_mode == "off":
            return
        if sys is None or sys.is_finalizing():
            return
        self._worker_response_shm_token = None
        try:
            from ...contracts.engine.v1.wire_codec import sweep_shm_token
            sweep_shm_token(token)
        except Exception as exc:
            logger.debug(
                f"Failed to sweep worker response SHM token (ignored): {exc}")

    def _request_sender_still_alive(self) -> bool:
        sender: Optional[_RequestSender] = getattr(self, "_request_sender",
                                                   None)
        if sender is None:
            return False
        is_alive = getattr(sender, "is_alive", None)
        if callable(is_alive):
            return bool(is_alive())
        thread = getattr(sender, "_thread", None)
        return thread is not None and thread.is_alive()

    def _abandon_request_queue_if_sender_alive(self) -> bool:
        if not self._request_sender_still_alive():
            return False
        logger.warning(
            "Proxy request sender thread is still alive at teardown; "
            "skipping request_queue.close() to avoid closing a ZMQ socket "
            "from another thread")
        req_q = getattr(self, "request_queue", None)
        abandon = getattr(req_q, "abandon_on_del", None)
        if callable(abandon):
            abandon()
        return True

    def shutdown(self):
        if not getattr(self, "workers_started", False):
            self._close_frontend_services()
            sentinel_err: Optional[BaseException] = None
            try:
                self._close_request_sender()
            except Exception as exc:
                sentinel_err = exc
            self._abandon_request_queue_if_sender_alive()
            self._cleanup_multi_frontend_ipc_dir()
            self._reset_proxy_wire_state()
            if sentinel_err is not None:
                raise sentinel_err
            return

        if not self.doing_shutdown:
            self.pre_shutdown()

        logger_debug('Proxy.shutdown...\n', "yellow")

        # An abruptly-killed worker world (MPI_Abort, SIGKILL, OOM) never
        # completes its mpi4py futures: give them one short collective grace
        # instead of blocking on each, and skip the ones still pending.
        if self._engine_dead:
            concurrent.futures.wait(self.mpi_futures, timeout=5.0)
        else:
            # A worker that dies *after* delivering its results (e.g. a segfault
            # in its own teardown) queues no error, so _engine_dead is still
            # False. Bound the wait with one deadline shared by all futures so
            # that cannot wedge shutdown; pre_shutdown has already asked the
            # workers to quit.
            _, pending = concurrent.futures.wait(
                self.mpi_futures, timeout=self._WORKER_SHUTDOWN_TIMEOUT_S)
            if pending:
                stuck = [
                    i for i, f in enumerate(self.mpi_futures) if f in pending
                ]
                logger.warning(
                    f"MPI worker future(s) {stuck} did not complete within "
                    f"{self._WORKER_SHUTDOWN_TIMEOUT_S}s of shutdown; treating "
                    "the worker world as dead")
                # Route the rest of teardown through the dead-engine path:
                # skip the stuck futures, bound the dispatcher join and
                # abandon (rather than join) the session.
                self._mark_engine_dead(
                    TimeoutError(
                        f"MPI worker future(s) {stuck} timed out on shutdown"))

        for f in self.mpi_futures:
            if self._engine_dead and not f.done():
                continue
            try:
                f.result()
            except:
                # The errors are already captured in mpi_done_callback, ignored
                # here
                pass

        # step2: notify the background threads to quit
        if (hasattr(self, '_error_monitor_thread')
                and self._error_monitor_thread.is_alive() and
                threading.current_thread() is not self._error_monitor_thread):
            self._error_monitor_thread.join(timeout=5)

        dispatcher_stopped = self._stop_dispatch_thread(
            drain=not self._engine_dead)

        # Drain the profile-control executor before closing its sockets.
        # ``shutdown(wait=True)`` blocks until any in-flight
        # start_profile/stop_profile call has finished its
        # ``_wait_profile_ack`` round-trip on the owner thread, so we
        # don't tear ``profile_ack_queue`` out from under it.
        if hasattr(self, '_profile_control_executor'
                   ) and self._profile_control_executor is not None:
            self._profile_control_executor.shutdown(wait=True)
            self._profile_control_executor = None

        # step3: finish all remaining work
        self._close_frontend_services()

        # close the RPC client
        if self.rpc_client is not None:
            self.rpc_client.close()
            self.rpc_client = None

        # close all the sockets
        if (self.request_queue is not None
                and not self._abandon_request_queue_if_sender_alive()):
            self.request_queue.close()
        self.worker_init_status_queue.close()
        close_result_queue = dispatcher_stopped
        if not close_result_queue:
            with self._get_admission_lock():
                if getattr(self, "_dispatcher_exited", False):
                    close_result_queue = True
                else:
                    self._result_queue_close_deferred = True
        dispatcher_still_alive = not close_result_queue
        if close_result_queue:
            self._close_offload_result_monitor()
            self._finish_pending_requests()
            self.result_queue.close()
        else:
            abandon = getattr(self.result_queue, "abandon_on_del", None)
            if callable(abandon):
                abandon()
        if self._resource_governor_queue is not None:
            self._resource_governor_queue.close()
        self._cleanup_multi_frontend_ipc_dir()
        # ``profile_ack_queue`` is only torn down here because the
        # owning ``_profile_control_executor`` was just drained above.
        if self.profile_ack_queue is not None:
            self.profile_ack_queue.close()
        self._reset_proxy_wire_state()

        mpi_futures = getattr(self, "mpi_futures", None)
        rank0_gone = bool(getattr(self, "_rank0_process_dead",
                                  False)) or (bool(mpi_futures)
                                              and all(f.done()
                                                      for f in mpi_futures))
        if (not dispatcher_still_alive and rank0_gone
                and getattr(self, "_num_frontends", 1) <= 1):
            self._sweep_worker_response_shm()

        self.workers_started = False
        if self._owns_mpi_session:
            if self._engine_dead:
                # Anything joining a dead worker world blocks forever.
                self.mpi_session.abandon()
            else:
                self.mpi_session.shutdown()
                if (not dispatcher_still_alive
                        and getattr(self, "_num_frontends", 1) <= 1
                        and not isinstance(self.mpi_session,
                                           RemoteMpiCommSessionClient)):
                    self._sweep_worker_response_shm()

        # Process the errors in-case error during shutting down the threads
        try:
            self._handle_background_error()
        finally:
            if enable_llm_debug():
                print_alive_threads()

        sentinel_err = getattr(self, "_shutdown_sentinel_error", None)
        if sentinel_err is not None:
            self._shutdown_sentinel_error = None
            raise sentinel_err

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Low-level API to the executor.

        Returns a "future" GenerationResult which can be waited.
        Forwards the request to the workers through the request queue.
        """

        if self._engine_dead or self._fatal_error is not None:
            _release_unsubmitted_request_exports(request)
            raise EngineDeadError(self._fatal_error)
        if getattr(self, "doing_shutdown", False):
            _release_unsubmitted_request_exports(request)
            raise EngineDeadError(RuntimeError("Executor is shutting down"))
        if not self.check_offload_generation_ready():
            _release_unsubmitted_request_exports(request)
            raise OffloadNotReadyError(
                "Offloaded generation PostprocWorkers are not connected to GEN")
        if (getattr(self, "_is_remote_offload_frontend", False)
                and _request_has_local_multimodal_handles(request)):
            _release_unsubmitted_request_exports(request)
            raise ValueError(
                "Offloaded generation frontend cannot forward node-local "
                "multimodal shared-memory/IPC tensor handles to remote GEN")

        self._start_dispatch_threads()

        request.set_id(self._get_next_client_id())
        logprob_params = self._get_logprob_params(request)
        wire_request = request
        thinking = None
        sp = getattr(request, "sampling_params", None)
        processor = getattr(sp, "logits_processor", None)
        if getattr(self, "_serve_engine_wire_mode",
                   "off") == "strict" and isinstance(
                       processor, ThinkingBudgetLogitsProcessor):
            if processor.thinking_token_budget < 0:
                wire_request = copy(request)
                wire_request.sampling_params = copy(request.sampling_params)
                wire_request.sampling_params.logits_processor = None
            else:
                from .zmq_wire import ProxyThinkingBudget
                effective_max_tokens = sp.max_tokens
                if effective_max_tokens is not None:
                    effective_max_tokens -= len(sp._decoder_output_token_prefix)
                if self._engine_max_seq_len:
                    cp_size = getattr(self, "_engine_cp_size", 1) or 1
                    prompt_len = len(request.prompt_token_ids)
                    if getattr(self,
                               "_engine_max_seq_len_counts_whole_sequence",
                               False):
                        budgeted_prompt_len = prompt_len
                    else:
                        budgeted_prompt_len = int(prompt_len / cp_size)
                    available = self._engine_max_seq_len - budgeted_prompt_len
                    effective_max_tokens = (
                        available if effective_max_tokens is None else min(
                            effective_max_tokens, available))
                thinking = ProxyThinkingBudget(request, processor,
                                               effective_max_tokens)
                wire_request = thinking.request

        prev_wire_generated_only = getattr(request, "_wire_generated_only",
                                           False)
        if wire_request is not request:
            request._wire_generated_only = True

        # Requests that read their full prompt keep it (see prompt_tail.py).
        prompt_tail = getattr(self, "_prompt_tail", None)
        if prompt_tail is not None:
            tail = prompt_tail(request)
            if tail:
                wire_request._prompt_tail_tokens = tail

        # Pre-sign direct metadata and reserve bounded writer slots BEFORE
        # admitting the request into self._results.
        coord = getattr(self, "_direct_meta_coordinator", None)
        uses_coord = bool(getattr(self, "_uses_direct_meta_coordinator", False))
        sender = getattr(self, "_request_sender", None)
        pre_signed_reg: Optional[bytes] = None
        pre_built_frame: Optional[bytes] = None
        coord_reserved = False
        sender_reserved = False
        reserved_consumed = False

        result = None
        sent = False
        admitted = False
        try:
            if uses_coord:
                if coord is None:
                    raise EngineDeadError(
                        RuntimeError("Direct postproc coordinator is closed"))
                reg_msg = ("REG_FP_SYNC",
                           *build_direct_reg_fp_msg(wire_request)[1:])
                req_to_send = wire_request
                if wire_request.postproc_params is not None:
                    req_to_send = copy(wire_request)
                    req_to_send.postproc_params = None
                pre_signed_reg = coord.sign_registration(reg_msg)
                pre_built_frame = self.request_queue._prepare_data(req_to_send)
                if not coord.try_reserve_slot(request.id):
                    if coord.is_closing_or_failed:
                        raise EngineDeadError(coord.fatal_error or RuntimeError(
                            "Direct postproc coordinator is shutting down"))
                    raise RequestQueueFullError(
                        "Direct postproc registration grant lane is saturated")
                coord_reserved = True
            elif (sender is not None
                  and getattr(sender, "_bounded_offload", False)):
                if not sender.try_reserve_submission():
                    if (getattr(sender, "_closed", False)
                            or getattr(sender, "_submissions_closed", False)
                            or self._engine_dead
                            or self._fatal_error is not None
                            or getattr(self, "doing_shutdown", False)):
                        raise EngineDeadError(self._fatal_error or RuntimeError(
                            "Proxy request sender is shutting down"))
                    raise RequestQueueFullError(
                        "Offloaded generation request queue is saturated")
                sender_reserved = True

            result = GenerationResult(
                request,
                background_error_handler=self._handle_background_error,
                executor=self,
                disaggregated_params=request.disaggregated_params,
                logprob_params=logprob_params)
            lock = getattr(self, "_thinking_lock", None)
            with self._get_admission_lock():
                if self._engine_dead or self._fatal_error is not None:
                    raise EngineDeadError(self._fatal_error)
                if lock is not None:
                    with lock:
                        if getattr(self, "doing_shutdown", False):
                            raise EngineDeadError(
                                RuntimeError("Frontend is shutting down"))
                        self._results[request.id] = result
                        if thinking is not None:
                            self._thinking_requests[request.id] = thinking
                else:
                    if getattr(self, "doing_shutdown", False):
                        raise EngineDeadError(
                            RuntimeError("Frontend is shutting down"))
                    self._results[request.id] = result
                self._inflight_submits = getattr(self, "_inflight_submits",
                                                 0) + 1
                admitted = True

            # Close the submit-vs-death race: _mark_engine_dead() runs on the
            # error-monitor thread and its one-shot sweep snapshots _results, so a
            # result registered just after that snapshot would never be unblocked
            # and would hang forever on a dead worker. Re-check after registering
            # and fail fast if the engine died in that window.
            if self._engine_dead or self._fatal_error is not None:
                raise EngineDeadError(self._fatal_error)

            with self._get_admission_lock():
                if getattr(self, "_shutdown_aborts_started", False):
                    raise EngineDeadError(
                        RuntimeError("Frontend is shutting down"))

            with nvtx_range_debug("request_queue.put"):
                if coord_reserved or sender_reserved:
                    reserved_consumed = True
                    sent = self._send_request(
                        wire_request,
                        reserved_submission=True,
                        pre_signed_reg=pre_signed_reg,
                        pre_built_frame=pre_built_frame,
                    ) is not False
                else:
                    sent = self._send_request(wire_request) is not False
        finally:
            if not reserved_consumed:
                if coord_reserved and coord is not None:
                    coord.release_slot(request.id)
                if sender_reserved and sender is not None:
                    sender.release_reservation()
            if admitted:
                late_abort = False
                get_cond = getattr(self, "_get_admission_cond", None)
                cond = (get_cond() if get_cond is not None else
                        GenerationExecutorProxy._get_admission_cond(self))
                with cond:
                    if sent and getattr(self, "_shutdown_aborts_started",
                                        False):
                        late_abort = True
                if late_abort:
                    try:
                        self.abort_request(request.id)
                    except Exception:  # noqa: BLE001 - best-effort late cancel
                        pass
                with cond:
                    self._inflight_submits = max(
                        0,
                        getattr(self, "_inflight_submits", 1) - 1)
                    if self._inflight_submits == 0:
                        cond.notify_all()
            # A request that never reached the worker gets no response.
            if not sent:
                if result is not None:
                    self._retire_postprocessed_result(request.id, result)
                if hasattr(request, "_wire_generated_only"):
                    request._wire_generated_only = prev_wire_generated_only
                _release_unsubmitted_request_exports(request)

        self._handle_background_error()

        if not sent:
            if self._engine_dead or self._fatal_error is not None:
                raise EngineDeadError(
                    self._fatal_error or
                    "Proxy request sender rejected submission during shutdown")
            sender = getattr(self, "_request_sender", None)
            if (sender is not None and not getattr(sender, "_closed", False)
                    and not getattr(sender, "_submissions_closed", False)
                    and not getattr(self, "doing_shutdown", False)):
                if getattr(sender, "_bounded_offload", False):
                    raise RequestQueueFullError(
                        "Offloaded generation request queue is saturated")
                raise RuntimeError(
                    "Proxy request sender rejected submission: request queue is full"
                )
            raise RuntimeError(
                "Proxy request sender rejected submission during shutdown")

        return result

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        non_block: bool = False,
        unique_reply_rank: Optional[int] = None,
        target_ranks: Optional[Union[int, List[int]]] = None,
    ) -> List:
        """Execute a method call on the rank-0 GPU worker via the RPC client.

        Rank-0 RPC shim used for uniform dispatch from
        :meth:`~tensorrt_llm.llmapi.llm.LLM._collective_rpc`.  Most methods
        require ``model_world_size == 1``; ``sleep`` and ``wakeup`` are
        explicitly allowed for multi-rank deployments because
        :meth:`~tensorrt_llm.executor.base_worker.BaseWorker.sleep` and
        :meth:`~tensorrt_llm.executor.base_worker.BaseWorker.wakeup` handle
        cross-rank coordination internally via the control communicator.

        Args:
            method: Name of the worker method to invoke.
            args: Positional arguments forwarded to the worker method.
            kwargs: Keyword arguments forwarded to the worker method.
            non_block: If ``True``, return a ``Future`` without waiting.
            unique_reply_rank: Must be ``None``.
            target_ranks: Must be ``None``.

        Returns:
            A list containing the single return value when ``non_block=False``,
            or a list containing the pending
            :class:`~concurrent.futures.Future` when ``non_block=True``.

        Raises:
            RuntimeError: If the RPC client has not been initialised yet.
            NotImplementedError: If ``model_world_size > 1`` and the method
                is not in the allowed-methods set (currently ``sleep`` and
                ``wakeup``), or if ``unique_reply_rank`` or ``target_ranks``
                are provided.
        """
        if self._proto_admin_client is not None and method in ("sleep",
                                                               "wakeup"):
            _check_collective_rpc_guard(self.model_world_size,
                                        unique_reply_rank,
                                        target_ranks,
                                        method=method)
            return self._collective_memory_control(method, args, kwargs or {},
                                                   non_block)
        if self.rpc_client is None:
            raise RuntimeError(
                "RPC client is not initialised — collective_rpc() cannot be "
                "called before the executor workers have started.")
        _check_collective_rpc_guard(self.model_world_size,
                                    unique_reply_rank,
                                    target_ranks,
                                    method=method)
        kwargs = kwargs or {}
        remote_call = getattr(self.rpc_client, method)(*args, **kwargs)
        if non_block:
            return [remote_call.remote_future()]
        return [remote_call.remote()]

    def _collective_memory_control(self, method: str, args: tuple, kwargs: dict,
                                   non_block: bool) -> list:
        from ...contracts.engine.v1.bindings import control_pb2
        from ...executor.zmq_wire.control import ControlMethod

        # The rank-0 worker coordinates these commands with peer ranks.
        command_kwargs = dict(kwargs)
        tag_arg = f"{method}_tags"
        if tag_arg in command_kwargs:
            command_kwargs["tags"] = command_kwargs.pop(tag_arg)
        if args:
            if len(args) != 1 or command_kwargs:
                raise TypeError(f"{method} expects one list of memory tags")
            command_kwargs["tags"] = args[0]
        if "tags" in command_kwargs:
            explicit_tags = command_kwargs["tags"]
            if explicit_tags is None:
                command_kwargs.pop("tags")
            else:
                tag_list = list(explicit_tags)
                if not tag_list:
                    # Protobuf omits empty repeated fields (server treats empty as all
                    # runtime tags). Keep an explicit empty list a no-op like legacy RPC.
                    if not non_block:
                        return [None]
                    done = concurrent.futures.Future()
                    done.set_result(None)
                    return [done]
                command_kwargs["tags"] = tag_list
        if method == "sleep":
            request = control_pb2.AdminRequest(sleep=control_pb2.SleepCommand(
                **command_kwargs))
        else:
            request = control_pb2.AdminRequest(wakeup=control_pb2.WakeupCommand(
                **command_kwargs))
        client = self._proto_admin_client
        assert client is not None
        if not non_block:
            client.call(ControlMethod.ADMIN, request, timeout=180.0)
            return [None]

        future = client.submit(ControlMethod.ADMIN, request, timeout=180.0)
        result = concurrent.futures.Future()

        def complete(response: concurrent.futures.Future) -> None:
            if result.set_running_or_notify_cancel():
                if response.cancelled():
                    result.set_exception(concurrent.futures.CancelledError())
                elif (error := response.exception()) is not None:
                    result.set_exception(error)
                else:
                    result.set_result(None)

        future.add_done_callback(complete)
        return [result]

    def _poll_control_stats(self, timeout: Optional[float], *,
                            kv_events: bool) -> list[dict]:
        from ...contracts.engine.v1.bindings import control_pb2, stats_pb2
        from ...executor.zmq_wire.control import ControlMethod
        from ...executor.zmq_wire.control_stats import (
            iteration_stats_to_native, kv_event_to_native)

        client = self._proto_control_client
        assert client is not None
        deadline = time.monotonic() + (timeout or 0)
        while True:
            call_timeout = max(1.0, deadline - time.monotonic())
            if kv_events:
                response = client.call(ControlMethod.GET_KV_EVENTS,
                                       control_pb2.GetKvEventsRequest(),
                                       timeout=call_timeout)
                assert isinstance(response, stats_pb2.KvEventBatch)
                rows = [kv_event_to_native(event) for event in response.events]
            else:
                response = client.call(
                    ControlMethod.GET_ITERATION_STATS,
                    control_pb2.GetIterationStatsRequest(consume=True),
                    timeout=call_timeout)
                assert isinstance(response,
                                  control_pb2.GetIterationStatsResponse)
                rows = [
                    iteration_stats_to_native(stat) for stat in response.stats
                ]
            remaining = deadline - time.monotonic()
            if rows or remaining <= 0:
                return rows
            time.sleep(min(0.1, remaining))

    def get_stats(self, timeout: float) -> List[dict]:
        """Get iteration statistics from the runtime via RPC.

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            List[dict]: A list of runtime stats as dict.
        """
        if getattr(self, "_proto_control_client", None) is not None:
            return self._poll_control_stats(timeout, kv_events=False)

        if self.rpc_client is None:
            logger.warning("RPC client not initialized, cannot get stats")
            return []

        # Allow transport overhead beyond the worker's queue wait, while
        # bounding the client even if the worker never replies.
        stats = self.rpc_client.fetch_stats_wait_async(timeout=timeout).remote(
            timeout=None if timeout is None else timeout + 1.0)
        return [json.loads(s) if isinstance(s, str) else s for s in stats]

    get_iteration_stats = get_stats

    def get_kv_cache_capacity(self) -> dict:
        """Get static primary/GPU KV cache capacity from the runtime via RPC."""
        if getattr(self, "_proto_control_client", None) is not None:
            from ...contracts.engine.v1.bindings import control_pb2
            from ...executor.zmq_wire.control import (ControlMethod,
                                                      ZmqControlError)

            try:
                capacity = self._proto_control_client.call(
                    ControlMethod.GET_KV_CAPACITY,
                    control_pb2.GetKvCapacityRequest(),
                    timeout=1.0)
            except (ZmqControlError, TimeoutError, zmq.ZMQError) as exc:
                logger.debug(
                    f"Error fetching KV capacity via control RPC: {exc}")
                return {}
            assert isinstance(capacity, control_pb2.KvCapacityResponse)
            if not (capacity.max_blocks or capacity.tokens_per_block):
                return {}
            result = {
                "maxNumBlocks": capacity.max_blocks,
                "tokensPerBlock": capacity.tokens_per_block,
                "maxNumTokens": capacity.max_tokens,
            }
            if capacity.kv_events_enabled:
                result["kvEventsEnabled"] = True
            if capacity.host_blocks:
                result["hostBlocks"] = capacity.host_blocks
            return result

        if self.rpc_client is None:
            logger.warning(
                "RPC client not initialized, cannot get kv cache capacity")
            return {}

        try:
            capacity = self.rpc_client.fetch_kv_cache_capacity_async().remote(
                timeout=1.0)
            if isinstance(capacity, str):
                capacity = json.loads(capacity)
            return capacity if isinstance(capacity, dict) else {}
        except (RPCError, json.JSONDecodeError) as e:
            logger.debug(f"Error fetching kv cache capacity via RPC: {e}")
            return {}

    def get_openengine_discovery(self) -> dict:
        """Get startup OpenEngine discovery through its dedicated worker RPC."""
        if self.rpc_client is None:
            return {}
        try:
            discovery = self.rpc_client.fetch_openengine_discovery_async(
            ).remote(timeout=1.0)
            if isinstance(discovery, str):
                discovery = json.loads(discovery)
            return discovery if isinstance(discovery, dict) else {}
        except (RPCError, json.JSONDecodeError) as error:
            logger.debug(
                f"Error fetching OpenEngine discovery via RPC: {error}")
            return {}

    def get_kv_cache_load(self) -> dict:
        """Get a primary/GPU KV cache load snapshot via RPC."""
        if getattr(self, "_proto_control_client", None) is not None:
            from ...contracts.engine.v1.bindings import control_pb2
            from ...executor.zmq_wire.control import (ControlMethod,
                                                      ZmqControlError)

            try:
                load = self._proto_control_client.call(
                    ControlMethod.GET_LOAD,
                    control_pb2.GetLoadRequest(),
                    timeout=1.0)
            except (ZmqControlError, TimeoutError, zmq.ZMQError) as exc:
                logger.debug(f"Error fetching KV load via control RPC: {exc}")
                return {}
            assert isinstance(load, control_pb2.LoadInfo)
            if not load.ListFields():
                return {}
            return {
                "timestampUnixNanos":
                load.sampled_at_unix_nanos,
                "usedKvBlocks":
                load.kv_blocks_used,
                "totalKvBlocks":
                load.kv_blocks_total,
                "freeKvBlocks":
                load.kv_blocks_free if load.HasField("kv_blocks_free") else max(
                    0, load.kv_blocks_total - load.kv_blocks_used),
                "inflightHandles":
                load.inflight_handles,
                "runningRequests":
                load.running_requests,
                "waitingRequests":
                load.queued_requests,
                "ranks": [{
                    "rank": rank.dp_rank,
                    "timestampUnixNanos": rank.sampled_at_unix_nanos,
                    "usedKvBlocks": rank.kv_blocks_used,
                    "totalKvBlocks": rank.kv_blocks_total,
                    "runningRequests": rank.running_requests,
                    "queuedRequests": rank.queued_requests,
                    "runningTokens": rank.running_tokens,
                    "waitingTokens": rank.waiting_tokens,
                } for rank in load.per_dp_rank],
            }

        if self.rpc_client is None:
            logger.warning(
                "RPC client not initialized, cannot get kv cache load")
            return {}

        try:
            load = self.rpc_client.fetch_kv_cache_load_async().remote(
                timeout=1.0)
            if isinstance(load, str):
                load = json.loads(load)
            return load if isinstance(load, dict) else {}
        except (RPCError, json.JSONDecodeError) as e:
            logger.debug(f"Error fetching kv cache load via RPC: {e}")
            return {}

    def get_disaggregated_params(self) -> dict:
        """Get disaggregated params from worker runtime via RPC."""
        if self.rpc_client is None:
            logger.warning(
                "RPC client not initialized, cannot get disaggregated params")
            return {}
        try:
            params = self.rpc_client.get_disaggregated_params().remote()
            return params if isinstance(params, dict) else {}
        except RPCError as e:
            logger.warning(f"Error fetching disaggregated params via RPC: {e}")
            return {}

    def get_data_transceiver_state(self) -> bytes:
        """Get serialized DataTransceiverState from worker runtime via RPC."""
        if getattr(self, "_proto_control_client", None) is not None:
            from ...contracts.engine.v1.bindings import control_pb2
            from ...executor.zmq_wire.control import ControlMethod

            response = self._proto_control_client.call(
                ControlMethod.GET_TRANSCEIVER_STATE,
                control_pb2.GetTransceiverStateRequest())
            assert isinstance(response, control_pb2.GetTransceiverStateResponse)
            return response.state
        if self.rpc_client is None:
            return b""
        try:
            return self.rpc_client.get_data_transceiver_state().remote()
        except RPCError as e:
            logger.error(f"Error fetching data transceiver state via RPC: {e}")
            raise

    def get_startup_metrics(self) -> dict | None:
        """Get rank-0 startup metrics, or ``None`` if the RPC is unavailable."""
        if self.rpc_client is None:
            logger.warning(
                "RPC client not initialized, cannot get startup metrics")
            return None
        try:
            metrics = self.rpc_client.get_startup_metrics().remote()
            return metrics if isinstance(metrics, dict) else None
        except RPCError as e:
            logger.warning(f"Error fetching startup metrics via RPC: {e}")
            return None

    def get_engine_config(self) -> dict:
        """Get rank-0 resolved engine config metadata via RPC."""
        if self.rpc_client is None:
            return {}
        try:
            config = self.rpc_client.get_engine_config().remote()
            return config if isinstance(config, dict) else {}
        except RPCError as e:
            logger.debug(f"Error fetching engine config via RPC: {e}")
            return {}

    def aget_stats(self, timeout: float) -> IterationResult:
        """Get iteration statistics from the runtime via RPC (async).

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            IterationResult: An async iterable object containing runtime stats.
        """
        # Initialize iteration result if needed
        self._maybe_initialize_iteration_results()

        if self._iter_stats_result is None:
            logger.warning("Iteration statistics are not available yet.")
            from .executor import empty_async_iterable
            return empty_async_iterable()

        # Fetch stats via RPC and populate the result
        try:
            if getattr(self, "_proto_control_client", None) is not None:
                stats = [json.dumps(row) for row in self.get_stats(timeout)]
            else:
                stats = self.rpc_client.fetch_stats_wait_async(
                    timeout=timeout).remote(
                        timeout=None if timeout is None else timeout + 1.0)
        except Exception as e:
            logger.debug(f"Error fetching stats via RPC: {e}")
            stats = []

        for stat in stats:
            self._iter_stats_result.queue.put(stat)

        self._iter_stats_result.set_timeout(timeout)
        return self._iter_stats_result

    def get_kv_events(self, timeout: float) -> List[dict]:
        """Get iteration KV events from the runtime via RPC.

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            List[dict]: A list of runtime events as dict.
        """
        if getattr(self, "_proto_control_client", None) is not None:
            from ...executor.zmq_wire.control import ZmqControlError

            try:
                return self._poll_control_stats(timeout, kv_events=True)
            except (ZmqControlError, TimeoutError, zmq.ZMQError) as exc:
                logger.error(f"Error fetching KV events via control RPC: {exc}")
                return []

        if self.rpc_client is None:
            logger.warning("RPC client not initialized, cannot get kv events")
            return []

        try:
            events = self.rpc_client.fetch_kv_cache_events_wait_async(
                timeout=timeout).remote()
            return [json.loads(e) if isinstance(e, str) else e for e in events]
        except Exception as e:
            logger.error(f"Error fetching kv events via RPC: {e}")
            return []

    def aget_kv_events(self, timeout: float) -> IterationResult:
        """Get iteration KV events from the runtime via RPC (async).

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            IterationResult: An async iterable object containing runtime events.
        """
        # Initialize iteration result if needed
        self._maybe_initialize_iteration_results()

        if self._iter_kv_events_result is None:
            from .executor import empty_async_iterable
            return empty_async_iterable()

        # Fetch kv events via RPC and populate the result
        try:
            if getattr(self, "_proto_control_client", None) is not None:
                events = [
                    json.dumps(row) for row in self.get_kv_events(timeout)
                ]
            else:
                events = self.rpc_client.fetch_kv_cache_events_wait_async(
                    timeout=timeout).remote()
        except Exception as e:
            logger.debug(f"Error fetching kv events via RPC: {e}")
            events = []

        for event in events:
            self._iter_kv_events_result.queue.put(event)

        self._iter_kv_events_result.set_timeout(timeout)
        return self._iter_kv_events_result

    aget_iteration_stats = aget_stats

    def __del__(self):
        self.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()
        return False  # propagate the exception


def _contains_shared_tensor_handle(
    obj: object,
    is_shared_fn: Optional[Callable[[object], bool]] = None,
) -> bool:
    """Return True if ``obj`` contains any node-local shared-tensor handle dict."""
    if obj is None:
        return False
    if isinstance(obj, dict):
        if is_shared_fn is not None and is_shared_fn(obj):
            return True
        if is_shared_fn is None and "method_key" in obj and "storage_handle" in obj:
            return True
        return any(
            _contains_shared_tensor_handle(v, is_shared_fn)
            for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_shared_tensor_handle(v, is_shared_fn) for v in obj)
    return False


def _request_has_local_multimodal_handles(request: GenerationRequest) -> bool:
    """Return True if ``request`` carries node-local shared-memory/CUDA handles."""
    mm = getattr(request, "multimodal_params", None)
    if mm is not None and _contains_shared_tensor_handle(
            getattr(mm, "multimodal_data", None),
            getattr(mm, "_is_shared_tensor_dict", None)):
        return True
    dp = getattr(request, "disaggregated_params", None)
    if dp is not None:
        if (getattr(dp, "multimodal_embedding_handles", None)
                or getattr(dp, "mrope_position_ids_handle", None) is not None or
                getattr(dp, "mrope_position_deltas_handle", None) is not None):
            return True
    return False


class _DirectMetaGrantCoordinator:
    """Per-lane DEALER/ROUTER grant coordinator for offloaded direct postproc.

    Releases an attached frontend's pre-serialized request frame to GEN only
    after the owning PostprocWorker confirms ``("GRANT", client_id)`` on its
    local metadata lane, without blocking the HTTP event loop or healthy
    neighbor lanes.
    """

    _MAX_PENDING_GRANTS_PER_LANE = 256
    _MAX_PENDING_WITHDRAWALS_PER_LANE = 256
    _DEREG_RETRY_INTERVAL_S = 0.5
    _DEREG_MAX_ATTEMPTS = 6

    def __init__(
        self,
        proxy: "GenerationExecutorFrontendProxy",
        meta_addrs: List[str],
        meta_hmac: bytes,
        request_queue: IpcQueue,
        *,
        frontend_id: int,
        grant_timeout_s: float = 10.0,
        close_timeout_s: float = 2.0,
    ) -> None:
        self._proxy = proxy
        self._frontend_id = int(frontend_id)
        self._meta_addrs = list(meta_addrs)
        self._meta_hmac = meta_hmac
        self._request_queue = request_queue
        self._grant_timeout_s = float(grant_timeout_s)
        self._close_timeout_s = float(close_timeout_s)
        self._ipc_dir: Optional[Path] = None
        if self._meta_addrs and self._meta_addrs[0].startswith("ipc://"):
            self._ipc_dir = Path(self._meta_addrs[0][len("ipc://"):]).parent

        self._lock = threading.Lock()
        self._submissions_closed = False
        self._closing = False
        self._closed = False
        self._fatal_error: Optional[BaseException] = None
        self._close_error: Optional[BaseException] = None
        self._num_lanes = len(self._meta_addrs)
        self._reserved_slots: list[int] = [0 for _ in range(self._num_lanes)]
        # Each lane's unsettled requests = reserved + to_send + in_flight
        # + gen_pending + dereg_to_send + dereg_in_flight <= _MAX_PENDING_GRANTS_PER_LANE,
        # which reserves rollback capacity for every admitted request.
        self._to_send: list[collections.deque[tuple[
            int, bytes, bytes, Optional[GenerationResult]]]] = [
                collections.deque() for _ in range(self._num_lanes)
            ]
        self._in_flight: list[dict[int,
                                   tuple[bytes, Optional[GenerationResult],
                                         float]]] = [
                                             {} for _ in range(self._num_lanes)
                                         ]
        self._gen_pending_cids: list[set[int]] = [
            set() for _ in range(self._num_lanes)
        ]
        self._dereg_to_send: list[collections.deque[tuple[int, int]]] = [
            collections.deque() for _ in range(self._num_lanes)
        ]
        self._dereg_queued_cids: list[set[int]] = [
            set() for _ in range(self._num_lanes)
        ]
        # cid -> (next_retry_monotonic, attempts_sent)
        self._dereg_in_flight: list[dict[int, tuple[float, int]]] = [
            {} for _ in range(self._num_lanes)
        ]
        self._cancelled_before_send: set[int] = set()
        # Single FIFO outbox to GEN: ("REQ", cid, wid, raw_frame, res) or
        # ("CTRL", cid_or_none, None, raw_ctrl, None).
        self._gen_outbox: collections.deque[
            tuple[str, Optional[int], Optional[int], bytes,
                  Optional[GenerationResult]]] = collections.deque()
        self._pending_cancel_cids: set[int] = set()

        self._ctx = zmq.Context()
        wake_ep = f"inproc://direct_meta_wake_{id(self)}"
        self._wake_rx = self._ctx.socket(zmq.PAIR)
        self._wake_rx.setsockopt(zmq.LINGER, 0)
        self._wake_rx.bind(wake_ep)
        self._wake_tx = self._ctx.socket(zmq.PAIR)
        self._wake_tx.setsockopt(zmq.LINGER, 0)
        self._wake_tx.connect(wake_ep)
        self._wake_lock = threading.Lock()

        # Transfer request_queue socket ownership to the coordinator thread.
        self._request_queue.transfer_thread_ownership()
        self._ready_evt = threading.Event()
        self._init_error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"frontend_{frontend_id}_direct_meta_grant",
            daemon=True,
        )
        self._thread.start()
        self._ready_evt.wait(timeout=5.0)
        if self._init_error is not None:
            self.close()
            raise self._init_error

    @property
    def is_closing_or_failed(self) -> bool:
        with self._lock:
            return (self._submissions_closed or self._closing or self._closed
                    or self._fatal_error is not None)

    @property
    def fatal_error(self) -> Optional[BaseException]:
        with self._lock:
            return self._fatal_error

    def _lane_unsettled_locked(self, wid: int) -> int:
        return (self._reserved_slots[wid] + len(self._to_send[wid]) +
                len(self._in_flight[wid]) + len(self._gen_pending_cids[wid]) +
                len(self._dereg_to_send[wid]) + len(self._dereg_in_flight[wid]))

    def _enqueue_dereg_locked(self,
                              wid: int,
                              cid: int,
                              attempts: int = 0) -> None:
        if cid in self._dereg_queued_cids[wid] or cid in self._dereg_in_flight[
                wid]:
            return
        self._dereg_queued_cids[wid].add(cid)
        self._dereg_to_send[wid].append((cid, attempts))

    def _wake(self) -> None:
        with self._wake_lock:
            if self._wake_tx is None:
                return
            try:
                self._wake_tx.send(b"1", flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass

    def _sign_meta(self, obj: object) -> bytes:
        import hashlib
        import hmac as _hmac
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        sig = _hmac.new(self._meta_hmac, payload, hashlib.sha256).digest()
        return payload + sig

    def sign_registration(self, reg_msg: tuple) -> bytes:
        """Pickle and HMAC-sign a registration tuple before admission."""
        return self._sign_meta(reg_msg)

    def _parse_meta(self, raw: bytes) -> object:
        import hashlib
        import hmac as _hmac
        if len(raw) < 32:
            raise HmacVerificationError("Meta reply HMAC verification failed")
        body, sig = raw[:-32], raw[-32:]
        expected = _hmac.new(self._meta_hmac, body, hashlib.sha256).digest()
        if not _hmac.compare_digest(expected, sig):
            raise HmacVerificationError("Meta reply HMAC verification failed")
        return pickle.loads(body)  # nosec B301

    def _fail_result(self, cid: int, result: Optional[GenerationResult],
                     err: object) -> None:
        self._proxy._results.pop(cid, None)
        if result is None:
            return
        try:
            result.queue.put(err)
        except Exception:
            pass

    def _report_unsettled_slots(self, reason: str,
                                unsettled: dict[str, object]) -> None:
        logger.error(
            f"Frontend {self._frontend_id} direct postproc unsettled slots "
            f"({reason}): {unsettled}")
        if self._ipc_dir is None:
            return
        try:
            payload = {
                "frontend_id": self._frontend_id,
                "attach_epoch": int(getattr(self._proxy, "_attach_epoch", 0)),
                "reason": reason,
                "unsettled": unsettled,
                "timestamp": time.time(),
            }
            dst = self._ipc_dir / f".unsettled_frontend_{self._frontend_id}.json"
            tmp = self._ipc_dir / (
                f".unsettled_frontend_{self._frontend_id}.{os.getpid()}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, dst)
        except Exception as exc:
            logger.debug(
                f"Failed to persist unsettled slot marker for frontend "
                f"{self._frontend_id}: {exc}")

    def _collect_unsettled_locked(self) -> dict[str, object]:
        pending_deregs = sum(
            len(self._dereg_to_send[w]) + len(self._dereg_in_flight[w])
            for w in range(self._num_lanes))
        pending_in_flight = sum(
            len(self._in_flight[w]) for w in range(self._num_lanes))
        pending_gen_req = sum(
            len(self._gen_pending_cids[w]) for w in range(self._num_lanes))
        pending_ctrl = sum(1 for item in self._gen_outbox if item[0] == "CTRL")
        return {
            "pending_withdrawals": pending_deregs,
            "in_flight_grants": pending_in_flight,
            "unsent_gen_requests": pending_gen_req,
            "undelivered_control_frames": pending_ctrl,
        }

    def _handle_writer_failure(self, exc: BaseException) -> None:
        """Seal admission, fail all waiters, and report unsettled slots."""
        to_fail: list[tuple[int, Optional[GenerationResult]]] = []
        with self._lock:
            if self._fatal_error is None:
                self._fatal_error = exc
            self._submissions_closed = True
            self._closing = True
            unsettled = self._collect_unsettled_locked()
            for wid in range(self._num_lanes):
                while self._to_send[wid]:
                    cid, _sr, _rf, res = self._to_send[wid].popleft()
                    self._cancelled_before_send.discard(cid)
                    to_fail.append((cid, res))
                for cid, (_rf, res, _dl) in list(self._in_flight[wid].items()):
                    self._in_flight[wid].pop(cid, None)
                    self._cancelled_before_send.discard(cid)
                    to_fail.append((cid, res))
                self._gen_pending_cids[wid].clear()
            while self._gen_outbox:
                kind, cid, _wid, _raw, res = self._gen_outbox.popleft()
                if kind == "REQ" and cid is not None:
                    to_fail.append((cid, res))
            self._pending_cancel_cids.clear()

        self._report_unsettled_slots(str(exc), unsettled)
        dead_err = EngineDeadError(exc)
        for cid, res in to_fail:
            self._fail_result(cid, res, dead_err)
        set_fatal = getattr(self._proxy, "_set_fatal_error", None)
        if callable(set_fatal):
            try:
                set_fatal(exc)
            except Exception:
                pass
        else:
            for cid, res in list(self._proxy._results.items()):
                self._fail_result(cid, res, dead_err)

    def try_reserve_slot(self, cid: int) -> bool:
        wid = cid % self._num_lanes
        with self._lock:
            if (self._submissions_closed or self._closing or self._closed
                    or self._fatal_error is not None):
                return False
            if self._lane_unsettled_locked(
                    wid) >= self._MAX_PENDING_GRANTS_PER_LANE:
                return False
            self._reserved_slots[wid] += 1
            return True

    def release_slot(self, cid: int) -> None:
        wid = cid % self._num_lanes
        with self._lock:
            self._reserved_slots[wid] = max(0, self._reserved_slots[wid] - 1)

    def submit_prepared_request(
        self,
        cid: int,
        signed_reg: bytes,
        raw_frame: bytes,
        result: Optional[GenerationResult],
        *,
        reserved_slot: bool = False,
    ) -> bool:
        wid = cid % self._num_lanes
        with self._lock:
            if reserved_slot:
                self._reserved_slots[wid] = max(0,
                                                self._reserved_slots[wid] - 1)
            if (self._submissions_closed or self._closing or self._closed
                    or self._fatal_error is not None):
                return False
            if (not reserved_slot and self._lane_unsettled_locked(wid)
                    >= self._MAX_PENDING_GRANTS_PER_LANE):
                raise RequestQueueFullError(
                    f"Direct postproc lane {wid} unsettled capacity "
                    f"({self._MAX_PENDING_GRANTS_PER_LANE}) exceeded")
            self._to_send[wid].append((cid, signed_reg, raw_frame, result))
        self._wake()
        return True

    def submit_request(self, cid: int, reg_msg: tuple, raw_frame: bytes,
                       result: Optional[GenerationResult]) -> bool:
        signed_reg = self.sign_registration(reg_msg)
        return self.submit_prepared_request(cid,
                                            signed_reg,
                                            raw_frame,
                                            result,
                                            reserved_slot=False)

    def cancel_request(self, cid: int) -> bool:
        wid = cid % self._num_lanes
        cancelled_res: Optional[GenerationResult] = None
        removed_pre_send = False
        with self._lock:
            if self._closing or self._closed or self._fatal_error is not None:
                return False
            # Case 1: still queued before transmission to PPW — remove without
            # touching PPW or GEN.
            q = self._to_send[wid]
            for idx, item in enumerate(q):
                if item[0] == cid:
                    cancelled_res = item[3]
                    del q[idx]
                    removed_pre_send = True
                    break
            if not removed_pre_send:
                # Case 2: waiting for PPW grant (not yet sent to GEN) — settle on
                # the pre-GEN side by issuing DEREG_FP once the grant arrives.
                if cid in self._in_flight[wid]:
                    self._cancelled_before_send.add(cid)
                    self._wake()
                    return True
                # Case 3: granted, still sitting unsent in _gen_outbox — pull
                # before GEN transmission and withdraw its PPW registration.
                if cid in self._gen_pending_cids[wid]:
                    self._gen_pending_cids[wid].discard(cid)
                    for idx, out_item in enumerate(self._gen_outbox):
                        if out_item[0] == "REQ" and out_item[1] == cid:
                            cancelled_res = out_item[4]
                            del self._gen_outbox[idx]
                            break
                    self._enqueue_dereg_locked(wid, cid)
                    removed_pre_send = True
                else:
                    # Case 4: already written to GEN socket — queue FIFO cancel
                    # frame (deduped per client_id).
                    if cid not in self._pending_cancel_cids:
                        cancel_frame = self._request_queue._prepare_data(
                            CancellingRequest(cid))
                        self._pending_cancel_cids.add(cid)
                        self._gen_outbox.append(
                            ("CTRL", cid, None, cancel_frame, None))
        if removed_pre_send:
            self._fail_result(
                cid, cancelled_res,
                ErrorResponse(cid,
                              "Request cancelled before submission",
                              cid,
                              should_abort=False))
            self._wake()
            return True
        self._wake()
        return True

    def send_control_frame(self, raw_frame: bytes) -> bool:
        with self._lock:
            if self._closing or self._closed or self._fatal_error is not None:
                return False
            self._gen_outbox.append(("CTRL", None, None, raw_frame, None))
        self._wake()
        return True

    def close_submissions(self) -> None:
        with self._lock:
            self._submissions_closed = True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._submissions_closed = True
            self._closing = True
        self._wake()
        if (self._thread.is_alive()
                and threading.current_thread() is not self._thread):
            self._thread.join(timeout=self._close_timeout_s + 1.0)
        with self._wake_lock:
            if self._wake_tx is not None:
                try:
                    self._wake_tx.close(linger=0)
                except Exception:
                    pass
                self._wake_tx = None
        if not self._thread.is_alive():
            try:
                self._ctx.term()
            except Exception:
                pass
        with self._lock:
            self._closed = True
            close_err = self._close_error
        if close_err is not None:
            raise close_err

    def _run(self) -> None:
        dealers: list[zmq.Socket] = []
        dealer_mons: list[Optional[zmq.Socket]] = []
        dealer_had_peer: list[bool] = []
        gen_sock: Optional[zmq.Socket] = None
        gen_mon: Optional[zmq.Socket] = None
        gen_had_peer = False
        gen_pollout_registered = False
        poller = zmq.Poller()
        mon_ev_mask = (zmq.EVENT_CONNECTED
                       | getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED", 0)
                       | zmq.EVENT_DISCONNECTED)
        try:
            poller.register(self._wake_rx, zmq.POLLIN)
            setup_fn = getattr(self._request_queue, "setup_lazily", None)
            if callable(setup_fn):
                setup_fn()
            cand_sock = getattr(self._request_queue, "socket", None)
            if isinstance(cand_sock, zmq.Socket):
                gen_sock = cand_sock
                try:
                    get_mon = getattr(self._request_queue, "get_monitor_socket",
                                      None)
                    gen_mon = (get_mon(mon_ev_mask) if callable(get_mon) else
                               gen_sock.get_monitor_socket(mon_ev_mask))
                    poller.register(gen_mon, zmq.POLLIN)
                except Exception:
                    gen_mon = None
            for addr in self._meta_addrs:
                sock = self._ctx.socket(zmq.DEALER)
                sock.setsockopt(zmq.SNDHWM, 4096)
                sock.setsockopt(zmq.RCVHWM, 4096)
                sock.setsockopt(zmq.LINGER, 0)
                try:
                    dmon = sock.get_monitor_socket(mon_ev_mask)
                    poller.register(dmon, zmq.POLLIN)
                except Exception:
                    dmon = None
                sock.connect(addr)
                dealers.append(sock)
                dealer_mons.append(dmon)
                dealer_had_peer.append(False)
                poller.register(sock, zmq.POLLIN)
        except BaseException as exc:
            self._init_error = exc
            for s in dealers:
                try:
                    s.disable_monitor()
                except Exception:
                    pass
                try:
                    s.close(linger=0)
                except Exception:
                    pass
            for dm in dealer_mons:
                if dm is not None:
                    try:
                        dm.close(linger=0)
                    except Exception:
                        pass
            if gen_mon is not None:
                try:
                    if gen_sock is not None:
                        gen_sock.disable_monitor()
                except Exception:
                    pass
                try:
                    gen_mon.close(linger=0)
                except Exception:
                    pass
            try:
                self._wake_rx.close(linger=0)
            except Exception:
                pass
            self._ready_evt.set()
            return
        self._ready_evt.set()

        sock_to_wid = {sock: idx for idx, sock in enumerate(dealers)}
        dmon_to_wid = {
            dm: idx
            for idx, dm in enumerate(dealer_mons) if dm is not None
        }
        dealer_want_pollout = [False for _ in range(self._num_lanes)]
        close_deadline: Optional[float] = None
        try:
            while True:
                # Drain wake signals.
                while True:
                    try:
                        self._wake_rx.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    except zmq.ZMQError:
                        break

                now = time.monotonic()
                to_fail: list[tuple[int, Optional[GenerationResult],
                                    object]] = []
                escalate_exc: Optional[BaseException] = None

                with self._lock:
                    if self._fatal_error is not None:
                        break
                    closing = self._closing
                    if closing and close_deadline is None:
                        close_deadline = now + self._close_timeout_s
                        shutdown_err = EngineDeadError(
                            RuntimeError("Attached frontend shut down"))
                        for wid in range(self._num_lanes):
                            while self._to_send[wid]:
                                cid, _sr, _rf, res = self._to_send[wid].popleft(
                                )
                                self._cancelled_before_send.discard(cid)
                                to_fail.append((cid, res, shutdown_err))
                            for cid, (_rf, res, _dl) in list(
                                    self._in_flight[wid].items()):
                                self._in_flight[wid].pop(cid, None)
                                self._cancelled_before_send.discard(cid)
                                self._enqueue_dereg_locked(wid, cid)
                                to_fail.append((cid, res, shutdown_err))
                        # Convert unsent REQ items in _gen_outbox to withdrawals
                        # while preserving all CTRL (cancel) frames for drain.
                        kept_outbox = collections.deque()
                        while self._gen_outbox:
                            item = self._gen_outbox.popleft()
                            if item[0] == "REQ":
                                rcid, rwid, rres = item[1], item[2], item[4]
                                if rcid is not None and rwid is not None:
                                    self._gen_pending_cids[rwid].discard(rcid)
                                    self._enqueue_dereg_locked(rwid, rcid)
                                    to_fail.append((rcid, rres, shutdown_err))
                            else:
                                kept_outbox.append(item)
                        self._gen_outbox = kept_outbox

                    for wid in range(self._num_lanes):
                        # Re-queue timed-out withdrawals whose DEREG_ACK was lost.
                        for cid, (retry_at, attempts) in list(
                                self._dereg_in_flight[wid].items()):
                            if now >= retry_at:
                                if attempts >= self._DEREG_MAX_ATTEMPTS:
                                    escalate_exc = RuntimeError(
                                        f"PostprocWorker lane {wid} failed to "
                                        f"acknowledge withdrawal for client "
                                        f"{cid} after {attempts} attempts")
                                    break
                                self._dereg_in_flight[wid].pop(cid, None)
                                self._enqueue_dereg_locked(wid,
                                                           cid,
                                                           attempts=attempts)
                        if escalate_exc is not None:
                            break

                        # Expire timed-out grants on stalled lanes without
                        # affecting healthy lanes.
                        for cid, (_rf, res,
                                  dl) in list(self._in_flight[wid].items()):
                            if now >= dl:
                                self._in_flight[wid].pop(cid, None)
                                self._cancelled_before_send.discard(cid)
                                self._enqueue_dereg_locked(wid, cid)
                                to_fail.append((
                                    cid,
                                    res,
                                    ErrorResponse(
                                        cid,
                                        "Direct postproc registration grant timed out",
                                        cid,
                                        should_abort=False,
                                    ),
                                ))

                for cid, res, err in to_fail:
                    self._fail_result(cid, res, err)

                if escalate_exc is not None:
                    self._handle_writer_failure(escalate_exc)
                    break

                # 1. Flush pending withdrawals (non-blocking; retry on POLLOUT).
                for wid in range(self._num_lanes):
                    while True:
                        with self._lock:
                            if not self._dereg_to_send[wid]:
                                break
                            cid, prev_attempts = self._dereg_to_send[wid][0]
                        raw_dereg = self._sign_meta(("DEREG_FP_SYNC", cid))
                        try:
                            dealers[wid].send(raw_dereg, flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        except zmq.ZMQError as exc:
                            escalate_exc = RuntimeError(
                                f"Failed to send withdrawal on PPW lane {wid}: {exc}"
                            )
                            break
                        with self._lock:
                            if (self._dereg_to_send[wid]
                                    and self._dereg_to_send[wid][0][0] == cid):
                                self._dereg_to_send[wid].popleft()
                            self._dereg_queued_cids[wid].discard(cid)
                            self._dereg_in_flight[wid][cid] = (
                                time.monotonic() + self._DEREG_RETRY_INTERVAL_S,
                                prev_attempts + 1,
                            )
                    if escalate_exc is not None:
                        break
                if escalate_exc is not None:
                    self._handle_writer_failure(escalate_exc)
                    break

                # 2. Flush pending registrations on writable lanes (non-blocking).
                for wid in range(self._num_lanes):
                    while True:
                        with self._lock:
                            if self._closing or not self._to_send[wid]:
                                break
                            cid, signed_reg, raw_frame, res = self._to_send[
                                wid][0]
                        try:
                            dealers[wid].send(signed_reg, flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        except zmq.ZMQError as exc:
                            with self._lock:
                                if (self._to_send[wid]
                                        and self._to_send[wid][0][0] == cid):
                                    self._to_send[wid].popleft()
                                self._cancelled_before_send.discard(cid)
                            self._fail_result(
                                cid, res,
                                ErrorResponse(
                                    cid,
                                    f"Failed to send direct postproc registration: {exc}",
                                    cid,
                                    should_abort=False,
                                ))
                            continue
                        with self._lock:
                            if (self._to_send[wid]
                                    and self._to_send[wid][0][0] == cid):
                                self._to_send[wid].popleft()
                            self._in_flight[wid][cid] = (raw_frame, res,
                                                         time.monotonic() +
                                                         self._grant_timeout_s)

                # 3. Drain _gen_outbox onto GEN PUSH socket without blocking
                # metadata lanes.
                gen_backpressured = False
                while True:
                    with self._lock:
                        if not self._gen_outbox:
                            break
                        head = self._gen_outbox[0]
                    kind, cid, wid, raw_bytes, res = head
                    try:
                        if gen_sock is not None:
                            gen_sock.send(raw_bytes, flags=zmq.NOBLOCK)
                            sent_gen = True
                        else:
                            sent_gen = bool(
                                self._request_queue.send_raw_noblock(
                                    raw_bytes, timeout_ms=0))
                    except zmq.Again:
                        gen_backpressured = True
                        break
                    except Exception as send_exc:
                        with self._lock:
                            if (self._gen_outbox
                                    and self._gen_outbox[0] is head):
                                self._gen_outbox.popleft()
                            if kind == "REQ" and cid is not None and wid is not None:
                                self._gen_pending_cids[wid].discard(cid)
                                self._enqueue_dereg_locked(wid, cid)
                            elif kind == "CTRL" and cid is not None:
                                self._pending_cancel_cids.discard(cid)
                        if kind == "REQ" and cid is not None:
                            self._fail_result(
                                cid, res,
                                ErrorResponse(
                                    cid,
                                    f"Failed to forward granted request to remote GEN: {send_exc}",
                                    cid,
                                    should_abort=False,
                                ))
                        escalate_exc = send_exc
                        break
                    if not sent_gen:
                        gen_backpressured = True
                        break
                    with self._lock:
                        if self._gen_outbox and self._gen_outbox[0] is head:
                            self._gen_outbox.popleft()
                        if kind == "REQ" and cid is not None and wid is not None:
                            self._gen_pending_cids[wid].discard(cid)
                        elif kind == "CTRL" and cid is not None:
                            self._pending_cancel_cids.discard(cid)
                if escalate_exc is not None:
                    self._handle_writer_failure(escalate_exc)
                    break

                # Update dynamic POLLOUT registrations and compute next poll timeout.
                poll_ms = 50
                with self._lock:
                    now = time.monotonic()
                    for wid in range(self._num_lanes):
                        want_out = bool(
                            self._dereg_to_send[wid]
                            or (not self._closing and self._to_send[wid]))
                        if want_out != dealer_want_pollout[wid]:
                            poller.modify(
                                dealers[wid],
                                zmq.POLLIN | (zmq.POLLOUT if want_out else 0))
                            dealer_want_pollout[wid] = want_out
                    want_gen_out = bool(self._gen_outbox)
                    if gen_sock is not None:
                        if want_gen_out and not gen_pollout_registered:
                            poller.register(gen_sock, zmq.POLLOUT)
                            gen_pollout_registered = True
                        elif not want_gen_out and gen_pollout_registered:
                            poller.unregister(gen_sock)
                            gen_pollout_registered = False
                    elif gen_backpressured:
                        poll_ms = min(poll_ms, 5)

                    next_dl: Optional[float] = close_deadline
                    for wid in range(self._num_lanes):
                        for _rf, _res, dl in self._in_flight[wid].values():
                            if next_dl is None or dl < next_dl:
                                next_dl = dl
                        for retry_at, _att in self._dereg_in_flight[wid].values(
                        ):
                            if next_dl is None or retry_at < next_dl:
                                next_dl = retry_at

                    has_pending_withdrawals = any(
                        self._dereg_to_send[w] or self._dereg_in_flight[w]
                        for w in range(self._num_lanes))
                    has_outbox = bool(self._gen_outbox)
                    if self._closing and not has_pending_withdrawals and not has_outbox:
                        break
                    if (close_deadline is not None and now >= close_deadline):
                        unsettled = self._collect_unsettled_locked()
                        if any(int(v) > 0 for v in unsettled.values()):
                            self._report_unsettled_slots(
                                "close_deadline_exceeded", unsettled)
                            self._close_error = RuntimeError(
                                "Direct postproc coordinator closed with "
                                f"undelivered work / unsettled slots: {unsettled}"
                            )
                        break
                    if next_dl is not None:
                        rem_ms = int(max(1.0, (next_dl - now) * 1000.0))
                        poll_ms = min(poll_ms, rem_ms)

                try:
                    events = dict(poller.poll(timeout=poll_ms))
                except zmq.ZMQError as exc:
                    if not self._closing:
                        self._handle_writer_failure(exc)
                    break

                # Check GEN socket disconnect monitor.
                if gen_mon is not None and gen_mon in events:
                    gen_dropped = False
                    for ev, _val in poll_zmq_monitor_events(gen_mon):
                        if ev in (zmq.EVENT_CONNECTED,
                                  getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                                          -1)):
                            gen_had_peer = True
                        elif ev == zmq.EVENT_DISCONNECTED and gen_had_peer:
                            gen_dropped = True
                    if gen_dropped:
                        inv = getattr(self._proxy,
                                      "invalidate_offload_readiness_cache",
                                      None)
                        if callable(inv):
                            inv()
                        dropped_items: list[tuple[
                            int, Optional[GenerationResult]]] = []
                        with self._lock:
                            kept_outbox = collections.deque()
                            while self._gen_outbox:
                                item = self._gen_outbox.popleft()
                                if item[0] == "REQ":
                                    rcid, rwid, rres = item[1], item[2], item[4]
                                    if rcid is not None and rwid is not None:
                                        self._gen_pending_cids[rwid].discard(
                                            rcid)
                                        self._enqueue_dereg_locked(rwid, rcid)
                                        dropped_items.append((rcid, rres))
                                else:
                                    kept_outbox.append(item)
                            self._gen_outbox = kept_outbox
                        for rcid, rres in dropped_items:
                            self._fail_result(
                                rcid, rres,
                                ErrorResponse(
                                    rcid,
                                    "Remote GEN ingress disconnected before request delivery",
                                    rcid,
                                    should_abort=False,
                                ))
                        # Fail any already-forwarded waiters on this frontend.
                        for rcid, rres in list(self._proxy._results.items()):
                            self._fail_result(
                                rcid, rres,
                                ErrorResponse(
                                    rcid,
                                    "Remote GEN ingress disconnected before final response",
                                    rcid,
                                    should_abort=False,
                                ))

                # Check local PPW DEALER disconnect monitors.
                dead_lane: Optional[int] = None
                for dm, wid in dmon_to_wid.items():
                    if dm not in events:
                        continue
                    for ev, _val in poll_zmq_monitor_events(dm):
                        if ev in (zmq.EVENT_CONNECTED,
                                  getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                                          -1)):
                            dealer_had_peer[wid] = True
                        elif (ev == zmq.EVENT_DISCONNECTED
                              and dealer_had_peer[wid] and not self._closing):
                            dead_lane = wid
                if dead_lane is not None:
                    self._handle_writer_failure(
                        RuntimeError(
                            f"Local PostprocWorker metadata lane {dead_lane} disconnected"
                        ))
                    break

                for sock, ev in events.items():
                    if sock not in sock_to_wid or not (ev & zmq.POLLIN):
                        continue
                    wid = sock_to_wid[sock]
                    while True:
                        try:
                            raw_reply = sock.recv(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        except zmq.ZMQError:
                            break
                        try:
                            reply = self._parse_meta(raw_reply)
                        except Exception as exc:
                            logger.warning(
                                f"Dropped invalid direct meta reply on lane {wid}: {exc}"
                            )
                            continue
                        if not isinstance(reply, tuple) or len(reply) < 2:
                            continue
                        rtag, rcid = reply[0], int(reply[1])
                        if rtag == "DEREG_ACK":
                            with self._lock:
                                self._dereg_in_flight[wid].pop(rcid, None)
                                if rcid in self._dereg_queued_cids[wid]:
                                    self._dereg_queued_cids[wid].discard(rcid)
                                    self._dereg_to_send[
                                        wid] = collections.deque(
                                            x for x in self._dereg_to_send[wid]
                                            if x[0] != rcid)
                        elif rtag == "GRANT":
                            with self._lock:
                                entry = self._in_flight[wid].pop(rcid, None)
                                was_cancelled = (rcid
                                                 in self._cancelled_before_send)
                                self._cancelled_before_send.discard(rcid)
                                if entry is None:
                                    continue
                                raw_frame, res, _dl = entry
                                if was_cancelled or self._closing:
                                    self._enqueue_dereg_locked(wid, rcid)
                                else:
                                    self._gen_pending_cids[wid].add(rcid)
                                    self._gen_outbox.append(
                                        ("REQ", rcid, wid, raw_frame, res))
                            if was_cancelled or self._closing:
                                self._fail_result(
                                    rcid, res,
                                    ErrorResponse(
                                        rcid,
                                        "Request cancelled before submission",
                                        rcid,
                                        should_abort=False,
                                    ))
                        elif rtag == "REJECT":
                            reason = str(
                                reply[2] if len(reply) > 2 else
                                "PostprocWorker rejected direct registration")
                            with self._lock:
                                entry = self._in_flight[wid].pop(rcid, None)
                                self._cancelled_before_send.discard(rcid)
                            if entry is not None:
                                self._fail_result(
                                    rcid, entry[1],
                                    ErrorResponse(rcid,
                                                  reason,
                                                  rcid,
                                                  should_abort=False))
        except BaseException as exc:
            self._handle_writer_failure(exc)
        finally:
            if gen_pollout_registered and gen_sock is not None:
                try:
                    poller.unregister(gen_sock)
                except Exception:
                    pass
            if gen_mon is not None:
                try:
                    poller.unregister(gen_mon)
                except Exception:
                    pass
                try:
                    if gen_sock is not None:
                        gen_sock.disable_monitor()
                except Exception:
                    pass
                try:
                    gen_mon.close(linger=0)
                except Exception:
                    pass
            for s, dm in zip(dealers, dealer_mons):
                try:
                    poller.unregister(s)
                except Exception:
                    pass
                try:
                    s.disable_monitor()
                except Exception:
                    pass
                if dm is not None:
                    try:
                        poller.unregister(dm)
                    except Exception:
                        pass
                    try:
                        dm.close(linger=0)
                    except Exception:
                        pass
                try:
                    s.close(linger=0)
                except Exception:
                    pass
            try:
                poller.unregister(self._wake_rx)
            except Exception:
                pass
            try:
                self._wake_rx.close(linger=0)
            except Exception:
                pass


class GenerationExecutorFrontendProxy(GenerationExecutorProxy):
    """Connect a frontend to an engine through fixed PUSH and PULL lanes.

    A classic launcher reserves lane zero. A supervised controller owns no result lane.
    Attached frontends never send an engine shutdown sentinel.
    """

    def __init__(
        self,
        attach_info: dict,
        *,
        frontend_id: int,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
    ) -> None:
        # Set minimal cleanup attributes first: __del__ -> shutdown() runs even
        # when __init__ raises early (e.g. strict mode with postproc workers).
        self.workers_started = False
        self.doing_shutdown = False
        self._fatal_error: Optional[BaseException] = None
        self._engine_dead = False
        self._worker_confirmed_dead = False
        self._results: Dict[int, GenerationResult] = {}
        self._request_sender = None
        self.rpc_client: Optional[RPCClient] = None
        self._worker_process_monitor: Optional[WorkerProcessMonitor] = None
        self.dispatch_result_thread: Optional[ManagedThread] = None
        self.result_queue = None
        self.request_queue = None
        self._dispatcher_exited = False
        self._result_queue_close_deferred = False
        self._frontend_id = frontend_id
        self._serve_engine_wire_mode = "off"
        self._wire_session_key: object = None
        self._worker_response_shm_token: Optional[str] = None
        self._wire_decode_logged_handles: set[int] = set()
        num_lanes = len(attach_info["result_addrs"])
        supervised = attach_info.get("mode") == "supervised"
        self._is_supervised = supervised
        self._engine_dead_marker: Optional[Path] = None
        self._supervised_dead_marker_level = 0
        self._ipc_dir_removed = False
        self._request_shm_token: Optional[str] = None
        rcvhwm: Optional[int] = None
        sndhwm: Optional[int] = None
        bounded_send_timeout_ms: Optional[int] = None
        if supervised:
            if not 0 <= frontend_id < num_lanes or frontend_id != attach_info[
                    "lane_id"]:
                raise ValueError("Invalid supervised frontend_id")
            rcvhwm = attach_info["rcvhwm"]
            if type(rcvhwm) is not int or not 0 < rcvhwm < 2**31:
                raise ValueError("Invalid supervised RCVHWM")
            sndhwm = attach_info["sndhwm"]
            if type(sndhwm) is not int or not 0 < sndhwm < 2**31:
                raise ValueError("Invalid supervised SNDHWM")
            bounded_send_timeout_ms = attach_info["bounded_send_timeout_ms"]
            if (type(bounded_send_timeout_ms) is not int
                    or not 0 < bounded_send_timeout_ms < 2**31):
                raise ValueError("Invalid supervised bounded_send_timeout_ms")
            req_addr = attach_info["request_addr"]
            epoch = attach_info.get("engine_epoch")
            if isinstance(epoch, str) and epoch:
                self._request_shm_token = supervised_request_shm_token(epoch)
            dead_marker_path = attach_info.get("dead_marker_path")
            marker_path: Optional[Path] = None
            if dead_marker_path is not None:
                if not isinstance(dead_marker_path,
                                  str) or not dead_marker_path:
                    raise ValueError("Invalid supervised dead_marker_path")
                marker_path = Path(dead_marker_path)
            elif (isinstance(epoch, str) and epoch
                  and isinstance(req_addr, str)
                  and req_addr.startswith("ipc://")):
                marker_path = (Path(req_addr[len("ipc://"):]).parent /
                               supervised_dead_marker_name(epoch))
            if marker_path is not None and not marker_path.is_absolute():
                raise ValueError("Invalid supervised dead_marker_path")
            if postproc_worker_config and postproc_worker_config.enabled:
                raise StrictProtoWireError(
                    "Supervised frontends cannot use postprocess workers")
            if marker_path is not None:
                self._engine_dead_marker = marker_path
        elif not 0 < frontend_id < num_lanes:
            raise ValueError(
                f"frontend_id {frontend_id} out of range: attached frontends "
                f"use ids 1..{num_lanes - 1} (id 0 is the launcher)")
        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )
        self._serve_engine_wire_mode = "strict" if supervised else get_zmq_wire_mode(
        )
        self._wire_session_key = object()
        if self._serve_engine_wire_mode != "off":
            from .zmq_wire import reset_proxy_wire_state
            reset_proxy_wire_state(frontend_id,
                                   session_key=self._wire_session_key)
        prompt_tail = attach_info.get("prompt_tail_tokens", 0)
        self.peer_protocol_minor = 1
        if not attach_info.get("control_addr"):
            _validate_serve_engine_prompt_tail(prompt_tail,
                                               self._serve_engine_wire_mode,
                                               self.peer_protocol_minor)
        # Deliberately skip GenerationExecutorProxy.__init__: it creates an
        # MPI session, launches workers, and registers the pre_shutdown
        # atexit hook that emits the engine shutdown sentinel.
        GenerationExecutor.__init__(
            self,
            num_postprocess_workers=postproc_worker_config.
            num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_worker_config.
            postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor)
        if self._serve_engine_wire_mode != "off":
            self._configure_frontend_postproc(postproc_worker_config)

        # State consumed by methods inherited from GenerationExecutorProxy
        # (submit / check_health / collective_rpc). The engine lives with
        # the launcher: there are no local MPI workers, so the monitor
        # stays empty and worker death reaches this frontend through its
        # result lane / error queue instead.
        self._engine_dead = False
        self._worker_confirmed_dead = False
        self.model_world_size = attach_info.get("model_world_size", 1)
        self._worker_process_monitor = WorkerProcessMonitor()

        self._num_frontends = num_lanes
        # The launcher's validated prompt-tail setting.
        if prompt_tail:
            self._prompt_tail = PromptTailPolicy(prompt_tail)
            logger.info(f"prompt tail trimming on, tail={prompt_tail} "
                        f"(frontend {frontend_id})")
        self._thinking_requests: dict[int, ProxyThinkingBudget] = {}
        self._thinking_lock = threading.Lock()
        self.garbage_collection_gen0_threshold = None
        # Must be None: OpenAIServer reads the resource_governor_queue
        # property at init; the governor lives with the launcher only.
        self._resource_governor_queue = None

        hmac_key = bytes.fromhex(attach_info["hmac_key"])
        self._is_remote_offload_frontend = bool(
            attach_info.get("offnode")
            or str(attach_info.get("request_addr", "")).startswith("tcp://"))
        self._offload_ready_lock = threading.Lock()
        self._offload_ready_cached = False
        self._offload_ready_checked_at = 0.0
        self._offload_ready_ttl_s = 0.25
        self._offload_session_nonce: Optional[str] = attach_info.get(
            "session_nonce")
        raw_expected_ppw = attach_info.get("expected_ppw")
        if raw_expected_ppw is not None:
            self._offload_expected_ppw = int(raw_expected_ppw)
        elif attach_info.get("ppw_meta_addrs"):
            self._offload_expected_ppw = len(attach_info["ppw_meta_addrs"])
        else:
            self._offload_expected_ppw = (1 if self._is_remote_offload_frontend
                                          else 0)
        self._uses_direct_meta_coordinator = False
        raw_epoch = attach_info.get("attach_epoch", 0)
        if (isinstance(raw_epoch, bool) or not isinstance(raw_epoch, int)
                or not (0 <= raw_epoch < (1 << 16))):
            raise ValueError(f"Invalid offload attach_epoch: {raw_epoch!r}")
        self._attach_epoch: int = raw_epoch
        self.request_queue = None
        self._request_sender = None
        self.result_queue = None
        self.rpc_client = None
        self._direct_meta_coordinator: Optional[
            _DirectMetaGrantCoordinator] = None
        has_direct_meta = bool(attach_info.get("ppw_meta_addrs"))
        try:
            req_opts: Optional[dict[int, int]] = None
            if self._is_remote_offload_frontend:
                req_opts = {
                    zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                    **offload_tcp_keepalive_socket_options(),
                }
            if sndhwm is not None:
                req_opts = {**(req_opts or {}), zmq.SNDHWM: sndhwm}
            self.request_queue = IpcQueue(
                (attach_info["request_addr"], hmac_key),
                is_server=False,
                socket_type=zmq.PUSH,
                socket_options=req_opts,
                name=f"frontend_{frontend_id}_request_queue",
                **self._serve_engine_queue_kwargs())
            send_timeout_cb: Optional[Callable[[BaseException], None]] = None
            if supervised:
                proxy_ref = weakref.ref(self)

                def _on_send_timeout(exc: BaseException, ref=proxy_ref) -> None:
                    proxy = ref()
                    if proxy is not None:
                        proxy._handle_send_timeout(exc)

                send_timeout_cb = _on_send_timeout
            use_bounded_offload_sender = (self._is_remote_offload_frontend
                                          and not has_direct_meta
                                          and not supervised)
            gen_disconnect_cb: Optional[Callable[[], None]] = None
            if use_bounded_offload_sender:
                proxy_ref_disc = weakref.ref(self)

                def _on_gen_disconnect(ref=proxy_ref_disc) -> None:
                    proxy = ref()
                    if proxy is not None:
                        proxy._handle_remote_gen_disconnect()

                gen_disconnect_cb = _on_gen_disconnect
            self._request_sender = _create_request_sender(
                self.request_queue,
                self._error_queue,
                self._serve_engine_wire_mode,
                frontend_postproc=self._frontend_postproc_pool is not None,
                max_pending=(OFFLOAD_REMOTE_ZMQ_HWM
                             if use_bounded_offload_sender else sndhwm),
                send_timeout_ms=bounded_send_timeout_ms,
                on_send_timeout=send_timeout_cb,
                bounded_offload=use_bounded_offload_sender,
                on_gen_disconnect=gen_disconnect_cb)
            self.result_queue = FusedIpcQueue(
                (attach_info["result_addrs"][frontend_id], hmac_key),
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL,
                name=f"frontend_{frontend_id}_result_queue",
                socket_options={zmq.RCVHWM: rcvhwm}
                if rcvhwm is not None else None,
                **self._serve_engine_queue_kwargs())

            if has_direct_meta:
                if self._serve_engine_wire_mode != "off":
                    raise ValueError(
                        "Offloaded direct postproc metadata lanes require "
                        "TLLM_ENGINE_PROTO_MODE=off")
                if self._request_sender is not None:
                    raise ValueError(
                        "Offloaded direct postproc metadata lanes cannot be "
                        "used with a background request writer "
                        "(e.g. TRTLLM_PROXY_BATCH_REQUESTS=1)")
                meta_hmac_hex = attach_info.get("ppw_meta_hmac_key")
                meta_hmac = (bytes.fromhex(meta_hmac_hex)
                             if meta_hmac_hex else hmac_key)
                self._uses_direct_meta_coordinator = True
                self._direct_meta_coordinator = _DirectMetaGrantCoordinator(
                    self,
                    list(attach_info["ppw_meta_addrs"]),
                    meta_hmac,
                    self.request_queue,
                    frontend_id=frontend_id,
                )
                logger.info(
                    f"Frontend {frontend_id} connected to "
                    f"{len(attach_info['ppw_meta_addrs'])} local PPW meta "
                    "grant lanes")

            # Stats / KV events / disagg params share the rank0 worker's stats
            # RPC server with the launcher (ROUTER socket, multi-client).
            if self._serve_engine_wire_mode != "off" and attach_info.get(
                    "control_addr"):
                self._connect_control(
                    attach_info["control_addr"],
                    bytes.fromhex(attach_info["rpc_hmac_key"]))
                _validate_serve_engine_prompt_tail(prompt_tail,
                                                   self._serve_engine_wire_mode,
                                                   self.peer_protocol_minor)
            if supervised and self._proto_control_client is None:
                raise StrictProtoWireError(
                    "Supervised control handshake failed")
            if not supervised and attach_info.get("rpc_addr"):
                self.rpc_client = RPCClient(
                    attach_info["rpc_addr"],
                    hmac_key=bytes.fromhex(attach_info["rpc_hmac_key"]),
                    force_router=self._is_remote_offload_frontend)
        except Exception:
            try:
                self.shutdown()
            except Exception as exc:  # noqa: BLE001 - preserve the init error
                logger.error(
                    f"Shutdown after attached frontend init failure failed: {exc}"
                )
            for queue in (self.request_queue, self.result_queue):
                if queue is not None:
                    try:
                        queue.close()
                    except Exception:  # noqa: BLE001 - best-effort cleanup
                        pass
            raise

    def _get_next_client_id(self) -> int:
        # Embed the frontend id in the top bits so the worker routes the
        # responses back to this frontend's result lane. Offloaded frontends
        # also embed the GEN-minted attach_epoch in bits [56:41] so client IDs
        # stay disjoint across coordinator restarts for the GEN session lifetime.
        local_id = super()._get_next_client_id()
        if self._attach_epoch > 0:
            if local_id >= (1 << 41):
                raise RuntimeError(
                    "Offloaded frontend request counter exhausted for attach epoch"
                )
            local_id = (self._attach_epoch << 41) | local_id
        return namespace_client_id(self._frontend_id, local_id)

    def get_openengine_discovery(self) -> dict:
        if getattr(self, "_is_supervised", False):
            raise NotImplementedError(
                "get_openengine_discovery is not supported on supervised frontends"
            )
        return super().get_openengine_discovery()

    def get_disaggregated_params(self) -> dict:
        if getattr(self, "_is_supervised", False):
            raise NotImplementedError(
                "get_disaggregated_params is not supported on supervised frontends"
            )
        return super().get_disaggregated_params()

    def get_startup_metrics(self) -> dict | None:
        if getattr(self, "_is_supervised", False):
            raise NotImplementedError(
                "get_startup_metrics is not supported on supervised frontends")
        return super().get_startup_metrics()

    def get_engine_config(self) -> dict:
        if getattr(self, "_is_supervised", False):
            raise NotImplementedError(
                "get_engine_config is not supported on supervised frontends")
        return super().get_engine_config()

    def check_health(self) -> bool:
        """Health contract of an attached frontend.

        An attached frontend owns no workers, so there is no process or
        MPI-future liveness to poll: it is healthy while no fatal error
        has been recorded and shutdown has not begun. Engine death
        reaches it through the per-lane result socket / dispatch-thread
        error path, which records the fatal error checked here.
        """
        if getattr(self, "_is_supervised", False) and not getattr(
                self, "_worker_confirmed_dead", False):
            self._check_supervised_engine_dead_marker()

        if self.doing_shutdown or self._fatal_error is not None:
            return False

        if self._drain_error_queue():
            return self._fatal_error is None and not self.doing_shutdown

        return True

    def _handle_remote_gen_disconnect(self) -> None:
        """Fail outstanding waiters if the remote GEN request socket drops."""
        self.invalidate_offload_readiness_cache()
        for cid, res in list(self._results.items()):
            self._results.pop(cid, None)
            err = ErrorResponse(
                cid,
                "Remote GEN ingress disconnected before final response",
                cid,
                should_abort=False,
            )
            try:
                res.queue.put(err)
            except Exception:
                pass

    def pre_shutdown(self):
        with self._get_admission_lock():
            if self.doing_shutdown:
                return
            self.doing_shutdown = True
        self._wait_inflight_submits()
        with self._get_admission_lock():
            self._shutdown_aborts_started = True
        sender = getattr(self, "_request_sender", None)
        if sender is not None and hasattr(sender, "close_submissions"):
            sender.close_submissions()
        coord = getattr(self, "_direct_meta_coordinator", None)
        if coord is not None and hasattr(coord, "close_submissions"):
            coord.close_submissions()
        # Abort this frontend's in-flight requests so the engine frees their
        # slots. Never send the None engine-shutdown sentinel: the launcher
        # frontend owns the engine lifecycle (see the class docstring).
        if getattr(self, "_results", None):
            self._abort_all_requests()

    def shutdown(self):
        try:
            self.pre_shutdown()
        finally:
            if getattr(self, "_is_supervised", False):
                stopped = self._stop_dispatch_thread(drain=False)
                close_result_queue = False
                with self._get_admission_lock():
                    if stopped or getattr(self, "_dispatcher_exited", False):
                        close_result_queue = True
                    else:
                        self._result_queue_close_deferred = True
                result_queue = getattr(self, "result_queue", None)
                if result_queue is not None:
                    if close_result_queue:
                        result_queue.close()
                    else:
                        abandon = getattr(result_queue, "abandon_on_del", None)
                        if callable(abandon):
                            abandon()
            # Drain submitted postprocessing tasks, then fail requests whose
            # terminal reply did not arrive before the pool closed.
            error = EngineDeadError(RuntimeError("Attached frontend shut down"))
            self._close_frontend_services(error)
            if hasattr(self, "_thinking_lock"):
                with self._thinking_lock:
                    pending = list(self._results.values())
                    self._results.clear()
                    self._thinking_requests.clear()
                self._fail_results_once(pending, error, use_postproc_pool=False)
        # Send the cancels queued by pre_shutdown before the lane goes idle.
        close_err: Optional[BaseException] = None
        try:
            self._close_request_sender()
        except Exception as exc:
            close_err = exc
        sender_alive = self._abandon_request_queue_if_sender_alive()
        if (getattr(self, "_is_supervised", False) and not sender_alive
                and getattr(self, "request_queue", None) is not None):
            self.request_queue.close()
        if getattr(self, "_direct_meta_coordinator", None) is not None:
            try:
                self._direct_meta_coordinator.close()
            except Exception as exc:
                if close_err is None:
                    close_err = exc
            finally:
                self._direct_meta_coordinator = None
        if getattr(self, "rpc_client", None) is not None:
            self.rpc_client.close()
            self.rpc_client = None
        if getattr(self, "_worker_process_monitor", None) is not None:
            self._worker_process_monitor.close()
        # Drain any queued background errors before checking engine liveness so
        # callers shutting down without an intervening check_health() still
        # reclaim orphaned request SHM when the worker has died.
        if getattr(self, "_error_queue", None) is not None:
            self._drain_error_queue()
        # Keep queued request SHM segments readable while rank 0 may still be
        # alive; only unlink orphaned segments when rank 0 is confirmed dead.
        if (not getattr(self, "_worker_confirmed_dead", False)
                and getattr(self, "_is_supervised", False)):
            self._check_supervised_engine_dead_marker()
        worker_confirmed_dead = bool(
            getattr(self, "_worker_confirmed_dead", False) or
            (not getattr(self, "_is_supervised", False)
             and getattr(self, "_fatal_error", None) is not None
             and not isinstance(self._fatal_error, _RequestSendTimeoutError)))
        self._reset_proxy_wire_state(unlink_pending_shm=worker_confirmed_dead)
        if close_err is not None:
            raise close_err
        # The classic dispatch thread blocks on result_queue.get(). It is a daemon
        # ManagedThread that exits with the process or on the worker's
        # per-lane None sentinel at engine teardown. Closing its socket from
        # another thread is not ZMQ-safe, so leave the queues to process
        # teardown.
