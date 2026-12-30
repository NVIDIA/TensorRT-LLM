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
import errno
import json
import math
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
from typing import (TYPE_CHECKING, Callable, Dict, Iterable, List, Optional,
                    Tuple, Union)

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
from ...executor._direct_codec import build_direct_reg_fp_msg
# yapf: disable
from ...executor._offload_session import (OFFLOAD_REMOTE_ZMQ_HWM,
                                          assert_non_wildcard_tcp_endpoint,
                                          derive_offload_keys,
                                          offload_tcp_keepalive_socket_options,
                                          poll_zmq_monitor_events,
                                          resolve_offload_bind_ip)
# yapf: enable
from ...executor.ipc import (FusedIpcQueue, HmacVerificationError, IpcQueue,
                             RawServeEngineFrame, RequestSendCancelled)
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
                                                WorkerProcessMonitor,
                                                is_worker_process_dead,
                                                is_worker_process_deferrable)
from ...executor.zmq_wire.transport import (StrictProtoWireError,
                                            get_zmq_wire_mode)
from ..llm_args import TorchLlmArgs
from ..thinking_budget import split_thinking_budget_processor
from ..tracer import enable_llm_tracer, get_tracer, global_tracer
from ..utils import (AsyncQueue, ManagedThread, _SyncQueue, enable_llm_debug,
                     logger_debug, print_colored)
from ._direct_requests import RequestQueueFullError, _DirectMetaGrantCoordinator
from ._offload_output import LauncherOutput, OffloadNotReadyError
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

# Extra slack added to bounded thread joins after cancellation/deadline expiry
# so an interrupted thread can finish unwinding without tripping false timeouts.
_UNWIND_SLACK_S = 1.0
# Polling intervals for cancellable lock acquisition and profile-ack waits.
_REQUEST_SEND_LOCK_POLL_S = 0.05
_PROFILE_ACK_POLL_S = 0.05


def _atexit_drain_deferred_proxy_shm() -> None:
    """Drain deferred remote SHM after all GenerationExecutor atexit shutdown hooks run."""
    mod = sys.modules.get("tensorrt_llm.llmapi.engine_client.zmq_wire")
    fn = getattr(mod, "_atexit_reap_deferred_shm",
                 None) if mod is not None else None
    if callable(fn):
        fn()


atexit.register(_atexit_drain_deferred_proxy_shm)


def _join_thread_bounded(thread: threading.Thread, timeout: Optional[float],
                         what: str) -> bool:
    """Join ``thread`` up to ``timeout`` seconds, warning on self-join or overrun."""
    if threading.current_thread() is thread:
        logger.warning(f"{what} cannot join itself during teardown.")
        return False
    thread.join(timeout)
    if thread.is_alive():
        logger.warning(f"{what} did not exit within {timeout}s.")
        return False
    return True


class _RequestSendTimeoutError(TimeoutError):
    """Raised when a bounded request-queue send times out under backpressure."""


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
    """Send a proxy's requests to the rank-0 worker on one background thread.

    Callers serialize requests before enqueueing them. With batching enabled,
    the sender packs queued payloads into one HMAC-signed list per batch.
    Bounded offload also uses this writer when batching is disabled.
    The thread starts on the first ``send``. It owns the request socket and
    sends the worker's shutdown sentinel.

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
    _OFFLOAD_SEND_TIMEOUT_MS = 10_000

    def __init__(self,
                 request_queue: IpcQueue,
                 error_queue: Queue,
                 serve_engine_wire_mode: str = "off",
                 *,
                 batch_requests: bool = True,
                 should_stop: Optional[Callable[[], bool]] = None,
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
        self._should_stop = should_stop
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
        self._drain_deadline: Optional[float] = None
        self._on_gen_disconnect = on_gen_disconnect
        self._gen_disconnected = False
        if self._bounded_offload and send_timeout_ms is None:
            send_timeout_ms = self._OFFLOAD_SEND_TIMEOUT_MS
        self._send_timeout_ms = send_timeout_ms
        self._on_send_timeout = on_send_timeout
        self._pending: collections.deque[Tuple[Union[bytes, RawServeEngineFrame,
                                                     _PrebuiltOffloadFrame],
                                               Optional[Callable[[], None]],
                                               Optional[float],
                                               Optional[object],
                                               bool]] = (collections.deque())
        self._pending_submissions = 0
        self._reserved_submissions = 0
        self._pending_keys: set[object] = set()
        self._cond = threading.Condition()
        self._closed = False
        self._submissions_closed = False
        self._send_sentinel = False
        self._sentinel_attempted = False
        self._sentinel_error: Optional[BaseException] = None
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

    @property
    def gen_disconnected(self) -> bool:
        with self._cond:
            return self._gen_disconnected

    def try_reserve_submission(self) -> bool:
        """Atomically reserve one submission slot before admitting a request."""
        with self._cond:
            if (self._closed or self._submissions_closed
                    or self._gen_disconnected):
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
        payload: Union[bytes, RawServeEngineFrame, "_PrebuiltOffloadFrame"],
        *,
        on_drop: Optional[Callable[[], None]] = None,
        deadline: Optional[float] = None,
        is_submission: bool = False,
        dedup_key: Optional[object] = None,
        reserved_submission: bool = False,
        on_reserve_consumed: Optional[Callable[[], None]] = None,
        is_active: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Queue a pickled request or a serve_engine.v1 frame for the worker.

        Payloads sent after ``close`` or after ``deadline`` are dropped.
        When ``on_drop`` is supplied, it is called if the payload is rejected
        after ``close``, expires before delivery, or fails to send on the
        background thread.

        Returns:
            False if the sender is closed, disconnected, full, or past the deadline.
        """
        if deadline is not None and time.monotonic() >= deadline:
            self._invoke_on_drop(on_drop)
            return False
        with self._cond:
            if reserved_submission:
                self._reserved_submissions = max(0,
                                                 self._reserved_submissions - 1)
                if on_reserve_consumed is not None:
                    on_reserve_consumed()
            # The disconnect sweep removes waiters before taking this lock.
            # A late enqueue must preserve the error already sent to its waiter.
            if (is_active is not None
                    and not is_active()) or (dedup_key is not None
                                             and dedup_key in self._pending_keys
                                             and not self._closed):
                duplicate = True
                dropped = False
            elif self._bounded_offload:
                pending_controls = len(
                    self._pending) - self._pending_submissions
                if (self._closed or
                    (is_submission and
                     (self._submissions_closed or self._gen_disconnected)) or
                    (is_submission and not reserved_submission
                     and self._max_pending is not None and
                     (self._pending_submissions + self._reserved_submissions)
                     >= self._max_pending) or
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
                self._pending.append((payload, on_drop, deadline, dedup_key,
                                      bool(is_submission)))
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
        """Drain queued frames, then stop the sender thread.

        Bounded offload drops remaining frames at the drain deadline.
        With ``send_sentinel``, the thread also sends the worker's shutdown
        sentinel after the last payload, so the request queue keeps a single
        writer. Calls after the thread has stopped return at once. During
        interpreter finalization this returns without doing anything: the
        daemon thread can no longer run, the ZMQ context may be gone, and
        joining a thread there fails.

        Returns:
            Whether the caller still has to send the sentinel: true only if
            ``send_sentinel`` was requested on this or an earlier close call and
            the thread did not attempt to send it.
        """
        if self._is_finalizing():
            return False
        with self._cond:
            if self._bounded_offload and not self._closed:
                self._drain_deadline = time.monotonic() + self._close_timeout_s
            self._closed = True
            thread = self._thread
            self._send_sentinel = self._send_sentinel or send_sentinel
            self._cond.notify()
        if thread is not None:
            joined = _join_thread_bounded(thread, timeout,
                                          "Proxy request sender thread")
            if not joined and thread.is_alive():
                return False
            with self._cond:
                if self._thread is thread:
                    self._thread = None
                caller_sends_sentinel = (self._send_sentinel
                                         and not self._sentinel_attempted)
            transfer = getattr(self._request_queue, "transfer_thread_ownership",
                               None)
            if callable(transfer):
                transfer()
            return caller_sends_sentinel
        with self._cond:
            return self._send_sentinel and not self._sentinel_attempted

    def is_alive(self) -> bool:
        """Return whether the background sender thread is still running."""
        with self._cond:
            thread = self._thread
        return thread is not None and thread.is_alive()

    def shutdown_sentinel_state(self) -> Tuple[bool, bool]:
        """Atomically report ``(still_alive, caller_sends_sentinel)``."""
        with self._cond:
            thread = self._thread
            still_alive = thread is not None and thread.is_alive()
            if not still_alive and self._thread is thread:
                self._thread = None
            caller_sends = (not still_alive and self._send_sentinel
                            and not self._sentinel_attempted)
        return still_alive, caller_sends

    def consume_sentinel_error(self) -> Optional[BaseException]:
        """Atomically pop and clear any permanent sentinel error from the sender."""
        with self._cond:
            err = self._sentinel_error
            self._sentinel_error = None
            return err

    def _retry_eintr(
        self,
        fn: Callable[[], object],
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> object:
        stop = should_stop if should_stop is not None else self._should_stop
        while True:
            if stop is not None and stop():
                raise RequestSendCancelled(
                    "Proxy request send interrupted before send.")
            try:
                return fn()
            except InterruptedError:
                if stop is not None and stop():
                    raise RequestSendCancelled(
                        "Proxy request send interrupted before send.") from None
                continue
            except zmq.ZMQError as exc:
                if exc.errno == errno.EINTR:
                    if stop is not None and stop():
                        raise RequestSendCancelled(
                            "Proxy request send interrupted before send."
                        ) from None
                    continue
                raise

    def _put_batch(
        self,
        batch: List[bytes],
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        stop = should_stop if should_stop is not None else self._should_stop
        if (stop is not None
                and hasattr(self._request_queue, "put_interruptible")):
            self._retry_eintr(
                lambda: self._request_queue.put_interruptible(batch, stop),
                should_stop=stop)
        else:
            self._retry_eintr(lambda: self._request_queue.put(batch),
                              should_stop=stop)

    def _send_raw(
        self,
        data: bytes,
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        stop = should_stop if should_stop is not None else self._should_stop
        if (stop is not None
                and hasattr(self._request_queue, "send_raw_interruptible")):
            self._retry_eintr(
                lambda: self._request_queue.send_raw_interruptible(data, stop),
                should_stop=stop)
        else:
            self._retry_eintr(lambda: self._request_queue.send_raw(data),
                              should_stop=stop)

    def _send_raw_bytes(
        self,
        data: bytes,
        *,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        stop = should_stop if should_stop is not None else self._should_stop
        if self._send_timeout_ms is None:
            self._send_raw(data, should_stop=stop)
            return
        send_deadline = time.monotonic() + (self._send_timeout_ms / 1000.0)
        attempted = False

        def _send_once() -> bool:
            nonlocal attempted
            if not attempted:
                attempted = True
                rem_ms = self._send_timeout_ms
            else:
                now = time.monotonic()
                if now >= send_deadline:
                    return False
                rem_ms = max(1, math.ceil((send_deadline - now) * 1000))
            return self._request_queue.send_raw_noblock(data, timeout_ms=rem_ms)

        if not self._retry_eintr(_send_once, should_stop=stop):
            raise _RequestSendTimeoutError(
                f"Request send timed out after {self._send_timeout_ms} ms")

    def _abort_after_failure(self) -> None:
        with self._cond:
            self._closed = True
            self._stopping = True
            dropped = list(self._pending)
            self._pending.clear()
            self._pending_submissions = 0
            self._pending_keys.clear()
        for _, on_drop, _, _, _ in dropped:
            self._invoke_on_drop(on_drop)

    def _abort_on_send_failure(
        self,
        exc: BaseException,
        failed_on_drops: "Iterable[Optional[Callable[[], None]]]",
    ) -> None:
        for cb in failed_on_drops:
            self._invoke_on_drop(cb)
        self._abort_after_failure()
        self._error_queue.put_nowait(exc)
        if self._on_send_timeout is not None:
            try:
                self._on_send_timeout(exc)
            except Exception as cb_exc:
                logger.warning(
                    f"_RequestSender send-failure callback failed: {cb_exc}")

    def discard_pending_submissions(self) -> list[Callable[[], None]]:
        """Withdraw submissions under the admission lock. Keep control order."""
        callbacks = []
        with self._cond:
            for _ in range(len(self._pending)):
                item = self._pending.popleft()
                _, on_drop, _, key, is_submission = item
                if not is_submission:
                    self._pending.append(item)
                    continue
                if key is not None:
                    self._pending_keys.discard(key)
                if on_drop is not None:
                    callbacks.append(on_drop)
            self._pending_submissions = 0
        return callbacks

    def _poll_gen_connection(self, mon: "zmq.Socket") -> bool:
        """Return whether a disconnect invalidated the current submission."""
        disconnected = False
        for event, _ in poll_zmq_monitor_events(mon):
            if event == zmq.EVENT_DISCONNECTED:
                with self._cond:
                    self._gen_disconnected = disconnected = True
                # The sweep takes the admission lock before it takes _cond.
                if self._on_gen_disconnect is not None:
                    self._on_gen_disconnect()
            elif event == getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                                  zmq.EVENT_CONNECTED):
                with self._cond:
                    self._gen_disconnected = False
        return disconnected

    def _send_bounded_offload_raw(self, data: bytes,
                                  mon: Optional["zmq.Socket"],
                                  is_submission: bool) -> Optional[bool]:
        """Return None for withdrawal and False for a drain timeout."""
        assert self._send_timeout_ms is not None
        deadline = time.monotonic() + self._send_timeout_ms / 1000
        while True:
            if (mon is not None and self._poll_gen_connection(mon)
                    and is_submission):
                return None
            if self._should_stop is not None and self._should_stop():
                return False
            now = time.monotonic()
            with self._cond:
                drain_deadline = self._drain_deadline
            if drain_deadline is not None:
                deadline = min(deadline, drain_deadline)
            if now >= deadline:
                if drain_deadline is not None:
                    return False
                raise _RequestSendTimeoutError(
                    f"Request send timed out after {self._send_timeout_ms} ms")
            timeout_ms = min(50, max(1, int((deadline - now) * 1000)))
            if mon is not None and self._gen_disconnected:
                # A PUSH can still accept a cancel on the old pipe.
                mon.poll(timeout=timeout_ms)
            elif self._request_queue.send_raw_noblock(data,
                                                      timeout_ms=timeout_ms):
                return True

    def _run(self) -> None:
        mon: Optional["zmq.Socket"] = None
        try:
            if self._bounded_offload and self._on_gen_disconnect is not None:
                try:
                    events = zmq.EVENT_DISCONNECTED | getattr(
                        zmq, "EVENT_HANDSHAKE_SUCCEEDED", zmq.EVENT_CONNECTED)
                    get_monitor = getattr(self._request_queue,
                                          "get_monitor_socket", None)
                    if callable(get_monitor):
                        mon = get_monitor(events)
                    else:
                        mon = self._request_queue.socket.get_monitor_socket(
                            events)
                    self._request_queue.setup_lazily()
                except Exception as exc:
                    # An unmonitored PUSH can lose requests without notice.
                    self._abort_on_send_failure(exc, ())
                    return
            self._send_loop(mon)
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

    def _pop_pending(
        self
    ) -> tuple["bytes | RawServeEngineFrame | _PrebuiltOffloadFrame",
               Optional[Callable[[], None]], Optional[float]]:
        """Remove one item while holding the sender condition lock."""
        payload, on_drop, deadline, key, is_submission = self._pending.popleft()
        if is_submission:
            self._pending_submissions -= 1
        if key is not None:
            self._pending_keys.discard(key)
        return payload, on_drop, deadline

    def _send_loop(self, mon: Optional["zmq.Socket"]) -> None:
        send_sentinel = False
        while True:
            if mon is not None:
                self._poll_gen_connection(mon)
            prebuilt: Optional[bytes] = None
            is_submission = False
            expired_on_drops: List[Optional[Callable[[], None]]] = []
            deadlined_item: Optional[Tuple[Union[bytes, RawServeEngineFrame,
                                                 _PrebuiltOffloadFrame],
                                           Optional[Callable[[], None]],
                                           float]] = None
            raw_frames: List[RawServeEngineFrame] = []
            raw_on_drops: List[Optional[Callable[[], None]]] = []
            batch: List[bytes] = []
            batch_on_drops: List[Callable[[], None]] = []
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait(timeout=0.05 if mon is not None else None)
                    if mon is not None and not self._pending:
                        break
                now = time.monotonic()
                while (self._pending and self._pending[0][2] is not None
                       and now >= self._pending[0][2]):
                    _, item_on_drop, _ = self._pop_pending()
                    expired_on_drops.append(item_on_drop)
                if not self._pending:
                    if not self._closed:
                        should_break = False
                    else:
                        self._stopping = True
                        send_sentinel = self._send_sentinel
                        should_break = True
                else:
                    should_break = False
                    head = self._pending[0][0]
                    is_submission = self._pending[0][4]
                    if self._pending[0][2] is not None:
                        item_payload, item_on_drop, item_deadline = (
                            self._pop_pending())
                        assert item_deadline is not None
                        deadlined_item = (item_payload, item_on_drop,
                                          item_deadline)
                    elif self._bounded_offload and not isinstance(head, bytes):
                        _, item_on_drop, _ = self._pop_pending()
                        prebuilt = head.data
                        if item_on_drop is not None:
                            batch_on_drops.append(item_on_drop)
                    elif isinstance(head, RawServeEngineFrame):
                        while (self._pending
                               and len(raw_frames) < self._batch_limit
                               and self._pending[0][2] is None and isinstance(
                                   self._pending[0][0], RawServeEngineFrame)):
                            item_frame, item_on_drop, _ = (self._pop_pending())
                            assert isinstance(item_frame, RawServeEngineFrame)
                            raw_frames.append(item_frame)
                            raw_on_drops.append(item_on_drop)
                    else:
                        while (self._pending and len(batch) < self._batch_limit
                               and self._pending[0][2] is None
                               and (mon is None
                                    or self._pending[0][4] == is_submission)
                               and not isinstance(self._pending[0][0],
                                                  RawServeEngineFrame)
                               and (not self._bounded_offload
                                    or isinstance(self._pending[0][0], bytes))):
                            item_payload, item_on_drop, _ = (
                                self._pop_pending())
                            batch.append(item_payload)
                            if item_on_drop is not None:
                                batch_on_drops.append(item_on_drop)
            for cb in expired_on_drops:
                self._invoke_on_drop(cb)
            if should_break:
                break
            if not deadlined_item and not raw_frames and not batch and prebuilt is None:
                continue
            if deadlined_item is not None:
                item_payload, item_on_drop, item_deadline = deadlined_item
                if time.monotonic() >= item_deadline:
                    self._invoke_on_drop(item_on_drop)
                    continue
                base_stop = self._should_stop

                def _item_stop(
                    _base_stop=base_stop,
                    _item_deadline=item_deadline,
                ) -> bool:
                    if _base_stop is not None and _base_stop():
                        return True
                    return time.monotonic() >= _item_deadline

                try:
                    if not isinstance(item_payload, bytes):
                        self._send_raw_bytes(item_payload.data,
                                             should_stop=_item_stop)
                    else:
                        self._put_batch([item_payload], should_stop=_item_stop)
                except RequestSendCancelled:
                    self._invoke_on_drop(item_on_drop)
                    if base_stop is not None and base_stop():
                        self._abort_after_failure()
                        return
                    continue
                except TimeoutError as e:
                    self._abort_on_send_failure(e, [item_on_drop])
                    return
                except Exception as e:
                    if self._on_send_timeout is not None:
                        self._abort_on_send_failure(e, [item_on_drop])
                        return
                    self._invoke_on_drop(item_on_drop)
                    self._error_queue.put_nowait(e)
                    self._abort_after_failure()
                    return
                continue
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
                                f"frames; sending individually: {merge_exc}")
                            merged_data = None
                if merged_data is not None:
                    try:
                        self._send_raw_bytes(merged_data)
                    except RequestSendCancelled:
                        for cb in raw_on_drops:
                            self._invoke_on_drop(cb)
                        self._abort_after_failure()
                        return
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
                        self._abort_after_failure()
                        return
                else:
                    for idx, frame in enumerate(raw_frames):
                        try:
                            self._send_raw_bytes(frame.data)
                        except RequestSendCancelled:
                            for cb in raw_on_drops[idx:]:
                                self._invoke_on_drop(cb)
                            self._abort_after_failure()
                            return
                        except TimeoutError as e:
                            self._abort_on_send_failure(e, raw_on_drops[idx:])
                            return
                        except Exception as e:
                            if self._on_send_timeout is not None:
                                self._abort_on_send_failure(
                                    e, raw_on_drops[idx:])
                                return
                            for cb in raw_on_drops[idx:]:
                                self._invoke_on_drop(cb)
                            self._error_queue.put_nowait(e)
                            self._abort_after_failure()
                            return
            elif self._bounded_offload:
                try:
                    data = (prebuilt if prebuilt is not None else
                            self._request_queue._prepare_data(batch))
                    sent_ok = self._send_bounded_offload_raw(
                        data, mon, is_submission)
                except Exception as e:
                    self._abort_on_send_failure(e, batch_on_drops)
                    return
                if not sent_ok:
                    for cb in batch_on_drops:
                        self._invoke_on_drop(cb)
                    if sent_ok is None:
                        continue
                    with self._cond:
                        self._stopping = True
                        send_sentinel = self._send_sentinel
                        leftover = list(self._pending)
                        self._pending.clear()
                        self._pending_submissions = 0
                        self._pending_keys.clear()
                    for _, cb, _, _, _ in leftover:
                        self._invoke_on_drop(cb)
                    logger.warning(
                        "Bounded offload request sender timed out draining "
                        f"queued frames during shutdown "
                        f"({len(leftover) + 1} dropped)")
                    break
            else:
                try:
                    self._put_batch(batch)
                except RequestSendCancelled:
                    for cb in batch_on_drops:
                        self._invoke_on_drop(cb)
                    self._abort_after_failure()
                    return
                except Exception as e:
                    if self._on_send_timeout is not None:
                        self._abort_on_send_failure(e, batch_on_drops)
                        return
                    for cb in batch_on_drops:
                        self._invoke_on_drop(cb)
                    # The payloads are already serialized, so this is a transport
                    # error, which the proxy treats as fatal.
                    self._error_queue.put_nowait(e)
                    self._abort_after_failure()
                    return
        if send_sentinel:
            # A bare None, not a batch: the worker stops at a top-level None.
            delivered = False
            try:
                if self._bounded_offload:
                    delivered = _send_offload_shutdown_sentinel(
                        self._request_queue, self._serve_engine_wire_mode)
                else:
                    delivered = _send_shutdown_sentinel(
                        self._request_queue,
                        self._serve_engine_wire_mode,
                        should_stop=self._should_stop)
            except Exception as e:
                with self._cond:
                    self._sentinel_error = e
                    self._sentinel_attempted = True
                if self._bounded_offload:
                    self._abort_on_send_failure(e, ())
                else:
                    self._error_queue.put_nowait(e)
            if delivered:
                with self._cond:
                    self._sentinel_attempted = True


def _send_offload_shutdown_sentinel(request_queue: IpcQueue,
                                    mode: str,
                                    timeout_ms: int = 500) -> bool:
    """Check delivery of the launcher sentinel on the bounded GEN socket."""
    if mode == "off":
        delivered = request_queue.send_raw_noblock(
            request_queue._prepare_data(None), timeout_ms=timeout_ms)
    else:
        delivered = _send_shutdown_sentinel(request_queue,
                                            mode,
                                            timeout_ms=timeout_ms)
    if not delivered:
        raise _RequestSendTimeoutError(
            "Failed to send offload shutdown sentinel")
    return True


def _send_shutdown_sentinel(
    request_queue: IpcQueue,
    serve_engine_wire_mode: str,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
    log_warning: bool = True,
    timeout_ms: Optional[int] = None,
) -> bool:
    """Tell the rank-0 worker to stop reading requests.

    Returns ``True`` when the sentinel was handed to the transport and
    ``False`` when delivery failed (for example, queue HWM / ``zmq.Again``)
    so callers can retry while waiting for workers to exit.
    """
    if serve_engine_wire_mode == "off":
        try:
            if should_stop is not None and hasattr(request_queue,
                                                   "put_interruptible"):
                try:
                    request_queue.put_interruptible(None, should_stop)
                except RequestSendCancelled:
                    put_nowait = getattr(request_queue, "put_nowait", None)
                    if callable(put_nowait):
                        put_nowait(None)
                    else:
                        request_queue.put_noblock(None, retry=4)
            else:
                request_queue.put_noblock(None, retry=4)
        except (zmq.Again, RequestSendCancelled) as exc:
            if log_warning:
                logger.warning(
                    "Failed to deliver shutdown sentinel on request queue; "
                    f"rank-0 worker may have already exited: {exc}")
            return False
        return True
    from ...executor.zmq_wire.worker_bridge import (
        dump_wire_stats_if_configured, send_shutdown_sentinel)
    try:
        if timeout_ms is not None:
            try:
                delivered = send_shutdown_sentinel(
                    request_queue,
                    strict=(serve_engine_wire_mode == "strict"),
                    raise_on_transport_error=True,
                    timeout_ms=timeout_ms)
            except TypeError:
                delivered = send_shutdown_sentinel(
                    request_queue,
                    strict=(serve_engine_wire_mode == "strict"),
                    raise_on_transport_error=True)
        else:
            delivered = send_shutdown_sentinel(
                request_queue,
                strict=(serve_engine_wire_mode == "strict"),
                raise_on_transport_error=True)
    finally:
        dump_wire_stats_if_configured()
    if not delivered:
        if log_warning:
            logger.warning(
                "Failed to deliver serve_engine.v1 shutdown sentinel on request "
                "queue; rank-0 worker may have already exited")
        return False
    return True


def _proxy_batch_requests_enabled() -> bool:
    return os.getenv("TRTLLM_PROXY_BATCH_REQUESTS", "0") == "1"


def _create_request_sender(
    request_queue: IpcQueue,
    error_queue: Queue,
    serve_engine_wire_mode: str = "off",
    *,
    frontend_postproc: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
    max_pending: Optional[int] = None,
    send_timeout_ms: Optional[int] = None,
    on_send_timeout: Optional[Callable[[BaseException], None]] = None,
    bounded_offload: bool = False,
    cancel_reserve: Optional[int] = None,
    on_gen_disconnect: Optional[Callable[[], None]] = None,
) -> Optional[_RequestSender]:
    """Use one writer for batching, frontend postprocessing, strict-mode, and bounded offload."""
    batch_requests = _proxy_batch_requests_enabled()
    if not (batch_requests or frontend_postproc
            or serve_engine_wire_mode == "strict" or bounded_offload):
        return None
    return _RequestSender(request_queue,
                          error_queue,
                          serve_engine_wire_mode,
                          batch_requests=batch_requests,
                          should_stop=should_stop,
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


class _RemoteSessionDeathCheck:
    """Weakref-backed non-consuming worker-death probe for a remote MPI session."""

    __slots__ = ("_session_ref", )

    def __init__(
        self,
        session_ref: "weakref.ReferenceType[RemoteMpiCommSessionClient]",
    ) -> None:
        self._session_ref = session_ref

    @property
    def owner_ref(
        self, ) -> "weakref.ReferenceType[RemoteMpiCommSessionClient]":
        return self._session_ref

    def __call__(self) -> Optional[bool]:
        sess = self._session_ref()
        if sess is None:
            return None
        return bool(sess.has_worker_death())


def _unique_results(
        results: Iterable[GenerationResult]) -> list[GenerationResult]:
    return list({id(result): result for result in list(results)}.values())


def _unique_result_items(
        results: Dict[int,
                      GenerationResult]) -> list[tuple[int, GenerationResult]]:
    return list({
        id(result): (getattr(result, "request_id", client_id), result)
        for client_id, result in list(results.items())
    }.values())


def _signal_terminal_published(result: object) -> None:
    published = getattr(result, "_postproc_terminal_published", None)
    if published is not None:
        published.set()


class GenerationExecutorProxy(GenerationExecutor):
    READY_SIGNAL = b"READY"
    WORKER_PROCESS_IDENTITIES_SIGNAL = b"WORKER_PROCESS_IDENTITIES"
    # Owns writes when the dispatcher can send requests or batching is enabled.
    _request_sender: Optional[_RequestSender] = None
    # Total wait for the worker futures in an orderly shutdown. Generous
    # enough for the teardown of a large engine.
    _WORKER_SHUTDOWN_TIMEOUT_S = 180.0
    _REMOTE_SENTINEL_RETRY_TIMEOUT_S = 5.0
    _RESULT_RECV_TIMEOUT_S = 0.5
    _DISPATCH_DRAIN_TIMEOUT_S = 5.0
    _DISPATCH_STOP_TIMEOUT_S = 5.0
    _REQUEST_SHUTDOWN_TIMEOUT_S = 5.0
    _is_finalizing = staticmethod(sys.is_finalizing)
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
    # Set True once dispatch_result_task observes the worker's response-stream shutdown sentinel.
    _result_stream_eof: bool = False
    # Set True if the OS process monitor observed rank 0 exit.
    _rank0_process_dead: bool = False
    # Rank-0 OS process identity from READY_SIGNAL (used for deferred SHM checks).
    _rank0_process_identity: Optional[WorkerProcessIdentity] = None
    # Handles whose per-row decode error was already logged (cleared on completion).
    _wire_decode_logged_handles: Optional[set[int]] = None
    # Deferred shutdown sentinel send error recorded in pre_shutdown() and
    # raised at the end of shutdown() after full resource teardown completes.
    _shutdown_sentinel_error: Optional[BaseException] = None
    _shutdown_sentinel_error_recorded: bool = False
    _remote_worker_dead: bool = False
    _remote_worker_death_error: Optional[BaseException] = None
    _remote_worker_death_error_reported: bool = False
    _reported_shutdown_errors: Optional[List[BaseException]] = None
    doing_shutdown: bool = False
    _request_shutdown_deadline: Optional[float] = None
    _request_transport_closed: bool = False
    _engine_dead_signal: bool = False
    _worker_confirmed_dead_signal: bool = False
    _request_queue_closed: bool = False
    _worker_init_status_queue_closed: bool = False
    _resource_governor_queue_closed: bool = False
    _mpi_session_closed: bool = False
    _shutdown_sentinel_pending: bool = False
    _shutdown_sentinel_dispatched: bool = False
    _shutdown_sentinel_warned: bool = False
    _profile_control_cancelled: bool = False
    _profile_control_thread: Optional[threading.Thread] = None
    _profile_control_executor: Optional[
        concurrent.futures.ThreadPoolExecutor] = None
    _profile_ack_transport_closed: bool = False
    _shutdown_complete: bool = False
    _frontend_postproc_pool: Optional["FrontendPostprocPool"] = None
    _proto_control_client: Optional["ZmqControlClient"] = None
    _proto_admin_client: Optional["ZmqControlClient"] = None
    peer_protocol_minor: Optional[int] = None
    _engine_max_seq_len: Optional[int] = None
    _engine_cp_size: int = 1
    _engine_max_seq_len_counts_whole_sequence: bool = False
    _FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S = 5.0
    _ENGINE_DEAD_WAIT_TIMEOUT_S = 5.0

    def _init_lifecycle(self) -> None:
        self._results: Dict[int, GenerationResult] = {}
        self._thinking_requests: dict[int, dict[int, ProxyThinkingBudget]] = {}
        self._thinking_lock = threading.Lock()
        self._shutdown_lock = threading.RLock()
        self._request_send_lock = threading.RLock()
        self._request_shutdown_deadline = None
        self._request_transport_closed = False
        self._engine_dead_signal = False
        self._worker_confirmed_dead_signal = False
        self._engine_dead_interrupt_tokens: set[object] = set()
        self._request_queue_closed = False
        self._worker_init_status_queue_closed = False
        self._resource_governor_queue_closed = False
        self._mpi_session_closed = False
        self._shutdown_sentinel_pending = False
        self._shutdown_sentinel_dispatched = False
        self._shutdown_sentinel_warned = False
        self._profile_control_lock = threading.Lock()
        self._profile_control_cancelled = False
        self._profile_control_futures: set[concurrent.futures.Future] = set()
        self._profile_control_thread = None
        self._profile_ack_transport_closed = False
        self._shutdown_complete = False

    def _get_shutdown_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_shutdown_lock", threading.RLock())

    def _make_request_send_stop_callback(self) -> Callable[[], bool]:
        proxy_ref = weakref.ref(self)

        def _should_stop() -> bool:
            proxy = proxy_ref()
            return True if proxy is None else proxy._request_send_stopped()

        return _should_stop

    def _get_request_send_lock(self) -> threading.RLock:
        lock = getattr(self, "_request_send_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._request_send_lock = lock
        return lock

    def _get_profile_control_lock(self) -> threading.Lock:
        lock = getattr(self, "_profile_control_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._profile_control_lock = lock
        return lock

    def _get_profile_control_futures(self, ) -> set[concurrent.futures.Future]:
        futures = getattr(self, "_profile_control_futures", None)
        if futures is None:
            futures = set()
            self._profile_control_futures = futures
        return futures

    def _engine_unreachable(self) -> bool:
        """Return whether the engine can no longer accept requests."""
        return bool(
            getattr(self, "_engine_dead", False)
            or getattr(self, "_engine_dead_signal", False))

    def _request_send_stopped(self) -> bool:
        if (self._engine_unreachable()
                or (getattr(self, "_is_supervised", False) and
                    (getattr(self, "_worker_confirmed_dead", False)
                     or getattr(self, "_worker_confirmed_dead_signal", False)))
                or self._request_transport_closed):
            return True
        deadline = self._request_shutdown_deadline
        return deadline is not None and time.monotonic() >= deadline

    def _direct_request_send_stopped(self) -> bool:
        return bool(getattr(self, "_engine_dead_interrupt_tokens",
                            None)) or self._request_send_stopped()

    def _profile_send_stopped(self) -> bool:
        return self._profile_control_cancelled or self._request_send_stopped()

    def _arm_request_shutdown_deadline(self) -> float:
        active = getattr(self, "_active_shutdown_deadline", None)
        deadline = self._request_shutdown_deadline
        if deadline is None:
            deadline = time.monotonic() + self._REQUEST_SHUTDOWN_TIMEOUT_S
        if active is not None:
            deadline = min(deadline, active)
        self._request_shutdown_deadline = deadline
        return deadline

    def _acquire_request_send_lock(
        self,
        should_stop: Callable[[], bool],
        *,
        deadline: Optional[float] = None,
    ) -> None:
        lock = self._get_request_send_lock()
        while True:
            if should_stop():
                raise RequestSendCancelled(
                    "Proxy request send interrupted before acquiring transport lock."
                )
            poll_s = _REQUEST_SEND_LOCK_POLL_S
            effective_deadlines = [
                d for d in (deadline, self._request_shutdown_deadline)
                if d is not None
            ]
            if effective_deadlines:
                remaining = min(effective_deadlines) - time.monotonic()
                if remaining <= 0.0:
                    if should_stop():
                        raise RequestSendCancelled(
                            "Proxy request send interrupted before acquiring transport lock."
                        )
                    poll_s = min(_REQUEST_SEND_LOCK_POLL_S, 0.01)
                else:
                    poll_s = min(poll_s, remaining)
            if lock.acquire(timeout=poll_s):
                if should_stop():
                    lock.release()
                    raise RequestSendCancelled(
                        "Proxy request send interrupted before delivery.")
                return

    def _initialize_profile_control_thread(self) -> None:
        self._profile_control_thread = threading.current_thread()

    def _discard_profile_control_future(
            self, future: concurrent.futures.Future) -> None:
        with self._get_profile_control_lock():
            self._get_profile_control_futures().discard(future)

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
        self._init_lifecycle()
        self.workers_started = False
        self._request_sender = None
        self._multi_frontend_ipc_dir: Optional[str] = None
        self._worker_response_shm_token: Optional[str] = None
        self._result_stream_eof: bool = False
        self._rank0_process_dead: bool = False
        self._rank0_process_identity: Optional[WorkerProcessIdentity] = None
        self._wire_decode_logged_handles: set[int] = set()
        self._shutdown_sentinel_error: Optional[BaseException] = None
        self._shutdown_sentinel_error_recorded: bool = False
        self._remote_worker_dead: bool = False
        self._remote_worker_death_error: Optional[BaseException] = None
        self._remote_worker_death_error_reported: bool = False
        self._reported_shutdown_errors: List[BaseException] = []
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
        if offload_frontend_config is not None and isinstance(
                _llm_args, TorchLlmArgs):
            runtime = _llm_args.executor_runtime_config
            if runtime is not None and runtime.packed_postproc:
                raise ValueError(
                    "packed_postproc requires local postprocessing workers "
                    "and cannot be combined with offload_generation_frontend")
        _env_overrides = getattr(_llm_args, "env_overrides", None)
        if (os.environ.get("TRTLLM_SHM_POSTPROC_RELAY", "").strip()
                or (isinstance(_env_overrides, dict)
                    and "TRTLLM_SHM_POSTPROC_RELAY" in _env_overrides)):
            from ...executor.shm_postproc_relay import (
                get_shm_postproc_relay_capacity_mb,
                is_shm_postproc_relay_enabled)

            relay_enabled = is_shm_postproc_relay_enabled(_env_overrides)
            if relay_enabled:
                if offload_frontend_config is not None:
                    raise ValueError(
                        "TRTLLM_SHM_POSTPROC_RELAY requires local postprocessing "
                        "workers and cannot be combined with offload_generation_frontend"
                    )
                get_shm_postproc_relay_capacity_mb(_env_overrides)
                if (self._serve_engine_wire_mode != "off"
                        and postproc_worker_config.enabled):
                    logger.warning(
                        "TRTLLM_SHM_POSTPROC_RELAY is inactive when "
                        "TLLM_ENGINE_PROTO_MODE != 'off' because postprocessing "
                        "runs on the frontend proxy.")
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
        self._offload_result_disconnect_at: Optional[float] = None
        self._offload_ppw_catchup_deadlines: dict[int, tuple[int, int]] = {}
        self._offload_ppw_frames = 0
        self._offload_ppw_old_pipes = 0
        self._offload_num_ppw: int = int(
            worker_postproc_config.
            num_postprocess_workers if worker_postproc_config.enabled else 0)
        self._offload_ppw_last_seen: dict[int, float] = {}
        self._offload_ppw_sequences: dict[int, tuple[str, int]] = {}
        self._offload_partial_disconnect_grace_s: float = 1.5
        self._offload_last_disc_check: float = 0.0
        self._offload_ready_lock: threading.Lock = threading.Lock()
        self._offload_ready_cached: bool = False
        self._offload_ready_checked_at: float = 0.0
        self._offload_ready_ttl_s: float = 0.25
        self._offload_ready_stop: threading.Event = threading.Event()
        self._offload_ready_wake: threading.Event = threading.Event()
        self._offload_ready_thread: Optional[threading.Thread] = None
        self._offload_session_nonce: Optional[str] = None
        self._offload_expected_ppw: int = 0
        self._is_remote_offload_frontend: bool = False
        self._uses_direct_meta_coordinator: bool = False
        self._direct_meta_coordinator: Optional[
            _DirectMetaGrantCoordinator] = None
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
            self._offload_request_hmac = keys.frontend_request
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
            self._offload_block_reuse = ep.get("kv_cache_enable_block_reuse")
            self._offload_attach = {
                "kv_cache_enable_block_reuse":
                self._offload_block_reuse,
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
            self._connect_offload_request_queue(ep["request_addr"])

        # Create RPC client after workers are started (worker starts RPC server)
        self.rpc_client = RPCClient(
            self.rpc_addr,
            hmac_key=self.hmac_key,
            force_router=bool(self._offload_cfg is not None))
        if self._offload_cfg is not None:
            self._start_offload_readiness_monitor()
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
        # Direct ``request_queue`` writes from ``submit()``, ``abort_request()``,
        # and profile control are serialized by ``_request_send_lock`` (or
        # funneled through ``_request_sender`` when batching/strict/frontend
        # postproc is active).
        self._profile_control_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="proxy_profile_control",
            initializer=self._initialize_profile_control_thread)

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
        first_err: Optional[BaseException] = None
        pool = self._frontend_postproc_pool
        if pool is not None:
            if error is None:
                error = EngineDeadError(RuntimeError("Frontend shut down"))
            try:
                pool.shutdown(
                    timeout=self._FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S,
                    error=error)
                # Requests with no responses yet never reached the pool. Clear
                # proxy mappings before detaching _frontend_postproc_pool so a
                # still-running dispatch thread (such as an attached frontend)
                # cannot observe _frontend_postproc_pool is None while a request
                # remains mapped and bypass pool terminal ownership.
                results_map = getattr(self, "_results", None)
                if results_map is not None:
                    thinking_lock = getattr(self, "_thinking_lock", None)
                    with (thinking_lock if thinking_lock is not None else
                          contextlib.nullcontext()):
                        pending = _unique_results(results_map.values())
                        results_map.clear()
                        thinking_requests = getattr(self, "_thinking_requests",
                                                    None)
                        if thinking_requests is not None:
                            thinking_requests.clear()
                    self._fail_results_once(pending,
                                            error,
                                            use_postproc_pool=True,
                                            postproc_pool=pool)
                self._frontend_postproc_pool = None
            except Exception as exc:
                first_err = exc
        if self._proto_admin_client is not None:
            try:
                self._proto_admin_client.close()
                self._proto_admin_client = None
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if self._proto_control_client is not None:
            try:
                self._proto_control_client.close()
                self._proto_control_client = None
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _retire_postprocessed_result(self, client_id: int,
                                     result: GenerationResult) -> None:
        lock = getattr(self, "_thinking_lock", None)
        deferred_lock = self.__dict__.setdefault("_deferred_abort_lock",
                                                 threading.RLock())
        if lock is not None:
            with lock:
                with deferred_lock:
                    thinking_requests = getattr(self, "_thinking_requests",
                                                None)
                    thinking = (thinking_requests.pop(client_id, None)
                                if thinking_requests is not None else None)
                    active_ids = (thinking if thinking is not None else
                                  (client_id, ))
                    for active_id in active_ids:
                        if self._results.get(active_id) is result:
                            self._results.pop(active_id, None)
                            if self._wire_decode_logged_handles is not None:
                                self._wire_decode_logged_handles.discard(
                                    active_id)
        else:
            with deferred_lock:
                if self._results.get(client_id) is result:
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
                           use_postproc_pool: bool = True,
                           postproc_pool: Optional[object] = None,
                           retire_on_direct: bool = False) -> int:
        """Deliver a terminal message to each result at most once across completion, death, and shutdown."""
        to_notify = []
        batch_seen: set[int] = set()
        notify_lock = self.__dict__.setdefault("_terminal_notify_lock",
                                               threading.Lock())
        with notify_lock:
            pool = postproc_pool if postproc_pool is not None else (
                self._frontend_postproc_pool if use_postproc_pool else None)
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
        # Use put() (not put_nowait()) so the async _SyncQueue path also wakes
        # the awaiting event loop, not just the sync Queue path.
        # Deliver to every result before retiring under _thinking_lock so a
        # thread holding _thinking_lock while waiting for its own death
        # notification cannot deadlock on an earlier retirement.
        if pool is not None:
            fail_many = getattr(pool, "fail_many", None)
            if fail_many is not None:
                fail_many(to_notify, error, self._retire_postprocessed_result)
            else:
                for result in to_notify:
                    try:
                        pool.fail(result, error,
                                  self._retire_postprocessed_result)
                    except AsyncQueue.EventLoopShutdownError:
                        logger.debug(
                            f"Event loop closed for request {result.request_id}"
                        )
                    except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                        pass
            return len(to_notify)
        to_retire = []
        for result in to_notify:
            try:
                try:
                    result.queue.put(error)
                finally:
                    if retire_on_direct:
                        to_retire.append(result)
                    else:
                        _signal_terminal_published(result)
            except AsyncQueue.EventLoopShutdownError:
                logger.debug(
                    f"Event loop closed for request {result.request_id}")
            except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                pass
        for result in to_retire:
            try:
                req_id = getattr(result, "request_id", None)
                if req_id is not None:
                    self._retire_postprocessed_result(req_id, result)
            except Exception:  # noqa: BLE001 - best-effort retirement during sweep
                pass
            finally:
                _signal_terminal_published(result)
        return len(to_notify)

    def _mark_engine_dead(self,
                          error: Optional[BaseException] = None,
                          *,
                          unlink_pending_shm: bool = True) -> None:
        """Set the sticky flag and push EngineDeadError onto pending results."""
        if getattr(self, "_engine_dead", False) and not unlink_pending_shm:
            return
        self._engine_dead_signal = True
        if unlink_pending_shm:
            self._worker_confirmed_dead_signal = True
        interrupt_token = object()
        interrupt_tokens = self.__dict__.setdefault(
            "_engine_dead_interrupt_tokens", set())
        interrupt_tokens.add(interrupt_token)
        pre_pool_claimed: list = []
        pre_direct_retire: list = []
        try:
            dead_error = EngineDeadError(error)
            admission_lock = self._get_admission_lock()
            acquire_fn = getattr(admission_lock, "acquire", None)
            release_fn = getattr(admission_lock, "release", None)
            acquired_via_fn = False
            if callable(acquire_fn) and callable(release_fn):
                try:
                    acquired_via_fn = bool(acquire_fn(False))
                except TypeError:
                    acquired_via_fn = False
                if not acquired_via_fn:
                    notify_lock = self.__dict__.setdefault(
                        "_terminal_notify_lock", threading.Lock())
                    while not acquired_via_fn:
                        # If another thread holds _admission_lock while waiting
                        # for _thinking_lock and the _thinking_lock holder is
                        # waiting for death notification, deliver terminal
                        # errors without acquiring either lock so both unblock.
                        # Capture the pool BEFORE snapshotting _results so we
                        # match _close_frontend_services() (which clears
                        # _results before detaching _frontend_postproc_pool)
                        # and never bypass pool terminal ownership with a
                        # duplicate direct-path write.
                        pre_pool = getattr(self, "_frontend_postproc_pool",
                                           None)
                        pre_results = []
                        for _ in range(3):
                            try:
                                pre_results = _unique_results(
                                    list(self._results.values()))
                                break
                            except RuntimeError:
                                pre_results = []
                        if pre_results:
                            deliver_many = (getattr(pre_pool, "deliver_many",
                                                    None)
                                            if pre_pool is not None else None)
                            if deliver_many is not None:
                                claimed = deliver_many(
                                    pre_results, dead_error,
                                    self._retire_postprocessed_result)
                                if claimed:
                                    pre_pool_claimed.append((pre_pool, claimed))
                                    with notify_lock:
                                        for res, _retire, _pub in claimed:
                                            try:
                                                setattr(
                                                    res,
                                                    "_proxy_terminal_error_notified",
                                                    True)
                                            except (AttributeError, TypeError):
                                                pass
                            elif pre_pool is None:
                                to_deliver = []
                                with notify_lock:
                                    for res in pre_results:
                                        if getattr(res, "queue", None) is None:
                                            continue
                                        if getattr(
                                                res,
                                                "_proxy_terminal_error_notified",
                                                False):
                                            continue
                                        try:
                                            setattr(
                                                res,
                                                "_proxy_terminal_error_notified",
                                                True)
                                        except (AttributeError, TypeError):
                                            pass
                                        to_deliver.append(res)
                                for res in to_deliver:
                                    try:
                                        res.queue.put(dead_error)
                                    except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                                        pass
                                    pre_direct_retire.append(res)
                        try:
                            acquired_via_fn = bool(acquire_fn(True, 0.05))
                        except TypeError:
                            acquired_via_fn = bool(acquire_fn(True))
            if acquired_via_fn:
                try:
                    already_dead = self._engine_dead
                    self._engine_dead = True
                    if unlink_pending_shm:
                        self._worker_confirmed_dead = True
                    if unlink_pending_shm and getattr(self, "_is_supervised",
                                                      False):
                        deferred = getattr(self, "_deferred_abort_ids", None)
                        if deferred is not None:
                            deferred.clear()
                    pool = getattr(self, "_frontend_postproc_pool", None)
                    if already_dead:
                        pending_results = []
                    else:
                        record_deferred = getattr(
                            self, "_record_deferred_aborts_locked", None)
                        if record_deferred is not None:
                            record_deferred()
                        pending_results = _unique_results(
                            list(self._results.values()))
                finally:
                    release_fn()
            else:
                with admission_lock:
                    already_dead = self._engine_dead
                    self._engine_dead = True
                    if unlink_pending_shm:
                        self._worker_confirmed_dead = True
                    if unlink_pending_shm and getattr(self, "_is_supervised",
                                                      False):
                        deferred = getattr(self, "_deferred_abort_ids", None)
                        if deferred is not None:
                            deferred.clear()
                    pool = getattr(self, "_frontend_postproc_pool", None)
                    if already_dead:
                        pending_results = []
                    else:
                        record_deferred = getattr(
                            self, "_record_deferred_aborts_locked", None)
                        if record_deferred is not None:
                            record_deferred()
                        pending_results = _unique_results(
                            list(self._results.values()))
            if not already_dead:
                # Snapshot to avoid mutation-during-iteration; deduplicate across
                # both concurrent mapping transitions and subsequent shutdown().
                self._fail_results_once(pending_results,
                                        dead_error,
                                        use_postproc_pool=True,
                                        postproc_pool=pool,
                                        retire_on_direct=True)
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
            for pre_pool, claimed in pre_pool_claimed:
                pre_pool.retire_many(claimed)
            for res in pre_direct_retire:
                try:
                    req_id = getattr(res, "request_id", None)
                    retire = getattr(self, "_retire_postprocessed_result", None)
                    if req_id is not None and retire is not None:
                        retire(req_id, res)
                except Exception:  # noqa: BLE001 - best-effort retirement during sweep
                    pass
                finally:
                    published = getattr(res, "_postproc_terminal_published",
                                        None)
                    if published is not None:
                        published.set()
            thinking_lock = getattr(self, "_thinking_lock", None)
            if thinking_lock is not None:
                with thinking_lock:
                    if unlink_pending_shm and getattr(self, "_is_supervised",
                                                      False):
                        deferred = getattr(self, "_deferred_abort_ids", None)
                        if deferred is not None:
                            deferred.clear()
        finally:
            interrupt_tokens.discard(interrupt_token)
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
        err_q = getattr(self, "_error_queue", None)
        if err_q is not None:
            err_q.put_nowait(error)
        self._mark_engine_dead(error)

    def _check_remote_worker_death(self, *, lock_timeout: float = 0.0) -> bool:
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
            if lock_timeout > 0:
                try:
                    error = check(lock_timeout=lock_timeout)
                except TypeError:
                    error = check()
            else:
                error = check()
        except Exception as exc:  # noqa: BLE001 - monitor must not die
            logger.debug(f"check_worker_error failed (ignored): {exc!r}")
            return False
        if error is None:
            return False
        logger.error(f"Remote MPI worker death reported: {error!r}")
        self._remote_worker_dead = True
        self._remote_worker_death_error = error
        self._remote_worker_death_error_reported = False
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

    def _connect_offload_request_queue(self, request_addr: str) -> None:
        """Connect the launcher's request socket after GEN publishes its address."""
        self.request_queue = IpcQueue(
            (request_addr, self._offload_request_hmac),
            is_server=False,
            socket_type=zmq.PUSH,
            socket_options={
                zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                zmq.IMMEDIATE: 1,
                **offload_tcp_keepalive_socket_options(),
            },
            name="proxy_request_queue",
            **self._serve_engine_queue_kwargs())
        proxy_ref = weakref.ref(self)

        def on_gen_disconnect() -> None:
            proxy = proxy_ref()
            if proxy is not None:
                proxy._handle_remote_gen_disconnect()

        def on_send_timeout(exc: BaseException) -> None:
            proxy = proxy_ref()
            if proxy is not None:
                proxy._handle_send_timeout(exc)

        self._request_sender = _create_request_sender(
            self.request_queue,
            self._error_queue,
            self._serve_engine_wire_mode,
            should_stop=self._make_request_send_stop_callback(),
            max_pending=OFFLOAD_REMOTE_ZMQ_HWM,
            bounded_offload=True,
            on_send_timeout=on_send_timeout,
            on_gen_disconnect=on_gen_disconnect)

    def _setup_queues(self) -> WorkerCommIpcAddrs:
        frontend_result_addrs = None
        offload_config = self._offload_cfg
        if self._num_frontends > 1 and offload_config is not None:
            hmac_key = self._multi_frontend_hmac
            bind_ep = f"tcp://{offload_config.bind_ip}:*"
            assert_non_wildcard_tcp_endpoint(bind_ep)
            request_addr = (bind_ep, self._offload_request_hmac)
            self.request_queue = self._request_sender = None
            self.result_queue = FusedIpcQueue(
                (bind_ep, hmac_key),
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PULL,
                recv_timeout=self._RESULT_RECV_TIMEOUT_S,
                socket_options={
                    zmq.RCVHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                    **offload_tcp_keepalive_socket_options(),
                },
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
                frontend_postproc=self._frontend_postproc_pool is not None,
                should_stop=self._make_request_send_stop_callback())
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
                frontend_postproc=self._frontend_postproc_pool is not None,
                should_stop=self._make_request_send_stop_callback())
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
            # Start consuming PPW heartbeats before the manifest is published.
            # An attached-only deployment may never submit a launcher request.
            self._start_dispatch_threads()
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

    def _record_deferred_abort_id(self, request_id: int) -> None:
        pass

    def _discard_deferred_abort_id(self, request_id: int) -> None:
        lock = self.__dict__.setdefault("_deferred_abort_lock",
                                        threading.RLock())
        with lock:
            deferred = getattr(self, "_deferred_abort_ids", None)
            if deferred is not None:
                deferred.discard(request_id)

    def _cancel_thinking_candidate(
        self,
        request_id: int,
        budget: Optional["ProxyThinkingBudget"] = None,
    ) -> bool:
        try:
            sent = self._send_request(
                CancellingRequest(request_id)) is not False
            if sent:
                lock = self.__dict__.setdefault("_deferred_abort_lock",
                                                threading.RLock())
                with lock:
                    if budget is not None:
                        budget.aborted = True
                    self._discard_deferred_abort_id(request_id)
            else:
                self._record_deferred_abort_id(request_id)
            return sent
        except RequestSendCancelled as exc:
            self._record_deferred_abort_id(request_id)
            logger.debug(
                f"Unable to cancel thinking-budget candidate {request_id}: {exc}"
            )
            return True
        except (OSError, StrictProtoWireError, zmq.ZMQError) as exc:
            self._record_deferred_abort_id(request_id)
            logger.debug(
                f"Unable to cancel thinking-budget candidate {request_id}: {exc}"
            )
            return True

    def _abort_thinking_candidates(self,
                                   thinking: dict[int, "ProxyThinkingBudget"],
                                   *,
                                   mark_on_reject: bool = True) -> bool:
        all_sent = True
        for active_id, budget in thinking.items():
            if not budget.aborted:
                if budget.submitted:
                    sent = self._cancel_thinking_candidate(active_id,
                                                           budget=budget)
                    if sent:
                        budget.aborted = True
                    else:
                        all_sent = False
                        if mark_on_reject:
                            budget.aborted = True
                else:
                    budget.aborted = True
        return all_sent

    def supports_logical_context_cancellation(self) -> bool:
        """Report whether this proxy can submit a cancellable CTX to its worker.

        Returns:
            True only when both the transport and the worker support the contract.
        """
        if self.rpc_client is None or self._serve_engine_wire_mode == "strict":
            return False
        return self.rpc_client.supports_logical_context_cancellation().remote(
            timeout=5.0) is True

    def reserve_context_cancellation(self, request_id: int,
                                     authorization_id: str,
                                     authorization_expires_at_ms: int) -> str:
        """Reserve one native context admission at the shared rank-zero worker.

        Args:
            request_id: Immutable pairing identity for the context request.
            authorization_id: Signed nonce shared by duplicate HTTP delivery.
            authorization_expires_at_ms: Signed UTC authorization expiry.

        Returns:
            An opaque worker-issued token, shared across HTTP frontend lanes.

        Raises:
            RPCError: The worker RPC endpoint is unavailable.
        """
        if self.rpc_client is None:
            raise RPCError("Context cancellation requires worker RPC")
        return self.rpc_client.reserve_context_cancellation(
            request_id, authorization_id,
            authorization_expires_at_ms).remote(timeout=5.0)

    def cancel_context_cancellation(self, token: str) -> str:
        """Forward cancellation and return only its routing receipt.

        Args:
            token: Worker-issued context admission token.

        Returns:
            ``not_submitted`` or ``queued``; neither means physical retirement.

        Raises:
            RPCError: The worker RPC endpoint is unavailable.
        """
        if self.rpc_client is None:
            raise RPCError("Context cancellation requires worker RPC")
        return self.rpc_client.cancel_context_cancellation(token).remote(
            timeout=5.0)

    def abort_request(self, request_id: int) -> None:
        """Abort a request by sending a cancelling request to the request queue.

        Returns quietly if the engine is already unreachable, the request
        transport is closed, or the send is cancelled by shutdown/engine death.

        Args:
            request_id (int): The id of the request to abort.
        """
        if self._engine_unreachable() or self._request_transport_closed:
            return
        # NOTE, it just sends a cancelling request to the request queue, but it
        # may take a while for the request to be cancelled in the worker and
        # send back a finished result.
        thinking_lock = getattr(self, "_thinking_lock", None)
        with (thinking_lock
              if thinking_lock is not None else contextlib.nullcontext()):
            thinking_requests = getattr(self, "_thinking_requests", None)
            thinking = (thinking_requests.get(request_id)
                        if thinking_requests else None)
            if thinking is None and thinking_requests:
                res = getattr(self, "_results", {}).get(request_id)
                parent_id = getattr(res, "request_id", None)
                if parent_id is not None:
                    cand_thinking = thinking_requests.get(parent_id)
                    if (cand_thinking is not None
                            and request_id in cand_thinking):
                        thinking = cand_thinking
            try:
                if thinking is None:
                    sent = self._send_request(CancellingRequest(request_id))
                    if sent is not False:
                        lock = self.__dict__.setdefault("_deferred_abort_lock",
                                                        threading.RLock())
                        with lock:
                            res = getattr(self, "_results", {}).get(request_id)
                            if res is not None:
                                try:
                                    res._aborted = True
                                except AttributeError:
                                    pass
                            self._discard_deferred_abort_id(request_id)
                    else:
                        self._record_deferred_abort_id(request_id)
                else:
                    sent = self._abort_thinking_candidates(thinking,
                                                           mark_on_reject=False)
            except RequestSendCancelled:
                if thinking is not None:
                    for active_id, budget in thinking.items():
                        if budget.submitted and not budget.aborted:
                            self._record_deferred_abort_id(active_id)
                        budget.aborted = True
                else:
                    self._record_deferred_abort_id(request_id)
                return
            except (OSError, StrictProtoWireError, zmq.ZMQError):
                if thinking is not None:
                    for active_id, budget in thinking.items():
                        if budget.submitted and not budget.aborted:
                            self._record_deferred_abort_id(active_id)
                else:
                    self._record_deferred_abort_id(request_id)
                raise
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

        Polls ``profile_ack_queue`` in short intervals until an ack matching
        ``expected_kind`` ("start" or "stop") and ``request_id`` arrives,
        ``timeout`` elapses, shutdown cancels profile control (raising
        ``RuntimeError``), or the engine becomes unreachable (raising
        ``EngineDeadError``).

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
        while True:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{expected_kind}_profile: engine is dead.")
            if self._profile_send_stopped():
                raise RuntimeError(
                    f"{expected_kind}_profile: cancelled because the executor "
                    "proxy is shutting down.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ack = self.profile_ack_queue.get(
                    timeout=min(remaining, _PROFILE_ACK_POLL_S))
            except Empty:
                continue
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

    def _profile_control_call(
        self,
        kind: str,
        request,
        timeout: float,
        *,
        deadline: Optional[float] = None,
    ) -> None:
        """Worker-side body of ``start_profile`` / ``stop_profile``.

        Runs on ``_profile_control_executor`` so all profile-related
        ZMQ socket ops (``request_queue.put`` and ``profile_ack_queue.get``
        via ``_wait_profile_ack``) happen on a single owning thread. With
        TRTLLM_PROXY_BATCH_REQUESTS=1 the request is put by
        ``_request_sender`` instead.
        """
        self._profile_control_thread = threading.current_thread()
        if deadline is None:
            deadline = time.monotonic() + timeout
        if self._engine_unreachable():
            raise EngineDeadError(
                getattr(self, "_fatal_error", None)
                or f"{kind}_profile: engine is dead.")
        if self._profile_send_stopped():
            raise RuntimeError(
                f"{kind}_profile: cancelled because the executor proxy is "
                "shutting down.")
        if time.monotonic() >= deadline:
            logger.warning(f"{kind}_profile: timed out before send after "
                           f"{timeout:.1f}s.")
            raise RuntimeError(PROFILE_STOP_TIMEOUT if kind ==
                               "stop" else PROFILE_START_TIMEOUT)
        request.ack_addr = self._ensure_profile_ack_queue()

        def _send_should_stop() -> bool:
            return (self._profile_send_stopped()
                    or time.monotonic() >= deadline)

        try:
            sent = self._send_request(request,
                                      should_stop=_send_should_stop,
                                      deadline=deadline)
        except RequestSendCancelled as exc:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{kind}_profile: engine is dead.") from exc
            if self._profile_send_stopped():
                raise RuntimeError(
                    f"{kind}_profile: cancelled because the executor proxy is "
                    "shutting down.") from exc
            logger.warning(f"{kind}_profile: timed out sending request after "
                           f"{timeout:.1f}s.")
            raise RuntimeError(PROFILE_STOP_TIMEOUT if kind ==
                               "stop" else PROFILE_START_TIMEOUT) from exc
        if sent is False:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{kind}_profile: engine is dead.")
            if self._profile_send_stopped():
                raise RuntimeError(
                    f"{kind}_profile: cancelled because the executor proxy is "
                    "shutting down.")
            if time.monotonic() >= deadline:
                logger.warning(
                    f"{kind}_profile: timed out sending request after "
                    f"{timeout:.1f}s.")
                raise RuntimeError(PROFILE_STOP_TIMEOUT if kind ==
                                   "stop" else PROFILE_START_TIMEOUT)
            raise RuntimeError(f"Failed to queue profile {kind} request: "
                               "request queue is closed or saturated")
        self._wait_profile_ack(kind, request.request_id,
                               max(0.0, deadline - time.monotonic()))

    def _submit_profile_control(self, kind: str, request,
                                timeout: float) -> None:
        """Dispatch a profile-control request onto the owning thread.

        ``shutdown()`` cancels, then joins the profile thread and clears
        ``_profile_control_executor``, so a request arriving during or after
        teardown raises ``RuntimeError``. Futures stay tracked via
        ``add_done_callback`` until the worker finishes so interrupting the
        caller cannot drop tracking of a live profile control operation.
        """
        if getattr(self, "_is_remote_offload_frontend", False):
            raise RuntimeError(
                f"{kind}_profile is unavailable on offloaded frontends. "
                "Use the GEN launcher for profile control.")
        deadline = time.monotonic() + timeout
        with self._get_profile_control_lock():
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{kind}_profile: engine is dead.")
            if self._profile_control_cancelled or self.doing_shutdown:
                raise RuntimeError(
                    f"{kind}_profile: the executor proxy is shutting down; "
                    "profile control is unavailable.")
            executor = getattr(self, "_profile_control_executor", None)
            if executor is None:
                raise RuntimeError(
                    f"{kind}_profile: the executor proxy is shutting down or "
                    "already shut down; profile control is unavailable.")
            future = executor.submit(self._profile_control_call,
                                     kind,
                                     request,
                                     timeout,
                                     deadline=deadline)
            self._get_profile_control_futures().add(future)
        future.add_done_callback(self._discard_profile_control_future)
        try:
            remaining = max(0.0, deadline - time.monotonic())
            future.result(timeout=remaining)
        except concurrent.futures.TimeoutError as exc:
            cancelled = future.cancel()
            if not cancelled and future.done() and not future.cancelled():
                future.result()
                return
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{kind}_profile: engine is dead.") from exc
            phase = "queued" if cancelled else "running"
            logger.warning(f"{kind}_profile: timed out while {phase} after "
                           f"{timeout:.1f}s.")
            raise RuntimeError(PROFILE_STOP_TIMEOUT if kind ==
                               "stop" else PROFILE_START_TIMEOUT) from exc
        except concurrent.futures.CancelledError as exc:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or f"{kind}_profile: engine is dead.") from exc
            raise RuntimeError(
                f"{kind}_profile: cancelled because the executor proxy is "
                "shutting down.") from exc

    def _close_profile_control(self) -> bool:
        """Cancel in-flight profile calls, then join the profile thread and close ack transport.

        Follows the warn-and-continue teardown contract: if any worker call
        does not exit within the unwind budget, logs a warning, marks
        ``profile_ack_queue`` with ``abandon_on_del()``, and leaves
        ``_profile_control_executor`` set so a subsequent ``shutdown()`` call
        can retry.
        """
        with self._get_profile_control_lock():
            self._profile_control_cancelled = True
            executor = getattr(self, "_profile_control_executor", None)
            futures = tuple(self._get_profile_control_futures())
            thread = self._profile_control_thread

        if thread is not None and thread is threading.current_thread():
            raise RuntimeError("Profile control cannot join itself.")

        if executor is None and self._profile_ack_transport_closed:
            return True

        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

        pending = [f for f in futures if not f.done()]
        if pending:
            concurrent.futures.wait(pending, timeout=_UNWIND_SLACK_S)

        still_pending = [f for f in futures if not f.done()]
        if still_pending:
            logger.warning(
                "Proxy profile control operation did not finish within "
                f"{_UNWIND_SLACK_S}s; leaving profile_ack_queue "
                "open for retry.")
            ack_q = getattr(self, "profile_ack_queue", None)
            abandon = getattr(ack_q, "abandon_on_del", None)
            if callable(abandon):
                abandon()
            return False

        join_deadline = time.monotonic() + _UNWIND_SLACK_S
        worker_threads: set[threading.Thread] = set()
        if thread is not None:
            worker_threads.add(thread)
        if executor is not None:
            worker_threads.update(getattr(executor, "_threads", ()))
        for worker_thread in worker_threads:
            if worker_thread is threading.current_thread():
                raise RuntimeError("Profile control cannot join itself.")
            if worker_thread.is_alive():
                remaining = max(0.0, join_deadline - time.monotonic())
                if not _join_thread_bounded(worker_thread, remaining,
                                            "Proxy profile control thread"):
                    logger.warning(
                        "Proxy profile control thread did not exit within "
                        "shutdown budget; leaving profile_ack_queue open for "
                        "retry.")
                    ack_q = getattr(self, "profile_ack_queue", None)
                    abandon = getattr(ack_q, "abandon_on_del", None)
                    if callable(abandon):
                        abandon()
                    return False

        with self._get_profile_control_lock():
            if self._profile_control_executor is executor:
                self._profile_control_executor = None
            if self._profile_control_thread is thread:
                self._profile_control_thread = None
            ack_q = (getattr(self, "profile_ack_queue", None)
                     if not self._profile_ack_transport_closed else None)

        if ack_q is not None:
            transfer = getattr(ack_q, "transfer_thread_ownership", None)
            if callable(transfer):
                transfer()
            ack_q.close()
        with self._get_profile_control_lock():
            self._profile_ack_transport_closed = True
        return True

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
        still sees worker rejections. A call that races ``shutdown()`` can
        raise ``RuntimeError`` while the worker still acts on an already-sent
        request.
        """
        admin_client = self._proto_admin_client
        if admin_client is not None:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or "start_profile: engine is dead.")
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
                admin_client.call(
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(start_profile=command),
                    timeout=self._START_PROFILE_ACK_TIMEOUT_S)
            except TimeoutError as exc:
                if self._engine_unreachable():
                    raise EngineDeadError(
                        getattr(self, "_fatal_error", None)
                        or "start_profile: engine is dead.") from exc
                raise RuntimeError(PROFILE_START_TIMEOUT) from exc
            except ZmqControlError as exc:
                if exc.error.code == common_pb2.ERROR_CODE_INVALID_ARGUMENT:
                    raise ValueError(exc.error.message) from exc
                raise
            except RuntimeError as exc:
                if (self._engine_unreachable()
                        and "Control client is closed" in str(exc)):
                    raise EngineDeadError(
                        getattr(self, "_fatal_error", None)
                        or "start_profile: engine is dead.") from exc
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
        touches the ZMQ sockets. A call that races ``shutdown()`` can raise
        ``RuntimeError`` while the worker still acts on an already-sent
        request.
        """
        admin_client = self._proto_admin_client
        if admin_client is not None:
            if self._engine_unreachable():
                raise EngineDeadError(
                    getattr(self, "_fatal_error", None)
                    or "stop_profile: engine is dead.")
            from ...contracts.engine.v1.bindings import control_pb2
            from ...executor.zmq_wire.control import ControlMethod

            try:
                admin_client.call(
                    ControlMethod.ADMIN,
                    control_pb2.AdminRequest(
                        stop_profile=control_pb2.StopProfileCommand()),
                    timeout=self._STOP_PROFILE_ACK_TIMEOUT_S)
            except TimeoutError as exc:
                if self._engine_unreachable():
                    raise EngineDeadError(
                        getattr(self, "_fatal_error", None)
                        or "stop_profile: engine is dead.") from exc
                raise RuntimeError(PROFILE_STOP_TIMEOUT) from exc
            except RuntimeError as exc:
                if (self._engine_unreachable()
                        and "Control client is closed" in str(exc)):
                    raise EngineDeadError(
                        getattr(self, "_fatal_error", None)
                        or "stop_profile: engine is dead.") from exc
                raise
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
        if lock is not None:
            with lock:
                self._offload_ready_cached = False
                self._offload_ready_checked_at = 0.0
        wake = getattr(self, "_offload_ready_wake", None)
        if wake is not None:
            wake.set()

    def _probe_offload_readiness_once(self) -> bool:
        required, session_nonce = _offload_readiness_required(self)
        if not required:
            return True
        rpc = getattr(self, "rpc_client", None)
        if rpc is None:
            self.invalidate_offload_readiness_cache()
            return False
        is_remote_fe = bool(getattr(self, "_is_remote_offload_frontend", False))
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

        lock = getattr(self, "_offload_ready_lock", None)
        if lock is not None:
            with lock:
                self._offload_ready_cached = ok
                self._offload_ready_checked_at = time.monotonic() if ok else 0.0
        return ok

    def _start_offload_readiness_monitor(self) -> None:
        required, _ = _offload_readiness_required(self)
        if not required:
            return
        thr = getattr(self, "_offload_ready_thread", None)
        if thr is not None and thr.is_alive():
            return
        stop_evt = getattr(self, "_offload_ready_stop", None)
        wake_evt = getattr(self, "_offload_ready_wake", None)
        if stop_evt is None:
            stop_evt = threading.Event()
            self._offload_ready_stop = stop_evt
        if wake_evt is None:
            wake_evt = threading.Event()
            self._offload_ready_wake = wake_evt
        stop_evt.clear()
        wake_evt.clear()

        def _loop() -> None:
            while not stop_evt.is_set():
                self._probe_offload_readiness_once()
                ttl_s = max(0.05,
                            float(getattr(self, "_offload_ready_ttl_s", 0.25)))
                wake_evt.wait(timeout=ttl_s)
                wake_evt.clear()

        thread = threading.Thread(
            target=_loop,
            daemon=True,
            name=f"offload_ready_mon_{getattr(self, '_frontend_id', 0)}",
        )
        self._offload_ready_thread = thread
        thread.start()

    def _stop_offload_readiness_monitor(self) -> None:
        stop_evt = getattr(self, "_offload_ready_stop", None)
        wake_evt = getattr(self, "_offload_ready_wake", None)
        if stop_evt is not None:
            stop_evt.set()
        if wake_evt is not None:
            wake_evt.set()
        thr = getattr(self, "_offload_ready_thread", None)
        self._offload_ready_thread = None
        if thr is not None and thr.is_alive() and threading.current_thread(
        ) is not thr:
            thr.join(timeout=1.0)

    def check_offload_generation_ready(self,
                                       *,
                                       force_refresh: bool = False) -> bool:
        """Require both the GEN request connection and PPW readiness."""
        sender = getattr(self, "_request_sender", None)
        if sender is not None and sender.gen_disconnected:
            return False
        if not self._check_offload_feedin_ready(force_refresh):
            return False
        # Direct ingress can disconnect while the feed-in RPC is in flight.
        if getattr(self, "_uses_direct_meta_coordinator", False):
            coord = self._direct_meta_coordinator
            return coord is not None and coord.gen_ready
        return True

    def _check_offload_feedin_ready(self, force_refresh: bool) -> bool:
        required, _ = _offload_readiness_required(self)
        if not required:
            return True

        if force_refresh:
            return self._probe_offload_readiness_once()

        lock = getattr(self, "_offload_ready_lock", None)
        ttl_s = max(0.01, float(getattr(self, "_offload_ready_ttl_s", 0.25)))
        thr = getattr(self, "_offload_ready_thread", None)
        if thr is not None and thr.is_alive():
            # Never perform a blocking RPC on the caller/event-loop thread when
            # the background readiness monitor is active.
            now = time.monotonic()
            max_stale_s = max(ttl_s * 4.0, 1.5)
            cached = False
            age = max_stale_s
            if lock is not None:
                with lock:
                    cached = bool(self._offload_ready_cached)
                    checked_at = float(self._offload_ready_checked_at)
                    age = (now -
                           checked_at) if checked_at > 0.0 else max_stale_s
            if age >= ttl_s:
                wake = getattr(self, "_offload_ready_wake", None)
                if wake is not None:
                    wake.set()
            return bool(cached and age < max_stale_s)

        now = time.monotonic()
        if lock is not None:
            with lock:
                if (self._offload_ready_cached
                        and (now - self._offload_ready_checked_at) < ttl_s):
                    return True
        return self._probe_offload_readiness_once()

    def _handle_remote_gen_disconnect(self) -> None:
        """Fail outstanding waiters if the remote GEN request socket drops."""
        self.invalidate_offload_readiness_cache()
        sender = getattr(self, "_request_sender", None)
        with self._get_admission_lock():
            pending = list(self._results.items())
            self._results.clear()
            callbacks = (sender.discard_pending_submissions()
                         if sender is not None else [])
        for callback in callbacks:
            _RequestSender._invoke_on_drop(callback)
        # A local PUSH does not confirm receipt. Cancel possible GEN work
        # and reclaim direct PPW grants before the caller consumes the error.
        coord = getattr(self, "_direct_meta_coordinator", None)
        for cid, res in pending:
            should_abort = True
            if coord is not None:
                coord.cancel_request(cid, withdraw_grant=True)
            elif sender is not None:
                try:
                    should_abort = not self._send_request(
                        CancellingRequest(cid))
                except Exception as exc:  # noqa: BLE001 - notify all waiters
                    logger.warning(f"Failed to queue GEN cancel {cid}: {exc}")
            err = ErrorResponse(
                cid,
                OffloadNotReadyError(
                    "Remote GEN ingress disconnected before final response"),
                getattr(res, "request_id", cid),
                should_abort=should_abort,
            )
            self._fail_results_once([res], err, use_postproc_pool=False)

    def _fail_offload_launcher_waiters(self, cids: list[int],
                                       reason: str) -> None:
        if not cids:
            return
        to_fail: list[tuple[int, GenerationResult]] = []
        with self._get_admission_lock():
            for cid in cids:
                res_obj = self._results.pop(cid, None)
                if res_obj is not None:
                    to_fail.append((cid, res_obj))
        for cid, gen_result in to_fail:
            try:
                cancelled = self._send_request(CancellingRequest(cid))
            except Exception as exc:
                logger.warning(f"Failed to queue GEN cancel {cid}: {exc}")
                cancelled = False
            self._fail_results_once(
                [gen_result],
                ErrorResponse(
                    cid,
                    OffloadNotReadyError(reason),
                    gen_result.request_id,
                    should_abort=not cancelled,
                ),
                use_postproc_pool=False,
            )

    def _record_offload_ppw_output(self, message: LauncherOutput) -> None:
        """Check continuity before dispatch can publish any part of this batch."""
        lane = message.ppw_index
        self._offload_ppw_frames += 1
        self._offload_ppw_last_seen[lane] = time.monotonic()
        self._offload_ppw_catchup_deadlines.pop(lane, None)
        instance, expected = self._offload_ppw_sequences.get(
            lane, (message.instance_id, 0))
        self._offload_ppw_sequences[lane] = (message.instance_id,
                                             message.sequence + 1)
        if instance != message.instance_id:
            reason = "Offloaded PostprocWorker restarted before delivering final response"
        elif expected != message.sequence:
            reason = (f"Offloaded PostprocWorker {lane} result sequence gap "
                      f"(expected {expected}, received {message.sequence})")
        else:
            return

        # The missing batch can contain any active request on this lane.
        self.invalidate_offload_readiness_cache()
        self._fail_offload_launcher_waiters([
            cid for cid in list(self._results)
            if cid % self._offload_num_ppw == lane
        ], reason)

    def _check_offload_launcher_disconnects(self) -> None:
        """Fail outstanding launcher requests on full or partial PPW disconnects."""
        mon = getattr(self, "_offload_result_monitor", None)
        if mon is None:
            return
        now = time.monotonic()
        self._offload_last_disc_check = now
        handshake_ev = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED",
                               zmq.EVENT_ACCEPTED)
        saw_disconnect = False
        for ev, val in poll_zmq_monitor_events(mon):
            if ev == zmq.EVENT_ACCEPTED:
                self._offload_result_peer_fds.add(val)
                if handshake_ev == zmq.EVENT_ACCEPTED:
                    self._offload_result_had_peer = True
            elif ev == handshake_ev:
                # EVENT_HANDSHAKE_SUCCEEDED carries status 0, not an FD.
                self._offload_result_had_peer = True
            elif ev == zmq.EVENT_DISCONNECTED:
                self._offload_result_peer_fds.discard(val)
                self._offload_ppw_old_pipes += 1
                saw_disconnect = True

        if saw_disconnect:
            self.invalidate_offload_readiness_cache()
            # Monitor events identify a socket, not its lane. Keep checking
            # all lanes even when no requests were active at disconnect.
            if self._offload_result_disconnect_at is None:
                self._offload_result_disconnect_at = now

        # A reconnected PPW can have two pipes in the fair queue until
        # its disconnected pipe drains. An empty queue retires all old pipes.
        since = self._offload_result_disconnect_at
        if since is None:
            return
        result_queue = getattr(self, "result_queue", None)
        pipe = getattr(result_queue, "queue", result_queue)
        queued = pipe is not None and pipe.socket.poll(0, zmq.POLLIN)
        if not queued:
            self._offload_ppw_old_pipes = 0

        if not self._results:
            return

        if self._offload_result_had_peer and not self._offload_result_peer_fds:
            self.invalidate_offload_readiness_cache()
            self._fail_offload_launcher_waiters(
                list(self._results),
                "Offloaded PostprocWorker disconnected before delivering final response",
            )
            return

        grace = self._offload_partial_disconnect_grace_s
        cutoff = now - grace
        if since > cutoff:
            return
        silent = {
            lane
            for lane in range(self._offload_num_ppw)
            if self._offload_ppw_last_seen.get(lane, since) <= cutoff
        }
        if not silent:
            return

        # A stalled dispatcher may have a heartbeat queued behind another
        # lane's frame. Give the fair-queued PULL socket one round to drain.
        # Count actual reads so a second scheduling pause cannot spend this
        # allowance. Only a frame from the silent lane can reset its limit.
        deadlines = self._offload_ppw_catchup_deadlines
        frames = self._offload_ppw_frames
        pipes = max(self._offload_num_ppw, len(self._offload_result_peer_fds))
        old = self._offload_ppw_old_pipes
        expired = set()
        for lane in silent:
            if not queued:
                # No buffered output can explain this silence. Keep the lane
                # expired until it produces another authenticated frame.
                deadlines[lane] = (0, 0)
                expired.add(lane)
                continue
            limit, previous = deadlines.setdefault(lane,
                                                   (frames + pipes + old, old))
            # Other PPWs may reconnect during the drain itself. Allow one
            # more pipe per other PPW, never an unbounded extension on churn.
            extra = min(max(0, old - previous), self._offload_num_ppw - 1)
            if not limit or frames >= limit + extra:
                expired.add(lane)
        if not expired:
            return
        self._fail_offload_launcher_waiters(
            [
                cid for cid in list(self._results)
                if cid % self._offload_num_ppw in expired
            ],
            "Offloaded PostprocWorker result channel disconnected before delivering final response",
        )

    def dispatch_result_task(self) -> bool:
        # TODO[chunweiy]: convert the dispatch_result_task to async, that should
        # benefit from zmq.asyncio.Context
        try:
            if (getattr(self, "_is_supervised", False)
                    or getattr(self, "_is_remote_offload_frontend", False)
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
            self._result_stream_eof = True
            return False  # shutdown the thread
        from_proto_frame = isinstance(res, RawServeEngineFrame)
        decode_failed_handles: set[int] = set()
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
                    decode_failed_handles.add(bad_handle)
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
                    else:
                        record_deferred = getattr(self,
                                                  "_record_deferred_abort_id",
                                                  None)
                        if record_deferred is not None:
                            record_deferred(bad_handle)
            if res is None:
                self._result_stream_eof = True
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

        if (getattr(self, "_offload_cfg", None) is not None
                and isinstance(res, LauncherOutput)):
            self._record_offload_ppw_output(res)
            res = res.batch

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
            local_cancel_failed = client_id in decode_failed_handles
            if thinking is not None:
                dead_continuation_error: Optional[EngineDeadError] = None
                with self._thinking_lock:
                    budget = thinking.get(client_id)
                    if budget is None or self._results.get(
                            client_id) is not result:
                        release_undelivered_response(res)
                        return
                    try:
                        if self.doing_shutdown:
                            self._abort_thinking_candidates(thinking)
                        res, cancel, continuation = budget.consume(res)
                        if cancel:
                            cancel_sent = False
                            cancel_error: Optional[str] = None
                            try:
                                cancel_sent = self._send_request(
                                    CancellingRequest(client_id)) is not False
                                if cancel_sent:
                                    budget.submitted = False
                                    discard_deferred = getattr(
                                        self, "_discard_deferred_abort_id",
                                        None)
                                    if discard_deferred is not None:
                                        discard_deferred(client_id)
                            except EngineDeadError as dead_exc:
                                dead_continuation_error = dead_exc
                            except RequestSendCancelled as cancel_exc:
                                if not (getattr(self, "doing_shutdown", False)
                                        or getattr(self, "_engine_dead", False)
                                        or getattr(self,
                                                   "_request_transport_closed",
                                                   False)):
                                    dead_continuation_error = EngineDeadError(
                                        self._fatal_error or cancel_exc)
                            except (OSError, StrictProtoWireError,
                                    zmq.ZMQError) as exc:
                                cancel_error = str(exc)
                            if (dead_continuation_error is None
                                    and not cancel_sent):
                                if (getattr(self, "doing_shutdown", False)
                                        or getattr(self, "_engine_dead", False)
                                        or getattr(self,
                                                   "_request_transport_closed",
                                                   False)):
                                    release_undelivered_response(res)
                                    return
                                release_undelivered_response(res)
                                local_cancel_failed = True
                                record_deferred = getattr(
                                    self, "_record_deferred_abort_id", None)
                                if record_deferred is not None:
                                    record_deferred(client_id)
                                res = ErrorResponse(
                                    client_id,
                                    cancel_error or
                                    f"Failed to queue thinking-budget cancellation "
                                    f"for request {client_id}: request queue is saturated",
                                    result.request_id,
                                )
                                continuation = None
                        if (dead_continuation_error is None
                                and continuation is not None):
                            if not cancel:
                                deferred_lock = self.__dict__.setdefault(
                                    "_deferred_abort_lock", threading.RLock())
                                with deferred_lock:
                                    budget.submitted = False
                                    discard_deferred = getattr(
                                        self, "_discard_deferred_abort_id",
                                        None)
                                    if discard_deferred is not None:
                                        discard_deferred(client_id)
                            if (getattr(self, "_engine_dead", False)
                                    or getattr(self, "doing_shutdown", False)):
                                release_undelivered_response(res)
                                return
                            next_id = self._get_next_client_id()
                            continuation.set_id(next_id)
                            # Publish the mapping before sending: dispatch can see
                            # a fast response before acquiring _thinking_lock.
                            self._results[next_id] = result
                            thinking[next_id] = budget
                            try:
                                if self._send_request(continuation) is False:
                                    raise StrictProtoWireError(
                                        "Proxy request sender rejected continuation during shutdown"
                                    )
                            except EngineDeadError as dead_exc:
                                self._results.pop(next_id, None)
                                thinking.pop(next_id, None)
                                discard_deferred = getattr(
                                    self, "_discard_deferred_abort_id", None)
                                if discard_deferred is not None:
                                    discard_deferred(next_id)
                                dead_continuation_error = dead_exc
                            except RequestSendCancelled as cancel_exc:
                                self._results.pop(next_id, None)
                                thinking.pop(next_id, None)
                                discard_deferred = getattr(
                                    self, "_discard_deferred_abort_id", None)
                                if discard_deferred is not None:
                                    discard_deferred(next_id)
                                if (getattr(self, "doing_shutdown", False)
                                        or getattr(self, "_engine_dead", False)
                                        or getattr(self,
                                                   "_request_transport_closed",
                                                   False)):
                                    release_undelivered_response(res)
                                    return
                                dead_continuation_error = EngineDeadError(
                                    self._fatal_error or cancel_exc)
                            except (OSError, StrictProtoWireError,
                                    zmq.ZMQError):
                                self._results.pop(next_id, None)
                                thinking.pop(next_id, None)
                                discard_deferred = getattr(
                                    self, "_discard_deferred_abort_id", None)
                                if discard_deferred is not None:
                                    discard_deferred(next_id)
                                raise
                            else:
                                deferred_lock = self.__dict__.setdefault(
                                    "_deferred_abort_lock", threading.RLock())
                                with deferred_lock:
                                    self._results.pop(client_id, None)
                                    thinking.pop(client_id)
                                    discard_deferred = getattr(
                                        self, "_discard_deferred_abort_id",
                                        None)
                                    if discard_deferred is not None:
                                        discard_deferred(client_id)
                                    budget.submitted = True
                                    if getattr(self, "_engine_dead", False):
                                        record_deferred = getattr(
                                            self, "_record_deferred_abort_id",
                                            None)
                                        if record_deferred is not None:
                                            record_deferred(next_id)
                                if self._wire_decode_logged_handles is not None:
                                    self._wire_decode_logged_handles.discard(
                                        client_id)
                    except (OSError, StrictProtoWireError, zmq.ZMQError) as exc:
                        release_undelivered_response(res)
                        res = ErrorResponse(client_id, str(exc),
                                            result.request_id)
                    if dead_continuation_error is None:
                        if res is None:
                            return
                        has_error = isinstance(
                            res, ErrorResponse) or res.has_error()
                        if (not local_cancel_failed
                                and (has_error or res.result.is_final)):
                            deferred_lock = self.__dict__.setdefault(
                                "_deferred_abort_lock", threading.RLock())
                            with deferred_lock:
                                budget.submitted = False
                                discard_deferred = getattr(
                                    self, "_discard_deferred_abort_id", None)
                                if discard_deferred is not None:
                                    discard_deferred(client_id)
                        if has_error:
                            for sibling_id in tuple(thinking):
                                if sibling_id != client_id:
                                    sibling_budget = thinking[sibling_id]
                                    if (sibling_budget.submitted
                                            and not sibling_budget.aborted):
                                        if self._cancel_thinking_candidate(
                                                sibling_id,
                                                budget=sibling_budget):
                                            sibling_budget.aborted = True
                                    self._results.pop(sibling_id, None)
                                    if self._wire_decode_logged_handles is not None:
                                        self._wire_decode_logged_handles.discard(
                                            sibling_id)
                                    thinking.pop(sibling_id)
                        else:
                            if result.sampling_params.logprobs is None:
                                res.result.log_probs = None
                            res.result.sequence_index = budget.sequence_index
                            if res.result.is_final and len(thinking) > 1:
                                thinking.pop(client_id)
                                self._results.pop(client_id, None)
                                if self._wire_decode_logged_handles is not None:
                                    self._wire_decode_logged_handles.discard(
                                        client_id)
                                res.result.is_final = res.result.is_request_done = False
                        if frontend_postproc is None and (has_error or
                                                          res.result.is_final):
                            deferred_lock = self.__dict__.setdefault(
                                "_deferred_abort_lock", threading.RLock())
                            with deferred_lock:
                                self._thinking_requests.pop(
                                    result.request_id, None)
                                self._results.pop(client_id, None)
                            if self._wire_decode_logged_handles is not None:
                                self._wire_decode_logged_handles.discard(
                                    client_id)
                if dead_continuation_error is not None:
                    release_undelivered_response(res)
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
            is_terminal = (isinstance(res, ErrorResponse)
                           or (is_llm_response(res) and
                               (res.has_error() or res.result.is_final))
                           or (isinstance(res, PostprocWorker.Output)
                               and res.is_final))
            if frontend_postproc is not None:
                if is_terminal and not local_cancel_failed:
                    deferred_lock = self.__dict__.setdefault(
                        "_deferred_abort_lock", threading.RLock())
                    with deferred_lock:
                        try:
                            setattr(result, "_engine_request_done", True)
                        except AttributeError:
                            pass
                        discard_deferred = getattr(
                            self, "_discard_deferred_abort_id", None)
                        if discard_deferred is not None:
                            discard_deferred(client_id)
                frontend_postproc.submit(res, result,
                                         self._retire_postprocessed_result)
                return
            if is_terminal:
                if (isinstance(res, (ErrorResponse, PostprocWorker.Output))
                        and getattr(res, "should_abort", False)
                        and not getattr(result, "_aborted", False) and
                    (self._request_sender is not None or getattr(
                        self, "_direct_meta_coordinator", None) is not None)):
                    try:
                        self.abort_request(client_id)
                    except Exception as abort_exc:
                        local_cancel_failed = True
                        logger.debug(
                            f"Failed to abort request {client_id} after error "
                            f"response (ignored): {abort_exc}")
                deferred_lock = self.__dict__.setdefault(
                    "_deferred_abort_lock", threading.RLock())
                with deferred_lock:
                    self._results.pop(client_id, None)
                    if not local_cancel_failed:
                        discard_deferred = getattr(
                            self, "_discard_deferred_abort_id", None)
                        if discard_deferred is not None:
                            discard_deferred(client_id)
                if self._wire_decode_logged_handles is not None:
                    self._wire_decode_logged_handles.discard(client_id)
                if not self._fail_results_once(
                    [result], res, use_postproc_pool=False):
                    release_undelivered_response(res)
                return
            notify_lock = self.__dict__.setdefault("_terminal_notify_lock",
                                                   threading.Lock())
            dropped = False
            with notify_lock:
                if getattr(result, "_proxy_terminal_error_notified", False):
                    dropped = True
                else:
                    queue = result.queue
                    if isinstance(queue, _SyncQueue):
                        queue.put_nowait(res)
                        async_queues.append(queue)
                        # all the loops are identical
                        event_loop = event_loop or queue.loop
                    else:
                        queue.put(res)
            if dropped:
                release_undelivered_response(res)
                return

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
            if (getattr(self, "_offload_cfg", None) is not None and getattr(
                    self, "_offload_result_monitor", None) is not None):
                now_disc = time.monotonic()
                if (now_disc - getattr(self, "_offload_last_disc_check", 0.0)
                        >= 0.05):
                    self._check_offload_launcher_disconnects()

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
            state = getattr(self, "_result_queue_close_state", "none")
            if state == "pending" or (state == "none" and getattr(
                    self, "_result_queue_close_deferred", False)):
                self._result_queue_close_state = "closing"
                self._result_queue_close_deferred = False
                close_now = True
        if close_now:
            closed_ok = False
            try:
                if getattr(self, "_offload_result_monitor", None) is not None:
                    self._close_offload_result_monitor()
                self._finish_pending_requests()
                if getattr(self, "result_queue", None) is not None:
                    self.result_queue.close()
                closed_ok = True
            finally:
                with self._get_admission_lock():
                    if closed_ok:
                        self._result_queue_close_state = "closed"
                        self._result_queue_close_deferred = False
                    else:
                        self._result_queue_close_state = "pending"
                        self._result_queue_close_deferred = True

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
                self._result_queue_close_state = "none"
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
            pool = getattr(self, "_frontend_postproc_pool", None)
            results_map = getattr(self, "_results", None)
            if not results_map:
                return
            thinking_lock = getattr(self, "_thinking_lock", None)
            if thinking_lock is not None:
                with thinking_lock:
                    pending_items = _unique_result_items(results_map)
                    results_map.clear()
                    if hasattr(self, "_thinking_requests"):
                        self._thinking_requests.clear()
            else:
                pending_items = _unique_result_items(results_map)
                results_map.clear()
                if hasattr(self, "_thinking_requests"):
                    self._thinking_requests.clear()
        if pool is not None:
            shutdown_err = EngineDeadError(
                RuntimeError("Executor proxy shut down"))
            self._fail_results_once([result for _, result in pending_items],
                                    shutdown_err,
                                    use_postproc_pool=True,
                                    postproc_pool=pool)
            return
        for client_id, result in pending_items:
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
        thread: Optional[ManagedThread] = getattr(self,
                                                  "dispatch_result_thread",
                                                  None)
        if thread is None or not thread.is_alive():
            return True
        if threading.current_thread() is thread:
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
        if len(status) >= 3 and isinstance(status[2], (list, tuple)):
            worker_process_identities: List[WorkerProcessIdentity] = status[2]
            rank0_identity = next(
                (w for w in worker_process_identities
                 if isinstance(w, WorkerProcessIdentity) and w.rank == 0),
                None,
            )
            if rank0_identity is not None:
                self._rank0_process_identity = rank0_identity
            if self._can_monitor_worker_processes():
                self._worker_process_monitor.register(worker_process_identities)

    def _can_monitor_worker_processes(self) -> bool:
        """Return whether the session uses locally spawned MPI workers."""
        return not isinstance(
            self.mpi_session,
            (MpiCommSession, RemoteMpiCommSessionClient),
        )

    def _abort_all_requests(self) -> set[int]:
        # The results can be finished during this loop, so self._results may be changed.
        aborted_ids: set[int] = set()
        thinking_lock = getattr(self, "_thinking_lock", None)
        with (thinking_lock
              if thinking_lock is not None else contextlib.nullcontext()):
            snapshot = list(self._results.items())
        seen: set[int] = set()
        for key, result in snapshot:
            if id(result) in seen:
                continue
            with (thinking_lock
                  if thinking_lock is not None else contextlib.nullcontext()):
                if self._results.get(key) is not result:
                    continue
                seen.add(id(result))
                thinking_requests = getattr(self, "_thinking_requests", None)
                req_id = getattr(result, "request_id", None)
                thinking = (thinking_requests.get(req_id) if thinking_requests
                            and req_id is not None else None)
                if thinking is not None:
                    self._abort_thinking_candidates(thinking,
                                                    mark_on_reject=False)
                    deferred = getattr(self, "_deferred_abort_ids", None) or ()
                    for active_id, budget in thinking.items():
                        if budget.aborted and active_id not in deferred:
                            aborted_ids.add(active_id)
                    try:
                        result._aborted = True
                    except AttributeError:
                        pass
                    continue
            if getattr(result, "_engine_request_done", False):
                continue
            try:
                result.abort()
                if key not in (getattr(self, "_deferred_abort_ids", None)
                               or ()):
                    aborted_ids.add(key)
            except RequestSendCancelled:
                break
            except (OSError, StrictProtoWireError, zmq.ZMQError) as exc:
                if not getattr(self, "_defer_abort_transport_errors", False):
                    raise
                self._record_deferred_abort_id(key)
                logger.debug(
                    f"Unable to abort request {key} during shutdown: {exc}")
        return aborted_ids

    def pre_shutdown(self):
        if not self.workers_started:
            return
        logger_debug('Proxy.pre_shutdown...\n', "yellow")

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
        if not self.doing_shutdown:
            self._arm_request_shutdown_deadline()
        with self._get_admission_lock():
            lock = getattr(self, "_thinking_lock", None)
            if lock is not None:
                with lock:
                    if self.doing_shutdown:
                        return
                    self.doing_shutdown = True
            else:
                if self.doing_shutdown:
                    return
                self.doing_shutdown = True
            if (send_sentinel and not self._shutdown_sentinel_dispatched
                    and not self._request_queue_closed):
                self._shutdown_sentinel_pending = True

        self._profile_control_cancelled = True
        self._arm_request_shutdown_deadline()
        monitor = getattr(self, "_worker_process_monitor", None)
        if monitor is not None:
            monitor.close()

        # Wake the error monitor thread immediately so it exits cleanly
        if hasattr(self, '_shutdown_event'):
            self._shutdown_event.set()

        self._wait_inflight_submits()
        with self._get_admission_lock():
            self._shutdown_aborts_started = True
        sender = getattr(self, "_request_sender", None)
        if sender is not None and hasattr(sender, "close_submissions"):
            sender.close_submissions()

        try:
            self._abort_all_requests()
        except Exception as exc:
            self._record_shutdown_sentinel_error(exc)
            logger.error(
                f"Failed to abort in-flight requests during pre_shutdown: {exc}"
            )

        try:
            active_deadline = getattr(self, "_active_shutdown_deadline", None)
            deadline_override = (min(
                active_deadline,
                time.monotonic() + self._REQUEST_SHUTDOWN_TIMEOUT_S)
                                 if active_deadline is not None else None)
            self._close_request_sender(send_sentinel=send_sentinel,
                                       deadline_override=deadline_override)
        except Exception as exc:
            # Record sentinel send error so shutdown() still runs full
            # resource teardown (sockets, IPC dir, wire state, MPI session)
            # before surfacing the error.
            self._record_shutdown_sentinel_error(exc)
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

    @staticmethod
    def _adapt_legacy_whisper_request(request: object) -> object:
        if (isinstance(request, GenerationRequest)
                and request.sampling_params._begin_suppress_token_ids):
            # The legacy worker expects the Whisper mask as a Python callback.
            from ..._whisper_logits import _WhisperSuppressTokensLogitsProcessor

            request = copy(request)
            sp = request.sampling_params = copy(request.sampling_params)
            callbacks = sp.logits_processor
            if not isinstance(callbacks, (list, tuple)):
                callbacks = () if callbacks is None else (callbacks, )
            sp.logits_processor = [
                *callbacks,
                _WhisperSuppressTokensLogitsProcessor(
                    suppress_token_ids=(),
                    begin_suppress_token_ids=sp._begin_suppress_token_ids)
            ]
            sp._begin_suppress_token_ids = ()
        return request

    def _send_request(
        self,
        request: object,
        *,
        should_stop: Optional[Callable[[], bool]] = None,
        deadline: Optional[float] = None,
        reserved_submission: bool = False,
        pre_signed_reg: Optional[bytes] = None,
        pre_built_frame: Optional[bytes] = None,
        pre_built_sender_payload: Optional[
            "bytes | _PrebuiltOffloadFrame"] = None,
        on_reserve_consumed: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Send a request to the rank-0 worker.

        With ``_request_sender`` active the request is serialized on the caller's
        thread and handed to the sender thread (which uses the sender's own
        ``should_stop`` callback while writing, plus any per-item ``deadline``).
        Without a sender thread, direct writes are serialized by
        ``_request_send_lock`` and poll ``should_stop`` (defaulting to
        ``_request_send_stopped``), raising ``RequestSendCancelled`` if stopped
        before delivery.

        With TLLM_ENGINE_PROTO_MODE=auto|strict the request is sent as a
        serve_engine.v1 frame instead when it can be encoded. Frontend
        postprocessing keeps PostprocParams local.

        Returns:
            True if the request was sent or queued for delivery, False if it was
            dropped because the request transport or ``_request_sender`` is
            already closed or ``deadline`` expired.
        """
        if (getattr(self, "_is_remote_offload_frontend", False)
                and isinstance(request, GenerationRequest)
                and _request_has_local_multimodal_handles(request)):
            raise ValueError(
                "Cross-node offloaded GEN frontend cannot transmit node-local "
                "multimodal tensor handles to remote GEN")
        if should_stop is not None:
            stop = should_stop
        elif self._request_sender is not None:
            stop = self._request_send_stopped
        else:
            stop = self._direct_request_send_stopped
        is_submission = isinstance(request, GenerationRequest)
        dedup_key: Optional[tuple[str,
                                  int]] = (("cancel", request.id) if isinstance(
                                      request, CancellingRequest) else None)
        wire_mode = self._serve_engine_wire_mode
        pre_send_check = (self._check_supervised_send_allowed if (
            is_submission and getattr(self, "_is_supervised", False)) else None)
        if self._request_sender is not None:
            if stop():
                raise RequestSendCancelled(
                    "Proxy request send interrupted before queueing.")
            remote_submission_attempted = False
            sender_for_wire: object = self._request_sender
            if ((is_submission or dedup_key is not None)
                    and hasattr(self._request_sender, "close_submissions")):
                parent_sender = self._request_sender
                bounded = getattr(parent_sender, "_bounded_offload", False)
                results = self._results if bounded and is_submission else None

                class _SenderPolicyView:

                    def send(self, payload, *, on_drop=None, deadline=None):
                        nonlocal remote_submission_attempted
                        if results is not None:
                            remote_submission_attempted = True
                            return parent_sender.send(
                                payload,
                                on_drop=on_drop,
                                deadline=deadline,
                                is_submission=True,
                                reserved_submission=reserved_submission,
                                on_reserve_consumed=on_reserve_consumed,
                                is_active=lambda: request.id in results)
                        return parent_sender.send(payload,
                                                  on_drop=on_drop,
                                                  deadline=deadline,
                                                  is_submission=is_submission,
                                                  dedup_key=dedup_key)

                sender_for_wire = _SenderPolicyView()
            if wire_mode != "off":
                original_request = None
                if (self._frontend_postproc_pool is not None and is_submission
                        and request.postproc_params is not None):
                    original_request = request
                    request = copy(request)
                    request.postproc_params = None
                from .zmq_wire import proxy_send_request
                if proxy_send_request(
                        self.request_queue,
                        request,
                        mode=wire_mode,
                        frontend_id=getattr(self, "_frontend_id", 0),
                        request_sender=sender_for_wire,
                        session_key=getattr(self, "_wire_session_key", None),
                        peer_protocol_minor=self.peer_protocol_minor,
                        original_request=original_request,
                        shm_token=getattr(self, "_request_shm_token", None),
                        pre_send_check=pre_send_check,
                        deadline=deadline):
                    return True
                # A rejected remote frame already consumed its reservation.
                if wire_mode == "strict" or remote_submission_attempted:
                    return False
                if (getattr(self._request_sender, "_closed", False) or
                    (is_submission and getattr(self._request_sender,
                                               "_submissions_closed", False))):
                    return False
                if deadline is not None and time.monotonic() >= deadline:
                    return False
            if getattr(self._request_sender, "_bounded_offload", False):
                if pre_built_sender_payload is None:
                    request = self._adapt_legacy_whisper_request(request)
                    if self._request_sender._batch_requests:
                        pre_built_sender_payload = pickle.dumps(
                            request, pickle.HIGHEST_PROTOCOL)
                    else:
                        pre_built_sender_payload = _PrebuiltOffloadFrame(
                            self.request_queue._prepare_data(request))
                return sender_for_wire.send(pre_built_sender_payload,
                                            deadline=deadline) is not False
            request = self._adapt_legacy_whisper_request(request)
            payload = pickle.dumps(request, pickle.HIGHEST_PROTOCOL)
            send_kwargs: dict[str, object] = {}
            if hasattr(self._request_sender, "close_submissions"):
                send_kwargs["is_submission"] = is_submission
                send_kwargs["dedup_key"] = dedup_key
            if deadline is not None:
                try:
                    accepted = self._request_sender.send(payload,
                                                         deadline=deadline,
                                                         **send_kwargs)
                except TypeError as exc:
                    if "deadline" not in str(exc):
                        raise
                    accepted = self._request_sender.send(payload, **send_kwargs)
            else:
                accepted = self._request_sender.send(payload, **send_kwargs)
            return accepted is not False

        coord = getattr(self, "_direct_meta_coordinator", None)
        if getattr(self, "_uses_direct_meta_coordinator", False):
            if coord is None:
                return False
        if coord is not None:
            request = self._adapt_legacy_whisper_request(request)
            if isinstance(request, GenerationRequest):
                if pre_signed_reg is not None and pre_built_frame is not None:
                    return coord.submit_prepared_request(
                        request.id,
                        pre_signed_reg,
                        pre_built_frame,
                        self._results.get(request.id),
                        reserved_slot=reserved_submission,
                        on_reserve_consumed=on_reserve_consumed,
                    )
                reg_msg = build_direct_reg_fp_msg(request)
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
        self._acquire_request_send_lock(stop, deadline=deadline)
        lock = self._get_request_send_lock()
        try:
            if self._request_transport_closed:
                return False
            transfer = getattr(self.request_queue, "transfer_thread_ownership",
                               None)
            if callable(transfer):
                transfer()
            if wire_mode != "off":
                original_request = None
                if (self._frontend_postproc_pool is not None and is_submission
                        and request.postproc_params is not None):
                    original_request = request
                    request = copy(request)
                    request.postproc_params = None
                from .zmq_wire import proxy_send_request
                if proxy_send_request(
                        self.request_queue,
                        request,
                        mode=wire_mode,
                        frontend_id=getattr(self, "_frontend_id", 0),
                        request_sender=None,
                        session_key=getattr(self, "_wire_session_key", None),
                        peer_protocol_minor=self.peer_protocol_minor,
                        original_request=original_request,
                        shm_token=getattr(self, "_request_shm_token", None),
                        pre_send_check=pre_send_check,
                        should_stop=stop):
                    return True
                if wire_mode == "strict":
                    return False
            request = self._adapt_legacy_whisper_request(request)
            if hasattr(self.request_queue, "put_interruptible"):
                self.request_queue.put_interruptible(request, stop)
            else:
                self.request_queue.put(request)
            return True
        finally:
            lock.release()

    def _acquire_request_send_lock_until(self, lock: threading.RLock,
                                         deadline: float) -> bool:
        """Acquire ``lock`` until ``deadline``, slicing waits to notice engine death."""
        dead_applied = self._engine_unreachable()
        if dead_applied:
            deadline = min(deadline,
                           time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
        while True:
            if not dead_applied and self._engine_unreachable():
                deadline = min(
                    deadline,
                    time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
                dead_applied = True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return lock.acquire(blocking=False)
            slice_wait = (min(0.05, remaining)
                          if not dead_applied else remaining)
            t0 = time.monotonic()
            if lock.acquire(timeout=slice_wait):
                return True
            if dead_applied or slice_wait >= remaining:
                return False
            if (time.monotonic() - t0) < (slice_wait * 0.5):
                if not self._engine_unreachable():
                    return False
                deadline = min(
                    deadline,
                    time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
                dead_applied = True

    def _close_request_sender(
            self,
            send_sentinel: bool = False,
            *,
            sentinel_timeout_ms: Optional[int] = None,
            deadline_override: Optional[float] = None) -> bool:
        """Stop the request sender (if any), optionally send the sentinel, and close request admission.

        Arms the bounded request shutdown deadline, waits up to the remaining
        budget plus ``_UNWIND_SLACK_S`` for the sender thread and any direct
        writer holding ``_request_send_lock``, then marks
        ``_request_transport_closed``. On a bounded-wait overrun, logs a
        warning, marks ``request_queue`` with ``abandon_on_del()``, and returns
        ``False`` so the socket stays open while its writer is still alive.

        Returns:
            True if all request writers have stopped and ``request_queue`` is
            safe to close; False if a writer overran the bounded wait.
        """
        with self._get_admission_lock():
            if (send_sentinel and not self._shutdown_sentinel_dispatched
                    and not self._request_queue_closed):
                self._shutdown_sentinel_pending = True
            sender_wants_sentinel = self._shutdown_sentinel_pending
        if (self._request_transport_closed
                and not self._request_sender_still_alive()
                and not sender_wants_sentinel):
            return True
        deadline = self._arm_request_shutdown_deadline()
        sender: Optional[_RequestSender] = getattr(self, "_request_sender",
                                                   None)
        if sender is not None:
            sender_deadline = (deadline_override if deadline_override
                               is not None else deadline + _UNWIND_SLACK_S)
            dead_applied = self._engine_unreachable()
            if dead_applied:
                sender_deadline = min(
                    sender_deadline,
                    time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
            caller_sends = False
            still_alive = False
            pending_caller_sends = False
            while True:
                if not dead_applied and self._engine_unreachable():
                    sender_deadline = min(
                        sender_deadline,
                        time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
                    dead_applied = True
                remaining = max(0.0, sender_deadline - time.monotonic())
                slice_wait = (min(0.05, remaining) if not dead_applied
                              and remaining > 0.0 else remaining)
                t0 = time.monotonic()
                caller_sends = sender.close(timeout=slice_wait,
                                            send_sentinel=sender_wants_sentinel)
                sentinel_state = getattr(sender, "shutdown_sentinel_state",
                                         None)
                if callable(sentinel_state):
                    still_alive, pending_caller_sends = sentinel_state()
                else:
                    still_alive = self._request_sender_still_alive()
                    pending_caller_sends = caller_sends
                if not still_alive or dead_applied or slice_wait >= remaining:
                    break
                if (time.monotonic() - t0) < (slice_wait * 0.5):
                    if not self._engine_unreachable():
                        break
                    sender_deadline = min(
                        sender_deadline,
                        time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
                    dead_applied = True
            if still_alive:
                self._abandon_request_queue_if_sender_alive()
                return False
            sender_sentinel_err: Optional[BaseException] = None
            with self._get_admission_lock():
                consume_err = getattr(sender, "consume_sentinel_error", None)
                if callable(consume_err):
                    sentinel_err = consume_err()
                    if sentinel_err is not None:
                        sender_sentinel_err = sentinel_err
                        if (not getattr(self,
                                        "_shutdown_sentinel_error_recorded",
                                        False)
                                and not self._was_reported_shutdown_error(
                                    sentinel_err)):
                            self._shutdown_sentinel_error = sentinel_err
                            self._shutdown_sentinel_error_recorded = True
                if (self._shutdown_sentinel_pending and not caller_sends
                        and not pending_caller_sends):
                    # Sender thread exited after attempting the sentinel itself.
                    self._shutdown_sentinel_dispatched = True
                    self._shutdown_sentinel_pending = False
            if (sender_sentinel_err is not None
                    and any(not f.done()
                            for f in getattr(self, "mpi_futures", ()))):
                self._mark_engine_dead(sender_sentinel_err)

        lock = self._get_request_send_lock()
        lock_deadline = (deadline_override if deadline_override is not None else
                         deadline + _UNWIND_SLACK_S)
        acquired = self._acquire_request_send_lock_until(lock, lock_deadline)
        if not acquired:
            cause = ("engine death"
                     if self._engine_unreachable() else "shutdown timeout")
            logger.warning("Proxy direct request writer did not unwind after "
                           f"{cause}; leaving request_queue open for retry.")
            req_q = getattr(self, "request_queue", None)
            abandon = getattr(req_q, "abandon_on_del", None)
            if callable(abandon):
                abandon()
            return False
        direct_sentinel_err: Optional[BaseException] = None
        try:
            self._request_transport_closed = True
            with self._get_admission_lock():
                if self._request_queue_closed:
                    self._shutdown_sentinel_dispatched = True
                    self._shutdown_sentinel_pending = False
                    return True
                if (self._shutdown_sentinel_pending
                        and self._sentinel_peer_unreachable()):
                    self._shutdown_sentinel_pending = False
                    return True
                should_send_direct = (self._shutdown_sentinel_pending
                                      and not self._shutdown_sentinel_dispatched
                                      and getattr(self, "request_queue",
                                                  None) is not None)
            if should_send_direct:
                eff_timeout_ms = sentinel_timeout_ms
                if deadline_override is not None:
                    remaining_s = deadline_override - time.monotonic()
                    if remaining_s <= 0.0:
                        return False
                    budget_ms = min(500, max(1, int(remaining_s * 1000)))
                    eff_timeout_ms = (budget_ms if eff_timeout_ms is None else
                                      min(eff_timeout_ms, budget_ms))
                transfer = getattr(self.request_queue,
                                   "transfer_thread_ownership", None)
                if callable(transfer):
                    transfer()
                try:
                    if getattr(sender, "_bounded_offload", False) is True:
                        delivered = _send_offload_shutdown_sentinel(
                            self.request_queue, self._serve_engine_wire_mode,
                            eff_timeout_ms or 500)
                    elif eff_timeout_ms is not None:
                        try:
                            delivered = _send_shutdown_sentinel(
                                self.request_queue,
                                self._serve_engine_wire_mode,
                                should_stop=self._request_send_stopped,
                                log_warning=not self._shutdown_sentinel_warned,
                                timeout_ms=eff_timeout_ms)
                        except TypeError:
                            delivered = _send_shutdown_sentinel(
                                self.request_queue,
                                self._serve_engine_wire_mode,
                                should_stop=self._request_send_stopped,
                                log_warning=not self._shutdown_sentinel_warned)
                    else:
                        delivered = _send_shutdown_sentinel(
                            self.request_queue,
                            self._serve_engine_wire_mode,
                            should_stop=self._request_send_stopped,
                            log_warning=not self._shutdown_sentinel_warned)
                except Exception as exc:
                    with self._get_admission_lock():
                        if not getattr(self,
                                       "_shutdown_sentinel_error_recorded",
                                       False):
                            self._shutdown_sentinel_error = exc
                            self._shutdown_sentinel_error_recorded = True
                        self._shutdown_sentinel_dispatched = True
                        self._shutdown_sentinel_pending = False
                    direct_sentinel_err = exc
                    if isinstance(exc, _RequestSendTimeoutError):
                        self._handle_send_timeout(exc)
                    raise
                if delivered:
                    self._mark_shutdown_sentinel_dispatched()
                else:
                    self._shutdown_sentinel_warned = True
        finally:
            lock.release()
            if (direct_sentinel_err is not None
                    and any(not f.done()
                            for f in getattr(self, "mpi_futures", ()))):
                self._mark_engine_dead(direct_sentinel_err)
        return True

    def _is_remote_rank0_considered_dead(self) -> bool:
        """Return True when a remote MPI session's rank 0 is confirmed gone.

        Prefer local OS confirmation via ``_is_rank0_confirmed_dead()``.
        When rank 0 is locally monitorable and still alive, ``RemoteWorkerDeath``
        (which carries no rank ID) must not treat a living rank 0 as dead. When
        rank 0 is cross-host or unmonitorable, procfs cannot confirm exit, so
        ``RemoteWorkerDeath`` is the only authoritative death signal available.
        """
        if self._is_rank0_confirmed_dead():
            return True
        if bool(getattr(self, "_remote_worker_dead", False)):
            identity = getattr(self, "_rank0_process_identity", None)
            if identity is not None and is_worker_process_deferrable(identity):
                return False
            return True
        return False

    def _sentinel_peer_unreachable(self) -> bool:
        """Whether the peer is confirmed gone and cannot receive a sentinel."""
        if isinstance(getattr(self, "mpi_session", None),
                      RemoteMpiCommSessionClient):
            return self._is_remote_rank0_considered_dead()
        mpi_futures = getattr(self, "mpi_futures", None)
        if mpi_futures and all(f.done() for f in mpi_futures):
            return True
        return self._is_rank0_confirmed_dead()

    def _remote_sentinel_retry_required(self) -> bool:
        """Whether a remote MPI session still needs bounded quit delivery retries."""
        return bool(self._shutdown_sentinel_pending
                    and not self._sentinel_peer_unreachable()
                    and not getattr(self, "mpi_futures", None)
                    and isinstance(getattr(self, "mpi_session", None),
                                   RemoteMpiCommSessionClient))

    def _sentinel_retry_required(self) -> bool:
        """Whether an undelivered quit sentinel must keep request_queue open for retry."""
        if (not self._shutdown_sentinel_pending
                or self._sentinel_peer_unreachable()):
            return False
        mpi_futures = getattr(self, "mpi_futures", None)
        return bool(mpi_futures and any(not f.done() for f in mpi_futures))

    def _retry_remote_shutdown_sentinel(self) -> Optional[BaseException]:
        """Retry delivering the remote MPI quit sentinel within the bounded budget."""
        if not self._remote_sentinel_retry_required():
            return None
        active_deadline = getattr(self, "_active_shutdown_deadline", None)
        retry_deadline = (active_deadline
                          if active_deadline is not None else time.monotonic() +
                          self._REMOTE_SENTINEL_RETRY_TIMEOUT_S)
        while self._remote_sentinel_retry_required():
            self._check_remote_worker_death()
            if self._sentinel_peer_unreachable():
                return None
            remaining = retry_deadline - time.monotonic()
            if remaining <= 0:
                break
            send_err = self._try_deliver_pending_shutdown_sentinel(
                deadline=retry_deadline)
            if send_err is not None:
                return send_err
            if not self._shutdown_sentinel_pending:
                return None
            remaining = retry_deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        self._check_remote_worker_death(lock_timeout=0.5)
        if self._remote_sentinel_retry_required():
            msg = ("Remote MPI shutdown sentinel could not be delivered "
                   f"within {self._REMOTE_SENTINEL_RETRY_TIMEOUT_S}s; "
                   "remote worker may still be running")
            logger.error(msg)
            self._mark_shutdown_sentinel_dispatched()
            return TimeoutError(msg)
        return None

    def _maybe_sweep_worker_response_shm(self, *,
                                         dispatcher_still_alive: bool) -> bool:
        """Sweep worker response SHM once the dispatcher has exited and rank 0 is gone."""
        if dispatcher_still_alive:
            return True
        if (getattr(self, "_serve_engine_wire_mode", "off") == "off"
                and not getattr(self, "_worker_response_shm_token", None)):
            return True
        if getattr(self, "_num_frontends", 1) > 1:
            if (self._serve_engine_wire_mode != "off"
                    and not (sys is None or sys.is_finalizing())):
                from .zmq_wire import ensure_deferred_shm_reaper_running
                return ensure_deferred_shm_reaper_running()
            return True
        session = getattr(self, "mpi_session", None)
        if isinstance(session, RemoteMpiCommSessionClient):
            if (self._is_remote_rank0_considered_dead()
                    or getattr(self, "_result_stream_eof", False)):
                swept = self._sweep_worker_response_shm()
                if not (sys is None or sys.is_finalizing()):
                    from .zmq_wire import (ensure_deferred_shm_reaper_running,
                                           reap_deferred_pending_shm)
                    reap_deferred_pending_shm(blocking=False)
                    return swept and ensure_deferred_shm_reaper_running()
                return swept
            return self._defer_worker_response_shm_sweep()
        rank0_confirmed_dead = self._is_rank0_confirmed_dead()
        mpi_futures = getattr(self, "mpi_futures", None)
        rank0_gone = rank0_confirmed_dead or (bool(mpi_futures)
                                              and all(f.done()
                                                      for f in mpi_futures))
        session_gracefully_closed = (
            bool(getattr(self, "_mpi_session_closed", False))
            and not getattr(self, "_engine_dead", False)
            and getattr(self, "_owns_mpi_session", False)
            and session is not None)
        if rank0_gone or session_gracefully_closed:
            swept = self._sweep_worker_response_shm()
            if not (sys is None or sys.is_finalizing()):
                from .zmq_wire import (ensure_deferred_shm_reaper_running,
                                       reap_deferred_pending_shm)
                reap_deferred_pending_shm(blocking=False)
                return swept and ensure_deferred_shm_reaper_running()
            return swept
        return self._defer_worker_response_shm_sweep()

    def _close_owned_mpi_session(self, *, dispatcher_still_alive: bool) -> bool:
        """Close an owned MPI session once, leaving failures retriable."""
        if getattr(self, "_mpi_session_closed", False):
            return True
        session = getattr(self, "mpi_session", None)
        if not getattr(self, "_owns_mpi_session", False) or session is None:
            self._mpi_session_closed = True
            return True
        if getattr(self, "_engine_dead", False):
            # Anything joining a dead worker world blocks forever.
            session.abandon()
        else:
            session.shutdown()
        self._mpi_session_closed = True
        self._maybe_sweep_worker_response_shm(
            dispatcher_still_alive=dispatcher_still_alive)
        return True

    def _close_request_lane(self,
                            *,
                            deadline_override: Optional[float] = None) -> bool:
        """Close request admission and ``request_queue`` once no writer is alive."""
        if (self._request_transport_closed
                and getattr(self, "_request_sender", None) is None
                and self._shutdown_sentinel_pending):
            if self._sentinel_retry_required():
                # Worker may still be alive and transiently backpressured;
                # keep request_queue open so a subsequent shutdown() retry can
                # deliver the quit sentinel once the peer drains or exits.
                req_q = getattr(self, "request_queue", None)
                abandon = getattr(req_q, "abandon_on_del", None)
                if callable(abandon):
                    abandon()
                return False
            self._mark_shutdown_sentinel_dispatched()
        stopped = self._close_request_sender(
            deadline_override=deadline_override)
        if not stopped or self._abandon_request_queue_if_sender_alive():
            return False
        if self._sentinel_retry_required():
            # Sender exited late and direct sentinel delivery still hit HWM;
            # keep request_queue open for subsequent shutdown() retry.
            req_q = getattr(self, "request_queue", None)
            abandon = getattr(req_q, "abandon_on_del", None)
            if callable(abandon):
                abandon()
            return False
        lock = self._get_request_send_lock()
        if deadline_override is not None:
            acquired = self._acquire_request_send_lock_until(
                lock, deadline_override)
            if not acquired:
                req_q = getattr(self, "request_queue", None)
                abandon = getattr(req_q, "abandon_on_del", None)
                if callable(abandon):
                    abandon()
                return False
        else:
            lock.acquire()
        try:
            if self._request_queue_closed:
                self._mark_shutdown_sentinel_dispatched()
                return True
            req_q = getattr(self, "request_queue", None)
            if req_q is not None:
                transfer = getattr(req_q, "transfer_thread_ownership", None)
                if callable(transfer):
                    transfer()
                close_fn = getattr(req_q, "close", None)
                if callable(close_fn):
                    close_fn()
            self._request_queue_closed = True
            self._mark_shutdown_sentinel_dispatched()
        finally:
            lock.release()
        return True

    def _close_rpc_client(self) -> bool:
        """Close ``rpc_client`` if present; return whether cleanup completed."""
        client = getattr(self, "rpc_client", None)
        if client is None:
            return True
        client.close()
        if getattr(client, "_closed", True):
            self.rpc_client = None
            return True
        return False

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

    def _local_mpi_futures_snapshot(self) -> Optional[tuple[object, ...]]:
        """Return a stable snapshot of local MPI futures (including already-done ones)."""
        mpi_futures = getattr(self, "mpi_futures", None)
        if not mpi_futures:
            return None
        return tuple(mpi_futures)

    def _remote_worker_death_check(
            self) -> Optional[Callable[[], Optional[bool]]]:
        """Build a weakref-backed non-consuming remote death check for SHM reaping.

        Returns a callable returning ``True`` when the remote session observes
        worker death, ``False`` while alive, or ``None`` once the session is GC'd.
        """
        session = getattr(self, "mpi_session", None)
        if not isinstance(session, RemoteMpiCommSessionClient):
            return None
        if not callable(getattr(session, "has_worker_death", None)):
            return None
        try:
            session_ref = weakref.ref(session)
        except TypeError:
            return None
        return _RemoteSessionDeathCheck(session_ref)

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

    def _defer_worker_response_shm_sweep(self) -> bool:
        if self._serve_engine_wire_mode == "off":
            return True
        if sys is None or sys.is_finalizing():
            return True
        from .zmq_wire import (defer_remote_response_shm_sweep,
                               ensure_deferred_shm_reaper_running)
        token = getattr(self, "_worker_response_shm_token", None)
        identity = getattr(self, "_rank0_process_identity", None)
        defer_futures = self._local_mpi_futures_snapshot()
        death_check = (self._remote_worker_death_check() if getattr(
            self, "_num_frontends", 1) <= 1 else None)
        if token and (identity is not None or defer_futures is not None
                      or death_check is not None):
            if defer_remote_response_shm_sweep(
                    token,
                    identity,
                    defer_until_futures=defer_futures,
                    defer_until_death_check=death_check):
                self._worker_response_shm_token = None
        return ensure_deferred_shm_reaper_running()

    def _sweep_worker_response_shm(self) -> bool:
        token = getattr(self, "_worker_response_shm_token", None)
        if not token or self._serve_engine_wire_mode == "off":
            return True
        if sys is None or sys.is_finalizing():
            return True
        try:
            from ...contracts.engine.v1.wire_codec import sweep_shm_token
            try:
                sweep_shm_token(token, raise_on_error=True)
            except TypeError:
                sweep_shm_token(token)
        except ValueError as exc:
            logger.debug(f"Invalid worker response SHM token (clearing): {exc}")
            from .zmq_wire import clear_retained_undeferrable_response_shm_token
            clear_retained_undeferrable_response_shm_token(token)
            self._worker_response_shm_token = None
            return True
        except Exception as exc:
            logger.debug(
                f"Failed to sweep worker response SHM token (keeping for retry): {exc}"
            )
            return False
        from .zmq_wire import clear_retained_undeferrable_response_shm_token
        clear_retained_undeferrable_response_shm_token(token)
        self._worker_response_shm_token = None
        return True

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

    @property
    def shutdown_complete(self) -> bool:
        """Whether ``shutdown()`` has completed all pending teardown work."""
        return bool(self._shutdown_complete)

    def shutdown(self):
        """Shut down workers, helper threads, and IPC transports with bounded waits.

        Follows the warn-and-continue teardown contract documented on
        ``GenerationExecutor.shutdown()``: bounded waits that overrun log a
        warning, leave still-owned ZMQ sockets open with ``abandon_on_del()``,
        and continue through the remaining cleanup steps. Calling ``shutdown()``
        again retries unfinished local teardown without re-running worker/MPI
        teardown. Any recorded background error is re-raised via
        ``_handle_background_error()``.
        """
        with self._get_shutdown_lock():
            self._shutdown_locked()

    def _close_result_queue_if_ready(self,
                                     *,
                                     dispatcher_stopped: bool,
                                     only_if_deferred: bool,
                                     finish_pending: bool = True) -> bool:
        """Close ``result_queue`` once the dispatcher has exited, tracking 3 states."""
        claim_close = False
        defer_abandon = False
        with self._get_admission_lock():
            state = getattr(self, "_result_queue_close_state", "none")
            if state == "closed":
                return True
            if state == "closing":
                return False
            is_deferred = state == "pending" or (state == "none" and getattr(
                self, "_result_queue_close_deferred", False))
            if only_if_deferred and not is_deferred:
                return True
            exited = dispatcher_stopped or getattr(self, "_dispatcher_exited",
                                                   False)
            if exited:
                self._result_queue_close_state = "closing"
                self._result_queue_close_deferred = False
                claim_close = True
            else:
                self._result_queue_close_state = "pending"
                self._result_queue_close_deferred = True
                defer_abandon = not only_if_deferred

        result_q = getattr(self, "result_queue", None)
        if not claim_close:
            if defer_abandon and result_q is not None:
                abandon = getattr(result_q, "abandon_on_del", None)
                if callable(abandon):
                    abandon()
            return False

        closed_ok = False
        try:
            if getattr(self, "_offload_result_monitor", None) is not None:
                self._close_offload_result_monitor()
            if finish_pending:
                self._finish_pending_requests()
            if result_q is not None:
                result_q.close()
            closed_ok = True
        finally:
            with self._get_admission_lock():
                if closed_ok:
                    self._result_queue_close_state = "closed"
                    self._result_queue_close_deferred = False
                else:
                    self._dispatcher_exited = True
                    self._result_queue_close_state = "pending"
                    self._result_queue_close_deferred = True
        return True

    def _mark_shutdown_sentinel_dispatched(self) -> None:
        """Atomically mark the shutdown sentinel as dispatched and no longer pending."""
        with self._get_admission_lock():
            self._shutdown_sentinel_dispatched = True
            self._shutdown_sentinel_pending = False

    def _record_shutdown_sentinel_error(self, exc: BaseException) -> None:
        """Record the first deferred shutdown sentinel error once."""
        with self._get_admission_lock():
            if not getattr(self, "_shutdown_sentinel_error_recorded", False):
                self._shutdown_sentinel_error = exc
                self._shutdown_sentinel_error_recorded = True

    def _consume_shutdown_sentinel_error(self) -> Optional[BaseException]:
        """Pop and clear any deferred shutdown sentinel send error."""
        with self._get_admission_lock():
            err = getattr(self, "_shutdown_sentinel_error", None)
            if err is not None:
                self._shutdown_sentinel_error = None
            return err

    def _is_rank0_confirmed_dead(self) -> bool:
        """Return True when rank 0 is confirmed exited via local OS checks."""
        if bool(getattr(self, "_rank0_process_dead", False)):
            return True
        rank0_identity = getattr(self, "_rank0_process_identity", None)
        if rank0_identity is not None and is_worker_process_dead(
                rank0_identity):
            self._rank0_process_dead = True
            return True
        return False

    def _try_deliver_pending_shutdown_sentinel(
            self,
            *,
            timeout_ms: Optional[int] = None,
            deadline: Optional[float] = None) -> Optional[BaseException]:
        """Retry sending a pending shutdown sentinel once its sender exits."""
        if (not self._shutdown_sentinel_pending
                or self._sentinel_peer_unreachable()):
            return None
        sender = getattr(self, "_request_sender", None)
        if (self._request_sender_still_alive()
                and getattr(sender, "_closed", True)):
            return None
        try:
            self._close_request_sender(send_sentinel=True,
                                       sentinel_timeout_ms=timeout_ms,
                                       deadline_override=deadline)
        except Exception as exc:
            self._record_shutdown_sentinel_error(exc)
            return exc
        return None

    def _close_aux_ipc_queues(self) -> Optional[BaseException]:
        """Close auxiliary IPC queues idempotently, keeping failures retriable."""
        err: Optional[BaseException] = None
        for q_attr, closed_attr in (
            ("worker_init_status_queue", "_worker_init_status_queue_closed"),
            ("_resource_governor_queue", "_resource_governor_queue_closed"),
        ):
            if getattr(self, closed_attr, False):
                continue
            q = getattr(self, q_attr, None)
            if q is None:
                setattr(self, closed_attr, True)
                continue
            try:
                q.close()
                setattr(self, closed_attr, True)
            except Exception as exc:
                if err is None:
                    err = exc
        return err

    def _finalize_shutdown_tail(
        self,
        *,
        request_closed: bool,
        dispatcher_still_alive: bool,
        cleanup_err: Optional[BaseException],
        remote_sentinel_timeout_err: Optional[BaseException],
        request_lane_deadline: Optional[float] = None,
        nonconsuming_remote_death_check: Optional[bool] = None,
    ) -> tuple[bool, bool, Optional[BaseException], Optional[BaseException],
               Optional[BaseException]]:
        """Finalize remote-death checks, late request-lane teardown, wire reset, and error priority."""
        late_remote_death_err: Optional[BaseException] = None
        if nonconsuming_remote_death_check is None:
            nonconsuming_remote_death_check = bool(
                not getattr(self, "workers_started", False)
                and not self._shutdown_sentinel_pending)
        if isinstance(getattr(self, "mpi_session", None),
                      RemoteMpiCommSessionClient):
            if not getattr(self, "_remote_worker_dead", False):
                if nonconsuming_remote_death_check:
                    self._observe_remote_worker_death_nonconsuming()
                else:
                    self._check_remote_worker_death(lock_timeout=0.5)
            death_err = getattr(self, "_remote_worker_death_error", None)
            if (death_err is not None and not getattr(
                    self, "_remote_worker_death_error_reported", False)):
                late_remote_death_err = death_err
            if not request_closed and (
                    not self._remote_sentinel_retry_required() or
                (getattr(self, "_request_sender", None) is not None
                 and not self._request_sender_still_alive())):
                try:
                    request_closed = self._close_request_lane(
                        deadline_override=request_lane_deadline)
                except Exception as exc:
                    if cleanup_err is None:
                        cleanup_err = exc
        if request_closed:
            self._cleanup_multi_frontend_ipc_dir()
        if not self._sentinel_retry_required():
            self._reset_proxy_wire_state()
        else:
            self._cleanup_proxy_pending_shm()
        response_shm_swept = self._maybe_sweep_worker_response_shm(
            dispatcher_still_alive=dispatcher_still_alive)
        deferred_sentinel_err = self._consume_shutdown_sentinel_error()
        if deferred_sentinel_err is not None and cleanup_err is None:
            cleanup_err = deferred_sentinel_err
        if cleanup_err is None and late_remote_death_err is not None:
            cleanup_err = late_remote_death_err
        if (cleanup_err is None and remote_sentinel_timeout_err is not None
                and not request_closed):
            cleanup_err = remote_sentinel_timeout_err
        return (request_closed, response_shm_swept, cleanup_err,
                late_remote_death_err, deferred_sentinel_err)

    def _compute_shutdown_deadline(self, *, retry: bool = False) -> float:
        """Compute one shared absolute monotonic deadline for a shutdown() invocation."""
        if isinstance(getattr(self, "mpi_session", None),
                      RemoteMpiCommSessionClient):
            budget = self._REMOTE_SENTINEL_RETRY_TIMEOUT_S
        elif getattr(self, "mpi_futures", None):
            if self._engine_dead:
                budget = self._ENGINE_DEAD_WAIT_TIMEOUT_S
            elif retry:
                budget = self._REQUEST_SHUTDOWN_TIMEOUT_S
            else:
                budget = self._WORKER_SHUTDOWN_TIMEOUT_S
        else:
            budget = self._REQUEST_SHUTDOWN_TIMEOUT_S
        return time.monotonic() + budget

    def _observe_remote_worker_death_nonconsuming(self) -> bool:
        """Observe remote MPI worker death without consuming the shared notice.

        Queries ``session.has_worker_death()`` so an already-torn-down or
        local-cleanup-only proxy does not steal a singleton
        :class:`RemoteMpiCommSessionClient`'s one-shot ``check_worker_error()``
        delivery from a newer active sibling proxy sharing the same client.
        """
        if getattr(self, "_remote_worker_dead", False):
            return True
        session = getattr(self, "mpi_session", None)
        if not isinstance(session, RemoteMpiCommSessionClient):
            return False
        has_death = getattr(session, "has_worker_death", None)
        if not callable(has_death):
            return False
        try:
            worker_dead = bool(has_death())
        except Exception as exc:  # noqa: BLE001 - best-effort non-consuming poll
            logger.debug(
                f"Non-consuming has_worker_death poll failed (ignored): {exc!r}"
            )
            return False
        if worker_dead:
            logger.error("Late remote MPI worker death observed post-shutdown")
            self._remote_worker_dead = True
            return True
        return False

    def _reclaim_retained_remote_shm_if_dead(self) -> bool:
        """Reclaim retained undeferrable remote response SHM once a late worker death arrives.

        When rank 0 is unmonitorable (e.g., ``pid_namespace=None`` or cross-host), a
        healthy shutdown delivers the quit sentinel and marks ``_shutdown_complete=True``
        while retaining any response SHM token rather than sweeping it prematurely.
        Subsequent ``shutdown()`` calls (explicit, ``__del__``, or ``atexit``) run this
        hook so that if a late ``RemoteWorkerDeath`` arrives, retained response SHM is
        reclaimed without re-running completed teardown or raising on an idempotent call.
        """
        if (getattr(self, "_serve_engine_wire_mode", "off") == "off"
                and not getattr(self, "_worker_response_shm_token", None)):
            return False
        session = getattr(self, "mpi_session", None)
        if not isinstance(session, RemoteMpiCommSessionClient):
            return False
        if sys is None or sys.is_finalizing():
            return False
        can_sweep_token = getattr(self, "_num_frontends", 1) <= 1
        token = (getattr(self, "_worker_response_shm_token", None)
                 if can_sweep_token else None)
        if not token:
            return False
        if (not self._is_remote_rank0_considered_dead()
                and getattr(session, "_worker_death", None) is None):
            from .zmq_wire import has_response_shm_token_files
            if not has_response_shm_token_files(token):
                return False
        if not self._is_remote_rank0_considered_dead():
            self._observe_remote_worker_death_nonconsuming()
        if not self._is_remote_rank0_considered_dead():
            from .zmq_wire import \
                retain_undeferrable_response_shm_token_if_present
            retain_undeferrable_response_shm_token_if_present(
                token, self._remote_worker_death_check())
            return False
        self._sweep_worker_response_shm()
        return True

    def _shutdown_locked(self):
        workers_started = bool(getattr(self, "workers_started", False))
        if not workers_started and self._shutdown_complete:
            self._reclaim_retained_remote_shm_if_dead()
            return
        request_lane_deadline = self._compute_shutdown_deadline(
            retry=not workers_started)
        prev_deadline = getattr(self, "_active_shutdown_deadline", None)
        self._active_shutdown_deadline = request_lane_deadline
        try:
            self._shutdown_locked_with_deadline(
                workers_started=workers_started,
                request_lane_deadline=request_lane_deadline,
            )
        finally:
            self._active_shutdown_deadline = prev_deadline

    def _shutdown_locked_with_deadline(self, *, workers_started: bool,
                                       request_lane_deadline: float):
        if not workers_started:
            with self._get_admission_lock():
                self.doing_shutdown = True
            nonconsuming_remote_death_check = (
                not self._shutdown_sentinel_pending)
            initial_sentinel_err: Optional[BaseException] = (
                self._consume_shutdown_sentinel_error())
            cleanup_err: Optional[BaseException] = initial_sentinel_err
            remote_sentinel_timeout_err: Optional[BaseException] = None
            if (self._shutdown_sentinel_pending
                    and not self._sentinel_peer_unreachable()):
                pending_err = self._try_deliver_pending_shutdown_sentinel(
                    deadline=request_lane_deadline)
                if pending_err is not None and cleanup_err is None:
                    cleanup_err = pending_err
            frontend_closed = False
            try:
                self._close_frontend_services()
                frontend_closed = True
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            request_closed = False
            try:
                request_closed = self._close_request_lane(
                    deadline_override=request_lane_deadline)
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            profile_closed = False
            try:
                profile_closed = self._close_profile_control()
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            rpc_closed = False
            try:
                rpc_closed = self._close_rpc_client()
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            result_closed = False
            try:
                result_closed = self._close_result_queue_if_ready(
                    dispatcher_stopped=False, only_if_deferred=True)
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            aux_err = self._close_aux_ipc_queues()
            if aux_err is not None and cleanup_err is None:
                cleanup_err = aux_err
            session_closed = False
            try:
                session_closed = self._close_owned_mpi_session(
                    dispatcher_still_alive=not result_closed)
            except Exception as exc:
                if cleanup_err is None:
                    cleanup_err = exc
            (
                request_closed, response_shm_swept, cleanup_err,
                late_remote_death_err, deferred_sentinel_err
            ) = self._finalize_shutdown_tail(
                request_closed=request_closed,
                dispatcher_still_alive=not result_closed,
                cleanup_err=cleanup_err,
                remote_sentinel_timeout_err=remote_sentinel_timeout_err,
                request_lane_deadline=request_lane_deadline,
                nonconsuming_remote_death_check=nonconsuming_remote_death_check,
            )
            if (frontend_closed and request_closed and profile_closed
                    and rpc_closed and result_closed and aux_err is None
                    and session_closed and response_shm_swept
                    and not self._shutdown_sentinel_pending):
                self._shutdown_complete = True
            if cleanup_err is not None:
                if cleanup_err is late_remote_death_err:
                    self._remote_worker_death_error_reported = True
                if (cleanup_err is initial_sentinel_err
                        or cleanup_err is deferred_sentinel_err
                        or cleanup_err is late_remote_death_err):
                    self._record_reported_shutdown_error(cleanup_err)
            bg_err = self._drain_background_error_for_shutdown()
            if cleanup_err is None and bg_err is not None:
                self._record_reported_shutdown_error(bg_err)
            if self._shutdown_complete:
                reported = getattr(self, "_reported_shutdown_errors", None)
                if reported is not None:
                    reported.clear()
            if cleanup_err is not None:
                raise cleanup_err
            if bg_err is not None:
                if bg_err is getattr(self, "_remote_worker_death_error", None):
                    self._remote_worker_death_error_reported = True
                raise bg_err
            return

        if not self.doing_shutdown:
            self._arm_request_shutdown_deadline()
        with self._get_admission_lock():
            needs_pre_shutdown = not self.doing_shutdown
        if needs_pre_shutdown:
            self.pre_shutdown()

        # If pre_shutdown() timed out waiting for the sender thread, paused
        # before sending quit, or hit a transient queue-full failure, retry
        # sentinel delivery before waiting on workers (including remote MPI
        # sessions where mpi_futures is empty).
        remote_sentinel_err: Optional[BaseException] = None
        dead_deadline: Optional[float] = None
        worker_deadline: float = request_lane_deadline
        dead_deadline_applied = False

        def _apply_dead_deadline() -> None:
            nonlocal dead_deadline, worker_deadline, request_lane_deadline, dead_deadline_applied
            if self._engine_dead and not dead_deadline_applied:
                tightened = min(
                    worker_deadline,
                    time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
                dead_deadline = tightened
                worker_deadline = tightened
                request_lane_deadline = min(request_lane_deadline, tightened)
                self._active_shutdown_deadline = request_lane_deadline
                if self._request_shutdown_deadline is not None:
                    self._request_shutdown_deadline = min(
                        self._request_shutdown_deadline, request_lane_deadline)
                dead_deadline_applied = True

        def _sentinel_retry_deadline(cap: float) -> float:
            if not dead_deadline_applied:
                return min(cap, time.monotonic() + 0.05)
            return cap

        if self.mpi_futures:
            _apply_dead_deadline()
            if any(not f.done() for f in self.mpi_futures):
                self._try_deliver_pending_shutdown_sentinel(
                    deadline=_sentinel_retry_deadline(worker_deadline))
                _apply_dead_deadline()
        elif self._remote_sentinel_retry_required():
            remote_sentinel_err = self._retry_remote_shutdown_sentinel()
        elif (self._shutdown_sentinel_pending
              and not self._sentinel_peer_unreachable()):
            _apply_dead_deadline()
            self._try_deliver_pending_shutdown_sentinel(
                deadline=request_lane_deadline)
            _apply_dead_deadline()

        logger_debug('Proxy.shutdown...\n', "yellow")

        # An abruptly-killed worker world (MPI_Abort, SIGKILL, OOM) never
        # completes its mpi4py futures: give them one short collective grace
        # instead of blocking on each, and skip the ones still pending.
        # When _engine_dead came from a proxy-side background error while
        # rank 0 is still alive, keep retrying any pending quit sentinel in
        # short slices within the same 5s grace window.
        if self._engine_dead:
            _apply_dead_deadline()
            if dead_deadline is None:
                dead_deadline = min(
                    request_lane_deadline,
                    time.monotonic() + self._ENGINE_DEAD_WAIT_TIMEOUT_S)
            pending = {f for f in self.mpi_futures if not f.done()}
            while pending:
                remaining = dead_deadline - time.monotonic()
                if remaining <= 0:
                    break
                retry_sentinel = (self._shutdown_sentinel_pending
                                  and not self._sentinel_peer_unreachable())
                if retry_sentinel:
                    self._try_deliver_pending_shutdown_sentinel(
                        deadline=dead_deadline)
                    remaining = dead_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    retry_sentinel = (self._shutdown_sentinel_pending
                                      and not self._sentinel_peer_unreachable())
                wait_slice = (min(0.05, remaining)
                              if retry_sentinel else remaining)
                _, pending = concurrent.futures.wait(pending,
                                                     timeout=wait_slice)
                remaining = dead_deadline - time.monotonic()
                if (remaining > 0 and pending
                        and self._shutdown_sentinel_pending
                        and not self._sentinel_peer_unreachable()):
                    self._try_deliver_pending_shutdown_sentinel(
                        deadline=dead_deadline)
        else:
            # A worker that dies *after* delivering its results (e.g. a segfault
            # in its own teardown) queues no error, so _engine_dead is still
            # False. Bound the wait with one deadline shared by all futures so
            # that cannot wedge shutdown; pre_shutdown has already asked the
            # workers to quit. While a shutdown sentinel is still pending behind
            # a winding-down sender thread, poll in short slices so the sentinel
            # is delivered as soon as the sender exits.
            pending = {f for f in self.mpi_futures if not f.done()}
            while pending:
                _apply_dead_deadline()
                remaining = worker_deadline - time.monotonic()
                if remaining <= 0:
                    break
                if self._shutdown_sentinel_pending:
                    self._try_deliver_pending_shutdown_sentinel(
                        deadline=_sentinel_retry_deadline(worker_deadline))
                    _apply_dead_deadline()
                    remaining = worker_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                wait_slice = (min(0.05, remaining) if
                              (self._shutdown_sentinel_pending
                               or not dead_deadline_applied) else remaining)
                _, pending = concurrent.futures.wait(pending,
                                                     timeout=wait_slice)
                _apply_dead_deadline()
                remaining = worker_deadline - time.monotonic()
                if remaining > 0 and pending and self._shutdown_sentinel_pending:
                    self._try_deliver_pending_shutdown_sentinel(
                        deadline=_sentinel_retry_deadline(worker_deadline))
                    _apply_dead_deadline()
            pending = {f for f in pending if not f.done()}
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
                _apply_dead_deadline()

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
                and self._error_monitor_thread.is_alive()):
            _join_thread_bounded(self._error_monitor_thread, 5.0,
                                 "Proxy error monitor thread")

        dispatcher_stopped = self._stop_dispatch_thread(
            drain=not self._engine_dead)

        # Cancel and bound-join profile control before closing its ack socket.
        initial_sentinel_err = self._consume_shutdown_sentinel_error()
        cleanup_err = initial_sentinel_err
        remote_sentinel_timeout_err: Optional[BaseException] = None
        if remote_sentinel_err is not None:
            if isinstance(remote_sentinel_err, TimeoutError):
                remote_sentinel_timeout_err = remote_sentinel_err
            elif cleanup_err is None:
                cleanup_err = remote_sentinel_err
        profile_closed = False
        try:
            profile_closed = self._close_profile_control()
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc

        # step3: finish all remaining work
        frontend_closed = False
        try:
            self._close_frontend_services()
            if getattr(self, "_offload_cfg", None) is not None:
                self._stop_offload_readiness_monitor()
            frontend_closed = True
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc

        # close the RPC client
        rpc_closed = False
        try:
            rpc_closed = self._close_rpc_client()
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc

        # close all the sockets
        _apply_dead_deadline()
        lane_budget = (self._ENGINE_DEAD_WAIT_TIMEOUT_S if self._engine_dead
                       else self._REQUEST_SHUTDOWN_TIMEOUT_S)
        request_lane_deadline = min(request_lane_deadline,
                                    time.monotonic() + lane_budget)
        self._active_shutdown_deadline = request_lane_deadline
        if self._request_shutdown_deadline is not None:
            self._request_shutdown_deadline = min(
                self._request_shutdown_deadline, request_lane_deadline)
        request_closed = False
        try:
            request_closed = self._close_request_lane(
                deadline_override=request_lane_deadline)
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc
        result_closed = False
        try:
            result_closed = self._close_result_queue_if_ready(
                dispatcher_stopped=dispatcher_stopped, only_if_deferred=False)
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc
        dispatcher_still_alive = not result_closed
        aux_err = self._close_aux_ipc_queues()
        if aux_err is not None and cleanup_err is None:
            cleanup_err = aux_err

        self.workers_started = False
        session_closed = False
        try:
            session_closed = self._close_owned_mpi_session(
                dispatcher_still_alive=dispatcher_still_alive)
        except Exception as exc:
            if cleanup_err is None:
                cleanup_err = exc
        (request_closed, response_shm_swept, cleanup_err, late_remote_death_err,
         deferred_sentinel_err) = self._finalize_shutdown_tail(
             request_closed=request_closed,
             dispatcher_still_alive=dispatcher_still_alive,
             cleanup_err=cleanup_err,
             remote_sentinel_timeout_err=remote_sentinel_timeout_err,
             request_lane_deadline=request_lane_deadline,
             nonconsuming_remote_death_check=False,
         )
        if (frontend_closed and request_closed and profile_closed and rpc_closed
                and result_closed and aux_err is None and session_closed
                and response_shm_swept and not self._shutdown_sentinel_pending):
            self._shutdown_complete = True

        # Drain any queued background error without recursing into shutdown()
        # (which could re-run incomplete resource closes when
        # _shutdown_complete is False) and without masking an earlier
        # cleanup_err.
        try:
            if cleanup_err is not None:
                if cleanup_err is late_remote_death_err:
                    self._remote_worker_death_error_reported = True
                if (cleanup_err is initial_sentinel_err
                        or cleanup_err is deferred_sentinel_err
                        or cleanup_err is late_remote_death_err):
                    self._record_reported_shutdown_error(cleanup_err)
            bg_err = self._drain_background_error_for_shutdown()
            if cleanup_err is None and bg_err is not None:
                self._record_reported_shutdown_error(bg_err)
            if self._shutdown_complete:
                reported = getattr(self, "_reported_shutdown_errors", None)
                if reported is not None:
                    reported.clear()
            if cleanup_err is not None:
                raise cleanup_err
            if bg_err is not None:
                if bg_err is getattr(self, "_remote_worker_death_error", None):
                    self._remote_worker_death_error_reported = True
                raise bg_err
        finally:
            if enable_llm_debug():
                print_alive_threads()

    def _was_reported_shutdown_error(self, err: BaseException) -> bool:
        reported = getattr(self, "_reported_shutdown_errors", None)
        return bool(reported and any(existing is err for existing in reported))

    def _record_reported_shutdown_error(self, err: BaseException) -> None:
        reported = getattr(self, "_reported_shutdown_errors", None)
        if reported is None:
            reported = []
            self._reported_shutdown_errors = reported
        if not any(existing is err for existing in reported):
            reported.append(err)

    def _drain_background_error_for_shutdown(self) -> Optional[BaseException]:
        """Drain one unreported queued background error during shutdown without recursing."""
        error_queue = getattr(self, "_error_queue", None)
        empty_fn = getattr(error_queue, "empty", None)
        get_nowait_fn = getattr(error_queue, "get_nowait", None)
        if not callable(empty_fn) or not callable(get_nowait_fn):
            return None
        reported = getattr(self, "_reported_shutdown_errors", None)
        while not empty_fn():
            try:
                err = get_nowait_fn()
            except Empty:
                return None
            task_done_fn = getattr(error_queue, "task_done", None)
            if callable(task_done_fn):
                task_done_fn()
            if isinstance(err, str):
                err = RequestError(err)
            elif not isinstance(err, BaseException):
                err = RuntimeError(repr(err))
            if not isinstance(err, RequestError):
                if hasattr(self, "_fatal_error"):
                    self._set_fatal_error(err)
                else:
                    self._fatal_error = err
                    logger.error(f"Fatal engine error recorded: {repr(err)}")
            if reported is not None:
                matched_idx = next(
                    (i
                     for i, existing in enumerate(reported) if existing is err),
                    None,
                )
                if matched_idx is not None:
                    reported.pop(matched_idx)
                    continue
            return err
        return None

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
        if (getattr(self, "_offload_cfg", None) is not None
                or getattr(self, "_is_remote_offload_frontend", False)):
            check_ready = getattr(self, "check_offload_generation_ready", None)
            if callable(check_ready) and not check_ready():
                _release_unsubmitted_request_exports(request)
                raise OffloadNotReadyError(
                    "Offloaded generation requires a ready GEN request channel "
                    "and connected PostprocWorkers")
        if (getattr(self, "_is_remote_offload_frontend", False)
                and _request_has_local_multimodal_handles(request)):
            _release_unsubmitted_request_exports(request)
            raise ValueError(
                "Offloaded generation frontend cannot forward node-local "
                "multimodal shared-memory/IPC tensor handles to remote GEN")

        self._start_dispatch_threads()

        request.set_id(self._get_next_client_id())
        logprob_params = self._get_logprob_params(request)
        wire_requests = [request]
        thinking = None
        sp = getattr(request, "sampling_params", None)
        if (getattr(self, "_serve_engine_wire_mode", "off") == "strict"
                and sp is not None and sp.logits_processor is not None):
            processor, remaining_processors = split_thinking_budget_processor(
                sp.logits_processor)
            if processor is not None:
                wire_request = copy(request)
                wire_sp = wire_request.sampling_params = copy(sp)
                wire_sp.logits_processor = remaining_processors or None
                wire_requests = [wire_request]
                budget_limit = processor.thinking_token_budget
                if (isinstance(budget_limit, int)
                        and not isinstance(budget_limit, bool)
                        and budget_limit >= 0):
                    from .zmq_wire import ProxyThinkingBudget
                    ProxyThinkingBudget.validate_request(request)
                    effective_max_tokens = sp.max_tokens
                    if effective_max_tokens is not None:
                        effective_max_tokens -= len(
                            sp._decoder_output_token_prefix)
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
                    wire_request.streaming = True
                    candidates = wire_sp.best_of or 1
                    if candidates > wire_sp.n and wire_sp.logprobs is None:
                        wire_sp.logprobs = 0
                        wire_sp.logprobs_simple_format = True
                    wire_sp.n = wire_sp.best_of = 1
                    for index in range(1, candidates):
                        child = copy(wire_request)
                        child.id = None
                        child.set_id(self._get_next_client_id())
                        child.sampling_params = copy(wire_sp)
                        # Each seeded candidate must get a distinct RNG stream.
                        if wire_sp.seed is not None:
                            child.sampling_params.seed = (wire_sp.seed +
                                                          index) % (1 << 64)
                        child.sampling_params.return_context_logits = False
                        wire_requests.append(child)
                    thinking = {
                        candidate.id:
                        ProxyThinkingBudget(candidate, processor,
                                            effective_max_tokens, index)
                        for index, candidate in enumerate(wire_requests)
                    }

        prev_wire_generated_only = getattr(request, "_wire_generated_only",
                                           False)
        if wire_requests[0] is not request:
            request._wire_generated_only = True

        # Requests that read their full prompt keep it (see prompt_tail.py).
        prompt_tail = getattr(self, "_prompt_tail", None)
        if prompt_tail is not None and (tail := prompt_tail(request)):
            for candidate in wire_requests:
                candidate._prompt_tail_tokens = tail

        # Pre-sign direct metadata and reserve bounded writer slots BEFORE
        # admitting the request into self._results.
        coord = getattr(self, "_direct_meta_coordinator", None)
        uses_coord = bool(getattr(self, "_uses_direct_meta_coordinator", False))
        sender = getattr(self, "_request_sender", None)
        pre_signed_reg: Optional[bytes] = None
        pre_built_frame: Optional[bytes] = None
        pre_built_sender_payload: Optional[Union[bytes,
                                                 _PrebuiltOffloadFrame]] = None
        coord_reserved = False
        sender_reserved = False
        reserved_consumed = False

        def _mark_reserved_consumed() -> None:
            nonlocal reserved_consumed
            reserved_consumed = True

        result = None
        submitted = False
        admitted = False
        send_rejected = False
        shutdown_rejected = False
        frontend_postproc = getattr(self, "_frontend_postproc_pool", None)
        try:
            if uses_coord:
                if coord is None:
                    raise EngineDeadError(
                        RuntimeError("Direct postproc coordinator is closed"))
                wire_req = wire_requests[0]
                reg_msg = build_direct_reg_fp_msg(wire_req)
                req_to_send = self._adapt_legacy_whisper_request(wire_req)
                if req_to_send.postproc_params is not None:
                    req_to_send = copy(req_to_send)
                    req_to_send.postproc_params = None
                pre_signed_reg = coord.sign_registration(reg_msg)
                pre_built_frame = self.request_queue._prepare_data(req_to_send)
                if not coord.try_reserve_slot(request.id):
                    if coord.is_closing_or_failed:
                        raise EngineDeadError(coord.fatal_error or RuntimeError(
                            "Direct postproc coordinator is shutting down"))
                    if coord.is_lane_degraded(request.id):
                        raise OffloadNotReadyError(
                            "Direct postproc registration lane is degraded")
                    raise RequestQueueFullError(
                        "Direct postproc registration grant lane is saturated")
                coord_reserved = True
            elif (sender is not None
                  and getattr(sender, "_bounded_offload", False)):
                if (thinking is None and len(wire_requests) == 1
                        and self._serve_engine_wire_mode == "off"):
                    req_to_send = self._adapt_legacy_whisper_request(
                        wire_requests[0])
                    if not getattr(sender, "_batch_requests", True):
                        pre_built_sender_payload = _PrebuiltOffloadFrame(
                            self.request_queue._prepare_data(req_to_send))
                    else:
                        pre_built_sender_payload = pickle.dumps(
                            req_to_send, protocol=pickle.HIGHEST_PROTOCOL)
                if not sender.try_reserve_submission():
                    if (getattr(sender, "_closed", False)
                            or getattr(sender, "_submissions_closed", False)
                            or self._engine_dead
                            or self._fatal_error is not None
                            or getattr(self, "doing_shutdown", False)):
                        raise EngineDeadError(self._fatal_error or RuntimeError(
                            "Proxy request sender is shutting down"))
                    if sender.gen_disconnected:
                        raise OffloadNotReadyError(
                            "Remote GEN request channel disconnected")
                    raise RequestQueueFullError(
                        "Offloaded generation request queue is saturated")
                sender_reserved = True

            result = GenerationResult(
                request,
                background_error_handler=self._handle_background_error,
                executor=self,
                disaggregated_params=request.disaggregated_params,
                logprob_params=logprob_params)
            if frontend_postproc is not None or thinking is not None:
                result._postproc_terminal_published = threading.Event()
            lock = getattr(self, "_thinking_lock", None)
            with self._get_admission_lock():
                if self._engine_dead or self._fatal_error is not None:
                    raise EngineDeadError(self._fatal_error)
                if (sender_reserved and sender is not None
                        and sender.gen_disconnected):
                    raise OffloadNotReadyError(
                        "Remote GEN request channel disconnected")
                if lock is not None:
                    with lock:
                        if getattr(self, "doing_shutdown", False):
                            raise EngineDeadError(
                                RuntimeError("Frontend is shutting down"))
                        for candidate in wire_requests:
                            self._results[candidate.id] = result
                        if thinking is not None:
                            self._thinking_requests[request.id] = thinking
                else:
                    if getattr(self, "doing_shutdown", False):
                        raise EngineDeadError(
                            RuntimeError("Frontend is shutting down"))
                    for candidate in wire_requests:
                        self._results[candidate.id] = result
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

            finalize_unavailable = None
            with self._get_admission_lock():
                if getattr(self, "_shutdown_aborts_started", False):
                    raise EngineDeadError(
                        RuntimeError("Frontend is shutting down"))
            with nvtx_range_debug("request_queue.put"):
                for candidate in wire_requests:
                    if thinking is None:
                        if coord_reserved or sender_reserved:
                            send_ok = self._send_request(
                                candidate,
                                reserved_submission=True,
                                pre_signed_reg=pre_signed_reg,
                                pre_built_frame=pre_built_frame,
                                pre_built_sender_payload=
                                pre_built_sender_payload,
                                on_reserve_consumed=_mark_reserved_consumed,
                            ) is not False
                        else:
                            send_ok = self._send_request(candidate) is not False
                        if not send_ok:
                            send_rejected = True
                            break
                    else:
                        with self._thinking_lock:
                            budget = thinking.get(candidate.id)
                            if (frontend_postproc is not None
                                    and frontend_postproc.is_finished(result)):
                                # Postprocessing already finalized this request
                                # (for example, a hook terminated before
                                # shutdown began); cancel any still-running
                                # siblings and preserve the result.
                                self._abort_thinking_candidates(thinking)
                                submitted = True
                                break
                            if (budget is None or self._results.get(
                                    candidate.id) is not result):
                                # Dispatch or postprocessing already retired
                                # the remaining candidates.
                                self._abort_thinking_candidates(thinking)
                                submitted = True
                                break
                            if (self.doing_shutdown
                                    or getattr(self, "_engine_dead", False)):
                                self._abort_thinking_candidates(thinking)
                                shutdown_rejected = bool(self.doing_shutdown)
                                send_rejected = not shutdown_rejected
                                break
                            if frontend_postproc is not None:
                                available, finalize_unavailable = (
                                    frontend_postproc.claim_unavailable(
                                        result,
                                        self._retire_postprocessed_result))
                                if not available:
                                    # Postprocessing became unavailable
                                    # (hook termination, shutdown, or shard
                                    # exit); cancel any still-running siblings
                                    # and finalize outside the lock.
                                    self._abort_thinking_candidates(thinking)
                                    submitted = True
                                    break
                            if budget.aborted:
                                raise EngineDeadError(
                                    RuntimeError(
                                        "Thinking-budget submission was aborted"
                                    ))
                            if self._send_request(candidate) is False:
                                send_rejected = True
                                break
                            budget.submitted = True
                            if getattr(self, "_engine_dead", False):
                                record_deferred = getattr(
                                    self, "_record_deferred_abort_id", None)
                                if record_deferred is not None:
                                    record_deferred(candidate.id)
                            if frontend_postproc is not None:
                                available, finalize_unavailable = (
                                    frontend_postproc.claim_unavailable(
                                        result,
                                        self._retire_postprocessed_result))
                                if not available:
                                    self._abort_thinking_candidates(thinking)
                                    submitted = True
                                    break
                else:
                    submitted = True
            if finalize_unavailable is not None:
                finalize_unavailable()
        except RequestSendCancelled:
            send_rejected = True
        finally:
            if not reserved_consumed:
                if coord_reserved and coord is not None:
                    coord.release_slot(request.id)
                if sender_reserved and sender is not None:
                    sender.release_reservation()
            already_finished = False
            try:
                # A failed send can leave an earlier candidate or continuation active.
                if not submitted:
                    if thinking is not None:
                        with self._thinking_lock:
                            self._abort_thinking_candidates(thinking)
                    if result is not None:
                        if frontend_postproc is not None:
                            already_finished = not frontend_postproc.discard(
                                result, self._retire_postprocessed_result)
                        else:
                            self._retire_postprocessed_result(
                                request.id, result)
                            _signal_terminal_published(result)
                    if already_finished and (send_rejected
                                             or shutdown_rejected):
                        # Postprocessing already delivered a terminal result while
                        # this send failed or shutdown started; preserve it instead
                        # of raising.
                        submitted = True
                    else:
                        if hasattr(request, "_wire_generated_only"):
                            request._wire_generated_only = (
                                prev_wire_generated_only)
                        _release_unsubmitted_request_exports(request)
            finally:
                if admitted:
                    late_abort = False
                    get_cond = getattr(self, "_get_admission_cond", None)
                    cond = (get_cond() if get_cond is not None else
                            GenerationExecutorProxy._get_admission_cond(self))
                    with cond:
                        if (submitted and not already_finished and getattr(
                                self, "_shutdown_aborts_started", False)):
                            late_abort = True
                    if late_abort:
                        try:
                            if thinking is not None:
                                thinking_lock = getattr(self, "_thinking_lock",
                                                        None)
                                with (thinking_lock if thinking_lock is not None
                                      else contextlib.nullcontext()):
                                    if (self._thinking_requests.get(request.id)
                                            is thinking):
                                        self._abort_thinking_candidates(
                                            thinking, mark_on_reject=False)
                            else:
                                self.abort_request(request.id)
                        except Exception:  # noqa: BLE001 - best-effort late cancel
                            pass
                    with cond:
                        self._inflight_submits = max(
                            0,
                            getattr(self, "_inflight_submits", 1) - 1)
                        if self._inflight_submits == 0:
                            cond.notify_all()

        if not submitted and shutdown_rejected:
            raise EngineDeadError(RuntimeError("Frontend is shutting down"))

        self._handle_background_error()

        if not submitted:
            if self._engine_dead or self._fatal_error is not None:
                raise EngineDeadError(
                    self._fatal_error or
                    "Proxy request sender rejected submission during shutdown")
            if uses_coord:
                if (self.doing_shutdown or coord is None
                        or coord.is_closing_or_failed):
                    raise EngineDeadError(
                        RuntimeError("Direct postproc coordinator is closing"))
                # The ingress can reset after reservation, even if the lane
                # has reconnected by the time this submission is rejected.
                raise OffloadNotReadyError(
                    "Direct postproc reservation is no longer valid")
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

    def _get_runtime_metadata(self,
                              kind: int,
                              legacy_method: str,
                              *,
                              timeout: float | None = None) -> dict | None:
        from google.protobuf.message import DecodeError

        from ...contracts.engine.v1.bindings import common_pb2, control_pb2
        from ...executor.zmq_wire import control as _zmq_control
        from ...executor.zmq_wire.transport import FrameFormatError

        client = self._proto_control_client
        if client is not None:
            try:
                response = client.call(
                    _zmq_control.ControlMethod.GET_RUNTIME_METADATA,
                    control_pb2.GetRuntimeMetadataRequest(kind=kind),
                    timeout=timeout)
                assert isinstance(response,
                                  control_pb2.GetRuntimeMetadataResponse)
                if not response.HasField("json"):
                    return None
                return _zmq_control.decode_runtime_metadata(response.json)
            except _zmq_control.ZmqControlError as exc:
                # Old workers do not implement this method. Auto mode can
                # still speak to them on the legacy control lane.
                if exc.error.code != common_pb2.ERROR_CODE_UNSUPPORTED:
                    logger.debug(
                        f"Error fetching runtime metadata via control RPC: {exc}"
                    )
                    return None
            except (OSError, TimeoutError, zmq.ZMQError) as exc:
                logger.debug(
                    f"Error fetching runtime metadata via control RPC: {exc}")
                if self._serve_engine_wire_mode != "auto":
                    return None
            except (DecodeError, ValueError, FrameFormatError,
                    RequestError) as exc:
                logger.debug(
                    f"Error fetching runtime metadata via control RPC: {exc}")
                return None
            except RuntimeError as exc:
                if str(exc) != "Control client is closed":
                    raise
                logger.debug(
                    f"Error fetching runtime metadata via control RPC: {exc}")
                return None

        if self._serve_engine_wire_mode == "strict":
            return None
        rpc_client = self.rpc_client
        if rpc_client is None:
            return None
        try:
            row = getattr(rpc_client, legacy_method)().remote(timeout=timeout)
            if isinstance(row, str):
                row = json.loads(row)
            return row if isinstance(row, dict) else None
        except (RPCError, ValueError) as exc:
            logger.debug(f"Error fetching {legacy_method} via RPC: {exc}")
            return None

    def get_openengine_discovery(self) -> dict:
        """Get startup OpenEngine discovery through its dedicated worker RPC."""
        from ...contracts.engine.v1.bindings import control_pb2

        return self._get_runtime_metadata(
            control_pb2.RUNTIME_METADATA_KIND_OPENENGINE_DISCOVERY,
            "fetch_openengine_discovery_async",
            timeout=1.0) or {}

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
        from ...contracts.engine.v1.bindings import control_pb2

        return self._get_runtime_metadata(
            control_pb2.RUNTIME_METADATA_KIND_DISAGGREGATED_PARAMS,
            "get_disaggregated_params",
        ) or {}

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
        from ...contracts.engine.v1.bindings import control_pb2

        return self._get_runtime_metadata(
            control_pb2.RUNTIME_METADATA_KIND_STARTUP_METRICS,
            "get_startup_metrics",
        )

    def get_engine_config(self) -> dict:
        """Get rank-0 resolved engine config metadata via RPC."""
        from ...contracts.engine.v1.bindings import control_pb2

        return self._get_runtime_metadata(
            control_pb2.RUNTIME_METADATA_KIND_ENGINE_CONFIG,
            "get_engine_config",
        ) or {}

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
        if self._is_finalizing():
            return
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


def _offload_readiness_required(proxy: object) -> tuple[bool, Optional[str]]:
    """Return ``(required, session_nonce)`` for offload feed-in readiness."""
    offload_cfg = getattr(proxy, "_offload_cfg", None)
    is_remote_fe = bool(getattr(proxy, "_is_remote_offload_frontend", False))
    if offload_cfg is None and not is_remote_fe:
        return False, None
    if offload_cfg is not None:
        att = getattr(proxy, "_offload_attach", None) or {}
        if not att.get("ppw_feedin_addrs"):
            return False, None
        return True, offload_cfg.session_nonce
    if getattr(proxy, "_offload_expected_ppw", 1) == 0:
        return False, None
    return True, getattr(proxy, "_offload_session_nonce", None)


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
        self._init_lifecycle()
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
        self._result_stream_eof: bool = False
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
        self._deferred_abort_ids: set[int] = set()
        self.model_world_size = attach_info.get("model_world_size", 1)
        self._worker_process_monitor = WorkerProcessMonitor()

        self._num_frontends = num_lanes
        # The launcher's validated prompt-tail setting.
        if prompt_tail:
            self._prompt_tail = PromptTailPolicy(prompt_tail)
            logger.info(f"prompt tail trimming on, tail={prompt_tail} "
                        f"(frontend {frontend_id})")
        self._thinking_requests: dict[int, dict[int, ProxyThinkingBudget]] = {}
        self._thinking_lock = threading.Lock()
        self.garbage_collection_gen0_threshold = None
        # Must be None: OpenAIServer reads the resource_governor_queue
        # property at init; the governor lives with the launcher only.
        self._resource_governor_queue = None

        hmac_key = bytes.fromhex(attach_info["hmac_key"])
        # A supervised or classic attachment can also use a TCP endpoint.
        self._is_remote_offload_frontend = (not supervised and
                                            attach_info.get("offnode") is True)
        if self._is_remote_offload_frontend:
            self._offload_block_reuse = attach_info.get(
                "kv_cache_enable_block_reuse")
        self._offload_ready_lock = threading.Lock()
        self._offload_ready_cached = False
        self._offload_ready_checked_at = 0.0
        self._offload_ready_ttl_s = 0.25
        self._offload_ready_stop = threading.Event()
        self._offload_ready_wake = threading.Event()
        self._offload_ready_thread = None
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
        if has_direct_meta and self._serve_engine_wire_mode != "off":
            raise ValueError("Offloaded direct postproc metadata lanes require "
                             "TLLM_ENGINE_PROTO_MODE=off")
        if has_direct_meta and _proxy_batch_requests_enabled():
            raise ValueError(
                "Offloaded direct postproc metadata lanes are incompatible "
                "with TRTLLM_PROXY_BATCH_REQUESTS=1; unset "
                "TRTLLM_PROXY_BATCH_REQUESTS or set it to 0.")
        try:
            req_opts: Optional[dict[int, int]] = None
            request_hmac = hmac_key
            if self._is_remote_offload_frontend:
                request_hmac = bytes.fromhex(
                    attach_info.get("request_hmac_key", ""))
                if not request_hmac or request_hmac == hmac_key:
                    raise ValueError(
                        "Offload requires a separate request_hmac_key")
                req_opts = {
                    zmq.SNDHWM: OFFLOAD_REMOTE_ZMQ_HWM,
                    **offload_tcp_keepalive_socket_options(),
                }
            if has_direct_meta or (self._is_remote_offload_frontend
                                   and not supervised):
                req_opts = {**(req_opts or {}), zmq.IMMEDIATE: 1}
            if sndhwm is not None:
                req_opts = {**(req_opts or {}), zmq.SNDHWM: sndhwm}
            self.request_queue = IpcQueue(
                (attach_info["request_addr"], request_hmac),
                is_server=False,
                socket_type=zmq.PUSH,
                socket_options=req_opts,
                name=f"frontend_{frontend_id}_request_queue",
                **self._serve_engine_queue_kwargs())
            use_bounded_offload_sender = (self._is_remote_offload_frontend
                                          and not has_direct_meta
                                          and not supervised)
            send_timeout_cb: Optional[Callable[[BaseException], None]] = None
            if supervised or use_bounded_offload_sender:
                proxy_ref = weakref.ref(self)

                def _on_send_timeout(exc: BaseException, ref=proxy_ref) -> None:
                    proxy = ref()
                    if proxy is not None:
                        proxy._handle_send_timeout(exc)

                send_timeout_cb = _on_send_timeout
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
                should_stop=self._make_request_send_stop_callback(),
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
                if self._is_remote_offload_frontend:
                    self._start_offload_readiness_monitor()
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

    def _engine_unreachable(self) -> bool:
        """Return False because a local frontend error does not establish shared engine death."""
        return False

    def _record_deferred_abort_id(self, request_id: int) -> None:
        if getattr(self, "_shutdown_aborts_completed", False):
            return
        if (getattr(self, "_is_supervised", False)
                and (getattr(self, "_worker_confirmed_dead", False)
                     or getattr(self, "_worker_confirmed_dead_signal", False))):
            return
        lock = self.__dict__.setdefault("_deferred_abort_lock",
                                        threading.RLock())
        with lock:
            deferred = self.__dict__.setdefault("_deferred_abort_ids", set())
            deferred.add(request_id)

    def _record_deferred_aborts_locked(self) -> None:
        if getattr(self, "_shutdown_aborts_completed", False):
            return
        if (getattr(self, "_is_supervised", False)
                and getattr(self, "_worker_confirmed_dead", False)):
            return
        lock = self.__dict__.setdefault("_deferred_abort_lock",
                                        threading.RLock())
        with lock:
            deferred = self.__dict__.setdefault("_deferred_abort_ids", set())
            thinking_requests = getattr(self, "_thinking_requests", None)
            seen_results: set[int] = set()
            for key, result in list(getattr(self, "_results", {}).items()):
                if id(result) in seen_results:
                    continue
                seen_results.add(id(result))
                req_id = getattr(result, "request_id", None)
                thinking = (thinking_requests.get(req_id) if thinking_requests
                            and req_id is not None else None)
                if thinking is not None:
                    for active_id, budget in list(thinking.items()):
                        if budget.submitted and not budget.aborted:
                            deferred.add(active_id)
                elif (not getattr(result, "_aborted", False)
                      and not getattr(result, "_engine_request_done", False)):
                    deferred.add(key)

    def _fail_direct_request(self, cid: int, result: Optional[GenerationResult],
                             reason: str) -> None:
        with self._get_admission_lock():
            if result is None or self._results.get(cid) is not result:
                return
            self._results.pop(cid)
        err = ErrorResponse(cid,
                            OffloadNotReadyError(reason),
                            getattr(result, "request_id", cid),
                            should_abort=False)
        self._fail_results_once([result], err, use_postproc_pool=False)

    def pre_shutdown(self):
        if not self.doing_shutdown:
            self._arm_request_shutdown_deadline()
        thinking_lock = getattr(self, "_thinking_lock", None)
        with self._get_admission_lock():
            if thinking_lock is not None:
                with thinking_lock:
                    if self.doing_shutdown:
                        return
                    self.doing_shutdown = True
            else:
                if self.doing_shutdown:
                    return
                self.doing_shutdown = True
        self._arm_request_shutdown_deadline()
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
        aborted_ids: set[int] = set()
        if getattr(self, "_results", None):
            prev_defer = getattr(self, "_defer_abort_transport_errors", False)
            self._defer_abort_transport_errors = True
            try:
                aborted_ids = self._abort_all_requests() or set()
            finally:
                self._defer_abort_transport_errors = prev_defer
        with self._get_admission_lock():
            with (thinking_lock
                  if thinking_lock is not None else contextlib.nullcontext()):
                self._shutdown_aborts_completed = True
                deferred = getattr(self, "_deferred_abort_ids", None)
                supervised_dead = (getattr(self, "_is_supervised", False)
                                   and getattr(self, "_worker_confirmed_dead",
                                               False))
                if deferred and not supervised_dead:
                    pending_cancels = sorted(deferred - aborted_ids)
                    deferred.clear()
                else:
                    if deferred:
                        deferred.clear()
                    pending_cancels = []
        deadline = getattr(self, "_request_shutdown_deadline", None)
        remaining_cancels = list(pending_cancels)
        logged_cancel_errors: set[int] = set()
        fatal_zmq_errnos = tuple(e for e in (getattr(zmq, "ETERM", None),
                                             getattr(zmq, "ENOTSOCK", None))
                                 if e is not None)
        while remaining_cancels:
            if (self._engine_unreachable() or self._request_transport_closed or
                (sender is not None and getattr(sender, "_closed", False))
                    or (getattr(self, "_is_supervised", False)
                        and getattr(self, "_worker_confirmed_dead", False))):
                break
            next_cancels: list[int] = []
            stopped = False
            for idx, req_id in enumerate(remaining_cancels):
                if (self._engine_unreachable() or self._request_transport_closed
                        or
                    (sender is not None and getattr(sender, "_closed", False))
                        or
                    (getattr(self, "_is_supervised", False)
                     and getattr(self, "_worker_confirmed_dead", False))):
                    stopped = True
                    break
                try:
                    if (getattr(self._send_request, "__func__", None)
                            is GenerationExecutorProxy._send_request):
                        sent = self._send_request(
                            CancellingRequest(req_id),
                            should_stop=self._request_send_stopped)
                    else:
                        sent = self._send_request(CancellingRequest(req_id))
                except EngineDeadError:
                    stopped = True
                    break
                except RequestSendCancelled:
                    if (deadline is not None and time.monotonic() >= deadline
                            and not self._engine_unreachable()
                            and not self._request_transport_closed):
                        unsent = len(next_cancels) + (len(remaining_cancels) -
                                                      idx)
                        logger.warning(f"Timed out flushing {unsent} deferred "
                                       "cancel(s) during shutdown")
                    stopped = True
                    break
                except StrictProtoWireError as exc:
                    if req_id not in logged_cancel_errors:
                        logged_cancel_errors.add(req_id)
                        logger.debug(
                            f"Unable to flush deferred cancel for request {req_id}: {exc}"
                        )
                    continue
                except (OSError, zmq.ZMQError) as exc:
                    if req_id not in logged_cancel_errors:
                        logged_cancel_errors.add(req_id)
                        logger.debug(
                            f"Unable to flush deferred cancel for request {req_id}: {exc}"
                        )
                    if (fatal_zmq_errnos and getattr(exc, "errno", None)
                            in fatal_zmq_errnos):
                        stopped = True
                        break
                    next_cancels.append(req_id)
                    continue
                if sent is False:
                    next_cancels.append(req_id)
            if stopped or not next_cancels:
                break
            if deadline is None:
                break
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                logger.warning(
                    f"Timed out flushing {len(next_cancels)} deferred "
                    "cancel(s) during shutdown")
                break
            time.sleep(min(0.01, remaining_s))
            remaining_cancels = next_cancels

    def shutdown(self):
        with self._get_shutdown_lock():
            if isinstance(self, GenerationExecutorFrontendProxy):
                self._shutdown_locked()
            else:
                GenerationExecutorFrontendProxy._shutdown_locked(self)

    def _shutdown_locked(self):
        if self._shutdown_complete:
            return
        close_err: Optional[BaseException] = None
        is_supervised = getattr(self, "_is_supervised", False)
        stop_dispatcher = is_supervised or getattr(
            self, "_is_remote_offload_frontend", False)
        result_closed = not stop_dispatcher
        try:
            try:
                self.pre_shutdown()
            except Exception as exc:
                close_err = exc
                logger.error(
                    f"Failed during attached frontend pre_shutdown: {exc}")
        finally:
            if stop_dispatcher:
                try:
                    stopped = self._stop_dispatch_thread(drain=False)
                    result_closed = self._close_result_queue_if_ready(
                        dispatcher_stopped=stopped,
                        only_if_deferred=False,
                        finish_pending=False,
                    )
                except Exception as exc:
                    if close_err is None:
                        close_err = exc
            # Drain submitted postprocessing tasks, then fail requests whose
            # terminal reply did not arrive before the pool closed.
            error = EngineDeadError(RuntimeError("Attached frontend shut down"))
            try:
                self._close_frontend_services(error)
            except Exception as exc:
                if close_err is None:
                    close_err = exc
            results_map = getattr(self, "_results", None)
            if results_map is not None:
                thinking_lock = getattr(self, "_thinking_lock", None)
                with (thinking_lock if thinking_lock is not None else
                      contextlib.nullcontext()):
                    pending = _unique_results(results_map.values())
                    results_map.clear()
                    thinking_requests = getattr(self, "_thinking_requests",
                                                None)
                    if thinking_requests is not None:
                        thinking_requests.clear()
                if pending:
                    self._fail_results_once(pending,
                                            error,
                                            use_postproc_pool=False)
        # Flush any cancels queued by pre_shutdown and close the request lane.
        request_closed = False
        try:
            if getattr(self, "_uses_direct_meta_coordinator", False):
                # The direct writer owns and closes its GEN request socket.
                if self._direct_meta_coordinator is not None:
                    self._direct_meta_coordinator.close()
                    self._direct_meta_coordinator = None
                self._request_transport_closed = self._request_queue_closed = True
                request_closed = True
            else:
                request_closed = self._close_request_lane()
        except Exception as exc:
            if close_err is None:
                close_err = exc
        sender_alive = self._abandon_request_queue_if_sender_alive()
        if (is_supervised and not sender_alive and not request_closed
                and not getattr(self, "_request_queue_closed", False)
                and getattr(self, "request_queue", None) is not None):
            try:
                self.request_queue.close()
                self._request_queue_closed = True
                request_closed = True
            except Exception as exc:
                if close_err is None:
                    close_err = exc
        if getattr(self, "_is_remote_offload_frontend", False):
            self._stop_offload_readiness_monitor()
        rpc_closed = False
        try:
            rpc_closed = self._close_rpc_client()
        except Exception as exc:
            if close_err is None:
                close_err = exc
        if getattr(self, "_worker_process_monitor", None) is not None:
            try:
                self._worker_process_monitor.close()
                self._worker_process_monitor = None
            except Exception as exc:
                if close_err is None:
                    close_err = exc
        # Drain any queued background errors before checking engine liveness so
        # callers shutting down without an intervening check_health() still
        # reclaim orphaned request SHM when the worker has died.
        if getattr(self, "_error_queue", None) is not None:
            self._drain_error_queue()
        # Keep queued request SHM segments readable while rank 0 may still be
        # alive; only unlink orphaned segments when rank 0 is confirmed dead.
        if (not getattr(self, "_worker_confirmed_dead", False)
                and is_supervised):
            self._check_supervised_engine_dead_marker()
        worker_confirmed_dead = bool(
            getattr(self, "_worker_confirmed_dead", False)
            or (not is_supervised and
                (getattr(self, "_engine_dead", False)
                 or getattr(self, "_fatal_error", None) is not None)
                and not isinstance(getattr(self, "_fatal_error", None),
                                   _RequestSendTimeoutError)))
        self._reset_proxy_wire_state(unlink_pending_shm=worker_confirmed_dead)
        if (request_closed and rpc_closed and result_closed
                and close_err is None):
            self._shutdown_complete = True
        if close_err is not None:
            raise close_err
        # The classic dispatch thread blocks on result_queue.get(). It is a daemon
        # ManagedThread that exits with the process or on the worker's
        # per-lane None sentinel at engine teardown. Closing its socket from
        # another thread is not ZMQ-safe, so leave the queues to process
        # teardown.
