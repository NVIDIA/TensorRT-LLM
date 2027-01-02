# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker executor and the client of an engine that serves streaming sessions.

Each extends its counterpart in ``executor.py``: the same worker processes and
the same loaded model serve generation requests and sessions, one at a time.
"""

import asyncio
import functools
import math
import os
import queue
import threading
import time
import traceback
from collections import OrderedDict, deque
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import zmq

from tensorrt_llm._torch.visual_gen.batching import DynamicBatchScheduler
from tensorrt_llm._torch.visual_gen.executor import (
    POLL_TIMEOUT,
    DiffusionExecutor,
    DiffusionRemoteClient,
    DiffusionRequest,
    DiffusionResponse,
    _reap_worker_process,
    find_free_port,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.output_stream import OutputChunk, OutputInbox, StreamRequest
from tensorrt_llm._torch.visual_gen.session_channel import SessionChannel
from tensorrt_llm._torch.visual_gen.session_protocol import (
    AdmissionFailure,
    ControlType,
    SessionAdmitted,
    SessionClosed,
    SessionCommand,
    SessionControl,
    SessionOpen,
    SessionOpened,
    SessionReply,
    SessionResultMessage,
    SessionSubmit,
)
from tensorrt_llm._torch.visual_gen.session_worker import SessionExit, SessionWorker
from tensorrt_llm._torch.visual_gen.slot_pool import (
    discard_return_events,
    map_slots,
    open_return_events,
)
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.session_errors import EngineBusy, SessionEnded
from tensorrt_llm.visual_gen.streaming_args import SessionConfig


class StreamingDiffusionExecutor(DiffusionExecutor):
    """A ``DiffusionExecutor`` that also serves streaming sessions.

    A ``SessionOpen`` arrives on the request socket in order with the
    generation requests and is served to the session's end before the next
    message is taken. Session control (slot returns, close, keep-alive) arrives
    on its own socket, so it is serviced whatever the state of the request
    socket.
    """

    def __init__(
        self,
        *args: Any,
        control_queue_addr: Optional[str] = None,
        ctl_hmac_key: Optional[bytes] = None,
        **kwargs: Any,
    ):
        self.controls_ipc = None
        self.session_worker = SessionWorker(self)
        super().__init__(*args, **kwargs)
        self.session_config = (
            getattr(self.visual_gen_args, "session_config", None) or SessionConfig()
        )

        if self.rank == 0:
            if control_queue_addr is not None:
                self.controls_ipc = ZeroMqQueue(
                    (control_queue_addr, ctl_hmac_key),
                    is_server=False,
                    socket_type=zmq.PULL,
                    use_hmac_encryption=True,
                )
            # Wakes this rank when the request or the control socket has a message.
            self._command_poller = zmq.Poller()
            self._command_poller.register(self.requests_ipc.socket, zmq.POLLIN)
            if self.controls_ipc is not None:
                self._command_poller.register(self.controls_ipc.socket, zmq.POLLIN)

    def _ready_payload(self) -> Dict[str, Any]:
        payload = super()._ready_payload()
        payload["supports_sessions"] = bool(getattr(self.pipeline, "supports_sessions", False))
        return payload

    def process_request(self, req: DiffusionRequest) -> None:
        if isinstance(req, StreamRequest):
            if not getattr(self.pipeline, "supports_streaming", False):
                if self.rank == 0:
                    self.response_queue.put(
                        DiffusionResponse(
                            request_id=req.request_id,
                            error_type="client",
                            error_msg="This pipeline does not support streaming output",
                        )
                    )
                return
            if self.rank == 0:
                req.partial_output_callback = functools.partial(self._send_chunk, req.request_id)
        try:
            super().process_request(req)
        finally:
            if isinstance(req, StreamRequest):
                req.partial_output_callback = None

    def _send_chunk(self, request_id: int, output: PipelineOutput) -> None:
        try:
            output.to_handle(local=self.in_client_process)
            self.response_queue.put(OutputChunk(request_id=request_id, output=output))
        except Exception:
            output.release_handles()
            raise

    def _broadcast_request(self, req: Any) -> Any:
        """Send one request, or one ``SessionOpen`` with its request, from rank0
        to every rank.

        Reference payloads ride as raw uint8 tensors alongside the request
        rather than inside it, because ``broadcast_object_list`` pickles the
        object into a tensor first and that copy dominates the collective.
        """
        payloads = []
        request = req.request if isinstance(req, SessionOpen) else req
        if self.rank == 0 and request is not None:
            # Take the payloads out before the object is pickled, and leave their
            # sizes behind so the peers can size their receive buffers.
            for slot in ("image_reference", "video_reference", "audio_reference"):
                for ref in getattr(request.params, slot, None) or []:
                    payloads.append(ref.content)
                    ref.content = b""
            request.ref_sizes = [len(p) for p in payloads]

        obj_list = [req]
        dist.broadcast_object_list(obj_list, src=0)
        req = obj_list[0]
        if req is None:
            return None
        request = req.request if isinstance(req, SessionOpen) else req

        if self.rank == 0:
            # Read-only views: the src rank only reads its buffer.
            buffers = [torch.frombuffer(p, dtype=torch.uint8) for p in payloads]
        else:
            buffers = [torch.empty(n, dtype=torch.uint8) for n in request.ref_sizes or []]
        for buffer in buffers:
            dist.broadcast(buffer, src=0)

        if self.rank != 0:
            payloads = [b.numpy().tobytes() for b in buffers]

        refs = [
            ref
            for slot in ("image_reference", "video_reference", "audio_reference")
            for ref in getattr(request.params, slot, None) or []
        ]
        if len(refs) != len(payloads):
            # zip() would silently leave the tail of either side behind, and
            # clearing ref_sizes below would erase the evidence.
            raise ValueError(f"expected {len(refs)} reference payloads, got {len(payloads)}.")
        for ref, payload in zip(refs, payloads):
            ref.content = payload
        request.ref_sizes = None
        return req

    def serve_forever(self):
        """Main execution loop: one request, one merged batch of requests, or one
        session at a time."""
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
                    self._next_message,
                    self._poll_requests,
                    enabled=batching_enabled,
                )
                if isinstance(req, DiffusionRequest):
                    req.refs_from_shm()
                elif isinstance(req, SessionOpen):
                    req.request.refs_from_shm()
                if self._sender_failure_event.is_set():
                    req = None
                elif req is not None and not isinstance(req, (DiffusionRequest, SessionOpen)):
                    self._answer_stray_command(req)
                    continue
                logger.info(f"Worker {self.device_id}: Request available")

            # Skipped at world_size 1: with no peer, the object broadcast would
            # still serialize the whole request to a tensor before finding out.
            if self.world_size > 1:
                req = self._broadcast_request(req)

            if req is None:
                self._stop_serving()
                break

            if isinstance(req, SessionOpen):
                logger.info(f"Worker {self.device_id}: Opening session {req.request.request_id}")
                if self.session_worker.serve(req.request) is SessionExit.SHUTDOWN:
                    # Rank 0 read the signal inside the session; the peers are back
                    # at the broadcast and get it now.
                    if self.world_size > 1:
                        self._broadcast_request(None)
                    self._stop_serving()
                    break
                continue

            logger.info(f"Worker {self.device_id}: Processing request {req.request_id}")
            if req.batch_info is not None:
                logger.info(
                    f"Dynamic batch: requests={req.batch_info.request_ids}, "
                    f"images={sum(req.batch_info.sample_counts)}"
                )
            self.process_request(req)

    def _stop_serving(self) -> None:
        logger.info(f"Worker {self.device_id}: Shutdown signal received")
        if self.rank == 0 and self.sender_thread:
            self.response_queue.put(None)
            self.sender_thread.join()

    def _next_message(self) -> Any:
        """Rank 0: the next message from the request socket. Controls that arrive
        with no session open are strays (a close that crossed its SessionClosed):
        answered, never queued."""
        while True:
            if self._sender_failure_event.is_set():
                return None
            for command in self._drain_controls():
                self._answer_stray_command(command)
            try:
                return self.requests_ipc.get(timeout=0)
            except queue.Empty:
                self._wait_for_message(None)

    def _wait_for_message(self, timeout: Optional[float]) -> None:
        """Rank 0: block until the request or the control socket has a message,
        for at most ``timeout`` seconds (``None``: no limit)."""
        if self._sender_failure_callback is not None:
            timeout = POLL_TIMEOUT if timeout is None else min(timeout, POLL_TIMEOUT)
        self._command_poller.poll(None if timeout is None else max(1, math.ceil(timeout * 1000)))

    def _drain_controls(self) -> List[Any]:
        if self.controls_ipc is None:
            return []
        return self.controls_ipc.drain()

    def _answer_stray_command(self, command: Any) -> None:
        """A session command with no open session: a submit is refused so the
        client does not wait forever; the rest are stale and dropped."""
        if isinstance(command, SessionSubmit):
            self.response_queue.put(
                SessionAdmitted(
                    command.session_id,
                    error=f"session {command.session_id} is not open",
                    failure=AdmissionFailure.ENDED,
                )
            )
        elif isinstance(command, SessionControl) and command.type is ControlType.CLOSE:
            self.response_queue.put(SessionClosed(command.session_id))

    def _waiting_commands(self) -> List[Any]:
        """Every command already waiting on either socket, controls first, without
        waiting for more."""
        if self._sender_failure_event.is_set():
            return [None]
        return self._drain_controls() + self.requests_ipc.drain()

    def _wait_for_commands(self, deadline: Optional[float]) -> List[Any]:
        """Wait until ``deadline`` on the monotonic clock (``None``: no limit) for
        a command on either socket. Returns it with everything behind it, or an
        empty list when nothing arrived in time. Both sockets wake the wait, so
        a slot return or a close is seen whatever sits unread on the request
        socket."""
        while True:
            commands = self._waiting_commands()
            if commands:
                return commands
            remaining = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
            self._wait_for_message(remaining)

    def _refuse_request(self, message: Any, error: str) -> bool:
        """Rank 0: answer a generation request with a refusal of failure class
        ``"busy"`` that says ``error``. The payload is taken so its shared memory
        is released. Returns ``False``, with nothing done, when ``message`` is
        not a generation request."""
        if not isinstance(message, DiffusionRequest):
            return False
        message.refs_from_shm()
        self.response_queue.put(
            DiffusionResponse(request_id=message.request_id, error_msg=error, error_type="busy")
        )
        return True


def _consume_exception(fut: "asyncio.Future") -> None:
    if not fut.cancelled():
        fut.exception()


class StreamingDiffusionRemoteClient(DiffusionRemoteClient):
    """A ``DiffusionRemoteClient`` whose workers also serve streaming sessions.

    One session per model instance: from the moment a session is being opened
    until its close is confirmed, generation requests and other opens are
    refused with ``EngineBusy``.

    The background loop waits for traffic instead of polling: a response that
    became readable, or a request, session command or control enqueued by any
    thread, wakes it at once.
    """

    executor_class = StreamingDiffusionExecutor

    # None until ``_init_ipc`` has set up the sockets the loop waits on.
    _traffic: Optional[asyncio.Event] = None

    def __init__(self, args: VisualGenArgs):
        # All of this is set before the base constructor runs: it starts the
        # background loop, which uses it from its first pass.
        self.controls_ipc = None
        self.ctl_hmac_key = os.urandom(32)
        self._control_addrs: Optional[Tuple[str, str]] = None
        self._control_addrs_lock = threading.Lock()
        # Session control commands (slot returns, close, keep-alive): their own
        # outbox and socket, so a request parked on a non-writable request socket
        # never holds them up. Keyed by (session_id, type, slot_id), so repeats
        # coalesce; an entry stays until its send succeeded, so it also stands
        # for a command being retried.
        self._controls: "OrderedDict[Tuple[int, ControlType, Optional[int]], SessionControl]" = (
            OrderedDict()
        )
        self._controls_lock = threading.Lock()
        self._sessions: Dict[int, SessionChannel] = {}
        self._output_streams: Dict[int, OutputInbox] = {}
        self._sessions_lock = threading.Lock()
        # Why the client takes no new request or session any more, once it
        # takes none: set when shutdown begins or the open sessions are failed.
        self._closed_reason: Optional[str] = None
        # Populated from the READY signal.
        self.supports_sessions: bool = False
        super().__init__(args)

    def _control_endpoint(self) -> Tuple[str, str]:
        """The control socket's bind address and the address a worker connects
        to, on the host of the request socket. The port is drawn at first use,
        after the base constructor has bound the rendezvous port."""
        with self._control_addrs_lock:
            if self._control_addrs is None:
                port = find_free_port()
                host = self.req_addr_connect.rsplit(":", 1)[0]
                self._control_addrs = (f"tcp://0.0.0.0:{port}", f"{host}:{port}")
            return self._control_addrs

    def _executor_factory(self) -> Callable[..., DiffusionExecutor]:
        _, connect_addr = self._control_endpoint()
        return functools.partial(
            self.executor_class,
            control_queue_addr=connect_addr,
            ctl_hmac_key=self.ctl_hmac_key,
        )

    def enqueue_stream(self, request: StreamRequest) -> OutputInbox:
        """Register the inbox before the worker can publish the first chunk."""
        inbox = OutputInbox(request.request_id)
        with self._sessions_lock:
            self._output_streams[request.request_id] = inbox
        try:
            self.enqueue_requests([request])
        except BaseException:
            with self._sessions_lock:
                self._output_streams.pop(request.request_id, None)
            raise
        return inbox

    def enqueue_requests(self, requests: List[DiffusionRequest]) -> List[int]:
        """Enqueue requests and return their IDs.

        Raises ``RuntimeError`` when the workers have failed or the engine is
        shutting down, and ``EngineBusy`` while a session is opening or open on
        this model instance; either way the requests' shared-memory payloads are
        released."""
        # The abort of the worker group records its failure and drains the queue
        # under this lock, and shutdown refuses new work under it, so a request
        # is either ahead of those or refused here.
        with self._sessions_lock:
            refusal = None
            if self._worker_failure is not None:
                refusal = RuntimeError(self._worker_failure)
            elif self._closed_reason is not None:
                refusal = RuntimeError(self._closed_reason)
            elif self._sessions:
                refusal = EngineBusy(self._busy_message())
            if refusal is not None:
                for req in requests:
                    self._discard_unsent_request(req)
                raise refusal
            req_ids = super().enqueue_requests(requests)
        self._wake_loop()
        return req_ids

    def _wake_loop(self) -> None:
        """Any thread: the background loop has something new to send."""
        traffic = self._traffic
        if traffic is None:
            return  # the loop is not waiting yet; its first pass sends what is queued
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

    def _init_ipc(self) -> bool:
        """Initialize IPC queues."""
        if not super()._init_ipc():
            return False
        try:
            bind_addr, _ = self._control_endpoint()
            self.controls_ipc = ZeroMqQueue(
                (bind_addr, self.ctl_hmac_key),
                is_server=True,
                socket_type=zmq.PUSH,
                use_hmac_encryption=True,
            )
            # Set when a response may be readable or something was enqueued for
            # the background loop, which waits on it between passes.
            self._traffic = asyncio.Event()
            self._responses_fd = self.responses_ipc.socket.getsockopt(zmq.FD)
            asyncio.get_running_loop().add_reader(self._responses_fd, self._traffic.set)
            return True
        except Exception as e:
            logger.error(f"DiffusionClient: session IPC init failed: {e}")
            return False

    def _cleanup_ipc(self):
        """Cleanup IPC."""
        if self._traffic is not None:
            self._event_loop.remove_reader(self._responses_fd)
            self._traffic = None
        super()._cleanup_ipc()
        self._close_socket(self.controls_ipc)

    @staticmethod
    def _discard_unsent_request(request: Optional[Any]) -> None:
        if isinstance(request, SessionOpen):
            request = request.request
        if request is None or not hasattr(request, "refs_from_shm"):
            return  # session commands carry no shared-memory payload
        DiffusionRemoteClient._discard_unsent_request(request)

    def _process_requests(self, max_requests: int = 1):
        """Send a bounded burst of what is queued, without waiting for more."""
        req = None
        try:
            for _ in range(max_requests):
                # A shutdown signal must wait for earlier CUDA IPC output clones.
                if getattr(self, "_ce_pending_response_ids", None):
                    return
                if self._request_to_send is None:
                    req = self.pending_requests.get(timeout=0)
                    if req is None:
                        try:
                            self._send_shutdown()
                        finally:
                            self.shutdown_event.set()
                        return
                    self._request_to_send = req

                req = self._request_to_send
                if isinstance(req, DiffusionRequest):
                    logger.info(f"DiffusionClient: Sending request {req.request_id}")
                self.requests_ipc.put_nowait(req)
                self._request_to_send = None
                # The client tracks requests handed to workers as in flight.
                if isinstance(req, DiffusionRequest):
                    self._mark_ce_request_sent(req)
                    self._iter_stats.record_request_started(
                        req.request_id, self.pending_requests.qsize()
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
            if isinstance(req, StreamRequest):
                self._discard_unsent_request(req)
                self._deliver_stream_response(
                    DiffusionResponse(request_id=req.request_id, error_msg=str(e))
                )
            else:
                self._session_send_failed(req, e)

    def _retire_unsent(self, session_id: int) -> None:
        """The session is closed on the worker: a submit of it still unsent (parked
        on the request socket, or queued behind other requests) is dropped, so it
        neither holds its payload nor reaches a session that no longer exists;
        its control commands still in the outbox go too. Runs on the background
        thread, which owns the send slot."""

        def stale(item: Any) -> bool:
            return isinstance(item, SessionSubmit) and item.session_id == session_id

        if stale(self._request_to_send):
            self._request_to_send = None
        pending = self.pending_requests
        # One step under the queue's own lock: whatever any thread enqueues
        # meanwhile lands before or after it, and the order of the rest is kept.
        with pending.mutex:
            pending.queue = deque(item for item in pending.queue if not stale(item))
        with self._controls_lock:
            for key in [k for k in self._controls if k[0] == session_id]:
                del self._controls[key]

    def _enqueue_control(self, command: SessionControl) -> None:
        key = (command.session_id, command.type, command.slot_id)
        with self._controls_lock:
            if key not in self._controls:
                self._controls[key] = command
        self._wake_loop()

    def _process_controls(self):
        """Send every pending session control command, oldest first: the control
        socket's counterpart of ``_process_requests``, with the same ``Again``
        retry and the same containment on any other failure, either of which
        ends the pass. An entry is removed by its key after the send, never by
        position: a close or a failure may have retired it meanwhile."""
        while True:
            with self._controls_lock:
                if not self._controls:
                    return
                key, command = next(iter(self._controls.items()))
            try:
                self.controls_ipc.put_nowait(command)
            except zmq.Again:
                worker_failure = self._check_worker_liveness()
                if worker_failure is not None:
                    self._abort_worker_group(worker_failure)
                return
            except Exception as e:
                logger.error(f"DiffusionClient: Error sending session control: {e}")
                logger.error(traceback.format_exc())
                with self._controls_lock:
                    if self._controls.get(key) is command:
                        del self._controls[key]
                self._session_send_failed(command, e)
                return
            with self._controls_lock:
                if self._controls.get(key) is command:
                    del self._controls[key]

    def _session_send_failed(self, req: Any, exc: Exception) -> None:
        """A session command did not leave the process. The socket serializes a
        command before it sends it, so anything other than a socket or OS error
        is a payload that cannot be serialized (nothing was sent, the transport
        is intact) and fails just the call that made it: the pending submit gets
        ``ValueError`` and consumes no index; an open gets ``ValueError``, its
        reservation and its request references are released. Any other failure
        means control messages may be lost on a transport we can no longer trust,
        so the worker group is aborted and every session call raises that failure."""
        if not isinstance(req, SessionCommand):
            return
        payload_error = not isinstance(exc, (zmq.ZMQError, OSError))
        with self._sessions_lock:
            channel = self._sessions.get(req.session_id)
        if not payload_error or isinstance(req, SessionControl):
            # A failing data request goes back into the send slot so the abort
            # releases its references with everything else, once; a control
            # command owns nothing and must not displace a parked request.
            if isinstance(req, (SessionOpen, SessionSubmit)) and self._request_to_send is None:
                self._request_to_send = req
            self._abort_worker_group(f"DiffusionClient: could not send {type(req).__name__}: {exc}")
            return
        if isinstance(req, SessionSubmit):
            if channel is not None:
                channel.admitted(
                    None, ValueError(f"inputs {list(req.names)} cannot be serialized: {exc}")
                )
            return
        with self._sessions_lock:
            self._sessions.pop(req.session_id, None)
        self._discard_unsent_request(req)
        if channel is not None:
            channel.open_failed(
                ValueError(f"Session open failed: request cannot be serialized: {exc}")
            )

    def _deliver_stream_response(self, response: DiffusionResponse) -> bool:
        """Consume every chunk, including late parts after cancellation or a failed handoff."""
        part = isinstance(response, OutputChunk)
        with self._sessions_lock:
            inbox = self._output_streams.get(response.request_id)
            if inbox is None and not part:
                return False
            if not part:
                del self._output_streams[response.request_id]
        try:
            if part:
                # Only the final response can retire the producer's pending request.
                if response.output is None:
                    raise RuntimeError("Missing output chunk")
                try:
                    response.output.to_tensor()
                finally:
                    if response.request_id in self._ce_pending_response_ids:
                        self._synchronize_ce_output_clones(response.output)
            else:
                self._materialize_response(response)
        except Exception as exc:
            if inbox is not None:
                inbox.deliver(
                    DiffusionResponse(
                        request_id=response.request_id, error_msg=f"Output delivery failed: {exc}"
                    )
                )
            self._response_processing_failed(exc)
        else:
            if inbox is not None:
                inbox.deliver(response)
        if not part:
            self._iter_stats.record_request_completed(
                response.request_id, self._queued_request_count()
            )
        return True

    def _process_responses(self, max_responses: int = 1) -> bool:
        """Drain a bounded burst of already-ready responses. Returns whether the
        burst ended at its bound, with more responses possibly ready."""
        try:
            for _ in range(max_responses):
                if not self.responses_ipc.poll(timeout=0):
                    return False
                response = self.responses_ipc.get()
                if isinstance(response, SessionReply):
                    self._dispatch_session_reply(response)
                elif isinstance(response, DiffusionResponse):
                    if response.request_id == -1:
                        logger.info("DiffusionClient: Received READY signal")
                        if isinstance(response.output, dict):
                            self.supports_sessions = bool(
                                response.output.get("supports_sessions", False)
                            )

                    if self._deliver_stream_response(response):
                        continue
                    self._materialize_response(response)

                    # Schedule the lock acquisition and event setting in the event loop
                    asyncio.run_coroutine_threadsafe(
                        self._store_response(response), self._event_loop
                    )
        except Exception as e:
            self._response_processing_failed(e)
            return False
        return True

    # ------------------------------------------------------------------ sessions

    def _busy_message(self) -> str:
        """Names the session that holds this model instance; ``_sessions_lock`` held."""
        return f"session {next(iter(self._sessions))} is open on this model instance"

    def check_sessions_supported(self) -> None:
        """Raises ``ValueError`` when the loaded pipeline does not support sessions."""
        if not self.supports_sessions:
            raise ValueError("Session open failed: the pipeline does not support sessions")

    def open_session(self, request: DiffusionRequest) -> SessionChannel:
        """Send ``SessionOpen``; the caller waits through ``channel.wait_open`` (or
        its async form) until the worker has opened it.

        One session per model instance: while another session is opening or open
        (its entry stays in ``_sessions`` until its close is confirmed or its open
        failed), this raises ``EngineBusy`` at once, without a round trip to a
        worker that may be busy. Raises ``ValueError`` when the pipeline does not
        support sessions and ``SessionEnded`` when the engine is shutting down.
        Every refusal releases the request's shared-memory payload."""
        try:
            self.check_sessions_supported()
        except ValueError:
            self._discard_unsent_request(request)
            raise
        channel = SessionChannel(request.request_id)
        # Failure check, reservation and enqueue under the one lock the abort path
        # takes to record the failure and snapshot the channels: an open either
        # lands in that snapshot with its message already queued (both are then
        # failed and released by the abort) or sees the failure and refuses.
        with self._sessions_lock:
            if self._worker_failure is not None:
                self._discard_unsent_request(request)
                raise RuntimeError(self._worker_failure)
            if self._closed_reason is not None:
                self._discard_unsent_request(request)
                raise SessionEnded(self._closed_reason)
            if self._sessions:
                self._discard_unsent_request(request)
                raise EngineBusy(self._busy_message())
            self._sessions[request.request_id] = channel
            self.pending_requests.put(SessionOpen(request))
        self._wake_loop()
        return channel

    async def open_session_async(self, request: DiffusionRequest) -> SessionChannel:
        """``open_session`` plus the wait, safe against the caller's cancellation.

        The opening future is shielded: cancelling the caller never cancels it,
        so the worker's reply always completes it. On cancellation the session is
        closed (the one close operation: sent once the open is acknowledged,
        settled if the open fails) and the ``CancelledError`` propagates."""
        channel = self.open_session(request)
        opening = channel.wait_open_async()
        try:
            await asyncio.shield(opening)
        except asyncio.CancelledError:
            # Nobody awaits the wrapper any more; its eventual exception is the
            # channel's business (recorded there), not an unretrieved one.
            opening.add_done_callback(_consume_exception)
            self.session_close(channel)
            raise
        return channel

    def session_submit(
        self, channel: SessionChannel, values: Dict[str, Any], for_advance: bool = False
    ) -> Future:
        """Send the values of one submit, by input name; the future resolves to
        the advance index or raises ``ValueError`` / ``SessionQueueFull`` /
        ``SessionEnded``. The caller must hand the future to
        ``channel.release_submit`` when done with it. An unknown input, a value
        that is not of its input's declared type, queued values that do not
        cover every queued input, or values that cannot be pickled raise
        ``ValueError`` here and reserve nothing."""
        if self._worker_failure is not None:
            raise RuntimeError(self._worker_failure)
        capabilities = channel.capabilities
        if capabilities is None:
            raise RuntimeError(f"session {channel.session_id} is not open")
        if not values:
            raise ValueError("a submit carries at least one value")
        specs = {name: capabilities.input(name) for name in values}
        queued = any(spec.policy == "queued" for spec in specs.values())
        if for_advance:
            # The stream decides first: a terminal at the head means nothing is
            # submitted, so the unused values are not even looked at.
            fut = channel.plan_advance()
            if fut is None:
                return None
        else:
            fut = channel.reserve_submit(queued)
        # Reserved, not yet sent: until the command is in the queue any exit,
        # an interrupt included, withdraws the reservation.
        try:
            # Publication is conditional on the session still being live and
            # happens under the lock that retirement (close, abort) takes, so a
            # command is either seen by the retirement that follows or never
            # queued behind a close that came first.
            for name, value in values.items():
                mismatch = specs[name].mismatch(value)
                if mismatch is not None:
                    raise ValueError(f"input {name!r} {mismatch}")
            missing = [s.name for s in capabilities.queue_inputs if s.name not in values]
            if missing and (queued or for_advance):
                raise ValueError(
                    f"queued inputs are submitted together, one value of each; missing: {missing}"
                )
            try:
                command = SessionSubmit.pack(channel.session_id, values)
            except Exception as exc:
                raise ValueError(f"inputs {list(values)} cannot be serialized: {exc}") from exc
            with self._sessions_lock:
                if self._worker_failure is not None:
                    raise RuntimeError(self._worker_failure)
                if channel.closing() is not None:
                    raise SessionEnded(f"session {channel.session_id} is closed")
                self.pending_requests.put(command)
        except BaseException:
            channel.withdraw_submit(fut)
            raise
        self._wake_loop()
        return fut

    def session_return_slot(self, channel: SessionChannel, slot_id: int) -> None:
        if self._worker_failure is None:
            self._enqueue_control(
                SessionControl(channel.session_id, ControlType.SLOT_RETURN, slot_id)
            )

    def session_keep_alive(self, channel: SessionChannel) -> None:
        """Tell the worker the client is still there (restarts its idle clock);
        repeats coalesce in the outbox while one is pending."""
        if self._worker_failure is None and channel.lease_lost is None:
            self._enqueue_control(SessionControl(channel.session_id, ControlType.KEEP_ALIVE))

    def session_close(self, channel: SessionChannel) -> Future:
        """Close the session; the future completes on the worker's confirmation.
        The first call begins the one close operation and arranges the one close
        command: sent once the open is acknowledged (so the worker has the
        session before its close can reach it on the other socket), or nothing
        if the open fails. Later calls return the same operation."""
        close, first = channel.request_close()
        if first:

            def after_open(error: Optional[BaseException]) -> None:
                if error is not None:
                    channel.open_failed(error)
                    return
                if self._worker_failure is None:
                    self._enqueue_control(SessionControl(channel.session_id, ControlType.CLOSE))

            channel.on_open(after_open)
        return close

    def _dispatch_session_reply(self, reply: Any) -> None:
        """Hand one worker reply to its session's channel (background thread). A
        session that is over leaves the registry before its channel wakes anyone,
        so a caller woken by the reply can open the next session at once."""
        with self._sessions_lock:
            channel = self._sessions.get(reply.session_id)
        if channel is None:
            # Normal after a close: a reply to a command that crossed it in flight.
            logger.debug(f"DiffusionClient: reply for closed session {reply.session_id}")
        elif isinstance(reply, SessionOpened):
            self._session_opened(channel, reply)
        elif isinstance(reply, SessionAdmitted):
            channel.admitted(reply.advance_index, reply.exception())
        elif isinstance(reply, SessionResultMessage):
            channel.deliver(reply)
        elif isinstance(reply, SessionClosed):
            self._forget_session(reply.session_id)
            channel.worker_closed(reply.reason)
            self._retire_unsent(reply.session_id)

    def _session_opened(self, channel: SessionChannel, reply: SessionOpened) -> None:
        error, slots, return_events = reply.exception(), None, None
        if error is None and reply.capabilities is None:
            error = RuntimeError("Session open failed: the reply carries no capabilities")
        if error is None:
            try:
                slots = map_slots(reply.slots or [])
                return_events = open_return_events(reply.return_events, slots)
            except Exception as e:
                # The worker holds the session open; without its slots the client
                # cannot use it, so the open fails and the worker is told to close.
                logger.error(f"DiffusionClient: session {reply.session_id} slots: {e}")
                error = RuntimeError(f"Session open failed: cannot map the delivery slots: {e}")
                discard_return_events(reply.return_events)
                self._enqueue_control(SessionControl(reply.session_id, ControlType.CLOSE))
        if error is not None:
            self._forget_session(reply.session_id)
            channel.open_failed(error)
        else:
            channel.open_succeeded(reply.capabilities, slots, return_events)

    def _forget_session(self, session_id: int) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    # ------------------------------------------------------- loop and lifecycle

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
                # Controls first: they never wait behind a request. The burst of
                # at most ``max_batch_size`` requests serialized per pass bounds
                # how long they wait.
                self._process_controls()
                self._process_requests(max_requests=self.args.batching_config.max_batch_size)
                more = self._process_responses(
                    max_responses=self.args.batching_config.max_batch_size
                )
                # A request still queued behind this pass's burst goes out in the
                # next one; one the socket refused waits for the retry instead.
                more = more or (
                    not getattr(self, "_ce_pending_response_ids", None)
                    and self._request_to_send is None
                    and not self.pending_requests.empty()
                )
            if more:
                await asyncio.sleep(0)  # let other coroutines run, then go on
            else:
                await self._wait_for_traffic()

        # The responses read in the last pass are stored by coroutines scheduled
        # on this loop; they run before the loop is left.
        await asyncio.sleep(0.001)
        self._fail_open_sessions(SessionEnded("the engine shut down"))
        self._discard_unsent_requests()
        self._cleanup_ipc()

        # Keep the event loop available long enough for outstanding result
        # handles to retrieve the worker-failure response. Explicit or atexit
        # shutdown flips _shutdown_started, after which this thread exits
        # within one polling interval and remains bounded.
        while self._worker_failure is not None and not self._shutdown_started:
            await asyncio.sleep(POLL_TIMEOUT)

    def _discard_queued_requests(self) -> None:
        """Release the shared-memory payloads of the requests still queued."""
        with self._sessions_lock:  # serialized against a submit being published
            while True:
                try:
                    self._discard_unsent_request(self.pending_requests.get_nowait())
                except queue.Empty:
                    break

    def _discard_unsent_requests(self) -> None:
        """Nothing will be sent any more: release the shared-memory payloads of
        the requests still queued and of the one parked on the request socket."""
        parked = self._request_to_send
        self._request_to_send = None
        self._discard_unsent_request(parked)
        self._discard_queued_requests()

    def _fail_open_sessions(self, error: Exception) -> None:
        """No reply will be read any more (the engine shut down, or the worker
        group is gone): every session still registered ends with ``error``, which
        wakes its pending open, read, submit and close and expires its results.
        A session opened or a request enqueued from here on is refused with the
        same reason. The registry is emptied under its lock and the sessions are
        failed outside it, so a caller woken here can call back into the client."""
        with self._sessions_lock:
            self._closed_reason = str(error)
            channels = list(self._sessions.values())
            self._sessions.clear()
            streams = list(self._output_streams.values())
            self._output_streams.clear()
        for stream in streams:
            stream.stop(str(error))
        for channel in channels:
            try:
                channel.fail(error)
            except Exception as e:
                logger.error(f"DiffusionClient: failing session {channel.session_id}: {e}")

    def _abort_worker_group(self, worker_failure: str) -> None:
        """Record a terminal worker failure, fail the open sessions and release
        what was queued, then kill and reap the worker group."""
        if self._worker_failure is not None or self._shutdown_started:
            return

        with self._sessions_lock:
            # open_session checks _worker_failure under this lock before it
            # registers a session, so once the failure is set no new session
            # can be added to the registry.
            self._worker_failure = worker_failure
        request_to_discard = self._request_to_send
        self._request_to_send = None
        logger.error(self._worker_failure)
        self.shutdown_event.set()
        self.response_event.set()
        self._close_memory_report_gatherer(reason=worker_failure)
        try:
            # Nothing queued behind the failure will be sent; release the
            # shared-memory payloads parked there (an unsent open, a generate).
            self._discard_queued_requests()
            with self._controls_lock:
                self._controls.clear()
            self._fail_open_sessions(RuntimeError(worker_failure))
        finally:
            # Whatever happened above, the survivors are killed: a surviving rank
            # may be blocked in a collective that can never complete after
            # another rank exits, so containment is immediate.
            try:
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

    def _perform_shutdown(self) -> None:
        """Refuse new work, then run the base shutdown: nothing enqueued behind
        its shutdown signal would be sent."""
        with self._sessions_lock:
            if self._closed_reason is None:
                self._closed_reason = "the engine shut down"
        super()._perform_shutdown()
