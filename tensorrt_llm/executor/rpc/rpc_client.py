# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import concurrent.futures
import copy
import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncGenerator, Callable, Dict, Optional

import zmq

from tensorrt_llm._utils import (customized_gc_thresholds, nvtx_mark_debug,
                                 nvtx_range_debug)

from ...llmapi.utils import (AsyncQueue, logger_debug, logger_debug_enabled,
                             notify_result_queues)
from ...logger import logger
from ..ipc import ZeroMqQueue
from .rpc_common import (RPCCancelled, RPCParams, RPCRequest, RPCResponse,
                         RPCStreamingError, RPCTimeout)

_CLOSE_CHECK_INTERVAL_SECONDS = 0.5


class RPCNotSent(RPCCancelled):
    """The client rejected the call before it could send any request bytes."""


class _RPCSocket(ZeroMqQueue):

    def _prepare_async_data(self, obj: Any) -> Optional[bytes]:
        try:
            return super()._prepare_async_data(obj)
        except BaseException as error:
            raise RPCNotSent("Could not prepare RPC request") from error


@dataclass
class _AsyncSend:
    request: RPCRequest
    deadline: float | None
    sent: asyncio.Future[float | None]
    task: asyncio.Task | None = None


def _notify(future: asyncio.Future,
            result: Any = None,
            error: BaseException | None = None) -> None:
    """Complete a future only on its owning loop."""

    def complete() -> None:
        if not future.done():
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

    loop = future.get_loop()
    try:
        loop.call_soon_threadsafe(complete)
    except RuntimeError:
        if not loop.is_closed():
            raise


class StreamEnd(threading.Event):
    """Signal wire completion and keep the cleanup policy for late stream data."""

    def __init__(self, discard: Callable[[Any], None]) -> None:
        super().__init__()
        self.discard = discard
        self.cancel_error: Optional[Exception] = None
        # Only the reader loop can start a send or cancel a queued subscription.
        self.send_started = False


@dataclass
class _ResponseStream:
    queue: Optional[AsyncQueue]
    end: Optional[threading.Event]
    # One writer per counter. A batch stays pending while the generator is
    # suspended at yield, even though it has already left the queue.
    received: int = 0
    consumed: int = 0
    terminal: bool = False
    send_started: bool = False
    wire_done: bool = False


def _put_stream_response(queue: AsyncQueue, response: RPCResponse) -> None:
    view = queue.sync_q
    try:
        view.put(response)
    except (Exception, asyncio.CancelledError) as error:
        # The queue appends before scheduling the notification. A failed
        # wakeup must not put a second copy of the frame in the queue.
        error.__traceback__ = None
        if (logger_debug_enabled() and isinstance(response, RPCResponse)
                and response.stream_status == "error"):
            logger_debug(
                f"[client] Failed to broadcast streaming error for {response.request_id}, retrying notification"
            )
        notify_result_queues(view.loop, (view, ))


class RemoteCall:
    """Helper class to enable chained remote call syntax like client.method().remote()"""

    def __init__(self, client: 'RPCClient', method_name: str, *args, **kwargs):
        self.client = client
        self.method_name = method_name
        self.args = args
        self.kwargs = kwargs

    def _prepare_and_call(self,
                          timeout: Optional[float],
                          need_response: bool,
                          mode: str,
                          call_method: str,
                          *,
                          stream_end=None) -> Any:
        """Common method to prepare RPC params and make the call.

        Args:
            timeout: Timeout for the RPC call
            need_response: Whether a response is expected
            mode: The RPC mode ("sync", "async", "future")
            call_method: The method name to call on the client

        Returns:
            The result of the client method call
        """
        rpc_params = RPCParams(timeout=timeout,
                               need_response=need_response,
                               mode=mode)
        kwargs = dict(self.kwargs, __rpc_params=rpc_params)
        if stream_end is not None:
            kwargs["__rpc_stream_end"] = stream_end
        client_method = getattr(self.client, call_method)
        return client_method(self.method_name, *self.args, **kwargs)

    def remote(self,
               timeout: Optional[float] = None,
               need_response: bool = True) -> Any:
        """Synchronous remote call with optional RPC parameters."""
        return self._prepare_and_call(timeout, need_response, "sync",
                                      "_call_sync")

    def remote_async(self,
                     timeout: Optional[float] = None,
                     need_response: bool = True):
        """Asynchronous remote call that returns a coroutine."""
        return self._prepare_and_call(timeout, need_response, "async",
                                      "_call_async")

    def remote_future(self,
                      timeout: Optional[float] = None,
                      need_response: bool = True) -> concurrent.futures.Future:
        """Remote call that returns a Future object."""
        return self._prepare_and_call(timeout, need_response, "future",
                                      "_call_future")

    def remote_streaming(
        self,
        timeout: Optional[float] = None,
        *,
        stream_end: Optional[threading.Event] = None
    ) -> AsyncGenerator[Any, None]:
        """Optionally notify the caller when the reader receives the terminal frame."""
        return self._prepare_and_call(timeout,
                                      True,
                                      "async",
                                      "_call_streaming",
                                      stream_end=stream_end)


class RPCClient:
    """
    An RPC Client that connects to the RPCServer.
    """

    def __init__(self,
                 address: str,
                 hmac_key: bytes,
                 timeout: Optional[float] = None,
                 num_workers: int = 4):
        '''
        Args:
            address: The ZMQ address to connect to.
            hmac_key: The HMAC key for encryption.
            timeout: The timeout (seconds) for RPC calls.
            num_workers: The number of workers for the RPC client.
        '''
        self._address = address
        self._timeout = timeout

        # Check if PAIR mode is enabled via environment variable
        use_pair_mode = os.environ.get('TLLM_LLMAPI_ZMQ_PAIR', '0') != '0'
        socket_type = zmq.PAIR if use_pair_mode else zmq.DEALER

        if use_pair_mode:
            logger_debug(
                "[client] Using zmq.PAIR socket type for RPC communication")

        self._client_socket = _RPCSocket(address=(address, hmac_key),
                                         is_server=False,
                                         is_async=True,
                                         use_hmac_encryption=True,
                                         socket_type=socket_type,
                                         name="rpc_client")
        self._pending_futures = {}
        self._async_sends: dict[str, _AsyncSend] = {}
        self._sending_tasks: set[asyncio.Task[Any]] = set()
        self._streaming_queues: Dict[str, _ResponseStream] = {}
        self._streaming_queues_lock = threading.RLock(
        )  # Protect cross-thread access
        self._reader_task = None
        self._worker_context = threading.local()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="rpc_client_worker",
            initializer=setattr,
            initargs=(self._worker_context, "active", True))

        self._server_stopped = False
        self._closed = False
        self._close_lock = threading.Lock()
        self._transport_closed = False
        self._close_on_exit = False
        self._call_lock = threading.Lock()
        self._loop = None
        self._loop_thread = None
        self._reader_asyncio_task = None  # Track the asyncio task for proper cancellation
        # Eagerly create the background event loop so that all subsequent
        # RPC calls (sync or streaming) can assume it exists.  This removes a
        # race between the first streaming call (which previously created the
        # loop lazily) and immediate fire-and-forget calls like `submit()`.
        self._ensure_event_loop()

        # Force ZeroMqQueue client connection during initialization
        # This ensures the socket is connected before any RPC operations
        self._client_socket.setup_lazily()

        # Start the response reader eagerly to avoid race conditions with streaming
        # This ensures the reader is processing responses before any RPC calls
        self._start_response_reader_eagerly()

        logger_debug(
            f"[client] RPC Client initialized. Connected to {self._address}")

    def shutdown_server(self):
        """Shutdown the server."""
        if self._server_stopped:
            return

        self._rpc_shutdown().remote()

        self._server_stopped = True

    def _in_worker_thread(self) -> bool:
        return getattr(self._worker_context, "active", False)

    _reader_error: Optional[Exception] = None
    _loop: asyncio.AbstractEventLoop | None = None

    def close(self, *, wait: bool = True):
        """Stop admission, finish transport teardown, then optionally join callbacks."""
        on_loop = threading.current_thread() is self._loop_thread
        with self._call_lock:
            if not self._closed:
                # Schedule the stop before another closer can observe closed
                # admission. The loop must finish its own drain uninterrupted.
                if self._loop.is_running():
                    try:
                        self._loop.call_soon_threadsafe(self._loop.stop)
                    except RuntimeError:
                        if not self._loop.is_closed():
                            raise
                self._closed = True

        if on_loop:
            self._close_on_exit = True
            return

        # A callback on either thread can reenter close during cancellation.
        self._loop_thread.join(timeout=4.0)
        if self._loop_thread.is_alive():
            raise TimeoutError("RPC client I/O loop did not exit")
        with self._close_lock:
            self._close_transport()

        # A later explicit close(wait=True) must still join after a proxy's
        # nonblocking close. A completion callback may reenter close itself.
        if wait and not self._in_worker_thread():
            self._executor.shutdown(wait=True)

    def _close_transport(self) -> None:
        # Called only at I/O thread exit or after joining that thread.
        if not self._transport_closed:
            self._executor.shutdown(wait=False)
            self._client_socket.close()
            self._transport_closed = True

    def _has_pending_stream_data(self, end: threading.Event) -> bool:
        """Check for undelivered data after stopping the reader."""
        with self._streaming_queues_lock:
            return any(stream.end is end and stream.received != stream.consumed
                       for stream in self._streaming_queues.values())

    def _handle_streaming_response(self, response: RPCResponse):
        """Handle a streaming response by putting it in the appropriate queue.

        Args:
            response: The streaming response to handle
        """
        assert response.stream_status in [
            'start', 'data', 'end', 'error'
        ], f"Invalid stream status: {response.stream_status}"

        if response.server_stopped:
            self._server_stopped = True
        terminal = response.stream_status in ('end', 'error')
        with self._streaming_queues_lock:
            stream = self._streaming_queues.get(response.request_id)
            if stream is None:
                return
            queue = stream.queue
            end = stream.end
            if not stream.terminal and queue is not None:
                if response.stream_status == 'data':
                    # Transfer ownership before the consumer can detach.
                    stream.received += 1
                    _put_stream_response(queue, response)
                    return
                stream.terminal = terminal
            else:
                queue = None

        # Dispose of late transfers outside the registry lock.
        if queue is None and response.stream_status == 'data' and isinstance(
                end, StreamEnd):
            end.discard(response.result)
            return
        try:
            if queue is not None:
                _put_stream_response(queue, response)
        finally:
            if terminal:
                # An Event may be shared or cleared by its owner. Keep the
                # terminal state on the subscription itself.
                with self._streaming_queues_lock:
                    stream.wire_done = True
                    if (stream.queue is None or not isinstance(end, StreamEnd)):
                        self._streaming_queues.pop(response.request_id, None)
                if end is not None:
                    end.set()

    def _handle_regular_response(self, response: RPCResponse):
        """Handle a regular (non-streaming) response by setting the future result.

        Args:
            response: The response to handle
        """
        if response.server_stopped:
            self._server_stopped = True
        with self._call_lock:
            info = self._pending_futures.pop(response.request_id, None)
        if info is not None:
            if logger_debug_enabled():
                kind = "result" if response.error is None else "exception"
                logger_debug(
                    f"[client] Setting {kind} for request_id: {response.request_id}"
                )
            _notify(info[0], response.result, response.error)

    def _reader_stopped(self, error: Exception) -> None:
        """Called on the I/O loop, including when it exits unexpectedly."""
        with self._call_lock:
            if self._reader_error is not None:
                return
            # A traceback keeps the last response and its tensor handles alive.
            # close() publishes the loop stop and the closed flag under this lock.
            self._reader_error = (RPCCancelled("RPC client closed")
                                  if self._closed else copy.copy(error))
            sending = tuple(self._sending_tasks)
            queued = []
            if self._loop is not None:
                queued = [
                    send for send in self._async_sends.values()
                    if send.task is None
                ]
            for send in queued:
                self._async_sends.pop(send.request.request_id)

        for send in queued:
            _notify(send.sent, error=RPCNotSent("RPC reader unavailable"))

        def cancel_send(task):
            # The caller may have resumed unrelated work since the snapshot.
            # Check on its own loop, where the send also unregisters.
            with self._call_lock:
                if task not in self._sending_tasks:
                    return
            task.cancel()

        for task in sending:
            if not task.done():
                try:
                    task.get_loop().call_soon_threadsafe(cancel_send, task)
                except RuntimeError:
                    if not task.get_loop().is_closed():
                        raise
        self._fail_pending_futures(self._reader_error)
        self._broadcast_streaming_error(self._reader_error)

    def _fail_pending_futures(self, exception: Exception) -> None:
        """Wake regular callers on their owning loops before RPC teardown."""
        with self._call_lock:
            pending = tuple(self._pending_futures.values())
            self._pending_futures.clear()
        for future, _ in pending:
            _notify(future, error=copy.copy(exception))

    def _reap_closed_callers(self) -> None:
        """Drop abandoned calls even if no reply arrives after the caller closes."""
        with self._call_lock:
            for key, (_, loop) in tuple(self._pending_futures.items()):
                if loop.is_closed():
                    del self._pending_futures[key]
            for key, send in tuple(self._async_sends.items()):
                if send.sent.get_loop().is_closed():
                    del self._async_sends[key]
                    if send.task is not None:
                        send.task.cancel()
        asyncio.get_running_loop().call_later(_CLOSE_CHECK_INTERVAL_SECONDS,
                                              self._reap_closed_callers)

    async def _wait_for_response(self) -> RPCResponse:
        """Wait for a response from the socket.

        Returns:
            RPCResponse from the server
        """
        # Use timeout-based recv to handle cancellation gracefully
        # This prevents the CancelledError from being logged as an exception
        while True:
            try:
                # Short timeout allows periodic checks for cancellation
                return await self._client_socket.get_async_noblock(timeout=2)
            except asyncio.TimeoutError:
                # Check if we should exit due to cancellation
                if self._closed or (self._reader_asyncio_task
                                    and self._reader_asyncio_task.cancelled()):
                    raise asyncio.CancelledError("Reader task cancelled")
                # Otherwise continue polling
                continue

    async def _response_reader(self):
        """Task to read responses from the socket and set results on futures."""
        logger_debug("[client] Response reader started")
        self._reader_asyncio_task = asyncio.current_task()
        self._reap_closed_callers()

        try:
            # Add initial delay to ensure socket is fully connected
            # This helps prevent race conditions during initialization
            await asyncio.sleep(0.1)
            logger_debug("[client] Response reader ready to process messages")

            with customized_gc_thresholds(10000):
                last_alive_log = time.time()
                while not self._closed:
                    # Periodic alive logging for debugging
                    if time.time() - last_alive_log > 5.0:
                        logger_debug(
                            "[client] Response reader is alive and waiting for responses"
                        )
                        last_alive_log = time.time()

                    with nvtx_range_debug("response_reader",
                                          color="cyan",
                                          category="RPC"):
                        try:
                            response = await self._wait_for_response()
                            if logger_debug_enabled():
                                logger_debug(
                                    f"[client] [{datetime.now().isoformat()}] Received response: {response}"
                                )

                            nvtx_mark_debug(
                                f"RPC.response.{'streaming' if response.is_streaming else 'sync'}",
                                color="black",
                                category="RPC")

                            # Optimize: Check debug flag before expensive string operations
                            # This avoids holding GIL for f-string evaluation when debug is disabled
                            if logger_debug_enabled():
                                logger_debug(
                                    f"[client] [{datetime.now().isoformat()}] RPC Client received response: request_id={response.request_id}, "
                                    f"is_streaming={response.is_streaming}, "
                                    f"pending_futures={len(self._pending_futures)}"
                                )

                            with nvtx_range_debug("handle_response",
                                                  color="purple",
                                                  category="RPC"):
                                if response.is_streaming:
                                    self._handle_streaming_response(response)
                                else:
                                    self._handle_regular_response(response)

                        except asyncio.CancelledError:
                            # Re-raise cancellation to exit cleanly
                            raise
                        except Exception as e:
                            # Log the error but continue reading unless it's a critical error
                            logger.error(f"Error processing response: {e}\n"
                                         f"{traceback.format_exc()}")

                            # For critical errors, propagate and exit
                            if isinstance(e, (ConnectionError, zmq.ZMQError)):
                                self._reader_stopped(e)
                                break

                            # For other errors, try to continue
                            await asyncio.sleep(
                                0.1
                            )  # Brief pause to avoid tight loop on repeated errors

        except asyncio.CancelledError:
            logger_debug("[client] Response reader cancelled")
        finally:
            self._reader_stopped(ConnectionError("RPC response reader exited"))
            logger_debug("[client] Response reader exiting gracefully")
            self._reader_task = None
            self._reader_asyncio_task = None

    def _start_response_reader_eagerly(self):
        """Start the response reader immediately during initialization.

        This ensures the reader is ready before any RPC calls are made,
        preventing race conditions with streaming responses.
        """
        if self._reader_task is not None and not self._reader_task.done():
            return  # Already running

        try:
            if self._loop and self._loop.is_running():
                future = asyncio.run_coroutine_threadsafe(
                    self._response_reader(), self._loop)
                self._reader_task = future
                # Wait a bit to ensure the reader is actually processing
                time.sleep(0.2)
                logger_debug(
                    "[client] Response reader started eagerly during initialization"
                )
            else:
                raise RuntimeError(
                    "Event loop not running when trying to start response reader"
                )
        except Exception as e:
            logger.error(f"Failed to start response reader eagerly: {e}")
            self._reader_task = None
            raise

    @staticmethod
    def _queue_timeout(request: RPCRequest) -> RPCTimeout:
        return RPCTimeout(
            f"Request '{request.method_name}' timed out before send after {request.timeout}s"
        )

    def _expire_send(self, key: str) -> None:
        """Race reader admission under the same lock as caller cancellation."""
        with self._call_lock:
            send = self._async_sends.get(key)
            if send is None or send.task is not None:
                return
            del self._async_sends[key]
        if not send.sent.done():
            send.sent.set_exception(self._queue_timeout(send.request))

    async def _send_queued(self, key: str) -> None:
        # Only the key crosses the loop boundary. Expiry can free the arguments
        # even if the reader cannot run this coroutine yet.
        task = asyncio.current_task()
        assert task is not None
        with self._call_lock:
            send = self._async_sends.get(key)
            if send is None:
                return
            admitted = time.monotonic()
            send.task = task
            self._sending_tasks.add(task)
        try:
            if self._closed or self._server_stopped or self._reader_error is not None:
                raise RPCNotSent("RPC reader unavailable")
            if send.sent.get_loop().is_closed():
                return
            if send.deadline is not None and admitted >= send.deadline:
                _notify(send.sent, error=self._queue_timeout(send.request))
                return
            await self._client_socket.put_async(send.request)
            if logger_debug_enabled():
                logger_debug(
                    f"[client] RPC Client sent request: {send.request}")
        except (Exception, asyncio.CancelledError) as error:
            _notify(send.sent, error=error)
        else:
            # Notify directly. Completion callbacks on a busy reader may run late.
            deadline = send.deadline
            if deadline is not None:
                deadline += time.monotonic() - admitted
            _notify(send.sent, deadline)
        finally:
            with self._call_lock:
                self._async_sends.pop(key, None)
                self._sending_tasks.discard(task)

    async def _call_async(self, method_name, *args, **kwargs):
        """Async version of RPC call.
        Args:
            method_name: Method name to call
            *args: Positional arguments
            **kwargs: Keyword arguments
            __rpc_params: RPCParams object containing RPC parameters.

        Returns:
            The result of the remote method call
        """
        if logger_debug_enabled():
            logger_debug(
                f"[client] [{datetime.now().isoformat()}] RPC client calling method: {method_name}"
            )
        nvtx_mark_debug(f"RPC.async.{method_name}",
                        color="yellow",
                        category="RPC")
        if self._closed or self._server_stopped:
            raise RPCNotSent("Server is shutting down, request cancelled")

        rpc_params = kwargs.pop("__rpc_params", RPCParams())
        need_response = rpc_params.need_response
        timeout = rpc_params.timeout if rpc_params.timeout is not None else self._timeout

        request_id = uuid.uuid4().hex
        request = RPCRequest(request_id,
                             method_name=method_name,
                             args=args,
                             kwargs=kwargs,
                             need_response=need_response,
                             timeout=timeout)
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        assert task is not None
        future = None
        sent = None
        timer = None
        remaining = timeout
        with self._call_lock:
            if self._closed or self._server_stopped:
                raise RPCNotSent("RPC client closed")
            if self._reader_error is not None:
                if not need_response:
                    raise RPCNotSent(
                        "RPC reader unavailable") from self._reader_error
                raise copy.copy(self._reader_error)
            if self._loop is not None and loop is not self._loop:
                if not self._loop.is_running():
                    raise RPCNotSent("RPC reader unavailable")
                sent = loop.create_future()
                deadline = None
                if timeout is not None:
                    deadline = time.monotonic() + timeout
                self._async_sends[request_id] = _AsyncSend(
                    request, deadline, sent)
                operation = self._send_queued(request_id)
                try:
                    if timeout is not None:
                        timer = loop.call_later(timeout, self._expire_send,
                                                request_id)
                    asyncio.run_coroutine_threadsafe(operation, self._loop)
                except BaseException:
                    operation.close()
                    self._async_sends.pop(request_id)
                    if timer is not None:
                        timer.cancel()
                    raise
            else:
                self._sending_tasks.add(task)
            # The reader also takes the lock before admitting a queued send.
            if need_response:
                future = loop.create_future()
                self._pending_futures[request_id] = (future, loop)

        try:
            try:
                if sent is None:
                    await self._client_socket.put_async(request)
                    if logger_debug_enabled():
                        logger_debug(
                            f"[client] RPC Client sent request: {request}")
                else:
                    # A queued timeout traceback must not retain the payload.
                    del request, args, kwargs
                    deadline = await sent
                    if deadline is not None:
                        remaining = max(0, deadline - time.monotonic())
            except asyncio.CancelledError:
                if self._closed:
                    raise RPCCancelled("RPC client closed") from None
                if self._reader_error is not None:
                    raise copy.copy(self._reader_error)
                raise
            finally:
                if timer is not None:
                    timer.cancel()
                with self._call_lock:
                    if sent is None:
                        self._sending_tasks.discard(task)
                    else:
                        send = self._async_sends.pop(request_id, None)
                        if send is not None and send.task is not None:
                            self._loop.call_soon_threadsafe(send.task.cancel)
            if self._closed:
                raise RPCCancelled("RPC client closed")
            if future is None:
                return None
            try:
                if remaining is None:
                    return await future
                return await asyncio.wait_for(future, remaining)
            except asyncio.TimeoutError:
                if not future.cancelled():
                    raise  # A timeout returned by the server.
                raise RPCTimeout(
                    f"Request '{method_name}' timed out after {timeout}s")
        finally:
            if future is not None:
                with self._call_lock:
                    self._pending_futures.pop(request_id, None)
                if not loop.is_closed():
                    future.cancel()
                    if not future.cancelled():
                        # A remote error may arrive before a failed or cancelled send.
                        future.exception()

    def _ensure_event_loop(self):
        """Create and start the background event loop.

        This is called once during initialization to create the dedicated
        event loop for all socket I/O operations.
        """
        if self._loop is not None:
            return  # Already created

        self._loop = asyncio.new_event_loop()

        def run_loop():
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_forever()
            finally:
                self._reader_stopped(ConnectionError("RPC I/O loop exited"))
                # Flush accepted sends, completions and run_coroutine_threadsafe
                # callbacks. All tasks here belong to this private client loop.
                tasks = asyncio.all_tasks(self._loop)
                if self._reader_asyncio_task is not None:
                    self._reader_asyncio_task.cancel()
                self._loop.run_until_complete(
                    asyncio.gather(*tasks, return_exceptions=True))
                self._loop.close()
                if self._close_on_exit:
                    self._close_transport()

        self._loop_thread = threading.Thread(target=run_loop,
                                             daemon=True,
                                             name="rpc_client_loop")
        self._loop_thread.start()

        # Wait briefly to ensure the loop is running before returning
        time.sleep(0.2)

    def _schedule_call(self, method_name, *args, **kwargs):
        with self._call_lock:
            if self._closed or self._reader_error is not None or not self._loop.is_running(
            ):
                raise RPCNotSent(
                    "RPC reader unavailable") from self._reader_error
            return asyncio.run_coroutine_threadsafe(
                self._call_async(method_name, *args, **kwargs), self._loop)

    def _call_sync(self, method_name, *args, **kwargs):
        """Synchronous version of RPC call."""
        if logger_debug_enabled():
            logger_debug(f"[client] RPC Client calling method: {method_name}")
        nvtx_mark_debug(f"RPC.sync.{method_name}",
                        color="green",
                        category="RPC")
        future = self._schedule_call(method_name, *args, **kwargs)
        while True:
            try:
                return future.result(timeout=_CLOSE_CHECK_INTERVAL_SECONDS)
            except concurrent.futures.TimeoutError:
                if future.done():
                    return future.result()
                if not self._loop.is_running():
                    future.cancel()
                    raise RPCCancelled("RPC client closed")

    def _control_future(self,
                        method: str,
                        timeout: Optional[float] = None,
                        *,
                        need_response: bool = True):
        """Schedule a lifecycle call without occupying a joinable pool thread."""
        with self._call_lock:
            if self._closed or self._reader_error is not None or not self._loop.is_running(
            ):
                raise RPCCancelled(
                    "RPC reader unavailable") from self._reader_error
            return asyncio.run_coroutine_threadsafe(
                self._call_async(method,
                                 __rpc_params=RPCParams(
                                     timeout=timeout,
                                     need_response=need_response)), self._loop)

    def _call_future(self, name: str, *args,
                     **kwargs) -> concurrent.futures.Future:
        """
        Call a remote method and return a Future.

        Args:
            name: Method name to call
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            A Future object that can be used to retrieve the result
        """
        nvtx_mark_debug(f"RPC.future.{name}", color="blue", category="RPC")

        return self._executor.submit(self._call_sync, name, *args, **kwargs)

    async def _call_streaming(self, name: str, *args,
                              **kwargs) -> AsyncGenerator[Any, None]:
        """
        Call a remote async generator method and get streaming results.

        Implementation note: The outgoing request is sent on the RPCClient’s
        private event-loop to obey the single-loop rule.  The returned items
        are yielded in the caller’s loop via AsyncQueue, which is thread-safe.
        """
        nvtx_mark_debug(f"RPC.streaming.{name}", color="red", category="RPC")

        if self._closed or self._server_stopped:
            raise RPCCancelled("Server is shutting down, request cancelled")
        rpc_params = kwargs.pop("__rpc_params", RPCParams())
        timeout = rpc_params.timeout if rpc_params.timeout is not None else self._timeout

        request_id = uuid.uuid4().hex
        # Use AsyncQueue to ensure proper cross-thread communication
        queue = AsyncQueue()

        end = kwargs.pop("__rpc_stream_end", None)
        stream = _ResponseStream(queue, end)

        # Build the RPCRequest object here – it's pickle-able and small – but
        # *do not* touch the ZeroMQ socket from this (caller) event-loop.
        request = RPCRequest(request_id,
                             method_name=name,
                             args=args,
                             kwargs=kwargs,
                             need_response=True,
                             timeout=timeout,
                             is_streaming=True)

        async def send():
            # A send can yield after putting bytes on the wire. Its failure
            # belongs behind any frames already published by the reader.
            task = asyncio.current_task()
            assert task is not None
            with self._call_lock:
                stopped = self._reader_error
                self._sending_tasks.add(task)
            try:
                with self._streaming_queues_lock:
                    if stream.queue is None:
                        return
                    if isinstance(end,
                                  StreamEnd) and end.cancel_error is not None:
                        raise copy.copy(end.cancel_error)
                    if stopped is not None or self._closed:
                        raise RPCCancelled(
                            "RPC reader unavailable") from stopped
                    # Register on the I/O loop immediately before the send.
                    self._streaming_queues[request_id] = stream
                    stream.send_started = True
                    if isinstance(end, StreamEnd):
                        end.send_started = True
                await self._client_socket.put_async(request)
            except BaseException as error:
                if isinstance(error, RPCNotSent):
                    with self._streaming_queues_lock:
                        self._streaming_queues.pop(request_id, None)
                        stream.send_started = False
                        if isinstance(end, StreamEnd):
                            end.send_started = False
                    if error.__cause__ is not None:
                        error = error.__cause__
                self._end_stream(request_id, stream, error)
            finally:
                with self._call_lock:
                    self._sending_tasks.discard(task)

        send_future = None
        try:
            with self._call_lock:
                if self._closed or self._reader_error is not None:
                    raise RPCCancelled(
                        "RPC reader unavailable") from self._reader_error
                send_future = asyncio.run_coroutine_threadsafe(
                    send(), self._loop)
            # Read streaming responses
            while True:
                if timeout is None:
                    response = await queue.get()
                else:
                    try:
                        response = await asyncio.wait_for(queue.get(),
                                                          timeout=timeout)
                    except asyncio.TimeoutError as error:
                        raise RPCTimeout(
                            f"Streaming request '{name}' timed out after {timeout}s"
                        ) from error

                if logger_debug_enabled():
                    logger_debug(
                        f"[client] [{datetime.now().isoformat()}] RPC Client _call_streaming received [{response.stream_status}] response",
                        color="green")

                if response.stream_status == 'start':
                    # Start of stream
                    continue
                elif response.stream_status == 'data':
                    yield response.result
                    stream.consumed += 1
                elif response.stream_status == 'end':
                    # End of stream
                    break
                elif response.stream_status == 'error':
                    # Error in stream
                    if response.error is not None:
                        raise response.error
                    else:
                        raise RPCStreamingError("Unknown streaming error")

        finally:
            if send_future is not None:
                send_future.cancel()
            with self._streaming_queues_lock:
                stream.queue = None
                if (end is None or stream.wire_done or not stream.send_started
                        or self._reader_error is not None):
                    self._streaming_queues.pop(request_id, None)
            if isinstance(end, StreamEnd):
                # A failed notification can leave data in the queue. Only
                # the consumer releases unread batches after it detaches.
                while not queue.empty():
                    item = queue.unsafe_get()
                    if item.stream_status == 'data':
                        end.discard(item.result)

    @staticmethod
    def _end_stream(request_id: str, stream: _ResponseStream,
                    error: BaseException) -> None:
        """Enqueue a local failure on the reader loop, without claiming wire receipt."""
        queue = stream.queue
        if stream.terminal or queue is None:
            return
        stream.terminal = True
        try:
            _put_stream_response(
                queue,
                RPCResponse(request_id,
                            result=None,
                            error=error,
                            is_streaming=True,
                            stream_status='error'))
        except Exception:
            # A failed notification must not strand the remaining consumers.
            if logger_debug_enabled():
                logger_debug(
                    f"[client] Failed to broadcast streaming error for {request_id}"
                )

    def _broadcast_streaming_error(self, exc: Exception):
        with self._streaming_queues_lock:
            streams = list(self._streaming_queues.items())
            # Keep the backlog visible until the consumer finishes dispatch.
            for request_id, stream in streams:
                if stream.queue is None:
                    self._streaming_queues.pop(request_id)
        for request_id, stream in streams:
            self._end_stream(request_id, stream, copy.copy(exc))

    def _cancel_stream(self, end: StreamEnd, error: Exception) -> None:
        """Order the local error after received frames. Keep unary RPCs open."""

        def cancel() -> None:
            with self._streaming_queues_lock:
                # The consumer may still be starting when the deadline expires.
                if end.is_set():
                    return
                end.cancel_error = error
                for request_id, stream in self._streaming_queues.items():
                    if stream.end is end:
                        break
                else:
                    return
            self._end_stream(request_id, stream, error)

        for attempt in range(2):
            try:
                self._loop.call_soon_threadsafe(cancel)
                return
            except (RuntimeError, MemoryError):
                if self._loop.is_closed():
                    # The loop finalizer has already notified its consumers.
                    return
                if attempt:
                    raise

    def get_server_attr(self, name: str):
        """ Get the attribute of the RPC server.
        This is mainly used for testing. """
        return self._rpc_get_attr(name).remote()

    def __getattr__(self, name):
        """
        Magically handles calls to non-existent methods.
        Returns a callable that when invoked returns a RemoteCall instance.

        This enables the new syntax:
            client.method(args).remote()
            await client.method(args).remote_async()
            client.method(args).remote_future()
            async for x in client.method(args).remote_streaming()
        """
        logger_debug(
            f"[client] [{datetime.now().isoformat()}] RPC Client getting attribute: {name}"
        )

        def method_caller(*args, **kwargs):
            return RemoteCall(self, name, *args, **kwargs)

        return method_caller

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
