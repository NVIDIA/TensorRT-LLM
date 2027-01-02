# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import concurrent.futures
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Coroutine, Dict, Optional

import zmq

from tensorrt_llm._utils import (customized_gc_thresholds, nvtx_mark_debug,
                                 nvtx_range_debug)

from ...llmapi.utils import (AsyncQueue, _SyncQueue, logger_debug,
                             logger_debug_enabled)
from ...logger import logger
from ..ipc import ZeroMqQueue
from .rpc_common import (RPCCancelled, RPCParams, RPCRequest, RPCResponse,
                         RPCStreamingError, RPCTimeout)

_CLOSE_CHECK_INTERVAL_SECONDS = 0.5


class RemoteCall:
    """Helper class to enable chained remote call syntax like client.method().remote()"""

    def __init__(self, client: 'RPCClient', method_name: str, *args, **kwargs):
        self.client = client
        self.method_name = method_name
        self.args = args
        self.kwargs = kwargs

    def _prepare_and_call(self, timeout: Optional[float], need_response: bool,
                          mode: str, call_method: str) -> Any:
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
        self.kwargs["__rpc_params"] = rpc_params
        client_method = getattr(self.client, call_method)
        return client_method(self.method_name, *self.args, **self.kwargs)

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

    def remote_streaming(self,
                         timeout: Optional[float] = None) -> AsyncIterator[Any]:
        """Remote call for streaming results."""
        # Streaming always needs a response
        return self._prepare_and_call(timeout, True, "async", "_call_streaming")


class RPCClient:
    """
    An RPC Client that connects to the RPCServer.
    """

    _terminal_error: Callable[[], Exception] | None = None
    _call_error: Callable[[str], Exception | None] | None = None
    _CLOSE_TIMEOUT_SECONDS = 2.0
    _closing: bool = False
    _closed: bool = False
    _close_future: Optional[concurrent.futures.Future] = None
    _loop: Optional[asyncio.AbstractEventLoop] = None
    _loop_thread: Optional[threading.Thread] = None
    _is_finalizing = staticmethod(sys.is_finalizing)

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

        self._client_socket = ZeroMqQueue(address=(address, hmac_key),
                                          is_server=False,
                                          is_async=True,
                                          use_hmac_encryption=True,
                                          socket_type=socket_type,
                                          name="rpc_client")
        self._pending_futures = {}
        self._sending_tasks: set[asyncio.Task[Any]] = set()
        # map request_id to the queue for streaming responses
        self._streaming_queues: Dict[str, AsyncQueue] = {}
        self._streaming_queues_lock = threading.RLock(
        )  # Protect cross-thread access
        self._reader_task = None
        self._worker_context = threading.local()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="rpc_client_worker",
            initializer=self._initialize_worker)

        self._server_stopped = False
        self._closing = False
        self._closed = False
        self._close_future = None
        self._call_lock = threading.Lock()
        self._loop = None
        self._loop_thread = None
        self._reader_asyncio_task = None  # Track the asyncio task for proper cancellation
        try:
            # Eagerly create the background event loop so that all subsequent
            # RPC calls (sync or streaming) can assume it exists.  This removes a
            # race between the first streaming call (which previously created the
            # loop lazily) and immediate fire-and-forget calls like `submit()`.
            self._ensure_event_loop()
            # Connect before starting the response reader or accepting calls.
            self._client_socket.setup_lazily()
            self._start_response_reader_eagerly()
        except Exception:
            try:
                self.close()
            except Exception as cleanup_error:
                # Preserve the initialization failure even if cleanup also fails.
                logger.warning(
                    f"RPC client initialization cleanup failed: {cleanup_error}"
                )
            raise

        logger_debug(
            f"[client] RPC Client initialized. Connected to {self._address}")

    def _on_worker_error(self, error: Callable[[], Exception]) -> None:
        """Reject new RPCs and wake callers when the remote worker exits."""
        with self._call_lock:
            if self._terminal_error is not None or self._closed:
                return
            self._terminal_error = error
            sending = tuple(self._sending_tasks)

        def cancel_send(task: asyncio.Task) -> None:
            # The caller can continue using its task after the send returns.
            if task in self._sending_tasks:
                task.cancel()

        for task in sending:
            self._notify_loop(task.get_loop(), cancel_send, task)
        self._fail_pending_futures(error())
        self._broadcast_streaming_error(error())

    @staticmethod
    def _notify_loop(loop: asyncio.AbstractEventLoop, callback: Callable, *args:
                     Any) -> None:
        try:
            loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            # A remote_async caller may have closed its own event loop.
            if not loop.is_closed():
                raise

    def shutdown_server(self):
        """Shutdown the server."""
        if self._server_stopped:
            return

        self._rpc_shutdown().remote()

        self._server_stopped = True

    def _initialize_worker(self) -> None:
        self._worker_context.owned = True

    def _is_closing(self) -> bool:
        return self._closing or self._closed

    def _schedule_on_loop(
            self, coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future:
        """Reject if closing; otherwise schedule ``coro`` on the owned loop."""
        with self._call_lock:
            if self._terminal_error is not None:
                coro.close()
                raise self._terminal_error()
            if self._is_closing():
                coro.close()
                raise RPCCancelled("RPC client closed")
            if self._loop is None or not self._loop.is_running():
                coro.close()
                raise RPCCancelled("RPC client closed")
            return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def close(self) -> None:
        """Close owned I/O, event loop, and pool workers with a bounded wait.

        Follows the warn-and-continue teardown contract: if cleanup overruns
        ``_CLOSE_TIMEOUT_SECONDS`` or runs during interpreter finalization,
        ``close()`` logs a warning, marks the socket ``abandon_on_del()`` while
        the loop thread still owns it, and leaves ``_closed`` as ``False`` so a
        later ``close()`` call can wait for completion. Calling ``close()`` from
        an owned loop or worker pool thread initiates shutdown and raises
        ``RuntimeError`` so an external caller can retry to finish waiting. New
        RPC calls remain rejected once closing starts.
        """
        if self._closed:
            return
        if self._is_finalizing():
            logger.warning(
                "RPC client cleanup skipped during interpreter finalization")
            return
        deadline = time.monotonic() + self._CLOSE_TIMEOUT_SECONDS
        with self._call_lock:
            if self._closed:
                return
            self._closing = True
            if ((self._close_future is None or
                 (self._close_future.done()
                  and self._close_future.exception() is not None))
                    and self._loop is not None and self._loop.is_running()):
                self._close_future = asyncio.run_coroutine_threadsafe(
                    self._close_on_loop(), self._loop)
            close_future = self._close_future

        if (threading.current_thread() is self._loop_thread
                or getattr(self._worker_context, "owned", False)):
            raise RuntimeError(
                "RPCClient.close() must be called from an external thread; "
                "retry close() outside owned loop or worker callbacks.")

        if close_future is not None:
            try:
                close_future.result(timeout=max(0.0, deadline -
                                                time.monotonic()))
            except concurrent.futures.TimeoutError:
                if not close_future.done():
                    if self._client_socket is not None:
                        self._client_socket.abandon_on_del()
                    logger.warning(
                        "RPC client is still closing; retry close() to wait for completion"
                    )
                    return
                close_future.result(timeout=0)

        if self._loop_thread is not None:
            self._loop_thread.join(timeout=max(0.0, deadline -
                                               time.monotonic()))
            if self._loop_thread.is_alive():
                if self._client_socket is not None:
                    self._client_socket.abandon_on_del()
                logger.warning(
                    "RPC client event loop thread did not exit within timeout; "
                    "retry close() to wait for completion")
                return
            with self._call_lock:
                close_future = self._close_future
            if close_future is None and self._client_socket is not None:
                self._client_socket.close()
        else:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            if self._client_socket is not None:
                self._client_socket.close()

        with self._call_lock:
            self._closed = True
        logger_debug("[client] RPC Client closed")

    async def _close_on_loop(self) -> None:
        """Drain socket users on their owner loop before releasing the socket."""
        self._broadcast_streaming_error(RPCCancelled("RPC client closed"))
        with self._call_lock:
            sending = tuple(self._sending_tasks)
        for task in sending:
            task.cancel()
        await asyncio.gather(*sending, return_exceptions=True)

        pending = [
            future for future, _ in tuple(self._pending_futures.values())
        ]
        self._fail_pending_futures(RPCCancelled("RPC client closed"))
        await asyncio.gather(*pending, return_exceptions=True)
        if self._reader_asyncio_task is not None:
            self._reader_asyncio_task.cancel()
        # All remaining tasks belong to this private loop. Regular calls finish
        # with their close error rather than losing their completion callbacks.
        tasks = asyncio.all_tasks() - {asyncio.current_task()}
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._client_socket is not None:
            self._client_socket.close()
        self._loop.call_soon(self._loop.stop)

    def _handle_streaming_response(self, response: RPCResponse):
        """Handle a streaming response by putting it in the appropriate queue.

        Args:
            response: The streaming response to handle
        """
        assert response.stream_status in [
            'start', 'data', 'end', 'error'
        ], f"Invalid stream status: {response.stream_status}"

        with self._streaming_queues_lock:
            queue = self._streaming_queues.get(response.request_id)
            if queue:
                logger_debug(
                    f"[client] [{datetime.now().isoformat()}] Found streaming queue for response: request_id={response.request_id}, "
                    f"status={response.stream_status}")
        if queue:
            # put to the sync queue, as the current event loop is
            # different from the one in call_async or call_streaming
            assert isinstance(queue, AsyncQueue)
            if logger_debug_enabled():
                logger_debug(
                    f"[client] RPC Client putting response to AsyncQueue: status={response.stream_status}, request_id={response.request_id}"
                )
            queue.sync_q.put(response)
            # Clean up if stream ended
            if response.stream_status in ['end', 'error']:
                with self._streaming_queues_lock:
                    self._streaming_queues.pop(response.request_id, None)

    def _handle_regular_response(self, response: RPCResponse):
        """Handle a regular (non-streaming) response by setting the future result.

        Args:
            response: The response to handle
        """
        if future_info := self._pending_futures.get(response.request_id):
            future, target_loop = future_info

            if not future.done():

                def safe_set_result():
                    """Safely set result on future, handling race conditions."""
                    try:
                        if not future.done():
                            if response.error is None:
                                future.set_result(response.result)
                            else:
                                future.set_exception(response.error)
                    except asyncio.InvalidStateError:
                        # Future was cancelled or completed between the check and set
                        # This is expected in high-load scenarios, just log and continue
                        if logger_debug_enabled():
                            logger_debug(
                                f"[client] Future already done for request_id: {response.request_id}, skipping"
                            )

                if logger_debug_enabled():
                    if response.error is None:
                        logger_debug(
                            f"[client] Setting result for request_id: {response.request_id}"
                        )
                    else:
                        logger_debug(
                            f"[client] Setting exception for request_id: {response.request_id}"
                        )

                self._notify_loop(target_loop, safe_set_result)
        else:
            if logger_debug_enabled():
                logger_debug(
                    f"[client] No future found for request_id: {response.request_id}"
                )

        self._pending_futures.pop(response.request_id, None)

    async def _handle_reader_exception(self, exception: Exception):
        """Propagate an exception to all pending futures and streaming queues.

        Args:
            exception: The exception to propagate
        """
        logger.error(f"Exception in RPC response reader: {exception}")

        self._fail_pending_futures(exception)
        self._broadcast_streaming_error(exception)

    def _fail_pending_futures(self, exception: Exception) -> None:
        """Wake regular callers on their owning loops before RPC teardown."""
        for future, target_loop in tuple(self._pending_futures.values()):
            if not future.done():

                def safe_set_exception(f=future, exc=exception):
                    """Safely set exception on future, handling race conditions."""
                    try:
                        if not f.done():
                            f.set_exception(exc)
                    except asyncio.InvalidStateError:
                        # Future was cancelled or completed, this is fine
                        pass

                self._notify_loop(target_loop, safe_set_exception)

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
                if self._closing or (self._reader_asyncio_task
                                     and self._reader_asyncio_task.cancelled()):
                    raise asyncio.CancelledError("Reader task cancelled")
                # Otherwise continue polling
                continue

    async def _response_reader(self):
        """Task to read responses from the socket and set results on futures."""
        logger_debug("[client] Response reader started")
        self._reader_asyncio_task = asyncio.current_task()

        try:
            # Add initial delay to ensure socket is fully connected
            # This helps prevent race conditions during initialization
            await asyncio.sleep(0.1)
            logger_debug("[client] Response reader ready to process messages")

            with customized_gc_thresholds(10000):
                last_alive_log = time.time()
                while not self._closing:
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
                                await self._handle_reader_exception(e)
                                break

                            # For other errors, try to continue
                            await asyncio.sleep(
                                0.1
                            )  # Brief pause to avoid tight loop on repeated errors

        except asyncio.CancelledError:
            logger_debug("[client] Response reader cancelled")
        finally:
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

    async def _send_tracked(
        self,
        request: RPCRequest,
        *,
        pending_entry: Optional[tuple[asyncio.Future[Any],
                                      asyncio.AbstractEventLoop]] = None,
        deadline: Optional[float] = None,
        timeout_message: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Send ``request`` on the owner loop while tracked for ``close()`` cancellation."""
        task = asyncio.current_task()
        assert task is not None

        def _check_send_allowed_locked() -> None:
            if self._terminal_error is not None:
                raise self._terminal_error()
            if self._is_closing() or self._server_stopped:
                raise RPCCancelled("RPC client closed")
            if deadline is not None and time.monotonic() >= deadline:
                raise RPCTimeout(
                    timeout_message
                    or f"Request '{request.method_name}' timed out")
            if cancel_event is not None and cancel_event.is_set():
                raise RPCCancelled("RPC request cancelled")
            if (request.is_streaming
                    and request.request_id not in self._streaming_queues):
                raise RPCCancelled("Streaming request cancelled")

        def _recheck_before_send() -> None:
            with self._call_lock:
                _check_send_allowed_locked()

        with self._call_lock:
            _check_send_allowed_locked()
            # Sending can yield to the response reader. Publish the receiver
            # before the request can reach the server.
            if pending_entry is not None:
                self._pending_futures[request.request_id] = pending_entry
            self._sending_tasks.add(task)
        try:
            try:
                put_async = self._client_socket.put_async
                if getattr(put_async, "__func__",
                           None) is ZeroMqQueue.put_async:
                    await put_async(request, before_send=_recheck_before_send)
                else:
                    await put_async(request)
            except asyncio.CancelledError:
                if self._terminal_error is not None:
                    raise self._terminal_error() from None
                if self._is_closing():
                    raise RPCCancelled("RPC client closed") from None
                raise
        finally:
            with self._call_lock:
                self._sending_tasks.discard(task)

    async def _await_loop_future(
        self,
        future: concurrent.futures.Future,
        *,
        deadline: Optional[float],
        timeout_message: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> Any:
        """Await a private-loop future while bounding waits against close/timeout."""
        wrapped = asyncio.wrap_future(future)
        try:
            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if cancel_event is not None:
                            cancel_event.set()
                        future.cancel()
                        wrapped.cancel()
                        if future.done() and not future.cancelled():
                            return future.result()
                        if self._is_closing():
                            raise RPCCancelled("RPC client closed")
                        raise RPCTimeout(timeout_message)
                    wait_timeout = min(_CLOSE_CHECK_INTERVAL_SECONDS, remaining)
                else:
                    wait_timeout = _CLOSE_CHECK_INTERVAL_SECONDS
                done, _ = await asyncio.wait({wrapped}, timeout=wait_timeout)
                if done:
                    return await wrapped
                if self._is_closing():
                    if cancel_event is not None:
                        cancel_event.set()
                    future.cancel()
                    wrapped.cancel()
                    if future.done() and not future.cancelled():
                        return future.result()
                    raise RPCCancelled("RPC client closed")
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            future.cancel()
            wrapped.cancel()
            raise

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
        if self._loop is not None and asyncio.get_running_loop(
        ) is not self._loop:
            rpc_params = kwargs.get("__rpc_params")
            timeout = (rpc_params.timeout if rpc_params is not None
                       and rpc_params.timeout is not None else self._timeout)
            deadline = (time.monotonic() +
                        timeout) if timeout is not None else None
            cancel_event = threading.Event()
            kwargs = dict(kwargs)
            kwargs["_rpc_cancel_event"] = cancel_event
            if deadline is not None:
                kwargs["_rpc_deadline"] = deadline
            result = self._schedule_on_loop(
                self._call_async(method_name, *args, **kwargs))
            return await self._await_loop_future(
                result,
                deadline=deadline,
                timeout_message=(
                    f"Request '{method_name}' timed out after {timeout}s"),
                cancel_event=cancel_event,
            )

        if logger_debug_enabled():
            logger_debug(
                f"[client] [{datetime.now().isoformat()}] RPC client calling method: {method_name}"
            )
        nvtx_mark_debug(f"RPC.async.{method_name}",
                        color="yellow",
                        category="RPC")
        if self._is_closing() or self._server_stopped:
            raise RPCCancelled("Server is shutting down, request cancelled")

        rpc_params = kwargs.pop("__rpc_params", RPCParams())
        monotonic_deadline = kwargs.pop("_rpc_deadline", None)
        cancel_event = kwargs.pop("_rpc_cancel_event", None)
        need_response = rpc_params.need_response
        timeout = rpc_params.timeout if rpc_params.timeout is not None else self._timeout

        request_id = uuid.uuid4().hex
        request = RPCRequest(request_id,
                             method_name=method_name,
                             args=args,
                             kwargs=kwargs,
                             need_response=need_response,
                             timeout=timeout if need_response else None)
        loop = asyncio.get_running_loop()
        future = loop.create_future() if need_response else None
        pending_entry = (future, loop) if future is not None else None

        try:
            if monotonic_deadline is not None:
                send_timeout = max(0.0, monotonic_deadline - time.monotonic())
                deadline = loop.time() + send_timeout
            elif timeout is not None:
                send_timeout = timeout
                deadline = loop.time() + timeout
            else:
                send_timeout = None
                deadline = None
            if send_timeout is None:
                await self._send_tracked(
                    request,
                    pending_entry=pending_entry,
                    cancel_event=cancel_event,
                )
            else:
                if send_timeout <= 0.0:
                    if self._is_closing():
                        raise RPCCancelled("RPC client closed")
                    raise RPCTimeout(
                        f"Request '{method_name}' timed out after {timeout}s")
                send_monotonic_deadline = (monotonic_deadline
                                           if monotonic_deadline is not None
                                           else time.monotonic() + send_timeout)
                send_task = asyncio.create_task(
                    self._send_tracked(
                        request,
                        pending_entry=pending_entry,
                        deadline=send_monotonic_deadline,
                        timeout_message=(
                            f"Request '{method_name}' timed out after {timeout}s"
                        ),
                        cancel_event=cancel_event,
                    ))
                try:
                    done, _ = await asyncio.wait({send_task},
                                                 timeout=send_timeout)
                    if not done:
                        send_task.cancel()
                        try:
                            await send_task
                        except (asyncio.CancelledError, RPCCancelled):
                            pass
                        if self._is_closing():
                            raise RPCCancelled("RPC client closed")
                        raise RPCTimeout(
                            f"Request '{method_name}' timed out after {timeout}s"
                        )
                    await send_task
                except BaseException:
                    if not send_task.done():
                        send_task.cancel()
                    try:
                        await send_task
                    except BaseException:
                        pass
                    raise
            if logger_debug_enabled():
                logger_debug(f"[client] RPC Client sent request: {request}")
            with self._call_lock:
                if self._terminal_error is not None:
                    raise self._terminal_error()
                if self._is_closing():
                    raise RPCCancelled("RPC client closed")
            if not need_response:
                return None
            assert future is not None
            try:
                if deadline is None:
                    return await future
                remaining = max(0.0, deadline - loop.time())
                return await asyncio.wait_for(future, remaining)
            except RPCCancelled:
                self._server_stopped = True
                raise
            except asyncio.TimeoutError:
                raise RPCTimeout(
                    f"Request '{method_name}' timed out after {timeout}s")
        finally:
            self._pending_futures.pop(request_id, None)
            if future is not None:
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
        loop_ready = threading.Event()

        def run_loop() -> None:
            asyncio.set_event_loop(self._loop)

            def _on_loop_start() -> None:
                loop_ready.set()
                with self._call_lock:
                    if (self._closing and not self._closed
                            and self._close_future is None):
                        self._close_future = asyncio.run_coroutine_threadsafe(
                            self._close_on_loop(), self._loop)

            self._loop.call_soon(_on_loop_start)
            try:
                self._loop.run_forever()
            finally:
                loop_ready.set()
                try:
                    self._loop.run_until_complete(
                        self._loop.shutdown_asyncgens())
                    self._loop.run_until_complete(
                        self._loop.shutdown_default_executor())
                finally:
                    self._loop.close()
                    # Only this owner thread waits for pool callbacks. External
                    # close callers bound their wait by joining this thread.
                    self._executor.shutdown(wait=True)

        self._loop_thread = threading.Thread(target=run_loop,
                                             daemon=True,
                                             name="rpc_client_loop")
        self._loop_thread.start()

        if not loop_ready.wait(timeout=5.0):
            raise RuntimeError(
                "RPC client event loop failed to start within 5.0s")

    def _call_sync(self, method_name, *args, **kwargs):
        """Synchronous version of RPC call."""
        if logger_debug_enabled():
            logger_debug(f"[client] RPC Client calling method: {method_name}")
        nvtx_mark_debug(f"RPC.sync.{method_name}",
                        color="green",
                        category="RPC")
        check_error = self._call_error
        if check_error and (error := check_error(method_name)):
            raise error
        rpc_params = kwargs.get("__rpc_params")
        timeout = (rpc_params.timeout if rpc_params is not None
                   and rpc_params.timeout is not None else self._timeout)
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        cancel_event = threading.Event()
        kwargs = dict(kwargs)
        kwargs["_rpc_cancel_event"] = cancel_event
        if deadline is not None:
            kwargs["_rpc_deadline"] = deadline
        future = self._schedule_on_loop(
            self._call_async(method_name, *args, **kwargs))
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    cancel_event.set()
                    future.cancel()
                    if future.done() and not future.cancelled():
                        return future.result()
                    if self._is_closing():
                        raise RPCCancelled("RPC client closed")
                    raise RPCTimeout(
                        f"Request '{method_name}' timed out after {timeout}s")
                wait_timeout = min(_CLOSE_CHECK_INTERVAL_SECONDS, remaining)
            else:
                wait_timeout = _CLOSE_CHECK_INTERVAL_SECONDS
            try:
                return future.result(timeout=wait_timeout)
            except concurrent.futures.TimeoutError:
                if future.done() and not future.cancelled():
                    return future.result()
                if check_error and (error := check_error(method_name)):
                    cancel_event.set()
                    future.cancel()
                    raise error
                if deadline is not None and time.monotonic() >= deadline:
                    cancel_event.set()
                    future.cancel()
                    if future.done() and not future.cancelled():
                        return future.result()
                    if self._is_closing():
                        raise RPCCancelled("RPC client closed")
                    raise RPCTimeout(
                        f"Request '{method_name}' timed out after {timeout}s")
                if self._is_closing():
                    cancel_event.set()
                    future.cancel()
                    if future.done() and not future.cancelled():
                        return future.result()
                    raise RPCCancelled("RPC client closed")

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

        with self._call_lock:
            if self._is_closing():
                raise RPCCancelled("RPC client closed")
            return self._executor.submit(self._call_sync, name, *args, **kwargs)

    async def _call_streaming(self, name: str, *args,
                              **kwargs) -> AsyncIterator[Any]:
        """
        Call a remote async generator method and get streaming results.

        Implementation note: The outgoing request is sent on the RPCClient’s
        private event-loop to obey the single-loop rule.  The returned items
        are yielded in the caller’s loop via AsyncQueue, which is thread-safe.
        """
        nvtx_mark_debug(f"RPC.streaming.{name}", color="red", category="RPC")

        if self._is_closing() or self._server_stopped:
            raise RPCCancelled("Server is shutting down, request cancelled")
        rpc_params = kwargs.pop("__rpc_params", RPCParams())
        timeout = rpc_params.timeout if rpc_params.timeout is not None else self._timeout

        request_id = uuid.uuid4().hex
        # Use AsyncQueue to ensure proper cross-thread communication
        queue = AsyncQueue()
        # Recreate sync_q with the current running loop for proper cross-thread communication
        queue._sync_q = _SyncQueue(queue, asyncio.get_running_loop())

        # Register queue with lock to ensure thread-safe access
        with self._streaming_queues_lock:
            if self._is_closing():
                raise RPCCancelled("RPC client closed")
            self._streaming_queues[request_id] = queue

        # Build the RPCRequest object here – it's pickle-able and small – but
        # *do not* touch the ZeroMQ socket from this (caller) event-loop.
        request = RPCRequest(request_id,
                             method_name=name,
                             args=args,
                             kwargs=kwargs,
                             need_response=True,
                             timeout=timeout,
                             is_streaming=True)

        send_cancel_event = threading.Event()

        # Send the request on the RPCClient's dedicated loop to guarantee that
        # **all** socket I/O happens from exactly one thread / loop.
        async def _send_streaming_request(req: RPCRequest,
                                          deadline: Optional[float]):
            """Private helper executed in the client loop to put the request."""
            if self._is_closing() or self._server_stopped:
                raise RPCCancelled("RPC client closed")
            logger_debug(
                f"[client] [{datetime.now().isoformat()}] Sending streaming request: {req.method_name}, request_id={req.request_id}"
            )
            if deadline is None:
                await self._send_tracked(req, cancel_event=send_cancel_event)
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RPCTimeout(
                        f"Streaming request '{req.method_name}' timed out after {timeout}s"
                    )
                send_task = asyncio.create_task(
                    self._send_tracked(
                        req,
                        deadline=deadline,
                        timeout_message=
                        (f"Streaming request '{req.method_name}' timed out after {timeout}s"
                         ),
                        cancel_event=send_cancel_event,
                    ))
                try:
                    done, _ = await asyncio.wait({send_task}, timeout=remaining)
                    if not done:
                        send_task.cancel()
                        try:
                            await send_task
                        except (asyncio.CancelledError, RPCCancelled):
                            pass
                        if self._is_closing() or self._server_stopped:
                            raise RPCCancelled("RPC client closed")
                        raise RPCTimeout(
                            f"Streaming request '{req.method_name}' timed out after {timeout}s"
                        )
                    await send_task
                except BaseException:
                    if not send_task.done():
                        send_task.cancel()
                    try:
                        await send_task
                    except BaseException:
                        pass
                    raise
            logger_debug(
                f"[client][{datetime.now().isoformat()}] Streaming request sent successfully: {req.method_name}, request_id={req.request_id}"
            )

        send_future = None
        send_deadline = (time.monotonic() +
                         timeout) if timeout is not None else None
        try:
            send_future = self._schedule_on_loop(
                _send_streaming_request(request, send_deadline))
            await self._await_loop_future(
                send_future,
                deadline=send_deadline,
                timeout_message=(
                    f"Streaming request '{name}' timed out after {timeout}s"),
                cancel_event=send_cancel_event,
            )
            if self._is_closing():
                raise RPCCancelled("RPC client closed")
            logger_debug(
                f"[client] [{datetime.now().isoformat()}] Starting to read streaming responses for request_id={request_id}"
            )
            # Read streaming responses
            while True:
                if timeout is None:
                    response = await queue.get()
                else:
                    response = await asyncio.wait_for(queue.get(),
                                                      timeout=timeout)

                if logger_debug_enabled():
                    logger_debug(
                        f"[client] [{datetime.now().isoformat()}] RPC Client _call_streaming received [{response.stream_status}] response",
                        color="green")

                if response.stream_status == 'start':
                    # Start of stream
                    continue
                elif response.stream_status == 'data':
                    yield response.result
                elif response.stream_status == 'end':
                    # End of stream
                    break
                elif response.stream_status == 'error':
                    # Error in stream
                    if response.error:
                        raise response.error
                    else:
                        raise RPCStreamingError("Unknown streaming error")

        except asyncio.TimeoutError:
            raise RPCTimeout(
                f"Streaming request '{name}' timed out after {timeout}s")
        finally:
            if send_future is not None:
                send_future.cancel()
            # Clean up
            with self._streaming_queues_lock:
                self._streaming_queues.pop(request_id, None)

    def _broadcast_streaming_error(self, exc: Exception):
        """Send an error response to all pending streaming queues so that
        any coroutines blocked in _call_streaming can exit promptly.

        Args:
            exc: The exception instance to propagate downstream.
        """
        # Iterate over a copy because callbacks may mutate the dict
        with self._streaming_queues_lock:
            streaming_items = list(self._streaming_queues.items())
        for request_id, queue in streaming_items:
            if not isinstance(queue, AsyncQueue):
                continue
            try:
                # Use the underlying sync_q to ensure cross-thread delivery
                queue.sync_q.put(
                    RPCResponse(
                        request_id,
                        result=None,
                        error=exc,
                        is_streaming=True,
                        chunk_index=0,
                        stream_status='error',
                    ))
            except Exception:
                # Best-effort; log and continue
                if logger_debug_enabled():
                    logger_debug(
                        f"[client] [{datetime.now().isoformat()}] Failed to broadcast streaming error for {request_id}"
                    )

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
