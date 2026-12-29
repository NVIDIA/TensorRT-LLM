# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
import os
import pickle  # nosec B403
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

import zmq

from ...llmapi.utils import logger_debug, logger_debug_enabled
from ...logger import logger
from ..ipc import IpcSendState, ZeroMqQueue
from .rpc_common import (RPCCancelled, RPCError, RPCRequest, RPCResponse,
                         RPCStreamingError, RPCTimeout)

_QueuedRequest = RPCRequest | tuple[RPCRequest, Callable[[], None]]


def _error_message(error: BaseException) -> str:
    try:
        # A custom exception can return a str subclass with unpicklable state.
        return str.__str__(str(error))
    except (Exception, asyncio.CancelledError):
        return type(error).__name__


def _restore_cause(data: bytes, message: str) -> Exception:
    """Decode the cause separately so a broken constructor cannot lose the reply."""
    # Only trusted peers may hold the RPC key. ZeroMqQueue authenticates
    # the entire reply before decoding it, including these nested bytes.
    try:
        error = pickle.loads(data)  # nosec B301
        if isinstance(error, Exception):
            return error
    except (Exception, asyncio.CancelledError):
        pass
    return RuntimeError(message)


class _WireCause(Exception):
    """Preserve the original exception's pickle state inside the RPC error."""

    def __init__(self, error: Exception, message: str) -> None:
        super().__init__(message)
        self.error = error

    def __reduce__(self) -> tuple:
        try:
            data = pickle.dumps(self.error, protocol=pickle.HIGHEST_PROTOCOL)
        except (Exception, asyncio.CancelledError):
            return RuntimeError, self.args
        return _restore_cause, (data, self.args[0])


def _handler_error(error: Exception, wrapper: type[RPCError]) -> RPCError:
    message = _error_message(error)
    if isinstance(error, RPCCancelled):
        cause = error.cause
        return RPCCancelled(message,
                            cause=None if cause is None else _WireCause(
                                cause, _error_message(cause)),
                            traceback=traceback.format_exc())
    return wrapper(message,
                   cause=_WireCause(error, message),
                   traceback=traceback.format_exc())


class _ResponseSocket(ZeroMqQueue):

    def _prepare_async_data(self, obj: Any) -> bytes | None:
        try:
            return super()._prepare_async_data(obj)
        except asyncio.CancelledError as error:
            raise RuntimeError("RPC reply serialization cancelled") from error


class RPCServer:
    """
    An RPC Server that listens for requests and executes them concurrently.
    """

    _CONTROL_SEND_TIMEOUT = 2.0

    def __init__(self,
                 instance: Any,
                 hmac_key: Optional[bytes] = None,
                 num_workers: int = 4,
                 timeout: float = 0.5,
                 async_run_task: bool = False) -> None:
        """
        Initializes the server with an instance.

        Args:
            instance: The instance whose methods will be exposed via RPC.
            hmac_key (bytes, optional): HMAC key for encryption. Auto-generated if not provided.
            num_workers (int): Number of worker threads or worker tasks that help parallelize the task execution.
            timeout (int): Timeout for RPC calls.
            async_run_task (bool): Whether to run the task asynchronously.

        NOTE: make num_workers larger or the remote() and remote_future() may
        be blocked by the thread pool.
        """
        self._instance = instance
        self._hmac_key = hmac_key if hmac_key is not None else os.urandom(32)
        self._num_workers = num_workers
        self._address = None
        self._timeout = timeout
        self._client_socket = None

        # Asyncio components
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._main_task: Optional[asyncio.Task] = None
        self._worker_tasks: List[asyncio.Task] = []
        self._shutdown_event: Optional[asyncio.Event] = None
        self._server_thread: Optional[threading.Thread] = None

        self._stop_event: threading.Event = threading.Event(
        )  # for thread-safe shutdown

        self._num_pending_requests = 0

        self._functions: Dict[str, Callable[..., Any]] = {
            # Some built-in methods for RPC server
            "_rpc_shutdown": lambda: self.shutdown(is_remote_call=True),
            "_rpc_get_attr": lambda name: self.get_attr(name),
        }

        if async_run_task:
            self._executor = ThreadPoolExecutor(
                max_workers=num_workers, thread_name_prefix="rpc_server_worker")
        else:
            self._executor = None

        self.register_instance(instance)
        # A control operation can outlive its caller's deadline. Its completion
        # and the outcome of its reply determine when the rank task can exit.
        self._control_methods = getattr(instance, "_rpc_control_methods", {})
        self._functions.update(self._control_methods)
        # A separate receiver cannot start shutdown when synchronous polls
        # occupy the last worker in the ordinary (or loop default) executor.
        self._control_executor = None
        if self._control_methods:
            self._control_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rpc_server_control")
        self._requests: asyncio.Queue[_QueuedRequest] | None = None
        self._stream_disposers = getattr(instance, "_rpc_stream_disposers", {})
        self._request_disposers = getattr(instance, "_rpc_request_disposers",
                                          {})
        self._compact_request = getattr(instance, "_rpc_compact_request", None)
        self._prepare: asyncio.Task[None] | None = None
        self._can_receive = asyncio.Event()
        self._replies: set[asyncio.Task] = set()

        logger_debug(
            f"[server] RPCServer initialized with {num_workers} workers.",
            color="green")

    @property
    def address(self) -> str:
        assert self._client_socket is not None, "Client socket is not bound"
        return self._client_socket.address[0]

    def __enter__(self) -> 'RPCServer':
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.shutdown()

    @property
    def hmac_key(self) -> bytes:
        return self._hmac_key

    def bind(self, address: str = "tcp://*:5555") -> None:
        """
        Bind the server to the specified address.

        Args:
            address (str): The ZMQ address to bind the client-facing socket.
        """
        self._address = address

        # Check if PAIR mode is enabled via environment variable
        use_pair_mode = os.environ.get('TLLM_LLMAPI_ZMQ_PAIR', '0') != '0'
        socket_type = zmq.PAIR if use_pair_mode else zmq.ROUTER

        if use_pair_mode:
            logger_debug(
                "[server] Using zmq.PAIR socket type for RPC communication")

        self._client_socket = _ResponseSocket(
            address=(address, self._hmac_key),
            is_server=True,
            is_async=True,
            use_hmac_encryption=True,
            socket_type=socket_type,
            socket_options=None if use_pair_mode else {zmq.ROUTER_MANDATORY: 1},
            name="rpc_server")
        logger.info(f"RPCServer is bound to {self._address}")

    def shutdown(self, is_remote_call: bool = False) -> None:
        """Internal method to trigger server shutdown.

        Args:
            is_remote_call: Whether the shutdown is called by a remote call.
                This should be True when client.server_shutdown() is called.
        """
        # The remote handler only requests a stop. The local owner still
        # needs to join the receiver and close the socket.
        if self._stop_event.is_set():
            return
        if not is_remote_call:
            self._stop_event.set()

        event, loop = self._shutdown_event, self._loop
        if event is not None and loop is not None:

            def stop() -> None:
                if not event.is_set():
                    event.set()
                # A remote stop may still be waiting to send its reply.
                if not is_remote_call and self._main_task is not None:
                    self._main_task.cancel()

            try:
                loop.call_soon_threadsafe(stop)
            except RuntimeError:
                if not loop.is_closed():
                    raise

        if is_remote_call:
            return
        if self._server_thread:
            self._server_thread.join()
            self._server_thread = None
        if self._control_executor:
            self._control_executor.shutdown(wait=False)
            self._control_executor = None
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None
        if self._client_socket:
            self._client_socket.close()

    def register_function(self,
                          func: Callable[..., Any],
                          name: Optional[str] = None) -> None:
        """Exposes a single function to clients.

        Args:
            func: The function to register.
            name: The name of the function. If not provided, the name of the function will be used.
        """
        fname = name or func.__name__
        if fname in self._functions:
            logger.warning(
                f"Function '{fname}' is already registered. Overwriting.")
        self._functions[fname] = func
        logger_debug(f"[server] Registered function: {fname}")

    def register_instance(self, instance: Any) -> None:
        """Exposes all public methods of a class instance.

        Args:
            instance: The instance to register.
        """
        logger_debug(
            f"[server] Registering instance of class: {instance.__class__.__name__}"
        )
        for name in dir(instance):
            if not name.startswith('_'):
                attr = getattr(instance, name)
                if callable(attr):
                    self.register_function(attr, name)

    def get_attr(self, name: str) -> Any:
        """ Get the attribute of the RPC server.

        Args:
            name: The name of the attribute to get.
        """
        return getattr(self, name)

    @staticmethod
    def _unpack(item: _QueuedRequest) -> RPCRequest:
        if isinstance(item, tuple):
            req, restore = item
            restore()
            return req
        return item

    def _discard_request(self, req: RPCRequest) -> None:
        """Release transferred inputs only if the handler never started."""
        discard = self._request_disposers.get(req.method_name)
        if discard is not None:
            try:
                discard(*req.args, **req.kwargs)
            except Exception as error:
                logger.error(f"Failed to discard RPC {req.request_id}: {error}")

    async def _drain_pending_requests(self) -> None:
        """Bound cancellation replies independently of local input disposal."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._CONTROL_SEND_TIMEOUT
        try:
            while loop.time() < deadline:
                if self._requests is not None and not self._requests.empty():
                    req = self._unpack(self._requests.get_nowait())
                elif self._client_socket is not None:
                    req, routing_id = await self._client_socket.get_async_noblock(
                        return_identity=True,
                        timeout=min(0.5, deadline - loop.time()))
                    req.routing_id = routing_id
                else:
                    break
                self._discard_request(req)
                if req.need_response:
                    await asyncio.wait_for(self._send_shutdown_response(req),
                                           timeout=deadline - loop.time())
        except asyncio.TimeoutError:
            pass
        except Exception as error:
            logger.debug(f"Error draining request: {error}")
        finally:
            if self._requests is not None:
                while not self._requests.empty():
                    self._discard_request(
                        self._unpack(self._requests.get_nowait()))

    async def _run_server(self) -> None:
        """Main server loop that handles incoming requests directly."""
        assert self._client_socket is not None, "Client socket is not bound"

        logger_debug("[server] RPC Server main loop started")

        if self._control_methods:
            # Keep one receiver available for lifecycle operations even when
            # all ordinary handlers are waiting for data or a writable socket.
            self._requests = asyncio.Queue()
            self._worker_tasks.append(
                asyncio.create_task(self._process_requests(control_only=True)))

        for _ in range(self._num_workers):
            task = asyncio.create_task(self._process_requests())
            self._worker_tasks.append(task)

        try:
            # Wait for all worker tasks to complete
            await asyncio.gather(*self._worker_tasks)
        except asyncio.CancelledError:
            logger_debug("[server] RPC Server main loop cancelled")
            # Cancel all worker tasks
            for task in self._worker_tasks:
                if not task.done():
                    task.cancel()
            # Wait for all tasks to finish cancellation
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        except Exception as e:
            logger.error(f"RPC Server main loop error: {e}")
            logger.error(traceback.format_exc())
        finally:
            logger_debug("[server] RPC Server main loop exiting")

    async def _send_error_response(self, req: RPCRequest,
                                   error: RPCError) -> None:
        """Send a terminal error to one client without interrupting other requests."""
        if req.need_response:
            await self._send_response(
                req,
                RPCResponse(req.request_id,
                            result=None,
                            error=error,
                            is_streaming=req.is_streaming,
                            stream_status="error"))

    async def _send_shutdown_response(self,
                                      req: RPCRequest,
                                      *,
                                      chunk_index: int = 0) -> None:
        if not req.need_response:
            return
        message = ("Server is shutting down, streaming cancelled"
                   if req.is_streaming else
                   "Server is shutting down, request cancelled")
        response = RPCResponse(req.request_id,
                               result=None,
                               error=RPCCancelled(message),
                               is_streaming=req.is_streaming,
                               chunk_index=chunk_index,
                               stream_status="error",
                               server_stopped=True)
        await self._send_response(req, response)

    def _queue_request(self, req: RPCRequest) -> None:
        assert self._requests is not None
        if self._compact_request is not None and not self._requests.empty():
            restore = self._compact_request(req)
            if restore is not None:
                self._requests.put_nowait((req, restore))
                return
        self._requests.put_nowait(req)

    async def _process_requests(self, *, control_only: bool = False) -> None:
        """Keep the receiver available when all ordinary handlers are busy."""
        assert self._client_socket is not None
        while not self._shutdown_event.is_set():
            try:
                if self._requests is not None and not control_only:
                    # Do not cancel a separate get task after it takes ownership.
                    req = self._unpack(await self._requests.get())
                    self._can_receive.set()
                else:
                    prepare = self._prepare
                    if control_only and prepare is not None and not prepare.done(
                    ):
                        assert self._requests is not None
                        # During prepare, read only while the ordinary queue is empty.
                        if not self._requests.empty():
                            self._can_receive.clear()
                            await self._can_receive.wait()
                    req, routing_id = await self._client_socket.get_async_noblock(
                        return_identity=True)
                    req.routing_id = routing_id
            except asyncio.TimeoutError:
                continue
            except Exception as error:
                if self._shutdown_event.is_set():
                    break
                logger.error(f"RPC worker caught an exception: {error}")
                logger.error(traceback.format_exc())
                continue

            if control_only:
                assert self._requests is not None
                if req.method_name not in self._control_methods and req.method_name != "_rpc_shutdown":
                    self._queue_request(req)
                    del req
                    # A ready socket can return without suspending.
                    await asyncio.sleep(0)
                    continue
                if self._prepare is not None:
                    # Order retry, commit and transport stop after the original reply.
                    try:
                        await asyncio.shield(self._prepare)
                    except asyncio.CancelledError:
                        self._requests.put_nowait(req)
                        raise
                    self._prepare = None
                if req.method_name == "shutdown" and req.need_response and not req.is_streaming:
                    self._prepare = asyncio.create_task(self._dispatch(req))
                    self._prepare.add_done_callback(
                        lambda _: self._can_receive.set())
                    continue
            await self._dispatch(req)
            del req

    async def _dispatch(self, req: RPCRequest) -> None:
        if self._shutdown_event.is_set():
            self._discard_request(req)
            await asyncio.wait_for(self._send_shutdown_response(req),
                                   timeout=self._CONTROL_SEND_TIMEOUT)
            return
        if logger_debug_enabled():
            logger_debug(f"[server] Worker got request: {req}", color="green")
        counted = req.method_name not in ("_rpc_shutdown", "shutdown")
        if counted:
            self._num_pending_requests += 1
        try:
            if req.method_name not in self._functions:
                self._discard_request(req)
                error = RPCStreamingError if req.is_streaming else RPCError
                await self._send_error_response(
                    req,
                    error(
                        f"Method '{req.method_name}' not found in RPC server.",
                        traceback=traceback.format_exc()))
            elif req.is_streaming:
                if inspect.isasyncgenfunction(self._functions[req.method_name]):
                    await self._process_streaming_request(req)
                else:
                    self._discard_request(req)
                    await self._send_error_response(
                        req,
                        RPCStreamingError(
                            f"Method '{req.method_name}' is not a streaming function."
                        ))
            else:
                response = await self._process_request(req)
                if req.method_name == "_rpc_shutdown" and response.error is None:
                    response.server_stopped = True
                sent = None
                if req.need_response:
                    if self._control_methods and req.method_name not in self._control_methods:
                        # A prepare failure can stop the rank while this send owns the reply.
                        reply = asyncio.create_task(
                            self._send_response(req, response))
                        self._replies.add(reply)
                        reply.add_done_callback(self._replies.discard)
                        sent = await asyncio.shield(reply)
                    else:
                        sent = await self._send_response(req, response)
                if response.server_stopped:
                    # Wake workers waiting on the ordinary queue after the acknowledgement.
                    for worker in self._worker_tasks:
                        if worker is not asyncio.current_task():
                            worker.cancel()
                if req.method_name in self._control_methods:
                    on_response = getattr(self._instance, "_on_rpc_response",
                                          None)
                    if callable(on_response):
                        on_response(req.method_name, response.error is None,
                                    sent)
        finally:
            if counted:
                self._num_pending_requests -= 1

    def _calculate_adjusted_timeout(self,
                                    req: RPCRequest,
                                    is_streaming: bool = False) -> float:
        """Calculate adjusted timeout based on pending overhead.

        Args:
            req: The RPC request
            is_streaming: Whether this is for a streaming request

        Returns:
            The adjusted timeout value
        """
        adjusted_timeout = req.timeout
        if req.creation_timestamp is not None and req.timeout is not None and req.timeout > 0:
            pending_time = time.time() - req.creation_timestamp
            adjusted_timeout = max(0.1, req.timeout -
                                   pending_time)  # Keep at least 0.1s timeout
            if pending_time > 0.1:  # Only log if significant pending time
                method_type = "streaming " if is_streaming else ""
                logger_debug(
                    f"[server] RPC Server adjusted timeout for {method_type}{req.method_name}: "
                    f"original={req.timeout}s, pending={pending_time:.3f}s, adjusted={adjusted_timeout:.3f}s"
                )
        return adjusted_timeout

    async def _process_request(self, req: RPCRequest) -> RPCResponse:
        """Run a unary request and preserve exceptions from control operations."""
        control = req.method_name in self._control_methods
        func = self._functions[req.method_name]
        if control and req.method_name == "setup_engine":
            # Only the first setup request owns the startup outcome.
            del self._functions[req.method_name]

        # Cancelling an asyncio waiter cannot prove that a pool thread
        # has not started. Claim the input in that thread before calling submit.
        claim: Future[None] | None = None
        if req.method_name in self._request_disposers:
            claim = Future()

        def invoke() -> Any:
            if claim is None or claim.set_running_or_notify_cancel():
                return func(*req.args, **req.kwargs)

        async def invoke_async() -> Any:
            if claim is None or claim.set_running_or_notify_cancel():
                return await func(*req.args, **req.kwargs)

        try:
            if req.method_name == "_rpc_shutdown":
                check = getattr(self._instance, "_check_rpc_transport_shutdown",
                                None)
                if check is not None:
                    check()
            if inspect.iscoroutinefunction(func):
                operation = invoke_async()
            else:
                pool = self._executor
                if control or (self._control_methods
                               and req.method_name == "_rpc_shutdown"):
                    pool = self._control_executor
                operation = asyncio.get_running_loop().run_in_executor(
                    pool, invoke)

            if control:
                result = await operation
            else:
                result = await asyncio.wait_for(
                    operation, timeout=self._calculate_adjusted_timeout(req))
            return RPCResponse(req.request_id, result=result)
        except Exception as error:
            if isinstance(error, asyncio.TimeoutError) and not control:
                failure = RPCTimeout(
                    f"Method '{req.method_name}' timed out after {req.timeout} seconds",
                    traceback=traceback.format_exc())
            else:
                failure = _handler_error(error, RPCError)
            return RPCResponse(req.request_id, result=None, error=failure)
        finally:
            if claim is not None and claim.cancel():
                self._discard_request(req)

    async def _process_streaming_request(self, req: RPCRequest) -> None:
        """Process a streaming request by sending multiple responses."""
        func = self._functions[req.method_name]

        chunk_index = 0
        adjusted_timeout = self._calculate_adjusted_timeout(req,
                                                            is_streaming=True)

        async def stream() -> bool:
            nonlocal chunk_index
            async for result in func(*req.args, **req.kwargs):
                if result is None or result == []:
                    continue
                if self._shutdown_event.is_set():
                    discard = self._stream_disposers.get(req.method_name)
                    if discard is not None:
                        discard(result)
                    await self._send_shutdown_response(req,
                                                       chunk_index=chunk_index)
                    return False
                if logger_debug_enabled():
                    logger_debug(
                        f"[server] RPC Server got data and ready to send result {result}"
                    )
                response = RPCResponse(req.request_id,
                                       result=result,
                                       is_streaming=True,
                                       chunk_index=chunk_index)
                if not await self._send_response(req, response):
                    return False
                chunk_index += 1
            return True

        start = RPCResponse(req.request_id,
                            result=None,
                            is_streaming=True,
                            stream_status="start")
        if not await self._send_response(req, start):
            return
        chunk_index += 1
        try:
            if adjusted_timeout is not None and adjusted_timeout > 0:
                complete = await asyncio.wait_for(stream(),
                                                  timeout=adjusted_timeout)
            else:
                complete = await stream()
            if not complete:
                return
            terminal = replace(start,
                               stream_status="end",
                               chunk_index=chunk_index)
        except Exception as error:
            if (isinstance(error, asyncio.TimeoutError)
                    and adjusted_timeout is not None and adjusted_timeout > 0):
                failure = RPCTimeout(
                    f"Streaming method '{req.method_name}' timed out",
                    traceback=traceback.format_exc())
            else:
                failure = _handler_error(error, RPCStreamingError)
            terminal = replace(start,
                               stream_status="error",
                               error=failure,
                               chunk_index=chunk_index)
        await self._send_response(req, terminal)

    async def _put_response(self, req: RPCRequest,
                            response: RPCResponse) -> None:
        if response.is_streaming and response.stream_status == "data":
            discard = self._stream_disposers.get(req.method_name)
            if discard is not None:
                pending = IpcSendState()
                try:
                    await self._client_socket.put_async(
                        response, routing_id=req.routing_id, send_state=pending)
                finally:
                    if not pending.submitted:
                        discard(response.result)
                return
        send = self._client_socket.put_async(response,
                                             routing_id=req.routing_id)
        if req.method_name in self._control_methods or req.method_name == "_rpc_shutdown":
            await asyncio.wait_for(send, timeout=self._CONTROL_SEND_TIMEOUT)
        else:
            await send

    async def _send_response(self, req: RPCRequest,
                             response: RPCResponse) -> bool | None:
        """Return True for the original reply, False for a fallback, or None if both failed."""
        try:
            await self._put_response(req, response)
            logger_debug(f"[server] Sent response for request {req.request_id}",
                         color="green")
            return True
        except Exception as e:
            error_msg = f"Failed to pickle response: {_error_message(e)}"
            if isinstance(e, (asyncio.TimeoutError, zmq.ZMQError)):
                error_msg = f"Failed to send response: {type(e).__name__}: {e}"
            if response.error is not None:
                error_msg = f"{response.error} ({error_msg})"
            logger.error(f"Request {req.request_id}: {error_msg}")
            if isinstance(e, zmq.ZMQError) and e.errno == zmq.EHOSTUNREACH:
                return None
            error_cls = RPCStreamingError if req.is_streaming else RPCError
            error = error_cls(error_msg, traceback=traceback.format_exc())
            error_response = replace(response,
                                     result=None,
                                     error=error,
                                     stream_status="error")
            try:
                await self._put_response(req, error_response)
                logger_debug(
                    f"[server] Sent error response for request {req.request_id}",
                    color="green")
            except Exception as e_inner:
                logger.error(
                    f"Failed to send error response for request {req.request_id}: {e_inner}"
                )
                return None
            return False

    def start(self) -> None:
        """Binds sockets, starts workers, and begins proxying messages."""
        if self._client_socket is None:
            raise RuntimeError(
                "Server must be bound to an address before starting. Call bind() first."
            )

        self._client_socket.setup_lazily()
        logger.info(f"RPC Server started and listening on {self._address}")

        # Create and configure the event loop
        self._loop = asyncio.new_event_loop()

        self._shutdown_event = asyncio.Event()

        async def run_server():
            """Run the server until shutdown."""
            try:
                await self._run_server()
            except asyncio.CancelledError:
                logger_debug("[server] Server task cancelled")
            except Exception as e:
                logger.error(f"Server error: {e}")
                logger.error(traceback.format_exc())
            finally:
                # A late local stop must not interrupt the bounded reply drain.
                self._main_task = None
                # Cancel all worker tasks
                for task in self._worker_tasks:
                    if not task.done():
                        task.cancel()
                # Wait for all tasks to complete
                if self._worker_tasks:
                    await asyncio.gather(*self._worker_tasks,
                                         return_exceptions=True)

                if self._prepare is not None:
                    # An external stop can interrupt prepare before its reply.
                    # Give the original send and its fallback their normal budgets.
                    _, pending = await asyncio.wait([self._prepare],
                                                    timeout=2 *
                                                    self._CONTROL_SEND_TIMEOUT)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(self._prepare, return_exceptions=True)
                if self._replies:
                    _, pending = await asyncio.wait(
                        self._replies, timeout=self._CONTROL_SEND_TIMEOUT)
                    for reply in pending:
                        reply.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                await self._drain_pending_requests()

                logger_debug("[server] All server tasks completed")

        self._main_task = self._loop.create_task(run_server())

        def run_loop():
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(self._main_task)
            except RuntimeError as e:
                # This can happen if the event loop is stopped while futures are pending
                error_str = str(e)
                if "Event loop stopped before Future completed" in error_str:
                    # This is expected during shutdown - ignore it
                    logger.debug(
                        f"[server] Expected shutdown error: {error_str}")
                else:
                    # This is an unexpected RuntimeError - log full details
                    import traceback
                    logger.error(f"Event loop error: {error_str}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
            except Exception as e:
                logger.error(f"Event loop error: {e}")
            finally:
                # Clean up any remaining tasks
                pending = asyncio.all_tasks(self._loop)
                for task in pending:
                    task.cancel()
                if pending:
                    try:
                        self._loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True))
                    except RuntimeError:
                        # Event loop might already be closed
                        pass
                self._loop.close()

        self._server_thread = threading.Thread(target=run_loop,
                                               name="rpc_server_thread",
                                               daemon=True)
        self._server_thread.start()

        logger.info("RPC Server has started.")


Server = RPCServer
