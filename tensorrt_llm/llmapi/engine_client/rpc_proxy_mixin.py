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
import atexit
import os
import threading
from collections import deque
from concurrent.futures import Future
from contextlib import AbstractContextManager, aclosing, nullcontext
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ..._utils import nvtx_range_debug
from ...executor.request import GenerationRequest
from ...executor.rpc import RPCClient
from ...executor.rpc.rpc_client import RPCNotSent, StreamEnd
from ...executor.rpc.rpc_common import RPCCancelled, get_unique_ipc_addr
from ...executor.utils import EngineDeadError, ErrorResponse, RequestRejectedError, is_llm_response
from ...logger import logger
from ..tracer import global_tracer
from ..utils import _SyncQueue, notify_result_queues, put_result_error, put_result_queue
from .postproc_worker import PostprocWorker
from .result import GenerationResult

if TYPE_CHECKING:
    from .executor import GenerationExecutor as _ExecutorBase
else:
    _ExecutorBase = object


def _release_rejected_inputs(request: GenerationRequest) -> None:
    """Detach one-shot exports from both request views before any send."""
    if request.multimodal_params is None and request.disaggregated_params is None:
        return
    from ...executor.zmq_wire.tensor_handles import release_external_tensor_handle
    from ...inputs.multimodal import release_unsubmitted_exports

    release_unsubmitted_exports(
        request.multimodal_params,
        request.disaggregated_params,
        release=release_external_tensor_handle,
    )


class _UnreadResponses:
    """Keep disposal with the queue shared by GenerationResult and RequestOutput."""

    def __init__(self, result: GenerationResult) -> None:
        self.frames: deque = result.aqueue._q if result.aqueue is not None else result.queue.queue
        queue = result.aqueue if result.aqueue is not None else result.queue
        setattr(queue, "_rpc_unread", self)

    def discard(self) -> None:
        while self.frames:
            release_undelivered_response(self.frames.popleft())

    def __del__(self) -> None:
        self.discard()


@dataclass
class _RayRoute:
    """Identity shared by both result views, independent of the reusable public ID."""

    wire_id: int
    backend_final: bool = False
    abort_sent: bool = False


class RpcExecutorMixin(_ExecutorBase):
    """Mixin for executors that use RPC client for hot path communication.

    Provides:
    - RPC client initialization
    - Response handling loop
    - Main loop thread management
    - Shutdown logic for RPC components

    The inheriting class should call init_rpc_executor() to set up RPC client.
    """

    _shutdown_attempt = None
    _owner_cleanup = None
    _joining_session = None
    _ray_routes: dict[int, int] | None = None
    _last_wire_id = -1
    _retry_timer: threading.Timer | None = None

    def shutdown(self) -> None:
        self._shutdown_with_owner(None)

    def _shutdown_with_owner(self, cleanup, owner_session=None) -> None:
        from .executor_shutdown import shutdown_with_owner

        shutdown_with_owner(self, cleanup, owner_session)

    def init_rpc_executor(self):
        self.rpc_addr = get_unique_ipc_addr()
        self.hmac_key = os.urandom(32)
        self.rpc_client = RPCClient(self.rpc_addr, hmac_key=self.hmac_key)

        self._results = {}
        self._rpc_results_lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self.main_loop_task_obj = None
        self.main_loop = None
        self.main_loop_thread = None

    def setup_mainloop(
        self, tasks: Optional[List[Callable]] = None, thread_name: str = "rpc_proxy_main_loop"
    ):
        """Setup main loop thread with custom async tasks.

        Args:
            tasks: List of async coroutine functions to run.
            thread_name: Name for the main loop thread

        Note: Stats and kv_events are now fetched on-demand via direct RPC calls
        (get_stats, aget_stats, get_kv_events, aget_kv_events), so the default
        tasks only include the responses loop. Callers can still provide custom
        tasks including stats/kv_events loops if needed for streaming use cases.
        """
        if tasks is None:
            tasks = [
                self._fetch_responses_loop_async,
            ]

        started = Future()

        async def main_loop_task():
            started.set_result(None)
            await asyncio.gather(*[task() for task in tasks])

        def _run_main_loop_task():
            """Local method to run the main loop task."""
            try:
                self.main_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self.main_loop)
                self.main_loop_task_obj = self.main_loop.create_task(main_loop_task())
                self.main_loop.run_until_complete(self.main_loop_task_obj)
            except BaseException as error:
                if not started.done():
                    started.set_exception(error)
                elif not isinstance(error, asyncio.CancelledError):
                    raise
            finally:
                if self.main_loop is not None:
                    self.main_loop.close()

        self.main_loop_thread = threading.Thread(
            target=_run_main_loop_task, daemon=True, name=thread_name
        )
        self.main_loop_thread.start()
        started.result()
        atexit.register(self.shutdown)

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Submit once. Do not release or replay input handles, even on a send error."""
        return self._submit_rpc(request, nullcontext())

    def _submit_rpc(
        self,
        request: GenerationRequest,
        guard: AbstractContextManager,
        *,
        preserve_id: bool = False,
    ) -> GenerationResult:
        """Publish before sending and roll back through the admission guard's exit."""
        result = None
        frontend_inputs = request.multimodal_params
        unread = None
        unsent = True
        same_request = False
        route = None
        try:
            if request.prompt_adapter_request is not None:
                raise RequestRejectedError(
                    "Prompt adapters are not supported by the PyTorch executor."
                )
            if not preserve_id or request.id is None:
                request.set_id(self._get_next_client_id())
            logprob_params = self._get_logprob_params(request)
            with guard:
                result = GenerationResult(
                    request,
                    background_error_handler=self._handle_background_error,
                    executor=self,
                    disaggregated_params=copy(request.disaggregated_params),
                    logprob_params=logprob_params,
                )
                unread = _UnreadResponses(result)
                result._rpc_shutdown_event = getattr(self, "_shutdown_event", None)
                with self._rpc_results_lock:
                    fatal = getattr(self, "_fatal_error", None)
                    if self.doing_shutdown or fatal is not None:
                        raise EngineDeadError(
                            fatal or RuntimeError("RPC executor is shutting down")
                        ) from fatal
                    if request.id in self._results:
                        # A final can retire this registration as soon as we unlock.
                        same_request = (
                            getattr(self._results[request.id], "_generation_request", None)
                            is request
                        )
                        raise RequestRejectedError(f"Duplicate RPC request ID: {request.id}")
                    self._results[request.id] = result
                    if preserve_id:
                        # Ray callers may reuse a public ID immediately. Stale
                        # replies and cancels must never reach its successor.
                        if self._ray_routes is None:
                            self._ray_routes = {}
                        wire_id = self._last_wire_id + 1
                        if wire_id < request.id < (1 << 63):
                            wire_id = request.id
                        self._last_wire_id = wire_id
                        route = _RayRoute(wire_id)
                        result._ray_route = route
                        self._ray_routes[wire_id] = request.id
                if frontend_inputs is not None or request.disaggregated_params is not None:
                    from ...executor.zmq_wire.tensor_handles import (
                        request_tensor_handles,
                        validate_cpu_exports,
                    )

                    validate_cpu_exports(request_tensor_handles(request))
                with nvtx_range_debug("RPCExecutor.submit", color="green", category="Proxy"):
                    # On interruption the reader may still be serializing the request.
                    # Keep its view independent of frontend abandonment.
                    if frontend_inputs is not None:
                        request.multimodal_params = copy(frontend_inputs)
                    outbound = request
                    if route is not None and route.wire_id != request.id:
                        outbound = copy(request)
                        outbound.id = route.wire_id
                    call = self.rpc_client.submit(outbound)
                    unsent = False
                    try:
                        call.remote(need_response=False)
                    except RPCNotSent:
                        unsent = True
                        raise
            return result
        except BaseException:
            if same_request:
                raise
            with self._rpc_results_lock:
                if route is not None and self._ray_routes is not None:
                    self._ray_routes.pop(route.wire_id, None)
                current = self._results.get(request.id)
                if result is not None and current is result:
                    del self._results[request.id]
                elif getattr(current, "_generation_request", None) is request:
                    # Resubmitting the live request does not create new exports.
                    raise
            # The pump can remove the registration before the send returns.
            if not unsent and unread is not None:
                unread.discard()
            if unsent:
                request.multimodal_params = frontend_inputs
                _release_rejected_inputs(request)
            elif frontend_inputs is not None:
                # The worker may own these exports. Do not let upstream cleanup free them.
                frontend_inputs._detach_handles()
            raise

    def handle_responses(self, responses: list[GenerationResult]) -> None:
        by_loop = {}
        undelivered = []
        if responses and not isinstance(responses[0], list):
            responses = [responses]

        retired = []
        result = queue = None
        try:
            for batch in responses:
                global_tracer().log_instant("RPC.get")
                with self._rpc_results_lock:
                    for response in batch:
                        wire_id = response.client_id
                        routes = self._ray_routes
                        client_id = wire_id if routes is None else routes.get(wire_id)
                        result = self._results.get(client_id)
                        route = getattr(result, "_ray_route", None)
                        if result is None or (
                            routes is not None and (route is None or route.wire_id != wire_id)
                        ):
                            undelivered.append(response)
                            continue
                        queue = result.queue
                        terminal = (
                            (
                                is_llm_response(response)
                                and (response.has_error() or response.result.is_final)
                            )
                            or isinstance(response, ErrorResponse)
                            or (isinstance(response, PostprocWorker.Output) and response.is_final)
                        )
                        if route is not None:
                            if isinstance(response, PostprocWorker.Output):
                                route.abort_sent |= response.abort_sent
                                route.backend_final = terminal and not response.should_abort
                            else:
                                route.backend_final = terminal
                        try:
                            put_result_queue(queue, response, notify=False)
                        except (Exception, asyncio.CancelledError) as exc:
                            undelivered.append(response)
                            self._queue_error(queue, exc.with_traceback(None))
                            terminal = True
                        if isinstance(queue, _SyncQueue):
                            by_loop.setdefault(queue.loop, set()).add(queue)
                        if terminal:
                            retired.append(self._results.pop(client_id))
                            if routes is not None:
                                routes.pop(wire_id, None)
            self._notify_results(by_loop)
        finally:
            # An unread disposer can re-enter this executor. Drop the last
            # references outside the lock, including on notification errors.
            result = queue = None
            by_loop.clear()
            retired.clear()
            for response in undelivered:
                release_undelivered_response(response)

    def _fail_rpc_results(self, cause: BaseException) -> None:
        """Publish a terminal error after the last batch from the reader."""
        by_loop = {}
        result = queue = None
        retired = []
        try:
            with self._rpc_results_lock:
                retired = list(self._results.values())
                for result in retired:
                    if result is None:
                        continue
                    queue = result.queue
                    self._queue_error(queue, cause)
                    if isinstance(queue, _SyncQueue):
                        by_loop.setdefault(queue.loop, set()).add(queue)
                self._results.clear()
                if self._ray_routes is not None:
                    self._ray_routes.clear()
            self._notify_results(by_loop)
        finally:
            result = queue = None
            by_loop.clear()
            retired.clear()

    @staticmethod
    def _queue_error(queue, cause):
        try:
            put_result_error(queue, EngineDeadError(cause), notify=False)
        except (Exception, asyncio.CancelledError) as error:
            # A damaged queue must not strand the other consumers.
            error.__traceback__ = None
            logger.error(f"Failed to publish terminal RPC result: {type(error).__name__}")

    @staticmethod
    def _notify_results(by_loop: dict[asyncio.AbstractEventLoop, set[_SyncQueue]]) -> None:
        try:
            for loop, queues in by_loop.items():
                notify_result_queues(loop, queues)
        finally:
            for queues in by_loop.values():
                queues.clear()

    @staticmethod
    def _discard_responses(responses: list) -> None:
        for batch in responses:
            if isinstance(batch, list):
                for response in batch:
                    release_undelivered_response(response)
            else:
                release_undelivered_response(batch)

    async def _generic_fetch_loop_async(
        self, fetch_method_name: str, handler_method: Callable, method_name: str
    ):
        """Generic method for fetching data in a loop from RPC worker.

        Args:
            fetch_method_name: Name of the RPC client method to call
            handler_method: The handler method to call with the fetched data
            method_name: Name of the method for logging
        """
        try:
            fetch_method = getattr(self.rpc_client, fetch_method_name)
            stream_end = getattr(self, "_stream_end", None)
            if stream_end is None:
                stream_end = StreamEnd(self._discard_responses)
            async with aclosing(fetch_method().remote_streaming(stream_end=stream_end)) as stream:
                async for data in stream:
                    # Dispatch a received batch even if shutdown raced with the read.
                    handler_method(data)
        except RPCCancelled:
            if not self.doing_shutdown and not self._shutdown_event.is_set():
                raise
        except asyncio.CancelledError:
            logger.debug(f"{method_name} task cancelled")
        except Exception as e:
            logger.error(f"Error in {method_name}: {e}")
            raise

    async def _fetch_responses_loop_async(self):
        await self._generic_fetch_loop_async(
            fetch_method_name="fetch_responses_loop_async",
            handler_method=self.handle_responses,
            method_name="_fetch_responses_loop_async",
        )

    # NOTE: _fetch_stats_loop_async and _fetch_kv_cache_events_loop_async have been removed.
    # Stats and kv_events are now fetched on-demand via direct RPC calls
    # (get_stats, aget_stats, get_kv_events, aget_kv_events) instead of streaming loops.
