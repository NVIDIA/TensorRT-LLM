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
from concurrent.futures import Future
from contextlib import aclosing
from copy import copy
from typing import TYPE_CHECKING, Callable, List, Optional

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ..._utils import nvtx_range_debug
from ...executor.request import GenerationRequest
from ...executor.rpc import RPCClient
from ...executor.rpc.rpc_client import RPCNotSent
from ...executor.rpc.rpc_common import RPCCancelled, get_unique_ipc_addr
from ...executor.utils import EngineDeadError, ErrorResponse, RequestRejectedError, is_llm_response
from ...logger import logger
from ..tracer import global_tracer
from ..utils import _SyncQueue
from .postproc_worker import PostprocWorker
from .result import GenerationResult

if TYPE_CHECKING:
    from .executor import GenerationExecutor as _ExecutorBase
else:
    _ExecutorBase = object


def _release_rejected_inputs(request: GenerationRequest) -> None:
    """Detach one-shot exports from both request views before any send."""
    mm, handoff = request.multimodal_params, request.disaggregated_params
    if mm is None and handoff is None:
        return
    handles = mm._detach_handles() if mm is not None else []
    if handoff is not None:
        # The handoff can copy descriptors from multimodal inputs. Match them
        # one for one, since distinct exports of a CPU view can also compare equal.
        unmatched = handles.copy()
        for handle in (
            *(handoff.multimodal_embedding_handles or ()),
            handoff.mrope_position_ids_handle,
            handoff.mrope_position_deltas_handle,
        ):
            if handle is not None:
                if handle in unmatched:
                    unmatched.remove(handle)
                else:
                    handles.append(handle)
        handoff.multimodal_embedding_handles = None
        handoff.mrope_position_ids_handle = handoff.mrope_position_deltas_handle = None
    if handles:
        from ...executor.zmq_wire.tensor_handles import release_external_tensor_handle

        for handle in {id(h): h for h in handles}.values():
            release_external_tensor_handle(handle)


class RpcExecutorMixin(_ExecutorBase):
    """Mixin for executors that use RPC client for hot path communication.

    Provides:
    - RPC client initialization
    - Response handling loop
    - Main loop thread management
    - Shutdown logic for RPC components

    The inheriting class should call init_rpc_executor() to set up RPC client.
    """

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
        if request.prompt_adapter_request is not None:
            _release_rejected_inputs(request)
            raise RequestRejectedError("Prompt adapters are not supported by the PyTorch executor.")
        request.set_id(self._get_next_client_id())
        logprob_params = self._get_logprob_params(request)

        # Register the result BEFORE the fire-and-forget send. The response
        # loop runs on another thread and drops responses whose client_id is
        # not in _results, so a request that completes before this thread
        # reaches the registration (a short generation, or the submitter
        # stalled between the two statements) would otherwise lose its final
        # response and the caller would wait for it forever.
        result = GenerationResult(
            request,
            background_error_handler=self._handle_background_error,
            executor=self,
            # Output handles belong to this result, even if callers reuse settings.
            disaggregated_params=copy(request.disaggregated_params),
            logprob_params=logprob_params,
        )
        with self._rpc_results_lock:
            fatal = getattr(self, "_fatal_error", None)
            unavailable = self.doing_shutdown or fatal is not None
            if not unavailable:
                self._results[request.id] = result
        if unavailable:
            _release_rejected_inputs(request)
            raise EngineDeadError(fatal or RuntimeError("RPC executor is shutting down")) from fatal

        # submit is a fire-and-forget operation, don't need to wait for response
        try:
            with nvtx_range_debug("RPCExecutor.submit", color="green", category="Proxy"):
                self.rpc_client.submit(request).remote(need_response=False)
        except BaseException as error:
            with self._rpc_results_lock:
                self._results.pop(request.id, None)
            # After a possible send the worker may already own these handles.
            if isinstance(error, RPCNotSent):
                _release_rejected_inputs(request)
            raise

        return result

    def handle_responses(self, responses: list[GenerationResult]) -> None:
        by_loop = {}
        undelivered = []
        if responses and not isinstance(responses[0], list):
            responses = [responses]

        for batch in responses:
            global_tracer().log_instant("RPC.get")
            with self._rpc_results_lock:
                for response in batch:
                    client_id = response.client_id
                    result = self._results.get(client_id)
                    if result is None:
                        undelivered.append(response)
                        continue
                    queue = result.queue
                    if isinstance(queue, _SyncQueue):
                        queue.put_nowait(response)
                        by_loop.setdefault(queue.loop, {})[queue] = (client_id, result)
                    else:
                        queue.put(response)

                    if (
                        (is_llm_response(response) and response.result.is_final)
                        or isinstance(response, ErrorResponse)
                        or (isinstance(response, PostprocWorker.Output) and response.is_final)
                    ):
                        self._results.pop(client_id, None)

        for loop, queues in by_loop.items():
            try:
                # An open loop can be paused between run_until_complete calls.
                # Queue its wakeup for the next run. Only closure is terminal.
                loop.call_soon_threadsafe(_SyncQueue._notify_many, tuple(queues))
            except RuntimeError:
                if not loop.is_closed():
                    raise
                # One caller can leave while the RPC or Ray pump still serves others.
                # Detach its registrations before draining only unconsumed exports.
                with self._rpc_results_lock:
                    for client_id, result in queues.values():
                        if self._results.get(client_id) is result:
                            self._results.pop(client_id)
                for client_id, result in queues.values():
                    logger.warning(f"Response loop stopped for client_id: {client_id}")
                    while True:
                        try:
                            response = result.aqueue.unsafe_get()
                        except asyncio.QueueEmpty:
                            break
                        release_undelivered_response(response)
        for response in undelivered:
            logger.warning(f"Undeliverable response for client_id: {response.client_id}")
            release_undelivered_response(response)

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
            options = {"stream_end": stream_end} if stream_end is not None else {}
            async with aclosing(fetch_method().remote_streaming(**options)) as stream:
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
