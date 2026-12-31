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
import time
from typing import TYPE_CHECKING, Callable, List, Optional

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ..._utils import nvtx_range_debug
from ...executor.request import GenerationRequest
from ...executor.rpc import RPCClient
from ...executor.rpc.rpc_common import RPCCancelled, get_unique_ipc_addr
from ...executor.utils import ErrorResponse, RequestRejectedError, is_llm_response
from ...logger import logger
from ..tracer import global_tracer
from ..utils import AsyncQueue, _SyncQueue
from .postproc_worker import PostprocWorker
from .result import GenerationResult

if TYPE_CHECKING:
    from .executor import GenerationExecutor as _ExecutorBase
else:
    _ExecutorBase = object


class RpcExecutorMixin(_ExecutorBase):
    """Mixin for executors that use RPC client for hot path communication.

    Provides:
    - RPC client initialization
    - Response handling loop
    - Main loop thread management
    - Shutdown logic for RPC components

    The inheriting class should call init_rpc_executor() to set up RPC client.
    """

    _rpc_client_close_pending: bool = False
    _main_loop_join_pending: bool = False
    _main_loop_done_event: Optional[threading.Event] = None

    def init_rpc_executor(self):
        self.rpc_addr = get_unique_ipc_addr()
        self.hmac_key = os.urandom(32)
        self.rpc_client = RPCClient(self.rpc_addr, hmac_key=self.hmac_key)

        self._results = {}
        self._shutdown_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._rpc_client_close_pending = False
        self._main_loop_join_pending = False
        self._main_loop_done_event = None
        self.main_loop_task_obj = None
        self.main_loop = None
        self.main_loop_thread = None

    @staticmethod
    def _prefer_shutdown_error(
        current: Optional[BaseException], candidate: BaseException
    ) -> BaseException:
        if current is None or (
            isinstance(current, Exception)
            and isinstance(candidate, BaseException)
            and not isinstance(candidate, Exception)
        ):
            return candidate
        return current

    def _get_shutdown_lock(self) -> threading.Lock:
        return self.__dict__.setdefault("_shutdown_lock", threading.Lock())

    def _close_rpc_client(self) -> None:
        """Close the RPC client and remember to retry if bounded teardown overran."""
        self.rpc_client.close()
        closed = bool(getattr(self.rpc_client, "_closed", True))
        with self._get_shutdown_lock():
            self._rpc_client_close_pending = not closed

    def _stop_main_loop(self, timeout: float = 2.0) -> None:
        """Cancel the response loop task and join its thread with a bounded wait."""
        thread = getattr(self, "main_loop_thread", None)
        done_event = getattr(self, "_main_loop_done_event", None)
        main_loop = getattr(self, "main_loop", None)
        main_loop_task = getattr(self, "main_loop_task_obj", None)
        if main_loop is not None and main_loop_task is not None:
            logger.debug("Cancelling main loop task.")
            try:
                main_loop.call_soon_threadsafe(main_loop_task.cancel)
            except Exception as e:
                logger.debug(f"Error cancelling main loop task: {e}")

        if thread is None:
            still_alive = False
        elif threading.current_thread() != thread:
            if done_event is not None:
                deadline = time.monotonic() + timeout
                done_event.wait(timeout=timeout)
                remaining = max(0.0, deadline - time.monotonic())
                if done_event.is_set():
                    thread.join(timeout=remaining)
                still_alive = (not done_event.is_set()) or bool(thread.is_alive())
            else:
                thread.join(timeout=timeout)
                still_alive = bool(thread.is_alive())
            if still_alive:
                logger.warning("Main loop thread did not exit gracefully")
        else:
            still_alive = (done_event is not None and not done_event.is_set()) or bool(
                thread.is_alive()
            )
        with self._get_shutdown_lock():
            self._main_loop_join_pending = still_alive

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

        async def main_loop_task():
            await asyncio.gather(*[task() for task in tasks])

        done_event = threading.Event()
        with self._get_shutdown_lock():
            self.main_loop_thread = None
            self._main_loop_done_event = None

        def _run_main_loop_task():
            """Local method to run the main loop task."""
            try:
                with self._get_shutdown_lock():
                    shutdown_event = getattr(self, "_shutdown_event", None)
                    if shutdown_event is not None and shutdown_event.is_set():
                        return
                    self.main_loop_thread = threading.current_thread()
                    self._main_loop_done_event = done_event
                self.main_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self.main_loop)

                self.main_loop_task_obj = self.main_loop.create_task(main_loop_task())
                try:
                    self.main_loop.run_until_complete(self.main_loop_task_obj)
                except asyncio.CancelledError:
                    pass  # Task cancellation is expected during shutdown
                finally:
                    self.main_loop.close()
            finally:
                done_event.set()

        thread = threading.Thread(target=_run_main_loop_task, daemon=True, name=thread_name)
        try:
            thread.start()
        except BaseException:
            if thread.ident is not None or thread.is_alive() or done_event.is_set():
                with self._get_shutdown_lock():
                    self.main_loop_thread = thread
                    self._main_loop_done_event = done_event
            raise
        with self._get_shutdown_lock():
            self.main_loop_thread = thread
            self._main_loop_done_event = done_event
            shutdown_event = getattr(self, "_shutdown_event", None)
            if not (shutdown_event is not None and shutdown_event.is_set() is True):
                atexit.register(self.shutdown)

    _accepting_requests: bool = True

    def _get_admission_lock(self) -> threading.Lock:
        lock = getattr(self, "_admission_lock", None)
        if lock is None:
            lock = self.__dict__.setdefault("_admission_lock", threading.Lock())
        return lock

    def _close_request_admission(self, error_msg: str = "Executor shut down") -> None:
        """Stop admitting new requests and terminate all pending GenerationResults."""
        async_queues_by_loop: dict[object, list[object]] = {}
        with self._get_admission_lock():
            self._accepting_requests = False
            self.doing_shutdown = True
            results_map = getattr(self, "_results", None)
            if not results_map:
                return
            pending = list(results_map.items())
            results_map.clear()
            for client_id, result in pending:
                err = ErrorResponse(client_id, error_msg, client_id)
                try:
                    q = result.queue
                    if isinstance(q, _SyncQueue):
                        q.put_nowait(err)
                        async_queues_by_loop.setdefault(q.loop, []).append(q)
                    else:
                        put_nowait = getattr(q, "put_nowait", None)
                        if callable(put_nowait):
                            put_nowait(err)
                        else:
                            q.put(err)
                except Exception as exc:
                    logger.warning(
                        f"Failed to deliver shutdown error to request {client_id}: {exc}"
                    )
        for event_loop, async_queues in async_queues_by_loop.items():
            if event_loop is None:
                continue
            try:
                _SyncQueue.notify_many(event_loop, async_queues)
            except AsyncQueue.EventLoopShutdownError:
                logger.debug("Event loop already shut down while notifying RPC shutdown errors")
            except Exception as exc:
                logger.warning(f"Failed to notify async queues during shutdown: {exc}")

    def submit(self, request: GenerationRequest) -> GenerationResult:
        if request.prompt_adapter_request is not None:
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
            disaggregated_params=request.disaggregated_params,
            logprob_params=logprob_params,
        )
        with self._get_admission_lock():
            shutdown_event = getattr(self, "_shutdown_event", None)
            if not getattr(self, "_accepting_requests", True) or (
                shutdown_event is not None and shutdown_event.is_set() is True
            ):
                raise RuntimeError("Executor is shutting down")
            self._results[request.id] = result

        # submit is a fire-and-forget operation, don't need to wait for response
        try:
            with nvtx_range_debug("RPCExecutor.submit", color="green", category="Proxy"):
                self.rpc_client.submit(request).remote(need_response=False)
        except Exception:
            # The request never reached the worker: drop the registration so
            # the id does not linger in _results.
            with self._get_admission_lock():
                self._results.pop(request.id, None)
            raise

        return result

    def handle_responses(self, responses: list[GenerationResult]) -> bool:
        async_queues_by_loop: dict[object, list[object]] = {}

        def process_res(res: list):
            for r in res:
                client_id = r.client_id
                is_final = (
                    (is_llm_response(r) and r.result.is_final)
                    or isinstance(r, ErrorResponse)
                    or (isinstance(r, PostprocWorker.Output) and r.is_final)
                )
                delivered = False
                with self._get_admission_lock():
                    result_obj = self._results.get(client_id)
                    if result_obj is not None:
                        queue = result_obj.queue
                        # PostprocWorker.Output records arrive on the same stream when
                        # postprocess parallelism is enabled (worker-side pool); they
                        # carry their own is_final, mirroring the classic proxy's
                        # dispatch_result_task handling.
                        if is_final:
                            self._results.pop(client_id, None)
                        if isinstance(queue, _SyncQueue):
                            queue.put_nowait(r)
                            async_queues_by_loop.setdefault(queue.loop, []).append(queue)
                        else:
                            put_nowait = getattr(queue, "put_nowait", None)
                            if callable(put_nowait):
                                put_nowait(r)
                            else:
                                queue.put(r)
                        delivered = True

                if not delivered:
                    logger.warning(f"Received response for unknown client_id: {client_id}")
                    release_undelivered_response(r)

        # Handle the case where responses might not be a list of lists
        if responses and not isinstance(responses[0], list):
            # If responses is a flat list, wrap it
            responses = [responses]

        try:
            for res in responses:
                global_tracer().log_instant("RPC.get")
                process_res(res)
        finally:
            for event_loop, async_queues in async_queues_by_loop.items():
                if event_loop is None:
                    continue
                try:
                    _SyncQueue.notify_many(event_loop, async_queues)
                except AsyncQueue.EventLoopShutdownError:
                    logger.debug("Event loop already shut down while notifying RPC responses")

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
            async for data in fetch_method().remote_streaming():
                if self._shutdown_event.is_set():
                    return
                handler_method(data)
        except asyncio.CancelledError:
            logger.debug(f"{method_name} task cancelled")
        except RPCCancelled:
            if self._shutdown_event.is_set():
                logger.debug(f"{method_name} cancelled during shutdown")
                return
            logger.error(f"Error in {method_name}: RPC cancelled")
            raise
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
