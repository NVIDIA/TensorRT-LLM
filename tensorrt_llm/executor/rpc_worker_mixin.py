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
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from queue import Empty, Queue
from threading import Event
from typing import TYPE_CHECKING, AsyncGenerator, Optional, TypeVar

from .._torch.pyexecutor.llm_request import release_undelivered_response
from .._utils import nvtx_range_debug
from ..llmapi.utils import logger_debug, logger_debug_enabled
from ..logger import logger
from .request import GenerationRequest
from .rpc import RPCServer
from .utils import ErrorResponse, RequestError, RequestRejectedError

if TYPE_CHECKING:
    from .base_worker import BaseWorker as _WorkerBase
else:
    _WorkerBase = object


_PollResult = TypeVar("_PollResult", list, tuple[list, BaseException | None, bool])


class RpcWorkerMixin(_WorkerBase):
    """Mixin for workers that serve RPC requests.

    Provides:
    - RPC server initialization
    - Response queue management
    - Async response fetching methods
    - Shutdown logic for RPC components

    The inheriting class should call init_rpc_worker() in its __init__.
    """

    # Default number of RPC server workers
    # This can be overridden by setting num_workers in the inheriting class
    NUM_WORKERS = 6
    # IPC workers can reuse stats RPC without initializing a response stream.
    _response_queue: Optional[Queue] = None

    @property
    def _rpc_stream_disposers(self) -> dict[str, Callable[[list], None]]:
        return {"fetch_responses_loop_async": self._discard_response_batch}

    @staticmethod
    def _discard_response_batch(batch: list) -> None:
        for response in batch:
            release_undelivered_response(response)

    def init_rpc_worker(self, rank: int, rpc_addr: Optional[str], hmac_key: bytes):
        if rpc_addr is None:
            raise RuntimeError("RPC mode enabled but no rpc_addr provided to worker")

        self.hmac_key = hmac_key
        self.rank = rank
        self.shutdown_event = Event()
        self._response_queue = Queue()
        self.set_result_queue(self._response_queue)

        self.rpc_server = None
        self.rpc_addr = rpc_addr
        self._postproc_pool = None
        self._postproc_input_queues = None
        self._postproc_collector = None
        self._postproc_collector_thread = None
        self._postproc_collector_stop = Event()
        self._postproc_futures = []

    def init_postproc_workers(self) -> None:
        """Spawn local PostprocWorker processes feeding the RPC response stream.

        The classic (MPI proxy) path gives each PostprocWorker a dedicated
        push lane straight to the frontend process. Under RPC/Ray
        orchestration no such lane exists: every record must travel the single
        RPC response stream. Instead of teaching PostprocWorker a new
        transport, its push pipe is pointed at a local collector socket whose
        consumer thread enqueues the already-final ``PostprocWorker.Output``
        batches into ``_response_queue`` — the same queue ``fetch_responses``
        drains — so the stream, the proxy demux, and the client stay on the
        code they already run for the classic postproc path.

        Call on the response-producing rank only (rank 0), after
        ``init_rpc_worker``.
        """
        import threading
        from concurrent.futures import ProcessPoolExecutor

        import zmq

        from ..llmapi.engine_client.postproc_worker import PostprocWorker, postproc_worker_main
        from .ipc import IpcQueue

        num = self.postproc_config.num_postprocess_workers
        assert num > 0
        if os.environ.get("TRTLLM_SHM_POSTPROC_RELAY", "").strip():
            from .shm_postproc_relay import is_shm_postproc_relay_enabled

            try:
                relay_enabled = is_shm_postproc_relay_enabled()
            except ValueError as err:
                logger.warning(
                    f"Ignoring invalid TRTLLM_SHM_POSTPROC_RELAY on RPC/Ray worker ({err}); "
                    "the SHM postproc relay is only supported on the MPI/IPC worker_main path."
                )
            else:
                if relay_enabled:
                    logger.warning(
                        "TRTLLM_SHM_POSTPROC_RELAY is only supported on the MPI/IPC worker_main "
                        "path and is ignored on RPC/Ray workers."
                    )
        self._postproc_collector_stop.clear()

        self._postproc_input_queues = [
            IpcQueue(is_server=True, name=f"rpc_worker_postproc_input_{i}") for i in range(num)
        ]
        self._postproc_collector = IpcQueue(
            is_server=True, socket_type=zmq.PULL, name="rpc_worker_postproc_collector"
        )
        # Both the result_queue (RPC stream feed) and the postproc input
        # queues are live on this worker — see set_postproc_queues docstring.
        self.set_postproc_queues(self._postproc_input_queues, coexist_with_result_queue=True)

        # fork (default), matching the classic path. spawn is NOT usable
        # here: the spawn bootstrap re-imports the Ray worker's __main__,
        # which deadlocks inside a Ray actor (verified empirically).
        self._postproc_pool = ProcessPoolExecutor(max_workers=num)

        def _make_on_postproc_worker_done(shard: int):
            def _on_postproc_worker_done(fut) -> None:
                # ProcessPoolExecutor stores task exceptions on the Future and
                # never raises them in the parent; a postproc child that dies
                # outside per-request handling would otherwise fail silently.
                if fut.cancelled():
                    # pool.shutdown(wait=False) cancels never-started submits;
                    # fut.exception() would raise CancelledError here.
                    return
                exc = fut.exception()
                if exc is None or self.shutdown_event.is_set():
                    return
                logger.error(f"PostprocWorker process {shard} died: {exc}")
                # Requests are sharded to postproc workers by
                # client_id % num (see _send_rsp_to_postproc); the engine
                # produces no further responses for records already handed to
                # the dead child, so fail this shard's pending requests
                # explicitly instead of poisoning an unrelated next response.
                # Claim under the lock so final-response dispatch or the crash
                # sweep cannot retire a request between the snapshot and the pop.
                with self._results_lock:
                    client_ids = [
                        client_id
                        for client_id in list(self._results)
                        if client_id % num == shard and self._pop_result(client_id) is not None
                    ]
                if client_ids:
                    # fetch_responses drains _response_queue list-wise.
                    self._response_queue.put(
                        [
                            ErrorResponse(client_id, f"PostprocWorker process died: {exc}", -1)
                            for client_id in client_ids
                        ]
                    )
                elif self.engine is None or self.engine.execution_error is None:
                    # No in-flight request on this shard: park the failure on
                    # the background-error path so a later submission surfaces
                    # it instead of hanging on the dead child.
                    self._error_queue.put(exc)

            return _on_postproc_worker_done

        for i in range(num):
            fut = self._postproc_pool.submit(
                postproc_worker_main,
                self._postproc_input_queues[i].address,
                [self._postproc_collector.address],
                self.postproc_config.postprocess_tokenizer_dir,
                PostprocWorker.default_record_creator,
                self.postproc_config.post_processor_hook,
            )
            fut.add_done_callback(_make_on_postproc_worker_done(i))
            self._postproc_futures.append(fut)

        collector = self._postproc_collector

        def _collect_postproc_outputs() -> None:
            # Bounded get() keeps the loop observing stop events even if invalid
            # frames are dropped; a live PostprocWorker also forwards a None
            # sentinel on shutdown.
            try:
                collector.setup_lazily()
                while not (self.shutdown_event.is_set() or self._postproc_collector_stop.is_set()):
                    try:
                        batch = collector.get(timeout=1.0)
                    except Empty:
                        continue
                    if batch is None:
                        break
                    # fetch_responses drains _response_queue batch-wise; Output
                    # batches ride the RPC stream exactly like final responses.
                    self._cancel_formatted_stops(batch)
                    self._response_queue.put(batch)
            finally:
                try:
                    collector.close()
                except zmq.ZMQError as exc:
                    logger.debug(f"Closing postproc collector queue failed ({exc})")

        self._postproc_collector_thread = threading.Thread(
            target=_collect_postproc_outputs, name="rpc_worker_postproc_collector", daemon=True
        )
        self._postproc_collector_thread.start()

    def _cancel_formatted_stops(self, batch):
        """Cancel at rank zero before the frontend retires a locally completed request."""
        from ..llmapi.engine_client.postproc_worker import PostprocWorker

        for index, output in enumerate(batch):
            if (
                isinstance(output, PostprocWorker.Output)
                and output.should_abort
                and not output.abort_sent
            ):
                try:
                    self.abort_request(output.client_id)
                except Exception as exc:
                    # Leave the cancellation to the consumer of this frame.
                    logger.warning(f"Failed to cancel formatted stop: {exc}")
                else:
                    batch[index] = output._replace(abort_sent=True)

    def shutdown_postproc_workers(self) -> None:
        """Best-effort teardown of the local postproc pool (idempotent)."""
        if self._postproc_input_queues:
            for q in self._postproc_input_queues:
                try:
                    q.put(None)  # PostprocWorker mainloop exits on None
                except Exception:
                    pass
        if self._postproc_pool is not None:
            self._postproc_pool.shutdown(wait=False)
            self._postproc_pool = None
        collector_thread = self._postproc_collector_thread
        collector_alive = False
        if collector_thread is not None:
            # The collector loop polls with a 1s timeout and re-checks this
            # event, so it self-terminates even if every child died without
            # forwarding the None sentinel.
            self._postproc_collector_stop.set()
            collector_thread.join(timeout=5)
            collector_alive = collector_thread.is_alive()
            if not collector_alive:
                self._postproc_collector_thread = None
        if self._postproc_input_queues:
            for q in self._postproc_input_queues:
                try:
                    q.close()
                except Exception:
                    pass
            self._postproc_input_queues = None
        if self._postproc_collector is not None:
            if collector_thread is None:
                try:
                    self._postproc_collector.close()
                except Exception:
                    pass
                self._postproc_collector = None
            elif not collector_alive:
                self._postproc_collector = None

    def start_rpc_server(self):
        if self.rank == 0:
            # Use num_workers if set on the instance, otherwise use class default
            num_workers = getattr(self, "num_workers", RpcWorkerMixin.NUM_WORKERS)
            self.rpc_server = RPCServer(self, num_workers=num_workers, hmac_key=self.hmac_key)
            self.rpc_server.bind(self.rpc_addr)
            self.rpc_server.start()

    def submit(self, request: GenerationRequest):
        """Submits a request to the worker."""
        with nvtx_range_debug("RpcWorker.submit", color="blue", category="Worker"):
            logger_debug(f"[worker] Submitting request {request.id}", color="green")
            try:
                result = super().submit(request)
            except RequestError as e:
                if self._response_queue is None:
                    raise
                # The proxy sends submit without waiting for a reply, so the
                # rejection reaches the client on the response stream instead.
                if isinstance(e, RequestRejectedError):
                    # A client error: its type tells the server so. A fresh
                    # one, as e's traceback would keep the request alive.
                    logger.debug(f"Failed to submit request {request.id}: {e}")
                    error = RequestRejectedError(str(e))
                else:
                    logger.error(f"Failed to submit request {request.id}: {e}")
                    error = str(e)
                self._await_response_helper.temp_error_responses.put(
                    ErrorResponse(request.id, error, request.id)
                )
                return None
            logger_debug(f"[worker] Submitted request {request.id}", color="green")
            return result

    def fetch_responses(self, timeout: Optional[float] = None) -> list:
        """Fetch responses from the response queue (blocking)."""
        logger_debug(f"[worker] RpcWorker {self.rank} is fetching responses", color="yellow")
        with nvtx_range_debug("RpcWorker.fetch_responses", color="orange", category="Worker"):
            # NOTE: This is a blocking call, it will wait for the responses to be available.
            # Use the configured fetch timeout if no timeout is provided
            actual_timeout = (
                timeout if timeout is not None else getattr(self, "_fetch_timeout", 0.1)
            )
            responses, loop_error = self._poll_engine(actual_timeout)
            return self._dispatch_responses(responses, loop_error)

    def _dispatch_responses(self, responses: list, loop_error: BaseException | None) -> list:
        self._await_response_helper.process_and_handle_responses(responses)
        if loop_error is not None:
            self._fail_pending_requests(loop_error)
        return self._drain_response_queue()

    def _poll_engine(self, timeout: float):
        # The engine sets shutdown_event only after publishing its last
        # response. Read it before polling so that the poll drains those first.
        loop_error = self.engine.execution_error if self.engine.shutdown_event.is_set() else None
        return super().await_responses(timeout=timeout), loop_error

    def _drain_response_queue(self) -> list:
        assert self._response_queue is not None
        qsize = self._response_queue.qsize()
        logger_debug(f"[worker] RpcWorker returning {qsize} responses", color="yellow")

        all_responses = []
        for _ in range(qsize):
            try:
                batch = self._response_queue.get_nowait()
            except Empty:
                # Another fetch can take the last batch after the size check.
                break
            all_responses.extend(batch)
        return all_responses

    def _fail_pending_requests(self, error: BaseException) -> None:
        client_ids = [
            client_id
            for client_id in list(self._results)
            if self._pop_result(client_id) is not None
        ]
        if not client_ids:
            return
        error_msg = f"Event loop terminated with error: {error}"
        logger.error_once(
            f"Failing RPC requests after executor error: {error}",
            key=("rpc-executor-error", id(self.engine), error_msg),
        )
        # RPC cannot confirm receipt, so leave the rank-crash kill armed.
        self._response_queue.put(
            [ErrorResponse(client_id, error_msg, -1) for client_id in client_ids]
        )

    async def _poll_responses(self, fetch: Callable[[], _PollResult]) -> _PollResult:
        # The poll can finish after cancellation, even after the RPC loop
        # exits. Only this fetch owns the batch it took from the shared queue.
        handoff: Future[list] = Future()

        def poll() -> _PollResult:
            result = fetch()
            batch = result[0] if isinstance(result, tuple) else result
            try:
                handoff.set_result(batch)
            except InvalidStateError:
                self._discard_response_batch(batch)
            return result

        try:
            return await asyncio.to_thread(poll)
        except asyncio.CancelledError:
            if not handoff.cancel():
                self._discard_response_batch(handoff.result())
            raise

    async def fetch_responses_async(self, timeout: Optional[float] = None) -> list:
        """Fetch a response batch and release its exports if cancellation wins."""
        return await self._poll_responses(lambda: self.fetch_responses(timeout=timeout))

    async def fetch_responses_loop_async(self) -> AsyncGenerator[list, None]:
        """Stream responses in a loop until shutdown."""
        while not self.shutdown_event.is_set():
            responses = await self.fetch_responses_async()
            if responses:  # Only yield if there are actual responses
                if logger_debug_enabled():
                    logger_debug(
                        f"[worker] RpcWorker {self.rank} is yielding responses: {responses}",
                        color="yellow",
                    )
                yield responses  # batching the responses to opt IPC performance
            else:
                # Small delay to prevent busy waiting when no responses
                await asyncio.sleep(0)
        logger_debug(
            f"[worker] RpcWorker {self.rank} quitting fetch_responses_loop_async", color="yellow"
        )

    async def fetch_stats_wait_async(self, timeout: Optional[float] = None) -> list:
        """Poll for stats until available or timeout.

        Args:
            timeout: Max wait time in seconds. If None, fetch once without waiting.
        """
        logger_debug(
            f"[worker] RpcWorker {self.rank} is fetching stats with timeout {timeout}",
            color="yellow",
        )
        start = time.time()
        while True:
            stats = await asyncio.to_thread(self.fetch_stats)
            if stats or timeout is None:
                break
            if (time.time() - start) >= timeout:
                break
            await asyncio.sleep(0.1)
        return [self._stats_serializer(s) for s in stats]

    async def fetch_kv_cache_events_wait_async(self, timeout: Optional[float] = None) -> list:
        """Poll for KV cache events until available or timeout.

        Args:
            timeout: Max wait time in seconds. If None, fetch once without waiting.
        """
        start = time.time()
        while True:
            events = await asyncio.to_thread(self.fetch_kv_cache_events)
            if events or timeout is None:
                break
            if (time.time() - start) >= timeout:
                break
            await asyncio.sleep(0.1)
        return [self._kv_cache_events_serializer(e) for e in events]

    async def fetch_stats_async(self, timeout: Optional[float] = None) -> list:
        """Async version of fetch_stats using asyncio.to_thread.

        This method is exposed via RPC and can be called directly by the proxy.
        Returns serialized stats (JSON strings) that can be sent over RPC.
        """
        stats = await asyncio.to_thread(self.fetch_stats)
        # Serialize stats before sending over RPC (IterationStats objects are not picklable)
        return [self._stats_serializer(s) for s in stats]

    async def fetch_kv_cache_capacity_async(self) -> str:
        """Async version of fetch_kv_cache_capacity using asyncio.to_thread."""
        capacity = await asyncio.to_thread(self.fetch_kv_cache_capacity)
        return self._kv_cache_capacity_serializer(capacity)

    async def fetch_openengine_discovery_async(self) -> str:
        """Serialize startup discovery separately from KV capacity."""
        discovery = await asyncio.to_thread(self.fetch_openengine_discovery)
        return self._kv_cache_capacity_serializer(discovery)

    async def fetch_kv_cache_load_async(self) -> str:
        """Async version of fetch_kv_cache_load using asyncio.to_thread."""
        load = await asyncio.to_thread(self.fetch_kv_cache_load)
        return self._kv_cache_load_serializer(load)

    async def fetch_kv_cache_events_async(self, timeout: Optional[float] = None) -> list:
        """Async version of fetch_kv_cache_events using asyncio.to_thread.

        This method is exposed via RPC and can be called directly by the proxy.
        Returns serialized events (JSON strings) that can be sent over RPC.
        """
        events = await asyncio.to_thread(self.fetch_kv_cache_events)
        # Serialize events before sending over RPC
        return [self._kv_cache_events_serializer(e) for e in events]
