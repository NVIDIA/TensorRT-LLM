# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import sys
from array import array
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from datetime import timedelta
from pathlib import Path
from queue import Queue
from threading import Condition, Event, Lock, current_thread, local
from time import monotonic
from typing import Literal, Optional

import nvtx
import torch

from tensorrt_llm._utils import mpi_comm
from tensorrt_llm.llmapi.utils import enable_llm_debug, logger_debug

from .._utils import mpi_rank
from ..llmapi.llm_args import BaseLlmArgs
from ..llmapi.tokenizer import TokenizerBase
from ..logger import set_level
from ._load_balance_env import uses_collective_shutdown
from .base_worker import BaseWorker
from .request import GenerationRequest
from .rpc import RPCServer
from .rpc.rpc_common import RPCRequest
from .rpc_worker_mixin import RpcWorkerMixin
from .utils import PostprocWorkerConfig, RequestError

_RPC_SHUTDOWN_RETRY = "retry"
_RPC_SHUTDOWN_COMMIT = "commit"
_RPC_SHUTDOWN_ABORT = "abort"


class RpcCleanupError(RuntimeError):
    """All ranks finished a failed cleanup attempt and can retry together."""


class RpcWorker(RpcWorkerMixin, BaseWorker):
    """
    A RPC wrapper for the BaseWorker class.

    Actions:
        - `setup_engine`: Setup the engine.
        - `submit`: Submit a request to the worker.
        - `fetch_responses`: Fetch the latest responses from engine.
        - `fetch_stats`: Fetch the latest stats from engine.
        - `fetch_kv_cache_events`: Fetch the latest kv cache events from engine.
        - `shutdown`: Shutdown the worker.
    """

    # Default number of RPC server workers
    # Increased to handle concurrent requests and prevent thread pool exhaustion
    # Need enough workers for: submit requests + fetch_responses + other operations
    # Can be overridden via constructor parameter
    DEFAULT_NUM_WORKERS = 32

    # Default timeout for fetch_responses in seconds
    # This is a short timeout to prevent blocking the event loop while still allowing
    # responses to be fetched efficiently. The value is tuned to balance responsiveness
    # and CPU usage. Can be overridden via constructor parameter.
    DEFAULT_FETCH_TIMEOUT = 0.1

    def __init__(
        self,
        is_llm_executor: Optional[bool] = None,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        llm_args: Optional[BaseLlmArgs] = None,
        num_workers: Optional[int] = None,
        fetch_timeout: Optional[float] = None,
    ) -> None:
        # A partial construction or failed setup cannot join collective teardown.
        self._submit_local = local()
        self._rpc_shutdown_lock = Lock()
        self._rpc_shutdown_state: Literal["starting", "running", "closing",
                                          "retryable", "ready", "committed",
                                          "aborting"] = "starting"
        super().__init__(
            postproc_worker_config=postproc_worker_config,
            is_llm_executor=is_llm_executor,
            hf_model_dir=hf_model_dir,
            tokenizer=tokenizer,
            llm_args=llm_args,
        )

        # Configure number of RPC workers
        self.num_workers = num_workers if num_workers is not None else self.DEFAULT_NUM_WORKERS

        # Configure fetch timeout
        self._fetch_timeout = fetch_timeout if fetch_timeout is not None else self.DEFAULT_FETCH_TIMEOUT

        # Extract garbage_collection_gen0_threshold from llm_args if available
        self.garbage_collection_gen0_threshold = (
            llm_args.garbage_collection_gen0_threshold if llm_args is not None
            and hasattr(llm_args, 'garbage_collection_gen0_threshold') else
            None)
        self.shutdown_event = Event()
        self._rpc_collective_shutdown = False
        self._engine_condition = Condition()
        self._active_calls = 0
        self._stream_claimed = False
        self._submit_error: BaseException | None = None
        self._draining_engine = None
        self._rpc_failure: BaseException | None = None
        self._setup_requested = Event()
        self._setup_result: Future[None] | None = None

        self._response_queue = Queue()
        self.set_result_queue(self._response_queue)

    @property
    def _rpc_control_methods(self) -> dict[str, Callable[[], object]]:
        setup = self._setup_rank_zero if self._setup_result is None else self._await_setup
        return {
            "setup_engine": setup,
            "shutdown": self._shutdown_from_rpc,
            "commit_shutdown": self.commit_shutdown,
        }

    @property
    def _rpc_request_disposers(
            self) -> dict[str, Callable[[GenerationRequest], None]]:
        return {"submit": self._discard_submit}

    @staticmethod
    def _discard_submit(request: GenerationRequest) -> None:
        if request.multimodal_params is None and request.disaggregated_params is None:
            return
        from ..inputs.multimodal import release_unsubmitted_exports
        from .zmq_wire.tensor_handles import release_external_tensor_handle

        release_unsubmitted_exports(request.multimodal_params,
                                    request.disaggregated_params,
                                    release=release_external_tensor_handle)

    @staticmethod
    def _rpc_compact_request(req: RPCRequest) -> Callable[[], None] | None:
        """Store an unaliased encoder list as int32 only in the receive queue."""
        if (req.method_name != "submit" or len(req.args) != 1 or req.kwargs
                or type(req.args[0]) is not GenerationRequest):
            return None
        request = req.args[0]
        tokens = getattr(request, "encoder_input_token_ids", None)
        # Each object has one owner, one local and the getrefcount argument.
        if (type(tokens) is not list or not tokens
                or sys.implementation.name != "cpython"
                or sys.getrefcount(request) != 3 or sys.getrefcount(tokens) != 3
                or not all(type(token) is int for token in tokens)):
            return None
        try:
            packed = array("i", tokens)
        except OverflowError:
            return None
        if packed.itemsize != 4:
            return None
        request.encoder_input_token_ids = None

        def restore() -> None:
            request.encoder_input_token_ids = packed.tolist()

        return restore

    def _setup_rank_zero(self) -> None:
        try:
            self.setup_engine()
        except CancelledError as error:
            # asyncio converts this exception to task cancellation at either
            # future bridge. A cancelled loader still needs an RPC error reply.
            raise RuntimeError(
                f"RPC engine setup cancelled: {error}") from error

    async def _await_setup(self) -> None:
        """Let the daemon rank task run the setup barrier and model load."""
        self._setup_requested.set()
        assert self._setup_result is not None
        await asyncio.wrap_future(self._setup_result)
        # CUDA selects the device per thread. Include the RPC loop and the
        # default executor that runs both sync handlers and asyncio.to_thread.
        engine = getattr(self, "engine", None)
        device = getattr(engine, "device_id", None)
        if device is not None:
            torch.cuda.set_device(device)
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(initializer=torch.cuda.set_device,
                                   initargs=(device, )))

    def setup_engine(self) -> None:
        # Force all the ranks to wait here, and start creating the executor simultaneously.
        # Only call barrier if we have multiple ranks to avoid hanging in single-process tests
        if mpi_comm().Get_size() > 1:
            mpi_comm().barrier()

        super().setup_engine()
        self._rpc_shutdown_state = "running"

    def submit(self, request: GenerationRequest):
        # Include deferred rejection publication in the shutdown fence.
        with self._engine_condition:
            self._active_calls += 1
        self._submit_local.defer_shutdown = False
        try:
            return super().submit(request)
        finally:
            deferred = self._submit_local.defer_shutdown
            del self._submit_local.defer_shutdown
            self._finish_call()
            if deferred:
                self._shutdown(from_submit=True)

    def _poll_engine(self, timeout: float) -> tuple[list, BaseException | None]:
        if self._rpc_shutdown_state != "running":
            return [], None
        if timeout <= self.DEFAULT_FETCH_TIMEOUT:
            return super()._poll_engine(timeout)
        # Slice only the engine wait. Preserve early wakeups and the caller's
        # original deadline even when the engine has no responses.
        start = monotonic()
        deadline = start + timeout
        while True:
            until = min(deadline, start + self.DEFAULT_FETCH_TIMEOUT)
            responses, error = super()._poll_engine(until - start)
            start = monotonic()
            if (responses or error is not None or start >= deadline
                    or start < until or self._rpc_shutdown_state != "running"):
                return responses, error

    def fetch_responses(self, timeout: float | None = None) -> list:
        """Fetch one batch without taking the collective subscriber's final drain."""
        with self._engine_condition:
            admitted = self._rpc_shutdown_state == "running"
            if admitted:
                self._active_calls += 1
        if not admitted:
            if self._rpc_collective_shutdown:
                return []
            return self._dispatch_responses([], None)
        try:
            responses, error = self._poll_engine(
                self._fetch_timeout if timeout is None else timeout)
            if self._rpc_collective_shutdown and self._rpc_shutdown_state != "running":
                # Leave this poll's data and all deferred rejections for the stream.
                if responses:
                    self._await_response_helper.responses_handler([
                        response for response in responses
                        if response is not None
                    ])
                return []
            return self._dispatch_responses(responses, error)
        finally:
            self._finish_call()

    def _fetch_stream_batch(self) -> tuple[list, BaseException | None, bool]:
        engine = None
        with self._engine_condition:
            running = self._rpc_shutdown_state == "running"
            if running:
                self._active_calls += 1
            elif self._rpc_collective_shutdown or self._submit_error is not None:
                # Only the subscriber consumes this reference. Cleanup can
                # fail or block on a peer before rank zero publishes finals.
                engine = self._draining_engine
                if self._active_calls or (engine is not None and
                                          not engine.shutdown_event.is_set()):
                    self._engine_condition.wait(
                        timeout=self.DEFAULT_FETCH_TIMEOUT)
                    return [], None, False
                self._draining_engine = None
            else:
                return [], None, True

        finished = True
        try:
            if running:
                try:
                    responses, error = self._poll_engine(self._fetch_timeout)
                finally:
                    self._finish_call()
            elif engine is not None:
                responses = engine.await_responses(timeout=timedelta(0))
                error = engine.execution_error
            else:
                responses, error = [], None

            # The proxy receives failures for unmatched requests in the
            # terminal frame. Fire-and-forget submit has no error reply.
            batch = self._dispatch_responses(responses, None)
            if not running and error is None:
                error = self._submit_error
            finished = not running or error is not None
            return batch, error, finished
        finally:
            if finished:
                for client_id in list(getattr(self, "_results", ())):
                    self._pop_result(client_id)

    async def fetch_responses_loop_async(self) -> AsyncGenerator[list, None]:
        """Publish rank-zero finals before the terminal stream frame."""
        with self._engine_condition:
            if self._stream_claimed:
                raise RuntimeError(
                    "The RPC response stream already has a subscriber")
            self._stream_claimed = True
        while not self.shutdown_event.is_set():
            batch, error, finished = await self._poll_responses(
                self._fetch_stream_batch)
            if batch:
                yield batch
            if isinstance(error, Exception):
                raise error
            if finished:
                return

    def _finish_call(self) -> None:
        with self._engine_condition:
            self._active_calls -= 1
            if not self._active_calls and self._rpc_shutdown_state != "running":
                self._engine_condition.notify_all()

    def _shutdown_from_rpc(self) -> None:
        # Lifecycle controls run outside the loop's CUDA-initialized pool.
        device = getattr(getattr(self, "engine", None), "device_id", None)
        if device is not None:
            torch.cuda.set_device(device)
        self.shutdown()

    def _enqueue_request(
            self,
            request: GenerationRequest,
            result_wait_queue=None,
            *,
            enqueue_guard: Optional[AbstractContextManager[None]] = None
    ) -> int:
        # Reject inside BaseWorker.submit so it still releases request handles.
        with self._engine_condition:
            if self._rpc_shutdown_state != "running":
                raise RequestError("RPC worker is shutting down")
        return super()._enqueue_request(request,
                                        result_wait_queue,
                                        enqueue_guard=enqueue_guard)

    def shutdown(self) -> None:
        # A fatal background error calls shutdown from inside submit. Publish
        # the failure before releasing admission or waiting for another owner.
        if hasattr(self._submit_local, "defer_shutdown"):
            self._submit_error = self._fatal_error
            self._submit_local.defer_shutdown = True
            return
        self._shutdown(from_submit=False)

    def _shutdown(self, *, from_submit: bool) -> None:
        with self._rpc_shutdown_lock:
            if from_submit and self._rpc_shutdown_state != "running":
                return
            if self._rpc_shutdown_state in ("starting", "ready", "aborting"):
                return
            if self._rpc_shutdown_state in ("closing", "committed"):
                if not self._rpc_collective_shutdown:
                    self.shutdown_event.set()
                if self._rpc_shutdown_state == "closing":
                    raise RuntimeError(
                        "Previous RPC shutdown did not converge across ranks")
                return
            retry = self._rpc_shutdown_state == "retryable"
            with self._engine_condition:
                self._rpc_shutdown_state = "closing"
                engine = getattr(self, "engine", None)
                if (self._rpc_collective_shutdown and not retry
                        and getattr(engine, "shutdown_all_ranks", False)
                        and mpi_rank() == 0):
                    self._draining_engine = engine
                self._engine_condition.wait_for(lambda: not self._active_calls)
                if not self._rpc_collective_shutdown:
                    # After a failed submit, keep the server alive until the
                    # proxy receives the stream failure and requests shutdown.
                    if not from_submit:
                        self.shutdown_event.set()
                    self._engine_condition.notify_all()

            if not self._rpc_collective_shutdown:
                super().shutdown()
                self._rpc_shutdown_state = "committed"
                return

            try:
                if retry and mpi_rank() == 0:
                    mpi_comm().bcast(_RPC_SHUTDOWN_RETRY, root=0)
                self._cleanup_collectively()
            except BaseException as error:
                # Only a completed allgather permits a coordinated retry.
                self._collective_shutdown_failed = True
                if not isinstance(error, RpcCleanupError):
                    self._rpc_failure = error
                raise

    def _cleanup_collectively(self) -> None:
        local_error = None
        try:
            super().shutdown()
        except BaseException as error:
            local_error = error

        with self._engine_condition:
            # A failed submit has no reply. If cleanup failed before the
            # loop stopped, the proxy needs the stream error to request a retry.
            engine = self._draining_engine
            if (engine is not None and not engine.shutdown_event.is_set() and
                (local_error is None or self._submit_error is not None)):
                self._draining_engine = None
            self._engine_condition.notify_all()

        # Do not acknowledge rank zero until every rank has completed cleanup.
        # A peer-only failure must be reported to the client as well, otherwise
        # a shared MPI pool could be reused while that peer is still tearing down.
        local_failure = (None if local_error is None else
                         f"{type(local_error).__name__}: {local_error}")
        failures = mpi_comm().allgather(local_failure)
        failures = [
            f"rank {rank}: {failure}" for rank, failure in enumerate(failures)
            if failure is not None
        ]
        if failures:
            # The followers now wait for a retry command from rank zero.
            self._rpc_shutdown_state = "retryable"
            raise RpcCleanupError("RPC worker shutdown failed: " +
                                  "; ".join(failures)) from local_error

        self._collective_shutdown_failed = False
        self._rpc_shutdown_state = "ready"
        logger_debug(f"[worker] RpcWorker #{mpi_rank()} is shutdown",
                     color="yellow")

    def _check_rpc_transport_shutdown(self) -> None:
        # A transport stop cannot replace the command that releases followers.
        if self._rpc_collective_shutdown and self._rpc_shutdown_state in (
                "closing", "ready", "retryable", "aborting"):
            raise RuntimeError(
                "Cannot stop RPC transport before collective shutdown commits")

    def commit_shutdown(self) -> None:
        """Commit an all-rank cleanup after its RPC response was acknowledged."""
        with self._rpc_shutdown_lock:
            if self._rpc_shutdown_state == "committed":
                return
            if mpi_rank() != 0:
                raise RuntimeError("Only RPC rank zero may commit shutdown")
            if self._rpc_shutdown_state != "ready":
                raise RuntimeError(
                    "RPC worker cleanup has not completed on every rank")
            self._rpc_shutdown_state = "closing"
            try:
                mpi_comm().bcast(_RPC_SHUTDOWN_COMMIT, root=0)
            except BaseException as error:
                self._collective_shutdown_failed = True
                self._rpc_failure = error
                raise
            self._rpc_shutdown_state = "committed"

    def _on_rpc_response(self,
                         method: str,
                         success: bool,
                         sent: bool | None = True) -> None:
        """Treat only the original reply as an acknowledgement of the outcome."""
        if method == "setup_engine" and (not success or not sent):
            # Even a delivered failure can leave peers in setup collectives.
            # No finalizer can safely shut down a partially loaded engine.
            self._collective_shutdown_failed = True
            self._rpc_shutdown_state = "starting"
            self._rpc_failure = RuntimeError(
                "RPC setup_engine failed"
                if sent else "Failed to send RPC setup_engine reply")
            self.shutdown_event.set()
            self._setup_requested.set()
        elif method in ("shutdown", "commit_shutdown"):
            state = self._rpc_shutdown_state
            if (self._rpc_collective_shutdown and not sent
                    and state in ("ready", "retryable", "committed")):
                self._collective_shutdown_failed = True
                self._rpc_failure = RuntimeError(
                    f"Failed to send RPC {method} reply")
                if state != "committed":
                    # Only after allgather are the followers waiting for a command.
                    self._rpc_shutdown_state = "aborting"
            if self._rpc_failure is not None or state == "committed":
                self.shutdown_event.set()

    def start(self):
        pass

    @staticmethod
    def main_task(
        rpc_addr: str,
        *,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        llm_args: Optional[BaseLlmArgs] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        **kwargs,
    ) -> None:
        nvtx.push_range(f"RpcWorker.main_task_{mpi_rank()}", color="pink")

        if enable_llm_debug():
            set_level("debug")

        # Step 1: Create the worker instance
        worker = RpcWorker(
            is_llm_executor=is_llm_executor,
            llm_args=llm_args,
            postproc_worker_config=postproc_worker_config,
            hf_model_dir=hf_model_dir,
            tokenizer=tokenizer,
        )
        # Per-layer dynamic and adaptive EPLB need the two-phase shutdown.
        # Other configurations keep rank-local teardown.
        worker._rpc_collective_shutdown = uses_collective_shutdown(llm_args)

        if mpi_rank() != 0:
            # The non-leader worker will setup the engine immediately.
            # The leader worker will wait for the RPC call to propagate the
            # potential error.
            logger_debug(
                f"[worker] Worker {mpi_rank()} is setting up the engine",
                color="yellow")
            worker.setup_engine()
            # Rank zero publishes the shutdown request. Every follower waits
            # for its broadcast sentinel, then runs the same finalize path so
            # model-owned EP collectives remain rank-aligned.
            if worker._rpc_collective_shutdown:
                worker.engine.wait_shutdown()
            while worker._rpc_collective_shutdown:
                shutdown_error = None
                try:
                    worker.shutdown()
                except RpcCleanupError as error:
                    shutdown_error = error
                command = mpi_comm().bcast(None, root=0)
                if command == _RPC_SHUTDOWN_COMMIT:
                    if shutdown_error is not None:
                        raise shutdown_error
                    worker._rpc_shutdown_state = "committed"
                    worker.shutdown_event.set()
                    break
                if command == _RPC_SHUTDOWN_ABORT:
                    worker._collective_shutdown_failed = True
                    worker._rpc_shutdown_state = "aborting"
                    raise RuntimeError(
                        "Rank zero failed to send the RPC shutdown reply"
                    ) from shutdown_error
                if command != _RPC_SHUTDOWN_RETRY:
                    raise RuntimeError(
                        f"Unexpected RPC shutdown command: {command!r}"
                    ) from shutdown_error

        else:
            logger_debug(
                f"[worker] Worker {mpi_rank()} is creating the RPC service with {worker.num_workers} workers",
                color="yellow")
            # Step 2: Create the RPC service, it will expose all the APIs of the worker as remote call to the client
            # Set num_workers to larger than 1 since there are some streaming tasks runs infinitely, such as await_responses_async.
            hmac_key: bytes = kwargs["hmac_key"]
            # MpiCommSession runs rank zero on a daemon. A pool thread stuck
            # in the setup barrier would block Python exit after a peer failure.
            if current_thread().daemon:
                worker._setup_result = Future()
            rpc_server = RPCServer(worker,
                                   num_workers=worker.num_workers,
                                   hmac_key=hmac_key)
            rpc_server.bind(rpc_addr)
            rpc_server.start()
            logger_debug(f"[worker] RPC server {mpi_rank()} is started",
                         color="yellow")

            try:
                if worker._setup_result is not None:
                    worker._setup_requested.wait()
                    if not worker.shutdown_event.is_set():
                        try:
                            worker._setup_rank_zero()
                        except Exception as error:
                            worker._setup_result.set_exception(error)
                        else:
                            worker._setup_result.set_result(None)
                worker.shutdown_event.wait()
                if worker._rpc_shutdown_state == "aborting":
                    mpi_comm().bcast(_RPC_SHUTDOWN_ABORT, root=0)
                if worker._rpc_failure is not None:
                    raise worker._rpc_failure
            finally:
                rpc_server.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()
        return True
