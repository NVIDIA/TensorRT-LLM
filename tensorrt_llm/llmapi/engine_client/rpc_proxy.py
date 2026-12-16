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
import json
import threading
from concurrent.futures import FIRST_EXCEPTION, Future, wait
from typing import List, Optional, Union

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.mpi_session import (MpiCommSession, MpiPoolSession, MpiSession,
                                     RemoteMpiCommSessionClient,
                                     validate_session_world_size)
from ...executor.request import GenerationRequest
from ...executor.rpc.rpc_common import RPCError
from ...executor.rpc_worker import RpcWorker
from ...executor.utils import (EngineDeadError, PostprocWorkerConfig,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env)
from ...logger import logger
from ..utils import AsyncQueue, logger_debug, print_colored
from .executor import GenerationExecutor
from .result import GenerationResult, IterationResult
from .rpc_proxy_mixin import RpcExecutorMixin


class GenerationExecutorRpcProxy(RpcExecutorMixin, GenerationExecutor):

    # Bound each collective RPC and each batch of MegaMoE shutdown tasks.
    _COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0

    def __init__(
        self,
        worker_kwargs: dict,
        model_world_size: int = 1,
        mpi_session: Optional[MpiSession] = None,
        *,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
    ):
        """Args:
        worker_kwargs: kwargs for the rpc worker
        model_world_size: the world size of the model
        mpi_session: the mpi session to use
        postproc_worker_config: the postproc worker config
        is_llm_executor: whether this is an llm executor
        """
        self.init_rpc_executor()

        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )

        super().__init__(
            num_postprocess_workers=postproc_worker_config.
            num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_worker_config.
            postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor,
        )

        self.model_world_size = model_world_size
        self._responses_drained = threading.Event()
        self._create_mpi_session(model_world_size, mpi_session)

        # Inject the generated HMAC key into worker_kwargs for workers
        worker_kwargs['hmac_key'] = self.hmac_key
        self.worker_kwargs = worker_kwargs

        try:
            self.launch_workers()
            self._has_megamoe_buffers = self.setup_engine_remote() is True
        except BaseException as failure:
            # A rejected setup leaves the rank-zero server waiting for the
            # proxy. Its reply has arrived, so it can now stop serving.
            self._shutdown_event.set()
            if isinstance(failure,
                          RPCError) and not self._uses_collective_shutdown():
                try:
                    self.shutdown_remote()
                except RPCError as error:
                    logger.warning(f"Failed to stop the RPC worker: {error}")
            try:
                self.rpc_client.close()
            except Exception as error:
                logger.warning(f"Failed to close the RPC client: {error}")
            if self._owns_mpi_session:
                # Not every peer necessarily completed setup.
                try:
                    self.mpi_session.shutdown(wait=False)
                except Exception as error:
                    logger.warning(f"Failed to stop MPI workers: {error}")
            raise

        # Setup main loop after engine is ready
        self._setup_mainloop_with_tasks()

    def launch_workers(self):
        logger.debug("Launching workers")
        assert self.mpi_session is not None
        # Keep the futures: on an externally owned (shared) session, shutdown
        # waits on them so worker teardown finishes before the pool is reused.
        self.worker_futures = self.mpi_session.submit(RpcWorker.main_task,
                                                      rpc_addr=self.rpc_addr,
                                                      **self.worker_kwargs)

    def _setup_mainloop_with_tasks(self):
        """Setup mainloop with tasks needed for RpcProxy.

        Note: Stats and kv_events are now fetched on-demand via direct RPC calls
        (get_stats, aget_stats, get_kv_events, aget_kv_events), not via streaming loops.
        """
        tasks = [
            self._fetch_responses_loop_async,
        ]
        # Call mixin's setup_mainloop with custom tasks
        self.setup_mainloop(tasks=tasks, thread_name="rpc_proxy_main_loop")

    def get_stats(self, timeout: float) -> List[dict]:
        """Get iteration statistics from the runtime via RPC.

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            List[dict]: A list of runtime stats as dict.
        """
        try:
            stats = self.rpc_client.fetch_stats_wait_async(
                timeout=timeout).remote(
                    timeout=None if timeout is None else timeout + 1.0)
            return [json.loads(s) if isinstance(s, str) else s for s in stats]
        except Exception as e:
            logger.debug(f"Error fetching stats via RPC: {e}")
            return []

    def get_kv_cache_capacity(self) -> dict:
        """Get static primary/GPU KV cache capacity from the runtime via RPC."""
        try:
            capacity = self.rpc_client.fetch_kv_cache_capacity_async().remote(
                timeout=1.0)
            if isinstance(capacity, str):
                capacity = json.loads(capacity)
            return capacity if isinstance(capacity, dict) else {}
        except (RPCError, json.JSONDecodeError) as e:
            logger.debug(f"Error fetching kv cache capacity via RPC: {e}")
            return {}

    def get_openengine_discovery(self) -> dict:
        """Get startup OpenEngine discovery through its dedicated worker RPC."""
        try:
            discovery = self.rpc_client.fetch_openengine_discovery_async(
            ).remote(timeout=1.0)
            if isinstance(discovery, str):
                discovery = json.loads(discovery)
            return discovery if isinstance(discovery, dict) else {}
        except (RPCError, json.JSONDecodeError) as error:
            logger.debug(
                f"Error fetching OpenEngine discovery via RPC: {error}")
            return {}

    def get_kv_cache_load(self) -> dict:
        """Get a primary/GPU KV cache load snapshot via RPC."""
        try:
            load = self.rpc_client.fetch_kv_cache_load_async().remote(
                timeout=1.0)
            if isinstance(load, str):
                load = json.loads(load)
            return load if isinstance(load, dict) else {}
        except (RPCError, json.JSONDecodeError) as e:
            logger.debug(f"Error fetching kv cache load via RPC: {e}")
            return {}

    def get_startup_metrics(self) -> dict | None:
        """Get rank-0 startup metrics, or ``None`` if the RPC is unavailable."""
        try:
            metrics = self.rpc_client.get_startup_metrics().remote()
            return metrics if isinstance(metrics, dict) else None
        except RPCError as e:
            logger.warning(f"Error fetching startup metrics via RPC: {e}")
            return None

    def get_engine_config(self) -> dict:
        """Get rank-0 resolved engine config metadata via RPC."""
        try:
            config = self.rpc_client.get_engine_config().remote()
            return config if isinstance(config, dict) else {}
        except RPCError as e:
            logger.debug(f"Error fetching engine config via RPC: {e}")
            return {}

    def aget_stats(self, timeout: float) -> IterationResult:
        """Get iteration statistics from the runtime via RPC (async).

        Args:
            timeout (float): Max wait time in seconds for the RPC call.

        Returns:
            IterationResult: An async iterable object containing runtime stats.
        """
        self._maybe_initialize_iteration_results()

        if self._iter_stats_result is None:
            print_colored("Iteration statistics are not available yet.\n",
                          "yellow")
            from .executor import empty_async_iterable
            return empty_async_iterable()

        # Fetch stats via RPC and populate the result
        try:
            stats = self.rpc_client.fetch_stats_wait_async(
                timeout=timeout).remote(
                    timeout=None if timeout is None else timeout + 1.0)
        except Exception:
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
        try:
            # Events are already serialized by the worker's fetch_kv_cache_events_wait_async()
            events = self.rpc_client.fetch_kv_cache_events_wait_async(
                timeout=timeout).remote()
            return [json.loads(e) if isinstance(e, str) else e for e in events]
        except Exception as e:
            logger.debug(f"Error fetching kv events via RPC: {e}")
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
            events = self.rpc_client.fetch_kv_cache_events_wait_async(
                timeout=timeout).remote()
        except Exception:
            events = []

        for event in events:
            self._iter_kv_events_result.queue.put(event)

        self._iter_kv_events_result.set_timeout(timeout)
        return self._iter_kv_events_result

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: Optional[dict] = None,
        non_block: bool = False,
        unique_reply_rank: Optional[int] = None,
        target_ranks: Optional[Union[int, List[int]]] = None,
    ) -> List:
        """Execute a method call on the rank-0 RpcWorker via the RPC client.

        Rank-0 RPC shim.  ``sleep`` and ``wakeup`` are allowed for
        ``model_world_size > 1``; all other methods require
        ``model_world_size == 1``.  See
        :meth:`~tensorrt_llm.llmapi.engine_client.proxy.GenerationExecutorProxy.collective_rpc`
        for details.

        Args:
            method: Name of the
                :class:`~tensorrt_llm.executor.rpc_worker.RpcWorker` method
                to invoke.
            args: Positional arguments forwarded to the worker method.
            kwargs: Keyword arguments forwarded to the worker method.
            non_block: If ``True``, return a ``Future`` without waiting.
            unique_reply_rank: Must be ``None``.
            target_ranks: Must be ``None``.

        Returns:
            A list containing the single return value (blocking) or a list
            containing the pending :class:`~concurrent.futures.Future`
            (non-blocking).

        Raises:
            NotImplementedError: If ``model_world_size > 1`` and the method
                is not in the allowed-methods set (currently ``sleep`` and
                ``wakeup``), or if ``unique_reply_rank`` or ``target_ranks``
                are provided.
        """
        _check_collective_rpc_guard(self.model_world_size,
                                    unique_reply_rank,
                                    target_ranks,
                                    method=method)
        kwargs = kwargs or {}
        remote_call = getattr(self.rpc_client, method)(*args, **kwargs)
        if non_block:
            return [remote_call.remote_future()]
        return [remote_call.remote()]

    def get_data_transceiver_state(self) -> bytes:
        """Get serialized DataTransceiverState from worker runtime via RPC."""
        return self.rpc_client.get_data_transceiver_state().remote()

    def setup_engine_remote(self):
        return self.rpc_client.setup_engine().remote(need_response=True)

    def _uses_collective_shutdown(self) -> bool:
        return uses_collective_shutdown(
            getattr(self, "worker_kwargs", {}).get("llm_args"))

    def submit(self, request: GenerationRequest) -> GenerationResult:
        if self.doing_shutdown and self._has_megamoe_buffers:
            raise EngineDeadError(RuntimeError("Executor is shutting down"))
        return super().submit(request)

    def handle_responses(self, responses: list[GenerationResult]) -> bool:
        handled = super().handle_responses(responses)
        if self.doing_shutdown and self._has_megamoe_buffers and not self._results:
            self._responses_drained.set()
        return handled

    def _drain_requests(self) -> None:
        """Keep receiving replies while the worker drains existing requests."""
        # Each RPC waits briefly on PyExecutor.shutdown_event. A healthy
        # generation can span many such waits; a lost RPC still has a deadline.
        timeout = self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        check = getattr(self.mpi_session, "check_worker_error", None)
        while True:
            for future in self.worker_futures:
                if future.done():
                    future.result()
            # A lost pool manager can leave every future pending. The remote
            # launcher reports worker failures through this channel as well.
            if check is not None:
                error = check()
                if error is not None:
                    raise error
            drained = self.rpc_client.drain_requests().remote(timeout=timeout)
            if drained is True:
                break
            if drained is not False:
                raise RuntimeError("Invalid RPC request drain acknowledgment")

        # The final responses can still be on the wire after the engine
        # publishes them. An empty result table alone says nothing about
        # outstanding execution or model-owned resources.
        if self._results and not self._responses_drained.wait(timeout):
            raise TimeoutError("Timed out receiving the last RPC responses")

    def shutdown_remote(self):
        logger_debug("Shutting down rpc remote", color="yellow")
        if not self._uses_collective_shutdown():
            self.rpc_client.shutdown().remote(need_response=False)
            return
        # Cleanup must be acknowledged before main_task is allowed to close the
        # server. The second RPC commits that acknowledged all-rank result; its
        # response is sent before RpcWorker wakes main_task. The timeout keeps
        # a dead rank zero from hanging the caller, e.g. an atexit shutdown.
        timeout = self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        self.rpc_client.shutdown().remote(timeout=timeout, need_response=True)
        self.rpc_client.commit_shutdown().remote(timeout=timeout,
                                                 need_response=True)

    def abort_request(self, request_id: int) -> None:
        return self.rpc_client.abort_request(request_id).remote()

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
        return self.rpc_client.start_engine_profile(
            output_dir=output_dir,
            num_steps=num_steps,
            start_step=start_step,
            activities=activities,
            with_stack=with_stack,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            profile_prefix=profile_prefix).remote(need_response=True)

    def stop_profile(self) -> None:
        return self.rpc_client.stop_engine_profile().remote(need_response=True)

    def shutdown(self):
        if self._shutdown_event.is_set() or self.doing_shutdown:
            return
        collective = self._uses_collective_shutdown()
        drain = not collective and self._has_megamoe_buffers
        self.doing_shutdown = True
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")

        shutdown_errors = []
        if drain:
            try:
                self._drain_requests()
            except BaseException as error:
                shutdown_errors.append(error)
        self._shutdown_event.set()

        # Collective cleanup can retry before commit. After commit, the
        # server exits and a failed worker or release must stop pool reuse.
        try:
            self.shutdown_remote()
        except BaseException as error:
            if collective:
                self.doing_shutdown = False
                self._shutdown_event.clear()
            if not drain:
                raise
            shutdown_errors.append(error)

        if self.main_loop and self.main_loop_task_obj:
            logger_debug("Cancelling main loop task.", color="yellow")
            try:
                self.main_loop.call_soon_threadsafe(
                    self.main_loop_task_obj.cancel)
            except Exception as e:
                logger_debug(f"Error cancelling main loop task: {e}",
                             color="yellow")

        if self.main_loop_thread and threading.current_thread(
        ) != self.main_loop_thread:
            self.main_loop_thread.join(timeout=2.0)
            if self.main_loop_thread.is_alive():
                logger.warning("Main loop thread did not exit gracefully")

        if drain and shutdown_errors:
            # The response stream has stopped; no worker can wake these callers.
            for result in list(self._results.values()):
                try:
                    result.queue.put(EngineDeadError(shutdown_errors[0]))
                except AsyncQueue.EventLoopShutdownError:
                    # A caller's loop can already be gone at interpreter exit.
                    continue
                except RuntimeError as error:
                    logger.warning(f"Failed to notify an RPC caller: {error}")
            self._results.clear()

        if self.mpi_session is not None:
            if not shutdown_errors and (collective or drain
                                        or not self._owns_mpi_session):
                try:
                    self._join_workers()
                except BaseException as error:
                    shutdown_errors.append(error)
            if shutdown_errors:
                retire = getattr(
                    self.mpi_session, "retire",
                    getattr(self.mpi_session, "release_exit_joins", None))
                if retire is not None:
                    try:
                        retire()
                    except Exception as error:
                        logger.warning(
                            f"Failed to retire the MPI session: {error}")

            if self._owns_mpi_session:
                logger_debug("Shutting down mpi session", color="yellow")
                try:
                    self.mpi_session.shutdown()
                except BaseException as error:
                    shutdown_errors.append(error)
            logger_debug("Mpi session shutdown", color="yellow")
            self.mpi_session = None

        try:
            self.rpc_client.close()
        except BaseException as error:
            shutdown_errors.append(error)

        if shutdown_errors:
            raise shutdown_errors[0]

    def _drain(self,
               futures: list[Future],
               *,
               wait_for_failure: bool = False) -> bool:
        """Wait for all ranks, even if one fails, before checking results."""
        if len(futures) != self.model_world_size:
            raise RuntimeError("Incomplete MPI task submission during shutdown")
        if wait_for_failure:
            # Unrelated models have no shutdown deadline. Bound the
            # remaining wait as soon as a worker reports an error.
            wait(futures, return_when=FIRST_EXCEPTION)
        done, pending = wait(futures,
                             timeout=self._COLLECTIVE_SHUTDOWN_TIMEOUT_S)
        errors = [error for f in done if (error := f.exception()) is not None]
        if errors:
            raise errors[0]
        if pending:
            raise TimeoutError("Timed out waiting for MPI shutdown tasks")
        return any(f.result() is True for f in done)

    def _join_workers(self) -> None:
        """Quiesce all ranks before retiring buffers on a reusable pool."""
        session = self.mpi_session
        assert session is not None
        if self.worker_futures or isinstance(session,
                                             (MpiPoolSession, MpiCommSession)):
            retire = self._drain(self.worker_futures,
                                 wait_for_failure=not self._has_megamoe_buffers)
            if not retire or self._owns_mpi_session:
                return
        elif not self._has_megamoe_buffers:
            return

        from ...executor.worker import _release_megamoe_symm_buffers

        if isinstance(session, RemoteMpiCommSessionClient):
            session.submit_cleanup(_release_megamoe_symm_buffers,
                                   n_workers=self.model_world_size,
                                   timeout=self._COLLECTIVE_SHUTDOWN_TIMEOUT_S)
        elif self.worker_futures:
            self._drain(session.submit(_release_megamoe_symm_buffers))
        else:
            # External sessions can omit futures. Their synchronous batch
            # starts only after every rank has finished the worker task.
            results = session.submit_sync(_release_megamoe_symm_buffers)
            if len(results) != self.model_world_size:
                raise RuntimeError("Incomplete MPI cleanup results")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()

    def _create_mpi_session(self, model_world_size: int,
                            mpi_session: Optional[MpiSession]):
        # Ownership is decided here, next to the create-vs-adopt branch: a
        # session this proxy created is shut down by it; an external one is
        # owned (and shut down) by the caller.
        mpi_process_pre_spawned: bool = get_spawn_proxy_process_env()
        if mpi_session is None:
            self._owns_mpi_session = True
            if mpi_process_pre_spawned:
                logger_debug('[proxy] create comm session ...\n', "yellow")
                self.mpi_session = create_mpi_comm_session(model_world_size)
            else:
                logger_debug('[proxy] create pool session ...\n', "yellow")
                self.mpi_session = MpiPoolSession(n_workers=model_world_size)
        else:
            validate_session_world_size(mpi_session, model_world_size)
            self._owns_mpi_session = False
            logger_debug('[proxy] using external mpi session ...\n', "yellow")
            self.mpi_session = mpi_session
