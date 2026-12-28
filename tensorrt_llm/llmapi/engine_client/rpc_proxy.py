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
import json
import threading
import weakref
from concurrent.futures import Future, wait
from typing import List, Optional, Union

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.mpi_session import (MpiPoolSession, MpiSession,
                                     RemoteMpiCommSessionClient,
                                     validate_session_world_size)
from ...executor.rpc.rpc_common import RPCError
from ...executor.rpc_worker import RpcWorker
from ...executor.standby import standby_role
from ...executor.utils import (EngineDeadError, PostprocWorkerConfig,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env)
from ...logger import logger
from ..utils import AsyncQueue, logger_debug, print_colored
from .executor import (GenerationExecutor, _fetch_managed_metadata,
                       _invoke_rank0_rpc)
from .result import IterationResult
from .rpc_proxy_mixin import RpcExecutorMixin


class GenerationExecutorRpcProxy(RpcExecutorMixin, GenerationExecutor):

    # Bound on each acknowledged RPC of the collective shutdown handshake.
    _COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
    _WORKER_ERROR_POLL_INTERVAL_S = 0.5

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
        self._create_mpi_session(model_world_size, mpi_session)

        from ..._torch.pyexecutor.forward_hot_reload import \
            propagate_startup_environment
        worker_kwargs = dict(worker_kwargs)
        if worker_kwargs.get("llm_args") is not None:
            worker_kwargs["llm_args"] = propagate_startup_environment(
                worker_kwargs["llm_args"], copy_args=True)

        # Inject the generated HMAC key into worker_kwargs for workers
        worker_kwargs['hmac_key'] = self.hmac_key
        self.worker_kwargs = worker_kwargs

        self.launch_workers()

        try:
            self.setup_engine_remote()
            self._setup_mainloop_with_tasks()
        except BaseException:
            self._monitor_workers = False
            if self._fatal_error is not None:
                try:
                    self.shutdown()
                except Exception as error:
                    logger.warning(f"RPC startup cleanup failed: {error}")
            raise

    def launch_workers(self):
        logger.debug("Launching workers")
        assert self.mpi_session is not None
        # Keep the futures: on an externally owned (shared) session, shutdown
        # waits on them so worker teardown finishes before the pool is reused.
        self.worker_futures = self.mpi_session.submit(RpcWorker.main_task,
                                                      rpc_addr=self.rpc_addr,
                                                      **self.worker_kwargs)

        proxy_ref = weakref.ref(self)

        def worker_done(future: Future) -> None:
            proxy = proxy_ref()
            if proxy is None:
                return
            error = (RuntimeError("MPI worker cancelled")
                     if future.cancelled() else future.exception())
            if error is not None:
                proxy._set_fatal_error(error)

        for future in self.worker_futures:
            future.add_done_callback(worker_done)

        # Remote sessions return no futures. A failed pool manager can also
        # leave every future pending. Monitor both before the first setup RPC.
        if isinstance(self.mpi_session,
                      (RemoteMpiCommSessionClient, MpiPoolSession)):
            self._monitor_workers = True

            def poll() -> None:
                proxy = proxy_ref()
                if (proxy is None or not proxy._monitor_workers
                        or proxy._fatal_error is not None):
                    return
                session = proxy.mpi_session
                if not isinstance(session,
                                  (RemoteMpiCommSessionClient, MpiPoolSession)):
                    return
                error = session.check_worker_error()
                if error is not None:
                    proxy._set_fatal_error(error)
                    return
                asyncio.get_running_loop().call_later(
                    proxy._WORKER_ERROR_POLL_INTERVAL_S, poll)

            loop = self.rpc_client._loop
            assert loop is not None
            loop.call_soon_threadsafe(poll)

    def _set_fatal_error(self, error: BaseException) -> None:
        with self._admission_lock:
            if self._fatal_error is not None:
                return
            super()._set_fatal_error(error)
            pending = tuple(self._results.values())
            self._results.clear()
            session = self.mpi_session

        for result in pending:
            try:
                result.queue.put(EngineDeadError(error))
            except AsyncQueue.EventLoopShutdownError:
                # One caller closed its loop. Wake the remaining callers.
                continue
        self.rpc_client.fail_pending_calls()
        if session is not None:
            session.release_exit_joins()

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
        return _invoke_rank0_rpc(self.rpc_client, method, args, kwargs,
                                 non_block)

    def get_data_transceiver_state(self) -> bytes:
        """Get serialized DataTransceiverState from worker runtime via RPC."""
        return self.rpc_client.get_data_transceiver_state().remote()

    def setup_engine_remote(self):
        return self.rpc_client.setup_engine().remote(need_response=True)

    def _uses_collective_shutdown(self) -> bool:
        return uses_collective_shutdown(
            getattr(self, "worker_kwargs", {}).get("llm_args"))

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
        args = self.worker_kwargs.get("llm_args")
        if standby_role(getattr(args, "env_overrides", None)) is None:
            return self.rpc_client.abort_request(request_id).remote()

        # Submit and abort run concurrently on the worker. Mark the proxy's
        # result first so a late admission can repeat a missed cancellation.
        result = self._results.get(request_id)
        if result is not None:
            result._aborted = True
        self._send_standby_abort(request_id)

    def get_disaggregated_params(self) -> dict:
        args = self.worker_kwargs.get("llm_args")
        if standby_role(getattr(args, "env_overrides", None)) is None:
            return super().get_disaggregated_params()
        return _fetch_managed_metadata(self.rpc_client)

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

    def _workers_failed(self) -> bool:
        """Wait for healthy workers only while the group can still converge."""
        pending = set(getattr(self, "worker_futures", ()))
        while pending and self._fatal_error is None:
            _, pending = wait(pending, timeout=0.5)
        return self._fatal_error is not None

    def _shutdown_failed_workers(self) -> None:
        """Signal a surviving rank zero without waiting for missing peers."""
        try:
            self.rpc_client.shutdown().remote(timeout=2.0, need_response=False)
        except (RPCError, OSError, RuntimeError) as error:
            logger.warning(
                f"Could not signal rank zero after worker failure: {error}")
        finally:
            try:
                if self.mpi_session is not None and self._owns_mpi_session:
                    self.mpi_session.abandon()
                self.mpi_session = None
            finally:
                self.rpc_client.close()

    def shutdown(self):
        if self._shutdown_event.is_set():
            return
        if getattr(self, "_fatal_error", None) is not None:
            self._shutdown_event.set()
            self._shutdown_failed_workers()
            return
        if not self._uses_collective_shutdown():
            self._shutdown_rank_local()
            return
        self._shutdown_event.set()
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")

        # Keep the server, MPI workers, and retry gate live until every rank has
        # acknowledged cleanup. RpcWorker resets its engine shutdown guard on a
        # failed attempt, so the caller may invoke shutdown() again explicitly.
        try:
            self.shutdown_remote()
        except BaseException:
            if getattr(self, "_fatal_error", None) is not None:
                self._shutdown_failed_workers()
                return
            self._shutdown_event.clear()
            raise

        # Stop the response loop only after cleanup and commit are acknowledged.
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

        if self._workers_failed():
            self._shutdown_failed_workers()
            return
        shutdown_errors = []
        # Worker futures complete only after followers observe the commit and
        # rank zero has joined its RPC server. Always converge them, including
        # for an externally owned pool, before allowing that pool to be reused.
        for future in getattr(self, "worker_futures", []):
            try:
                future.result()
            except BaseException as error:
                shutdown_errors.append(error)

        if self.mpi_session is not None:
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

    def _shutdown_rank_local(self):
        """Best-effort teardown for configurations without collective EP resources."""
        self._shutdown_event.set()
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")

        # 1. shutdown the rpc server (PyExecutor Rank 0 + RPC server)
        try:
            self.shutdown_remote()
        except RPCError:
            if self._fatal_error is None:
                raise
            self._shutdown_failed_workers()
            return

        # 2. stop the main loop, so that no new rpc requests
        if self.main_loop and self.main_loop_task_obj:
            logger_debug("Cancelling main loop task.", color="yellow")
            # The cancel() is thread-safe
            try:
                self.main_loop.call_soon_threadsafe(
                    self.main_loop_task_obj.cancel)
            except Exception as e:
                logger_debug(f"Error cancelling main loop task: {e}",
                             color="yellow")

        # Only join if we're not calling from the main_loop_thread itself
        # (e.g., during garbage collection in that thread)
        if self.main_loop_thread and threading.current_thread(
        ) != self.main_loop_thread:
            self.main_loop_thread.join(timeout=2.0)
            if self.main_loop_thread.is_alive():
                logger.warning("Main loop thread did not exit gracefully")

        if self._workers_failed():
            self._shutdown_failed_workers()
            return

        # 3. shutdown the mpi session, this should wait until all the PyExecutor
        # processes are shutdown
        if self.mpi_session is not None:
            if self._owns_mpi_session:
                logger_debug("Shutting down mpi session", color="yellow")
                self.mpi_session.shutdown()
            else:
                # Externally owned (shared) session: leave the pool alive, but
                # wait for this executor's worker tasks to finish so the next
                # LLM on the pool doesn't race with PyExecutor teardown. Block
                # without a timeout, mirroring the owned path above
                # (mpi_session.shutdown() also waits indefinitely); a timeout
                # that expires would just reintroduce the race it prevents.
                for future in getattr(self, "worker_futures", []):
                    try:
                        future.result()
                    except Exception as e:
                        logger.warning(
                            f"RPC worker task raised during shutdown on "
                            f"shared MPI session: {e}")
            logger_debug("Mpi session shutdown", color="yellow")
            self.mpi_session = None

        self.rpc_client.close()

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
