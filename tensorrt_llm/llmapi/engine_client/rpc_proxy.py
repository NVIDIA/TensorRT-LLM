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
import os
import threading
from typing import List, Optional, Union

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.mpi_session import (MpiPoolSession, MpiSession,
                                     validate_session_world_size)
from ...executor.rpc.rpc_common import RPCError
from ...executor.rpc_worker import RpcWorker
from ...executor.utils import (PostprocWorkerConfig,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env)
from ...logger import logger
from ..utils import logger_debug, print_colored
from .executor import GenerationExecutor
from .result import IterationResult
from .rpc_proxy_mixin import RpcExecutorMixin


def _shutdown_rpc_proxy_at_exit(
    proxy: "GenerationExecutorRpcProxy",
    owner_pid: int,
) -> None:
    # Fork-started children inherit threading exit hooks.
    if os.getpid() != owner_pid:
        return
    proxy.shutdown()


class GenerationExecutorRpcProxy(RpcExecutorMixin, GenerationExecutor):

    # Bound on each acknowledged RPC of the collective shutdown handshake.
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
        self._collective_shutdown: Optional[bool] = None
        self._setup_failed: bool = False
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

        self._setup_error: Optional[BaseException] = None
        try:
            # Invoke model creation on the remote
            # TBD: Move model creation to the mpi task, or left in RPC?
            self.setup_engine_remote()

            # Setup main loop after engine is ready
            self._setup_mainloop_with_tasks()
        except BaseException as error:
            self._setup_failed = True
            self._setup_error = error
            self._collective_shutdown = False
            self.shutdown()
            raise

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
        try:
            threading._register_atexit(  # type: ignore[attr-defined]
                _shutdown_rpc_proxy_at_exit, self, os.getpid())
        except AttributeError:
            pass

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

    def _check_setup_worker_error(self) -> Optional[BaseException]:
        """Return a worker failure observed while engine setup is running or finishing."""
        for future in getattr(self, "worker_futures", ()):
            if future.done():
                if future.cancelled():
                    return RuntimeError(
                        "RPC worker task was cancelled during setup")
                error = future.exception()
                if error is not None:
                    return error
        mpi_session = getattr(self, "mpi_session", None)
        check = getattr(mpi_session, "check_worker_error", None)
        if callable(check):
            error = check()
            if error is not None:
                return error
        return None

    def setup_engine_remote(self):
        self._setup_failed = False
        call = self.rpc_client.setup_engine()
        worker_futures = list(getattr(self, "worker_futures", ()))
        mpi_session = getattr(self, "mpi_session", None)
        has_worker_monitor = bool(worker_futures) or callable(
            getattr(mpi_session, "check_worker_error", None))
        try:
            if hasattr(call, "remote_future") and has_worker_monitor:
                import concurrent.futures
                import time

                setup_future = call.remote_future(need_response=True)
                active_workers = list(worker_futures)
                exited_without_reply_since: Optional[float] = None
                while not setup_future.done():
                    worker_error = self._check_setup_worker_error()
                    if worker_error is not None:
                        raise worker_error
                    active_workers = [f for f in active_workers if not f.done()]
                    if worker_futures and not active_workers:
                        # All worker tasks completed without raising yet setup_future still has
                        # no reply (e.g. lost response on server shutdown); wait briefly for an
                        # in-flight reply packet, then fail rather than hanging forever.
                        now = time.monotonic()
                        if exited_without_reply_since is None:
                            exited_without_reply_since = now
                        elif now - exited_without_reply_since >= 2.0:
                            raise RuntimeError(
                                "All RPC worker tasks exited before setup_engine response arrived"
                            )
                    watch = [setup_future, *active_workers]
                    concurrent.futures.wait(
                        watch,
                        timeout=0.2,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                res = setup_future.result()
            else:
                res = call.remote(need_response=True)
            worker_error = self._check_setup_worker_error()
            if worker_error is not None:
                raise worker_error
        except BaseException:
            self._setup_failed = True
            self._collective_shutdown = False
            raise
        if isinstance(res, bool):
            self._collective_shutdown = res
        return res

    def _uses_collective_shutdown(self) -> bool:
        if getattr(self, "_setup_failed", False):
            return False
        agreed = getattr(self, "_collective_shutdown", None)
        if agreed is not None:
            return bool(agreed)
        return uses_collective_shutdown(
            getattr(self, "worker_kwargs", {}).get("llm_args"))

    def shutdown_remote(self):
        logger_debug("Shutting down rpc remote", color="yellow")
        if getattr(self, "_setup_failed", False):
            return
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
        if self._shutdown_event.is_set():
            return
        if getattr(self, "_setup_failed", False):
            self._shutdown_failed_setup()
            return
        if not self._uses_collective_shutdown():
            self._shutdown_rank_local()
            return
        self._shutdown_event.set()
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")

        # Keep the server, MPI workers, and retry gate live until every rank has
        # acknowledged cleanup. RpcWorker resets its engine shutdown guard on a
        # converged failed attempt, so the caller may invoke shutdown() again.
        # On a timeout, the first synchronous shutdown may still be running in
        # the worker thread pool: do not re-open the retry gate to an overlapping
        # _RPC_SHUTDOWN_RETRY broadcast.
        try:
            self.shutdown_remote()
        except BaseException as exc:
            is_timeout = isinstance(exc, TimeoutError) or (type(exc).__name__
                                                           == "RPCTimeout")
            if not is_timeout:
                self._shutdown_event.clear()
            else:
                logger.warning(
                    f"Collective RPC shutdown timed out ({exc}); aborting or "
                    "abandoning worker resources to prevent overlapping retries"
                )
                self._abort_or_abandon_resources(
                    reason="Collective RPC shutdown timed out",
                    warning=(
                        "Externally owned MPI session timed out during "
                        "collective RPC shutdown and cannot be reused safely; "
                        "terminate the pool to reclaim resources."),
                )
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
        self.shutdown_remote()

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

    def _abort_or_abandon_resources(
        self,
        *,
        reason: str,
        warning: str,
        log_setup_error: bool = False,
    ) -> None:
        """Stop the local proxy loop and abort owned or abandon external MPI sessions."""
        if getattr(self, "main_loop", None) and getattr(
                self, "main_loop_task_obj", None):
            try:
                self.main_loop.call_soon_threadsafe(
                    self.main_loop_task_obj.cancel)
            except Exception as e:
                logger_debug(f"Error cancelling main loop task: {e}",
                             color="yellow")
        main_loop_thread = getattr(self, "main_loop_thread", None)
        if main_loop_thread and threading.current_thread() != main_loop_thread:
            main_loop_thread.join(timeout=2.0)

        mpi_session = getattr(self, "mpi_session", None)
        if mpi_session is not None:
            if getattr(self, "_owns_mpi_session", False):
                if log_setup_error:
                    setup_error = getattr(self, "_setup_error", None)
                    if setup_error is not None:
                        from tensorrt_llm._startup_errors import \
                            log_startup_error

                        log_startup_error(setup_error,
                                          "LLM initialization failed")
                shutdown_abort = getattr(mpi_session, "shutdown_abort", None)
                if callable(shutdown_abort):
                    shutdown_abort(reason=reason)
                else:
                    mpi_session.shutdown(wait=False)
            else:
                release_exit_joins = getattr(mpi_session, "release_exit_joins",
                                             None)
                if callable(release_exit_joins):
                    release_exit_joins()
                logger.warning(warning)
            self.mpi_session = None

        rpc_client = getattr(self, "rpc_client", None)
        if rpc_client is not None:
            try:
                rpc_client.close()
            except Exception as e:
                logger_debug(f"Suppressed RPC client close error: {e}",
                             color="yellow")

    def _shutdown_failed_setup(self) -> None:
        """Abort or mark unusable a worker group whose setup_engine() failed.

        After failed setup, followers may have exited without entering the
        shutdown loop while rank zero may still be wedged in an engine
        collective. Skip shutdown/commit RPCs completely and terminate owned
        sessions via shutdown_abort, or mark an externally owned pool unusable
        so its owner terminates rather than reusing it.
        """
        self._shutdown_event.set()
        logger_debug(
            "Shutting down GenerationExecutorRpcProxy after failed setup",
            color="yellow",
        )
        self._abort_or_abandon_resources(
            reason="RPC worker setup_engine failed",
            warning=
            ("Externally owned MPI session failed during RPC setup_engine "
             "and cannot be reused safely; terminate the pool to reclaim resources."
             ),
            log_setup_error=True,
        )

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
