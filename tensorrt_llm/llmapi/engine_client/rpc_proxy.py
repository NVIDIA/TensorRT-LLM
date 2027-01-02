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
import atexit
import concurrent.futures
import copy
import json
import os
import sys
import threading
import time
from typing import Any, List, Optional, Union

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.mpi_session import (MpiPoolSession, MpiSession,
                                     validate_session_world_size)
from ...executor.rpc.rpc_common import RPCError
from ...executor.rpc_worker import RpcWorker
from ...executor.utils import (EngineDeadError, PostprocWorkerConfig,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env)
from ...logger import logger
from ..utils import logger_debug, print_colored
from .executor import GenerationExecutor
from .result import IterationResult
from .rpc_proxy_mixin import RpcExecutorMixin


def _detach_future_exception(exc: BaseException) -> BaseException:
    """Copy a Future's exception so raising it cannot attach caller frames to Future._exception."""
    try:
        copied = copy.copy(exc)
        copied.__traceback__ = None
        return copied
    except Exception:  # noqa: BLE001 - best-effort detach
        return RuntimeError(f"{type(exc).__name__}: {exc}")


class GenerationExecutorRpcProxy(RpcExecutorMixin, GenerationExecutor):

    # Bound on each acknowledged RPC of the collective shutdown handshake.
    _COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
    # Bound on the unacknowledged rank-local shutdown RPC send.
    _RANK_LOCAL_SHUTDOWN_TIMEOUT_S = 30.0
    # Bound on waiting for MPI workers to finish teardown after rank-local RPC send.
    _WORKER_SHUTDOWN_TIMEOUT_S = 180.0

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
        self.mpi_session = None
        self._owns_mpi_session = mpi_session is None
        self.worker_futures = []
        self.worker_kwargs = {}
        launch_workers_started = False
        workers_launched = False
        try:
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

            launch_workers_started = True
            self.launch_workers()
            workers_launched = True
            self._register_shared_pool_exit_hook()

            # Invoke model creation on the remote
            # TBD: Move model creation to the mpi task, or left in RPC?
            self.setup_engine_remote()

            # Setup main loop after engine is ready
            self._setup_mainloop_with_tasks()
        except BaseException:
            self._cleanup_failed_init(
                workers_launched=workers_launched,
                launch_workers_started=launch_workers_started)
            raise

    def _cleanup_failed_init(self,
                             *,
                             workers_launched: bool = True,
                             launch_workers_started: bool = True) -> None:
        """Tear down partially initialized workers and release exit hooks if safe."""
        if not workers_launched:
            self._close_request_admission()
            interrupt_exc: Optional[BaseException] = None
            client = getattr(self, "rpc_client", None)
            if client is not None and (
                    getattr(self, "_rpc_client_close_pending", False)
                    or not getattr(client, "_closed", False)):
                try:
                    self._close_rpc_client()
                except BaseException as close_exc:
                    with self._get_shutdown_lock():
                        self._rpc_client_close_pending = True
                    if not isinstance(close_exc, Exception):
                        interrupt_exc = close_exc
                    else:
                        logger.warning(
                            f"Failed to close RPC client after initialization "
                            f"error: {close_exc}")
            session = getattr(self, "mpi_session", None)
            if session is not None:
                if self._owns_mpi_session:
                    if launch_workers_started:
                        try:
                            self._abandon_mpi_session(clear_session=True)
                            with self._get_shutdown_lock():
                                self._mpi_session_abandon_pending = False
                        except BaseException as abandon_exc:
                            with self._get_shutdown_lock():
                                self._mpi_session_abandon_pending = True
                            self._register_owned_mpi_exit_abandon()
                            if not isinstance(abandon_exc, Exception):
                                if interrupt_exc is None:
                                    interrupt_exc = abandon_exc
                            else:
                                logger.warning(
                                    f"Failed to abandon owned MPI session "
                                    f"after worker launch error: {abandon_exc}")
                    else:
                        try:
                            session.shutdown()
                            with self._get_shutdown_lock():
                                self.mpi_session = None
                                self._mpi_session_graceful_shutdown_pending = (
                                    False)
                        except BaseException as mpi_exc:
                            with self._get_shutdown_lock():
                                self._mpi_session_graceful_shutdown_pending = (
                                    True)
                            self._register_owned_mpi_exit_abandon()
                            if not isinstance(mpi_exc, Exception):
                                if interrupt_exc is None:
                                    interrupt_exc = mpi_exc
                            else:
                                logger.warning(
                                    f"Failed to shut down owned MPI session "
                                    f"after initialization error: {mpi_exc}")
                elif launch_workers_started:
                    try:
                        self._abandon_mpi_session(clear_session=False)
                        with self._get_shutdown_lock():
                            self.mpi_session = None
                            self._mpi_session_abandon_pending = False
                    except BaseException as abandon_exc:
                        with self._get_shutdown_lock():
                            self._mpi_session_abandon_pending = True
                        self._register_shared_pool_exit_hook()
                        if not isinstance(abandon_exc, Exception):
                            if interrupt_exc is None:
                                interrupt_exc = abandon_exc
                        else:
                            logger.warning(
                                f"Failed to release shared MPI exit joins "
                                f"after worker launch error: {abandon_exc}")
                else:
                    with self._get_shutdown_lock():
                        self.mpi_session = None
            del session
            with self._get_shutdown_lock():
                if hasattr(self, "_shutdown_event"):
                    self._shutdown_event.set()
            self._release_exit_hooks_if_clean()
            if not self.shutdown_complete:
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
            if interrupt_exc is not None:
                raise interrupt_exc
            return

        if getattr(self, "mpi_session",
                   None) is not None and not self._owns_mpi_session:
            self._register_shared_pool_exit_hook()
        shutdown_interrupt: Optional[BaseException] = None
        try:
            self.shutdown()
            if not self.shutdown_complete:
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
            return
        except BaseException as cleanup_exc:
            if not isinstance(cleanup_exc, Exception):
                shutdown_interrupt = cleanup_exc
                if not self._owns_mpi_session:
                    if not self.shutdown_complete:
                        atexit.unregister(self.shutdown)
                        atexit.register(self.shutdown)
                    raise
            else:
                logger.warning(
                    f"Failed to shut down RPC proxy after initialization "
                    f"error: {cleanup_exc}")
        if self._owns_mpi_session:
            # No caller will receive this failed-init proxy to retry collective
            # shutdown, and an un-abandoned owned MPI session would block
            # interpreter exit in threading._shutdown() before atexit runs.
            interrupt_exc = shutdown_interrupt
            if (getattr(self, "_main_loop_join_pending", False)
                    or getattr(self, "main_loop_thread", None) is not None):
                try:
                    self._stop_main_loop()
                except BaseException as loop_exc:
                    with self._get_shutdown_lock():
                        self._main_loop_join_pending = True
                    if not isinstance(loop_exc, Exception):
                        if interrupt_exc is None:
                            interrupt_exc = loop_exc
                    else:
                        logger.warning(
                            f"Failed to stop main loop after initialization "
                            f"error: {loop_exc}")
            if getattr(self, "mpi_session", None) is not None:
                try:
                    self._abandon_mpi_session(clear_session=True)
                    with self._get_shutdown_lock():
                        self._mpi_session_abandon_pending = False
                        self._mpi_session_graceful_shutdown_pending = False
                except BaseException as abandon_exc:
                    with self._get_shutdown_lock():
                        self._mpi_session_abandon_pending = True
                    self._register_owned_mpi_exit_abandon()
                    if not isinstance(abandon_exc, Exception):
                        if interrupt_exc is None:
                            interrupt_exc = abandon_exc
                    else:
                        logger.warning(
                            f"Failed to abandon owned MPI session after "
                            f"initialization error: {abandon_exc}")
            client = getattr(self, "rpc_client", None)
            if client is not None and (
                    getattr(self, "_rpc_client_close_pending", False)
                    or not getattr(client, "_closed", False)):
                try:
                    self._close_rpc_client()
                except BaseException as close_exc:
                    with self._get_shutdown_lock():
                        self._rpc_client_close_pending = True
                    if not isinstance(close_exc, Exception):
                        if interrupt_exc is None:
                            interrupt_exc = close_exc
                    else:
                        logger.warning(
                            f"Failed to close RPC client after initialization "
                            f"error: {close_exc}")
            with self._get_shutdown_lock():
                if hasattr(self, "_shutdown_event"):
                    self._shutdown_event.set()
                self._remote_shutdown_pending = False
                self._worker_futures_wait_pending = False
                self.worker_futures = []
            self._release_exit_hooks_if_clean()
            if not self.shutdown_complete:
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
            if interrupt_exc is not None:
                raise interrupt_exc
            return
        pending = [
            f for f in (getattr(self, "worker_futures", None) or ())
            if not (callable(getattr(f, "done", None)) and f.done())
        ]
        if not pending:
            self._finalize_failed_init_cleanup()
            return
        if not all(
                callable(getattr(f, "add_done_callback", None))
                for f in pending):
            return
        remaining = [len(pending)]
        cleanup_holder: list[Optional["GenerationExecutorRpcProxy"]] = [self]

        def _on_worker_done(_fut: Any) -> None:
            proxy = cleanup_holder[0]
            if proxy is None:
                return
            with proxy._get_shutdown_lock():
                remaining[0] -= 1
                should_finalize = remaining[0] == 0
                if should_finalize:
                    cleanup_holder[0] = None
            if should_finalize:
                # Offload finalization off the MPI manager / rank-0 worker thread
                # so dropping self.mpi_session cannot run MpiSession.__del__() ->
                # shutdown_abort() on the thread that shutdown() needs to join.
                try:
                    threading.Thread(
                        target=proxy._finalize_failed_init_cleanup,
                        name="rpc_failed_init_cleanup",
                        daemon=True,
                    ).start()
                except RuntimeError:
                    if sys.is_finalizing():
                        proxy._finalize_failed_init_cleanup()

        for fut in pending:
            fut.add_done_callback(_on_worker_done)

    def _finalize_failed_init_cleanup(self) -> None:
        """Close RPC client and release strong exit hooks once failed-init workers finish."""
        interrupt_exc: Optional[BaseException] = None
        client = getattr(self, "rpc_client", None)
        if client is not None and (getattr(self, "_rpc_client_close_pending",
                                           False)
                                   or not getattr(client, "_closed", False)):
            try:
                self._close_rpc_client()
            except BaseException as close_exc:
                with self._get_shutdown_lock():
                    self._rpc_client_close_pending = True
                if not isinstance(close_exc, Exception):
                    interrupt_exc = close_exc
                else:
                    logger.debug(
                        f"Failed to close RPC client after initialization "
                        f"error: {close_exc}")
        if getattr(self, "_main_loop_join_pending", False):
            try:
                self._stop_main_loop()
            except BaseException as loop_exc:
                with self._get_shutdown_lock():
                    self._main_loop_join_pending = True
                if not isinstance(loop_exc, Exception):
                    if interrupt_exc is None:
                        interrupt_exc = loop_exc
                else:
                    logger.debug(
                        f"Failed to stop main loop after initialization error: "
                        f"{loop_exc}")
        defer_release = False
        session = None
        atexit_cb = None
        with self._get_shutdown_lock():
            self._shutdown_event.set()
            self._remote_shutdown_pending = False
            if not self._owns_mpi_session and self.mpi_session is not None:
                try:
                    world_dead = self._is_mpi_worker_world_dead(
                        raise_on_read_error=True)
                except BaseException as probe_exc:  # noqa: BLE001 - preserve retry hook
                    self._worker_futures_wait_pending = True
                    defer_release = True
                    if not isinstance(probe_exc, Exception):
                        if interrupt_exc is None:
                            interrupt_exc = probe_exc
                    else:
                        logger.debug(
                            f"Failed to inspect shared MPI worker state after "
                            f"initialization error: {probe_exc}")
                else:
                    if world_dead:
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as abandon_exc:  # noqa: BLE001
                            self._mpi_session_abandon_pending = True
                            defer_release = True
                            if not isinstance(abandon_exc, Exception):
                                if interrupt_exc is None:
                                    interrupt_exc = abandon_exc
                            else:
                                logger.debug(
                                    f"Failed to release shared MPI exit joins "
                                    f"after initialization error: "
                                    f"{abandon_exc}")
            if not defer_release:
                self._shutdown_event.set()
                self.worker_futures = []
                session = self.mpi_session
                self.mpi_session = None
                self._worker_futures_wait_pending = False
                self._remote_shutdown_pending = False
                self._mpi_session_abandon_pending = False
                holder = getattr(self, "_shared_pool_exit_holder", None)
                if holder is not None:
                    holder[0] = None
                    self._shared_pool_exit_holder = None
                atexit_cb = getattr(self, "_shared_pool_atexit_cb", None)
                self._shared_pool_atexit_cb = None
        # Drop the last session reference outside _shutdown_lock so MpiSession.__del__
        # cannot deadlock with any callback waiting on _shutdown_lock.
        del session
        if defer_release:
            if interrupt_exc is not None:
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
                raise interrupt_exc
            if (getattr(self, "_rpc_client_close_pending", False)
                    or getattr(self, "_main_loop_join_pending", False)):
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
            return
        if atexit_cb is not None:
            atexit.unregister(atexit_cb)
        if not self.shutdown_complete:
            atexit.unregister(self.shutdown)
            atexit.register(self.shutdown)
        else:
            atexit.unregister(self.shutdown)
        if interrupt_exc is not None:
            raise interrupt_exc

    def launch_workers(self):
        logger.debug("Launching workers")
        assert self.mpi_session is not None
        # Keep the futures: on an externally owned (shared) session, shutdown
        # waits on them so worker teardown finishes before the pool is reused.
        self.worker_futures = self.mpi_session.submit(RpcWorker.main_task,
                                                      rpc_addr=self.rpc_addr,
                                                      **self.worker_kwargs)
        futures = self.worker_futures
        # Pre-spawned workers report failures through a one-shot notification.
        check_remote = getattr(self.mpi_session, "check_worker_error", None)
        lock = threading.Lock()
        error: Optional[BaseException] = None

        def control_error(method: str) -> Optional[Exception]:
            nonlocal error
            # A surviving rank zero must still receive shutdown.
            if method not in ("setup_engine", "sleep", "wakeup",
                              "get_memory_status", "start_engine_profile",
                              "stop_engine_profile"):
                return None
            with lock:
                if error is None and check_remote is not None:
                    error = check_remote()
                if error is None:
                    for future in futures:
                        if future.cancelled():
                            error = RuntimeError("RPC worker cancelled")
                            break
                        if future.done():
                            error = future.exception()
                            if error is not None:
                                break
                return EngineDeadError(error) if error is not None else None

        self.rpc_client._call_error = control_error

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

    def shutdown_remote(self):
        logger_debug("Shutting down rpc remote", color="yellow")
        if not self._uses_collective_shutdown():
            self.rpc_client.shutdown().remote(
                timeout=self._RANK_LOCAL_SHUTDOWN_TIMEOUT_S,
                need_response=False)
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

    @staticmethod
    def _is_worker_process_gone(pid: int, expected_start: bytes) -> bool:
        """Return True only when /proc positively proves (pid, expected_start) exited."""
        try:
            with open(f"/proc/{pid}/stat", "rb") as f:
                stat = f.read()
        except ProcessLookupError:
            return True
        except FileNotFoundError:
            return os.path.isdir("/proc")
        except OSError:
            return False
        try:
            actual_start = stat.rsplit(b")", 1)[1].split()[19]
        except (IndexError, ValueError):
            return False
        return actual_start != expected_start

    def _is_mpi_worker_world_dead(self,
                                  *,
                                  raise_on_read_error: bool = False) -> bool:
        """Return True only when independent signals confirm the worker world died."""
        session = getattr(self, "mpi_session", None)
        if session is None:
            return False
        if getattr(session, "_pool_dead", False):
            return True
        if getattr(self, "_mpi_worker_world_dead_seen", False):
            return True
        check = getattr(session, "check_worker_error", None)
        if callable(check):
            try:
                if check() is not None:
                    return True
            except Exception:
                if raise_on_read_error:
                    raise
        for identity in (getattr(session, "_worker_identities", None) or ()):
            if isinstance(identity, tuple) and len(identity) == 2:
                pid, start = identity
                if (isinstance(pid, int) and isinstance(start, bytes)
                        and self._is_worker_process_gone(pid, start)):
                    return True
        for future in (getattr(self, "worker_futures", None) or ()):
            if (isinstance(future, concurrent.futures.Future) and future.done()
                    and not future.cancelled()):
                try:
                    exc = future.exception(timeout=0)
                except concurrent.futures.CancelledError:
                    continue
                except Exception:
                    if raise_on_read_error:
                        raise
                    continue
                if isinstance(exc, concurrent.futures.BrokenExecutor):
                    self._mpi_worker_world_dead_seen = True
                    return True
        return False

    def _collect_pending_futures_on_interrupt(
            self) -> tuple[list[Any], Optional[BaseException]]:
        """Partition worker_futures after an interrupt, latching BrokenExecutor."""
        pending: list[Any] = []
        read_err: Optional[BaseException] = None
        for f in (getattr(self, "worker_futures", None) or ()):
            if isinstance(f, concurrent.futures.Future) and f.done():
                try:
                    done_exc = f.exception(timeout=0)
                except concurrent.futures.CancelledError:
                    done_exc = None
                except BaseException as exc:
                    pending.append(f)
                    read_err = self._prefer_shutdown_error(read_err, exc)
                    continue
                if (not self._owns_mpi_session and isinstance(
                        done_exc, concurrent.futures.BrokenExecutor)):
                    self._mpi_worker_world_dead_seen = True
                elif (done_exc is not None
                      and not isinstance(done_exc, Exception)):
                    read_err = self._prefer_shutdown_error(read_err, done_exc)
            else:
                pending.append(f)
        return pending, read_err

    def _probe_mpi_worker_world_dead(
            self) -> tuple[bool, Optional[BaseException]]:
        """Probe whether the MPI worker world died without aborting teardown."""
        try:
            return self._is_mpi_worker_world_dead(), None
        except BaseException as exc:
            return False, exc

    def _abandon_mpi_session(self, *, clear_session: bool = True) -> None:
        """Non-blocking teardown of an owned MPI session or exit-join release for shared."""
        session = getattr(self, "mpi_session", None)
        if session is None:
            return
        if getattr(self, "_owns_mpi_session", False):
            abandon = getattr(session, "abandon", None)
            if callable(abandon):
                abandon()
            else:
                session.shutdown(wait=False)
        else:
            if not getattr(self, "_shared_exit_joins_released", False):
                release = getattr(session, "release_exit_joins", None)
                if callable(release):
                    release()
                self._shared_exit_joins_released = True
        if clear_session:
            self.mpi_session = None

    def _register_shared_pool_exit_hook(self) -> None:
        """Register exit-join release after worker launch for externally owned pools."""
        if (self._owns_mpi_session or self.mpi_session is None
                or getattr(self, "_shared_pool_exit_holder", None) is not None):
            return
        # Hold a strong reference to self until shutdown finishes cleanly so a
        # caller dropping the proxy after a timed-out shared-pool shutdown
        # cannot let GC trigger MpiPoolSession.__del__ -> shutdown_abort().
        holder: list[Optional["GenerationExecutorRpcProxy"]] = [self]
        self._shared_pool_exit_holder = holder

        def _release_at_exit() -> None:
            proxy = holder[0]
            if proxy is not None:
                proxy._release_shared_pool_at_exit()

        # MPI registers its joiner using threading._register_atexit if possible.
        # Register after launch_workers() so reverse-order execution releases
        # shared-pool exit joins before mpi4py's join_threads blocks exit.
        try:
            threading._register_atexit(  # type: ignore[attr-defined]
                _release_at_exit)
        except AttributeError:
            self._shared_pool_atexit_cb = _release_at_exit
            atexit.register(_release_at_exit)

    def _register_owned_mpi_exit_abandon(self) -> None:
        """Register an early threading exit hook to abandon a failed-init owned MPI session."""
        if (not self._owns_mpi_session or self.mpi_session is None
                or getattr(self, "_owned_mpi_exit_holder", None) is not None):
            return
        holder: list[Optional["GenerationExecutorRpcProxy"]] = [self]
        self._owned_mpi_exit_holder = holder

        def _abandon_at_exit() -> None:
            proxy = holder[0]
            if proxy is None:
                return
            session = None
            with proxy._get_shutdown_lock():
                if not proxy._owns_mpi_session or proxy.mpi_session is None:
                    return
                for attempt in range(2):
                    try:
                        session = proxy.mpi_session
                        proxy._abandon_mpi_session(clear_session=True)
                        proxy._mpi_session_abandon_pending = False
                        proxy._mpi_session_graceful_shutdown_pending = False
                        break
                    except Exception as exc:  # noqa: BLE001 - best-effort exit hook
                        session = None
                        logger.debug(
                            f"Owned MPI session exit abandon attempt "
                            f"{attempt + 1} failed at exit (ignored): {exc!r}")
            del session

        try:
            threading._register_atexit(  # type: ignore[attr-defined]
                _abandon_at_exit)
        except AttributeError:
            self._owned_mpi_atexit_cb = _abandon_at_exit
            atexit.register(_abandon_at_exit)

    @property
    def shutdown_complete(self) -> bool:
        """Whether ``shutdown()`` has completed all pending teardown work."""
        with self._get_shutdown_lock():
            shutdown_event = getattr(self, "_shutdown_event", None)
            return ((shutdown_event is not None and shutdown_event.is_set())
                    and getattr(self, "_shutdown_inflight", 0) == 0
                    and getattr(self, "_mpi_retry_inflight", 0) == 0
                    and getattr(self, "mpi_session", None) is None
                    and not getattr(self, "_main_loop_join_pending", False)
                    and not getattr(self, "_remote_shutdown_pending", False)
                    and not getattr(self, "_worker_futures_wait_pending", False)
                    and not getattr(
                        self, "_mpi_session_graceful_shutdown_pending", False)
                    and not getattr(self, "_mpi_session_abandon_pending", False)
                    and not getattr(self, "_rpc_client_close_pending", False))

    def _release_exit_hooks_if_clean(self) -> None:
        """Release strong exit-hook references once all shutdown work is complete."""
        with self._get_shutdown_lock():
            if (not self._shutdown_event.is_set()
                    or getattr(self, "_shutdown_inflight", 0) > 0
                    or getattr(self, "_mpi_retry_inflight", 0) > 0
                    or self.mpi_session is not None
                    or getattr(self, "_main_loop_join_pending", False)
                    or getattr(self, "_remote_shutdown_pending", False)
                    or getattr(self, "_worker_futures_wait_pending", False)
                    or getattr(self, "_mpi_session_graceful_shutdown_pending",
                               False)
                    or getattr(self, "_mpi_session_abandon_pending", False)
                    or getattr(self, "_rpc_client_close_pending", False)):
                return
            holder = getattr(self, "_shared_pool_exit_holder", None)
            if holder is not None:
                holder[0] = None
                self._shared_pool_exit_holder = None
            atexit_cb = getattr(self, "_shared_pool_atexit_cb", None)
            self._shared_pool_atexit_cb = None
            owned_holder = getattr(self, "_owned_mpi_exit_holder", None)
            if owned_holder is not None:
                owned_holder[0] = None
                self._owned_mpi_exit_holder = None
            owned_atexit_cb = getattr(self, "_owned_mpi_atexit_cb", None)
            self._owned_mpi_atexit_cb = None
        if atexit_cb is not None:
            atexit.unregister(atexit_cb)
        if owned_atexit_cb is not None:
            atexit.unregister(owned_atexit_cb)
        atexit.unregister(self.shutdown)

    def _release_shared_pool_at_exit(self) -> None:
        """Let interpreter exit pass worker tasks that a started shutdown stopped waiting for."""
        if (self._owns_mpi_session or self.mpi_session is None
                or not (self._shutdown_event.is_set()
                        or getattr(self, "_shutdown_started", False))):
            return
        with self._get_shutdown_lock():
            if (self._owns_mpi_session or self.mpi_session is None
                    or not (self._shutdown_event.is_set()
                            or getattr(self, "_shutdown_started", False))):
                return
            pending = [
                f for f in (getattr(self, "worker_futures", None) or ())
                if not (callable(getattr(f, "done", None)) and f.done())
            ]
            world_dead = False
            if not pending:
                try:
                    world_dead = self._is_mpi_worker_world_dead()
                except Exception:  # noqa: BLE001 - best-effort interpreter-exit hook
                    world_dead = False
            if (not pending
                    and not getattr(self, "_mpi_session_abandon_pending", False)
                    and not world_dead):
                return
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    self._abandon_mpi_session(clear_session=False)
                    last_exc = None
                    break
                except Exception as exc:  # noqa: BLE001 - best-effort interpreter-exit hook
                    last_exc = exc
                    logger.debug(
                        f"Shared MPI session exit-join release attempt "
                        f"{attempt + 1} failed at exit (ignored): {exc!r}")
            if last_exc is not None:
                return
            self.worker_futures = []
            self._worker_futures_wait_pending = False
            self._remote_shutdown_pending = False
            self._mpi_session_abandon_pending = False

    def _wait_for_worker_futures(
        self,
        timeout: float,
        *,
        raise_worker_errors: bool = False
    ) -> tuple[list[Any], Optional[BaseException]]:
        """Bound waiting for MPI worker futures to finish teardown."""
        futures = list(getattr(self, "worker_futures", None) or ())
        if not futures:
            if raise_worker_errors:
                prior_err = getattr(self, "_collective_worker_error", None)
                self._collective_worker_error = None
                return [], prior_err
            return [], None
        deadline = time.monotonic() + timeout
        real_futures = [
            f for f in futures if isinstance(f, concurrent.futures.Future)
        ]
        other_futures = [
            f for f in futures if not isinstance(f, concurrent.futures.Future)
        ]
        pending: list[Any] = []
        worker_err: Optional[BaseException] = None
        ordinary_worker_err: Optional[Exception] = None
        if real_futures:
            done, still_pending = concurrent.futures.wait(
                real_futures, timeout=max(0.0, deadline - time.monotonic()))
            if raise_worker_errors or not self._owns_mpi_session:
                for future in done:
                    try:
                        exc = future.exception(timeout=0)
                    except concurrent.futures.CancelledError as e:
                        exc = e
                    except BaseException as e:
                        pending.append(future)
                        if raise_worker_errors:
                            worker_err = self._prefer_shutdown_error(
                                worker_err, e)
                            continue
                        raise
                    if exc is None:
                        continue
                    if isinstance(exc, concurrent.futures.BrokenExecutor):
                        self._mpi_worker_world_dead_seen = True
                    if raise_worker_errors:
                        try:
                            detached = _detach_future_exception(exc)
                        except BaseException as e:
                            pending.append(future)
                            worker_err = self._prefer_shutdown_error(
                                worker_err, e)
                            continue
                        worker_err = self._prefer_shutdown_error(
                            worker_err, detached)
                        if (isinstance(detached, Exception)
                                and ordinary_worker_err is None):
                            ordinary_worker_err = detached
                    elif isinstance(exc, Exception):
                        logger.warning(
                            f"RPC worker task raised during shutdown on "
                            f"shared MPI session: {exc}")
                    else:
                        raise exc
            pending.extend(still_pending)
        if raise_worker_errors or not self._owns_mpi_session:
            for future in other_futures:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    future.result(timeout=remaining)
                except (concurrent.futures.TimeoutError, TimeoutError):
                    pending.append(future)
                except BaseException as e:
                    if isinstance(e, concurrent.futures.BrokenExecutor):
                        self._mpi_worker_world_dead_seen = True
                    if raise_worker_errors:
                        worker_err = self._prefer_shutdown_error(worker_err, e)
                        if (isinstance(e, Exception)
                                and ordinary_worker_err is None):
                            ordinary_worker_err = e
                    elif isinstance(e, Exception):
                        logger.warning(
                            f"RPC worker task raised during shutdown on "
                            f"shared MPI session: {e}")
                    else:
                        raise
        if pending:
            if raise_worker_errors:
                if ordinary_worker_err is not None and getattr(
                        self, "_collective_worker_error", None) is None:
                    self._collective_worker_error = ordinary_worker_err
                if worker_err is not None and not isinstance(
                        worker_err, Exception):
                    return pending, worker_err
            stuck = [i for i, f in enumerate(futures) if f in pending]
            msg = (f"RPC MPI worker future(s) {stuck} did not complete within "
                   f"{timeout}s of shutdown")
            logger.warning(msg)
            return pending, TimeoutError(msg)
        if raise_worker_errors:
            prior_err = getattr(self, "_collective_worker_error", None)
            combined = (self._prefer_shutdown_error(prior_err, worker_err)
                        if worker_err is not None else prior_err)
            masked_ordinary = (prior_err if isinstance(prior_err, Exception)
                               else ordinary_worker_err)
            if (combined is not None and not isinstance(combined, Exception)
                    and masked_ordinary is not None):
                self._collective_worker_error = masked_ordinary
            else:
                self._collective_worker_error = None
            worker_err = combined
        return [], worker_err

    def shutdown(self):
        self._close_request_admission()
        with self._get_shutdown_lock():
            if self._shutdown_event.is_set():
                if getattr(self, "_mpi_retry_inflight", 0) > 0:
                    raise RuntimeError(
                        "RPC proxy shutdown retry is already in progress")
                retry_main_loop = getattr(self, "_main_loop_join_pending",
                                          False)
                if retry_main_loop:
                    self._main_loop_join_pending = False
                retry_remote = getattr(self, "_remote_shutdown_pending", False)
                if retry_remote:
                    self._remote_shutdown_pending = False
                retry_workers = getattr(self, "_worker_futures_wait_pending",
                                        False)
                if retry_workers:
                    self._worker_futures_wait_pending = False
                retry_mpi_graceful = getattr(
                    self, "_mpi_session_graceful_shutdown_pending", False)
                if retry_mpi_graceful:
                    self._mpi_session_graceful_shutdown_pending = False
                retry_mpi_abandon = getattr(self,
                                            "_mpi_session_abandon_pending",
                                            False)
                if retry_mpi_abandon:
                    self._mpi_session_abandon_pending = False
                retry_client = self._rpc_client_close_pending
                if retry_client:
                    self._rpc_client_close_pending = False
                has_mpi_retry = (retry_remote or retry_workers
                                 or retry_mpi_graceful or retry_mpi_abandon)
                if has_mpi_retry:
                    self._mpi_retry_inflight = (
                        getattr(self, "_mpi_retry_inflight", 0) + 1)
                if has_mpi_retry or retry_main_loop or retry_client:
                    self._shutdown_inflight = (
                        getattr(self, "_shutdown_inflight", 0) + 1)
            else:
                self._shutdown_event.set()
                self._shutdown_started = True
                self._shutdown_inflight = (
                    getattr(self, "_shutdown_inflight", 0) + 1)
                retry_main_loop = None
                retry_remote = None
                retry_workers = None
                retry_mpi_graceful = None
                retry_mpi_abandon = None
                retry_client = None
                has_mpi_retry = False
        if retry_client is not None:
            retry_err: Optional[BaseException] = None
            main_loop_not_attempted = bool(retry_main_loop)
            remote_still_pending = bool(retry_remote)
            workers_still_pending = bool(retry_workers)
            mpi_graceful_failed = bool(retry_mpi_graceful)
            mpi_abandon_failed = bool(retry_mpi_abandon)
            client_close_deferred = bool(retry_client)
            observed_collective_err: Optional[BaseException] = None
            if has_mpi_retry:
                try:
                    if retry_remote:
                        try:
                            pending_now, _ = self._wait_for_worker_futures(0.0)
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                            pending_now, read_err = (
                                self._collect_pending_futures_on_interrupt())
                            if read_err is not None:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, read_err)
                        try:
                            world_dead_now, probe_err = (
                                self._probe_mpi_worker_world_dead())
                        except BaseException as exc:
                            world_dead_now, probe_err = False, exc
                        if probe_err is not None:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, probe_err)
                        if not pending_now:
                            if (world_dead_now and not self._owns_mpi_session
                                    and not retry_mpi_abandon):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException as exc:
                                    mpi_abandon_failed = True
                                    retry_err = self._prefer_shutdown_error(
                                        retry_err, exc)
                            remote_still_pending = False
                            if probe_err is None:
                                self.worker_futures = []
                                workers_still_pending = False
                        elif probe_err is not None:
                            self.worker_futures = pending_now
                        elif world_dead_now:
                            remote_still_pending = False
                            self.worker_futures = pending_now
                            retry_err = self._prefer_shutdown_error(
                                retry_err,
                                TimeoutError(
                                    "RPC MPI worker world died before remote "
                                    "shutdown retry"))
                            if (not self._owns_mpi_session
                                    and not retry_mpi_abandon):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException as exc:
                                    mpi_abandon_failed = True
                                    retry_err = self._prefer_shutdown_error(
                                        retry_err, exc)
                        else:
                            try:
                                self.shutdown_remote()
                            except BaseException as exc:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, exc)
                                try:
                                    pending_after, _ = (
                                        self._wait_for_worker_futures(0.0))
                                except BaseException as wait_exc:
                                    retry_err = self._prefer_shutdown_error(
                                        retry_err, wait_exc)
                                    pending_after, read_err = (
                                        self.
                                        _collect_pending_futures_on_interrupt())
                                    if read_err is not None:
                                        retry_err = self._prefer_shutdown_error(
                                            retry_err, read_err)
                                try:
                                    world_dead_after, probe_after_err = (
                                        self._probe_mpi_worker_world_dead())
                                except BaseException as probe_exc:
                                    world_dead_after, probe_after_err = (
                                        False, probe_exc)
                                if probe_after_err is not None:
                                    retry_err = self._prefer_shutdown_error(
                                        retry_err, probe_after_err)
                                if world_dead_after:
                                    remote_still_pending = False
                                    if (not self._owns_mpi_session
                                            and not retry_mpi_abandon):
                                        try:
                                            self._abandon_mpi_session(
                                                clear_session=False)
                                        except BaseException as abandon_exc:
                                            mpi_abandon_failed = True
                                            retry_err = (
                                                self._prefer_shutdown_error(
                                                    retry_err, abandon_exc))
                                if not pending_after:
                                    remote_still_pending = False
                                    if probe_after_err is None:
                                        self.worker_futures = []
                                        workers_still_pending = False
                                else:
                                    self.worker_futures = pending_after
                            else:
                                self.worker_futures = pending_now
                                remote_still_pending = False
                    if (retry_workers and not remote_still_pending
                            and workers_still_pending and retry_err is None):
                        wait_err: Optional[BaseException] = None
                        try:
                            if self._uses_collective_shutdown():
                                pending, wait_err = (
                                    self._wait_for_worker_futures(
                                        self._WORKER_SHUTDOWN_TIMEOUT_S,
                                        raise_worker_errors=True))
                                if not pending:
                                    deferred_err = getattr(
                                        self, "_collective_worker_error", None)
                                    if isinstance(deferred_err, Exception):
                                        observed_collective_err = (
                                            observed_collective_err
                                            or deferred_err)
                                    if isinstance(wait_err, Exception):
                                        observed_collective_err = (
                                            observed_collective_err or wait_err)
                            else:
                                pending, wait_err = (
                                    self._wait_for_worker_futures(
                                        self._WORKER_SHUTDOWN_TIMEOUT_S))
                        except BaseException as exc:
                            wait_err = exc
                            pending = []
                            for f in (getattr(self, "worker_futures", None)
                                      or ()):
                                if isinstance(
                                        f,
                                        concurrent.futures.Future) and f.done():
                                    try:
                                        done_exc = f.exception(timeout=0)
                                    except (concurrent.futures.CancelledError
                                            ) as e:
                                        done_exc = e
                                    except BaseException as e:
                                        pending.append(f)
                                        wait_err = (self._prefer_shutdown_error(
                                            wait_err, e))
                                        continue
                                    if (not self._owns_mpi_session
                                            and isinstance(
                                                done_exc, concurrent.futures.
                                                BrokenExecutor)):
                                        self._mpi_worker_world_dead_seen = (
                                            True)
                                    if (done_exc is not None and
                                        (self._uses_collective_shutdown() or
                                         not isinstance(done_exc, Exception))):
                                        try:
                                            detached = (
                                                _detach_future_exception(
                                                    done_exc))
                                        except BaseException as detach_exc:
                                            pending.append(f)
                                            wait_err = (
                                                self._prefer_shutdown_error(
                                                    wait_err, detach_exc))
                                            continue
                                        if isinstance(detached, Exception):
                                            if getattr(
                                                    self,
                                                    "_collective_worker_error",
                                                    None) is None:
                                                self._collective_worker_error = (
                                                    detached)
                                        else:
                                            wait_err = (
                                                self._prefer_shutdown_error(
                                                    wait_err, detached))
                                else:
                                    pending.append(f)
                            if (not pending
                                    and self._uses_collective_shutdown()):
                                prior_err = getattr(self,
                                                    "_collective_worker_error",
                                                    None)
                                if isinstance(prior_err, Exception):
                                    observed_collective_err = (
                                        observed_collective_err or prior_err)
                                if prior_err is not None:
                                    wait_err = self._prefer_shutdown_error(
                                        wait_err, prior_err)
                        try:
                            world_dead_after_wait, probe_err = (
                                self._probe_mpi_worker_world_dead())
                        except BaseException as exc:
                            world_dead_after_wait, probe_err = False, exc
                        if probe_err is not None:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, probe_err)
                        if pending:
                            self.worker_futures = pending
                            if wait_err is not None:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, wait_err)
                            if (not self._owns_mpi_session
                                    and not retry_mpi_abandon
                                    and world_dead_after_wait):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException as exc:
                                    mpi_abandon_failed = True
                                    retry_err = (self._prefer_shutdown_error(
                                        retry_err, exc))
                        else:
                            if wait_err is not None:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, wait_err)
                            if (world_dead_after_wait
                                    and not self._owns_mpi_session
                                    and not retry_mpi_abandon):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException as exc:
                                    mpi_abandon_failed = True
                                    retry_err = (self._prefer_shutdown_error(
                                        retry_err, exc))
                            if probe_err is None:
                                self.worker_futures = []
                                workers_still_pending = False
                    if retry_mpi_graceful:
                        if self.mpi_session is not None:
                            logger_debug("Shutting down mpi session",
                                         color="yellow")
                            try:
                                self.mpi_session.shutdown()
                                logger_debug("Mpi session shutdown",
                                             color="yellow")
                                self.mpi_session = None
                            except BaseException as exc:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, exc)
                            else:
                                mpi_graceful_failed = False
                        else:
                            mpi_graceful_failed = False
                    if retry_mpi_abandon:
                        try:
                            self._abandon_mpi_session(
                                clear_session=bool(self._owns_mpi_session))
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                        else:
                            mpi_abandon_failed = False
                    if retry_client and not remote_still_pending:
                        try:
                            self._close_rpc_client()
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                        else:
                            client_close_deferred = False
                    if retry_main_loop:
                        try:
                            self._stop_main_loop()
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                        else:
                            main_loop_not_attempted = False
                finally:
                    with self._get_shutdown_lock():
                        if (self._uses_collective_shutdown()
                                and observed_collective_err is not None):
                            if (isinstance(observed_collective_err, Exception)
                                    and (workers_still_pending or
                                         (retry_err is not None and retry_err
                                          is not observed_collective_err))):
                                self._collective_worker_error = (
                                    observed_collective_err)
                                workers_still_pending = True
                            elif not workers_still_pending:
                                self._collective_worker_error = None
                        if main_loop_not_attempted:
                            self._main_loop_join_pending = True
                        if remote_still_pending:
                            self._remote_shutdown_pending = True
                        if workers_still_pending:
                            self._worker_futures_wait_pending = True
                        if mpi_graceful_failed:
                            self._mpi_session_graceful_shutdown_pending = True
                        if mpi_abandon_failed:
                            self._mpi_session_abandon_pending = True
                        if client_close_deferred:
                            self._rpc_client_close_pending = True
                        self._mpi_retry_inflight = max(
                            0,
                            getattr(self, "_mpi_retry_inflight", 1) - 1)
                        self._shutdown_inflight = max(
                            0,
                            getattr(self, "_shutdown_inflight", 1) - 1)
                        if (not self._owns_mpi_session
                                and self._mpi_retry_inflight == 0
                                and not getattr(
                                    self, "_remote_shutdown_pending", False)
                                and not getattr(
                                    self, "_worker_futures_wait_pending", False)
                                and not getattr(
                                    self,
                                    "_mpi_session_graceful_shutdown_pending",
                                    False) and not getattr(
                                        self, "_mpi_session_abandon_pending",
                                        False)):
                            logger_debug("Mpi session shutdown", color="yellow")
                            self.mpi_session = None
            elif retry_main_loop or retry_client:
                client_close_not_attempted = bool(retry_client)
                try:
                    if retry_client:
                        try:
                            self._close_rpc_client()
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                        else:
                            client_close_not_attempted = False
                    if retry_main_loop:
                        try:
                            self._stop_main_loop()
                        except BaseException as exc:
                            retry_err = self._prefer_shutdown_error(
                                retry_err, exc)
                        else:
                            main_loop_not_attempted = False
                finally:
                    with self._get_shutdown_lock():
                        if client_close_not_attempted:
                            self._rpc_client_close_pending = True
                        if main_loop_not_attempted:
                            self._main_loop_join_pending = True
                        self._shutdown_inflight = max(
                            0,
                            getattr(self, "_shutdown_inflight", 1) - 1)
            self._release_exit_hooks_if_clean()
            if retry_err is not None:
                raise retry_err
            return
        try:
            if not self._uses_collective_shutdown():
                self._shutdown_rank_local()
                return
            self._shutdown_collective()
        finally:
            with self._get_shutdown_lock():
                self._shutdown_inflight = max(
                    0,
                    getattr(self, "_shutdown_inflight", 1) - 1)
            self._release_exit_hooks_if_clean()

    def _shutdown_collective(self):
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")

        # Keep the server, MPI workers, and retry gate live until every rank has
        # acknowledged cleanup. RpcWorker resets its engine shutdown guard on a
        # failed attempt, so the caller may invoke shutdown() again explicitly.
        try:
            self.shutdown_remote()
        except BaseException:
            with self._get_shutdown_lock():
                self._shutdown_event.clear()
            raise

        shutdown_errors: list[BaseException] = []
        # Stop the response loop only after cleanup and commit are acknowledged.
        try:
            self._stop_main_loop()
        except BaseException as error:
            if getattr(self, "main_loop_thread", None) is not None:
                with self._get_shutdown_lock():
                    self._main_loop_join_pending = True
            shutdown_errors.append(error)
        # Worker futures complete only after followers observe the commit and
        # rank zero has joined its RPC server. Always converge them, including
        # for an externally owned pool, before allowing that pool to be reused.
        # Bound waiting on real Future objects so a wedged post-commit teardown
        # cannot block shutdown or interpreter exit indefinitely.
        all_futures = list(getattr(self, "worker_futures", None) or ())
        real_futures = [
            f for f in all_futures if isinstance(f, concurrent.futures.Future)
        ]
        other_futures = [
            f for f in all_futures
            if not isinstance(f, concurrent.futures.Future)
        ]
        pending_futures: list[Any] = []
        unread_done_futures: list[Any] = []
        wait_interrupted = False
        prior_collective_err = getattr(self, "_collective_worker_error", None)
        collective_worker_err: Optional[Exception] = (
            prior_collective_err
            if isinstance(prior_collective_err, Exception) else None)
        if real_futures:
            try:
                done, still_pending = concurrent.futures.wait(
                    real_futures, timeout=self._WORKER_SHUTDOWN_TIMEOUT_S)
            except BaseException as error:
                wait_interrupted = True
                shutdown_errors.append(error)
                done = set()
                still_pending = set()
                for future in real_futures:
                    if future.done():
                        done.add(future)
                    else:
                        still_pending.add(future)
            for future in done:
                try:
                    exc = future.exception(timeout=0)
                except concurrent.futures.CancelledError as error:
                    exc = error
                except BaseException as error:
                    unread_done_futures.append(future)
                    shutdown_errors.append(error)
                    continue
                if exc is not None:
                    if isinstance(exc, concurrent.futures.BrokenExecutor):
                        self._mpi_worker_world_dead_seen = True
                    try:
                        detached = _detach_future_exception(exc)
                    except BaseException as error:
                        unread_done_futures.append(future)
                        shutdown_errors.append(error)
                        continue
                    shutdown_errors.append(detached)
                    if (isinstance(detached, Exception)
                            and collective_worker_err is None):
                        collective_worker_err = detached
            pending_futures.extend(still_pending)
        for future in other_futures:
            try:
                future.result()
            except BaseException as error:
                if isinstance(error, concurrent.futures.BrokenExecutor):
                    self._mpi_worker_world_dead_seen = True
                shutdown_errors.append(error)
                if (isinstance(error, Exception)
                        and collective_worker_err is None):
                    collective_worker_err = error

        if pending_futures:
            if (collective_worker_err is not None
                    and not self._owns_mpi_session):
                self._collective_worker_error = collective_worker_err
            if not wait_interrupted:
                stuck = [
                    i for i, f in enumerate(all_futures) if f in pending_futures
                ]
                msg = (
                    f"RPC MPI worker future(s) {stuck} did not complete within "
                    f"{self._WORKER_SHUTDOWN_TIMEOUT_S}s of shutdown")
                logger.warning(msg)
                shutdown_errors.append(TimeoutError(msg))
            if self.mpi_session is not None:
                if self._owns_mpi_session:
                    try:
                        self._abandon_mpi_session()
                    except BaseException as error:
                        with self._get_shutdown_lock():
                            self._mpi_session_abandon_pending = True
                        shutdown_errors.append(error)
                else:
                    mpi_abandon_err: Optional[BaseException] = None
                    try:
                        world_dead, probe_err = (
                            self._probe_mpi_worker_world_dead())
                    except BaseException as error:
                        world_dead, probe_err = False, error
                    if probe_err is not None:
                        shutdown_errors.append(probe_err)
                    if world_dead:
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as error:
                            mpi_abandon_err = error
                            shutdown_errors.append(error)
                    with self._get_shutdown_lock():
                        self.worker_futures = (unread_done_futures +
                                               pending_futures)
                        self._worker_futures_wait_pending = True
                        if mpi_abandon_err is not None:
                            self._mpi_session_abandon_pending = True
        elif self.mpi_session is not None and self._owns_mpi_session:
            logger_debug("Shutting down mpi session", color="yellow")
            try:
                self.mpi_session.shutdown()
                logger_debug("Mpi session shutdown", color="yellow")
                self.mpi_session = None
            except BaseException as error:
                with self._get_shutdown_lock():
                    self._mpi_session_graceful_shutdown_pending = True
                shutdown_errors.append(error)

        try:
            self._close_rpc_client()
        except BaseException as error:
            with self._get_shutdown_lock():
                self._rpc_client_close_pending = True
            shutdown_errors.append(error)

        shared_probe_err: Optional[BaseException] = None
        shared_abandon_err: Optional[BaseException] = None
        if (not pending_futures and self.mpi_session is not None
                and not self._owns_mpi_session):
            try:
                world_dead, shared_probe_err = (
                    self._probe_mpi_worker_world_dead())
            except BaseException as error:
                world_dead, shared_probe_err = False, error
            if shared_probe_err is not None:
                shutdown_errors.append(shared_probe_err)
            if world_dead:
                try:
                    self._abandon_mpi_session(clear_session=False)
                except BaseException as error:
                    shared_abandon_err = error
                    shutdown_errors.append(error)

        raised_error: Optional[BaseException] = None
        if shutdown_errors:
            raised_error = next(
                (err
                 for err in shutdown_errors if not isinstance(err, Exception)),
                shutdown_errors[0],
            )
        worker_err_masked = (collective_worker_err is not None
                             and raised_error is not None
                             and raised_error is not collective_worker_err)
        if unread_done_futures and (not pending_futures
                                    or self._owns_mpi_session):
            with self._get_shutdown_lock():
                if worker_err_masked:
                    self._collective_worker_error = collective_worker_err
                self.worker_futures = unread_done_futures
                self._worker_futures_wait_pending = True
                if shared_abandon_err is not None:
                    self._mpi_session_abandon_pending = True
        elif (worker_err_masked
              and (not pending_futures or self._owns_mpi_session)):
            with self._get_shutdown_lock():
                self._collective_worker_error = collective_worker_err
                self.worker_futures = []
                self._worker_futures_wait_pending = True
                if shared_abandon_err is not None:
                    self._mpi_session_abandon_pending = True
        elif not pending_futures or self._owns_mpi_session:
            if (not pending_futures and self.mpi_session is not None
                    and not self._owns_mpi_session):
                if shared_probe_err is not None:
                    with self._get_shutdown_lock():
                        self._worker_futures_wait_pending = True
                        if shared_abandon_err is not None:
                            self._mpi_session_abandon_pending = True
                elif shared_abandon_err is not None:
                    with self._get_shutdown_lock():
                        self._mpi_session_abandon_pending = True
                else:
                    self._collective_worker_error = None
                    logger_debug("Mpi session shutdown", color="yellow")
                    self.mpi_session = None
            else:
                self._collective_worker_error = None

        if raised_error is not None:
            raise raised_error

    def _shutdown_rank_local(self):
        """Best-effort teardown for configurations without collective EP resources."""
        self._shutdown_event.set()
        logger_debug("Shutting down GenerationExecutorRpcProxy", color="yellow")
        shutdown_errors: list[BaseException] = []
        remote_failed = False
        keep_rpc_client_open = False

        # 1. shutdown the rpc server (PyExecutor Rank 0 + RPC server)
        try:
            self.shutdown_remote()
        except BaseException as error:
            remote_failed = True
            shutdown_errors.append(error)

        # 2. stop the main loop, so that no new rpc requests
        try:
            self._stop_main_loop()
        except BaseException as error:
            if getattr(self, "main_loop_thread", None) is not None:
                with self._get_shutdown_lock():
                    self._main_loop_join_pending = True
            shutdown_errors.append(error)

        # 3. shutdown the mpi session, this should wait until all the PyExecutor
        # processes are shutdown. When shutdown_remote failed before reaching
        # rank 0, or worker futures overrun _WORKER_SHUTDOWN_TIMEOUT_S after an
        # unacknowledged send, avoid blocking indefinitely so local teardown
        # still runs and incomplete shutdown stays observable/retriable.
        if self.mpi_session is not None:
            if remote_failed:
                if self._owns_mpi_session:
                    try:
                        self._abandon_mpi_session()
                    except BaseException as error:
                        with self._get_shutdown_lock():
                            self._mpi_session_abandon_pending = True
                        shutdown_errors.append(error)
                else:
                    pending: list[Any] = []
                    try:
                        pending, _ = self._wait_for_worker_futures(0.0)
                    except BaseException as exc:
                        pending, read_err = (
                            self._collect_pending_futures_on_interrupt())
                        shutdown_errors.append(exc)
                        if read_err is not None:
                            shutdown_errors.append(read_err)
                    mpi_abandon_err: Optional[BaseException] = None
                    try:
                        world_dead, probe_err = (
                            self._probe_mpi_worker_world_dead())
                    except BaseException as error:
                        world_dead, probe_err = False, error
                    if probe_err is not None:
                        shutdown_errors.append(probe_err)
                    if world_dead:
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as error:
                            mpi_abandon_err = error
                            shutdown_errors.append(error)
                    with self._get_shutdown_lock():
                        if pending:
                            self.worker_futures = pending
                            self._worker_futures_wait_pending = True
                            if not world_dead:
                                self._remote_shutdown_pending = True
                                self._rpc_client_close_pending = True
                                keep_rpc_client_open = True
                        elif probe_err is not None:
                            self._worker_futures_wait_pending = True
                        if mpi_abandon_err is not None:
                            self._mpi_session_abandon_pending = True
                        if (not pending and probe_err is None
                                and mpi_abandon_err is None):
                            logger_debug("Mpi session shutdown", color="yellow")
                            self.mpi_session = None
            else:
                wait_err: Optional[BaseException] = None
                try:
                    pending, wait_err = self._wait_for_worker_futures(
                        self._WORKER_SHUTDOWN_TIMEOUT_S)
                except BaseException as exc:
                    pending, read_err = (
                        self._collect_pending_futures_on_interrupt())
                    wait_err = (self._prefer_shutdown_error(exc, read_err)
                                if read_err is not None else exc)
                if wait_err is not None:
                    shutdown_errors.append(wait_err)
                    if self._owns_mpi_session:
                        try:
                            self._abandon_mpi_session()
                        except BaseException as error:
                            with self._get_shutdown_lock():
                                self._mpi_session_abandon_pending = True
                            shutdown_errors.append(error)
                    else:
                        mpi_abandon_err = None
                        try:
                            world_dead, probe_err = (
                                self._probe_mpi_worker_world_dead())
                        except BaseException as error:
                            world_dead, probe_err = False, error
                        if probe_err is not None:
                            shutdown_errors.append(probe_err)
                        if world_dead:
                            try:
                                self._abandon_mpi_session(clear_session=False)
                            except BaseException as error:
                                mpi_abandon_err = error
                                shutdown_errors.append(error)
                        with self._get_shutdown_lock():
                            self.worker_futures = pending
                            self._worker_futures_wait_pending = True
                            if mpi_abandon_err is not None:
                                self._mpi_session_abandon_pending = True
                elif self._owns_mpi_session:
                    logger_debug("Shutting down mpi session", color="yellow")
                    try:
                        self.mpi_session.shutdown()
                        logger_debug("Mpi session shutdown", color="yellow")
                        self.mpi_session = None
                    except BaseException as error:
                        with self._get_shutdown_lock():
                            self._mpi_session_graceful_shutdown_pending = True
                        shutdown_errors.append(error)
                else:
                    mpi_abandon_err = None
                    try:
                        world_dead, probe_err = (
                            self._probe_mpi_worker_world_dead())
                    except BaseException as error:
                        world_dead, probe_err = False, error
                    if probe_err is not None:
                        shutdown_errors.append(probe_err)
                    if world_dead:
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as error:
                            mpi_abandon_err = error
                            shutdown_errors.append(error)
                    if probe_err is not None:
                        with self._get_shutdown_lock():
                            self._worker_futures_wait_pending = True
                            if mpi_abandon_err is not None:
                                self._mpi_session_abandon_pending = True
                    else:
                        self.worker_futures = []
                        if mpi_abandon_err is not None:
                            with self._get_shutdown_lock():
                                self._mpi_session_abandon_pending = True
                        else:
                            logger_debug("Mpi session shutdown", color="yellow")
                            self.mpi_session = None

        if not keep_rpc_client_open:
            try:
                self._close_rpc_client()
            except BaseException as error:
                with self._get_shutdown_lock():
                    self._rpc_client_close_pending = True
                shutdown_errors.append(error)

        if shutdown_errors:
            for error in shutdown_errors:
                if not isinstance(error, Exception):
                    raise error
            raise shutdown_errors[0]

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
