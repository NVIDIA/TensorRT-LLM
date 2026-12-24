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
from ...executor.utils import (PostprocWorkerConfig,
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
        self._register_shared_pool_exit_hook()
        try:
            # Invoke model creation on the remote
            # TBD: Move model creation to the mpi task, or left in RPC?
            self.setup_engine_remote()

            # Setup main loop after engine is ready
            self._setup_mainloop_with_tasks()
        except BaseException:
            self._cleanup_failed_init()
            raise

    def _cleanup_failed_init(self) -> None:
        """Tear down partially initialized workers and release exit hooks if safe."""
        try:
            self.shutdown()
            return
        except Exception as cleanup_exc:
            logger.warning(
                f"Failed to shut down RPC proxy after initialization error: "
                f"{cleanup_exc}")
        if self._owns_mpi_session:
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
        try:
            self._close_rpc_client()
        except Exception as close_exc:
            logger.debug(
                f"Failed to close RPC client after initialization error: "
                f"{close_exc}")
        with self._get_shutdown_lock():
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
        if atexit_cb is not None:
            atexit.unregister(atexit_cb)
        atexit.unregister(self.shutdown)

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

    def _is_mpi_worker_world_dead(self) -> bool:
        """Return True only when independent signals confirm the worker world died."""
        session = getattr(self, "mpi_session", None)
        if session is None:
            return False
        if getattr(session, "_pool_dead", False):
            return True
        check = getattr(session, "check_worker_error", None)
        if callable(check):
            try:
                if check() is not None:
                    return True
            except Exception:
                pass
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
                except Exception:
                    continue
                if isinstance(exc, concurrent.futures.BrokenExecutor):
                    return True
        return False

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

    @property
    def shutdown_complete(self) -> bool:
        """Whether ``shutdown()`` has completed all pending teardown work."""
        with self._get_shutdown_lock():
            shutdown_event = getattr(self, "_shutdown_event", None)
            return ((shutdown_event is not None and shutdown_event.is_set())
                    and getattr(self, "_shutdown_inflight", 0) == 0
                    and getattr(self, "_mpi_retry_inflight", 0) == 0
                    and getattr(self, "mpi_session", None) is None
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
        if atexit_cb is not None:
            atexit.unregister(atexit_cb)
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
            if (not pending and
                    not getattr(self, "_mpi_session_abandon_pending", False)):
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
        if real_futures:
            done, still_pending = concurrent.futures.wait(
                real_futures, timeout=max(0.0, deadline - time.monotonic()))
            if raise_worker_errors or not self._owns_mpi_session:
                for future in done:
                    try:
                        exc = future.exception(timeout=0)
                    except BaseException as e:
                        exc = e
                    if exc is None:
                        continue
                    if raise_worker_errors:
                        if worker_err is None:
                            worker_err = _detach_future_exception(exc)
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
                    if raise_worker_errors:
                        if worker_err is None:
                            worker_err = e
                    elif isinstance(e, Exception):
                        logger.warning(
                            f"RPC worker task raised during shutdown on "
                            f"shared MPI session: {e}")
                    else:
                        raise
        if pending:
            if raise_worker_errors and worker_err is not None:
                if getattr(self, "_collective_worker_error", None) is None:
                    self._collective_worker_error = worker_err
            stuck = [i for i, f in enumerate(futures) if f in pending]
            msg = (f"RPC MPI worker future(s) {stuck} did not complete within "
                   f"{timeout}s of shutdown")
            logger.warning(msg)
            return pending, TimeoutError(msg)
        if raise_worker_errors:
            prior_err = getattr(self, "_collective_worker_error", None)
            self._collective_worker_error = None
            if prior_err is not None:
                worker_err = prior_err
        return [], worker_err

    def shutdown(self):
        self._close_request_admission()
        with self._get_shutdown_lock():
            if self._shutdown_event.is_set():
                if getattr(self, "_mpi_retry_inflight", 0) > 0:
                    raise RuntimeError(
                        "RPC proxy shutdown retry is already in progress")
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
                if has_mpi_retry or retry_client:
                    self._shutdown_inflight = (
                        getattr(self, "_shutdown_inflight", 0) + 1)
            else:
                self._shutdown_event.set()
                self._shutdown_started = True
                self._shutdown_inflight = (
                    getattr(self, "_shutdown_inflight", 0) + 1)
                retry_remote = None
                retry_workers = None
                retry_mpi_graceful = None
                retry_mpi_abandon = None
                retry_client = None
                has_mpi_retry = False
        if retry_client is not None:
            retry_err: Optional[BaseException] = None
            remote_still_pending = bool(retry_remote)
            workers_still_pending = bool(retry_workers)
            mpi_graceful_failed = bool(retry_mpi_graceful)
            mpi_abandon_failed = bool(retry_mpi_abandon)
            client_close_deferred = bool(retry_client and retry_remote)
            if has_mpi_retry:
                try:
                    if retry_remote:
                        try:
                            pending_now, _ = self._wait_for_worker_futures(0.0)
                        except BaseException:
                            pending_now = [
                                f for f in (
                                    getattr(self, "worker_futures", None) or ())
                                if not (isinstance(f, concurrent.futures.Future)
                                        and f.done())
                            ]
                        world_dead_now = self._is_mpi_worker_world_dead()
                        if not pending_now:
                            if (world_dead_now and not self._owns_mpi_session
                                    and not retry_mpi_abandon):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException as exc:
                                    mpi_abandon_failed = True
                                    if retry_err is None:
                                        retry_err = exc
                            self.worker_futures = []
                            remote_still_pending = False
                            workers_still_pending = False
                        elif world_dead_now:
                            remote_still_pending = False
                            self.worker_futures = pending_now
                            retry_err = TimeoutError(
                                "RPC MPI worker world died before remote "
                                "shutdown retry")
                            if (not self._owns_mpi_session
                                    and not retry_mpi_abandon):
                                try:
                                    self._abandon_mpi_session(
                                        clear_session=False)
                                except BaseException:
                                    mpi_abandon_failed = True
                        else:
                            try:
                                self.shutdown_remote()
                            except BaseException as exc:
                                retry_err = exc
                                try:
                                    pending_after, _ = (
                                        self._wait_for_worker_futures(0.0))
                                except BaseException:
                                    pending_after = pending_now
                                world_dead_after = (
                                    self._is_mpi_worker_world_dead())
                                if world_dead_after:
                                    remote_still_pending = False
                                    if (not self._owns_mpi_session
                                            and not retry_mpi_abandon):
                                        try:
                                            self._abandon_mpi_session(
                                                clear_session=False)
                                        except BaseException:
                                            mpi_abandon_failed = True
                                if not pending_after:
                                    self.worker_futures = []
                                    remote_still_pending = False
                                    workers_still_pending = False
                                else:
                                    self.worker_futures = pending_after
                            else:
                                remote_still_pending = False
                    if (retry_workers and not remote_still_pending
                            and workers_still_pending and retry_err is None):
                        try:
                            if self._uses_collective_shutdown():
                                pending, wait_err = (
                                    self._wait_for_worker_futures(
                                        self._WORKER_SHUTDOWN_TIMEOUT_S,
                                        raise_worker_errors=True))
                            else:
                                pending, wait_err = (
                                    self._wait_for_worker_futures(
                                        self._WORKER_SHUTDOWN_TIMEOUT_S))
                        except BaseException as exc:
                            retry_err = exc
                        else:
                            world_dead_after_wait = (
                                self._is_mpi_worker_world_dead())
                            if pending:
                                self.worker_futures = pending
                                retry_err = wait_err
                                if (not self._owns_mpi_session
                                        and not retry_mpi_abandon
                                        and world_dead_after_wait):
                                    try:
                                        self._abandon_mpi_session(
                                            clear_session=False)
                                    except BaseException:
                                        mpi_abandon_failed = True
                            else:
                                if wait_err is not None:
                                    retry_err = wait_err
                                if (world_dead_after_wait
                                        and not self._owns_mpi_session
                                        and not retry_mpi_abandon):
                                    try:
                                        self._abandon_mpi_session(
                                            clear_session=False)
                                    except BaseException as exc:
                                        mpi_abandon_failed = True
                                        if retry_err is None:
                                            retry_err = exc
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
                                if retry_err is None:
                                    retry_err = exc
                            else:
                                mpi_graceful_failed = False
                        else:
                            mpi_graceful_failed = False
                    if retry_mpi_abandon:
                        try:
                            self._abandon_mpi_session(
                                clear_session=bool(self._owns_mpi_session))
                        except BaseException as exc:
                            if retry_err is None:
                                retry_err = exc
                        else:
                            mpi_abandon_failed = False
                    if retry_client and not remote_still_pending:
                        client_close_deferred = False
                        try:
                            self._close_rpc_client()
                        except BaseException as exc:
                            if retry_err is None:
                                retry_err = exc
                finally:
                    with self._get_shutdown_lock():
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
            elif retry_client:
                try:
                    self._close_rpc_client()
                except BaseException as exc:
                    if retry_err is None:
                        retry_err = exc
                finally:
                    with self._get_shutdown_lock():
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
        if real_futures:
            done, still_pending = concurrent.futures.wait(
                real_futures, timeout=self._WORKER_SHUTDOWN_TIMEOUT_S)
            for future in done:
                try:
                    exc = future.exception(timeout=0)
                except BaseException as error:
                    exc = error
                if exc is not None:
                    shutdown_errors.append(_detach_future_exception(exc))
            pending_futures.extend(still_pending)
        for future in other_futures:
            try:
                future.result()
            except BaseException as error:
                shutdown_errors.append(error)

        if pending_futures:
            stuck = [
                i for i, f in enumerate(all_futures) if f in pending_futures
            ]
            msg = (f"RPC MPI worker future(s) {stuck} did not complete within "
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
                    if self._is_mpi_worker_world_dead():
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as error:
                            mpi_abandon_err = error
                            shutdown_errors.append(error)
                    with self._get_shutdown_lock():
                        self.worker_futures = pending_futures
                        self._worker_futures_wait_pending = True
                        if mpi_abandon_err is not None:
                            self._mpi_session_abandon_pending = True
        elif self.mpi_session is not None:
            if self._owns_mpi_session:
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
                logger_debug("Mpi session shutdown", color="yellow")
                self.mpi_session = None

        try:
            self._close_rpc_client()
        except BaseException as error:
            shutdown_errors.append(error)

        if shutdown_errors:
            raise shutdown_errors[0]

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
                        pending = [
                            f for f in (
                                getattr(self, "worker_futures", None) or ())
                            if not (isinstance(f, concurrent.futures.Future)
                                    and f.done())
                        ]
                        shutdown_errors.append(exc)
                    mpi_abandon_err: Optional[BaseException] = None
                    world_dead = self._is_mpi_worker_world_dead()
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
                        if mpi_abandon_err is not None:
                            self._mpi_session_abandon_pending = True
                        if not pending and mpi_abandon_err is None:
                            logger_debug("Mpi session shutdown", color="yellow")
                            self.mpi_session = None
            else:
                wait_err: Optional[BaseException] = None
                try:
                    pending, wait_err = self._wait_for_worker_futures(
                        self._WORKER_SHUTDOWN_TIMEOUT_S)
                except BaseException as exc:
                    pending = [
                        f for f in (getattr(self, "worker_futures", None) or ())
                        if not (isinstance(f, concurrent.futures.Future)
                                and f.done())
                    ]
                    wait_err = exc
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
                        if self._is_mpi_worker_world_dead():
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
                    if self._is_mpi_worker_world_dead():
                        try:
                            self._abandon_mpi_session(clear_session=False)
                        except BaseException as error:
                            mpi_abandon_err = error
                            shutdown_errors.append(error)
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
                shutdown_errors.append(error)

        if shutdown_errors:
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
