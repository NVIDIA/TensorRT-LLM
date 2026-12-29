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
import copy
import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from typing import List, Optional, Union

from ...executor import mpi_session as mpi
from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.mpi_session import (MpiPoolSession, MpiSession,
                                     validate_session_world_size)
from ...executor.rpc.rpc_client import StreamEnd
from ...executor.rpc.rpc_common import RPCError, RPCTimeout
from ...executor.rpc_worker import RpcCleanupError, RpcWorker
from ...executor.utils import (PostprocWorkerConfig,
                               _check_collective_rpc_guard,
                               create_mpi_comm_session,
                               get_spawn_proxy_process_env)
from ...logger import logger
from ..utils import logger_debug, print_colored
from .executor import GenerationExecutor
from .result import IterationResult
from .rpc_proxy_mixin import RpcExecutorMixin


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
        self._shutdown_lock = threading.Lock()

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
        launched = ready = False
        try:
            self._create_mpi_session(model_world_size, mpi_session)
            self.worker_kwargs = dict(worker_kwargs, hmac_key=self.hmac_key)
            if self.worker_kwargs.get("llm_args") is not None:
                from ..._torch.pyexecutor.forward_hot_reload import \
                    propagate_startup_environment
                self.worker_kwargs["llm_args"] = propagate_startup_environment(
                    self.worker_kwargs["llm_args"], copy_args=True)

            if (self._uses_collective_shutdown()
                    and not mpi.supports_rank_futures(self.mpi_session)):
                raise ValueError(
                    "Collective RPC shutdown requires worker completion futures. "
                    "Use a local MPI session or disable per_layer_dynamic and "
                    "adaptive EPLB when using pre-spawned remote MPI workers.")

            # Schedule before dispatch, without tying interpreter exit to a
            # possibly silent RPC peer. Only a proven rejection permits reuse.
            setup = self.rpc_client._control_future("setup_engine")
            launched = True
            try:
                self.launch_workers()
            except BaseException as error:
                launched = not mpi.is_pre_dispatch_failure(
                    error, self.mpi_session)
                raise
            # An error reply does not prove the other ranks left setup.
            self._wait_for_engine_setup(setup)
            ready = True
            self._setup_mainloop_with_tasks()
        except BaseException as error:
            if ready:
                # No stream is guaranteed to have started. Rank zero still
                # needs a normal shutdown after successful engine setup.
                self._stream_end = None
                try:
                    self.shutdown()
                except BaseException as cleanup_error:
                    logger.warning(
                        f"RPC shutdown after response thread failure: {cleanup_error}"
                    )
            if not self._shutdown_event.is_set():
                self.doing_shutdown = True
                self._abandon_session(error, launched=launched)
                self._stop_response_loop()
            raise

    def launch_workers(self):
        logger.debug("Launching workers")
        assert self.mpi_session is not None
        # Keep the futures: on an externally owned (shared) session, shutdown
        # waits on them so worker teardown finishes before the pool is reused.
        self.worker_futures = self.mpi_session.submit(RpcWorker.main_task,
                                                      rpc_addr=self.rpc_addr,
                                                      **self.worker_kwargs)

        if self._uses_collective_shutdown():
            futures = self.worker_futures
            if (not isinstance(futures, (list, tuple))
                    or len(futures) != self.model_world_size
                    or not all(isinstance(f, Future) for f in futures)
                    or len({id(f)
                            for f in futures}) != self.model_world_size):
                raise RuntimeError(
                    "MPI provider did not return one distinct completion future "
                    "per rank after dispatch. Do not reuse this session.")

    def _setup_mainloop_with_tasks(self):
        """Setup mainloop with tasks needed for RpcProxy.

        Note: Stats and kv_events are now fetched on-demand via direct RPC calls
        (get_stats, aget_stats, get_kv_events, aget_kv_events), not via streaming loops.
        """
        self._stream_end = StreamEnd(self._discard_responses)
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

    def _check_worker_failure(self) -> None:
        for worker in self.worker_futures:
            if worker.done():
                worker.result()
        error = mpi.check_batch_error(self.mpi_session, self.worker_futures)
        if isinstance(error, BaseException):
            raise error

    def _wait_for_engine_setup(self, setup):
        # Do not impose a deadline on healthy model loading. Non-collective
        # followers can finish normally before rank zero replies.
        workers = set(self.worker_futures)
        while True:
            done, _ = wait([setup, *workers],
                           timeout=0.2,
                           return_when=FIRST_COMPLETED)
            if setup.done() and setup.exception() is not None:
                return setup.result()
            try:
                self._check_worker_failure()
            except Exception:
                # A worker may fail immediately after sending its setup error.
                if wait([setup],
                        timeout=0.2)[0] and setup.exception() is not None:
                    return setup.result()
                raise
            if setup.done():
                return setup.result()
            workers.difference_update(done)
            if self.worker_futures and (not workers or
                                        (self._uses_collective_shutdown()
                                         and done)):
                # A setup error can already be on its way from rank zero.
                if wait([setup], timeout=2.0)[0]:
                    return setup.result()
                raise RuntimeError(
                    "RPC worker exited before engine setup completed")

    def _shutdown_call(self, method: str) -> None:
        # Include send time. The server deadline alone cannot bound a stalled
        # transport, nor detect an MPI worker or manager dying mid-call.
        timeout = self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        deadline = time.monotonic() + timeout
        call = self.rpc_client._control_future(method, timeout)
        try:
            while True:
                self._check_worker_failure()
                if call.done():
                    return call.result()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RPCTimeout(f"Timed out waiting for RPC {method}")
                wait([call], timeout=min(0.1, remaining))
        finally:
            call.cancel()

    def _drain_stream(self) -> None:
        end = self._stream_end
        if end is None:
            return
        deadline = time.monotonic() + self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        while True:
            self._check_worker_failure()
            if isinstance(end, StreamEnd) and end.cancel_error is not None:
                self._stream_drain_error = copy.copy(end.cancel_error)
            if (isinstance(end, StreamEnd) and not end.send_started and
                (end.cancel_error is not None or self._response_loop_finished)):
                return
            if end.is_set() or isinstance(self.rpc_client._reader_error,
                                          BaseException):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._stream_drain_error is not None:
                    return
                raise TimeoutError("Timed out draining RPC worker responses")
            end.wait(min(0.1, remaining))

    def _shutdown_rank_local(self) -> None:
        # Even after losing a peer manager, rank zero may still need this
        # message. Bound the send independently of the worker join.
        timeout = self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
        call = self.rpc_client._control_future("shutdown",
                                               timeout,
                                               need_response=False)
        deadline = time.monotonic() + timeout
        failure = None
        try:
            while not call.done():
                if failure is None:
                    error = mpi.check_batch_error(self.mpi_session,
                                                  self.worker_futures)
                    if isinstance(error, BaseException):
                        failure = error
                        deadline = min(deadline, time.monotonic() + 1.0)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if failure is not None:
                        raise failure
                    raise RPCTimeout("Timed out sending RPC shutdown")
                wait([call], timeout=min(0.1, remaining))
            call.result()
            if failure is not None:
                raise failure
        finally:
            call.cancel()

    def _uses_collective_shutdown(self) -> bool:
        return uses_collective_shutdown(
            getattr(self, "worker_kwargs", {}).get("llm_args"))

    def shutdown_remote(self) -> None:
        """Drain acknowledged collective cleanup. Rank-local delivery is best effort."""
        logger_debug("Shutting down rpc remote", color="yellow")
        if not self._uses_collective_shutdown():
            self._shutdown_rank_local()
            return
        self._shutdown_call("shutdown")
        self._cleanup_acknowledged = True
        # After acknowledged cleanup the followers need the commit, even
        # when the stream stalls or the caller interrupts the drain.
        try:
            self._drain_stream()
        except BaseException as error:
            self._stream_drain_error = error
        self._shutdown_call("commit_shutdown")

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

    _shutdown_attempt = None
    _shutdown_owner = None
    _stream_end = None
    _stream_drain_error: Optional[BaseException] = None
    _stream_error: Optional[BaseException] = None
    _retry_timer: Optional[threading.Timer] = None
    _cleanup_acknowledged = False
    _close_failed = False
    _fatal_error: Optional[BaseException] = None

    _joining_session = None
    _owner_cleanup = None

    def shutdown(self):
        self._shutdown_with_owner(None)

    def _shutdown_with_owner(self, cleanup, owner_session=None):
        # The proxy and LLM can each initiate teardown. A reentrant LLM
        # leaves its cleanup with the active attempt instead of joining it.
        attempt = None
        owner = False
        succeeded = False
        failure = None
        try:
            with self._shutdown_lock:
                session = self._joining_session
                if session is None:
                    session = self.mpi_session
                if session is None:
                    session = owner_session
                if session is not None:
                    mpi.check_completion_thread(session)
                if cleanup is not None and self._owner_cleanup is None:
                    self._owner_cleanup = cleanup
                attempt = self._shutdown_attempt
                if attempt is None:
                    if (self._shutdown_event.is_set() and not self._close_failed
                            and self._owner_cleanup is None):
                        return
                    attempt = Future()
                    owner = True
                    self._joining_session = session
                    self._shutdown_owner = threading.current_thread()
                    self._shutdown_attempt = attempt
                elif (self._shutdown_owner is threading.current_thread()
                      or (self._shutdown_event.is_set()
                          and self.rpc_client._in_worker_thread() is True)):
                    return
            if not owner:
                while True:
                    try:
                        return attempt.result(timeout=0.1)
                    except TimeoutError:
                        if attempt.done():
                            return attempt.result()

            if self._retry_timer is not None:
                self._retry_timer.cancel()
                self._retry_timer = None
            if self._close_failed:
                self._close_client()
            elif not self._shutdown_event.is_set():
                self._shutdown_once()
            succeeded = True
        except BaseException as error:
            failure = error
            if owner:
                deferred = self._stream_drain_error
                if deferred is not None and error is not deferred and error.__cause__ is None:
                    raise error from deferred
            raise
        finally:
            if owner:
                self._complete_shutdown(attempt, succeeded, failure)

    def _complete_shutdown(self, attempt, succeeded, failure):
        # Decide whether an owner joined and settle an unowned attempt under
        # the same lock. A late LLM caller can then claim its own cleanup.
        release = None
        try:
            with self._shutdown_lock:
                if self._shutdown_event.is_set() and not self._close_failed:
                    atexit.unregister(self.shutdown)
                    release = self._owner_cleanup
                if release is None:
                    self._settle_shutdown(attempt, succeeded, failure)
                    return
            release()
        except BaseException as error:
            if failure is None:
                succeeded = False
                failure = error
                raise
            logger.warning("Owner cleanup failed after RPC shutdown failure")
        finally:
            # The LLM retains its own session if its local cleanup fails.
            if self._shutdown_attempt is attempt:
                with self._shutdown_lock:
                    if release is not None:
                        self._owner_cleanup = None
                    self._settle_shutdown(attempt, succeeded, failure)

    def _settle_shutdown(self, attempt, succeeded, failure):
        try:
            if succeeded:
                attempt.set_result(None)
            else:
                if failure is None:
                    failure = RuntimeError("Interrupted RPC shutdown")
                attempt.set_exception(failure)
        finally:
            self._stream_drain_error = None
            self._joining_session = None
            self._shutdown_owner = self._shutdown_attempt = None

    def _arm_retry_drain(self) -> None:
        # Cleanup may have stopped rank zero's stream. A retry needs the
        # unary channel, so bound just this subscription in the background.
        if self._response_loop_finished or not self.main_loop_thread:
            self._fail_pending_results()
            return
        end = self._stream_end
        if end is None or end.is_set():
            return

        def expire():
            with self._shutdown_lock:
                if (self._retry_timer is not timer
                        or self._response_loop_finished or end.is_set()):
                    return
                error = TimeoutError(
                    "Timed out draining RPC responses after cleanup failure")
            # The reader may already hold a final that has no queue entry yet.
            # Only the consumer can fail unmatched requests after that final.
            self.rpc_client._cancel_stream(end, error)

        timer = threading.Timer(self._COLLECTIVE_SHUTDOWN_TIMEOUT_S, expire)
        timer.daemon = True
        self._retry_timer = timer
        timer.start()

    def _shutdown_once(self):
        with self._rpc_results_lock:
            self.doing_shutdown = True
        try:
            self.shutdown_remote()
        except BaseException as error:
            if (not self._cleanup_acknowledged and isinstance(error, RPCError)
                    and isinstance(error.cause, RpcCleanupError)):
                try:
                    self._check_worker_failure()
                    self._arm_retry_drain()
                except BaseException as terminal:
                    self._retire_workers(terminal)
                    raise
                raise
            self._retire_workers(error)
            raise

        try:
            self._finish_shutdown()
        except BaseException as error:
            self._retire_workers(error)
            raise

        close_error = self._stop_response_loop()
        if self._stream_drain_error is not None:
            raise self._stream_drain_error
        if self._stream_error is not None:
            # A request may retain the stream cause. Never attach a shutdown
            # caller's traceback to that same exception.
            try:
                reported = copy.copy(self._stream_error)
            except Exception:
                reported = RPCError("RPC stream failed",
                                    cause=self._stream_error)
            raise reported
        if close_error is not None:
            raise close_error

    def _retire_workers(self, error: BaseException) -> None:
        # Release exit joins before cancelling any RPC callbacks. Let finals
        # already in transit reach the reader even if the leader has failed.
        self._abandon_session(error)
        try:
            if self._stream_end is not None and not self._response_loop_finished:
                self._stream_end.wait(
                    min(0.2, self._COLLECTIVE_SHUTDOWN_TIMEOUT_S))
        except BaseException as drain_error:
            logger.warning(
                f"RPC drain after worker failure interrupted: {drain_error}")
        finally:
            self._stop_response_loop()

    _response_loop_finished = False

    async def _fetch_responses_loop_async(self):
        error = None
        try:
            await super()._fetch_responses_loop_async()
        except Exception as exc:
            # Preserve the engine failure carried by an RPC error frame.
            error = exc
            if isinstance(exc, RPCError) and exc.cause is not None:
                # A decoded custom exception may lack fields needed by its
                # formatter. The wire wrapper keeps both message and cause.
                cause = exc.cause
                if (type(cause).__module__ == "builtins" or
                    (type(cause).__str__ is BaseException.__str__
                     and type(cause).__repr__ is BaseException.__repr__)):
                    error = cause
        finally:
            with self._rpc_results_lock:
                if not self.doing_shutdown:
                    if error is None:
                        error = ConnectionError(
                            "RPC response stream ended unexpectedly")
                    self._set_fatal_error(error)
                if self._stream_error is None:
                    self._stream_error = error
            self._fail_pending_results()
            # Consumer completion and a terminal frame on the wire are
            # independent. Only the reader may signal the latter.
            self._response_loop_finished = True
            timer = self._retry_timer
            if timer is not None:
                timer.cancel()

    def _fail_pending_results(self) -> None:
        cause = self._stream_error
        if cause is None:
            cause = self._stream_drain_error
        self._fail_rpc_results(cause if cause is not None else RuntimeError(
            "RPC executor shut down"))

    def _close_client(self):
        self._close_failed = True
        self.rpc_client.close(wait=False)
        if self.rpc_client._transport_closed is False:
            raise RuntimeError("RPC client deferred transport close")
        self._close_failed = False

    def _stop_response_loop(self) -> Optional[BaseException]:
        self._close_failed = True
        self._shutdown_event.set()
        failure = None
        try:
            # Cancellation callbacks can themselves wait on this attempt.
            self._close_client()
        except BaseException as error:
            self._close_failed = True
            failure = error
            logger.warning(f"Failed to close RPC client: {error}")

        thread = self.main_loop_thread
        if thread and thread.ident is not None and threading.current_thread(
        ) != thread:
            thread.join(timeout=2.0)
        if thread and thread.is_alive() and not self._response_loop_finished:
            end = self._stream_end
            if end is None:
                return failure
            if (self._close_failed or self._stream_drain_error is None
                    or self.rpc_client._has_pending_stream_data(end)):
                # Cancellation follows real finals. Keep the consumer in
                # charge of delivery, but never claim it finished dispatch.
                return failure or TimeoutError(
                    "RPC response dispatch is still running")
        self._fail_pending_results()
        return failure

    def _abandon_session(self,
                         error: BaseException,
                         *,
                         launched: bool = True) -> None:
        session, self.mpi_session = self.mpi_session, None
        if session is None:
            return
        try:
            if not launched:
                # submit() handles partial dispatch. A pre-dispatch failure
                # leaves a shared session (including the remote singleton) usable.
                if self._owns_mpi_session:
                    session.shutdown(wait=False)
            elif self._owns_mpi_session:
                session.shutdown_abort(reason=error)
            else:
                session.release_exit_joins()
        except BaseException as cleanup_error:
            logger.warning(f"Failed to retire RPC workers: {cleanup_error}")

    def _finish_shutdown(self) -> None:
        collective = self._uses_collective_shutdown()
        futures = self.worker_futures
        if collective:
            deadline = time.monotonic() + self._COLLECTIVE_SHUTDOWN_TIMEOUT_S
            pending = set(futures)
            while pending:
                self._check_worker_failure()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for RPC worker exit")
                _, pending = wait(pending,
                                  timeout=min(0.1, remaining),
                                  return_when=FIRST_COMPLETED)
            self._check_worker_failure()
        elif not self._owns_mpi_session:
            pending = set(futures)
            while pending:
                error = mpi.check_batch_error(self.mpi_session, futures)
                if isinstance(error, BaseException):
                    raise error
                done, pending = wait(pending,
                                     timeout=0.1,
                                     return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        future.result()
                    except Exception as error:
                        logger.warning(
                            f"RPC worker failed during shutdown: {error}")

        if self.mpi_session is not None and self._owns_mpi_session:
            if collective and isinstance(self.mpi_session, MpiPoolSession):
                # Converged. The watchdog now owns the only disconnect.
                session, self.mpi_session = self.mpi_session, None
                session.shutdown_abort(
                    grace=self._COLLECTIVE_SHUTDOWN_TIMEOUT_S,
                    raise_on_timeout=True)
                return
            self.mpi_session.shutdown()
        self.mpi_session = None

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
