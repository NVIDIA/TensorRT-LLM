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
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

try:
    import ray
except ModuleNotFoundError as e:
    e.msg = """Cannot import Ray. Please install 'ray' package to use ray orchestrator"""
    raise

from ray.util.placement_group import (get_current_placement_group,
                                      placement_group)

try:
    # Ray >= 2.55.0
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
except ImportError:
    # Older Ray re-exported it from ray.util.placement_group
    from ray.util.placement_group import PlacementGroupSchedulingStrategy

from tensorrt_llm._utils import nvtx_range_debug
from tensorrt_llm.executor.ray.utils import unwrap_ray_errors
from tensorrt_llm.logger import logger

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.ray.gpu_worker import RayGPUWorker, RayWorkerWrapper
from ...executor.request import GenerationRequest
from ...executor.utils import (EngineDeadError, PostprocWorkerConfig,
                               RequestRejectedError)
from ..utils import logger_debug
from .executor import ENGINE_CONFIG_RPC_TIMEOUT_S, GenerationExecutor
from .result import GenerationResult
from .rpc_proxy_mixin import RpcExecutorMixin

__all__ = [
    "RayExecutor",
]

_MEMORY_OPERATION_TIMEOUT_S = 300.0

if TYPE_CHECKING:
    from ray.actor import ActorClass


class RayExecutor(RpcExecutorMixin, GenerationExecutor):
    _results: dict[int, GenerationResult]

    def __init__(self,
                 worker_kwargs: Dict,
                 model_world_size: int,
                 postproc_worker_config: PostprocWorkerConfig,
                 is_llm_executor: bool,
                 tp_size=1):
        os.environ['RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'] = '1'
        os.environ["RAY_DEDUP_LOGS"] = "0"  # for debug

        super().__init__(model_world_size, postproc_worker_config,
                         is_llm_executor)

        self._memory_control_lock = threading.Lock()
        self._memory_control_failed = False
        self._memory_operation_active: str | None = None
        self._memory_parked_tags: set[str] = set()
        self.has_start_local_cluser = False
        runtime_env = {
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"
            }
        }

        ray_init_args = {
            "include_dashboard": False,
            "namespace": "trtllm",
            "ignore_reinit_error": True,
            "runtime_env": runtime_env
        }

        try:
            if os.environ.get("TLLM_RAY_FORCE_LOCAL_CLUSTER", "0") != "1":
                try:
                    ray.init(address="auto", **ray_init_args)
                    logger.info(f"Attached to an existing Ray cluster.")
                except ConnectionError:
                    logger.info(f"Ray cluster not found, starting a new one.")

                if not ray.is_initialized():
                    ray.init(**ray_init_args)
                    self.has_start_local_cluser = True
            else:
                ray.init(address="local", **ray_init_args)
                self.has_start_local_cluser = True

            self.world_size = model_world_size
            self.tp_size = tp_size
            self.master_address = ray.util.get_node_ip_address()

            self.worker_kwargs = dict(
                **worker_kwargs,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor)

            self.init_rpc_executor()
            # Inject the generated HMAC key into worker_kwargs for workers
            self.worker_kwargs['hmac_key'] = self.hmac_key
            self.worker_kwargs['rpc_addr'] = self.rpc_addr

            placement_config = getattr(self.worker_kwargs['llm_args'],
                                       'ray_placement_config', None)
            defer_workers_init = placement_config.defer_workers_init if placement_config else False

            if defer_workers_init:
                self.workers = [
                ]  # Placeholder, will be initialized in setup_async
                self._mainloop_started = False  # DO NOT start mainloop until after setup_engine_remote_async is called
            else:
                # Deferring is requested through defer_workers_init above, not
                # inferred from the calling context: a synchronous LLM() built
                # inside a coroutine still has to create its workers here.
                self.init_workers_sync()
                self.setup_engine_remote()
                self.setup_mainloop(tasks=[self._fetch_responses_loop_async],
                                    thread_name="ray_executor_main_loop")

        except BaseException as e:
            interrupt_error: BaseException | None = None
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                logger.warning(
                    f"RayExecutor initialization cleanup failed: {cleanup_error}"
                )
                attempted_kill_retry = False
                if not isinstance(cleanup_error, Exception):
                    interrupt_error = cleanup_error
                elif (getattr(self, "_workers_kill_pending", False) or getattr(
                        self, "_ray_resources_cleanup_pending", False)):
                    attempted_kill_retry = True
                    try:
                        self.shutdown()
                    except BaseException as retry_error:
                        logger.warning(
                            f"RayExecutor initialization cleanup retry failed: "
                            f"{retry_error}")
                        if not isinstance(retry_error, Exception):
                            interrupt_error = retry_error
                if (getattr(self, "workers", None)
                        and not attempted_kill_retry):
                    try:
                        self._kill_workers()
                        with self._get_shutdown_lock():
                            self._workers_kill_pending = False
                    except BaseException as kill_error:
                        with self._get_shutdown_lock():
                            self._workers_kill_pending = bool(
                                getattr(self, "workers", None))
                        logger.warning(
                            f"RayExecutor failed-init worker kill failed: "
                            f"{kill_error}")
                        if (not isinstance(kill_error, Exception)
                                and interrupt_error is None):
                            interrupt_error = kill_error
                if (getattr(self, "_ray_resources_cleanup_pending", False)
                        or getattr(self, "placement_group", None) is not None
                        or getattr(self, "has_start_local_cluser", False)):
                    try:
                        self._cleanup_ray_resources()
                        with self._get_shutdown_lock():
                            self._ray_resources_cleanup_pending = False
                    except BaseException as resource_error:
                        with self._get_shutdown_lock():
                            self._ray_resources_cleanup_pending = True
                        logger.warning(
                            f"RayExecutor failed-init resource cleanup "
                            f"failed: {resource_error}")
                        if (not isinstance(resource_error, Exception)
                                and interrupt_error is None):
                            interrupt_error = resource_error
                shutdown_event = getattr(self, "_shutdown_event", None)
                if (hasattr(self, 'rpc_client') and self.rpc_client is not None
                        and
                    (getattr(self, "_rpc_client_close_pending", False)
                     or not getattr(self.rpc_client, "_closed", False))):
                    try:
                        self._close_rpc_client()
                    except BaseException as client_error:
                        with self._get_shutdown_lock():
                            self._rpc_client_close_pending = True
                        logger.warning(f"RayExecutor failed-init client close "
                                       f"failed: {client_error}")
                        if (not isinstance(client_error, Exception)
                                and interrupt_error is None):
                            interrupt_error = client_error
                if shutdown_event is not None and not shutdown_event.is_set():
                    with self._get_shutdown_lock():
                        shutdown_event.set()
                if hasattr(self, "_unregister_atexit_if_clean"):
                    self._unregister_atexit_if_clean()
            if (hasattr(self, "shutdown_complete")
                    and not self.shutdown_complete):
                atexit.unregister(self.shutdown)
                atexit.register(self.shutdown)
            logger.error(f"Failed to initialize RayExecutor: {e}")
            if interrupt_error is not None:
                raise interrupt_error
            raise e

    def create_workers(self, worker_cls, worker_kwargs):
        llm_args = worker_kwargs.get("llm_args")
        placement_config = getattr(llm_args, 'ray_placement_config',
                                   None) if llm_args else None
        ray_worker_nsight_options = getattr(
            llm_args, 'ray_worker_nsight_options', None) if llm_args else None

        # When set to be a fraction, it allows Ray to schedule
        # multiple actors on a single GPU for colocate use cases.
        num_gpus = float(os.getenv("TRTLLM_RAY_PER_WORKER_GPUS", "1.0"))
        if placement_config and placement_config.per_worker_gpu_share is not None:
            num_gpus = placement_config.per_worker_gpu_share

        logger.debug(f"{num_gpus=} for each worker.")

        runtime_env = ray.runtime_env.RuntimeEnv()
        # Exclude node-local env vars. e.g., The raylet that spawns each worker sets
        # RAY_RAYLET_PID to its own PID at exec time.
        _NODE_LOCAL_VARS = {
            "RAY_RAYLET_PID",
            "RAY_NODE_IP_ADDRESS",
        }

        env_vars = {
            k: v
            for k, v in os.environ.items() if k not in _NODE_LOCAL_VARS
        }
        # Drop driver-managed local cache paths so each Ray worker claims its
        # own local slot on its own node while preserving explicit overrides.
        from tensorrt_llm._local_cache import strip_managed_env
        strip_managed_env(env_vars)
        env_vars.update({
            "TLLM_DISABLE_MPI": "1",
            "MASTER_ADDR": self.master_address,  # head-IP for NCCL/Gloo
        })
        runtime_env["env_vars"] = env_vars
        if ray_worker_nsight_options:
            runtime_env["nsight"] = ray_worker_nsight_options

        placement_groups, self.bundle_indices = self._get_placement_group(
            tp_size=self.tp_size, worker_kwargs=worker_kwargs)

        if isinstance(placement_groups, list):
            self.placement_group = None
        else:
            self.placement_group = placement_groups

        self.workers = []
        worker_actor: "ActorClass" = RayWorkerWrapper
        for rank in range(self.world_size):
            pg = placement_groups[rank] if isinstance(
                placement_groups, list) else placement_groups
            worker = worker_actor.options(
                num_gpus=num_gpus,
                runtime_env=runtime_env,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=self.bundle_indices[rank],
                )).remote(worker_cls, worker_kwargs, self.world_size, rank)
            self.workers.append(worker)

    def init_workers_sync(self):
        self.create_workers(RayGPUWorker, self.worker_kwargs)
        try:
            ray.get(self._get_worker_ready_futures())
        except ray.exceptions.ActorDiedError as e:
            raise RuntimeError("RayGPUWorker died during initialization") from e
        port = self.call_all_ray_workers("setup_tcp_store",
                                         leader_only=True,
                                         async_call=False)[0]
        self.call_all_ray_workers("setup_distributed_env_and_worker",
                                  leader_only=False,
                                  async_call=False,
                                  port=port)

    async def init_workers_async(self):
        self.create_workers(RayGPUWorker, self.worker_kwargs)
        try:
            await asyncio.gather(*self._get_worker_ready_futures())
        except ray.exceptions.ActorDiedError as e:
            raise RuntimeError("RayGPUWorker died during initialization") from e
        port = (await asyncio.gather(*self.call_all_ray_workers(
            "setup_tcp_store", leader_only=True, async_call=True)))[0]
        await asyncio.gather(
            *self.call_all_ray_workers("setup_distributed_env_and_worker",
                                       leader_only=False,
                                       async_call=True,
                                       port=port))

    @unwrap_ray_errors()
    def call_all_ray_workers(self, func: str, leader_only: bool,
                             async_call: bool, *args, **kwargs):
        workers = (self.workers[0], ) if leader_only else self.workers
        if async_call:
            return [
                getattr(worker, func).remote(*args, **kwargs)
                for worker in workers
            ]
        else:
            return ray.get([
                getattr(worker, func).remote(*args, **kwargs)
                for worker in workers
            ])

    def _collective_rpc_refs(self,
                             method: str,
                             args: tuple = (),
                             kwargs: Optional[dict] = None,
                             unique_reply_rank: Optional[int] = None,
                             target_ranks: int | list[int] | None = None,
                             *,
                             report_group_state: bool = False) -> list[Any]:
        if target_ranks is None:
            target_ranks = unique_reply_rank
        workers = (self.workers if target_ranks is None else
                   [self.workers[rank] for rank in target_ranks] if isinstance(
                       target_ranks, list) else [self.workers[target_ranks]])
        kwargs = kwargs or {}

        if method == "get_memory_status":
            with self._memory_control_lock:
                state = ("failed" if self._memory_control_failed else
                         self._memory_operation_active
                         if report_group_state else None)
                parked_tags = sorted(self._memory_parked_tags)
            if state:
                # Report the group gate without queueing behind a blocking actor
                # operation. Recovery checks must still query the actual worker.
                status: dict[str, object] = {
                    "state": state,
                    "parked_tags": parked_tags,
                }
                if state == "failed":
                    status.update(parked_tags=[], failure_reason="sleep_wakeup")
                return [ray.put(status) for _ in workers]

        refs = []
        for w in workers:
            try:
                refs.append(getattr(w, method).remote(*args, **kwargs))
            except AttributeError:
                # Here worker is the RayWorkerWrapper.
                # For extended worker methods, we need to use call_worker_method since
                # Ray actor doesn't work with __getattr__ delegation.
                refs.append(w.call_worker_method.remote(method, *args,
                                                        **kwargs))
        return refs

    @unwrap_ray_errors()
    def sleep(self, sleep_tags: list[str]) -> None:
        """Validate every worker and wait for the whole group to sleep.

        Args:
            sleep_tags: Normalized runtime tags to release on all workers.

        Raises:
            ValueError: Pre-dispatch configuration validation fails.
            RuntimeError: Another transition is active or execution fails.
                Uncertain multi-worker execution requires group restart.
        """
        self._run_memory_operation("sleep", (sleep_tags, ))

    async def sleep_async(self, sleep_tags: list[str]) -> None:
        """Await group-wide validation and sleep without blocking the event loop.

        Args:
            sleep_tags: Normalized runtime tags to release on all workers.

        Raises:
            ValueError: Pre-dispatch configuration validation fails.
            RuntimeError: Admission rejects the operation or execution fails.
            asyncio.CancelledError: Caller cancelled; after dispatch this stops the group.
        """
        with unwrap_ray_errors():
            await self._run_memory_operation_async("sleep", (sleep_tags, ))

    @contextmanager
    def _memory_control(self,
                        *,
                        require_running: bool = False) -> Iterator[None]:
        """Serialize dispatch without holding the lock across remote completion.

        Args:
            require_running: Reject submission while any tag remains parked.

        Yields:
            Control while no other caller can submit or change memory state.

        Raises:
            RuntimeError: A transition is active or the worker group failed.
        """
        self._memory_control_lock.acquire()
        try:
            if self._memory_operation_active:
                raise RuntimeError(
                    "Ray sleep/wakeup is in progress: admission transition "
                    f"'{self._memory_operation_active}'.")
            if self._memory_control_failed:
                raise RuntimeError(
                    "Ray sleep/wakeup failed; restart the entire worker group.")
            if require_running and self._memory_parked_tags:
                raise RuntimeError(
                    "Cannot enqueue requests while runtime memory is parked.")
            yield
        finally:
            self._memory_control_lock.release()

    @contextmanager
    def _memory_operation(self, method: str) -> Iterator[None]:
        """Close dispatch for a memory operation without holding a thread lock.

        Args:
            method: Sleep or wakeup worker method.

        Yields:
            Exclusive permission to run the whole-group memory operation.

        Raises:
            RuntimeError: Another operation is active or the group failed.
        """
        with self._memory_control():
            if not self.workers:
                raise RuntimeError(
                    "Workers must be initialized before sleep/wakeup.")
            self._memory_operation_active = "parking" if method == "sleep" else "waking"
        try:
            yield
        finally:
            with self._memory_control_lock:
                self._memory_operation_active = None

    def _fail_memory_group(self) -> None:
        """Latch failed admission and stop actors after an uncertain operation.

        Actor termination is asynchronous. Keep the latch set even when a kill
        request fails; only a new executor can admit requests again.
        """
        with self._memory_control_lock:
            if self._memory_control_failed:
                return
            self._memory_control_failed = True
            error = RuntimeError(
                "Ray sleep/wakeup failed; restart the entire worker group.")
            self._set_fatal_error(error)
            pending = list(self._results.values())
            workers = list(self.workers or [])
        try:
            for result in pending:
                try:
                    result.queue.put(EngineDeadError(error))
                except Exception as notification_error:
                    # A closed client loop must not prevent other notifications
                    # or termination of actors with uncertain memory state.
                    logger.error(
                        f"Could not notify a pending result: {notification_error}"
                    )
        finally:
            for worker in workers:
                try:
                    ray.kill(worker, no_restart=True)
                except (ray.exceptions.RayError, RuntimeError) as kill_error:
                    logger.error(
                        f"Could not stop a failed sleep/wakeup worker: {kill_error}"
                    )

    def _wait_for_pending_calls(self) -> None:
        """Wait for earlier actor calls without charging the validation deadline."""
        try:
            ray.get([
                worker.wait_for_pending_calls.remote()
                for worker in self.workers
            ])
        except ray.exceptions.RayActorError:
            self._fail_memory_group()
            raise

    async def _wait_for_pending_calls_async(self) -> None:
        """Keep admission closed while earlier actor calls complete."""
        try:
            await asyncio.gather(*[
                worker.wait_for_pending_calls.remote()
                for worker in self.workers
            ])
        except ray.exceptions.RayActorError:
            self._fail_memory_group()
            raise

    def _run_memory_operation(self, method: str, args: tuple) -> list[Any]:
        """Run a group operation without a drain or reconstruction deadline.

        Args:
            method: Sleep or wakeup worker method.
            args: Arguments forwarded to every worker.

        Returns:
            Results after every worker completes.

        Raises:
            Exception: Validation or execution failed. Uncertain execution
                failure permanently closes admission and stops the actors.
        """
        with self._memory_operation(method):
            self._wait_for_pending_calls()
            try:
                ray.get(self._collective_rpc_refs(f"validate_{method}", args),
                        timeout=_MEMORY_OPERATION_TIMEOUT_S)
            except (ray.exceptions.RayActorError,
                    ray.exceptions.GetTimeoutError):
                self._fail_memory_group()
                raise
            try:
                # Drain and reconstruction duration depend on workload and tier size.
                results = ray.get(self._collective_rpc_refs(method, args),
                                  timeout=None)
                with self._memory_control_lock:
                    if method == "sleep":
                        self._memory_parked_tags.update(args[0])
                    else:
                        self._memory_parked_tags.difference_update(args[0])
                return results
            except (ray.exceptions.RayActorError,
                    ray.exceptions.GetTimeoutError, KeyboardInterrupt,
                    SystemExit):
                self._fail_memory_group()
                raise
            except Exception as operation_error:
                recovered = False
                try:
                    if len(self.workers) == 1:
                        statuses = ray.get(self._collective_rpc_refs(
                            "get_memory_status", ()),
                                           timeout=_MEMORY_OPERATION_TIMEOUT_S)
                        recovered = self._accept_single_worker_recovery(
                            statuses)
                except Exception as error:
                    logger.error(f"Could not verify worker recovery: {error}")
                finally:
                    if not recovered:
                        self._fail_memory_group()
                if not recovered:
                    raise EngineDeadError(operation_error) from operation_error
                raise

    def _accept_single_worker_recovery(
            self, statuses: list[dict[str, object]]) -> bool:
        """Synchronize driver admission with a confirmed recoverable worker.

        Args:
            statuses: Memory status replies after a single-worker operation fails.

        Returns:
            Whether the worker reports a consistent running or parked state.
        """
        if len(statuses) != 1:
            return False
        state = statuses[0].get("state")
        tags = statuses[0].get("parked_tags")
        if (state not in ("running", "parked") or not isinstance(tags, list)
                or not all(isinstance(tag, str) for tag in tags)
                or bool(tags) != (state == "parked")):
            return False
        with self._memory_control_lock:
            self._memory_parked_tags = set(tags)
        return True

    async def _run_memory_operation_async(self, method: str,
                                          args: tuple) -> list[Any]:
        """Await the group operation without blocking the caller's event loop.

        Args:
            method: Sleep or wakeup worker method.
            args: Arguments forwarded to every worker.

        Returns:
            Results after every worker completes.

        Raises:
            Exception: Validation or execution failed; uncertain
                execution requires a new worker group.
            asyncio.CancelledError: Cancellation closes the group after dispatch.
        """
        with self._memory_operation(method):
            await self._wait_for_pending_calls_async()
            try:
                await asyncio.wait_for(asyncio.gather(
                    *self._collective_rpc_refs(f"validate_{method}", args)),
                                       timeout=_MEMORY_OPERATION_TIMEOUT_S)
            except (ray.exceptions.RayActorError, asyncio.TimeoutError,
                    TimeoutError):
                self._fail_memory_group()
                raise
            try:
                results = await asyncio.gather(
                    *self._collective_rpc_refs(method, args))
                with self._memory_control_lock:
                    if method == "sleep":
                        self._memory_parked_tags.update(args[0])
                    else:
                        self._memory_parked_tags.difference_update(args[0])
                return results
            except (asyncio.CancelledError, ray.exceptions.RayActorError,
                    asyncio.TimeoutError, TimeoutError):
                self._fail_memory_group()
                raise
            except Exception as operation_error:
                recovered = False
                try:
                    if len(self.workers) == 1:
                        statuses = await asyncio.wait_for(
                            asyncio.gather(*self._collective_rpc_refs(
                                "get_memory_status", ())),
                            timeout=_MEMORY_OPERATION_TIMEOUT_S)
                        recovered = self._accept_single_worker_recovery(
                            statuses)
                except Exception as error:
                    logger.error(f"Could not verify worker recovery: {error}")
                finally:
                    if not recovered:
                        self._fail_memory_group()
                if not recovered:
                    raise EngineDeadError(operation_error) from operation_error
                raise
            except BaseException:
                self._fail_memory_group()
                raise

    @staticmethod
    def _check_sleep_rpc(method: str) -> None:
        if method.startswith("_"):
            raise ValueError(
                "Private worker methods cannot be called through collective_rpc."
            )
        if method == "sleep":
            raise ValueError(
                "Sleep requires group-wide coordination. Use LLM.release() "
                "or AsyncLLM.release() instead of collective_rpc('sleep').")

    @unwrap_ray_errors()
    def collective_rpc(
            self,
            method: str,
            args: tuple = (),
            kwargs: Optional[dict] = None,
            non_block: bool = False,
            unique_reply_rank: Optional[int] = None,
            target_ranks: int | list[int] | None = None) -> list[Any]:
        self._check_sleep_rpc(method)
        if method == "wakeup":
            if non_block or unique_reply_rank is not None or target_ranks is not None or kwargs:
                raise ValueError(
                    "Wakeup requires all workers and completion; use LLM.resume()."
                )
            return self._run_memory_operation(method, args)
        if method == "get_memory_status":
            refs = self._collective_rpc_refs(method,
                                             args,
                                             kwargs,
                                             unique_reply_rank,
                                             target_ranks,
                                             report_group_state=True)
            return refs if non_block else ray.get(refs)
        with self._memory_control(
                require_running=method in ("submit", "enqueue_request")):
            if method == "call_worker_method":
                nested_method = args[0] if args else (kwargs or {}).get(
                    "method_name", "")
                if nested_method.startswith("_"):
                    self._check_sleep_rpc(nested_method)
            if method == "call_worker_method" and (
                (args and args[0] in ("sleep", "wakeup", "submit",
                                      "enqueue_request", "call_worker_method"))
                    or (kwargs or {}).get("method_name")
                    in ("sleep", "wakeup", "submit", "enqueue_request",
                        "call_worker_method")):
                raise ValueError(
                    "Use LLM.release() or LLM.resume() for memory controls.")
            refs = self._collective_rpc_refs(method, args, kwargs,
                                             unique_reply_rank, target_ranks)
        return refs if non_block else ray.get(refs)

    @unwrap_ray_errors()
    async def collective_rpc_async(
            self,
            method: str,
            args: tuple = (),
            kwargs: Optional[dict] = None,
            unique_reply_rank: Optional[int] = None,
            target_ranks: int | list[int] | None = None) -> list[Any]:
        self._check_sleep_rpc(method)
        if method == "wakeup":
            if unique_reply_rank is not None or target_ranks is not None or kwargs:
                raise ValueError(
                    "Wakeup requires all workers; use AsyncLLM.resume().")
            with unwrap_ray_errors():
                return await self._run_memory_operation_async(method, args)
        if method == "get_memory_status":
            return await asyncio.gather(
                *self._collective_rpc_refs(method,
                                           args,
                                           kwargs,
                                           unique_reply_rank,
                                           target_ranks,
                                           report_group_state=True))
        with self._memory_control(
                require_running=method in ("submit", "enqueue_request")):
            if method == "call_worker_method":
                nested_method = args[0] if args else (kwargs or {}).get(
                    "method_name", "")
                if nested_method.startswith("_"):
                    self._check_sleep_rpc(nested_method)
            if method == "call_worker_method" and (
                (args and args[0] in ("sleep", "wakeup", "submit",
                                      "enqueue_request", "call_worker_method"))
                    or (kwargs or {}).get("method_name")
                    in ("sleep", "wakeup", "submit", "enqueue_request",
                        "call_worker_method")):
                raise ValueError(
                    "Use AsyncLLM.release() or AsyncLLM.resume() for memory controls."
                )
            refs = self._collective_rpc_refs(method, args, kwargs,
                                             unique_reply_rank, target_ranks)
        return await asyncio.gather(*refs)

    def start_profile(self,
                      output_dir: Optional[str] = None,
                      num_steps: Optional[int] = None,
                      start_step: int = 0,
                      activities: Optional[List[str]] = None,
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

    def get_startup_metrics(self) -> dict:
        """Get startup metrics from rank 0."""
        metrics = self.collective_rpc("get_startup_metrics", target_ranks=0)
        return metrics[0] if metrics and isinstance(metrics[0], dict) else {}

    def get_engine_config(self) -> dict:
        """Get resolved engine config metadata from rank 0."""
        with self._memory_control(require_running=False):
            refs = self._collective_rpc_refs("get_engine_config",
                                             target_ranks=0)
        try:
            config = ray.get(refs, timeout=ENGINE_CONFIG_RPC_TIMEOUT_S)
        except ray.exceptions.GetTimeoutError:
            logger.debug("Timed out fetching engine config from rank 0")
            return {}
        return config[0] if config and isinstance(config[0], dict) else {}

    def submit(self, request: "GenerationRequest") -> "GenerationResult":
        """
        Low-level API to the executor. Return a "future" GenerationResult
        which can be waited. Forwards the request to the workers through RPC.
        """
        if request.prompt_adapter_request is not None:
            raise RequestRejectedError(
                "Prompt adapters are not supported by the PyTorch executor.")
        if request.id is None:
            request.set_id(self._get_next_client_id())
        logprob_params = self._get_logprob_params(request)

        with nvtx_range_debug("rpc_submit"):
            with self._memory_control(require_running=True):
                result = GenerationResult(
                    request,
                    background_error_handler=self._handle_background_error,
                    executor=self,
                    disaggregated_params=request.disaggregated_params,
                    logprob_params=logprob_params)
                # Publish the result before the RPC can return a rejection or
                # the memory controller can terminate the worker group.
                with self._get_admission_lock():
                    shutdown_event = getattr(self, "_shutdown_event", None)
                    if not getattr(self, "_accepting_requests", True) or (
                            shutdown_event is not None
                            and shutdown_event.is_set() is True):
                        raise RuntimeError("Executor is shutting down")
                    self._results[request.id] = result
                try:
                    self.rpc_client.submit(request).remote(need_response=False)
                except Exception:
                    with self._get_admission_lock():
                        self._results.pop(request.id, None)
                    raise

        return result

    def start(self):
        pass

    def setup_engine_remote(self):
        return self.collective_rpc("setup_engine", non_block=False)

    async def setup_engine_remote_async(self):
        """Async version of setup_engine_remote for use after async worker initialization."""
        if not self.workers or len(self.workers) == 0:
            raise RuntimeError(
                "Workers must be initialized before calling setup_engine_remote_async"
            )

        # Setup engine on all workers
        result = await self.collective_rpc_async("setup_engine")
        logger.info("setup_engine_remote_async finished")

        # Now that engine is set up, start the mainloop for fetching responses
        if hasattr(self, '_mainloop_started') and not self._mainloop_started:
            logger.info("Starting mainloop after engine setup")
            self.setup_mainloop(tasks=[self._fetch_responses_loop_async],
                                thread_name="ray_executor_main_loop")
            self._mainloop_started = True

        return result

    def report_device_ids(self) -> list[str]:
        gpu_ids = self.call_all_ray_workers("report_device_id",
                                            leader_only=False,
                                            async_call=False)
        return sorted(gpu_ids)

    def abort_request(self, request_id: int) -> None:
        self.call_all_ray_workers("abort_request",
                                  leader_only=True,
                                  async_call=False,
                                  request_id=request_id)

    def abort_all_requests(self) -> None:
        """Abort all active generation requests."""
        for result in list(self._results.values()):
            result.abort()

    def _cleanup_ray_resources(self) -> None:
        if hasattr(self,
                   "placement_group") and self.placement_group is not None:
            # Only remove placement group if Ray is still initialized
            # to avoid triggering auto_init_ray() during program exit
            if ray.is_initialized():
                ray.util.remove_placement_group(self.placement_group)
            self.placement_group = None
        self.bundle_indices = None

        # ray.kill() and remove_placement_group() above are asynchronous.
        # Block until Ray has reclaimed the workers' resources so their GPU
        # cleanup has completed before shutdown() returns.
        self._wait_for_cluster_resource_release(timeout=30.0)

        if self.has_start_local_cluser and ray.is_initialized():
            logger.debug("Shutting down Ray cluster")
            ray.shutdown()
        self.has_start_local_cluser = False

    def _kill_workers(self) -> None:
        workers = getattr(self, "workers", None)
        if not workers:
            self.workers = None
            return
        remaining = list(workers)
        failed = []
        kill_error: Optional[BaseException] = None
        ray_actor_error = getattr(getattr(ray, "exceptions", None),
                                  "RayActorError", ())
        try:
            while remaining:
                worker = remaining[0]
                try:
                    ray.kill(worker, no_restart=True)
                except ray_actor_error as e:
                    logger.warning(f"Error killing worker: {e}")
                except Exception as e:
                    logger.warning(f"Error killing worker: {e}")
                    failed.append(worker)
                    kill_error = self._prefer_shutdown_error(kill_error, e)
                remaining.pop(0)
        finally:
            unhandled = failed + remaining
            self.workers = unhandled if unhandled else None
        if kill_error is not None:
            raise kill_error

    @property
    def shutdown_complete(self) -> bool:
        """Whether ``shutdown()`` has completed all pending teardown work."""
        with self._get_shutdown_lock():
            shutdown_event = getattr(self, "_shutdown_event", None)
            return ((shutdown_event is None or shutdown_event.is_set())
                    and getattr(self, "_shutdown_inflight", 0) == 0
                    and not getattr(self, "_workers_kill_pending", False)
                    and not getattr(self, "_main_loop_join_pending", False) and
                    not getattr(self, "_ray_resources_cleanup_pending", False)
                    and not getattr(self, "_rpc_client_close_pending", False))

    def _unregister_atexit_if_clean(self) -> None:
        with self._get_shutdown_lock():
            shutdown_event = getattr(self, "_shutdown_event", None)
            if ((shutdown_event is not None and not shutdown_event.is_set())
                    or getattr(self, "_shutdown_inflight", 0) > 0
                    or getattr(self, "_workers_kill_pending", False)
                    or getattr(self, "_main_loop_join_pending", False)
                    or getattr(self, "_ray_resources_cleanup_pending", False)
                    or getattr(self, "_rpc_client_close_pending", False)):
                return
        atexit.unregister(self.shutdown)

    def shutdown(self):
        self._close_request_admission()
        tracked_inflight = False
        if hasattr(self, '_shutdown_event'):
            with self._get_shutdown_lock():
                if self._shutdown_event.is_set():
                    retry_workers_kill = getattr(self, "_workers_kill_pending",
                                                 False)
                    if retry_workers_kill:
                        self._workers_kill_pending = False
                    retry_main_loop = getattr(self, "_main_loop_join_pending",
                                              False)
                    if retry_main_loop:
                        self._main_loop_join_pending = False
                    retry_ray = getattr(self, "_ray_resources_cleanup_pending",
                                        False)
                    if retry_ray:
                        self._ray_resources_cleanup_pending = False
                    retry_client = self._rpc_client_close_pending
                    if retry_client:
                        self._rpc_client_close_pending = False
                    if (retry_workers_kill or retry_main_loop or retry_ray
                            or retry_client):
                        self._shutdown_inflight = (
                            getattr(self, "_shutdown_inflight", 0) + 1)
                else:
                    self._shutdown_event.set()
                    self._shutdown_inflight = (
                        getattr(self, "_shutdown_inflight", 0) + 1)
                    tracked_inflight = True
                    retry_workers_kill = None
                    retry_main_loop = None
                    retry_ray = None
                    retry_client = None
            if retry_client is not None:
                retry_err: Optional[BaseException] = None
                if (retry_workers_kill or retry_main_loop or retry_ray
                        or retry_client):
                    workers_kill_not_done = bool(retry_workers_kill)
                    ray_not_done = bool(retry_ray)
                    client_not_done = bool(retry_client)
                    main_loop_not_attempted = bool(retry_main_loop)
                    try:
                        if retry_workers_kill:
                            try:
                                self._kill_workers()
                            except BaseException as exc:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, exc)
                            else:
                                workers_kill_not_done = False
                        if retry_ray and not workers_kill_not_done:
                            try:
                                self._cleanup_ray_resources()
                            except BaseException as exc:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, exc)
                            else:
                                ray_not_done = False
                        if retry_client:
                            try:
                                self._close_rpc_client()
                            except BaseException as exc:
                                retry_err = self._prefer_shutdown_error(
                                    retry_err, exc)
                            else:
                                client_not_done = False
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
                            if workers_kill_not_done:
                                self._workers_kill_pending = True
                            if ray_not_done:
                                self._ray_resources_cleanup_pending = True
                            if client_not_done:
                                self._rpc_client_close_pending = True
                            if main_loop_not_attempted:
                                self._main_loop_join_pending = True
                            self._shutdown_inflight = max(
                                0,
                                getattr(self, "_shutdown_inflight", 1) - 1)
                self._unregister_atexit_if_clean()
                if retry_err is not None:
                    raise retry_err
                return

        try:
            logger_debug(f"Shutting down RayExecutor", color="yellow")

            cleanup_error: Optional[BaseException] = None
            try:
                self._stop_main_loop()
            except BaseException as exc:
                if getattr(self, "main_loop_thread", None) is not None:
                    with self._get_shutdown_lock():
                        self._main_loop_join_pending = True
                cleanup_error = exc

            # Then, shutdown the workers
            workers_kill_pending = False
            if hasattr(self, 'workers') and self.workers is not None:
                if uses_collective_shutdown(
                        getattr(self, "worker_kwargs", {}).get("llm_args")):
                    try:
                        self._shutdown_workers_collectively()
                    except BaseException as exc:
                        with self._get_shutdown_lock():
                            self._shutdown_event.clear()
                        raise self._prefer_shutdown_error(cleanup_error, exc)
                else:
                    try:
                        shutdown_refs = [
                            worker.shutdown.remote() for worker in self.workers
                        ]
                        # Add timeout to prevent indefinite hanging
                        ray.get(shutdown_refs, timeout=30.0)
                    except ray.exceptions.GetTimeoutError:
                        logger.warning(
                            "Timeout waiting for workers to shutdown after 30 seconds"
                        )
                    except Exception as e:
                        logger.warning(f"Error shutting down: {e}")
                    except BaseException as exc:
                        cleanup_error = self._prefer_shutdown_error(
                            cleanup_error, exc)

                # The engines are already stopped by the shutdown RPC above, so
                # kill the actor processes explicitly instead of relying on
                # handle garbage collection. ray.kill() only *initiates* an
                # asynchronous kill; _wait_for_cluster_resource_release() below
                # blocks until Ray has reclaimed the workers' resources.
                try:
                    self._kill_workers()
                except BaseException as exc:
                    workers_kill_pending = bool(self.workers)
                    if workers_kill_pending:
                        with self._get_shutdown_lock():
                            self._workers_kill_pending = True
                            self._ray_resources_cleanup_pending = True
                    cleanup_error = self._prefer_shutdown_error(
                        cleanup_error, exc)

            if not workers_kill_pending:
                try:
                    self._cleanup_ray_resources()
                except BaseException as exc:
                    with self._get_shutdown_lock():
                        self._ray_resources_cleanup_pending = True
                    cleanup_error = self._prefer_shutdown_error(
                        cleanup_error, exc)

            if hasattr(self, 'rpc_client') and self.rpc_client is not None:
                try:
                    self._close_rpc_client()
                except BaseException as exc:
                    with self._get_shutdown_lock():
                        self._rpc_client_close_pending = True
                    cleanup_error = self._prefer_shutdown_error(
                        cleanup_error, exc)

            if cleanup_error is not None:
                raise cleanup_error
        finally:
            if tracked_inflight:
                with self._get_shutdown_lock():
                    self._shutdown_inflight = max(
                        0,
                        getattr(self, "_shutdown_inflight", 1) - 1)
            self._unregister_atexit_if_clean()

    def _shutdown_workers_collectively(self):
        """Shut down workers that must release EP resources collectively.

        Raises if a live worker failed, keeping the actors and placement group
        for an explicit retry. A dead actor can never join the collective
        release, so it falls through to forced teardown instead.
        """
        shutdown_refs = getattr(self, "_pending_shutdown_refs", None)
        if shutdown_refs is None or len(shutdown_refs) != len(self.workers):
            shutdown_refs = [None] * len(self.workers)
            self._pending_shutdown_refs = shutdown_refs

        for rank, worker in enumerate(self.workers):
            if shutdown_refs[rank] is None:
                shutdown_refs[rank] = worker.shutdown.remote()

        # Converge every rank before deciding whether actor teardown is safe.
        # Keep timed-out refs for the next explicit shutdown() call: issuing a
        # second collective shutdown while the first is still running can
        # deadlock the rank set.
        shutdown_errors = []
        timed_out = False
        actor_died = False
        deadline = time.monotonic() + 30.0
        for rank, shutdown_ref in enumerate(shutdown_refs):
            try:
                ray.get(shutdown_ref,
                        timeout=max(0.0, deadline - time.monotonic()))
            except ray.exceptions.GetTimeoutError as error:
                timed_out = True
                shutdown_errors.append((rank, error))
            except ray.exceptions.RayActorError as error:
                actor_died = True
                shutdown_errors.append((rank, error))
            except Exception as error:
                shutdown_errors.append((rank, error))

        if not timed_out or actor_died:
            self._pending_shutdown_refs = None
        for rank, error in shutdown_errors:
            logger.warning(f"Ray worker {rank} shutdown failed: {error}")
        if shutdown_errors and not actor_died:
            # Preserve the actors and placement group. RayGPUWorker resets its
            # own shutdown guard on failure, so a later explicit call can retry
            # after all pending refs have converged.
            raise shutdown_errors[0][1]

    def _wait_for_cluster_resource_release(self, timeout: float = 30.0) -> None:
        """Block until Ray returns the workers' resources to the cluster.

        ray.kill() and remove_placement_group() only initiate an
        asynchronous teardown; Ray reclaims an actor's logical resources
        after the raylet has reaped the worker process, by which point the
        CUDA driver has already destroyed its context (GPU memory and IPC
        mappings). Waiting here therefore guarantees that a subsequent LLM
        instance will not race against the dying workers, which can
        otherwise fail spuriously (e.g. cudaErrorMapBufferObjectFailed when
        opening CUDA IPC handles). Full availability can only be expected on
        a cluster dedicated to this executor, so the wait is skipped when
        attached to an external cluster. Best-effort: logs a warning on
        timeout instead of raising, since shutdown must not fail.
        """
        if not self.has_start_local_cluser or not ray.is_initialized():
            return
        deadline = time.monotonic() + timeout
        busy = {}
        while time.monotonic() < deadline:
            try:
                cluster = ray.cluster_resources()
                available = ray.available_resources()
            except Exception as e:
                logger.debug(f"Could not query Ray resources: {e}")
                return
            busy = {
                key: cluster[key] - available.get(key, 0.0)
                for key in ("GPU", "CPU") if key in cluster and cluster[key] -
                available.get(key, 0.0) > 1e-6
            }
            if not busy:
                return
            time.sleep(0.1)
        logger.warning(
            f"Timed out after {timeout}s waiting for Ray to reclaim cluster "
            f"resources; still in use: {busy}.")

    def _get_worker_ready_futures(self):
        return [worker.__ray_ready__.remote() for worker in self.workers]

    def _get_placement_group(
            self,
            tp_size: int,
            worker_kwargs: Dict = None) -> Tuple[Any, List[int]]:
        """
        Obtain placement group(s) and bundle indices for workers.

        Priorities:
        1. `ray_placement_config` in `llm_args`.
        2. `TRTLLM_RAY_BUNDLE_INDICES` environment variable (uses current placement group).
        3. Default creation: A PACK placement group where each bundle has `tp_size` GPUs.
           - When `tp_size` <= GPUs per node, keep one TP group per node.
           - When `tp_size` > GPUs per node, allow a TP group to span nodes.
           - rank 0 is forced onto the driver node.

        Returns:
            Tuple[Union[PlacementGroup, List[PlacementGroup]], List[int]]:
            - placement_group(s): A single `PlacementGroup` (shared by all workers) or a list of `PlacementGroup` (one per worker).
            - bundle_indices: A list of bundle indices.
              If `placement_group(s)` is a single object, `bundle_indices[i]` maps worker `i` to that bundle in the group.
              If `placement_group(s)` is a list, `bundle_indices[i]` maps worker `i` to that bundle in `placement_groups[i]`.
        """
        llm_args = worker_kwargs.get("llm_args") if worker_kwargs else None

        placement_config = getattr(llm_args, 'ray_placement_config',
                                   None) if llm_args else None

        def _get_from_placement_config(placement_config):
            total_workers = sum(
                len(indices)
                for indices in placement_config.placement_bundle_indices)
            if total_workers != self.world_size:
                raise ValueError(
                    f"Total bundle indices ({total_workers}) must equal world_size ({self.world_size})"
                )

            logger.info(
                f"Creating {self.world_size} workers with external placement groups"
            )

            flat_pgs = []
            flat_indices = []
            for pg, indices in zip(placement_config.placement_groups,
                                   placement_config.placement_bundle_indices):
                for idx in indices:
                    flat_pgs.append(pg)
                    flat_indices.append(idx)

            return flat_pgs, flat_indices

        def _get_from_env(bundle_indices):
            pg = get_current_placement_group()
            if pg is not None:
                bundle_indices = list(map(int, bundle_indices.split(",")))
                assert len(bundle_indices) == self.world_size, (
                    f"Need {self.world_size} bundle indices for world_size, got {bundle_indices=}"
                )
                assert len(set(bundle_indices)) == len(bundle_indices), (
                    f"TRTLLM_RAY_BUNDLE_INDICES cannot have duplicate values, but got {bundle_indices=}."
                )
                assert max(bundle_indices) < len(pg.bundle_specs), (
                    f"{bundle_indices=} out of range for PG with {len(pg.bundle_specs)} bundles"
                )
                return pg, bundle_indices
            else:
                raise ValueError("No global placement group is found.")

        def _get_default(tp_size):
            head_tag = f"node:{self.master_address}"
            nodes = ray.nodes()
            gpus_per_node = int(nodes[0]["Resources"].get(
                "GPU", 0))  # assume symmetric across nodes

            bundle_cpu = bundle_gpu = min(tp_size, gpus_per_node)

            bundles, bundle_indices = [], []
            current = 0
            for rank in range(self.world_size):
                if current == 0:
                    bundle = {"GPU": bundle_gpu, "CPU": bundle_cpu}
                    if len(bundles) == 0:
                        bundle[
                            head_tag] = 0.01  # to force placement on head node
                    bundles.append(bundle)

                bundle_indices.append(len(bundles) - 1)
                current = (current + 1) % bundle_gpu

            strategy = "PACK"
            logger.debug(
                f"[Strategy={strategy}] Bundles: {bundles} for tp_size: {tp_size} and world_size: {self.world_size}"
            )
            pg = placement_group(bundles, strategy=strategy)

            return pg, bundle_indices

        if self.world_size % tp_size != 0:
            raise ValueError(
                f"world_size {self.world_size} must be a multiple of tp_size {tp_size}"
            )

        # path 0
        if placement_config and placement_config.placement_groups is not None:
            return _get_from_placement_config(placement_config)
        # path 1
        if bundle_indices := os.getenv("TRTLLM_RAY_BUNDLE_INDICES", None):
            return _get_from_env(bundle_indices)
        # path 2
        return _get_default(tp_size)

    # Postprocess parallelism is supported: the rank-0 RayGPUWorker spawns a
    # local PostprocWorker pool and feeds finished Output records back into
    # the RPC response stream (see RpcWorkerMixin.init_postproc_workers), so
    # the base-class property applies unchanged.
