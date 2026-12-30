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

from tensorrt_llm.executor.ray.utils import unwrap_ray_errors
from tensorrt_llm.logger import logger

from ...executor._load_balance_env import uses_collective_shutdown
from ...executor.ray.gpu_worker import RayGPUWorker, RayWorkerWrapper
from ...executor.request import GenerationRequest
from ...executor.rpc.rpc_client import StreamEnd
from ...executor.rpc.rpc_common import RPCCancelled
from ...executor.utils import EngineDeadError, PostprocWorkerConfig
from ..utils import logger_debug
from .executor import GenerationExecutor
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

        self._memory_control_lock = threading.RLock()
        self._stream_end = None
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
            self._stream_end = StreamEnd(self._discard_responses)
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

        except Exception as e:
            self.shutdown()
            logger.error(f"Failed to initialize RayExecutor: {e}")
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
        kwargs = kwargs or {}
        workers = self.workers
        status = None
        if method == "get_memory_status":
            with self._memory_control_lock:
                # A failed group can still report its latched status without
                # dispatching work to actors that have been killed.
                if report_group_state and (self.doing_shutdown
                                           or not self._memory_control_failed):
                    self._check_rpc_admission()
                workers = self.workers
                if self._memory_control_failed:
                    status = dict(state="failed",
                                  parked_tags=[],
                                  failure_reason="sleep_wakeup")
                elif report_group_state and self._memory_operation_active:
                    status = dict(state=self._memory_operation_active,
                                  parked_tags=sorted(self._memory_parked_tags))
        if target_ranks is not None:
            workers = ([workers[rank] for rank in target_ranks] if isinstance(
                target_ranks, list) else [workers[target_ranks]])
        if status is not None:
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

    def _check_rpc_admission(self) -> None:
        if self.doing_shutdown or self._fatal_error is not None:
            raise EngineDeadError(
                self._fatal_error
                or RuntimeError("Ray executor is shutting down")
            ) from self._fatal_error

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
        with self._memory_control_lock:
            if self._memory_operation_active:
                raise RuntimeError(
                    "Ray sleep/wakeup is in progress: admission transition "
                    f"'{self._memory_operation_active}'.")
            if self._memory_control_failed:
                raise RuntimeError(
                    "Ray sleep/wakeup failed; restart the entire worker group.")
            self._check_rpc_admission()
            if require_running and self._memory_parked_tags:
                raise RuntimeError(
                    "Cannot enqueue requests while runtime memory is parked.")
            yield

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
            workers = list(self.workers or [])
        try:
            # Keep received finals ahead of the failure. The pump owns pending
            # results once it has started, including while it exits.
            if getattr(self, "main_loop_thread", None) is not None:
                self.rpc_client._cancel_stream(self._stream_end, error)
            else:
                self._fail_rpc_results(error)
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
        config = self.collective_rpc("get_engine_config", target_ranks=0)
        return config[0] if config and isinstance(config[0], dict) else {}

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Keep the memory gate closed until the RPC send has finished.

        Do not release or replay input handles, even on a send error.
        Call shutdown from normal cleanup after submit returns or unwinds.
        """
        return self._submit_rpc(request,
                                self._memory_control(require_running=True),
                                preserve_id=True)

    async def _fetch_responses_loop_async(self) -> None:
        error = None
        try:
            await super()._fetch_responses_loop_async()
        except Exception as exc:
            error = exc
        finally:
            # Mark admission closed before retiring unmatched registrations.
            # Explicit shutdown remains responsible for the actors.
            with self._memory_control_lock:
                if not self.doing_shutdown:
                    self._set_fatal_error(error or ConnectionError(
                        "Ray response stream ended unexpectedly"))
                cause = self._fatal_error or error or RuntimeError(
                    "Ray executor shut down")
            self._fail_rpc_results(cause)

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

    def _abort_ray_stop(self, result) -> None:
        """Order cancellation dispatch before actor retirement, without blocking the pump."""
        route = getattr(result, "_ray_route", None)
        with self._memory_control_lock:
            if self.doing_shutdown or not getattr(self, "workers", None):
                return
            if route is not None:
                # A context final may still have an outstanding KV transfer.
                context = getattr(result.disaggregated_params, "request_type",
                                  None) == "context_only"
                if route.abort_sent or (route.backend_final and not context):
                    return
            leader = self.workers[0]
            wire_id = result.request_id if route is None else route.wire_id
            pending = leader.abort_request.remote(request_id=wire_id)
            if route is not None:
                route.abort_sent = True
        try:
            ray.get(pending, timeout=30.0)
        except ray.exceptions.RayActorError:
            # This exact actor died while the cancel was in flight.
            return

    def abort_request(self, request_id: int) -> None:
        with self._rpc_results_lock:
            route = getattr(self._results.get(request_id), "_ray_route", None)
            if route is None and self._ray_routes is not None and request_id in self._ray_routes:
                # A stale public ID can equal a different request's private ID.
                return
        self._abort_wire_request(
            route.wire_id if route is not None else request_id)

    def _abort_wire_request(self, request_id: int) -> None:
        self.call_all_ray_workers("abort_request",
                                  leader_only=True,
                                  async_call=False,
                                  request_id=request_id)

    def abort_all_requests(self) -> None:
        """Abort all active generation requests."""
        for result in list(self._results.values()):
            result.abort()

    _workers_stopped = False
    _response_closed = False
    _transport_closed = False

    def _teardown_complete(self):
        return self._workers_stopped and self._response_closed

    def _shutdown_backend(self):
        with self._memory_control_lock:
            self.doing_shutdown = True
        try:
            if not self._workers_stopped:
                self._shutdown_workers()
                self._workers_stopped = True
                if hasattr(self, "_shutdown_event"):
                    self._shutdown_event.set()
        finally:
            close_error = None if self._response_closed else self._stop_response_loop(
            )
        if close_error is not None:
            raise close_error

    def _stop_response_loop(self) -> BaseException | None:
        failure = None
        client = getattr(self, "rpc_client", None)
        thread = getattr(self, "main_loop_thread", None)
        try:
            if client is not None and not self._transport_closed:
                if thread is not None and getattr(self, "_stream_end",
                                                  None) is not None:
                    client._cancel_stream(
                        self._stream_end,
                        RPCCancelled("Ray executor shut down"))
                client.close(wait=False)
                if client._transport_closed is False:
                    raise RuntimeError(
                        "Ray RPC client deferred transport close")
                self._transport_closed = True
        except Exception as error:
            failure = error
            logger.warning(f"Failed to close Ray RPC client: {error}")
        if thread is not None and thread.ident is not None:
            thread.join(timeout=4.0)
            if thread.is_alive():
                return failure or TimeoutError(
                    "Ray response dispatch is still running")
        if getattr(self, "_results", None):
            self._fail_rpc_results(RuntimeError("Ray executor shut down"))
        self._response_closed = failure is None
        return failure

    def _shutdown_workers(self) -> None:
        logger_debug("Shutting down RayExecutor", color="yellow")
        if hasattr(self, 'workers') and self.workers is not None:
            if uses_collective_shutdown(
                    getattr(self, "worker_kwargs", {}).get("llm_args")):
                self._shutdown_workers_collectively()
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

            # The engines are already stopped by the shutdown RPC above, so
            # kill the actor processes explicitly instead of relying on
            # handle garbage collection. ray.kill() only *initiates* an
            # asynchronous kill; _wait_for_cluster_resource_release() below
            # blocks until Ray has reclaimed the workers' resources.
            for worker in self.workers:
                try:
                    ray.kill(worker, no_restart=True)
                except Exception as e:
                    logger.warning(f"Error killing worker: {e}")

        self.workers = None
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

    def _shutdown_workers_collectively(self):
        """Shut down workers that must release EP resources collectively.

        Raises if a live worker failed, keeping the actors and placement group
        for an explicit retry. A dead actor can never join the collective
        release, so it falls through to forced teardown instead.
        """
        shutdown_refs = getattr(self, "_pending_shutdown_refs", None)
        if shutdown_refs is None:
            shutdown_refs = [
                worker.shutdown.remote() for worker in self.workers
            ]
            self._pending_shutdown_refs = shutdown_refs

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
