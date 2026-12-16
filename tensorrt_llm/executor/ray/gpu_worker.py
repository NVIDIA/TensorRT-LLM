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
import gc
import importlib
import os
import traceback
from functools import wraps
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, Any, List, Optional, TypeVar

import ray
import torch

from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm._torch.virtual_memory import (MemoryReleaseAbortedError,
                                                materialize_with_tag,
                                                release_with_tag)
from tensorrt_llm.executor.ray.utils import (_configure_deep_gemm_cache,
                                             control_action_decorator)

from ... import TorchLlmArgs
from ...llmapi.engine_client.result import GenerationResult
from ...llmapi.llm_args import BaseLlmArgs, ExecutorMemoryType
from ...llmapi.tokenizer import TokenizerBase
from ...llmapi.utils import configure_cpu_affinity
from .._load_balance_env import (LAUNCH_QUEUES_ENV, configure_moe_launch_queues,
                                 uses_collective_shutdown)
from ..base_worker import BaseWorker
from ..request import GenerationRequest
from ..rpc_worker_mixin import RpcWorkerMixin
from ..utils import PostprocWorkerConfig

if TYPE_CHECKING:
    from tensorrt_llm.logger import Logger

# Bound lazily in __init__ because Ray cannot pickle the logger; declared for type checkers.
logger: "Logger"

_WorkerT = TypeVar("_WorkerT", bound=BaseWorker)

__all__ = [
    "RayGPUWorker",
    "RayWorkerWrapper",
]


def resolve_obj_by_qualname(qualname: str) -> Any:
    """Resolve an object by its fully qualified name."""
    module_name, obj_name = qualname.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


@ray.remote
class RayWorkerWrapper:

    def __init__(self, worker_cls: type["RayGPUWorker"], worker_kwargs,
                 world_size, rank):
        llm_args = worker_kwargs.get("llm_args")
        launch_queues = os.environ.get(LAUNCH_QUEUES_ENV)
        if llm_args is not None and llm_args.env_overrides:
            os.environ.update(llm_args.env_overrides)
        if llm_args is not None and llm_args.backend == "pytorch":
            queue_overrides = configure_moe_launch_queues(
                getattr(llm_args, "moe_config", None),
                llm_args.env_overrides,
                initial_setting=launch_queues)
            if queue_overrides is not llm_args.env_overrides:
                llm_args.env_overrides = queue_overrides

        self.master_address = os.environ["MASTER_ADDR"]
        self.world_size = world_size
        self.rank = rank
        # Ray can't pickle TensorRT logger
        global logger
        from tensorrt_llm.logger import logger

        # Expect to see global counts w/ RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1,
        # unless CUDA_VISIBLE_DEVICES is set.
        logger.debug(
            f"CUDA device count visible to Ray: {torch.cuda.device_count()}")

        # Physical gpu id
        self.gpu = int(ray.get_gpu_ids()[0])
        self.local_gpu = self.physical_to_local_id(self.gpu)

        _configure_deep_gemm_cache(rank, self.gpu)

        torch.cuda.set_device(self.local_gpu)

        self.worker_cls = RayWorkerWrapper._inject_worker_extension(
            worker_cls, worker_kwargs.pop("ray_worker_extension_cls", None))
        self.worker_kwargs = worker_kwargs

    def _create_tcp_store(self,
                          port: Optional[int] = None
                          ) -> torch.distributed.TCPStore:
        # port=0 means let the OS pick an available port (only valid for master)
        # For non-master, port must be specified to connect to master's port
        actual_port = port if port is not None else 0
        return torch.distributed.TCPStore(host_name=self.master_address,
                                          port=actual_port,
                                          world_size=self.world_size,
                                          is_master=(self.rank == 0),
                                          wait_for_workers=False)

    def setup_tcp_store(self):
        if self.rank != 0:
            raise RuntimeError("Only the master worker can setup TCP store")
        self.store = self._create_tcp_store()
        return self.store.port

    def setup_distributed_env_and_worker(self, port: int):
        # Imported here so that importing the Ray executor in the driver
        # does not load the torch.distributed communication modules.
        from tensorrt_llm._torch.distributed.initialization import \
            init_torch_distributed

        if self.rank != 0:
            self.store = self._create_tcp_store(port)

        init_torch_distributed(backend="cuda:nccl,cpu:gloo",
                               store=self.store,
                               world_size=self.world_size,
                               rank=self.rank)
        assert torch.distributed.get_world_size(
        ) == self.world_size, "Process group world size must match the expected world size"
        logger.info(
            f"[Rank {self.rank}] Finished PG init. Global GPU ID: {self.gpu}, local GPU ID: {self.local_gpu}"
        )

        self.worker = self.worker_cls(device_id=self.local_gpu,
                                      **self.worker_kwargs)
        self._has_setup_distributed_env_and_worker = True

    @property
    def has_setup_distributed_env_and_worker(self) -> bool:
        return getattr(self, '_has_setup_distributed_env_and_worker', False)

    def ensure_distributed_setup(func):

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if not self.has_setup_distributed_env_and_worker:
                raise RuntimeError(
                    "Have not setup distributed environment and worker yet")
            return func(self, *args, **kwargs)

        return wrapper

    @ensure_distributed_setup
    def submit(self, request: GenerationRequest) -> GenerationResult:
        return self.worker.submit(request)

    @ensure_distributed_setup
    def enqueue_request(self,
                        request: GenerationRequest,
                        result_wait_queue: Queue | None = None) -> int:
        return self.worker.enqueue_request(request, result_wait_queue)

    @ensure_distributed_setup
    def abort_request(self, request_id: int) -> None:
        self.worker.abort_request(request_id)

    @ensure_distributed_setup
    def report_device_id(self) -> str:
        local_id = self.physical_to_local_id(self.gpu)
        return get_device_uuid(local_id)

    @ensure_distributed_setup
    def call_worker_method(self, method_name: str, *args, **kwargs):
        """Generic method to call any method on the underlying worker."""
        if hasattr(self.worker, method_name):
            method = getattr(self.worker, method_name)
            if callable(method):
                return method(*args, **kwargs)
            else:
                raise AttributeError(
                    f"'{method_name}' is not a callable method of RayGPUWorker."
                )
        else:
            raise AttributeError(
                f"The RayGPUWorker has no method called '{method_name}'.")

    def wait_for_pending_calls(self) -> None:
        """Complete after earlier calls on this serial actor have returned."""

    def shutdown(self):
        if hasattr(self, 'worker'):
            self.worker.shutdown()

    def __repr__(self) -> str:
        """Customizes the actor's prefix in the Ray logs.

        This makes it easier to identify which worker is producing specific log messages.
        Refer to https://github.com/NVIDIA-NeMo/RL/blob/faad02113c3c502437ccb339cb848796334aedd9/nemo_rl/models/policy/dtensor_policy_worker_v2.py#L95
        """
        if torch.distributed.is_initialized():
            return f"{self.__class__.__qualname__}[rank={torch.distributed.get_rank()}]"
        else:
            return f"{self.__class__.__qualname__}"

    @staticmethod
    def physical_to_local_id(phys_id: int) -> int:
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible_devices:
            return phys_id
        id_mapping = list(map(int, visible_devices.split(",")))
        return id_mapping.index(phys_id)

    # Methods that a user-supplied WorkerExtension is explicitly allowed
    # to override on the worker class for ``collective_rpc`` workflows
    # (e.g. RL workflows using torch.cuda.profiler directly). Engine-level
    # profiling from ``LLM.start_profile`` / ``/start_profile`` routes through
    # ``start_engine_profile`` / ``stop_engine_profile``, which extensions
    # cannot override. When one of these names collides, the extension's method
    # is copied into the derived class dict so MRO resolves to it regardless of
    # base order.
    _EXTENSION_OVERRIDABLE_METHODS = frozenset({
        "start_profile",
        "stop_profile",
    })

    @staticmethod
    def _inject_worker_extension(
            worker_class: type[_WorkerT],
            extension_cls_name: Optional[str]) -> type[_WorkerT]:
        """Inject worker extension into the worker class if specified."""
        if not extension_cls_name:
            return worker_class

        try:
            extension_cls = resolve_obj_by_qualname(extension_cls_name)
        except (ImportError, AttributeError, ValueError) as e:
            raise RuntimeError(
                f"Failed to load worker extension '{extension_cls_name}'"
            ) from e

        # Derived-class overrides: for explicitly overridable method
        # names (see _EXTENSION_OVERRIDABLE_METHODS), copy the extension
        # method into the derived class dict so it wins over the base
        # worker's implementation regardless of MRO order.
        derived_attrs = {'__module__': worker_class.__module__}
        overridable = RayWorkerWrapper._EXTENSION_OVERRIDABLE_METHODS

        # Check for conflicts
        for attr in dir(extension_cls):
            if attr.startswith("__"):
                continue
            if attr in overridable:
                # Extension is allowed to override; copy its attribute
                # directly so MRO resolves to the extension version.
                ext_attr = extension_cls.__dict__.get(attr)
                if ext_attr is None:
                    # Inherited from a base of extension_cls; fall back
                    # to getattr which still returns the extension-side
                    # implementation.
                    ext_attr = getattr(extension_cls, attr)
                derived_attrs[attr] = ext_attr
                continue
            if hasattr(worker_class, attr):
                raise ValueError(
                    f"Worker class {worker_class.__name__} already defines '{attr}', "
                    f"which conflicts with extension {extension_cls.__name__}.")

        derived_name = f"{worker_class.__name__}With{extension_cls.__name__}"
        ExtendedWorker = type(derived_name, (worker_class, extension_cls),
                              derived_attrs)
        return ExtendedWorker


class RayGPUWorker(RpcWorkerMixin, BaseWorker):

    def __init__(
        self,
        device_id: int,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        llm_args: Optional[BaseLlmArgs] = None,
        rpc_addr: Optional[str] = None,
        hmac_key: bytes = b"",
    ) -> None:
        global logger
        from tensorrt_llm.logger import logger

        super().__init__(
            postproc_worker_config=postproc_worker_config,
            is_llm_executor=is_llm_executor,
            hf_model_dir=hf_model_dir,
            tokenizer=tokenizer,
            llm_args=llm_args,
        )

        self.device_id = device_id
        self.global_rank = torch.distributed.get_rank()
        if self.global_rank > 1:
            logger.set_rank(self.global_rank)

        if rpc_addr is None:
            raise RuntimeError(
                "RPC mode enabled but no rpc_addr provided to RayGPUWorker")
        self.init_rpc_worker(self.global_rank, rpc_addr, hmac_key)
        # Postprocess parallelism: spawn the local PostprocWorker pool on the
        # response-producing rank. Outputs re-enter _response_queue via the
        # collector thread, so the RPC stream needs no protocol change.
        if self.global_rank == 0 and self.postproc_config.enabled:
            self.init_postproc_workers()
        self.start_rpc_server()

    def setup_engine(self):
        if torch.distributed.is_initialized(
        ) and torch.distributed.get_world_size() > 1:
            torch.distributed.barrier()
        setup_error: Optional[BaseException] = None
        try:
            super().setup_engine()
        except BaseException as error:
            setup_error = error
        collective = self._engine_uses_collective_shutdown()
        if torch.distributed.is_initialized(
        ) and torch.distributed.get_world_size() > 1:
            gathered: list[Any] = [None] * torch.distributed.get_world_size()
            try:
                torch.distributed.all_gather_object(
                    gathered, (setup_error is None, collective))
            except BaseException:
                self._collective_shutdown = collective
                if setup_error is not None:
                    raise setup_error
                raise
            collective = any(flag for _, flag in gathered)
            failed_ranks = [
                idx for idx, (ok, _) in enumerate(gathered) if not ok
            ]
        else:
            failed_ranks = [] if setup_error is None else [0]
        self._collective_shutdown = collective
        if setup_error is not None:
            raise setup_error
        if failed_ranks:
            raise RuntimeError(
                f"Worker setup_engine failed on peer rank(s): {failed_ranks}")
        return collective

    def enqueue_request(self,
                        request: GenerationRequest,
                        result_wait_queue: Queue | None = None) -> int:
        return self._enqueue_request(request, result_wait_queue)

    def validate_sleep(self, sleep_tags: List[str]) -> None:
        """Validate configuration before dispatch; page-capacity checks require draining.

        Args:
            sleep_tags: Runtime memory tags selected for release.

        Raises:
            AssertionError: The worker does not use TorchLLM.
            ValueError: Sleep is disabled, a tag is invalid, or configuration is unsupported.
            RuntimeError: Admission state does not allow a new release.
            NotImplementedError: An external KV owner has no release lifecycle.
        """
        assert isinstance(self.llm_args,
                          TorchLlmArgs), "sleep() only available for TorchLLM"
        if self.llm_args.sleep_config is None:
            raise ValueError(
                "Sleep feature is not enabled, please set sleep_config in the LLM arguments."
            )
        tags = self._prepare_sleep_tags(
            [ExecutorMemoryType(tag) for tag in sleep_tags])
        if tags:
            self._validate_sleep_tags(tags)
            self._validate_sleep_config(tags)

    def validate_wakeup(self, wakeup_tags: List[str]) -> None:
        """Check wakeup inputs and state without changing admission or memory.

        Args:
            wakeup_tags: Runtime memory tags to restore.

        Raises:
            AssertionError: The worker does not use TorchLLM.
            ValueError: Sleep is disabled or a tag is invalid.
            TypeError: The argument cannot be iterated as memory tags.
            RuntimeError: The worker is not running or parked.
        """
        assert isinstance(self.llm_args,
                          TorchLlmArgs), "wakeup() only available for TorchLLM"
        if self.llm_args.sleep_config is None:
            raise ValueError(
                "Sleep feature is not enabled, please set sleep_config in the LLM arguments."
            )
        self._prepare_wakeup_tags(
            [ExecutorMemoryType(tag) for tag in wakeup_tags])

    def sleep(self, sleep_tags: List[str]) -> None:
        assert isinstance(self.llm_args,
                          TorchLlmArgs), "sleep() only available for TorchLLM"

        if self.llm_args.sleep_config is None:
            raise ValueError(
                "Sleep feature is not enabled, please set sleep_config in the LLM arguments."
            )
        tags = [ExecutorMemoryType(tag) for tag in sleep_tags]
        tags = self._prepare_sleep_tags(tags)
        if not tags:
            return
        self._validate_sleep_tags(tags)

        logger.info(f"Sleep: {tags}")
        self.engine.begin_sleep_transition(tags)
        mutation_started = False
        try:
            with self.engine.control_action():
                torch.cuda.synchronize()
                self._validate_sleep_config(tags)
                self._validate_memory_release(tags)
                mutation_started = True
                self._invalidate_v1_prefix_cache_for_sleep(tags)
                release_with_tag(*tags, resource=self.engine)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
        except Exception as error:
            distributed = self.llm_args.parallel_config.world_size > 1
            recovered = isinstance(error, MemoryReleaseAbortedError)
            # Other actors may have committed while this actor was validating.
            if distributed or (mutation_started and not recovered):
                self.engine.fail_sleep_wakeup_transition()
            self.engine.abort_sleep_transition()
            logger.error("Encountered an error in sleep:\n"
                         f"{traceback.format_exc()}")
            raise
        try:
            self.engine.complete_sleep_transition()
        except Exception:
            self.engine.fail_sleep_wakeup_transition()
            raise

    def wakeup(self, wakeup_tags: List[str]):
        assert isinstance(self.llm_args,
                          TorchLlmArgs), "wakeup() only available for TorchLLM"

        if self.llm_args.sleep_config is None:
            raise ValueError(
                "Sleep feature is not enabled, please set sleep_config in the LLM arguments."
            )
        tags = [ExecutorMemoryType(tag) for tag in wakeup_tags]
        tags = self._prepare_wakeup_tags(tags)
        if not tags:
            return

        self._wakeup(tags)

    @control_action_decorator
    def _wakeup(self, tags: list[ExecutorMemoryType]) -> None:
        """Restore parked tags after draining the control barrier."""
        logger.info(f"Wakeup: {tags}")
        self.engine.begin_wakeup_transition(tags)
        mutation_started = False
        try:
            torch.cuda.synchronize()
            mutation_started = True
            materialize_with_tag(*tags, resource=self.engine)
            torch.cuda.synchronize()
        except Exception:
            if mutation_started:
                self.engine.fail_sleep_wakeup_transition()
            self.engine.abort_wakeup_transition()
            logger.error("Encountered an error in wakeup:\n"
                         f"{traceback.format_exc()}")
            raise
        try:
            self.engine.complete_wakeup_transition()
        except Exception:
            self.engine.fail_sleep_wakeup_transition()
            raise

    def start(self):
        pass

    def shutdown(self):

        if self.doing_shutdown:
            return
        agreed = getattr(self, "_collective_shutdown", None)
        if not (bool(agreed) if agreed is not None else bool(
                uses_collective_shutdown(getattr(self, "llm_args", None))
                or getattr(getattr(self, "engine", None),
                           "_peer_offload_session", None) is not None)):
            self._shutdown_rank_local()
            return
        self.doing_shutdown = True
        shutdown_succeeded = False

        try:
            logger.debug(f'Worker {self.rank} shutting down...')

            if hasattr(self, 'shutdown_event'):
                self.shutdown_event.set()

            shutdown_error = None
            local_safe = True
            if getattr(self, '_postproc_pool', None) is not None:
                try:
                    self.shutdown_postproc_workers()
                except BaseException as error:
                    shutdown_error = error
                    local_safe = False

            if hasattr(self, 'rpc_server') and self.rpc_server is not None:
                logger.info(
                    f"[Rank {self.global_rank}] Shutting down RPC server")
                try:
                    self.rpc_server.shutdown()
                except Exception as e:
                    # Suppress errors during RPC server shutdown. These can occur
                    # if the server is already closed or during cleanup.
                    logger.debug(
                        f"[Rank {self.global_rank}] Suppressed error during RPC server shutdown: {e}"
                    )
                self.rpc_server = None

            if self.engine is not None:
                engine = self.engine
                engine_shutdown_completed = bool(
                    getattr(self, "_engine_shutdown_completed", False))
                if not engine_shutdown_completed:
                    try:
                        engine.shutdown()
                        self._engine_shutdown_completed = True
                    except BaseException as error:
                        if shutdown_error is None:
                            shutdown_error = error
                        local_safe = False
                terminal_cleanup = getattr(engine, "terminal_cleanup", None)
                if terminal_cleanup is not None:
                    try:
                        if getattr(engine, "shutdown_all_ranks", False):
                            terminal_cleanup(local_safe=local_safe)
                        elif local_safe:
                            terminal_cleanup()
                    except BaseException as error:
                        if shutdown_error is None:
                            shutdown_error = error

            if (getattr(getattr(self, "llm_args", None), "backend", None)
                    == "pytorch" and hasattr(self, "checkpoint_loader")
                    and self.checkpoint_loader is not None):
                try:
                    self.checkpoint_loader.cleanup()
                except BaseException as error:
                    if shutdown_error is None:
                        shutdown_error = error
                else:
                    self.checkpoint_loader = None

            # Check if there are any errors from the threads before shutdown.
            try:
                self._handle_background_error()
            except BaseException as error:
                if shutdown_error is None:
                    shutdown_error = error

            if shutdown_error is not None:
                raise shutdown_error
            self.engine = None
            self._engine_shutdown_completed = False
            shutdown_succeeded = True
            logger.debug(f"Worker {self.rank} shutdown done.")
        finally:
            # A failed collective shutdown can be retried only explicitly.
            self._collective_shutdown_failed = not shutdown_succeeded
            if not shutdown_succeeded:
                # Preserve the engine and allow an explicit retry to finish any
                # model-owned collective teardown that could not complete.
                self.doing_shutdown = False

    def _shutdown_rank_local(self):
        """Best-effort teardown for configurations without collective EP resources."""
        self.doing_shutdown = True

        logger.debug(f'Worker {self.rank} shutting down...')

        if hasattr(self, 'shutdown_event'):
            self.shutdown_event.set()

        if getattr(self, '_postproc_pool', None) is not None:
            self.shutdown_postproc_workers()

        if hasattr(self, 'rpc_server') and self.rpc_server is not None:
            logger.info(f"[Rank {self.global_rank}] Shutting down RPC server")
            try:
                self.rpc_server.shutdown()
            except Exception as e:
                # Suppress errors during RPC server shutdown
                # These can occur if the server is already closed or during cleanup
                logger.debug(
                    f"[Rank {self.global_rank}] Suppressed error during RPC server shutdown: {e}"
                )
            self.rpc_server = None

        if self.engine is not None:
            self.engine.shutdown()
            if getattr(self.engine, "local_cleanup", None) is not None:
                self.engine.local_cleanup()
            self.engine = None

            if (self.llm_args.backend == "pytorch"
                    and hasattr(self, "checkpoint_loader")
                    and self.checkpoint_loader is not None):
                self.checkpoint_loader.cleanup()
                self.checkpoint_loader = None

        # Check if there are any errors from the threads before shutdown.
        self._handle_background_error()

        logger.debug(f"Worker {self.rank} shutdown done.")

    def _configure_device(self):
        configure_cpu_affinity(self.device_id)

    def __enter__(self):
        return self

    def __del__(self):
        self.shutdown()
