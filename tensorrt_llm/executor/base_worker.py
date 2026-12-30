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
import dataclasses
import datetime
import enum
import gc
import json
import os
import pickle  # nosec B403
import time
import traceback
import uuid
import weakref
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, RLock
from typing import (TYPE_CHECKING, Any, Dict, List, Literal, Optional, Set,
                    Tuple, Union, cast)

import torch

from tensorrt_llm.logger import logger

from .._torch.peft.lora.manager import LoraManager
from .._torch.pyexecutor.iteration_stats import IterationStatsRecord
from .._torch.pyexecutor.llm_request import (LlmResponse,
                                             release_undelivered_response)
from .._torch.pyexecutor.request_inputs import (ExecutorRequest,
                                                PythonRequestInputs)
from .._utils import (global_mpi_rank, global_mpi_size, mpi_rank,
                      nvtx_range_debug)
from .._whisper_logits import _WhisperSuppressTokensLogitsProcessor
from ..bindings import executor as tllm
from ..bindings.BuildInfo import check_cuda_architecture_supported
from ..disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from ..inputs.prompt_embeds import (plain_cache_salt, prompt_embeds_cache_salt,
                                    value_range)
from ..llmapi.engine_client.executor import GenerationExecutor
from ..llmapi.engine_client.postproc_worker import PostprocWorker
from ..llmapi.engine_client.result import GenerationResult
from ..llmapi.llm_args import BaseLlmArgs, ExecutorMemoryType, TorchLlmArgs
from ..llmapi.tokenizer import TokenizerBase
from ..llmapi.tracer import global_tracer
from ..llmapi.utils import _SyncQueue, configure_cpu_affinity, logger_debug
from ..sampling_params import SamplingParams
from ._load_balance_env import (LAUNCH_QUEUES_ENV, configure_moe_launch_queues,
                                uses_collective_shutdown)
from .context_cancellation import (CancellationReceipt,
                                   ContextCancellationReservations)
from .ipc import IpcQueue
from .logprobs import (LogProbsResult, compute_prompt_logprobs,
                       prompt_logprobs_from_reduced, reduce_prompt_logprobs)
from .packed_postproc import (PackedPostprocBucket, PackedPostprocDelivery,
                              StreamingClients, is_wire_id, postproc_lane)
from .request import GenerationRequest, LoRARequest, PostprocParams
from .startup_checks import no_visible_gpu_error
from .utils import (ErrorResponse, PackedResponses, PostprocWorkerConfig,
                    RequestError, RequestRejectedError, ResponseWrapper,
                    bucket_responses_by_frontend,
                    context_length_exceeded_message, frontend_lane_index,
                    get_frontend_id, get_metrics_dict, is_llm_response)

if TYPE_CHECKING:
    from .._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
    from .._torch.pyexecutor.checkpoint import NativeCheckpoint
    from .._torch.pyexecutor.py_executor import PyExecutor
    from .worker import GenerationExecutorWorker

__all__ = [
    "BaseWorker",
    "_init_hf_modules",
]


def _init_hf_modules():
    """Initialize cached HuggingFace modules for models with trust_remote_code=True.

    This is safe to call multiple times (idempotent) and should be called:
    1. At module import time (for main process and spawned subprocesses)
    2. At worker_main entry (for forked processes or external MPI ranks)

    References: https://github.com/vllm-project/vllm/pull/871
    """
    try:
        from transformers.dynamic_module_utils import init_hf_modules
        init_hf_modules()
        logger.debug("HF modules initialized")
    except ImportError as e:
        logger.warning(f"ImportError initializing HF modules: {e}")
    except Exception as e:
        logger.error(f"Exception initializing HF modules: {e}")


_init_hf_modules()


def _speculative_prompt_embeds_unsupported_reason(
        llm_args: BaseLlmArgs, engine: "PyExecutor") -> Optional[str]:
    """Why this engine's speculative decoding cannot take prompt_embeds, or None.

    Only one-model MTP-Eagle whose MTP layer declares ``takes_prompt_embeds_rows``
    gives the drafter the rows; every other drafter would read placeholder ids.
    """
    from .._torch.pyexecutor.engine.runners.common import get_speculative_model
    from ..llmapi.llm_args import MTPDecodingConfig
    spec_config = llm_args.speculative_config
    mode = spec_config.spec_dec_mode
    if not (isinstance(spec_config, MTPDecodingConfig)
            and mode.is_mtp_eagle_one_model()):
        return f"decoding mode {mode.name}; only one-model MTP-Eagle is supported"
    if spec_config.use_dynamic_tree:
        return "MTP-Eagle with a dynamic tree"
    if spec_config.sa_config is not None:
        return "MTP-Eagle with the suffix automaton enhancer"
    if spec_config.use_relaxed_acceptance_for_thinking:
        return "MTP-Eagle with relaxed acceptance"
    if spec_config._use_shared_kv_cache:
        return "MTP-Eagle drafting over the target KV cache"
    if llm_args.parallel_config.pp_size > 1:
        return "pipeline parallelism"
    draft_model = getattr(get_speculative_model(engine.model_engine.model),
                          "draft_model", None)
    if getattr(draft_model, "takes_prompt_embeds_rows", False) is not True:
        return "an MTP drafter that does not read prompt-embedding rows"
    target_keys_rows = getattr(getattr(engine, "kv_cache_manager", None),
                               "keys_prompt_embeds_rows", False)
    draft_manager = getattr(engine, "draft_kv_cache_manager", None)
    if (target_keys_rows and draft_manager is not None
            and not getattr(draft_manager, "keys_prompt_embeds_rows", False)):
        # The salt drops the row digest when the target keys blocks by rows.
        return (f"a draft KV cache manager ({type(draft_manager).__name__}) "
                "that keys blocks by token ids alone")
    return None


class BaseWorker(GenerationExecutor):

    # Why speculative decoding refuses prompt_embeds; setup_engine replaces it
    # with the built engine's verdict (None when it takes them).
    _speculative_prompt_embeds_reason: Optional[
        str] = "the engine is not set up"
    _streaming_clients: Optional[StreamingClients] = None

    class WorkerExit(GeneratorExit):
        pass

    def __init__(
        self,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        llm_args: Optional[TorchLlmArgs] = None,
        defer_start_worker: bool = False,
    ) -> None:
        # Direct worker construction also bypasses BaseLLM/worker_main.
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

        postproc_config = postproc_worker_config or PostprocWorkerConfig()
        super().__init__(
            num_postprocess_workers=postproc_config.num_postprocess_workers,
            postprocess_tokenizer_dir=postproc_config.postprocess_tokenizer_dir,
            is_llm_executor=is_llm_executor,
        )
        # GenerationExecutor.__init__ rebuilds postproc_config from the two
        # fields above, dropping the rest (e.g. post_processor_hook). Workers
        # that spawn their own postproc pool (RpcWorkerMixin) need the full
        # configuration, so keep the caller-provided one.
        self.postproc_config = postproc_config

        # inputs
        self._is_llm_executor = is_llm_executor
        self._hf_model_dir = hf_model_dir
        self._tokenizer = tokenizer
        self.llm_args = llm_args
        self._defer_start_worker = defer_start_worker

        self.engine = None
        self.result_queue: Optional[IpcQueue] = None
        # Set by worker_main: its proxy holds every caller's GenerationResult (see submit).
        self.proxy_holds_results = False
        self.postproc_queues: Optional[List[IpcQueue]] = None
        # Multi-frontend serving: one result lane per frontend process,
        # selected by the frontend id in client_id's top bits.
        self.frontend_result_queues: Optional[List[IpcQueue]] = None
        self.rank = mpi_rank()
        self.global_rank = global_mpi_rank()
        # mapping: client_id -> GenerationResult
        # (None for a prefill-only request that needs no result, see submit)
        self._results: Dict[int, Optional[GenerationResult]] = {}
        # True for proto requests (generated tokens only), False for native prompt echo.
        self._wire_request_origins: dict[int, bool] = {}
        self._wire_external_tensor_result_clients: set[int] = set()
        # mapping: client_id from Proxy -> request_id returned from runtime backend
        self._client_id_to_request_id: Dict[int, int] = {}
        self._results_lock = RLock()
        # Requests already answered with an error by _maybe_wrap_response and
        # aborted; their remaining engine responses are dropped.
        self._refused_client_ids: Set[int] = set()
        self._context_cancellation_reservations = ContextCancellationReservations(
        )
        self._direct_postproc_enabled: bool = False
        self._direct_pending_register: Set[int] = set()
        self._direct_early_retired: Set[int] = set()
        self._await_response_helper = AwaitResponseHelper(weakref.proxy(self))
        self._backend = None if llm_args is None else llm_args.backend
        self._lora_config = llm_args.lora_config if llm_args is not None else None
        # Maps adapter ID to (canonical path, checkpoint source).
        self._lora_adapter_identities: dict[str, tuple[str, str]] = {}
        # Weak values avoid retaining locks for failed, one-off adapter IDs.
        self._lora_adapter_id_locks = weakref.WeakValueDictionary()
        # Ensures concurrent requests for one adapter ID share the same lock.
        self._lora_adapter_id_locks_guard = Lock()
        self._resource_governor_queue = None

        if global_mpi_size() > 1:
            logger.set_rank(self.global_rank)

    @property
    def resource_governor_queue(self):
        return self._resource_governor_queue

    def _configure_device(self):
        # Ranks launched on other nodes (mpirun, Slurm, trtllm-llmapi-launch)
        # are not covered by the GPU check in the LLM's own process.
        device_count = torch.cuda.device_count()
        if device_count == 0:
            raise no_visible_gpu_error()
        device_id = self.global_rank % device_count
        # Fail before loading the model: missing optimized kernels for this GPU otherwise
        # surface much later as unrelated errors such as running out of memory.
        check_cuda_architecture_supported(device_id)
        torch.cuda.set_device(device_id)
        configure_cpu_affinity(device_id)

    def setup_engine(self):
        """
        Setup the engine for the worker.
        """

        if self.llm_args is None:
            raise ValueError("llm_args is required to set up the worker engine")
        if self._backend != "pytorch":
            raise ValueError(f"Unsupported backend config: {self._backend}")


        from tensorrt_llm._torch.pyexecutor.model_loader import \
            construct_checkpoint_loader
        from tensorrt_llm._torch.pyexecutor.py_executor_creator import \
            create_py_executor

        self._configure_device()
        self.mapping = self.llm_args.parallel_config.to_mapping()
        self.checkpoint_loader = construct_checkpoint_loader(
            self.llm_args.checkpoint_loader,
            self.llm_args.checkpoint_format,
            mx_config=self.llm_args.mx_config,
            checkpoint_io_policy=self.llm_args.checkpoint_io_policy,
            load_format=self.llm_args.load_format,
            partial_model_loading=self.llm_args.is_partial_model_loading,
        )
        args = {
            "llm_args": self.llm_args,
            "checkpoint_dir": self._hf_model_dir,
            "tokenizer": self._tokenizer,
        }
        if self._resource_governor_queue is not None:
            args["resource_governor_queue"] = self._resource_governor_queue
        if getattr(self, "_defer_start_worker", False):
            args["start_worker"] = False

        self.max_seq_len = self.llm_args.max_seq_len
        self.engine = create_py_executor(**args)
        if self.llm_args.speculative_config is not None:
            self._speculative_prompt_embeds_reason = (
                _speculative_prompt_embeds_unsupported_reason(
                    self.llm_args, self.engine))
        # Model construction may update the maximum sequence length.
        if self.engine.max_seq_len is not None:
            self.max_seq_len = self.engine.max_seq_len

        self._lora_manager: Optional[LoraManager] = None

        if self._lora_config is not None:
            from tensorrt_llm._torch.pyexecutor.resource_manager import (
                PeftCacheManager, ResourceManager, ResourceManagerType)
            engine: "PyExecutor" = self.engine
            resources: ResourceManager = engine.resource_manager
            peft_cache_manager: PeftCacheManager = resources.resource_managers.get(
                ResourceManagerType.PEFT_CACHE_MANAGER)
            self._lora_manager = peft_cache_manager.get_lora_manager()
            lora_model_config = engine.model_engine.lora_model_config
            assert lora_model_config is not None
            self._lora_model_config = lora_model_config

    def await_responses(self, timeout: Optional[float] = None) -> list:
        return self.engine.await_responses(timeout=datetime.timedelta(
            seconds=timeout) if timeout is not None else None)

    def fetch_stats(self) -> list:
        return self.engine.get_latest_iteration_stats()

    def _fetch_stats_with_raw_entries(self) -> tuple[list, list, bool]:
        drain_raw = getattr(self.engine,
                            "_drain_iteration_stats_with_raw_entries", None)
        if callable(drain_raw):
            rows, raw_entries = drain_raw()
            return rows, raw_entries, True
        rows = self.fetch_stats()
        return rows, rows, False

    def fetch_kv_cache_capacity(self) -> dict:
        if self.engine is None:
            return {}

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        if isinstance(self.engine, PyExecutor):
            return self.engine.get_kv_cache_capacity()

        return {}

    def get_kv_cache_capacity(self) -> dict:
        """Read KV capacity directly when this worker serves as the executor."""
        return self.fetch_kv_cache_capacity()

    def fetch_openengine_discovery(self) -> dict:
        if self.engine is None:
            return {}

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        if isinstance(self.engine, PyExecutor):
            return self.engine.get_openengine_discovery()

        return {}

    def get_openengine_discovery(self) -> dict:
        """Read OpenEngine discovery directly when this worker serves as the executor."""
        return self.fetch_openengine_discovery()

    def fetch_kv_cache_load(self) -> dict:
        if self.engine is None:
            return {}

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        if isinstance(self.engine, PyExecutor):
            return self.engine.get_kv_cache_load()

        return {}

    def get_kv_cache_load(self) -> dict:
        """Read KV load directly when this worker serves as the executor."""
        return self.fetch_kv_cache_load()

    def fetch_kv_cache_events(self) -> list:
        return self.engine.get_latest_kv_cache_events()

    def set_result_queue(self, queue):
        """In multi-gpu mode, result_queue will be set here to communicate between the proxy and the worker 0 process."""
        assert self.postproc_queues is None
        assert self.frontend_result_queues is None
        self.result_queue = queue

    def set_postproc_queues(self,
                            queues: list["IpcQueue"],
                            *,
                            coexist_with_result_queue: bool = False) -> None:
        """ Set the IPC queues for feeding post-processing processes.

        coexist_with_result_queue: the classic proxy gives each PostprocWorker
        its own push lane to the frontend, so a result_queue must not exist
        there. Under RPC/Ray orchestration the finished PostprocWorker.Output
        records are collected back INTO the result queue (the single RPC
        response stream), so both queues legitimately coexist.
        """
        if not coexist_with_result_queue:
            assert self.result_queue is None
        assert self.frontend_result_queues is None
        self.postproc_queues = queues

    def set_frontend_result_queues(self, queues: List["IpcQueue"]):
        """Multi-frontend serving: one result lane per frontend process."""
        assert self.result_queue is None
        assert self.postproc_queues is None
        self.frontend_result_queues = queues

    def return_queue(self, client_id: int):
        """Return the queue used to deliver responses for ``client_id``.

        If a centralized result queue is registered (used for communication
        with the proxy) send the message there. Otherwise, push the result
        directly in the GenerationResult queue.
        """
        if self.result_queue is not None:
            return self.result_queue
        return self._results[client_id].queue

    def supports_logical_context_cancellation(self) -> bool:
        """Report the running executor's independent context-retirement capability.

        Returns:
            True only when the executor owner supports this cancellation contract.
        """
        supported = getattr(self.engine,
                            "supports_logical_context_cancellation", None)
        return self.rank == 0 and callable(supported) and supported() is True

    def _check_context_cancellation_capability(self) -> None:
        """Reject the native cancellation interface outside the qualified profile.

        Raises:
            ValueError: Independent context retirement is not supported.
        """
        if not self.supports_logical_context_cancellation():
            raise ValueError(
                "Native context cancellation is not supported by this worker")

    def reserve_context_cancellation(self, request_id: int,
                                     authorization_id: str,
                                     authorization_expires_at_ms: int) -> str:
        """Reserve cancellation routing before a context POST can be admitted.

        Args:
            request_id: Immutable pairing ID for the new context request.
            authorization_id: Signed nonce, identical for duplicate delivery.
            authorization_expires_at_ms: Signed UTC authorization expiry.

        Returns:
            A worker-incarnation-bound, single-use admission token.

        Raises:
            ValueError: The worker does not support independent CTX retirement.
            RuntimeError: Admission is closed or reservations are full.
        """
        self._check_context_cancellation_capability()
        if not self.engine.can_enqueue_requests():
            raise RuntimeError("Context request admission is closed")
        return self._context_cancellation_reservations.reserve(
            request_id, authorization_id, authorization_expires_at_ms)

    def cancel_context_cancellation(self, token: str) -> CancellationReceipt:
        """Queue exact-instance cancellation without waiting for KV retirement.

        Args:
            token: The token obtained before context dispatch.

        Returns:
            A routing receipt, not a worker-handled or physically-retired result.

        Raises:
            ValueError: The token or runtime capability is invalid.
            RuntimeError: The executor cannot accept cancellation.
        """
        self._check_context_cancellation_capability()
        return self._context_cancellation_reservations.cancel(
            token, self.engine.cancel_context_request)

    def abort_request(self, client_id: int) -> None:
        # NOTE: the request_id is the request_id generated by cpp runtime, not the client_id
        can_cancel = getattr(self.engine, "_can_enqueue_cancellation", None)
        if (can_cancel() if callable(can_cancel) else
                self.engine.can_enqueue_requests()):
            with self._results_lock:
                request_id = self._client_id_to_request_id.get(client_id, None)
            if request_id is None:
                cancel_transfer = getattr(self.engine,
                                          "_cancel_context_transfer", None)
                if callable(cancel_transfer):
                    # The terminal result can precede KV retirement. Resolve
                    # this identity on the executor thread, without retaining
                    # every completed result's routing entry indefinitely.
                    cancel_transfer(client_id)
                    return
                logger.warning(
                    f"Request of client_id {client_id} is finished, cannot abort it."
                )
                return
            self.engine.cancel_request(request_id)

    def _has_background_error(self) -> bool:
        return not self._error_queue.empty()

    def _create_error_response(self, response: tllm.Response) -> ErrorResponse:
        bck_error = self._error_queue.get_nowait()
        assert isinstance(bck_error, Exception)
        return ErrorResponse(response.client_id, str(bck_error),
                             response.request_id)

    def start(self):
        raise NotImplementedError(
            "start method is not implemented in BaseWorker")

    def _load_lora_adapter(self, lora_request: LoRARequest) -> None:
        """Ensure the adapter is loaded into the local cache."""
        adapter_id = str(lora_request.adapter_id)
        with self._lora_adapter_id_locks_guard:
            adapter_lock = self._lora_adapter_id_locks.get(adapter_id)
            if adapter_lock is None:
                adapter_lock = Lock()
                self._lora_adapter_id_locks[adapter_id] = adapter_lock

        with adapter_lock:
            previous = self._lora_adapter_identities.get(adapter_id)
            identity = (lora_request.path, lora_request.ckpt_source)
            # An empty path retains the trusted API's ID-only cache lookup.
            if lora_request.path:
                same_source = (previous is not None
                               and previous[1] == lora_request.ckpt_source)
                if previous is None or (same_source and previous != identity):
                    # Preserve path-alias support while avoiding filesystem
                    # access for the common exact-identity reuse case.
                    identity = (str(Path(lora_request.path).resolve()),
                                lora_request.ckpt_source)
                if previous is not None and previous != identity:
                    logger.warning(
                        "Rejecting conflicting LoRA adapter identity for ID %s: "
                        "existing=%r, requested=%r", adapter_id, previous,
                        identity)
                    raise ValueError(
                        f"LoRA adapter ID {adapter_id} is already bound to a "
                        "different path or checkpoint source; use a new ID.")
            loaded = False
            try:
                self._lora_manager.load_from_ckpt(
                    [lora_request.path],
                    model_config=self._lora_model_config,
                    uids=[adapter_id],
                    ckpt_source=lora_request.ckpt_source)
                loaded = True
            finally:
                # Failed lookups are retryable unless the loader published UID
                # state. Keep bindings for partial loads and across eviction.
                if (loaded or adapter_id in self._lora_manager.cpp_lora_weights
                        or adapter_id in self._lora_manager.cpp_lora_config):
                    self._lora_adapter_identities.setdefault(
                        adapter_id, identity)

    def _effective_cache_salt(self,
                              request: GenerationRequest) -> Optional[str]:
        """Fold the embedding identity into the salt unless block keys carry it."""
        if request.prompt_embeds is None or self._kv_cache_keys_prompt_embeds():
            return plain_cache_salt(request.cache_salt)
        return prompt_embeds_cache_salt(request.cache_salt,
                                        request.prompt_embeds.digest)

    def _kv_cache_keys_prompt_embeds(self) -> bool:
        """Whether block keys carry the rows; KV connectors key by ids and salt."""
        if self.llm_args is not None and getattr(
                self.llm_args, "kv_connector_config", None) is not None:
            return False
        return self._cache_manager_keys_rows()

    def _cache_manager_keys_rows(self) -> bool:
        return getattr(getattr(self.engine, "kv_cache_manager", None),
                       "keys_prompt_embeds_rows", False)

    def _check_generation_first_logprobs(self,
                                         request: GenerationRequest) -> None:
        """Reject logprobs for a generation-first request that one-model speculative decoding serves.

        The generation request is scheduled before the context side finishes, so the first token's score
        never reaches it: the request would return one logprob fewer than it has tokens.
        """
        params = getattr(request, "disaggregated_params", None)
        if (params is None
                or params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST
                or request.sampling_params.logprobs is None
                or self.llm_args is None):
            return
        spec_config = getattr(self.llm_args, "speculative_config", None)
        if spec_config is not None and spec_config.spec_dec_mode.use_one_engine(
        ):
            raise RequestRejectedError(
                "logprobs are not supported with one-model speculative decoding and disaggregated "
                "schedule_style generation_first: the first token's logprob is not handed to the "
                "generation worker. Use schedule_style context_first, or drop logprobs."
            )

    def _check_prompt_embeds(self, request: GenerationRequest) -> None:
        """Reject prompt embeddings this engine cannot place correctly."""
        prompt_embeds = request.prompt_embeds
        if prompt_embeds is None:
            return
        request_type = (request.disaggregated_params.request_type
                        if request.disaggregated_params is not None else None)
        if prompt_embeds.embeds is None and request_type != "generation_only":
            raise RequestRejectedError("prompt_embeds carries no rows.")
        if self.llm_args is None:
            raise RequestRejectedError(
                "prompt_embeds requires the PyTorch backend.")
        unsupported = []
        if (self.llm_args.speculative_config is not None
                and self._speculative_prompt_embeds_reason is not None):
            unsupported.append("speculative decoding (" +
                               self._speculative_prompt_embeds_reason + ")")
        parallel_config = self.llm_args.parallel_config
        if parallel_config.enable_attention_dp:
            unsupported.append("attention data parallelism")
        if parallel_config.cp_size > 1:
            unsupported.append("context parallelism")
        if unsupported:
            raise RequestRejectedError("prompt_embeds is not supported with " +
                                       ", ".join(unsupported) + ".")
        from .._torch.models.modeling_utils import \
            prompt_embeds_unsupported_reason
        model_engine = getattr(self.engine, "model_engine", None)
        if model_engine is None:
            raise RequestRejectedError(
                "prompt_embeds requires a decoder-only generation model.")
        model = model_engine.model
        reason = prompt_embeds_unsupported_reason(model)
        if reason is not None:
            raise RequestRejectedError(
                f"prompt_embeds is not supported by {type(model).__name__}: "
                f"{reason}.")
        config = model.config
        if getattr(config, "hidden_size", None) is None:
            config = config.text_config
        hidden_size = config.hidden_size
        if prompt_embeds.hidden_size != hidden_size:
            raise RequestRejectedError(
                f"prompt_embeds hidden size ({prompt_embeds.hidden_size}) "
                f"does not match the model hidden size ({hidden_size}).")
        # The dtype the weights load in: bfloat16 when the checkpoint names none.
        model_dtype = model.model_config.torch_dtype
        if isinstance(model_dtype, str):
            model_dtype = getattr(torch, model_dtype, None)
        # The overlay casts rows to the model dtype, where values beyond its
        # range become inf. A context_first generation-only request carries
        # no rows to check. The extremes compare as Python floats: the float16
        # limit rounds up to 65536 as a bfloat16 scalar.
        if (model_dtype in (torch.float16, torch.bfloat16)
                and prompt_embeds.embeds is not None
                and prompt_embeds.dtype != model_dtype
                and max(abs(v) for v in value_range(prompt_embeds.embeds))
                > torch.finfo(model_dtype).max):
            raise RequestRejectedError(
                f"prompt_embeds holds values outside the "
                f"{str(model_dtype).removeprefix('torch.')} range of this "
                "model.")
        if int(prompt_embeds.positions[-1]) >= request.prompt_len:
            raise RequestRejectedError(
                "prompt_embeds positions exceed the prompt length.")
        if (request_type in ("context_only", "generation_only")
                and request.disaggregated_params.schedule_style
                == DisaggScheduleStyle.GENERATION_FIRST and max([
                    request.sampling_params.n, request.sampling_params.best_of
                    or 1, *(request.sampling_params.beam_width_array or ())
                ]) > 1):
            # Child candidates share the parent's id and only it receives KV;
            # the handoff carries no per-beam first-token log probs.
            raise RequestRejectedError(
                "prompt_embeds with disaggregated schedule_style "
                "generation_first supports only n=1 and best_of=1.")
        if (request_type in ("context_only", "generation_only")
                and not self._cache_manager_keys_rows()):
            # The V1 transceiver looks up transferred blocks without the
            # request salt that carries the embedding identity.
            raise RequestRejectedError(
                "prompt_embeds with disaggregated serving requires "
                "kv_cache_config.use_kv_cache_manager_v2=True.")

    def _max_seq_len_counts_whole_sequence(self) -> bool:
        """Whether max_seq_len bounds the whole sequence, not a rank's share.

        Ulysses keeps the full prompt on each rank. Helix on KVCacheManagerV2
        also sizes the cache in global tokens.
        """
        mapping = getattr(self, "mapping", None)
        if mapping is None:
            return False
        if mapping.has_cp_ulysses():
            return True
        if not mapping.has_cp_helix():
            return False
        from .._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
            KVCacheManagerV2
        return isinstance(getattr(self.engine, "kv_cache_manager", None),
                          KVCacheManagerV2)

    def _request_logits_processors(self,
                                   sampling_params: SamplingParams) -> list:
        processors = sampling_params.logits_processor
        callbacks = processors if isinstance(
            processors, list) else ([processors] if processors else [])
        if begin_suppress := sampling_params._begin_suppress_token_ids:
            return [
                *callbacks,
                _WhisperSuppressTokensLogitsProcessor(
                    suppress_token_ids=(),
                    begin_suppress_token_ids=begin_suppress)
            ]
        return callbacks

    def _enqueue_request(
            self,
            request: GenerationRequest,
            result_wait_queue=None,
            *,
            enqueue_guard: Optional[AbstractContextManager[None]] = None
    ) -> int:
        assert request.id is not None
        if request.prompt_adapter_request is not None:
            raise RequestRejectedError(
                "Prompt adapters are not supported by the PyTorch executor.")
        self._check_prompt_embeds(request)
        self._check_generation_first_logprobs(request)
        py_lora_path = None
        py_lora_ckpt_source = None
        if self._lora_manager is not None and request.lora_request is not None:
            try:
                # Each rank loads independently from disk via py_lora_path in
                # PeftCacheManager.add_request_peft(). Warm rank 0's cache here.
                self._load_lora_adapter(request.lora_request)
                uid = str(request.lora_request.adapter_id)
                lora_config = tllm.LoraConfig(
                    task_id=request.lora_request.adapter_id,
                    weights=None,
                    config=self._lora_manager.cpp_lora_config[uid])
                py_lora_path = request.lora_request.lora_path
                py_lora_ckpt_source = request.lora_request.ckpt_source
            except Exception as e:
                raise RequestError(f"Failed to load LoRA adapter: {e}") from e
        else:
            lora_config = None

        # prompt_token_ids stays list[int] for all consumers. If an int32 buffer
        # rode along on the wire (GenerationRequest._prompt_token_ids_i32), hand
        # THAT to the C++ Request ctor (memcpy) instead of the list -- this avoids
        # the O(ISL) list copy + element-wise nanobind cast on the GIL-held submit
        # thread. No buffer (in-process) -> list path.
        # If both forms exist, they are assumed to describe the same token ids;
        # in-place mutations of request.prompt_token_ids must clear the i32 buffer.
        i32_buf = getattr(request, "_prompt_token_ids_i32", None)
        # Ids the frontend left out (llmapi/engine_client/prompt_tail.py); the engine
        # restores a full-length prompt from the tail and this count.
        trimmed_prefix = request._prompt_trimmed_prefix
        if i32_buf is not None:
            prompt_token_ids = i32_buf
        else:
            prompt_token_ids = list(request.prompt_token_ids)
        prompt_len = trimmed_prefix + len(prompt_token_ids)
        # MULTIMODAL
        # NOTE: Since, we only support PyTorch backend for multimodal, we send multimodal_data through the internal Python input payload
        # except `multimodal_input` as it needs to go through the C++ runtime.
        multimodal_input = None
        if request.multimodal_params is not None and request.multimodal_params.has_content(
        ):
            if request.multimodal_params.multimodal_input is not None:
                multimodal_input = request.multimodal_params.multimodal_input.to_binding(
                    tllm)

        assert request.id is not None

        def _deduce_max_tokens(request: GenerationRequest,
                               request_type: tllm.RequestType) -> int:
            # deduce max_tokens when it's not set by user
            max_tokens = request.sampling_params.max_tokens
            output_prefix_len = len(
                request.sampling_params._decoder_output_token_prefix)
            if max_tokens is not None:
                max_tokens -= output_prefix_len

            cp_size = 1
            if hasattr(self, "mapping") and self.mapping.cp_size is not None:
                cp_size = self.mapping.cp_size
            # Remote clients can report the CP size without the CP type.
            # Check the full Ulysses prompt here before scheduling prefill.
            if (cp_size > 1 and self.mapping.has_cp_ulysses() and request_type
                    != tllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
                    and self.llm_args is not None
                    and not self.llm_args.enable_chunked_prefill):
                limit = self.llm_args.max_num_tokens
                if limit and prompt_len > limit:
                    raise RequestRejectedError(
                        f"The prompt length ({prompt_len}) should not exceed "
                        f"max_num_tokens ({limit})")
            max_seq_len = getattr(self, "max_seq_len", None)
            if max_seq_len is None:
                logger.warning("`default_max_tokens` cannot be deduced")
                if max_tokens is None:
                    raise ValueError(
                        "`max_tokens` must be set when `default_max_tokens` cannot be deduced"
                    )
                else:
                    # use max_tokens if can't deduce default_max_tokens
                    return max_tokens
            if self._max_seq_len_counts_whole_sequence():
                budgeted_prompt_len = prompt_len
                max_context_length = max_seq_len
            else:
                # max_seq_len bounds the share of the prompt one CP rank holds.
                budgeted_prompt_len = int(prompt_len / cp_size)
                max_context_length = max_seq_len * cp_size
            if not self.engine.is_generation_model:
                # The prompt runs in one forward and nothing is generated, so
                # it may fill max_seq_len; max_tokens=1 has the request
                # complete with that forward in every executor loop.
                if prompt_len > max_context_length:
                    raise RequestRejectedError(
                        context_length_exceeded_message(
                            max_context_length=max_context_length,
                            num_prompt_tokens=prompt_len))
                return 1
            default_max_tokens = max_seq_len - budgeted_prompt_len
            if default_max_tokens <= 0:
                # Reject (never truncate): the prompt leaves no room for even
                # one generated token. The message reports the request-level
                # context limit, not the per-CP-rank arithmetic.
                raise RequestRejectedError(
                    context_length_exceeded_message(
                        max_context_length=max_context_length,
                        num_prompt_tokens=prompt_len))

            # default_max_tokens is the biggest available value
            if max_tokens is None:
                return default_max_tokens
            elif max_tokens > default_max_tokens and default_max_tokens > 0:
                logger.warning(
                    f"User-specified `max_tokens` ({max_tokens}) is greater than deduced "
                    f"`default_max_tokens` ({default_max_tokens}), using default_max_tokens instead."
                )
                return default_max_tokens
            elif max_tokens <= 0:
                raise ValueError(
                    f"`max_tokens` ({max_tokens}) must be greater than 0")
            else:
                return max_tokens

        try:
            context_phase_params = None
            request_type = tllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION
            disagg_request_id = 0

            if request.disaggregated_params is not None:
                disagg_params = request.disaggregated_params
                if (disagg_params.request_type
                        in ("context_only", "generation_only")
                        and disagg_params.schedule_style
                        == DisaggScheduleStyle.GENERATION_FIRST
                        and request.sampling_params.return_generation_logits):
                    # The auxiliary transfer carries the first token's logprobs
                    # but not its vocabulary-sized logits.
                    raise RequestRejectedError(
                        "return_generation_logits is not supported with "
                        "disaggregated schedule_style generation_first.")
                request_type = request.disaggregated_params.get_request_type()
                if (getattr(self.engine, "kv_cache_transceiver", None) is None
                        and request_type !=
                        tllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION):
                    raise ValueError(
                        "kv_cache_transceiver is disabled, please set "
                        "'cache_transceiver_config: backend:<backend_type>` in "
                        "config file for disaggregated serving")
                disagg_request_id = request.disaggregated_params.disagg_request_id
                if request_type == tllm.RequestType.REQUEST_TYPE_GENERATION_ONLY:
                    context_phase_params = request.disaggregated_params.get_context_phase_params(
                    )
                    if (request.prompt_embeds is not None
                            and request.prompt_embeds.embeds is not None):
                        # The generation worker needs only the identity (it never
                        # prefills); the rows were range-checked above.
                        request.prompt_embeds = request.prompt_embeds.identity_only(
                        )

            # Dense embedding bias uses C++ path, sparse bias uses Python path
            embedding_bias = request.sampling_params.embedding_bias
            sparse_embedding_bias = None
            if embedding_bias is not None:
                if isinstance(embedding_bias, torch.Tensor):
                    embedding_bias = embedding_bias.detach().clone()
                elif isinstance(embedding_bias, list):
                    embedding_bias = torch.tensor(embedding_bias,
                                                  dtype=torch.float32)
                elif isinstance(embedding_bias, tuple):  # EmbeddingBias
                    sparse_embedding_bias = embedding_bias
                    embedding_bias = None
                else:
                    raise ValueError("Unsupported embedding bias type")

            deduced_max_tokens = _deduce_max_tokens(request, request_type)
            request._wire_effective_max_tokens = deduced_max_tokens
            if request._decoded_from_proto_wire:
                from .zmq_wire.worker_bridge import \
                    record_request_effective_max_tokens
                record_request_effective_max_tokens(self, request.id,
                                                    deduced_max_tokens)
            executor_request = tllm.Request(
                client_id=request.id,
                input_token_ids=prompt_token_ids,
                max_tokens=deduced_max_tokens,
                streaming=request.streaming,
                sampling_config=request.sampling_params._get_sampling_config(),
                end_id=-1 if request.sampling_params.ignore_eos else
                request.sampling_params.end_id,
                output_config=request.sampling_params._get_output_config(),
                # Beam search enforces return_all_generated_tokens=True regardless of the passed value
                return_all_generated_tokens=False,
                guided_decoding_params=request.sampling_params.
                _get_guided_decoding_params(),
                bad_words=request.sampling_params._get_bad_words(),
                stop_words=[] if request.sampling_params.ignore_eos else
                request.sampling_params._get_stop_words(),
                embedding_bias=embedding_bias,
                lora_config=lora_config,
                multimodal_input=multimodal_input,
                mrope_config=None,
                kv_cache_retention_config=request.kv_cache_retention_config,
                context_phase_params=context_phase_params,
                encoder_input_token_ids=request.encoder_input_token_ids,
                type=request_type,
                disagg_request_id=disagg_request_id,
                cache_salt=self._effective_cache_salt(request),
                priority=request.priority)
            if request.multimodal_params is not None:
                # Resolve worker-handoff handles before constructing the input envelope.
                request.multimodal_params.to_tensor("multimodal_data")
            executor_request = ExecutorRequest(
                executor_request,
                PythonRequestInputs(
                    original_end_id=request.sampling_params.end_id,
                    num_logprobs=request.sampling_params.logprobs,
                    context_logits_explicit=request.sampling_params.
                    return_context_logits,
                    prompt_logprobs=request.sampling_params.prompt_logprobs,
                    prompt_logprobs_simple_format=request.sampling_params.
                    prompt_logprobs_simple_format,
                    lora_path=py_lora_path,
                    lora_ckpt_source=py_lora_ckpt_source,
                    logprobs_mode=request.sampling_params.logprobs_mode,
                    logprobs_simple_format=request.sampling_params.
                    logprobs_simple_format,
                    sparse_embedding_bias=sparse_embedding_bias,
                    return_routed_experts=request.sampling_params.
                    return_routed_experts,
                    disaggregated_params=request.disaggregated_params,
                    multimodal_data=(request.multimodal_params.multimodal_data
                                     if request.multimodal_params is not None
                                     else None),
                    logits_post_processors=self._request_logits_processors(
                        request.sampling_params) or None,
                    scheduling_params=request.scheduling_params,
                    conversation_params=request.conversation_params,
                    kv_hints=request.kv_hints,
                    checkpoint_validation_token=request.
                    _checkpoint_validation_token,
                    arrival_time=request.arrival_time,
                    watermarking=request.sampling_params.watermarking,
                    prompt_trimmed_prefix=trimmed_prefix,
                    prompt_embeds=request.prompt_embeds,
                ),
            )

            with enqueue_guard if enqueue_guard is not None else nullcontext():
                if result_wait_queue is not None:
                    req_id = self.engine.enqueue_request(
                        executor_request, result_wait_queue=result_wait_queue)
                else:
                    req_id = self.engine.enqueue_request(executor_request)
            # The input envelope now owns the restored media tensors.
            request.multimodal_params = None
            return req_id
        except RequestError:
            raise
        except Exception as e:
            raise RequestError(str(e)) from e

    def _native_checkpoint(self) -> "NativeCheckpoint | None":
        """Find the native lifecycle without changing the generic engine protocol."""
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        return self.engine.checkpoint if isinstance(self.engine,
                                                    PyExecutor) else None

    def _is_checkpoint_leader(self) -> bool:
        """Keep rank-zero response and cancellation handling alive while admission is closed."""
        return self.rank == 0 and self._native_checkpoint() is not None

    def _is_forward_hot_reload_leader(self) -> bool:
        """Keep rank-zero IPC response delivery alive while hot-reload admission is closed."""
        return (self.rank == 0 and getattr(self.engine, "_forward_hot_reload",
                                           None) is not None)

    def _require_native_checkpoint(self) -> "NativeCheckpoint":
        """Return enabled native controls, or reject unsupported worker RPCs."""
        checkpoint = self._native_checkpoint()
        if checkpoint is None:
            raise RuntimeError("Checkpoint lifecycle support is not enabled.")
        return checkpoint

    def checkpoint_profile(self) -> dict:
        """Read the fixed participant profile resolved at native startup.

        Returns:
            Serialized native profile, without a readiness assertion.

        Raises:
            RuntimeError: If checkpoint lifecycle support is disabled.
        """
        checkpoint = self._require_native_checkpoint()
        self.start()
        return checkpoint.profile.model_dump()

    def checkpoint_step(self,
                        step: str,
                        context: dict,
                        remaining_seconds: float,
                        validation_token: str | None = None,
                        source_session_id: str | None = None) -> list[dict]:
        """Run one rank-zero coordinated lifecycle step.

        Args:
            step: Internal lifecycle action.
            context: Versioned operation identity.
            remaining_seconds: Remaining operation budget.
            validation_token: Private, single-use validation capability.
            source_session_id: Source identity when binding a restore session.

        Returns:
            Evidence from every participant in the fixed cohort.

        Raises:
            RuntimeError: If lifecycle support is disabled or a participant fails.
            TimeoutError: If the native group exceeds its deadline.
        """
        return self._require_native_checkpoint().group_step(
            step, context, remaining_seconds, validation_token,
            source_session_id)

    def checkpoint_fail_closed(self) -> None:
        """Revoke local admission after a controller operation fails.

        This does not claim distributed cleanup or authorize resource reuse.
        """
        self._require_native_checkpoint().fail_closed()

    def submit(self, request: GenerationRequest) -> Optional[GenerationResult]:
        """ Low-level API to the executor. Return a "future" GenerationResult which can be waited.

        Returns None for a prefill-only request (max_tokens == 1 and not
        generation-only) whose result only the reader of the result queue uses.
        """
        self.start()

        if self.rank != 0:
            raise RuntimeError(
                "Only rank 0 can submit requests.\n"
                "To fix this, ensure that the llm.generate(...) method is "
                "guarded with the `if __name__ == '__main__':` block.")

        client_id = request.id if request.id is not None else self._get_next_client_id(
        )
        if request.id is None:
            request.set_id(client_id)

        # Direct per-ADP PostprocWorker push bypasses Rank 0 on responses for
        # attached frontends (frontend_id > 0); skip GenerationResult on Rank 0
        # and track request_id with exact completion-driven retirement.
        if _uses_direct_postproc(self, client_id):
            with self._results_lock:
                self._direct_pending_register.add(client_id)
            try:
                request_id = self._enqueue_request(request)
            except BaseException:
                with self._results_lock:
                    self._direct_pending_register.discard(client_id)
                    self._direct_early_retired.discard(client_id)
                raise
            with self._results_lock:
                self._direct_pending_register.discard(client_id)
                if client_id in self._direct_early_retired:
                    self._direct_early_retired.discard(client_id)
                else:
                    self._client_id_to_request_id[client_id] = request_id
            self._handle_background_error()
            return None

        logprob_params = self._get_logprob_params(request)

        # A prefill-only request ends after its context pass, so with many of
        # them every batch finishes as many requests as it holds. Behind
        # worker_main the proxy holds the caller's GenerationResult, and this worker
        # reads its own only to post-process responses, to compute prompt
        # logprobs or to report perf metrics, so it skips building one for such
        # a request otherwise: a request stored without a result reports no
        # perf metrics. Every other request gets its result, and so does a
        # generation-only request, which runs no context pass here. An RPC or
        # Ray worker keeps every result: it fails its pending requests by them.
        disaggregated_params = request.disaggregated_params
        generation_only = (disaggregated_params is not None
                           and disaggregated_params.request_type
                           == "generation_only")
        result = None
        if (request.sampling_params.max_tokens != 1 or generation_only
                or not self.proxy_holds_results
                or self.postproc_queues is not None
                or self.enable_postprocess_parallel
                or logprob_params is not None
                or request.sampling_params.return_perf_metrics):
            result = GenerationResult(
                request,
                background_error_handler=self._handle_background_error,
                executor=self,
                disaggregated_params=request.disaggregated_params,
                logprob_params=logprob_params)

        self._results[client_id] = result
        origins = getattr(self, "_wire_request_origins", None)
        if origins is not None:
            if getattr(request, "_decoded_from_proto_wire", False):
                origins[client_id] = True
            elif not request.sampling_params.exclude_input_from_output:
                origins[client_id] = False

        external_tensor_clients = getattr(
            self, "_wire_external_tensor_result_clients", None)
        if external_tensor_clients is not None and getattr(
                request, "_accepts_external_tensor_results", False):
            external_tensor_clients.add(client_id)

        mm_handle_ids: set[int] = set()
        use_verified_handles = (request.multimodal_params is not None
                                and getattr(request.multimodal_params,
                                            "_require_verified_handles", False))
        if (request.multimodal_params is not None
                and request.disaggregated_params is not None):
            from .zmq_wire.tensor_handles import (
                _collect_external_tensor_handles, iter_verified_tensor_handles)
            collect_handles = (iter_verified_tensor_handles
                               if use_verified_handles else
                               _collect_external_tensor_handles)
            mm_handle_ids.update(
                id(h) for h in collect_handles(
                    request.multimodal_params.multimodal_data))

        enqueued = False
        try:
            params = request.disaggregated_params
            token = None if params is None else params.context_cancellation_token
            if token is None:
                request_id = self._enqueue_request(request)
            else:
                from ..disaggregated_params import DisaggScheduleStyle
                try:
                    self._check_context_cancellation_capability()
                    if (params.request_type != "context_only"
                            or params.schedule_style
                            != DisaggScheduleStyle.CONTEXT_FIRST):
                        raise ValueError(
                            "Cancellation tokens require context-first CTX requests"
                        )
                    with self._context_cancellation_reservations.admission(
                            token, params.disagg_request_id) as enqueue_guard:
                        request_id = self._enqueue_request(
                            request, enqueue_guard=enqueue_guard)
                except ValueError as error:
                    # Admission rejection is request-local, not worker death.
                    raise RequestError(str(error)) from error
            enqueued = True
        finally:
            if not enqueued:
                if request.multimodal_params is not None:
                    request.multimodal_params.release_handles()
                if request.disaggregated_params is not None:
                    from .zmq_wire.tensor_handles import (
                        _collect_external_tensor_handles,
                        iter_verified_tensor_handles,
                        release_external_tensor_handle)
                    collect_handles = (iter_verified_tensor_handles
                                       if use_verified_handles else
                                       _collect_external_tensor_handles)

                    dp = request.disaggregated_params
                    for h in collect_handles(
                            getattr(dp, "multimodal_embedding_handles", None),
                            getattr(dp, "mrope_position_ids_handle", None),
                            getattr(dp, "mrope_position_deltas_handle", None),
                    ):
                        if id(h) not in mm_handle_ids:
                            mm_handle_ids.add(id(h))
                            release_external_tensor_handle(h)
                self._results.pop(client_id, None)
                if origins is not None:
                    origins.pop(client_id, None)
                if external_tensor_clients is not None:
                    external_tensor_clients.discard(client_id)
        # request_id returned from backend is necessary for the abort_request method.
        lock = getattr(self, "_results_lock", None) or nullcontext()
        refused = getattr(self, "_refused_client_ids", None)
        with lock:
            if refused is not None and client_id in refused:
                self._client_id_to_request_id[client_id] = request_id
                try:
                    self.abort_request(client_id)
                except (RuntimeError, ValueError, OSError) as err:
                    logger.warning(
                        f"Failed aborting client_id {client_id}: {err}")
                finally:
                    self._pop_result(client_id)
            elif client_id in self._results:
                self._client_id_to_request_id[client_id] = request_id

        self._handle_background_error()

        return result

    def _get_forward_hot_reload_control(self):
        control = getattr(self.engine, "_forward_hot_reload", None)
        if control is None:
            raise RuntimeError(
                "Forward hot reload is disabled; install a trusted startup adapter with "
                "TLLM_FORWARD_HOT_RELOAD_ADAPTER")
        return control

    def forward_hot_reload_install(
            self,
            source: bytes,
            sha256: str,
            operation_id: str,
            transaction_id: Optional[str] = None) -> dict:
        """Install trusted source on every worker through authenticated RPC."""
        return self._get_forward_hot_reload_control().submit(
            "install",
            operation_id,
            source=source,
            sha256=sha256,
            transaction_id=transaction_id)

    def forward_hot_reload_restore(
            self,
            operation_id: str,
            transaction_id: Optional[str] = None) -> dict:
        """Restore the startup forward and recapture graphs on every rank."""
        return self._get_forward_hot_reload_control().submit(
            "restore", operation_id, transaction_id=transaction_id)

    def forward_hot_reload_hold(self, operation_id: str) -> dict:
        """Drain and hold admission for a coordinated PD experiment."""
        return self._get_forward_hot_reload_control().hold(operation_id)

    def forward_hot_reload_release(self, transaction_id: str,
                                   expected_version: str) -> dict:
        """Release a held group only at the coordinator's confirmed version."""
        return self._get_forward_hot_reload_control().release(
            transaction_id, expected_version)

    def forward_hot_reload_fence(
        self,
        reason: str,
        expected_transaction_id: Optional[str] = None,
    ) -> dict:
        """Fail closed after an ambiguous cross-group transaction outcome."""
        control = self._get_forward_hot_reload_control()
        control.fence(
            RuntimeError(reason),
            expected_transaction_id=expected_transaction_id,
        )
        return control.status()

    def forward_hot_reload_status(self) -> dict:
        """Read rank-zero state without waiting for an in-flight control action."""
        return self._get_forward_hot_reload_control().status()

    def _check_sleep_wakeup_preconditions(self, method: str) -> None:
        """Validate preconditions shared by sleep() and wakeup().

        Args:
            method: Name of the calling method (``"sleep"`` or ``"wakeup"``)
                used in error messages.

        Raises:
            ValueError: If the backend is not ``"pytorch"`` or
                ``sleep_config`` is not set.
        """
        if self._backend != "pytorch":
            raise ValueError(
                f"{method}() is only available for the PyTorch (TorchLLM) "
                "backend.")
        if self.llm_args is None or self.llm_args.sleep_config is None:
            raise ValueError(
                "Sleep feature is not enabled, please set sleep_config in "
                "the LLM arguments.")

    def _validate_sleep_tags(self, tags: list[ExecutorMemoryType]) -> None:
        validator = getattr(self.engine, "validate_sleep_tags", None)
        if validator is not None:
            validator(tags)

    def _validate_sleep_config(self, tags: list[ExecutorMemoryType]) -> None:
        validator = getattr(self.engine, "validate_sleep_config", None)
        if validator is not None:
            validator(tags)

    def _invalidate_v1_prefix_cache_for_sleep(
            self, tags: list[ExecutorMemoryType]) -> None:
        invalidator = getattr(self.engine,
                              "invalidate_v1_prefix_cache_for_sleep", None)
        if invalidator is not None:
            invalidator(tags)

    def _validate_memory_release(self, tags: list[ExecutorMemoryType]) -> None:
        validator = getattr(self.engine, "validate_memory_release", None)
        if validator is not None:
            validator(tags)

    def _multi_rank_sleep_wakeup(
        self,
        action: Literal["sleep", "wakeup"],
        tags: list[ExecutorMemoryType],
    ) -> None:
        """Coordinate a sleep or wakeup operation across all MPI ranks.

        Called on rank-0 only for ``world_size > 1`` deployments.

        Sequence:
        1. Enter ``control_action()`` to drain in-flight requests and pause
           rank-0's event loop.  Non-rank-0 event loops become idle (starved
           of NCCL collectives from rank-0) once the current iteration drains.
        2. Send PREPARE to every non-rank-0 rank via the dedicated
           ``_sleep_wakeup_comm`` communicator.  Peers quiesce and ACK without
           changing VMM state.
        3. When native MNNVL MoE resources are selected, send COMMIT to every
           prepared peer before rank-0 enters the subgroup checkpoint
           collectives. Otherwise execute the local VMM operation first.
        4. Execute the selected VMM and MNNVL operations and collect COMMIT ACKs.
           Native V2 KV reconstruction has no fixed deadline. If PREPARE or the initial
           rank-0 synchronization fails, send ABORT before any rank changes VMM
           state. Once COMMIT or local
           mutation starts, any error fail-stops the distributed worker because
           rank state can no longer be reconciled safely.
        5. Exit ``control_action()`` only after a successful operation or a
           recoverable pre-COMMIT abort. The public ``sleep()``/``wakeup()``
           wrapper owns the persistent admission transition around this helper.

        Args:
            action: ``"sleep"`` or ``"wakeup"``.
            tags: Parsed :class:`~tensorrt_llm.llmapi.llm_args.ExecutorMemoryType`
                values; forwarded verbatim to each rank's VMM call.
        """
        from tensorrt_llm._torch.pyexecutor.py_executor import (
            _SLEEP_WAKEUP_ACK_TIMEOUT_S, _recv_sleep_wakeup_ack_until,
            _SleepWakeupAction, _SleepWakeupTag, _wait_for_wakeup_commits)
        from tensorrt_llm._torch.virtual_memory import (
            MemoryReleaseAbortedError, materialize_with_tag, release_with_tag)

        if self.rank != 0:
            raise RuntimeError(
                "_multi_rank_sleep_wakeup must only be called on rank 0")

        sleep_wakeup_comm = self.engine._sleep_wakeup_comm
        if sleep_wakeup_comm is None:
            raise RuntimeError(
                "_sleep_wakeup_comm not initialised; was start_worker() called?"
            )

        world_size = self.llm_args.parallel_config.world_size
        if world_size <= 1:
            raise ValueError(
                "_multi_rank_sleep_wakeup requires world_size greater than 1")

        tag_strings = [t.value for t in tags]
        op_id = uuid.uuid4().hex
        target_action = _SleepWakeupAction(action)
        has_mnnvl_resources = getattr(self.engine,
                                      "_has_mnnvl_checkpoint_resources",
                                      lambda _tags: False)(tags)
        rebuilding_peers: set[int] = set()
        prepare_msg = {
            "action": _SleepWakeupAction.PREPARE,
            "target_action": target_action,
            "tags": tag_strings,
            "op_id": op_id,
        }
        commit_msg = {
            "action": _SleepWakeupAction.COMMIT,
            "target_action": target_action,
            "tags": tag_strings,
            "op_id": op_id,
        }

        # Serialize the whole group protocol, including PREPARE and ACK handling.
        # control_action() separately owns the local scheduler boundary; a
        # checkpoint can retain that boundary across multiple RPC calls.
        with self.engine._sleep_wakeup_lock, self.engine.control_action(
                control_id=op_id):
            prepared_ranks = []
            errors = []
            local_error = None
            abort_sent = False
            commit_ranks = []
            commit_sent_early = False
            local_commit_started = False
            materialize_started = False
            abort_incomplete = False

            def send_abort(reason: str,
                           ranks: Optional[list[int]] = None) -> list[int]:
                nonlocal abort_incomplete
                abort_ranks = []
                abort_dests = ranks if ranks is not None else range(
                    1, world_size)
                abort_msg = {
                    "action": _SleepWakeupAction.ABORT,
                    "tags": [],
                    "op_id": op_id,
                    "reason": reason,
                }
                for abort_dest in abort_dests:
                    try:
                        sleep_wakeup_comm.send(
                            abort_msg,
                            dest=abort_dest,
                            tag=_SleepWakeupTag.ACTION,
                        )
                        abort_ranks.append(abort_dest)
                    except Exception as abort_exc:
                        abort_incomplete = True
                        abort_error = (
                            "rank 0 failed to send sleep/wakeup abort "
                            f"to rank {abort_dest}: {abort_exc}")
                        errors.append(abort_error)
                        logger.error(
                            f"_multi_rank_sleep_wakeup: {abort_error}\n"
                            f"{traceback.format_exc()}")
                return abort_ranks

            def drain_acks(ranks: list[int],
                           phase: _SleepWakeupAction) -> list[dict]:
                nonlocal abort_incomplete
                received_acks = []
                if target_action == _SleepWakeupAction.WAKEUP and phase in (
                        _SleepWakeupAction.COMMIT,
                        _SleepWakeupAction.MATERIALIZE):
                    if not errors:
                        try:
                            already_materialized = (
                                phase == _SleepWakeupAction.COMMIT
                                and commit_msg.get("materialized", False))
                            return _wait_for_wakeup_commits(
                                sleep_wakeup_comm, ranks, op_id, phase,
                                time.monotonic() + _SLEEP_WAKEUP_ACK_TIMEOUT_S,
                                set()
                                if already_materialized else rebuilding_peers)
                        except Exception as exc:
                            errors.append(f"wake {phase.name} failed: {exc}")
                    return received_acks
                ack_deadline = time.monotonic() + _SLEEP_WAKEUP_ACK_TIMEOUT_S
                for src in ranks:
                    try:
                        ack = _recv_sleep_wakeup_ack_until(sleep_wakeup_comm,
                                                           src,
                                                           ack_deadline,
                                                           expected_op_id=op_id,
                                                           expected_phase=phase)
                    except Exception as exc:
                        if phase == _SleepWakeupAction.ABORT:
                            abort_incomplete = True
                        errors.append(
                            f"rank 0 failed to receive {phase} ACK from "
                            f"rank {src}: {exc}")
                        logger.error(
                            "_multi_rank_sleep_wakeup: failed to receive "
                            f"{phase} ACK from rank {src}\n{traceback.format_exc()}"
                        )
                        continue
                    received_acks.append(ack)
                    if ack.get("status") != "ok":
                        if phase == _SleepWakeupAction.ABORT:
                            abort_incomplete = True
                        errors.append(
                            ack.get("error")
                            or f"rank {src} returned unknown {phase} ACK")
                return received_acks

            def send_commits() -> list[int]:
                sent_ranks = []
                failed_ranks = []
                for dest in prepared_ranks:
                    try:
                        sleep_wakeup_comm.send(
                            commit_msg,
                            dest=dest,
                            tag=_SleepWakeupTag.ACTION,
                        )
                        sent_ranks.append(dest)
                    except Exception as exc:
                        commit_error = (
                            f"rank 0 failed to send '{action}' commit to "
                            f"rank {dest}: {exc}")
                        errors.append(commit_error)
                        failed_ranks.append(dest)
                        logger.error(
                            f"_multi_rank_sleep_wakeup: {commit_error}\n"
                            f"{traceback.format_exc()}")
                if failed_ranks and not materialize_started:
                    abort_ranks = send_abort("\n".join(errors),
                                             ranks=failed_ranks)
                    drain_acks(abort_ranks, _SleepWakeupAction.ABORT)
                return sent_ranks

            try:
                # Phase 1: prepare peers.  A prepared peer has reached the
                # control barrier and synchronized CUDA, but has not modified
                # VMM state yet.  This keeps send/local failures from leaving
                # a subset of ranks slept/woken while rank 0 did not commit.
                for dest in range(1, world_size):
                    try:
                        sleep_wakeup_comm.send(prepare_msg,
                                               dest=dest,
                                               tag=_SleepWakeupTag.ACTION)
                        prepared_ranks.append(dest)
                    except Exception as exc:
                        send_error = (
                            f"rank 0 failed to send '{action}' prepare to rank "
                            f"{dest}: {exc}")
                        errors.append(send_error)
                        logger.error(f"_multi_rank_sleep_wakeup: {send_error}\n"
                                     f"{traceback.format_exc()}")
                        abort_ranks = send_abort(send_error)
                        abort_sent = True
                        drain_acks(prepared_ranks, _SleepWakeupAction.PREPARE)
                        drain_acks(abort_ranks, _SleepWakeupAction.ABORT)
                        break

                if not errors:
                    prepare_acks = drain_acks(prepared_ranks,
                                              _SleepWakeupAction.PREPARE)
                    if not errors:
                        rebuilding_peers = {
                            rank
                            for rank, ack in zip(
                                prepared_ranks, prepare_acks, strict=True)
                            if ack.get("rebuilding_v2_kv", False)
                        }
                    has_mnnvl_resources = has_mnnvl_resources or any(
                        ack.get("has_mnnvl_resources", False)
                        for ack in prepare_acks)

                if not errors and action == _SleepWakeupAction.SLEEP:
                    self._validate_sleep_config(tags)
                    self._validate_memory_release(tags)

                if not errors and has_mnnvl_resources and action == _SleepWakeupAction.WAKEUP:
                    # Slow host/KV reconstruction must not consume a faster
                    # peer's bounded MNNVL handle-exchange budget.
                    materialize_msg = {
                        **commit_msg, "action": _SleepWakeupAction.MATERIALIZE
                    }
                    torch.cuda.synchronize()
                    materialize_started = True
                    local_commit_started = True
                    for dest in prepared_ranks:
                        sleep_wakeup_comm.send(materialize_msg,
                                               dest=dest,
                                               tag=_SleepWakeupTag.ACTION)
                    materialize_with_tag(*tags, resource=self.engine)
                    torch.cuda.synchronize()
                    drain_acks(prepared_ranks, _SleepWakeupAction.MATERIALIZE)
                    commit_msg["materialized"] = True

                if not errors:
                    # MNNVL resource hooks contain subgroup handle exchange,
                    # so peers must enter COMMIT before rank 0 executes them.
                    if has_mnnvl_resources:
                        # A failed MPI send has uncertain delivery, so any
                        # attempted COMMIT requires the bounded local phase.
                        commit_sent_early = bool(prepared_ranks)
                        commit_ranks = send_commits()

                if not errors or commit_sent_early:
                    torch.cuda.synchronize()
                    local_commit_started = True
                    if action == _SleepWakeupAction.SLEEP:
                        run_mnnvl = (getattr(
                            self.engine, "_run_mnnvl_checkpoint_resources",
                            None) if has_mnnvl_resources else None)
                        if run_mnnvl is not None:
                            run_mnnvl(target_action, tags)
                        self._invalidate_v1_prefix_cache_for_sleep(tags)
                        release_with_tag(*tags, resource=self.engine)
                        torch.cuda.synchronize()
                        gc.collect()
                        torch.cuda.empty_cache()
                    else:
                        if not commit_msg.get("materialized", False):
                            materialize_with_tag(*tags, resource=self.engine)
                            torch.cuda.synchronize()
                        run_mnnvl = (getattr(
                            self.engine, "_run_mnnvl_checkpoint_resources",
                            None) if has_mnnvl_resources else None)
                        if run_mnnvl is not None:
                            run_mnnvl(target_action, tags)
            except Exception as exc:
                if isinstance(
                        exc, MemoryReleaseAbortedError
                ) and not has_mnnvl_resources and not exc.reuse_state_changed:
                    local_commit_started = False
                local_error = (f"rank 0 '{action}' failed: {exc}\n"
                               f"{traceback.format_exc()}")
                logger.error(f"_multi_rank_sleep_wakeup: {local_error}")
            finally:
                if local_error:
                    errors.append(local_error)

                if commit_sent_early:
                    drain_acks(commit_ranks, _SleepWakeupAction.COMMIT)

                if (errors and prepared_ranks and not abort_sent
                        and not commit_sent_early and not materialize_started):
                    abort_ranks = send_abort("\n".join(errors))
                    drain_acks(abort_ranks, _SleepWakeupAction.ABORT)
                elif not errors and not commit_sent_early:
                    commit_ranks = send_commits()
                    drain_acks(commit_ranks, _SleepWakeupAction.COMMIT)

                if errors:
                    operation_error = RuntimeError(
                        f"{action}() failed on {len(errors)} rank(s):\n" +
                        "\n".join(errors))
                    if commit_sent_early or local_commit_started or abort_incomplete:
                        self._fail_stop_divergent_sleep_wakeup(operation_error)
                    raise operation_error

    def _fail_stop_divergent_sleep_wakeup(self, error: RuntimeError) -> None:
        """Stop every rank after a sleep/wakeup operation may have diverged."""
        from tensorrt_llm._torch.pyexecutor.hang_detector import \
            propagate_hard_kill

        self._set_fatal_error(error)
        if self.engine is not None:
            fail_transition = getattr(
                self.engine,
                "fail_sleep_wakeup_transition",
                None,
            )
            if fail_transition is not None:
                fail_transition()
            if getattr(self.engine, "_fatal_error", None) is None:
                self.engine._fatal_error = error
            self.engine.is_shutdown = True
        try:
            logger.critical("Distributed sleep/wakeup state may have diverged; "
                            f"hard-killing all ranks: {error}")
        finally:
            propagate_hard_kill()

    def get_memory_status(self) -> dict[str, object]:
        """Return the authoritative runtime-memory state for this worker."""
        self._check_sleep_wakeup_preconditions("get_memory_status")
        return self.engine.get_memory_status()

    def get_memory_report(self) -> list[dict]:
        """Explain where GPU memory is going, as JSON-compatible records.

        Built by the GPU memory monitor (``tensorrt_llm._torch.memory.monitor``)
        in every monitor mode, including ``off``. This worker's own report comes
        first. Under the MPI executor only rank 0 is asked; it adds the other
        ranks' reports in the monitor's full mode, and otherwise one record per
        rank saying they were not gathered. A report that could not be built
        has status ``unavailable`` and a reason.
        """
        from tensorrt_llm._torch.memory.monitor import current_rank
        from tensorrt_llm._torch.memory.monitor.providers import NOT_MONITORED
        from tensorrt_llm._torch.memory.monitor.triggers import (
            report_now, unavailable_report)

        dist = getattr(self.engine, "dist", None)
        rank = dist.rank if dist is not None else current_rank()
        token = getattr(self.engine, "_memory_monitor_token", None)
        if token is not None and not token.monitored:
            # Another executor in this process holds the monitor; a report
            # would describe that executor's memory.
            if dist is not None and rank == 0 and not getattr(
                    self.engine, "_disable_mpi", False):
                return [
                    unavailable_report(r, NOT_MONITORED)
                    for r in range(dist.world_size)
                ]
            return [unavailable_report(rank, NOT_MONITORED)]
        # Answered on an RPC thread, whose current device is not necessarily
        # the one this worker serves on; report_now selects it.
        own = report_now(tag="on_demand",
                         rank=rank,
                         force=True,
                         device_index=getattr(self.engine, "device_id", None),
                         save=False)
        if own is None:
            own = unavailable_report(
                rank, "the report could not be built; see this rank's log")
        reports = [own]
        gather = getattr(self.engine, "gather_memory_reports", None)
        if gather is not None:
            reports.extend(gather())
        return reports

    def _prepare_sleep_tags(
        self,
        tags: list[ExecutorMemoryType],
    ) -> list[ExecutorMemoryType]:
        get_status = getattr(self.engine, "get_memory_status", None)
        if get_status is None:
            return tags

        status = get_status()
        state = status["state"]
        parked_tags = {ExecutorMemoryType(tag) for tag in status["parked_tags"]}
        requested_tags = set(tags)
        if state == "running":
            return tags
        if state == "parked":
            if requested_tags.issubset(parked_tags):
                return []
            additional_tags = requested_tags - parked_tags
            raise RuntimeError(
                "Runtime memory is already parked; resume it before releasing "
                f"additional tags: {sorted(tag.value for tag in additional_tags)}"
            )
        raise RuntimeError(
            f"Cannot release runtime memory while state is '{state}'.")

    def _prepare_wakeup_tags(
        self,
        tags: list[ExecutorMemoryType],
    ) -> list[ExecutorMemoryType]:
        get_status = getattr(self.engine, "get_memory_status", None)
        if get_status is None:
            return tags

        status = get_status()
        state = status["state"]
        if state == "running":
            return []
        if state != "parked":
            raise RuntimeError(
                f"Cannot resume runtime memory while state is '{state}'.")

        parked_tags = {ExecutorMemoryType(tag) for tag in status["parked_tags"]}
        return [tag for tag in tags if tag in parked_tags]

    def sleep(self, sleep_tags: list[str]) -> None:
        """Release GPU memory for the specified memory type tags.

        Supports both single-rank (``world_size == 1``) and multi-rank
        (TP/PP > 1) MPI executor deployments.  For multi-rank, a lightweight
        control-listener thread on each non-rank-0 worker handles the local
        ``release_with_tag()`` call while rank-0 coordinates via a dedicated
        secondary MPI communicator.

        Uses ``PyExecutor.control_action()`` to drain in-flight requests and
        pause rank-0's event loop, matching the ``@control_action_decorator``
        behaviour used in the Ray executor.

        Releases runtime virtual-memory allocations and native KV cache V2
        pools registered under the active
        :class:`~tensorrt_llm.llmapi.llm_args.SleepConfig`. Components without
        tagged sleep support (e.g. ``LoadFormat.GMS``-managed weights) are
        skipped by ``release_with_tag``.

        Args:
            sleep_tags: List of
                :class:`~tensorrt_llm.llmapi.llm_args.ExecutorMemoryType`
                value strings (e.g. ``["kv_cache"]``).

        Returns:
            None. The call is synchronous; when it returns all requested
            tagged allocations have been released on every rank and request
            admission remains closed until ``wakeup()`` succeeds.

        Raises:
            ValueError: If the backend is not ``"pytorch"`` or
                ``sleep_config`` is not set.
        """
        self._check_sleep_wakeup_preconditions("sleep")

        from tensorrt_llm._torch.virtual_memory import (
            MemoryReleaseAbortedError, release_with_tag)

        tags = [ExecutorMemoryType(tag) for tag in sleep_tags]
        tags = self._prepare_sleep_tags(tags)
        if not tags:
            return
        self._validate_sleep_tags(tags)
        self._validate_sleep_config(tags)
        logger.info(f"Sleep: {tags}")
        self.engine.begin_sleep_transition(tags)
        local_mutation_started = False
        try:
            if self.llm_args.parallel_config.world_size > 1:
                self._multi_rank_sleep_wakeup("sleep", tags)
            else:
                with self.engine._sleep_wakeup_lock, self.engine.control_action(
                ):
                    torch.cuda.synchronize()
                    self._validate_sleep_config(tags)
                    self._validate_memory_release(tags)
                    local_mutation_started = True
                    self._invalidate_v1_prefix_cache_for_sleep(tags)
                    release_with_tag(*tags, resource=self.engine)
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
        except Exception as error:
            if local_mutation_started and not isinstance(
                    error, MemoryReleaseAbortedError):
                self.engine.fail_sleep_wakeup_transition()
            self.engine.abort_sleep_transition()
            raise
        try:
            self.engine.complete_sleep_transition()
        except Exception:
            self.engine.fail_sleep_wakeup_transition()
            raise

    def wakeup(self, wakeup_tags: list[str]) -> None:
        """Materialize GPU memory for the specified memory type tags.

        Supports both single-rank (``world_size == 1``) and multi-rank
        (TP/PP > 1) MPI executor deployments.  See :meth:`sleep` for details
        on supported allocations, backend prerequisites, and multi-rank
        coordination.

        Args:
            wakeup_tags: List of
                :class:`~tensorrt_llm.llmapi.llm_args.ExecutorMemoryType`
                value strings (e.g. ``["kv_cache"]``).

        Returns:
            None. The call is synchronous; when it returns all requested
            tagged allocations have been materialized on every rank.
            Request admission reopens once every tag from the corresponding
            sleep transition has been restored.

        Raises:
            ValueError: If the backend is not ``"pytorch"`` or
                ``sleep_config`` is not set.
        """
        self._check_sleep_wakeup_preconditions("wakeup")

        from tensorrt_llm._torch.virtual_memory import materialize_with_tag

        tags = [ExecutorMemoryType(tag) for tag in wakeup_tags]
        tags = self._prepare_wakeup_tags(tags)
        if not tags:
            return
        logger.info(f"Wakeup: {tags}")
        self.engine.begin_wakeup_transition(tags)
        local_mutation_started = False
        try:
            if self.llm_args.parallel_config.world_size > 1:
                self._multi_rank_sleep_wakeup("wakeup", tags)
            else:
                with self.engine._sleep_wakeup_lock, self.engine.control_action(
                ):
                    torch.cuda.synchronize()
                    local_mutation_started = True
                    materialize_with_tag(*tags, resource=self.engine)
                    torch.cuda.synchronize()
        except Exception:
            if local_mutation_started:
                self.engine.fail_sleep_wakeup_transition()
            self.engine.abort_wakeup_transition()
            raise
        try:
            self.engine.complete_wakeup_transition()
        except Exception:
            self.engine.fail_sleep_wakeup_transition()
            raise

    def shutdown(self):
        if self.doing_shutdown:
            return
        if not uses_collective_shutdown(getattr(self, "llm_args", None)):
            self._shutdown_rank_local()
            return
        self.doing_shutdown = True

        try:
            if self.engine is not None:
                engine = self.engine
                engine_shutdown_completed = bool(
                    getattr(self, "_engine_shutdown_completed", False))
                can_shutdown = getattr(engine, "can_shutdown", None)
                if can_shutdown is None:
                    can_shutdown = engine.can_enqueue_requests
                # PyExecutor separates leader-only shutdown publication from the
                # all-rank join/finalize path. Other backends retain their gate.
                # A retry must bypass that gate once shutdown already completed.
                if (engine_shutdown_completed
                        or getattr(engine, "shutdown_all_ranks", False)
                        or can_shutdown()):
                    shutdown_error = None
                    local_safe = engine_shutdown_completed
                    if not local_safe:
                        try:
                            engine.shutdown()
                            self._engine_shutdown_completed = True
                            local_safe = True
                        except BaseException as error:
                            shutdown_error = error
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
                    if shutdown_error is not None:
                        raise shutdown_error
                    self.engine = None
                    self._engine_shutdown_completed = False
        except BaseException:
            # Keep the engine reachable so a caller can retry a failed
            # collective terminal cleanup in this long-lived worker process.
            # Only an explicit call retries it; see __del__.
            self.doing_shutdown = False
            self._collective_shutdown_failed = True
            raise
        self._collective_shutdown_failed = False

    def _shutdown_rank_local(self):
        """Best-effort teardown for configurations without collective EP resources."""
        self.doing_shutdown = True

        if self.engine is not None:
            can_shutdown = getattr(self.engine, "can_shutdown", None)
            if can_shutdown is None:
                can_shutdown = self.engine.can_enqueue_requests
            if can_shutdown():
                self.engine.shutdown()
                if getattr(self.engine, "local_cleanup", None) is not None:
                    self.engine.local_cleanup()
                self.engine = None

    def get_disaggregated_params(self) -> dict:
        if self.engine is None or self.engine.kv_cache_transceiver is None:
            logger.warning("Engine or kv cache transceiver is not initialized")
            return {}
        return self.engine.kv_cache_transceiver.get_disaggregated_params()

    def get_cache_transceiver(self) -> Optional["KvCacheTransceiver"]:
        if self.engine is None:
            return None
        return self.engine.kv_cache_transceiver

    def get_data_transceiver_state(self) -> bytes:
        if self.engine is None or self.engine.kv_cache_transceiver is None:
            return b""
        return self.engine.kv_cache_transceiver.get_data_transceiver_state()

    def get_startup_metrics(self) -> dict:
        """Return rank-local startup metrics for the PyTorch backend."""
        if self.engine is None:
            return {}

        startup_metrics = {}
        executor_metrics = dict(getattr(self.engine, "metrics", {}))
        for model_engine_stage in ("initial_model_engine",
                                   "final_model_engine"):
            model_engine_metrics = executor_metrics.pop(model_engine_stage,
                                                        None)
            if model_engine_metrics is not None:
                startup_metrics[model_engine_stage] = dict(model_engine_metrics)
        startup_metrics["py_executor"] = executor_metrics

        # An executor without a model engine holds its loader itself.
        loader_owner = getattr(self.engine, "model_engine", self.engine)
        model_loader = getattr(loader_owner, "model_loader", None)
        if model_loader is not None:
            startup_metrics["model_loader"] = {
                **model_loader.metrics,
                **getattr(model_loader, "startup_metadata", {}),
            }

        draft_model_engine = getattr(self.engine, "draft_model_engine", None)
        draft_model_loader = getattr(draft_model_engine, "model_loader", None)
        if draft_model_loader is not None:
            startup_metrics["draft_model_loader"] = {
                **draft_model_loader.metrics,
                **getattr(draft_model_loader, "startup_metadata", {}),
            }

        return startup_metrics

    def get_engine_config(self) -> dict:
        """Return resolved model and KV-cache dtype metadata from the runtime."""
        model_engine = getattr(self.engine, "model_engine", None)
        model_config = getattr(getattr(model_engine, "model", None),
                               "model_config", None)
        if model_config is None:
            return {}

        from .._utils import torch_dtype_to_str
        dtype = model_config.torch_dtype
        pretrained_config = getattr(model_config, "pretrained_config", None)
        if dtype is None and pretrained_config is not None:
            dtype = pretrained_config.get_text_config().torch_dtype
        quant_config = getattr(model_config, "quant_config", None)
        kv_algo = getattr(quant_config, "kv_cache_quant_algo", None)
        quant_algo = getattr(quant_config, "quant_algo", None)
        return {
            "dtype": None if dtype is None else torch_dtype_to_str(dtype),
            "kv_cache_dtype": None if kv_algo is None else str(kv_algo),
            "quantization": None if quant_algo is None else str(quant_algo),
        }

    def start_engine_profile(self,
                             output_dir: Optional[str] = None,
                             num_steps: Optional[int] = None,
                             start_step: int = 0,
                             activities: Optional[List[str]] = None,
                             *,
                             with_stack: bool = False,
                             record_shapes: bool = True,
                             profile_memory: bool = False,
                             profile_prefix: Optional[str] = None) -> None:
        """Forward profiling request directly to the underlying PyExecutor engine.

        Unlike ``start_profile``, this method is never overridden by Ray
        ``WorkerExtension`` classes so ``LLM.start_profile`` and HTTP
        ``/start_profile`` keep a single consistent engine contract.
        """
        if self.engine is None:
            logger.warning(
                "start_profile called but engine is not initialized.")
            return
        start_fn = getattr(self.engine, "start_profile", None)
        if start_fn is None:
            logger.warning("Current engine does not support start_profile; "
                           "this API requires the PyTorch PyExecutor backend.")
            return
        start_fn(output_dir=output_dir,
                 num_steps=num_steps,
                 start_step=start_step,
                 activities=activities,
                 with_stack=with_stack,
                 record_shapes=record_shapes,
                 profile_memory=profile_memory,
                 profile_prefix=profile_prefix)

    def stop_engine_profile(self) -> None:
        """Forward stop_profile directly to the underlying PyExecutor engine."""
        if self.engine is None:
            logger.warning("stop_profile called but engine is not initialized.")
            return
        stop_fn = getattr(self.engine, "stop_profile", None)
        if stop_fn is None:
            logger.warning("Current engine does not support stop_profile; "
                           "this API requires the PyTorch PyExecutor backend.")
            return
        stop_fn()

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
        """Forward profiling request to the underlying PyExecutor engine."""
        self.start_engine_profile(output_dir=output_dir,
                                  num_steps=num_steps,
                                  start_step=start_step,
                                  activities=activities,
                                  with_stack=with_stack,
                                  record_shapes=record_shapes,
                                  profile_memory=profile_memory,
                                  profile_prefix=profile_prefix)

    def stop_profile(self) -> None:
        """Forward stop_profile request to the underlying PyExecutor engine."""
        self.stop_engine_profile()

    @staticmethod
    def _stats_serializer(stats) -> str:
        """Serialize named stats records, legacy tuples, or tagged per-rank rows."""
        # Per-rank path: stats is ("per_rank_dict", {..., "rank": N}).
        # Already serialized on the producing rank via allgather — just emit.
        if (isinstance(stats, tuple) and len(stats) == 2
                and stats[0] == "per_rank_dict"):
            return json.dumps(stats[1])
        # Attention-DP fanout rows are serialized when rank 0 appends them.
        if isinstance(stats, str):
            return stats

        entry = IterationStatsRecord.from_tuple(stats)
        return entry.to_json()

    @staticmethod
    def _kv_cache_capacity_serializer(capacity) -> str:
        return json.dumps(capacity)

    @staticmethod
    def _kv_cache_load_serializer(load) -> str:
        return json.dumps(load)

    # Define a Callable to serialize KV cache events
    @staticmethod
    def _kv_cache_events_serializer(events) -> str:
        from .._utils import KVCacheEventSerializer
        return json.dumps(KVCacheEventSerializer.serialize(events))

    def _retire_direct_client_ids(self, client_ids: Iterable[int]) -> None:
        """Remove finished direct-pushed client_ids from _client_id_to_request_id."""
        cids = list(client_ids)
        with self._results_lock:
            origins = getattr(self, "_wire_request_origins", None)
            for cid in cids:
                if self._client_id_to_request_id.pop(cid, None) is None:
                    if cid in self._direct_pending_register:
                        self._direct_early_retired.add(cid)
                if origins is not None:
                    origins.pop(cid, None)
        if getattr(self, "_serve_engine_wire_state_key", None) is not None:
            from .zmq_wire.worker_bridge import clear_client_wire_state

            for cid in cids:
                clear_client_wire_state(self, cid)

    def _pop_result(self, client_id: int) -> Optional[GenerationResult]:
        """Retire the result and return it, or None if another path already retired it."""
        lock = getattr(self, "_results_lock", None) or nullcontext()
        with lock:
            clients = getattr(self, "_streaming_clients", None)
            if clients is not None and is_wire_id(client_id):
                clients.discard(client_id)
            result = self._results.pop(client_id, None)
            self._client_id_to_request_id.pop(client_id, None)
            if origins := getattr(self, "_wire_request_origins", None):
                origins.pop(client_id, None)
            if external_tensor_clients := getattr(
                    self, "_wire_external_tensor_result_clients", None):
                external_tensor_clients.discard(client_id)
        if getattr(self, "_serve_engine_wire_state_key", None) is not None:
            from .zmq_wire.worker_bridge import clear_client_wire_state

            clear_client_wire_state(self, client_id)
        return result

    def _retire_and_abort_client(self, client_id: int) -> bool:
        """Atomically refuse, abort, and pop an active request under ``_results_lock``."""
        lock = getattr(self, "_results_lock", None) or nullcontext()
        with lock:
            if client_id not in self._results:
                return False
            if (refused := getattr(self, "_refused_client_ids",
                                   None)) is not None:
                refused.add(client_id)
            try:
                self.abort_request(client_id)
            except (RuntimeError, ValueError, OSError) as err:
                logger.warning(f"Failed aborting client_id {client_id}: {err}")
            self._pop_result(client_id)
            return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.shutdown()
        return exc_type is None or exc_type == self.WorkerExit

    def __del__(self):
        # Finalizers run at a different time on each rank, so they must not
        # retry a failed collective shutdown.
        if getattr(self, "_collective_shutdown_failed", False):
            return
        self.shutdown()


class AwaitResponseHelper:
    ''' Multiple-implementations for await_response for performance. '''

    class HandlerKind(enum.Enum):
        unknown = 0
        single_process_worker = 1
        ipc_batched = 2

    # TLLM_ENGINE_PROTO_MODE mode of the result queues. worker_main sets it when
    # it gives rank 0 the ZeroMQ IPC result queues; workers with other result
    # queues (RPC, Ray) keep "off".
    serve_engine_wire_mode = "off"

    def __init__(self, worker: "BaseWorker"):
        # TODO: make worker weakref
        self.worker = worker
        self.io_gate: Optional[Callable[[], None]] = None
        self.handler_kind: AwaitResponseHelper.HandlerKind = AwaitResponseHelper.HandlerKind.unknown
        self.enable_postprocprocess_parallel = self.worker.enable_postprocess_parallel
        # The error responses when submit request failed will be put here
        self.temp_error_responses = Queue()

    def _resolve_handler_kind(self) -> "AwaitResponseHelper.HandlerKind":
        """Determine (and memoise) which side of the IPC boundary we are on.

        Split out of ``responses_handler`` so the error path can ask the same
        question without having handled a response batch first — a crash
        during the very first ``await_responses`` leaves ``handler_kind``
        ``unknown`` otherwise.
        """
        HandlerKind = AwaitResponseHelper.HandlerKind

        if self.handler_kind is HandlerKind.unknown:
            has_ipc_queues = (self.worker.result_queue is not None
                              or self.worker.postproc_queues is not None
                              or self.worker.frontend_result_queues is not None)
            if not has_ipc_queues:
                logger_debug(f"creating await_response helper for Worker\n",
                             color="yellow")
                # When ExecutorBindingWorker is used in the main process
                # aka the single process mode
                self.handler_kind = HandlerKind.single_process_worker
            else:
                # The ExecutorBindingProxy is used
                logger_debug(f"creating await_response helper for IPC\n",
                             color="yellow")
                self.handler_kind = HandlerKind.ipc_batched
        return self.handler_kind

    def responses_handler(self, responses: List[tllm.Response]):
        HandlerKind = AwaitResponseHelper.HandlerKind

        self._resolve_handler_kind()

        match self.handler_kind:
            case HandlerKind.single_process_worker:
                return self.handle_for_worker(responses)
            case HandlerKind.ipc_batched:
                return self.handle_for_ipc_batched(responses)
            case _:
                raise NotImplementedError

    def process_responses(
            self, responses: List[tllm.Response]) -> List[tllm.Response]:
        """Filter empty engine responses, then append deferred submission errors."""
        responses = [response for response in responses if response is not None]

        # Drain with get_nowait(): this may run concurrently from the
        # ManagedThread and RPC fetch_responses(), and empty()+get() can
        # block forever if another consumer wins the race.
        while True:
            try:
                responses.append(self.temp_error_responses.get_nowait())
            except Empty:
                break

        return responses

    def process_and_handle_responses(
            self, responses: List[tllm.Response]) -> List[tllm.Response]:
        """Process engine responses and dispatch the client-visible results."""
        responses = self.process_responses(responses)
        with nvtx_range_debug(f"await_response-{len(responses)}",
                              color="red",
                              category="Worker"):
            self.responses_handler(responses)
        return responses

    def __call__(self, timeout: Optional[float] = None) -> bool:
        ''' This method should be called by a ManagedThread. '''
        timeout = timeout or 0.1
        try:
            responses = self.worker.engine.await_responses(
                timeout=datetime.timedelta(seconds=timeout))
        except Exception as e:
            # Defensive: with id=None, PyExecutor.await_responses routes
            # to _await_any_response, which does not raise on event-loop
            # crash — it returns [] silently and we detect the crash
            # via engine._event_loop_error after this block. But any
            # unexpected exception out of await_responses (e.g. from a
            # different engine implementation, or a future change to
            # _await_any_response) is also a clear signal to broadcast
            # and stop the thread.
            return self._broadcast_event_loop_error(e)
        if responses and (wait_for_io := self.io_gate) is not None:
            wait_for_io()
        self.process_and_handle_responses(responses)

        # Even when await_responses returned normally (e.g. via
        # _await_any_response, whose predicate already includes
        # is_shutdown but does not raise), an event-loop crash leaves
        # _event_loop_error stashed on the engine. Broadcast and stop the
        # thread in that case too — see nvbug 6038228.
        error = getattr(self.worker.engine, "_event_loop_error", None)
        if error is not None:
            # _broadcast_event_loop_error owns the delivery gate: it is the
            # only place that knows whether a client was actually woken.
            return self._broadcast_event_loop_error(error)
        return True

    def _broadcast_event_loop_error(self, error: BaseException) -> bool:
        """Wake every pending ``GenerationResult`` after an event-loop crash.

        Inject an ``ErrorResponse`` into every pending ``GenerationResult``
        queue so callers parked in ``queue.get()`` / ``aqueue.get()``
        (``LLM.generate``, ``generate_async`` + ``aresult``,
        ``trtllm-bench``) wake up with a meaningful error instead of
        hanging when the PyExecutor event loop dies.

        Returns ``False`` so the calling ``ManagedThread`` exits — there
        is no point polling a dead engine.

        Scope: single-process worker (the path that backs ``LLM.generate``
        and the bench async client). The classic IPC proxy tracks pending
        results on a different side of the boundary and would need a
        separate poison-pill on ``self.worker.result_queue``; that is left
        as a follow-up. RPC and Ray use the response stream in ``RpcWorkerMixin``.

        Because of that scope, this method also owns the rank-crash kill's
        delivery gate. The gate may only be set when a client verifiably
        woke: on ``ipc_batched`` the queues written below have no reader
        (responses travel via ``handle_for_ipc_batched``), so setting it
        there would stand the kill down while the peer ranks are still
        stranded — the case the kill exists for, in the default spawned-
        worker deployment. When delivery cannot be proven the gate stays
        clear and the kill fires, which is the safe direction: a spurious
        world-kill costs a traceback, a missed one costs the job.
        """
        error_msg = f"Event loop terminated with error: {error}"
        can_reach_client = (
            self._resolve_handler_kind()
            is AwaitResponseHelper.HandlerKind.single_process_worker)
        pending_client_ids = list(self.worker._results.keys())
        if not pending_client_ids:
            logger.error(
                f"Event-loop error with no pending results to wake: {error}")
            return False

        logger.error(
            f"Broadcasting event-loop error to {len(pending_client_ids)} "
            f"pending request(s): {error}")

        event_loop = None
        async_queues: List[_SyncQueue] = []
        # Counts queues a caller can actually read from. A _SyncQueue is only
        # readable once notify_many() has run, so those are counted there.
        woken = 0
        for client_id in pending_client_ids:
            try:
                queue = self.worker.return_queue(client_id)
            except KeyError:
                continue
            err_resp = ErrorResponse(
                client_id=client_id,
                error_msg=error_msg,
                request_id=client_id,
            )
            try:
                if isinstance(queue, _SyncQueue):
                    queue.put_nowait(err_resp)
                    async_queues.append(queue)
                    event_loop = event_loop or queue.loop
                else:
                    queue.put(err_resp)
                    woken += 1
            except Exception as put_error:
                logger.error(f"Failed to push ErrorResponse for client_id="
                             f"{client_id}: {put_error}")
                continue
            self.worker._pop_result(client_id)

        if async_queues:
            try:
                _SyncQueue.notify_many(event_loop, async_queues)
                woken += len(async_queues)
            except Exception as notify_error:
                logger.error(
                    f"Failed to notify async queues on event-loop error: "
                    f"{notify_error}")

        if woken and can_reach_client:
            # A client is now holding the real error, so the crash is
            # reportable without killing the world: a symmetric crash (every
            # rank raised the same deterministic error, nobody stranded) ends
            # in N tracebacks rather than in MPI_Abort replacing them with a
            # bare exit 137.
            delivered = getattr(self.worker.engine,
                                "_event_loop_error_delivered", None)
            if delivered is not None:
                delivered.set()
        elif not can_reach_client:
            logger.error(
                "Event-loop error broadcast cannot reach the client on the "
                "IPC/proxy path; leaving the rank-crash hard kill armed so "
                "peer ranks are not stranded.")

        return False

    def handle_for_worker(self, responses: List[tllm.Response]) -> None:
        ''' Return the responses to asyncio.event_loop. '''
        event_loop = None
        async_queues = []
        for response in responses:
            assert response is not None
            is_error = isinstance(response, ErrorResponse)
            if not is_error and _drop_refused_response(self.worker, response):
                continue
            queue = self.worker.return_queue(response.client_id)

            if not is_error and not response.has_error():
                response = _maybe_wrap_response(self.worker, response)

            # For AsyncQueue.sync_q, we will batch the events to avoid too many
            # event notifications, thus put without wait here.
            if isinstance(queue, _SyncQueue):
                global_tracer().log_instant("worker-rsp.put")
                queue.put_nowait(response)
                async_queues.append(queue)
                # all the loops are identical
                event_loop = event_loop or queue.loop
            else:
                queue.put(response)

            if (isinstance(response, ErrorResponse) or response.has_error()
                    or response.result.is_final):
                self.worker._pop_result(response.client_id)

        # Notify the events in bulk for performance.
        if async_queues:
            _SyncQueue.notify_many(event_loop, async_queues)

    def _forward_packed_updates(self, responses: Iterable,
                                batches: list[list[PostprocWorker.Input
                                                   | PackedPostprocDelivery]],
                                clients: StreamingClients) -> Iterable:
        """Keep fallback records in place relative to each lane's packed updates."""
        for response in responses:
            if not isinstance(response, PackedPostprocBucket):
                yield response
            elif (not self.worker._has_background_error()
                  and not self.worker._refused_client_ids
                  and not getattr(self.worker.postproc_queues[0], "relay", None)
                  and clients.accepts(response.metadata, response.lane,
                                      len(batches))):
                batches[response.lane].append(response.delivery)
            else:
                yield from response.delivery.responses()

    def handle_for_ipc_batched(self, responses: List[tllm.Response]) -> None:
        ''' Perform the IPC in batch explicitly. '''
        prepared_fallback: list[object] = []
        record_pickle_published: Optional[Callable[[object, Sequence[object]],
                                                   None]] = None
        if self.serve_engine_wire_mode != "off":
            from .zmq_wire.worker_bridge import (
                record_pickle_published_responses, worker_publish_responses)
            record_pickle_published = record_pickle_published_responses
            if worker_publish_responses(
                    self.worker,
                    responses,
                    mode=self.serve_engine_wire_mode,
                    enable_postproc=self.enable_postprocprocess_parallel,
                    fallback_responses_out=prepared_fallback):
                return
        postproc_batches = [
            []
            for _ in range(self.worker.postproc_config.num_postprocess_workers)
        ] if self.enable_postprocprocess_parallel else None
        postproc_retire_cids: Optional[List[List[int]]] = [
            []
            for _ in range(self.worker.postproc_config.num_postprocess_workers)
        ] if self.enable_postprocprocess_parallel and getattr(
            self.worker, "_offload_session_fatal_callback",
            None) is not None else None
        # Always allocate: even with postproc parallelism on, ErrorResponse
        # records bypass the postproc lane (see _send_rsp) and must be batched
        # here — consumers of result_queue under RPC/Ray expect lists, and a
        # bare ErrorResponse (a NamedTuple) would be splatted by extend().
        rsp_batch = []
        # Packed finals go after the rest of the drain. The engine hands its
        # responses over grouped by key and every packed batch has the same
        # key, so a batch can come before an earlier response of one of its
        # requests, which the proxy drops once it has seen the final.
        packed = []

        if prepared_fallback:
            for prepared_rsp in prepared_fallback:
                _send_rsp(self.worker,
                          prepared_rsp,
                          postproc_batches=postproc_batches,
                          postproc_retire_cids=postproc_retire_cids,
                          rsp_batch=rsp_batch)
        else:
            records = responses
            if postproc_batches and (clients := getattr(
                    self.worker, "_streaming_clients", None)) is not None:
                records = self._forward_packed_updates(responses,
                                                       postproc_batches,
                                                       clients)
            for response in records:
                if isinstance(response, PackedResponses):
                    packed.append(response)
                    continue

                if isinstance(response, ErrorResponse):
                    refused = getattr(self.worker, "_refused_client_ids", None)
                    if refused is not None and response.client_id in refused:
                        if not getattr(response, "should_abort", False):
                            refused.discard(response.client_id)
                        continue
                    if getattr(response, "should_abort", False):
                        if refused is not None:
                            refused.add(response.client_id)
                        with self.worker._results_lock:
                            backend_req_id = (
                                self.worker._client_id_to_request_id.get(
                                    response.client_id))
                        if backend_req_id is not None:
                            self.worker.abort_request(response.client_id)
                        elif (response.request_id is not None and getattr(
                                self.worker, "engine", None) is not None and
                              hasattr(self.worker.engine, "cancel_request")):
                            self.worker.engine.cancel_request(
                                response.request_id)
                        response = ErrorResponse(response.client_id,
                                                 response.error_msg,
                                                 response.request_id,
                                                 should_abort=False)
                elif _drop_refused_response(self.worker, response):
                    continue
                elif self.worker._has_background_error():
                    release_undelivered_response(response)
                    response = self.worker._create_error_response(response)
                elif response.has_error():
                    # Convert to ErrorResponse, because tllm.Response cannot be
                    # serialized when it has error.
                    response = ErrorResponse(response.client_id,
                                             response.error_msg,
                                             response.request_id)
                else:
                    response = _maybe_wrap_response(self.worker, response)

                _send_rsp(self.worker,
                          response,
                          postproc_batches=postproc_batches,
                          postproc_retire_cids=postproc_retire_cids,
                          rsp_batch=rsp_batch)

        for response in packed:
            # A packed batch has no client_id to shard by: the other ranks pack
            # only where the leader sends straight to the proxy (worker_main).
            assert (self.worker.frontend_result_queues is None
                    and postproc_batches is None)
            if self.worker._has_background_error():
                # As for an unpacked response, the queued error answers the
                # requests; the batch's finals are dropped with it.
                error = str(self.worker._error_queue.get_nowait())
                for client_id in response.client_ids:
                    request_id = self.worker._client_id_to_request_id.get(
                        client_id)
                    _send_rsp(self.worker,
                              ErrorResponse(client_id, error, request_id),
                              rsp_batch=rsp_batch)
                continue
            # Already in the proxy's form: see pack_final_responses.
            rsp_batch.append(response)
            for client_id in response.client_ids:
                self.worker._pop_result(client_id)

        if postproc_batches:
            pp_queues = self.worker.postproc_queues
            relay = (getattr(pp_queues[0], "relay", None)
                     if pp_queues else None)
            if relay is not None:
                relay.dispatch_batches(
                    self.worker,
                    postproc_batches,
                    rsp_batch,
                    release_response=release_undelivered_response,
                )
            elif postproc_retire_cids is not None:
                self._flush_postproc_batches(postproc_batches,
                                             postproc_retire_cids)
            else:
                for wid, batch in enumerate(postproc_batches):
                    if batch:
                        pp_queues[wid].put(batch)

        if rsp_batch:
            if (lanes := self.worker.frontend_result_queues) is not None:
                for frontend_id, sub_batch in enumerate(
                        bucket_responses_by_frontend(rsp_batch, len(lanes))):
                    if sub_batch:
                        lanes[frontend_id].put(sub_batch)
                        if record_pickle_published is not None:
                            record_pickle_published(self.worker, sub_batch)
            else:
                self.worker.result_queue.put(rsp_batch)
                if record_pickle_published is not None:
                    record_pickle_published(self.worker, rsp_batch)

    def _fail_offload_postproc_session(self, err: Exception) -> None:
        eng = getattr(self.worker, "engine", None)
        if eng is not None and getattr(eng, "_event_loop_error", None) is None:
            eng._event_loop_error = err
        cb = getattr(self.worker, "_offload_session_fatal_callback", None)
        if callable(cb):
            try:
                cb(err)
            except Exception:
                pass

    def _flush_postproc_batches(
        self,
        postproc_batches: List[List["PostprocWorker.Input"]],
        postproc_retire_cids: Optional[List[List[int]]],
    ) -> None:
        import math

        import zmq

        from ._offload_session import OFFLOAD_REMOTE_ZMQ_HWM

        def _retire_lane(wid: int) -> None:
            if postproc_retire_cids is None:
                return
            for cid in postproc_retire_cids[wid]:
                self.worker._pop_result(cid)
            postproc_retire_cids[wid].clear()

        offload_cb = getattr(self.worker, "_offload_session_fatal_callback",
                             None)
        non_empty = [(wid, batch) for wid, batch in enumerate(postproc_batches)
                     if batch]
        if not non_empty:
            return

        # Fast-path local/non-offload queues or test doubles without raw ZMQ sockets.
        can_fair_poll = (offload_cb is not None and all(
            hasattr(getattr(self.worker.postproc_queues[wid], "queue", None),
                    "_prepare_data") and getattr(
                        getattr(self.worker.postproc_queues[wid], "queue",
                                None), "socket", None) is not None
            for wid, _ in non_empty))
        if not can_fair_poll:
            for wid, batch in non_empty:
                try:
                    self.worker.postproc_queues[wid].put(batch)
                except Exception as exc:
                    if isinstance(exc, zmq.Again):
                        err = RuntimeError(
                            f"PostprocWorker {wid} feed-in send timed out: "
                            f"{exc}")
                        self._fail_offload_postproc_session(err)
                        raise err from exc
                    if offload_cb is not None:
                        self._fail_offload_postproc_session(exc)
                    raise
                _retire_lane(wid)
            return

        # Offload remote TCP feed-in: pre-serialize once, send immediately to
        # writable lanes so healthy lanes are not blocked behind a stalled peer,
        # then poll remaining unsent lanes together under one shared deadline.
        pending: dict[int, tuple[Any, bytes]] = {}
        tokens: dict[int, bytes] = {}
        # Only the GEN launcher installs remote postprocessing queues.
        worker = cast("GenerationExecutorWorker", self.worker)
        epoch = worker._offload_feedin_epoch

        def _send_lane(wid: int, raw_q: Any, data: bytes) -> None:
            with worker._offload_feedin_lock:
                receipts = worker._offload_feedin_pending[wid]
                if (epoch != worker._offload_feedin_epoch
                        or worker._offload_feedin_owner_fds[wid] is None):
                    raise RuntimeError(
                        f"PostprocWorker {wid} feed-in is not ready")
                if len(receipts) >= OFFLOAD_REMOTE_ZMQ_HWM:
                    raise RuntimeError(
                        f"PostprocWorker {wid} feed-in ACK backlog exceeded")
                raw_q._send_data(data, flags=zmq.NOBLOCK)
                retire = (postproc_retire_cids[wid]
                          if postproc_retire_cids is not None else [])
                receipts.append((tokens[wid], time.monotonic() + 5.0, retire))
            del pending[wid]

        for wid, batch in non_empty:
            raw_q: Any = getattr(self.worker.postproc_queues[wid], "queue",
                                 None)
            assert raw_q is not None
            try:
                raw_q.setup_lazily()
                raw_q._check_thread_safety()
                tokens[wid] = os.urandom(16)
                data = raw_q._prepare_data((epoch, tokens[wid], batch))
            except Exception as exc:
                self._fail_offload_postproc_session(exc)
                raise
            pending[wid] = (raw_q, data)

        # First non-blocking sweep across all lanes.
        for wid in list(pending):
            raw_q, data = pending[wid]
            try:
                _send_lane(wid, raw_q, data)
            except zmq.Again:
                pass
            except Exception as exc:
                self._fail_offload_postproc_session(exc)
                raise

        if not pending:
            return

        deadline = time.monotonic() + 5.0
        while pending:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            poller = zmq.Poller()
            sock_to_wid: dict[zmq.Socket, int] = {}
            for wid, (raw_q, _data) in pending.items():
                poller.register(raw_q.socket, zmq.POLLOUT)
                sock_to_wid[raw_q.socket] = wid
            events = dict(
                poller.poll(timeout=max(1, int(math.ceil(rem * 1000)))))
            if not events:
                break
            for sock, mask in events.items():
                if not (mask & zmq.POLLOUT):
                    continue
                wid = sock_to_wid[sock]
                entry = pending.get(wid)
                if entry is None:
                    continue
                raw_q, data = entry
                try:
                    _send_lane(wid, raw_q, data)
                except zmq.Again:
                    pass
                except Exception as exc:
                    self._fail_offload_postproc_session(exc)
                    raise

        if pending:
            stalled = sorted(pending)
            err = RuntimeError(
                f"PostprocWorker {stalled} feed-in send timed out")
            self._fail_offload_postproc_session(err)
            raise err


def pack_final_responses(
        responses: Iterable[tuple[int, Any]]) -> list[tuple[int, Any]]:
    """Pickle a rank's prefill-only final responses in the form the leader sends to the proxy.

    The leader then forwards them without loading them. Only the final response
    of a request that ended after its context pass is packed. Every other
    response stays as it is, and so do those the leader has to finish itself:
    one that carries an error, one of a request that asked for perf metrics,
    and one that holds what prompt logprobs are computed from, which is the
    context logits or the rows the executor reduced them to.
    """
    kept, packed, client_ids = [], [], []
    for item in responses:
        response = item[1]
        result = getattr(response, "result", None)
        if (result is None or not result.is_final
                or not result.ends_after_context or result.return_perf_metrics
                or result.context_logits is not None
                or result.context_prompt_logprob_rows is not None):
            kept.append(item)
            continue
        packed.append(response)
        client_ids.append(response.client_id)
    if packed:
        # The key only has to differ from every request id.
        kept.append((-1, PackedResponses(client_ids, pickle.dumps(packed))))
    return kept


def _get_params_for_first_rsp(
    worker, client_id
) -> Tuple[Optional[SamplingParams], Optional[PostprocParams],
           Optional["DisaggregatedParams"]]:
    res = worker._results.get(client_id, None)
    assert res is not None
    if not res._params_transmitted:
        res._params_transmitted = True
        disaggregated_params = res.disaggregated_params
        embeds = getattr(getattr(res, "_generation_request", None),
                         "prompt_embeds", None)
        if (embeds is not None and disaggregated_params is not None
                and disaggregated_params.request_type == "context_only"):
            # Postproc records have no request to read the identity from.
            disaggregated_params = dataclasses.replace(
                disaggregated_params, prompt_embeds=embeds.identity_only())
        return res.sampling_params, res.postproc_params, disaggregated_params
    return None, None, None


class IncompleteContextLogitsError(RuntimeError):
    """Context logits do not cover the whole prompt, so prompt logprobs cannot be aligned."""


def _compute_pytorch_prompt_logprobs(
        generation_result: GenerationResult,
        response: LlmResponse) -> Optional[LogProbsResult]:
    """Compute prompt logprobs for PyTorch backend (cached when streaming) """
    logprob_params = generation_result._logprob_params  # should be present and non None
    assert logprob_params is not None
    if generation_result._streaming:
        cached = getattr(generation_result, '_cached_prompt_logprobs', None)
        if cached is not None:
            return LogProbsResult(prompt=cached)
    context_logits = response.result.context_logits
    compact_rows = response.result.context_prompt_logprob_rows
    result = response.result.get_result()
    assert result is not None, "result must not be None when prompt_logprobs is requested."
    if (context_logits is None and compact_rows is None
            and result.is_sequence_final and result.finish_reasons
            and all(reason == tllm.FinishReason.CANCELLED
                    for reason in result.finish_reasons)):
        # Cancellation before execution has no prompt logits to report. Keep
        # cached streaming logprobs above, but do not invent them for queued work.
        return None
    assert context_logits is not None or compact_rows is not None, \
        "context_logits must not be None when prompt_logprobs is requested."
    # Single element list
    first_generation_token = result.output_token_ids[0][:1]
    assert first_generation_token, "first generation token must not be empty when prompt_logprobs is requested."
    # Pass prompt_token_ids with an offset of 1 for correct mapping to the context logits
    prompt_token_ids = generation_result._generation_request.prompt_token_ids[
        1:] + first_generation_token

    if compact_rows is not None:
        rows = torch.cat(compact_rows)
        if rows.shape[0] + 1 != len(prompt_token_ids):
            # Row t scores prompt token t + 1; a reused KV cache prefix produces
            # no rows, so the remaining rows cannot be aligned with the prompt.
            raise IncompleteContextLogitsError(
                f"prompt logprobs need context logits for all "
                f"{len(prompt_token_ids)} prompt tokens, got {rows.shape[0] + 1} "
                "(a reused KV cache prefix is not rescored; if using the legacy "
                "V1 KV cache manager, set kv_cache_config.enable_block_reuse=False "
                "or kv_cache_config.use_kv_cache_manager_v2=True)")
        tail = response.result.context_prompt_last_logprobs
        assert tail is not None, "Completed prompt must retain its last prediction row"
        # The executor already normalized the last row on the logits' device,
        # matching the other rows; normalizing it again on the host would not.
        rows = torch.cat([
            rows,
            reduce_prompt_logprobs(tail,
                                   first_generation_token,
                                   logprob_params.prompt_logprobs,
                                   normalized=True)
        ])
        logprobs_result = LogProbsResult(prompt=prompt_logprobs_from_reduced(
            rows, prompt_token_ids, logprob_params.prompt_logprobs,
            logprob_params.prompt_logprobs_simple_format))
        if generation_result._streaming:
            generation_result._cached_prompt_logprobs = logprobs_result.prompt
            setattr(generation_result, "_cached_prompt_logprobs_first_token",
                    int(first_generation_token[0]))
        return logprobs_result

    logprobs_result = compute_prompt_logprobs(
        logprob_params.prompt_logprobs,
        context_logits,
        prompt_token_ids,
        simple_prompt_logprobs=logprob_params.prompt_logprobs_simple_format,
    )
    if generation_result._streaming:
        generation_result._cached_prompt_logprobs = logprobs_result.prompt
        setattr(generation_result, "_cached_prompt_logprobs_first_token",
                int(first_generation_token[0]))

    return logprobs_result


def _get_logprobs(worker, response: LlmResponse) -> Optional[LogProbsResult]:
    """Compute prompt logprobs; generation logprobs come from the sampler."""
    generation_result = worker._results.get(response.client_id)
    if not generation_result:
        return None

    logprob_params = getattr(generation_result, "_logprob_params", None)
    logprobs_result = None
    if logprob_params:
        if logprob_params.prompt_logprobs is not None:
            logprobs_result = _compute_pytorch_prompt_logprobs(
                generation_result, response)
            if logprob_params.drop_context_logits:
                response.clear_context_logits()

    if response.result.is_final:
        generation_result.clear_logprob_params()
    return logprobs_result


def _uses_direct_postproc(worker: BaseWorker, client_id: int) -> bool:
    return (getattr(worker, "_direct_postproc_enabled", False)
            and get_frontend_id(client_id) > 0)


def _send_submit_error(worker: BaseWorker, response: ErrorResponse) -> None:
    """A granted request needs a PPW acknowledgement even if GEN rejects it."""
    helper = worker._await_response_helper
    if not _uses_direct_postproc(worker, response.client_id):
        helper.temp_error_responses.put(response)
        return

    try:
        worker.engine._send_direct_submit_error(response)
    except Exception as exc:
        # The feed-in queue cannot confirm delivery to the registered PPW.
        helper._fail_offload_postproc_session(exc)
        raise


def _send_rsp_to_postproc(
        worker, response: Union[tllm.Response, ResponseWrapper, ErrorResponse],
        postproc_batches: Optional[List[List["PostprocWorker.Input"]]]):
    """Shard a raw response to the postproc workers (batched or direct put)."""
    result = worker._results.get(response.client_id, None)
    sampling_params = None
    if result is None and isinstance(response, ErrorResponse):
        # The error of a request that registered no result, such as one its
        # submit rejected: the postproc worker passes an ErrorResponse through
        # to the proxy without reading any parameters.
        inp = PostprocWorker.Input(response)
    else:
        sampling_params, postproc_params, disaggregated_params = (
            _get_params_for_first_rsp(worker, response.client_id))
        # A streaming request can finish in its first response. _get_logprobs
        # already cleared that result's temporary logprob parameters.
        if (sampling_params is not None and
            (clients := getattr(worker, "_streaming_clients", None)) is not None
                and type(response) is LlmResponse
                and response.result is not None and not response.result.is_final
                and response.client_id is not None and result._streaming
                and result._logprob_params is None
                and not sampling_params.return_perf_metrics
                and is_wire_id(response.client_id)):
            clients.add(response.client_id)
        if (sampling_params is not None
                and not isinstance(response, ErrorResponse)
                and is_llm_response(response)
                and not response.has_error() and getattr(
                    response.result, "mm_embedding_handles", None) is not None
                and result._multimodal_hashes is not None):
            disaggregated_params = dataclasses.replace(
                disaggregated_params or DisaggregatedParams(),
                multimodal_hashes=result._multimodal_hashes)
        inp = PostprocWorker.Input(
            response,
            # sampling_params is necessary for creating fake GenerationResult
            # instances in the postproc processes. They are for incremental
            # detokenize. They should be transmitted only once for each
            # Request.
            sampling_params=sampling_params,
            postproc_params=postproc_params,
            disaggregated_params=disaggregated_params,
            streaming=result._streaming)

    # Group the responses into buckets for the postprocessing steps.
    # Bucketing is used instead of random dispatching because the
    # incremental detokenization during postprocessing relies on the
    # prior CompletionOutput of a given request.
    n_workers = worker.postproc_config.num_postprocess_workers
    pp_queues = worker.postproc_queues
    relay = getattr(pp_queues[0], "relay", None) if pp_queues else None
    if relay is not None:
        if result is not None:
            stored_lane = getattr(result, "_postproc_lane", None)
            if stored_lane is not None:
                pid = stored_lane
            elif sampling_params is not None:
                pid = relay.pick_lane(response.client_id)
                result._postproc_lane = pid
            else:
                pid = postproc_lane(response.client_id, n_workers)
        else:
            pid = relay.pick_lane(response.client_id)
    else:
        pid = postproc_lane(response.client_id, n_workers)

    if postproc_batches is None:
        worker.postproc_queues[pid].put(inp)
    else:
        postproc_batches[pid].append(inp)


def _send_rsp(
        worker,
        response: Union[tllm.Response, ResponseWrapper, ErrorResponse],
        postproc_batches: Optional[List[List["PostprocWorker.Input"]]] = None,
        rsp_batch: Optional[List[tllm.Response]] = None,
        postproc_retire_cids: Optional[List[List[int]]] = None):
    # if postproc_batches is set, append to batch instead of putting to IpcQueue

    # Postprocess parallelism takes priority over the direct result routes:
    # under RPC/Ray orchestration the worker holds a result_queue (the RPC
    # response stream feed) AND postproc input queues at the same time, and
    # raw responses must go to the postproc workers first — their finished
    # Output records re-enter the result_queue via the collector thread
    # (see RpcWorkerMixin.init_postproc_workers). ErrorResponse records are
    # exempt when a direct route exists: they ride the result queue, whose
    # proxy demux terminates on them. Without one, a postproc worker passes
    # them on to the proxy as they are. Note the direct route can overtake
    # earlier responses of the same client still queued for postproc; the
    # proxy pops the record on the error, so a trailing Output may log a
    # benign "unknown client_id" warning.
    _error_with_direct_route = (isinstance(response, ErrorResponse)
                                and (worker.frontend_result_queues is not None
                                     or worker.result_queue is not None))
    deferred_postproc_lane: Optional[int] = None
    if postproc_batches is not None and not _error_with_direct_route:
        _send_rsp_to_postproc(worker, response, postproc_batches)
        if postproc_retire_cids is not None:
            deferred_postproc_lane = postproc_lane(
                response.client_id,
                worker.postproc_config.num_postprocess_workers)
    elif worker.frontend_result_queues is not None:
        # Route to the origin frontend's result lane; None/out-of-range ids
        # fall back to lane 0 (see frontend_lane_index).
        if rsp_batch is not None:
            rsp_batch.append(response)
        else:
            lanes = worker.frontend_result_queues
            lanes[frontend_lane_index(response.client_id,
                                      len(lanes))].put(response)
    elif worker.result_queue is not None:
        if rsp_batch is not None:
            rsp_batch.append(response)
        else:
            worker.result_queue.put(response)
    else:
        _send_rsp_to_postproc(worker, response, None)

    # Eliminate the finished GenerationRequest instances timely, which may
    # take considerable memory. Remote feed-in defers retirement until
    # the postprocessing worker acknowledges the batch.
    should_retire = False
    if is_llm_response(response):
        if response.has_error() or response.result.is_final:
            should_retire = True
    elif isinstance(response, ErrorResponse):
        should_retire = True
    else:
        raise ValueError(f"Unknown response type: {response}")

    if should_retire:
        if deferred_postproc_lane is not None and postproc_retire_cids is not None:
            postproc_retire_cids[deferred_postproc_lane].append(
                response.client_id)
        else:
            worker._pop_result(response.client_id)


def _drop_refused_response(worker, response: LlmResponse) -> bool:
    """Whether ``response`` belongs to a request already answered with an error.

    Such a request was aborted, so the engine may still emit steps that were in
    flight and a final cancellation; the client must see none of them.
    """
    if response.client_id not in worker._refused_client_ids:
        return False
    if response.has_error() or response.result.is_final:
        worker._refused_client_ids.discard(response.client_id)
    release_undelivered_response(response)
    return True


# What a lookup in ``BaseWorker._results`` yields for a request that is not
# stored there; a request stored without a result yields None.
_UNTRACKED = object()


def _maybe_wrap_response(
    worker, response: LlmResponse
) -> Union[LlmResponse, ResponseWrapper, ErrorResponse]:

    try:
        logprobs_result = _get_logprobs(worker, response)
    except IncompleteContextLogitsError as error:
        # Fail only this request, and stop the engine generating for a client
        # that has already been answered.
        if not response.result.is_final:
            worker._refused_client_ids.add(response.client_id)
            worker.abort_request(response.client_id)
        return ErrorResponse(response.client_id, str(error),
                             response.request_id)
    # Reading perf metrics deserializes the whole result, and the executor fills
    # them only for requests that asked. A request stored without a result did
    # not ask (see BaseWorker.submit); an untracked request is always read.
    generation_result = worker._results.get(response.client_id, _UNTRACKED)
    req_perf_metrics = None
    if (generation_result is _UNTRACKED
            or (generation_result is not None
                and generation_result.sampling_params.return_perf_metrics)):
        req_perf_metrics = get_metrics_dict(response)
    if logprobs_result or req_perf_metrics:
        response = ResponseWrapper(response, logprobs_result, req_perf_metrics)
    return response
