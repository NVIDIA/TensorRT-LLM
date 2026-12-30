# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import atexit
import faulthandler
import json
import multiprocessing
import os
import platform
import signal
import traceback
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from queue import Empty, Queue
from typing import (TYPE_CHECKING, AsyncIterable, Callable, Dict, Generator,
                    List, Optional, Union)

import numpy as np
import torch

from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
from tensorrt_llm.kv_hints import KvHintsInput
from tensorrt_llm.logger import logger, set_level

from ..._errors import ConfigInputError
from ..._utils import mpi_world_size, normalize_disagg_role
from ...conversation_params import ConversationParams
from ...disaggregated_params import DisaggregatedParams
from ...executor.mpi_session import (MpiSession, external_mpi_comm_available,
                                     need_spawn_mpi_workers)
from ...executor.request import (DEFAULT_REQUEST_PRIORITY, GenerationRequest,
                                 LoRARequest, PostprocParams,
                                 PromptAdapterRequest)
from ...executor.utils import (PostprocWorkerConfig, ProcessPoolExecutorSession,
                               RequestError)
from ...sampling_params import LogprobParams, SamplingParams
from ...scheduling_params import SchedulingParams
from ..llm_args import BaseLlmArgs, TorchLlmArgs
from ..llm_utils import KvCacheRetentionConfig
from ..tokenizer import TokenizerBase
from ..utils import (enable_llm_debug, enable_worker_single_process_for_tp1,
                     logger_debug, print_colored)
from .result import GenerationResult, IterationResult

if TYPE_CHECKING:
    from ..._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
    from ...executor.worker import GenerationExecutorWorker
    from .grpc_proxy import GenerationExecutorGrpcProxy
    from .proxy import GenerationExecutorProxy

__all__ = [
    "GenerationExecutor",
    "CppExecutorError",
]

if enable_llm_debug():
    # Mainly enable more detailed logging from cpp runtime.
    set_level("info")


async def empty_async_iterable() -> AsyncIterable:
    if False:  # ensures the function remains an async generator
        yield


class CppExecutorError(RuntimeError):

    def __init__(self, message: Optional[str] = None):
        self.message = message
        self.stack_trace = traceback.format_exc()
        super().__init__(message)

    def __str__(self):
        return f"{self.message}\nStack trace:\n{self.stack_trace}"


_EXECUTOR_ATEXIT_RUNNING: bool = False


def _atexit_shutdown_executor(
    ref: weakref.ReferenceType["GenerationExecutor"],
    finalizer: Callable[["GenerationExecutor"], None],
) -> None:
    global _EXECUTOR_ATEXIT_RUNNING
    _EXECUTOR_ATEXIT_RUNNING = True
    obj = ref()
    if obj is not None:
        finalizer(obj)


class GenerationExecutor(ABC):
    is_external_grpc_engine: bool = False

    def __init__(self,
                 num_postprocess_workers: int = 0,
                 postprocess_tokenizer_dir: Optional[str] = None,
                 is_llm_executor: Optional[bool] = None):
        self.postproc_config = PostprocWorkerConfig(
            num_postprocess_workers=num_postprocess_workers,
            postprocess_tokenizer_dir=postprocess_tokenizer_dir)

        atexit.register(_atexit_shutdown_executor, weakref.ref(self),
                        type(self).shutdown)

        # This is used to capture the exceptions from the threads.
        self._error_queue = Queue()

        # A flag to avoid calling shutdown() recursively. This happens when the background threads raise errors.
        self.doing_shutdown = False

        # Tracks unrecoverable engine errors (e.g. CUDA OOM crash).
        # Once set, health checks return unhealthy and shutdown is initiated.
        self._fatal_error: Optional[BaseException] = None

        self._last_client_id: int = 1
        # Workers store None when the proxy owns the result.
        self._results: dict[int, GenerationResult | None] = {}

        # whether it's the executor instance of LLM API
        self._is_llm_executor = is_llm_executor
        self._iter_kv_events_result: IterationResult | None = None
        self._iter_stats_result: IterationResult | None = None

    @abstractmethod
    def submit(self, request: GenerationRequest) -> GenerationResult:
        pass

    @abstractmethod
    def abort_request(self, request_id: int) -> None:
        pass

    def generate_async(
        self,
        prompt_token_ids: List[int],
        sampling_params: SamplingParams,
        lora_request: Optional[LoRARequest] = None,
        prompt_adapter_request: Optional[PromptAdapterRequest] = None,
        streaming: bool = False,
        kv_cache_retention_config: Optional[KvCacheRetentionConfig] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
        trace_headers: Optional[Mapping[str, str]] = None,
        postproc_params: Optional[PostprocParams] = None,
        multimodal_params: Optional[MultimodalParams] = None,
        scheduling_params: Optional[SchedulingParams] = None,
        conversation_params: Optional[ConversationParams] = None,
        cache_salt: Optional[str] = None,
        arrival_time: Optional[float] = None,
        encoder_input_token_ids: Optional[Union[torch.Tensor, np.ndarray,
                                                list]] = None,
        priority: float = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[KvHintsInput] = None,
        prompt_embeds: Optional[PromptEmbeds] = None,
        keep_prompt_int32: bool = False,
    ) -> GenerationResult:
        """Generate output for the given prompt token ids in the asynchronous mode.
        Asynchronous generation accepts single prompt only.

        ``keep_prompt_int32`` is internal. trtllm-serve sets it for a
        context-only base64 relay. The request then holds its prompt as int32
        bytes, 4 bytes per token, from submission until it is freed. Like any
        request, it keeps the caller's list too, which must not be edited in
        place once submitted.

        ``prompt_adapter_request`` is deprecated. Prompt adapters are unsupported;
        omit this argument or pass None.

        ``prompt_embeds`` is internal: only ``LLM`` builds it (``build_prompt_embeds``),
        and its digest is trusted as the KV cache identity.
        """
        assert isinstance(prompt_token_ids, np.ndarray) or isinstance(
            prompt_token_ids[0], int)
        assert isinstance(sampling_params, SamplingParams)

        self._maybe_initialize_iteration_results()

        if postproc_params:
            postproc_params.postproc_args.num_prompt_tokens = len(
                prompt_token_ids)
        request = GenerationRequest(
            prompt_token_ids,
            sampling_params=sampling_params,
            postproc_params=postproc_params,
            lora_request=lora_request,
            prompt_adapter_request=prompt_adapter_request,
            streaming=streaming,
            kv_cache_retention_config=kv_cache_retention_config,
            disaggregated_params=disaggregated_params,
            trace_headers=trace_headers,
            multimodal_params=multimodal_params,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            cache_salt=cache_salt,
            arrival_time=arrival_time,
            encoder_input_token_ids=encoder_input_token_ids,
            priority=priority,
            kv_hints=kv_hints,
            prompt_embeds=prompt_embeds,
            keep_prompt_int32=keep_prompt_int32)
        result = self.submit(request)
        # release memory in time
        if hasattr(request, "multimodal_params"):
            del request.multimodal_params
        if prompt_embeds is not None:
            # The worker holds the submitted rows; the client keeps the identity.
            request.prompt_embeds = prompt_embeds.identity_only()
        return result

    def generate(
        self,
        prompt_token_ids: Union[List[int], List[List[int]]],
        sampling_params: Union[SamplingParams, List[SamplingParams]],
        lora_request: Optional[Union[LoRARequest, List[LoRARequest]]] = None,
        prompt_adapter_request: Optional[Union[
            PromptAdapterRequest, List[PromptAdapterRequest]]] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
        conversation_params: Optional[ConversationParams] = None,
        cache_salt: Optional[Union[str, List[Optional[str]]]] = None,
    ) -> Union[GenerationResult, List[GenerationResult]]:
        """Generate output for the given prompt token ids in the synchronous mode.
        Synchronous generation accepts either single prompt or batched prompts.

        ``prompt_adapter_request`` is deprecated. Prompt adapters are unsupported;
        omit this argument or pass None.
        """
        unbatched = isinstance(prompt_token_ids[0], int)

        if unbatched:
            prompt_token_ids = [prompt_token_ids]

        futures = []
        for i, p in enumerate(prompt_token_ids):
            if isinstance(sampling_params, list):
                sp = sampling_params[i]
            else:
                sp = sampling_params
            if isinstance(lora_request, list):
                lora_req = lora_request[i]
            else:
                lora_req = lora_request
            if isinstance(prompt_adapter_request, list):
                pa_req = prompt_adapter_request[i]
            else:
                pa_req = prompt_adapter_request
            cs = cache_salt[i] if isinstance(cache_salt, list) else cache_salt
            future = self.generate_async(
                p,
                sampling_params=sp,
                lora_request=lora_req,
                prompt_adapter_request=pa_req,
                streaming=False,
                disaggregated_params=disaggregated_params,
                conversation_params=conversation_params,
                cache_salt=cs)
            futures.append(future)

        for future in futures:
            future.result()

        if unbatched:
            futures = futures[0]

        return futures

    def _get_next_client_id(self) -> int:
        # (self._last_client_id + 1) % UINT64_MAX
        self._last_client_id = (self._last_client_id + 1) & ((1 << 64) - 1)
        return self._last_client_id

    def _get_logprob_params(
            self, request: GenerationRequest) -> Optional[LogprobParams]:
        """Store fields needed to compute prompt logprobs from context logits."""
        logprob_params = None
        if request.sampling_params.prompt_logprobs is not None:
            logprob_params = LogprobParams(
                prompt_logprobs=request.sampling_params.prompt_logprobs,
                # drop logits if users didn't explicitly ask for it, or if it's using PostProcess flow
                drop_context_logits=(
                    not request.sampling_params.return_context_logits)
                or self.postproc_config.num_postprocess_workers > 0,
                prompt_logprobs_simple_format=request.sampling_params.
                prompt_logprobs_simple_format)

        return logprob_params

    def _maybe_initialize_iteration_results(self):
        if self._is_llm_executor:
            if self._iter_stats_result is None:
                # singleton to store cpp runtime stats
                self._iter_stats_result = IterationResult()
            else:
                # expect more engine stats whenever new prompts are submitted
                self._iter_stats_result.mark_undone()

            if self._iter_kv_events_result is None:
                self._iter_kv_events_result = IterationResult()
            else:
                self._iter_kv_events_result.mark_undone()

    def _handle_background_error(self, error: Optional[Exception | str] = None):
        """ Process the errors from the threads or processes.
        NOTE: This should be called in the main thread.
        """
        if error is not None:
            # For details please refer to the comment of `GenerationResult.error`

            if isinstance(error, RequestError):
                # A per-request error, can be captured and ignored
                if enable_llm_debug():
                    print_colored(f"Got per-request error: {repr(error)}\n",
                                  "red")
            elif isinstance(error, str):
                # A per-request error, can be captured and ignored
                if enable_llm_debug():
                    print_colored(f"Got per-request error: {repr(error)}\n",
                                  "red")
                    print_colored(str(traceback.extract_stack()) + "\n", "red")
                error = RequestError(error)
            else:
                # Serious error from background thread or process
                if not isinstance(error, BaseException):
                    error = RuntimeError(repr(error))
                if enable_llm_debug():
                    print_colored(
                        f"Got background error: {repr(error)}, will shutdown the LLM instance\n",
                        "red")
                self._set_fatal_error(error)
                self.shutdown()
            raise error

        # Called once per streamed response: skip the get_nowait() raise/catch
        # of Empty in the common no-error case. An error enqueued concurrently
        # is picked up on the next call.
        error_queue = getattr(self, "_error_queue", None)
        if error_queue is None or error_queue.empty():
            return

        # Drain the first error from the queue using get_nowait() to
        # avoid blocking if another thread consumed the item between
        # the empty() check and the get() call.  Per-request errors
        # (str / RequestError) are re-raised without marking the executor
        # fatal; only system-level errors trigger shutdown.
        try:
            e = self._error_queue.get_nowait()
            self._error_queue.task_done()
            if isinstance(e, str):
                e = RequestError(e)
            elif not isinstance(e, BaseException):
                e = RuntimeError(repr(e))
            if not isinstance(e, RequestError):
                self._set_fatal_error(e)
                self.shutdown()
            raise e
        except Empty:
            pass

    def _set_fatal_error(self, error: BaseException) -> None:
        """Record an unrecoverable engine error.

        Only the first error is kept; subsequent calls are no-ops.
        A narrow TOCTOU race exists (two threads could both pass the
        ``is None`` check), but the consequence is merely a different
        error in the log — both are fatal and both trigger shutdown.

        Args:
            error: The exception to record as the fatal error.
        """
        if self._fatal_error is None:
            self._fatal_error = error
            logger.error(f"Fatal engine error recorded: {repr(error)}")

    def is_shutdown(self) -> bool:
        """Return True if the executor is shutting down or fatally errored."""
        return self.doing_shutdown or self._fatal_error is not None

    @property
    def shutdown_complete(self) -> bool:
        """Whether ``shutdown()`` has finished all local and remote cleanup.

        Executors that defer cleanup on bounded-wait overrun or transient
        failure override this property to return ``False`` until a retry
        ``shutdown()`` completes all pending teardown.
        """
        return True

    @property
    def fatal_error(self) -> Optional[BaseException]:
        """The unrecoverable engine error recorded by ``_set_fatal_error``, or None."""
        return self._fatal_error

    @property
    def engine_dead(self) -> bool:
        """Whether the engine is known dead (an unrecoverable error was recorded)."""
        return self._fatal_error is not None

    def check_health(self) -> bool:
        """Check whether the executor is healthy and able to process requests.

        Returns False if the executor has been shut down, has a fatal
        error, or has pending errors in the error queue.  Safe to call
        from any thread (the ``_error_queue`` is a thread-safe
        ``queue.Queue``).

        This method drains the error queue directly rather than calling
        ``_handle_background_error()`` (which is documented for
        main-thread use, calls ``shutdown()`` + ``raise``, and can
        cause re-entrancy issues when invoked from health-check or
        event-loop threads).

        Returns:
            True if healthy, False otherwise.
        """
        if self.doing_shutdown or self._fatal_error is not None:
            return False
        # Drain *all* queued errors so that a fatal error queued behind
        # a RequestError is not hidden until the next health check.
        drained = False
        while True:
            try:
                e = self._error_queue.get_nowait()
                self._error_queue.task_done()
                drained = True
                if not isinstance(e, (str, RequestError)):
                    self._set_fatal_error(e)
                    self.shutdown()
                    break  # No need to drain further after fatal
            except Empty:
                break
        if drained:
            return self._fatal_error is None and not self.doing_shutdown
        return True

    @abstractmethod
    def shutdown(self):
        """Release worker, thread, and transport resources for this executor.

        Local helper threads and transports are torn down with bounded waits:
        if a helper thread overruns its join bound, ``shutdown()`` logs a
        warning, keeps any still-owned ZMQ socket open (marking it with
        ``abandon_on_del()`` so GC does not touch it across threads), and
        continues with the remaining cleanup steps. Calling ``shutdown()``
        again retries unfinished local teardown. Distributed worker-shutdown
        failures (such as Ray or RPC collective errors) may still be raised
        so callers can observe or retry them.
        """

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
        """Start runtime profiling in the backend engine.

        Default implementation logs a warning. Subclasses that back a
        ``PyExecutor`` should override to forward the call.
        """
        logger.warning(f"start_profile is not supported on executor type "
                       f"{type(self).__name__}.")

    def stop_profile(self) -> None:
        """Stop runtime profiling in the backend engine.

        Default implementation logs a warning. Subclasses that back a
        ``PyExecutor`` should override to forward the call.
        """
        logger.warning(f"stop_profile is not supported on executor type "
                       f"{type(self).__name__}.")

    @property
    def resource_governor_queue(self):
        """Return the resource governor queue if this executor supports it."""
        return None

    @property
    def enable_postprocess_parallel(self) -> bool:
        return self.postproc_config.enabled

    def get_stats(self, timeout: float) -> List[dict]:
        """Get iteration statistics from the runtime.

        Args:
            timeout (float): Max wait time in seconds when retrieving stats from queue.
        Returns:
            List[dict]: A list of runtime stats as dict.
        """
        if self._iter_stats_result is None:
            print_colored(
                "Iteration statistics are not available yet. To collect runtime statistics, please call get_stats() AFTER prompts have been submitted.\n",
                "yellow")
            return []

        self._iter_stats_result.set_timeout(timeout)
        return self._iter_stats_result.get_results()

    def get_kv_cache_capacity(self) -> dict:
        """Get static primary/GPU KV cache capacity from the runtime.

        Returns:
            dict: Primary/GPU KV cache capacity.
        """
        return {}

    def get_openengine_discovery(self) -> dict:
        """Get startup OpenEngine node and KV publisher discovery metadata."""
        return {}

    def get_kv_cache_load(self) -> dict:
        """Get a non-destructive primary/GPU KV cache load snapshot."""
        return {}

    def aget_stats(self, timeout: float) -> IterationResult:
        """Get iteration statistics from the runtime.

        Returns:
            IterationResult: An async iterable object containing runtime stats.
        """
        if self._iter_stats_result is None:
            print_colored(
                "Iteration statistics are not available yet. To collect runtime statistics, please call aget_stats() in async coroutine or the /metrics endpoint (if you're using trtllm-serve) AFTER prompts have been submitted.\n",
                "yellow")
            return empty_async_iterable()

        self._iter_stats_result.set_timeout(timeout)
        return self._iter_stats_result

    def get_kv_events(self, timeout: float) -> List[dict]:
        """Get iteration kv events from the runtime.

        Args:
            timeout (float): Max wait time in seconds when retrieving stats from queue.
        Returns:
            List[dict]: A list of runtime events as dict.
        """
        assert self._iter_kv_events_result is not None, "KV Event IterationResult is not properly instantiated."

        self._iter_kv_events_result.set_timeout(timeout)
        return self._iter_kv_events_result.get_results()

    def aget_kv_events(self, timeout=None) -> IterationResult:
        """Get iteration kv events from the runtime.

        Args:
            timeout (float): Max wait time in seconds when retrieving stats from queue.
        Returns:
            IterationResult: An async iterable object containing runtime events.
        """
        assert self._iter_kv_events_result is not None, "KV Event IterationResult is not properly instantiated."

        self._iter_kv_events_result.set_timeout(timeout)
        return self._iter_kv_events_result

    @property
    def disagg_transfer_backend(self) -> str:
        """Return the remote KV transfer backend name, or ``""`` when unavailable."""
        return ""

    def get_disaggregated_params(self) -> dict:
        return {}

    def get_cache_transceiver(self) -> Optional["KvCacheTransceiver"]:
        return None

    def get_data_transceiver_state(self) -> bytes:
        return b""

    def get_startup_metrics(self) -> dict | None:
        """Return startup metrics, or ``None`` when temporarily unavailable."""
        return {}

    def get_engine_config(self) -> dict:
        """Return resolved model and KV-cache dtype metadata from the runtime."""
        return {}

    @staticmethod
    def _create_ray_executor(
        worker_kwargs: Dict,
        model_world_size: int,
        postproc_worker_config: PostprocWorkerConfig,
        is_llm_executor: bool,
        tp_size: int,
    ):
        logger.warning(f"Orchestrator is creating Ray executor")
        from .ray_executor import RayExecutor

        return RayExecutor(worker_kwargs,
                           model_world_size=model_world_size,
                           postproc_worker_config=postproc_worker_config,
                           is_llm_executor=is_llm_executor,
                           tp_size=tp_size)

    @staticmethod
    def _create_rpc_executor(
        worker_kwargs: Dict,
        model_world_size: int,
        mpi_session: Optional[MpiSession],
        postproc_worker_config: PostprocWorkerConfig,
        is_llm_executor: bool,
    ):
        """Create RPC-based executor (GenerationExecutorRpcProxy)."""
        from .rpc_proxy import GenerationExecutorRpcProxy
        logger.warning(f"Orchestrator is creating RPC executor")
        return GenerationExecutorRpcProxy(
            worker_kwargs,
            model_world_size=model_world_size,
            mpi_session=mpi_session,
            postproc_worker_config=postproc_worker_config,
            is_llm_executor=is_llm_executor)

    @staticmethod
    def _create_ipc_executor(
        worker_kwargs: Dict,
        model_world_size: int,
        mpi_session: Optional[MpiSession],
        postproc_worker_config: PostprocWorkerConfig,
        is_llm_executor: bool,
        use_worker: bool = False,
        offload_frontend_config: Optional[dict] = None,
    ):
        """Create IPC-based executor (GenerationExecutorProxy or GenerationExecutorWorker).

        Args:
            use_worker: If True, creates GenerationExecutorWorker (single process).
                       If False, creates GenerationExecutorProxy (multi-process with IPC).
        """
        logger.warning(f"Orchestrator is creating IPC executor")
        if use_worker:
            from ...executor.worker import GenerationExecutorWorker
            return GenerationExecutorWorker(**worker_kwargs,
                                            is_llm_executor=is_llm_executor)
        else:
            from .proxy import GenerationExecutorProxy
            return GenerationExecutorProxy(
                worker_kwargs,
                model_world_size=model_world_size,
                mpi_session=mpi_session,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor,
                offload_frontend_config=offload_frontend_config)

    @staticmethod
    def create(
        model_world_size: int = 1,
        world_size: int = 0,
        mpi_session: Optional[MpiSession] = None,
        reuse_mpi_comm: bool = False,
        return_logits: bool = False,
        postproc_worker_config: Optional[PostprocWorkerConfig] = None,
        is_llm_executor: Optional[bool] = None,
        hf_model_dir: Optional[Path] = None,
        tokenizer: Optional[TokenizerBase] = None,
        llm_args: Optional[BaseLlmArgs] = None,
        **args,
    ) -> Union["GenerationExecutorProxy", "GenerationExecutorWorker",
               "GenerationExecutorGrpcProxy"]:
        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig(
        )

        if postproc_worker_config.enabled:
            logger_debug(
                f"Using {postproc_worker_config.num_postprocess_workers} postprocess parallel processes.\n",
                "green")

        # Multi-frontend serving and external gRPC engine frontends connect to
        # an already-running engine, so dispatch them before checking local MPI
        # world_size against model_world_size.
        attach_env = os.getenv("TLLM_EXECUTOR_ATTACH_INFO")
        engine_endpoint = os.getenv("TLLM_ENGINE_ENDPOINT")
        supervised = args.pop("_supervised_attach_info", None)
        offload_frontend_config = args.get("offload_frontend_config")
        if offload_frontend_config is not None and (attach_env or
                                                    engine_endpoint is not None
                                                    or supervised is not None):
            raise ValueError(
                "Offload launch requires a local generation engine and cannot "
                "attach to an existing engine")
        if supervised is not None:
            if attach_env or engine_endpoint is not None or supervised.get(
                    "mode") != "supervised":
                raise ValueError(
                    "Invalid or conflicting supervised attach settings")
            from .proxy import GenerationExecutorFrontendProxy
            return GenerationExecutorFrontendProxy(
                supervised,
                frontend_id=supervised["lane_id"],
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor)
        if attach_env and engine_endpoint is not None:
            raise ValueError(
                "TLLM_EXECUTOR_ATTACH_INFO and TLLM_ENGINE_ENDPOINT cannot be "
                "set at the same time.")
        if attach_env:
            attach_info = json.loads(attach_env)
            # Consumed: it carries the HMAC keys and must not leak into
            # descendant processes.
            os.environ.pop("TLLM_EXECUTOR_ATTACH_INFO", None)
            if attach_info.get("mode") != "classic":
                raise ValueError(
                    "TLLM_EXECUTOR_ATTACH_INFO only supports the classic IPC "
                    f"executor path, got mode={attach_info.get('mode')!r}")
            from .proxy import GenerationExecutorFrontendProxy
            frontend_id_env = os.getenv("TLLM_EXECUTOR_FRONTEND_ID")
            if frontend_id_env is None:
                raise ValueError(
                    "TLLM_EXECUTOR_ATTACH_INFO is set but "
                    "TLLM_EXECUTOR_FRONTEND_ID is not; both are set together "
                    "by trtllm-serve when spawning attached frontends.")
            frontend_id = int(frontend_id_env)
            logger.info(f"Attaching executor frontend {frontend_id} to the "
                        "running classic IPC worker")
            return GenerationExecutorFrontendProxy(
                attach_info,
                frontend_id=frontend_id,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor)

        if engine_endpoint is not None:
            from .grpc_proxy import (GenerationExecutorGrpcProxy,
                                     validate_engine_endpoint)

            # Reject a malformed endpoint before any tokenizer download.
            engine_endpoint = validate_engine_endpoint(engine_endpoint)
            from ..llm_utils import (resolve_remote_tokenizer_dir,
                                     tokenizer_source)

            # Reuse a failed lookup too. The tokenizer object can name a different source.
            unresolved = args.get("unresolved_tokenizer")
            source = tokenizer_source(unresolved or args.get("tokenizer_dir"))
            if source is None:
                source = tokenizer_source(getattr(llm_args, "tokenizer", None))
            if source is None and tokenizer is not None:
                hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
                source = tokenizer_source(getattr(hf_tok, "name_or_path", None))
            model = getattr(llm_args, "model", None)
            model_dir = tokenizer_source(hf_model_dir)
            resolved_tok_dir: Path | None = None
            verify_tokenizer_files = True
            if isinstance(source, Path):
                resolved_tok_dir = source
            elif source is None or source in (model_dir,
                                              tokenizer_source(model)):
                if isinstance(model_dir, Path):
                    resolved_tok_dir = model_dir
            else:
                if unresolved is None:
                    resolved_tok_dir = resolve_remote_tokenizer_dir(
                        source,
                        model_spec=model,
                        revision=getattr(llm_args, "revision", None),
                        tokenizer_revision=getattr(llm_args,
                                                   "tokenizer_revision", None),
                        trust_remote_code=getattr(llm_args, "trust_remote_code",
                                                  False),
                        strict_revision=False)
                # Never hash model files for an unresolved, distinct tokenizer.
                verify_tokenizer_files = resolved_tok_dir is not None
                if not verify_tokenizer_files:
                    logger.warning(
                        f"Tokenizer source {source!r} could not be resolved to local files. "
                        "The fingerprint check compares vocab size and special token ids only."
                    )
            raw_role = os.getenv("TRTLLM_DISAGG_ROLE")
            resolved_role = normalize_disagg_role(None if raw_role is
                                                  None else raw_role.strip())

            raw_fe_id = os.getenv("TLLM_EXECUTOR_FRONTEND_ID", "0")
            try:
                frontend_id = int(raw_fe_id)
            except ValueError as exc:
                raise ValueError(
                    f"TLLM_EXECUTOR_FRONTEND_ID must be an integer, got {raw_fe_id!r}"
                ) from exc

            effective_postproc_config = postproc_worker_config
            if (postproc_worker_config.enabled
                    and postproc_worker_config.postprocess_tokenizer_dir is None
                    and resolved_tok_dir is not None):
                effective_postproc_config = PostprocWorkerConfig(
                    num_postprocess_workers=postproc_worker_config.
                    num_postprocess_workers,
                    postprocess_tokenizer_dir=str(resolved_tok_dir),
                    post_processor_hook=postproc_worker_config.
                    post_processor_hook,
                )

            logger.info(
                f"Connecting to external trtllm.engine.v1 server at {engine_endpoint!r}"
            )
            return GenerationExecutorGrpcProxy(
                engine_endpoint,
                tokenizer=tokenizer,
                llm_args=llm_args,
                hf_model_dir=hf_model_dir,
                tokenizer_dir=resolved_tok_dir,
                verify_tokenizer_files=verify_tokenizer_files,
                generation_eos_token_ids=args.get("generation_eos_token_ids",
                                                  ()),
                want_iteration_stats=bool(
                    getattr(llm_args, "enable_iter_perf_stats", False)),
                postproc_worker_config=effective_postproc_config,
                is_llm_executor=is_llm_executor,
                server_role=resolved_role,
                frontend_id=frontend_id)

        if world_size == 0:
            world_size = mpi_world_size()

        if world_size > 1 and world_size < model_world_size:
            raise ConfigInputError(
                "Cannot instantiate an executor requiring "
                f"{model_world_size} ranks, while currently running "
                f"on {world_size} ranks. Launch tensor_parallel_size x "
                "pipeline_parallel_size x context_parallel_size MPI ranks "
                "(srun -n / mpirun -np), or lower the parallel sizes.")

        worker_kwargs = {
            "hf_model_dir": hf_model_dir,
            "tokenizer": tokenizer,
            "llm_args": llm_args,
        }

        orchestrator_type = None if not isinstance(
            llm_args, TorchLlmArgs) else llm_args.orchestrator_type
        # The environment can select Ray after serving config validation.
        if offload_frontend_config is not None and orchestrator_type is not None:
            raise ValueError(
                f"Offload launch does not support orchestrator_type={orchestrator_type!r}"
            )
        if orchestrator_type == "ray":
            if llm_args and hasattr(llm_args, 'ray_worker_extension_cls'):
                worker_kwargs[
                    "ray_worker_extension_cls"] = llm_args.ray_worker_extension_cls
            return GenerationExecutor._create_ray_executor(
                worker_kwargs,
                model_world_size,
                postproc_worker_config,
                is_llm_executor=is_llm_executor,
                tp_size=args.get("tp_size", 1))
        elif orchestrator_type is not None and orchestrator_type != "rpc":
            raise ValueError(
                f"Unsupported orchestrator_type: {orchestrator_type}")

        # The case where the Python main process is launched by mpirun
        mpirun_launch = external_mpi_comm_available(model_world_size)
        # The case where the Python main process utilizes mpi4py to spawn MPI workers
        spawn_workers = need_spawn_mpi_workers(model_world_size)
        orchestrator_is_rpc = llm_args and llm_args.orchestrator_type == "rpc"

        if spawn_workers or (mpirun_launch and reuse_mpi_comm):
            if reuse_mpi_comm:
                assert mpi_session is not None, "reuse_mpi_comm requires an external MPI session"

            if orchestrator_is_rpc:
                return GenerationExecutor._create_rpc_executor(
                    worker_kwargs,
                    model_world_size=model_world_size,
                    mpi_session=mpi_session,
                    postproc_worker_config=postproc_worker_config,
                    is_llm_executor=is_llm_executor)

            ipc_kwargs = ({
                "offload_frontend_config": offload_frontend_config
            } if offload_frontend_config is not None else {})
            return GenerationExecutor._create_ipc_executor(
                worker_kwargs,
                model_world_size=model_world_size,
                mpi_session=mpi_session,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor,
                use_worker=False,
                **ipc_kwargs)

        # WAR: For the performance of gathering logits, we use single process worker
        # for TP1 to avoid the large overhead of IPC.
        # WAR: Developers can enable this manually, this will be easier for TP1
        # debugging. We will introduce a better solution in the future.
        if ((return_logits or enable_worker_single_process_for_tp1())
                and offload_frontend_config is None):
            logger.warning(
                "Using single process worker for TP1, this may hurt streaming generation performance."
            )
            if orchestrator_is_rpc:
                return GenerationExecutor._create_rpc_executor(
                    worker_kwargs,
                    model_world_size=model_world_size,
                    mpi_session=mpi_session,
                    postproc_worker_config=postproc_worker_config,
                    is_llm_executor=is_llm_executor)

            return GenerationExecutor._create_ipc_executor(
                worker_kwargs,
                model_world_size=model_world_size,
                mpi_session=mpi_session,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor,
                use_worker=True)

        # For single-gpu case:
        # Partition the workload to multiple processes for streaming performance.
        # While this requires users to protect their entrypoint to
        # `if __name__ == "__main__":`.
        if not platform.system() == 'Windows':
            if orchestrator_is_rpc:
                return GenerationExecutor._create_rpc_executor(
                    worker_kwargs,
                    model_world_size=model_world_size,
                    mpi_session=mpi_session,
                    postproc_worker_config=postproc_worker_config,
                    is_llm_executor=is_llm_executor)

            ipc_kwargs = ({
                "offload_frontend_config": offload_frontend_config
            } if offload_frontend_config is not None else {})
            return GenerationExecutor._create_ipc_executor(
                worker_kwargs,
                model_world_size=model_world_size,
                mpi_session=mpi_session,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor,
                use_worker=False,
                **ipc_kwargs)
        else:
            ctx = multiprocessing.get_context("spawn")
            # The ProcessPoolExecutorSession is used to support Windows, as mpi4py cannot.
            mpi_session = ProcessPoolExecutorSession(n_workers=1,
                                                     mp_context=ctx)
            # TODO: add rpc worker here
            executor = GenerationExecutor._create_ipc_executor(
                worker_kwargs,
                model_world_size=model_world_size,
                mpi_session=mpi_session,
                postproc_worker_config=postproc_worker_config,
                is_llm_executor=is_llm_executor,
                use_worker=False,
                offload_frontend_config=offload_frontend_config)
            # The session was created right here with no outer owner, so the
            # proxy must shut it down despite it arriving as "external".
            executor._owns_mpi_session = True
            return executor

    def wait_first_completed(
        self, futures: List[GenerationResult]
    ) -> Generator[GenerationResult, None, None]:
        wait_set = set(futures)

        # clear already-finished requests
        for f in futures:
            if f._done and f in wait_set:
                wait_set.remove(f)
                yield f

        # wait remaining active requests
        while len(wait_set) > 0:
            fut = wait_set.pop()
            published = getattr(fut, "_postproc_terminal_published", None)
            if fut.request_id not in self._results and (published is None
                                                        or published.is_set()):
                yield fut
            else:
                wait_set.add(fut)


if enable_llm_debug():
    print_colored("LLM debug mode enabled.\n", "yellow")
    # This will dump all the alive threads when the process is interrupted by SIGINT.
    faulthandler.register(signal.SIGINT, all_threads=True)
