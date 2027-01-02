# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenEngine Inference service adapter for the TensorRT-LLM LLM API."""

import asyncio
import os
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Executor
from contextlib import aclosing
from contextvars import copy_context
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, cast

import grpc

from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.executor.utils import is_request_rejection
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.llmapi.llm import LLM
from tensorrt_llm.logger import logger
from tensorrt_llm.scheduling_params import SchedulingParams

from .affinity import validate_parent_affinity
from .bindings import error_pb2, generation_pb2, openengine_pb2_grpc
from .capabilities import (
    MediaCapabilities,
    RemoteCapabilitiesUnavailable,
    remote_engine_capabilities,
    resolve_engine_facts,
)
from .coordinator import (
    CoordinationError,
    DuplicateRequestError,
    FrontendClient,
    InvalidRequestIdError,
    Reservation,
)
from .disagg import disaggregated_params_from_request
from .encoder import (
    EncoderCache,
    PrefillResultExports,
    encoder_input,
    encoder_role,
    native_reference,
    validate_encoder,
)
from .errors import (
    AbortFailedError,
    EncoderCapacityError,
    EncoderUnavailableError,
    MediaUnavailableError,
    UnsupportedFeatureError,
)
from .formatting import _engine_error_response, _stop_texts
from .metrics import OpenEngineMetrics, RequestMetrics
from .preparation import _decode_preparation, _prepared_decode_from_request
from .request_mapping import (
    _load_prepared_input,
    _media_options,
    _metadata_from_context,
    _prepare_input_from_request,
    _validate_media_placeholders,
    conversation_affinity_enabled,
    conversation_params_from_request,
    media_capabilities_for_model,
    sampling_params_from_request,
)
from .streaming import (
    RESPONSE_STALL_TIMEOUT_SECONDS,
    ActiveRequest,
    StallWatchdog,
    _format_result,
    _OpenEngineFormatState,
)

if TYPE_CHECKING:
    from tensorrt_llm.serve.api.ops.worker_profiles.serving import WorkerProfileServing

    from . import encoder_nixl


class _PreprocessingWork:
    """Own exports until submission, including results from abandoned worker threads."""

    def __init__(self, release: Callable[[Any], None] | None = None) -> None:
        self._release_result = release or self._release
        self._lock = threading.Lock()
        self._abandoned = False
        self._result = None

    @staticmethod
    def _release(result: Any) -> None:
        params = getattr(result, "multimodal_params", None)
        if params is not None:
            try:
                params.release_handles()
            except Exception as error:
                logger.error(f"Failed to reclaim abandoned preprocessing exports: {error}")

    def run(self, preprocess: Callable[[], Any]) -> Any:
        result = preprocess()
        with self._lock:
            if not self._abandoned:
                self._result = result
                return result
        self._release_result(result)
        return None

    def transfer(self) -> None:
        with self._lock:
            self._result = None

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            result, self._result = self._result, None
        self._release_result(result)


class _PreparationLease:
    """Retain admission until cancelled executor work actually completes."""

    def __init__(self, admission: asyncio.Semaphore) -> None:
        self._admission = admission
        self._pending = 0
        self._closed = False
        self._released = False

    def track(self, future: asyncio.Future) -> None:
        self._pending += 1
        future.add_done_callback(self._completed)

    def _completed(self, future: asyncio.Future) -> None:
        if not future.cancelled():
            future.exception()
        self._pending -= 1
        self._release_if_idle()

    def close(self) -> None:
        self._closed = True
        self._release_if_idle()

    def _release_if_idle(self) -> None:
        if self._closed and not self._released and self._pending == 0:
            self._released = True
            self._admission.release()

    async def run(self, executor: Executor | None, fn: Callable, *args: Any) -> Any:
        future = asyncio.get_running_loop().run_in_executor(executor, copy_context().run, fn, *args)
        self.track(future)
        return await asyncio.shield(future)


class _LocalRequest:
    """Abort-aware local request state spanning mapping and generation."""

    def __init__(self) -> None:
        self.mapping_task: asyncio.Task[Any] | None = None
        self.engine_handle: Any = None
        self.aborted = False
        self.preprocessing: _PreprocessingWork | None = None
        self.decode_preparation: str | None = None

    def bind_mapping(self, task: asyncio.Task[Any]) -> None:
        self.mapping_task = task
        if self.aborted:
            task.cancel()

    def clear_mapping(self, task: asyncio.Task[Any]) -> None:
        if self.mapping_task is task:
            self.mapping_task = None

    def bind_engine(self, handle: Any) -> None:
        self.engine_handle = handle
        if self.preprocessing is not None:
            self.preprocessing.transfer()
        if self.aborted:
            handle.abort()

    def abort(self) -> None:
        if self.engine_handle is not None:
            self.engine_handle.abort()
        if self.mapping_task is not None:
            self.mapping_task.cancel()
        self.aborted = True


@lru_cache(maxsize=1)
def _engine_error_map() -> dict[int, tuple[grpc.StatusCode, int, bool]]:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb

    c = engine_pb.common_pb2
    sc, ec = grpc.StatusCode, error_pb2
    return {
        int(c.ERROR_CODE_INVALID_ARGUMENT): (
            sc.INVALID_ARGUMENT,
            ec.ERROR_CODE_INVALID_ARGUMENT,
            False,
        ),
        int(c.ERROR_CODE_HANDOFF_INVALID): (
            sc.INVALID_ARGUMENT,
            ec.ERROR_CODE_INVALID_ARGUMENT,
            False,
        ),
        int(c.ERROR_CODE_CONTEXT_TOO_LONG): (
            sc.INVALID_ARGUMENT,
            ec.ERROR_CODE_INVALID_ARGUMENT,
            False,
        ),
        int(c.ERROR_CODE_ALREADY_EXISTS): (
            sc.INVALID_ARGUMENT,
            ec.ERROR_CODE_DUPLICATE_REQUEST,
            False,
        ),
        int(c.ERROR_CODE_UNSUPPORTED): (sc.UNIMPLEMENTED, ec.ERROR_CODE_UNSUPPORTED_FEATURE, False),
        int(c.ERROR_CODE_UNSUPPORTED_IN_DISAGG): (
            sc.UNIMPLEMENTED,
            ec.ERROR_CODE_UNSUPPORTED_FEATURE,
            False,
        ),
        int(c.ERROR_CODE_PHASE_NOT_SUPPORTED): (
            sc.UNIMPLEMENTED,
            ec.ERROR_CODE_ROLE_MISMATCH,
            False,
        ),
        int(c.ERROR_CODE_FAILED_PRECONDITION): (
            sc.FAILED_PRECONDITION,
            ec.ERROR_CODE_INTERNAL,
            False,
        ),
        int(c.ERROR_CODE_HANDOFF_NOT_FOUND): (
            sc.FAILED_PRECONDITION,
            ec.ERROR_CODE_KV_SESSION_NOT_FOUND,
            False,
        ),
        int(c.ERROR_CODE_PEER_INCOMPATIBLE): (
            sc.FAILED_PRECONDITION,
            ec.ERROR_CODE_INTERNAL,
            False,
        ),
        int(c.ERROR_CODE_KV_TRANSFER_FAILED): (sc.INTERNAL, ec.ERROR_CODE_KV_TRANSFER_FAILED, True),
        int(c.ERROR_CODE_KV_TRANSFER_TIMEOUT): (
            sc.DEADLINE_EXCEEDED,
            ec.ERROR_CODE_KV_TRANSFER_FAILED,
            True,
        ),
        int(c.ERROR_CODE_PEER_UNREACHABLE): (
            sc.UNAVAILABLE,
            ec.ERROR_CODE_KV_TRANSFER_FAILED,
            True,
        ),
        int(c.ERROR_CODE_OVERLOADED): (sc.UNAVAILABLE, ec.ERROR_CODE_OVERLOADED, True),
        int(c.ERROR_CODE_DRAINING): (sc.INTERNAL, ec.ERROR_CODE_OVERLOADED, True),
        int(c.ERROR_CODE_DISAGG_UNAVAILABLE): (sc.UNAVAILABLE, ec.ERROR_CODE_OVERLOADED, True),
        int(c.ERROR_CODE_ENGINE_DEAD): (sc.INTERNAL, ec.ERROR_CODE_OVERLOADED, True),
        int(c.ERROR_CODE_SLOW_CONSUMER): (sc.UNAVAILABLE, ec.ERROR_CODE_OVERLOADED, True),
    }


def _classify_engine_error(error: BaseException) -> tuple[grpc.StatusCode, int, bool] | None:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.grpc.errors import (
        EngineRequestError,
        EngineUnavailableError,
        EngineUnsupportedError,
    )

    if isinstance(error, EngineUnsupportedError):
        return (grpc.StatusCode.UNIMPLEMENTED, error_pb2.ERROR_CODE_UNSUPPORTED_FEATURE, False)
    if isinstance(error, EngineUnavailableError):
        return (grpc.StatusCode.UNAVAILABLE, error_pb2.ERROR_CODE_OVERLOADED, True)
    if isinstance(error, EngineDeadError):
        return (grpc.StatusCode.INTERNAL, error_pb2.ERROR_CODE_OVERLOADED, True)
    if isinstance(error, EngineRequestError):
        entry = _engine_error_map().get(error.code)
        if entry is None:
            return None
        status, err_code, retryable = entry
        return (
            status,
            err_code,
            retryable and error.retry_scope != int(engine_pb.common_pb2.RETRY_SCOPE_FROM_PREFILL),
        )
    return None


async def _abort_submit_error(
    error: Exception,
    request_id: str,
    request_metrics: RequestMetrics | None,
    context: grpc.aio.ServicerContext,
) -> None:
    from tensorrt_llm.llmapi.engine_client.grpc.errors import (
        EngineRequestError,
        PublicErrorCategory,
    )

    if is_request_rejection(error):
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        return
    classified = _classify_engine_error(error)
    is_internal_engine_fault = isinstance(error, EngineRequestError) and (
        error.engine_fatal or error.category == PublicErrorCategory.INTERNAL
    )
    if (
        classified is not None
        and classified[0] != grpc.StatusCode.INTERNAL
        and not is_internal_engine_fault
    ):
        if classified[0] == grpc.StatusCode.UNAVAILABLE and request_metrics is not None:
            request_metrics.engine_failed()
        await context.abort(classified[0], str(error))
        return
    if request_metrics is not None:
        request_metrics.engine_failed()
    logger.error(f"Failed to submit OpenEngine request {request_id}: {error}")
    await context.abort(grpc.StatusCode.INTERNAL, str(error))


class OpenEngineInferenceServicer(openengine_pb2_grpc.InferenceServicer):
    """Translate OpenEngine generation streams to TensorRT-LLM requests."""

    def __init__(
        self,
        llm: LLM,
        model: str,
        kv_transfer_backend: str = "",
        frontend: FrontendClient | None = None,
        subagent_affinity_auth_key: str | None = None,
        metrics: OpenEngineMetrics | None = None,
        input_executor: Executor | None = None,
        media_executor: Executor | None = None,
        max_media_preparations: int = 4,
        worker_profiles: "WorkerProfileServing | None" = None,
        media_io_kwargs: dict[str, Any] | None = None,
        engine_managed_routing: bool = False,
        fixed_role: str | None = None,
    ) -> None:
        if type(max_media_preparations) is not int or max_media_preparations < 1:
            raise ValueError("max_media_preparations must be a positive integer")
        self._frontend = frontend
        self.worker_profiles = worker_profiles
        self._fixed_role = fixed_role
        self.engine_managed_routing = engine_managed_routing
        self._input_executor = input_executor
        self._media_executor = media_executor
        self._media_defaults = _media_options(media_io_kwargs, from_server=True)
        self._media_admission = asyncio.Semaphore(max_media_preparations)
        self._llm = llm
        cache_directory = os.environ.get("TRTLLM_OPENENGINE_ENCODER_CACHE_DIR")
        self._encoder_cache: EncoderCache | encoder_nixl.NixlEncoderCache | None = None
        native_cache = None
        encoder_transport = os.environ.get("TRTLLM_OPENENGINE_ENCODER_TRANSFER", "")
        if encoder_transport not in ("", "nixl"):
            raise ValueError("unsupported encoder transfer backend")
        if remote_engine_capabilities(llm) is not None:
            # Check the configured role before a native probe or a filesystem write.
            # encoder_role only inspects `cache is None`, so pass a non-None sentinel
            # when a directory cache is configured and an input processor is attached.
            has_directory_role = bool(
                cache_directory
                and getattr(llm, "input_processor", None) is not None
                and encoder_role(llm, cast(EncoderCache, object()))
            )
            if (
                encoder_transport == "nixl"
                or getattr(llm.args, "mm_encoder_only", False)
                or has_directory_role
            ):
                raise ValueError("Remote OpenEngine does not support multimodal encoder roles")
        elif encoder_transport == "nixl":
            from .encoder_nixl import NixlEncoderCache, request_transfer

            native_cache = NixlEncoderCache(
                os.environ.get("TRTLLM_OPENENGINE_ENCODER_ENDPOINT", ""),
                os.environ.get("TRTLLM_OPENENGINE_ENCODER_MODEL_REVISION", ""),
                request_transfer=request_transfer,
                agent_pool_capacity=min(max_media_preparations, 8),
            )
            self._encoder_cache = native_cache
        elif cache_directory:
            self._encoder_cache = EncoderCache(cache_directory)
        self.encoder_role = encoder_role(llm, self._encoder_cache)
        if native_cache is not None and (
            not self.encoder_role or (self.encoder_role == "encode" and not native_cache.endpoint)
        ):
            native_cache.close()
            raise ValueError(
                "NIXL encoder serving requires a supported role and a producer endpoint"
            )
        if getattr(llm.args, "mm_encoder_only", False) and self.encoder_role != "encode":
            if native_cache is not None:
                native_cache.close()
            raise ValueError(
                "encoder-only serving requires a shared cache, native MM disaggregation, and TP1"
            )
        self._model = model
        # Informational label placed in the KvSessionRef of PrefillReady events so
        # a generation worker/orchestrator can see which KV transfer backend the
        # context worker uses. The actual transfer is driven by opaque_state.
        self._kv_transfer_backend = kv_transfer_backend
        capabilities = media_capabilities_for_model(llm, encoder_handoff=bool(self.encoder_role))
        self._media_capabilities = MediaCapabilities(
            {
                name: template
                for name, template in capabilities.placeholder_templates.items()
                if not self.encoder_role or name == "image"
            }
        )
        self.subagent_affinity_auth_key = subagent_affinity_auth_key
        self._active_requests: dict[str, Any] = {}
        self._metrics = metrics
        self._encoder_cleanup_tasks: set[asyncio.Task] = set()
        self._encoder_cleanup_failed = False

    @property
    def supported_media_modalities(self) -> frozenset[str]:
        """Cached media modalities."""
        return self._media_capabilities.modalities

    @property
    def worker_role(self) -> str | None:
        """Return the dedicated local role, or None for per-request routing."""
        if self.worker_profiles is not None:
            return self.worker_profiles.current.role
        return self._fixed_role

    def active_request_count(self) -> int:
        """Requests accepted and not yet completed."""
        return len(self._active_requests)

    async def _run_encoder_cleanup(self, operation: Coroutine[Any, Any, None]) -> None:
        cleanup = asyncio.create_task(operation)
        self._encoder_cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._encoder_cleanup_tasks.discard)
        await asyncio.shield(cleanup)

    async def drain_encoder_cleanup(self) -> None:
        """Finish detached encoder cleanup before stopping the engine executors."""
        while self._encoder_cleanup_tasks:
            await asyncio.gather(*tuple(self._encoder_cleanup_tasks), return_exceptions=True)
        close = getattr(self._encoder_cache, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    def track_request(self, request_id: str, handle: Any) -> bool:
        """Register an in-flight request. False when the id is already active.

        Callers with no request_id of their own (the Control health probe) pass
        a synthetic one, so their engine work is still counted by GetLoad and
        reachable by Abort(all_requests).
        """
        return ActiveRequest(self._active_requests, request_id, handle).register()

    def untrack_request(self, request_id: str, handle: Any) -> None:
        """Drop the registration, but only if `handle` still owns it."""
        ActiveRequest(self._active_requests, request_id, handle).release()

    def abort_request_by_id(self, request_id: str) -> bool:
        """Abort one in-flight request. Returns False when it is not active.

        Does not pop the id: the Generate stream's ``finally`` owns cleanup, and
        removing it here would let a duplicate request_id past the ALREADY_EXISTS
        check while the original stream is still draining.

        Raises:
            AbortFailedError: the request is active but the engine refused to
                abort it, so it is still running.
        """
        handle = self._active_requests.get(request_id)
        if handle is None:
            return False
        try:
            handle.abort()
        except Exception as error:
            logger.warning(f"Failed to abort OpenEngine request {request_id}: {error}")
            raise AbortFailedError(request_id, error) from error
        return True

    def abort_all_requests(self) -> tuple[int, int]:
        """Abort every in-flight request; returns (aborted, failed) counts."""
        aborted = 0
        failed = 0
        for request_id in list(self._active_requests):
            try:
                if self.abort_request_by_id(request_id):
                    aborted += 1
            except AbortFailedError:
                failed += 1
        return aborted, failed

    async def Generate(
        self,
        request: generation_pb2.GenerateRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[generation_pb2.GenerateResponse]:
        request_metrics = RequestMetrics(self._metrics) if self._metrics else None
        profiles = self.worker_profiles
        admitted = False
        local_request = None
        registration = None
        reservation = None
        try:
            if profiles is not None:
                assignments = [
                    value
                    for key, value in context.invocation_metadata()
                    if key == "x-trtllm-worker-profile"
                ]
                if not assignments and self.engine_managed_routing:
                    assignments = [profiles.assignment]
                admitted = len(assignments) == 1 and profiles.admit(assignments[0])
                if not admitted:
                    await context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION, "Stale or unavailable worker profile"
                    )
            if not request.request_id:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "request_id must be non-empty"
                )
            local_request = _LocalRequest()
            registration = ActiveRequest(self._active_requests, request.request_id, local_request)
            if not registration.register():
                await context.abort(
                    grpc.StatusCode.ALREADY_EXISTS,
                    f"request_id '{request.request_id}' is already active",
                )
            if self._frontend is not None:
                reservation = await self._frontend.reserve(request.request_id)
                reservation.bind(local_request)
            async with aclosing(
                self._generate(
                    request, context, local_request, registration, reservation, request_metrics
                )
            ) as responses:
                async for response in responses:
                    yield response
        except DuplicateRequestError as error:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(error))
        except InvalidRequestIdError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except asyncio.CancelledError as error:
            if request_metrics is not None:
                request_metrics.observe_exception(error)
            raise
        except CoordinationError as error:
            if request_metrics is not None:
                request_metrics.observe_exception(error)
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
        finally:
            try:
                if local_request is not None and local_request.preprocessing is not None:
                    local_request.preprocessing.abandon()
                if registration is not None:
                    registration.release()
                if reservation is not None:
                    await asyncio.shield(reservation.release())
            except asyncio.CancelledError as error:
                if request_metrics is not None:
                    request_metrics.observe_exception(error)
                raise
            except CoordinationError as error:
                # Cleanup still fails the serving group through FrontendClient.
                # Preserve cancellation or an already selected RPC error.
                if not context.cancelled() and context.code() in (None, grpc.StatusCode.OK):
                    if request_metrics is not None:
                        request_metrics.observe_exception(error)
                    await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
            finally:
                if profiles is not None and admitted:
                    profiles.release()
                if request_metrics is not None:
                    status = context.code()
                    remaining = context.time_remaining()
                    if (
                        status in (None, grpc.StatusCode.OK)
                        and remaining is not None
                        and remaining <= 0
                    ):
                        status = grpc.StatusCode.DEADLINE_EXCEEDED
                    request_metrics.finish(status)

    async def _generate(
        self,
        request: generation_pb2.GenerateRequest,
        context: grpc.aio.ServicerContext,
        local_request: _LocalRequest,
        registration: ActiveRequest,
        reservation: Reservation | None = None,
        request_metrics: RequestMetrics | None = None,
    ) -> AsyncIterator[generation_pb2.GenerateResponse]:
        """Run a server-streaming OpenEngine generation request."""
        request_id = request.request_id
        try:
            if self._encoder_cleanup_failed:
                await context.abort(
                    grpc.StatusCode.UNAVAILABLE, "encoder cleanup failed; restart the engine"
                )
            if not request.model:
                raise ValueError("model must be non-empty")
            # Like the HTTP /v1/completions single-model server, any non-empty
            # model name is accepted and served by the loaded model (no NOT_FOUND
            # on a mismatch) so the two transports behave consistently.
            if request.lora_name:
                raise UnsupportedFeatureError("LoRA selection is not supported")
            if request.HasField("kv"):
                if request.kv.HasField("bypass_prefix_cache") and request.kv.bypass_prefix_cache:
                    raise UnsupportedFeatureError("prefix cache bypass is not supported")

            encoder_action = validate_encoder(request, self.encoder_role)
            prepared_input = _prepare_input_from_request(
                request, self._llm, self._media_capabilities, self._media_defaults
            )
            profiles = self.worker_profiles
            facts = resolve_engine_facts(self._llm, profiles.current if profiles else None)
            sampling_params = sampling_params_from_request(
                request,
                self._llm.args.guided_decoding_backend,
                allowed_guides=facts.guided_modes if facts.remote is not None else None,
            )
            trace_headers, target_dp_rank, affinity_headers = _metadata_from_context(context)
            if self.engine_managed_routing:
                if target_dp_rank not in (None, 0):
                    raise ValueError("Engine-managed routing accepts only logical DP target 0")
                # Logical target 0 addresses the worker. The engine chooses the physical rank.
                target_dp_rank = None
            conversation_params = conversation_params_from_request(request)
            disaggregated_params = disaggregated_params_from_request(
                request, is_remote=facts.remote is not None
            )
            role = self.worker_role
            if role is not None:
                phase = "context_only" if role == "CONTEXT" else "generation_only"
                if disaggregated_params is None or disaggregated_params.request_type != phase:
                    raise ValueError("Request does not match the active worker role")
                if profiles is not None:
                    # Admission pins the epoch until Generate releases the stream.
                    disaggregated_params.worker_assignment = profiles.assignment
            is_prefill = (
                disaggregated_params is not None
                and disaggregated_params.request_type == "context_only"
            )
            if prepared_input.mm_processor_kwargs and (is_prefill or encoder_action == "consume"):
                raise UnsupportedFeatureError(
                    "Media prefill and encoder handoff do not support mm_processor_kwargs."
                )
            if (
                is_prefill
                and any(handler.name == "video" for _, handler in prepared_input.media)
                and (prepared_input.media_kwargs or {}).get("video")
            ):
                raise UnsupportedFeatureError(
                    "Video prefill requires server defaults. Remove media_io_kwargs.video."
                )
            if facts.remote is not None:
                if disaggregated_params is None:
                    if not facts.supports_disagg_request_type("context_and_generation"):
                        raise UnsupportedFeatureError(
                            "Remote OpenEngine does not support aggregated requests"
                        )
                elif disaggregated_params.request_type == "context_and_generation":
                    if not facts.supports_disagg_request_type("context_and_generation"):
                        raise UnsupportedFeatureError(
                            "Remote OpenEngine does not support aggregated requests"
                        )
                    disaggregated_params = None
                elif not facts.supports_disagg_request_type(disaggregated_params.request_type):
                    raise UnsupportedFeatureError(
                        "Remote OpenEngine does not support disaggregated "
                        f"request_type={disaggregated_params.request_type!r}"
                    )
            if encoder_action and disaggregated_params is not None:
                if encoder_action != "consume" or disaggregated_params.request_type not in (
                    "context_only",
                    "context_and_generation",
                ):
                    raise UnsupportedFeatureError(
                        "encoder handoffs require a prefill or aggregated request"
                    )
                if is_prefill and not callable(
                    getattr(self._llm.input_processor, "capture_decode_state", None)
                ):
                    raise UnsupportedFeatureError(
                        "encoder prefill requires portable decode preparation"
                    )
            if request_metrics is not None:
                request_metrics.begin(disaggregated_params)
            parent_affinity_id = validate_parent_affinity(
                self.subagent_affinity_auth_key,
                request,
                None if conversation_params is None else conversation_params.conversation_id,
                None if disaggregated_params is None else disaggregated_params.request_type,
                affinity_headers,
            )
            local_conversation_affinity = facts.remote is None and conversation_affinity_enabled(
                self._llm
            )
            remote_subagent_affinity = facts.remote is not None and facts.supports_subagent_affinity
            if (
                parent_affinity_id is not None
                and not local_conversation_affinity
                and not remote_subagent_affinity
            ):
                if facts.remote is not None:
                    missing: list[str] = []
                    if not facts.remote.supports_subagent_affinity:
                        missing.append("sched.subagent_affinity")
                    if not facts.remote.supports_conversation_id:
                        missing.append("sched.conversation_id")
                    missing_desc = (
                        " and ".join(missing)
                        if missing
                        else "sched.subagent_affinity and sched.conversation_id"
                    )
                    raise UnsupportedFeatureError(
                        f"Subagent affinity requires remote engine capability {missing_desc}"
                    )
                raise UnsupportedFeatureError(
                    "Subagent affinity requires conversation-aware attention DP"
                )
            if local_conversation_affinity:
                if target_dp_rank is not None and (
                    conversation_params is None or not conversation_params.conversation_id.strip()
                ):
                    raise ValueError(
                        "A stable conversation ID is required with conversation affinity and a DP-rank hint"
                    )
            if target_dp_rank is not None:
                if sampling_params.n > 1:
                    raise ValueError(
                        "openengine-target-dp-rank does not support multiple output sequences"
                    )
                if not facts.dp_targeting and not (target_dp_rank == 0 and facts.omit_dp_hints):
                    raise UnsupportedFeatureError(
                        "openengine-target-dp-rank is not supported by this engine"
                    )
                if facts.dp_size is None:
                    raise UnsupportedFeatureError(
                        "Remote engine did not report attention_dp_size for DP rank targeting"
                    )
                if target_dp_rank >= facts.dp_size:
                    raise ValueError(
                        f"openengine-target-dp-rank must be in [0, {facts.dp_size}), got {target_dp_rank}"
                    )
            scheduling_params = (
                SchedulingParams(
                    attention_dp_rank=target_dp_rank,
                    attention_dp_relax=target_dp_rank is None,
                    subagent_affinity_id=parent_affinity_id,
                )
                if target_dp_rank is not None or parent_affinity_id is not None
                else None
            )
            cache_salt = (
                request.kv.cache_salt
                if request.HasField("kv") and request.kv.HasField("cache_salt")
                else None
            )

            def prepare_with_decode_state(prepare: Callable[[], Any]) -> Any:
                capture_decode_state = getattr(
                    self._llm.input_processor, "capture_decode_state", None
                )
                if is_prefill and callable(capture_decode_state):
                    with capture_decode_state() as capture:
                        result = prepare()
                    try:
                        local_request.decode_preparation = _decode_preparation(
                            request, self._llm, capture, result
                        )
                        if encoder_action == "consume" and local_request.decode_preparation is None:
                            raise UnsupportedFeatureError(
                                "encoder prefill requires portable decode preparation"
                            )
                    except Exception:
                        _PreprocessingWork._release(result)
                        raise
                    return result
                return prepare()

            async def prepare_inputs() -> Any:
                nonlocal disaggregated_params
                if not prepared_input.media:
                    inputs = await _load_prepared_input(prepared_input, self._llm)
                    if not prepared_input.mm_processor_kwargs:
                        return inputs
                    work = local_request.preprocessing = _PreprocessingWork()
                    return work.run(
                        partial(self._llm.preprocess, inputs, sampling_params, disaggregated_params)
                    )
                await self._media_admission.acquire()
                lease = _PreparationLease(self._media_admission)
                try:
                    if encoder_action == "consume":
                        cache = self._encoder_cache
                        assert cache is not None
                        work = local_request.preprocessing = _PreprocessingWork()

                        def prepare_encoder_input() -> Any:
                            nonlocal disaggregated_params
                            inputs, disaggregated_params = cache.prepare(
                                native_reference(request.encoded_media),
                                encoder_input(request),
                                self._llm,
                                sampling_params,
                                disaggregated_params,
                            )
                            return inputs

                        return await lease.run(
                            self._input_executor,
                            work.run,
                            partial(prepare_with_decode_state, prepare_encoder_input),
                        )
                    if (
                        disaggregated_params is not None
                        and disaggregated_params.request_type == "generation_only"
                    ):
                        work = local_request.preprocessing = _PreprocessingWork()
                        reused = await lease.run(
                            self._input_executor,
                            work.run,
                            partial(_prepared_decode_from_request, request, self._llm),
                        )
                        if reused is not None:
                            return reused
                    supports_token_id_mm_expansion = getattr(
                        self._llm.input_processor, "supports_token_id_mm_expansion", False
                    )
                    validated_ids = await lease.run(
                        self._input_executor,
                        partial(
                            _validate_media_placeholders,
                            add_special_tokens=(
                                sampling_params.add_special_tokens
                                and supports_token_id_mm_expansion
                            ),
                        ),
                        prepared_input,
                        self._llm,
                    )
                    with BaseMediaIO.use_executor(self._media_executor, on_submit=lease.track):
                        inputs = await _load_prepared_input(prepared_input, self._llm)
                    if (
                        validated_ids is not None
                        and isinstance(prepared_input.inputs, str)
                        and supports_token_id_mm_expansion
                    ):
                        assert isinstance(inputs, dict)
                        inputs.pop("prompt")
                        inputs["prompt_token_ids"] = validated_ids
                    work = local_request.preprocessing = _PreprocessingWork()

                    return await lease.run(
                        self._input_executor,
                        work.run,
                        partial(
                            prepare_with_decode_state,
                            partial(
                                self._llm.preprocess, inputs, sampling_params, disaggregated_params
                            ),
                        ),
                    )
                finally:
                    lease.close()

            mapping_task = asyncio.create_task(prepare_inputs())
            local_request.bind_mapping(mapping_task)
            try:
                # wait() reports child cancellation as completion; RPC cancellation
                # raises here instead, so the two paths remain distinguishable.
                await asyncio.wait((mapping_task,))
                if mapping_task.cancelled() and local_request.aborted:
                    await context.abort(
                        grpc.StatusCode.CANCELLED, "Request aborted before submission"
                    )
                    return
                try:
                    inputs = mapping_task.result()
                except (
                    UnsupportedFeatureError,
                    EncoderCapacityError,
                    EncoderUnavailableError,
                    MediaUnavailableError,
                    ValueError,
                ):
                    raise
                except Exception as error:
                    if is_request_rejection(error):
                        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
                        return
                    if request_metrics is not None:
                        request_metrics.engine_failed()
                    logger.error(f"OpenEngine request {request_id} could not be prepared: {error}")
                    await context.abort(grpc.StatusCode.INTERNAL, str(error))
                    return
            except asyncio.CancelledError:
                mapping_task.cancel()
                await asyncio.gather(mapping_task, return_exceptions=True)
                raise
            finally:
                local_request.clear_mapping(mapping_task)
        except UnsupportedFeatureError as error:
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, str(error))
            return
        except EncoderCapacityError as error:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(error))
            return
        except (EncoderUnavailableError, RemoteCapabilitiesUnavailable) as error:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
            return
        except MediaUnavailableError as error:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            return
        except ValueError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            return

        live_kv_transfer_backend = (
            facts.disagg_transfer_backend if facts.remote is not None else self._kv_transfer_backend
        )
        format_state = _OpenEngineFormatState(
            request_id=request_id,
            sampling_params=sampling_params,
            is_context_only=is_prefill,
            kv_transfer_backend=live_kv_transfer_backend,
            stop_texts=_stop_texts(sampling_params),
            exclude_stop=not sampling_params.include_stop_str_in_output,
            tokenizer=self._llm.tokenizer,
            decode_preparation=local_request.decode_preparation,
        )
        prefill_exports = (
            PrefillResultExports(
                disaggregated_params,
                multimodal_params=getattr(inputs, "multimodal_params", None),
            )
            if format_state.is_context_only
            else None
        )
        prefill_may_export = format_state.is_context_only and (
            bool(prepared_input.media)
            or encoder_action == "consume"
            or getattr(inputs, "multimodal_params", None) is not None
        )

        async def release_prefill_result(result: Any) -> None:
            if prefill_exports is not None and prefill_exports.has_exports(result):
                if not await asyncio.to_thread(prefill_exports.release, result):
                    logger.error("Failed to release native prefill exports")
                    if self.encoder_role:
                        self._encoder_cleanup_failed = True

        if local_request.aborted or (reservation is not None and reservation.aborted):
            await context.abort(grpc.StatusCode.CANCELLED, "Request aborted before submission")

        try:
            result_handle = self._llm.generate_async(
                inputs=inputs,
                sampling_params=sampling_params,
                streaming=True,
                trace_headers=trace_headers,
                conversation_params=conversation_params,
                disaggregated_params=disaggregated_params,
                scheduling_params=scheduling_params,
                cache_salt=cache_salt,
                priority=DEFAULT_REQUEST_PRIORITY,
            )
        except UnsupportedFeatureError as error:
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, str(error))
            return
        except ValueError as error:
            # EngineValidationError subclasses both EngineRequestError and ValueError;
            # honor its typed engine status code before defaulting to INVALID_ARGUMENT.
            classified = _classify_engine_error(error)
            status = classified[0] if classified is not None else grpc.StatusCode.INVALID_ARGUMENT
            await context.abort(status, str(error))
            return
        # A TypeError here is generate_async's signature drifting under us, not
        # a malformed request. Reporting it as INVALID_ARGUMENT would make a
        # router treat a totally broken worker as a fleet of bad clients: it
        # would not retry elsewhere, eject the engine, or alarm.
        except TypeError as error:
            if request_metrics is not None:
                request_metrics.engine_failed()
            logger.error(f"OpenEngine request {request_id} could not be submitted: {error}")
            await context.abort(grpc.StatusCode.INTERNAL, str(error))
            return
        # Broad by design: request submission can fail in engine-specific ways we
        # cannot enumerate here; translate known remote gRPC errors cleanly,
        # and map everything else to INTERNAL rather than crashing.
        except Exception as error:
            await _abort_submit_error(error, request_id, request_metrics, context)
            return

        local_request.bind_engine(result_handle)
        if request_metrics is not None:
            request_metrics.accepted()

        engine_terminal = False
        abort_requested = False

        def abort_request(reason: str) -> None:
            nonlocal abort_requested
            if abort_requested or engine_terminal:
                return
            abort_requested = True
            try:
                assert result_handle is not None
                result_handle.abort()
            # Broad by design: aborting is best-effort cleanup and must never
            # propagate out of this callback.
            except Exception as error:
                logger.warning(
                    f"Failed to abort OpenEngine request {request_id} ({reason}): {error}"
                )

        def on_stall() -> None:
            if request_metrics is not None:
                request_metrics.stalled()
            logger.warning(
                f"OpenEngine request {request_id} stopped consuming responses "
                f"for {RESPONSE_STALL_TIMEOUT_SECONDS:g} seconds"
            )
            abort_request("response consumer stalled")
            # The generator is suspended in `yield` and may never resume, so its
            # `finally` may never run. Release the registration here or the id
            # stays in flight forever: GetLoad over-reports it and the id is
            # permanently unusable.
            registration.release()
            if reservation is not None:
                reservation.release()

        watchdog = StallWatchdog(
            asyncio.get_running_loop(), RESPONSE_STALL_TIMEOUT_SECONDS, on_stall
        )

        # Task callbacks are released on completion. ServicerContext callbacks
        # retain the context in a reference cycle even after the RPC finishes.
        rpc_task = asyncio.current_task()
        assert rpc_task is not None

        def on_rpc_done(_: asyncio.Task) -> None:
            abort_request("RPC completed before generation")

        rpc_task.add_done_callback(on_rpc_done)

        try:
            watchdog.start()
            async for result in result_handle:
                if prefill_exports is not None and prefill_exports.has_exports(result):
                    await self._run_encoder_cleanup(release_prefill_result(result))
                if context.cancelled():
                    abort_request("RPC cancelled")
                    return
                responses = _format_result(result, format_state)
                for resp in responses or ():
                    if request_metrics is not None:
                        request_metrics.observe_response(resp)
                    watchdog.pending()
                    yield resp
                    watchdog.delivered()
                    if watchdog.stalled:
                        engine_terminal = True
                        watchdog.pending()
                        yield _engine_error_response(
                            request_id,
                            "response consumer stalled",
                            result,
                            code=error_pb2.ERROR_CODE_OVERLOADED,
                            retryable=True,
                        )
                        return
                if result.error:
                    engine_terminal = True
                    return
                if result.finished:
                    if request_metrics is not None:
                        request_metrics.complete(
                            result, handoff_ready=bool(format_state.prefill_ready_sent)
                        )
                    engine_terminal = True
                    return

            # Defensive: the engine is expected to mark the request finished before
            # its result stream ends, so reaching here means it closed early (e.g. an
            # internal engine abort). Surface it as an error rather than silently
            # returning a truncated result to the client.
            engine_terminal = True
            response = _engine_error_response(
                request_id,
                "generation stream ended before all outputs finished",
                result_handle,
            )
            if request_metrics is not None:
                request_metrics.observe_response(response)
            watchdog.pending()
            yield response
        except asyncio.CancelledError:
            raise
        # Broad by design: this is the RPC boundary, so any engine/processing
        # failure after acceptance must be reported to the client as an error
        # event and must still trigger abort + cleanup in the finally below.
        except Exception as error:
            from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineRequestError

            if isinstance(error, EngineRequestError) and not error.accepted:
                engine_terminal = True
                await _abort_submit_error(error, request_id, request_metrics, context)
                return
            classified = _classify_engine_error(error)
            err_code, retryable = (
                (classified[1], classified[2])
                if classified is not None
                else (error_pb2.ERROR_CODE_INTERNAL, False)
            )
            if request_metrics is not None:
                request_metrics.engine_failed()
            logger.error(f"OpenEngine request {request_id} failed after acceptance: {error}")
            abort_request("response processing failed")
            engine_terminal = True
            watchdog.pending()
            yield _engine_error_response(
                request_id, str(error), result_handle, code=err_code, retryable=retryable
            )
        finally:
            rpc_task.remove_done_callback(on_rpc_done)
            watchdog.close()
            if not engine_terminal:
                abort_request("response stream closed")
            if prefill_exports is not None and (
                (abort_requested and prefill_may_export)
                or prefill_exports.has_exports(result_handle)
            ):

                async def reclaim_encoder(handle: Any) -> None:
                    try:
                        complete = getattr(handle, "aresult", None)
                        if abort_requested and complete is not None and prefill_may_export:
                            await asyncio.wait_for(complete(), timeout=30)
                    except asyncio.TimeoutError:
                        logger.error("Native export cleanup timed out")
                        if self.encoder_role:
                            self._encoder_cleanup_failed = True
                    except Exception:
                        # Native abort completion may raise after updating the result.
                        pass
                    finally:
                        await release_prefill_result(handle)

                await self._run_encoder_cleanup(reclaim_encoder(result_handle))
            registration.release()
            # A task callback already scheduled on the event loop can still
            # hold this cell. abort_request is a no-op after this cleanup.
            result_handle = None


__all__ = ["OpenEngineInferenceServicer"]
