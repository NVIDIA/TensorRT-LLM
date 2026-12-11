# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors, HTTP status mappings, and lightweight result types for the trtllm.engine.v1 client.

Public-error policy:
- Actionable client-fault errors (4xx validation/capability rejections) keep their HTTP status,
  machine-readable ``ErrorCode``, allowlisted logical ``field`` name, and actionable text (with
  path-sensitive codes such as LoRA load / blob / handoff failures mapped to static safe messages).
- Overload, disaggregated peer/KV-transfer, transport, protocol, and internal errors always emit
  stable, endpoint-free public messages derived from structured error codes while logging full
  raw diagnostics on the server side.
"""

from __future__ import annotations

import copyreg
import dataclasses
import logging
from http import HTTPStatus
from typing import Literal

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.llmapi.engine_client._error_policy import (
    PUBLIC_ENGINE_UNAVAILABLE_MESSAGE,
    PUBLIC_INTERNAL_ERROR_MESSAGE,
    PublicErrorCategory,
    format_engine_disconnected_message,
    format_startup_rpc_error_message,
    sanitize_logical_field_name,
    sanitize_public_client_message,
)

__all__ = [
    "ClientCompletionOutput",
    "ClientLogprob",
    "EngineClientError",
    "EngineProtocolError",
    "EngineRejectionError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnavailableError",
    "EngineUnsupportedError",
    "EngineValidationError",
    "PublicErrorCategory",
    "error_code_to_category",
    "error_code_to_http_status",
    "error_code_to_public_message",
    "error_info_to_exception",
    "format_engine_disconnected_message",
    "format_startup_rpc_error_message",
    "is_client_fault_error_code",
    "make_completion_output",
    "make_logprob",
]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class _ErrorCodePolicy:
    """Single-source policy entry for a ``trtllm.engine.v1.ErrorCode`` value.

    Path/signature-sensitive 4xx codes (``LORA_CONFLICT``, ``LORA_LOAD_FAILED``,
    ``BLOB_UNAVAILABLE``, ``HANDOFF_INVALID``) and all non-client-fault codes keep
    ``echo_message=False`` so external callers receive stable, endpoint/path-free text
    while complete raw diagnostics stay in server-side logs.
    """

    http_status: HTTPStatus
    category: PublicErrorCategory
    public_message: str
    echo_message: bool = False
    allow_field: bool = False


_DEFAULT_ERROR_POLICY = _ErrorCodePolicy(
    HTTPStatus.INTERNAL_SERVER_ERROR,
    PublicErrorCategory.INTERNAL,
    PUBLIC_INTERNAL_ERROR_MESSAGE,
)

# Unified policy table covering every trtllm.engine.v1.ErrorCode.
_ERROR_CODE_POLICY: dict[int, _ErrorCodePolicy] = {
    pb.common_pb2.ERROR_CODE_UNSPECIFIED: _DEFAULT_ERROR_POLICY,
    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Invalid request argument.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_UNSUPPORTED: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Request feature or parameter is not supported by this engine.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Prompt exceeds the model's maximum context length.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE: _DEFAULT_ERROR_POLICY,
    pb.common_pb2.ERROR_CODE_OVERLOADED: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Engine is overloaded; please retry.",
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_DRAINING: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Engine is draining and not accepting new requests.",
    ),
    pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Requested LoRA adapter is not loaded.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_LORA_CONFLICT: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Conflicting LoRA adapter configuration.",
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Failed to load requested LoRA adapter.",
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_ENGINE_DEAD: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.TRANSPORT,
        PUBLIC_ENGINE_UNAVAILABLE_MESSAGE,
    ),
    pb.common_pb2.ERROR_CODE_SLOW_CONSUMER: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Request aborted due to slow response consumption.",
    ),
    pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Referenced input blob is unavailable.",
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_INTERNAL: _DEFAULT_ERROR_POLICY,
    # Disagg error codes (100..149)
    pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Disaggregated serving is unavailable on this engine.",
    ),
    pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Requested disaggregated phase is not supported by this engine.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_HANDOFF_INVALID: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Disaggregated handoff payload is invalid.",
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG: _ErrorCodePolicy(
        HTTPStatus.BAD_REQUEST,
        PublicErrorCategory.CLIENT_FAULT,
        "Requested feature is not supported in disaggregated mode.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_ALREADY_EXISTS: _ErrorCodePolicy(
        HTTPStatus.CONFLICT,
        PublicErrorCategory.CLIENT_FAULT,
        "Disaggregated request id already exists.",
        echo_message=True,
        allow_field=True,
    ),
    pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE: _ErrorCodePolicy(
        HTTPStatus.INTERNAL_SERVER_ERROR,
        PublicErrorCategory.INTERNAL,
        "Disaggregated peer configuration is incompatible.",
    ),
    pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Disaggregated handoff was not found or expired.",
    ),
    pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "Disaggregated peer is unreachable.",
    ),
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED: _ErrorCodePolicy(
        HTTPStatus.SERVICE_UNAVAILABLE,
        PublicErrorCategory.OVERLOAD,
        "KV cache transfer failed.",
    ),
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT: _ErrorCodePolicy(
        HTTPStatus.GATEWAY_TIMEOUT,
        PublicErrorCategory.OVERLOAD,
        "KV cache transfer timed out.",
    ),
}


def _error_code_policy(code: int) -> _ErrorCodePolicy:
    return _ERROR_CODE_POLICY.get(int(code), _DEFAULT_ERROR_POLICY)


def error_code_to_http_status(code: int) -> HTTPStatus:
    """Map trtllm.engine.v1.ErrorCode integer to HTTPStatus."""
    return _error_code_policy(code).http_status


def error_code_to_category(code: int) -> PublicErrorCategory:
    """Map trtllm.engine.v1.ErrorCode integer to PublicErrorCategory."""
    return _error_code_policy(code).category


def error_code_to_public_message(code: int) -> str:
    """Return the stable, endpoint-free public message for ``code``."""
    return _error_code_policy(code).public_message


def is_client_fault_error_code(code: int) -> bool:
    """Return True if ErrorCode represents a 400 Bad Request client error."""
    return _error_code_policy(code).http_status == HTTPStatus.BAD_REQUEST


try:
    from tensorrt_llm.executor.utils import RequestError as _BaseRequestError
except (ImportError, ModuleNotFoundError):
    _BaseRequestError = RuntimeError


class EngineClientError(RuntimeError):
    """Base error for all trtllm.engine.v1 client errors."""


class EngineStartupError(EngineClientError):
    """Startup handshake, readiness, or tokenizer fingerprint check failed."""

    def __init__(self, message: str, *, fatal: bool = True) -> None:
        self.fatal = bool(fatal)
        super().__init__(message)


class EngineProtocolError(EngineClientError):
    """The remote engine violated the trtllm.engine.v1 wire protocol."""


class EngineUnsupportedError(NotImplementedError):
    """An endpoint or feature is not supported on the trtllm.engine.v1 client path (HTTP 501)."""


class EngineRequestError(EngineClientError, _BaseRequestError):
    """Typed per-request error from SubmitAck.rejected, Frame ERROR row, or synthesized stream loss.

    Carries the full trtllm.engine.v1 ErrorInfo fields plus the mapped HTTPStatus and
    ``PublicErrorCategory``. Inherits from ``RequestError`` when available so OpenAI,
    Anthropic, Responses, and Dynamo request handlers recognize per-request rejections natively.
    """

    def __init__(
        self,
        code: int,
        message: str,
        *,
        retry_scope: int = pb.common_pb2.RETRY_SCOPE_NONE,
        field: str | None = None,
        engine_fatal: bool = False,
        http_status: HTTPStatus | None = None,
    ) -> None:
        self.code = int(code)
        self.retry_scope = int(retry_scope)
        self.field = field
        self.engine_message = message
        self.engine_fatal = bool(engine_fatal)
        self.http_status = (
            http_status if http_status is not None else error_code_to_http_status(code)
        )
        self.category = error_code_to_category(self.code)
        try:
            code_name = pb.common_pb2.ErrorCode.Name(self.code)
        except ValueError:
            code_name = str(self.code)
        self.code_name = code_name
        prefix = f"[{code_name}]"
        if field:
            prefix = f"[{code_name} field={field}]"
        super().__init__(f"{prefix} {message}" if message else prefix)

    def __reduce__(self) -> tuple[object, ...]:
        # Rebuild without __init__: ``args`` already holds the formatted message, and
        # ``__dict__`` holds the structured fields that BaseException.__setstate__ restores.
        return (copyreg.__newobj__, (type(self), *self.args), self.__dict__.copy())

    @property
    def status_code(self) -> HTTPStatus:
        """HTTPStatus alias for serving error adaptation."""
        return self.http_status


class EngineValidationError(EngineRequestError, ValueError):
    """Synchronous client-side request validation or capability rejection (HTTP 400).

    Subclasses both ``EngineRequestError`` (hence ``RequestError``) and ``ValueError`` so
    OpenAIServer, Dynamo (which maps ``RequestError`` to HTTP 400 ``InvalidArgument``), and
    callers catching ``ValueError`` all classify pre-submit rejections as client faults.
    """

    def __init__(
        self,
        message: str,
        *,
        code: int = pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        field: str | None = None,
    ) -> None:
        safe_field = sanitize_logical_field_name(field)
        super().__init__(
            code=code,
            message=message,
            retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
            field=safe_field,
            engine_fatal=False,
            http_status=error_code_to_http_status(code),
        )


class EngineUnavailableError(EngineClientError):
    """The remote engine is unavailable (disconnected, draining, overloaded, or dead)."""


# Alias for callers expecting EngineRejectionError as the submission/row rejection error type.
EngineRejectionError = EngineRequestError


def error_info_to_exception(
    error_info: ProtoMessage | object,
    *,
    target: str = "",
    phase: int = pb.common_pb2.PHASE_AGGREGATED,
    accepted: bool = True,
) -> EngineRequestError:
    """Convert common_pb2.ErrorInfo into an endpoint-free EngineRequestError.

    Raw engine diagnostics for non-echoed error codes (overload, disaggregated peer/KV
    transfer, transport, internal, and path-sensitive 4xx codes) and any dropped non-logical
    ``field`` values are logged server-side while the returned exception carries a stable,
    endpoint-free public message.
    """
    code = int(getattr(error_info, "code", pb.common_pb2.ERROR_CODE_UNSPECIFIED))
    if code == pb.common_pb2.ERROR_CODE_UNSPECIFIED:
        code = pb.common_pb2.ERROR_CODE_INTERNAL
    retry_scope = int(getattr(error_info, "retry_scope", pb.common_pb2.RETRY_SCOPE_NONE))
    # Apply phase-aware RetryScope rules defensively if server left UNSPECIFIED/NONE.
    if accepted and phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        if code in (
            pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
            pb.common_pb2.ERROR_CODE_INTERNAL,
            pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
            pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND,
            pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE,
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT,
        ):
            retry_scope = pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
    elif (
        phase == pb.common_pb2.PHASE_CONTEXT_ONLY
        and retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
    ):
        retry_scope = pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    engine_fatal = bool(getattr(error_info, "engine_fatal", False))
    raw_msg = str(getattr(error_info, "message", "") or "")
    has_field_fn = getattr(error_info, "HasField", None)
    raw_field_name = (
        str(getattr(error_info, "field"))
        if callable(has_field_fn) and has_field_fn("field")
        else None
    )

    policy = _error_code_policy(code)
    if raw_field_name is not None and policy.allow_field:
        field_name = sanitize_logical_field_name(raw_field_name)
    else:
        field_name = None

    echo_message = policy.echo_message and not engine_fatal
    if echo_message:
        public_msg = sanitize_public_client_message(raw_msg, fallback=policy.public_message)
    else:
        public_msg = policy.public_message

    # Preserve complete raw diagnostics in server-side logs whenever the engine message
    # or field is withheld, or when the error is non-client-fault / fatal.
    field_dropped = raw_field_name is not None and field_name is None
    if not echo_message or field_dropped or engine_fatal:
        try:
            code_name = pb.common_pb2.ErrorCode.Name(code)
        except ValueError:
            code_name = str(code)
        log_fn = (
            logger.error
            if engine_fatal or policy.category == PublicErrorCategory.INTERNAL
            else logger.warning
        )
        log_fn(
            "Engine error from %s: code=%s retry_scope=%d phase=%d engine_fatal=%s "
            "raw_field=%r raw_message=%r",
            target or "<unknown>",
            code_name,
            retry_scope,
            phase,
            engine_fatal,
            raw_field_name,
            raw_msg,
        )

    return EngineRequestError(
        code=code,
        message=public_msg,
        retry_scope=retry_scope,
        field=field_name,
        engine_fatal=engine_fatal,
    )


@dataclasses.dataclass(slots=True)
class ClientLogprob:
    """Lightweight Logprob fallback compatible with tensorrt_llm.executor.logprobs.Logprob."""

    logprob: float
    rank: int | None = None


@dataclasses.dataclass(slots=True)
class ClientCompletionOutput:
    """Lightweight CompletionOutput compatible with tensorrt_llm.executor.result.CompletionOutput.

    Used when tensorrt_llm.executor.result cannot be imported (for example pure-CPU environments
    without torch or C++ bindings).
    """

    index: int
    text: str = ""
    token_ids: list[int] = dataclasses.field(default_factory=list)
    cumulative_logprob: float | None = None
    logprobs: list[object] = dataclasses.field(default_factory=list)
    prompt_logprobs: list[object] | None = dataclasses.field(default_factory=list)
    finish_reason: Literal["stop", "length", "timeout", "cancelled"] | None = None
    stop_reason: int | str | None = None
    generation_logits: object = None
    additional_context_outputs: dict[str, object] | None = None
    additional_generation_outputs: dict[str, object] | None = None
    disaggregated_params: object = None
    request_perf_metrics: object = None
    _last_text_len: int = dataclasses.field(default=0, init=False, repr=False)
    _last_token_ids_len: int = dataclasses.field(default=0, init=False, repr=False)
    _last_logprobs_len: int = dataclasses.field(default=0, init=False, repr=False)
    _postprocess_result: object = None
    _spec_dec_counters: object = dataclasses.field(default=None, init=False, repr=False)

    @property
    def length(self) -> int:
        return len(self.token_ids)

    @property
    def routed_experts(self) -> object:
        outs = self.additional_generation_outputs
        if not outs or "routed_experts" not in outs:
            return None
        return outs["routed_experts"]

    @property
    def text_diff(self) -> str:
        return self.text[self._last_text_len :]

    @property
    def token_ids_diff(self) -> list[int]:
        return self.token_ids[self._last_token_ids_len :]

    @property
    def logprobs_diff(self) -> list[object]:
        return self.logprobs[self._last_logprobs_len :]


_LOGPROB_CLS: type | None = None
_COMPLETION_OUTPUT_CLS: type | None = None


def make_logprob(logprob: float, rank: int | None = None) -> object:
    """Instantiate native executor.logprobs.Logprob if available, else ClientLogprob."""
    global _LOGPROB_CLS
    if _LOGPROB_CLS is None:
        try:
            from tensorrt_llm.executor.logprobs import Logprob

            _LOGPROB_CLS = Logprob
        except (ImportError, ModuleNotFoundError):
            _LOGPROB_CLS = ClientLogprob
    return _LOGPROB_CLS(logprob=logprob, rank=rank)


def make_completion_output(index: int) -> object:
    """Instantiate native llmapi.engine_client.result.CompletionOutput if available, else ClientCompletionOutput."""
    global _COMPLETION_OUTPUT_CLS
    if _COMPLETION_OUTPUT_CLS is None:
        try:
            from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

            _COMPLETION_OUTPUT_CLS = CompletionOutput
        except (ImportError, ModuleNotFoundError):
            _COMPLETION_OUTPUT_CLS = ClientCompletionOutput
    return _COMPLETION_OUTPUT_CLS(index=index)
