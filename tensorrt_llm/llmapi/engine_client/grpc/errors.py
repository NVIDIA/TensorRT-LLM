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

# Mapping from trtllm.engine.v1 ErrorCode to native-compatible HTTPStatus.
_ERROR_CODE_HTTP_STATUS: dict[int, HTTPStatus] = {
    pb.common_pb2.ERROR_CODE_UNSPECIFIED: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_OVERLOADED: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_DRAINING: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_LORA_CONFLICT: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_ENGINE_DEAD: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_SLOW_CONSUMER: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_INTERNAL: HTTPStatus.INTERNAL_SERVER_ERROR,
    # Disagg error codes (100..149)
    pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_HANDOFF_INVALID: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG: HTTPStatus.BAD_REQUEST,
    pb.common_pb2.ERROR_CODE_ALREADY_EXISTS: HTTPStatus.CONFLICT,
    pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE: HTTPStatus.INTERNAL_SERVER_ERROR,
    pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED: HTTPStatus.SERVICE_UNAVAILABLE,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT: HTTPStatus.GATEWAY_TIMEOUT,
}

# Codes that map to HTTP 400 (client/request fault).
_CLIENT_FAULT_CODES: frozenset[int] = frozenset(
    {
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
        pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
        pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED,
        pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE,
        pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
    }
)

# Client-fault codes whose engine-provided text is actionable for callers.
# Path/signature-sensitive 4xx codes (LORA_LOAD_FAILED, BLOB_UNAVAILABLE, HANDOFF_INVALID)
# intentionally use static endpoint/path-free public messages instead of echoing raw text.
_ECHO_CLIENT_MESSAGE_CODES: frozenset[int] = frozenset(
    {
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
        pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
        pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
    }
)

_ERROR_CODE_CATEGORY: dict[int, PublicErrorCategory] = {
    pb.common_pb2.ERROR_CODE_UNSPECIFIED: PublicErrorCategory.INTERNAL,
    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE: PublicErrorCategory.INTERNAL,
    pb.common_pb2.ERROR_CODE_OVERLOADED: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_DRAINING: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_LORA_CONFLICT: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_ENGINE_DEAD: PublicErrorCategory.TRANSPORT,
    pb.common_pb2.ERROR_CODE_SLOW_CONSUMER: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_INTERNAL: PublicErrorCategory.INTERNAL,
    pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_HANDOFF_INVALID: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_ALREADY_EXISTS: PublicErrorCategory.CLIENT_FAULT,
    pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE: PublicErrorCategory.INTERNAL,
    pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED: PublicErrorCategory.OVERLOAD,
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT: PublicErrorCategory.OVERLOAD,
}

# Stable, endpoint-free default public messages keyed by ErrorCode.
_ERROR_CODE_PUBLIC_MESSAGE: dict[int, str] = {
    pb.common_pb2.ERROR_CODE_UNSPECIFIED: PUBLIC_INTERNAL_ERROR_MESSAGE,
    pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT: "Invalid request argument.",
    pb.common_pb2.ERROR_CODE_UNSUPPORTED: "Request feature or parameter is not supported by this engine.",
    pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG: "Prompt exceeds the model's maximum context length.",
    pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE: PUBLIC_INTERNAL_ERROR_MESSAGE,
    pb.common_pb2.ERROR_CODE_OVERLOADED: "Engine is overloaded; please retry.",
    pb.common_pb2.ERROR_CODE_DRAINING: "Engine is draining and not accepting new requests.",
    pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED: "Requested LoRA adapter is not loaded.",
    pb.common_pb2.ERROR_CODE_LORA_CONFLICT: "Conflicting LoRA adapter configuration.",
    pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED: "Failed to load requested LoRA adapter.",
    pb.common_pb2.ERROR_CODE_ENGINE_DEAD: PUBLIC_ENGINE_UNAVAILABLE_MESSAGE,
    pb.common_pb2.ERROR_CODE_SLOW_CONSUMER: "Request aborted due to slow response consumption.",
    pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE: "Referenced input blob is unavailable.",
    pb.common_pb2.ERROR_CODE_INTERNAL: PUBLIC_INTERNAL_ERROR_MESSAGE,
    pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE: "Disaggregated serving is unavailable on this engine.",
    pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED: "Requested disaggregated phase is not supported by this engine.",
    pb.common_pb2.ERROR_CODE_HANDOFF_INVALID: "Disaggregated handoff payload is invalid.",
    pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG: "Requested feature is not supported in disaggregated mode.",
    pb.common_pb2.ERROR_CODE_ALREADY_EXISTS: "Disaggregated request id already exists.",
    pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE: "Disaggregated peer configuration is incompatible.",
    pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND: "Disaggregated handoff was not found or expired.",
    pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE: "Disaggregated peer is unreachable.",
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED: "KV cache transfer failed.",
    pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT: "KV cache transfer timed out.",
}

# Codes that allow an allowlisted logical ``field`` name on the public error.
_PUBLIC_FIELD_CODES: frozenset[int] = _CLIENT_FAULT_CODES | frozenset(
    {
        pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
        pb.common_pb2.ERROR_CODE_OVERLOADED,
    }
)


def error_code_to_http_status(code: int) -> HTTPStatus:
    """Map trtllm.engine.v1.ErrorCode integer to HTTPStatus."""
    return _ERROR_CODE_HTTP_STATUS.get(int(code), HTTPStatus.INTERNAL_SERVER_ERROR)


def error_code_to_category(code: int) -> PublicErrorCategory:
    """Map trtllm.engine.v1.ErrorCode integer to PublicErrorCategory."""
    return _ERROR_CODE_CATEGORY.get(int(code), PublicErrorCategory.INTERNAL)


def error_code_to_public_message(code: int) -> str:
    """Return the stable, endpoint-free public message for ``code``."""
    return _ERROR_CODE_PUBLIC_MESSAGE.get(int(code), PUBLIC_INTERNAL_ERROR_MESSAGE)


def is_client_fault_error_code(code: int) -> bool:
    """Return True if ErrorCode represents a 400 Bad Request client error."""
    return int(code) in _CLIENT_FAULT_CODES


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

    if raw_field_name is not None and code in _PUBLIC_FIELD_CODES:
        field_name = sanitize_logical_field_name(raw_field_name)
    else:
        field_name = None

    fallback_msg = error_code_to_public_message(code)
    echo_message = code in _ECHO_CLIENT_MESSAGE_CODES and not engine_fatal
    if echo_message:
        public_msg = sanitize_public_client_message(raw_msg, fallback=fallback_msg)
    else:
        public_msg = fallback_msg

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
            if engine_fatal or error_code_to_category(code) == PublicErrorCategory.INTERNAL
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
