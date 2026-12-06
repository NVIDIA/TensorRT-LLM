# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors, HTTP status mappings, and lightweight result types for the trtllm.engine.v1 client."""

from __future__ import annotations

import dataclasses
import re
from http import HTTPStatus
from typing import Literal

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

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
    "error_code_to_http_status",
    "error_info_to_exception",
    "is_client_fault_error_code",
    "make_completion_output",
    "make_logprob",
    "redact_addresses",
]

_GRPC_ADDRESS_RE = re.compile(r"\b(?:ipv4|ipv6|unix|unix-abstract|dns|vsock):\S+")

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


def redact_addresses(text: str, target: str = "") -> str:
    """Replace engine endpoint and gRPC peer address strings with '<engine>'."""
    if target:
        text = text.replace(target, "<engine>")
    return _GRPC_ADDRESS_RE.sub("<engine>", text)


def error_code_to_http_status(code: int) -> HTTPStatus:
    """Map trtllm.engine.v1.ErrorCode integer to HTTPStatus."""
    return _ERROR_CODE_HTTP_STATUS.get(int(code), HTTPStatus.INTERNAL_SERVER_ERROR)


def is_client_fault_error_code(code: int) -> bool:
    """Return True if ErrorCode represents a 400 Bad Request client error."""
    return int(code) in _CLIENT_FAULT_CODES


class EngineClientError(RuntimeError):
    """Base error for all trtllm.engine.v1 client errors."""


class EngineStartupError(EngineClientError):
    """Startup handshake, readiness, or tokenizer fingerprint check failed."""


class EngineProtocolError(EngineClientError):
    """The remote engine violated the trtllm.engine.v1 wire protocol."""


class EngineUnsupportedError(NotImplementedError):
    """An endpoint or feature is not supported on the trtllm.engine.v1 client path (HTTP 501)."""


class EngineRequestError(EngineClientError):
    """Typed per-request error from SubmitAck.rejected, Frame ERROR row, or synthesized stream loss.

    Carries the full trtllm.engine.v1 ErrorInfo fields plus the mapped HTTPStatus.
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
        try:
            code_name = pb.common_pb2.ErrorCode.Name(self.code)
        except ValueError:
            code_name = str(self.code)
        self.code_name = code_name
        prefix = f"[{code_name}]"
        if field:
            prefix = f"[{code_name} field={field}]"
        super().__init__(f"{prefix} {message}" if message else prefix)

    @property
    def status_code(self) -> HTTPStatus:
        """HTTPStatus alias for serving error adaptation."""
        return self.http_status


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
    """Convert common_pb2.ErrorInfo into EngineRequestError with phase-aware retry_scope rules."""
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

    field_name = (
        getattr(error_info, "field")
        if hasattr(error_info, "HasField") and error_info.HasField("field")  # type: ignore[union-attr]
        else None
    )
    msg = redact_addresses(str(getattr(error_info, "message", "")), target)
    return EngineRequestError(
        code=code,
        message=msg,
        retry_scope=retry_scope,
        field=field_name,
        engine_fatal=bool(getattr(error_info, "engine_fatal", False)),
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


def make_logprob(logprob: float, rank: int | None = None) -> object:
    """Instantiate native executor.logprobs.Logprob if available, else ClientLogprob."""
    try:
        from tensorrt_llm.executor.logprobs import Logprob

        return Logprob(logprob=logprob, rank=rank)
    except (ImportError, ModuleNotFoundError):
        return ClientLogprob(logprob=logprob, rank=rank)


def make_completion_output(index: int) -> object:
    """Instantiate native executor.result.CompletionOutput if available, else ClientCompletionOutput."""
    try:
        from tensorrt_llm.executor.result import CompletionOutput

        return CompletionOutput(index=index)
    except (ImportError, ModuleNotFoundError):
        return ClientCompletionOutput(index=index)
