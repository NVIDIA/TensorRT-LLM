# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors, HTTP status mappings, and lightweight result types for the trtllm.engine.v1 client."""

from __future__ import annotations

import copyreg
import dataclasses
import ipaddress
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

_IPV6_ZONE_RE = re.compile(r"^(?:25)?[A-Za-z0-9_.-]+$")
_IPV6_LITERAL_PAT = r"(?=[0-9a-fA-F:.]*:)[0-9a-fA-F:.]+(?:%(?:25)?[A-Za-z0-9_.-]+)?"
_SCHEME_CHAR_CLASS = r"[^\s\"'<>()\[\]{},;]"
_IPV_ENTRY_PAT = rf"(?:\[{_IPV6_LITERAL_PAT}\](?::\d+)?|(?:\d{{1,3}}\.){{3}}\d{{1,3}}(?::\d+)?|{_IPV6_LITERAL_PAT})"
_GRPC_ADDRESS_RE = re.compile(
    rf"(?:\b(?:ipv4|ipv6):(?:///)?(?:{_IPV_ENTRY_PAT}(?:,{_IPV_ENTRY_PAT})*|{_SCHEME_CHAR_CLASS}+)"
    rf"|\bdns:(?:{_SCHEME_CHAR_CLASS}|\[{_IPV6_LITERAL_PAT}\])+"
    rf"|\b(?:unix|unix-abstract|vsock):{_SCHEME_CHAR_CLASS}+"
    rf"|(?<!\w)\[\s*{_IPV6_LITERAL_PAT}\s*\]:\d+\b"
    rf"|\b(?:\d{{1,3}}\.){{3}}\d{{1,3}}:\d+\b)"
)
_MAX_IPV6_SCAN_CHARS = 64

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


def _is_valid_ipv6_literal(text: str) -> bool:
    """Return True if ``text`` is a valid bare IPv6 literal with an optional RFC 6874 zone."""
    base, sep, zone = text.partition("%")
    if sep and not _IPV6_ZONE_RE.fullmatch(zone):
        return False
    try:
        ipaddress.IPv6Address(base)
        return True
    except ValueError:
        return False


def _append_ipv6_variants(
    raw_host: str,
    exact_variants: list[str],
    ipv6_variants: list[str],
) -> None:
    stripped_host = (
        raw_host[1:-1].strip() if raw_host.startswith("[") and raw_host.endswith("]") else raw_host
    )
    if not stripped_host:
        return
    if raw_host.startswith("[") and raw_host.endswith("]"):
        exact_variants.append(raw_host)
    if ":" not in stripped_host:
        return
    exact_variants.append(f"[{stripped_host}]")
    ipv6_variants.append(stripped_host)
    base_v6, sep_pct, zone = stripped_host.partition("%")
    if sep_pct and base_v6:
        ipv6_variants.append(base_v6)
        exact_variants.append(f"[{base_v6}]")
        # Interoperate between RFC 6874 percent-encoded "%25zone" and raw "%zone" log forms.
        if zone.startswith("25") and len(zone) > 2:
            raw_zone_host = f"{base_v6}%{zone[2:]}"
            ipv6_variants.append(raw_zone_host)
            exact_variants.append(f"[{raw_zone_host}]")
        elif zone:
            enc_zone_host = f"{base_v6}%25{zone}"
            ipv6_variants.append(enc_zone_host)
            exact_variants.append(f"[{enc_zone_host}]")


def _append_host_variants(
    host_port: str,
    exact_variants: list[str],
    anchored_variants: list[str],
    ipv6_variants: list[str],
) -> None:
    if not host_port or host_port.startswith("/") or "://" in host_port:
        return
    if host_port.startswith("[") and host_port.endswith("]"):
        _append_ipv6_variants(host_port, exact_variants, ipv6_variants)
        return
    host_part, sep, port_part = host_port.rpartition(":")
    if not (sep and host_part and port_part.isdigit()):
        return
    if host_part.startswith("[") and host_part.endswith("]"):
        _append_ipv6_variants(host_part, exact_variants, ipv6_variants)
        return
    if ":" in host_part:
        if _is_valid_ipv6_literal(host_port):
            _append_ipv6_variants(host_port, exact_variants, ipv6_variants)
        return
    if len(host_part) >= 4:
        anchored_variants.append(host_part)


def _add_endpoint_token(
    token: str,
    exact_variants: list[str],
    anchored_variants: list[str],
    ipv6_variants: list[str],
) -> None:
    """Classify a parsed host[:port] or path fragment as exact, word-anchored, or bare IPv6."""
    if not token:
        return
    if token.startswith("/"):
        exact_variants.append(token)
        return
    if token.startswith("[") and token.endswith("]"):
        _append_ipv6_variants(token, exact_variants, ipv6_variants)
        return
    host_part, sep, port_part = token.rpartition(":")
    if sep and host_part and port_part.isdigit():
        if host_part.startswith("[") and host_part.endswith("]"):
            exact_variants.append(token)
            return
        if ":" not in host_part:
            exact_variants.append(token)
            return
    if ":" in token and _is_valid_ipv6_literal(token):
        _append_ipv6_variants(token, exact_variants, ipv6_variants)
        return
    if len(token) >= 4:
        anchored_variants.append(token)


def _redact_ipv6_variant(text: str, variant: str) -> str:
    """Redact a bare IPv6 literal only on full-token IPv6 boundaries.

    Preserves adjacent non-hex words (e.g. ``ns::1``, ``::1ms``, ``fe80::1%enp0s3``) and
    longer IPv6 addresses sharing a prefix/suffix (e.g. ``fe80::1``, ``::1:2``, ``2001:db8::1``),
    while still redacting addresses preceded by labels (e.g. ``backend:fd00::1``,
    ``node1:fd00::1``) or followed by punctuation (``fd00::1: refused``, ``fd00::1.``).
    """
    pattern = re.compile(re.escape(variant), flags=re.IGNORECASE)
    has_zone = "%" in variant

    def _replace(match: re.Match[str]) -> str:
        start, end = match.span()
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_-"):
            return match.group(0)
        if end < len(text) and (text[end].isalnum() or text[end] in "_%-"):
            return match.group(0)
        if end < len(text):
            nxt = text[end]
            if nxt == ":" and not has_zone:
                if end + 1 < len(text) and text[end + 1] == ":":
                    return match.group(0)
                j = end + 1
                j_limit = min(len(text), end + _MAX_IPV6_SCAN_CHARS)
                while j < j_limit and (text[j].isalnum() or text[j] in "_-:."):
                    j += 1
                ext = text[start:j].rstrip(":.")
                if len(ext) > end - start and _is_valid_ipv6_literal(ext):
                    return match.group(0)
            elif nxt == "." and end + 1 < len(text):
                if has_zone:
                    if text[end + 1].isalnum() or text[end + 1] in "_-":
                        return match.group(0)
                elif text[end + 1].isdigit():
                    return match.group(0)
        if start > 0 and text[start - 1] == ":":
            if start >= 2 and text[start - 2] == ":":
                return match.group(0)
            i = start - 1
            i_limit = max(0, start - _MAX_IPV6_SCAN_CHARS)
            while i > i_limit and (text[i - 1].isalnum() or text[i - 1] in "_-:."):
                i -= 1
            prefix = text[i : start - 1]
            if prefix:
                # Inspect the full prefix first; if an outer non-IPv6 label precedes a real
                # IPv6 prefix (e.g. "peer:2001:db8::1"), test colon-delimited suffixes of the
                # prefix as well so "db8::1" does not corrupt "2001:db8::1".
                if _is_valid_ipv6_literal(f"{prefix}:{text[start:end]}"):
                    return match.group(0)
                if ":" in prefix:
                    sep_pos = prefix.find(":")
                    while sep_pos != -1:
                        suffix = prefix[sep_pos + 1 :]
                        if suffix and _is_valid_ipv6_literal(f"{suffix}:{text[start:end]}"):
                            return match.group(0)
                        sep_pos = prefix.find(":", sep_pos + 1)
        return "<engine>"

    return pattern.sub(_replace, text)


def redact_addresses(text: str, target: str = "") -> str:
    """Replace engine endpoint, bare UDS/host forms, and gRPC peer addresses with '<engine>'."""
    if target:
        exact_variants: list[str] = []
        anchored_variants: list[str] = []
        ipv6_variants: list[str] = []
        pre_regex_exact_paths: list[str] = []
        is_scheme_target = target.startswith(
            ("unix:", "unix-abstract:", "dns:", "ipv4:", "ipv6:", "vsock:")
        )
        is_bare_ipv6_target = not is_scheme_target and _is_valid_ipv6_literal(target)
        if is_bare_ipv6_target:
            _append_ipv6_variants(target, exact_variants, ipv6_variants)
        else:
            exact_variants.append(target)

        if target.startswith("unix:///"):
            uds_path = target[len("unix://") :]
            if len(uds_path) > 1:
                exact_variants.append(uds_path)
                pre_regex_exact_paths.append(uds_path)
        elif target.startswith("unix://"):
            rest = target[len("unix://") :]
            authority, slash, path_rest = rest.partition("/")
            if authority:
                _add_endpoint_token(authority, exact_variants, anchored_variants, ipv6_variants)
            if slash and path_rest:
                uds_path = f"/{path_rest}"
                exact_variants.append(uds_path)
                pre_regex_exact_paths.append(uds_path)
        elif target.startswith("unix:"):
            uds_rest = target[len("unix:") :]
            if uds_rest.startswith("/"):
                if len(uds_rest) > 1:
                    exact_variants.append(uds_rest)
                    pre_regex_exact_paths.append(uds_rest)
            elif len(uds_rest) >= 4:
                anchored_variants.append(uds_rest)
        elif target.startswith("unix-abstract:"):
            abstract_name = target[len("unix-abstract:") :]
            if len(abstract_name) >= 4:
                anchored_variants.append(abstract_name)
        elif target.startswith("dns://"):
            # RFC/gRPC dns target: dns://[authority]/host[:port]
            rest = target[len("dns://") :]
            authority, slash, path_target = rest.partition("/")
            if authority:
                _add_endpoint_token(authority, exact_variants, anchored_variants, ipv6_variants)
            if slash and path_target:
                _add_endpoint_token(path_target, exact_variants, anchored_variants, ipv6_variants)
        elif target.startswith("dns:"):
            _add_endpoint_token(
                target[len("dns:") :].lstrip("/"),
                exact_variants,
                anchored_variants,
                ipv6_variants,
            )
        elif target.startswith(("ipv4:", "ipv6:")):
            addr_list = target.split(":", 1)[1].lstrip("/")
            if addr_list:
                if "," in addr_list:
                    exact_variants.append(addr_list)
                for item in addr_list.split(","):
                    _add_endpoint_token(
                        item.strip(), exact_variants, anchored_variants, ipv6_variants
                    )

        # Preserve exact scheme-prefixed targets (e.g. UDS paths with parentheses) and exact
        # bare absolute UDS socket paths (not preceded by a unix: URI prefix, which
        # _GRPC_ADDRESS_RE replaces as a single unit) before generic regex redaction, then
        # run _GRPC_ADDRESS_RE before bare host:port / host variants so forms like
        # "ipv4:10.0.0.1:9000" are replaced as a single unit when target is "10.0.0.1:9000".
        if is_scheme_target:
            text = re.sub(re.escape(target), "<engine>", text, flags=re.IGNORECASE)
        for uds_path in sorted(set(pre_regex_exact_paths), key=len, reverse=True):
            text = re.sub(
                rf"(?<!unix:)(?<!unix://){re.escape(uds_path)}",
                "<engine>",
                text,
                flags=re.IGNORECASE,
            )
        text = _GRPC_ADDRESS_RE.sub("<engine>", text)
        if not is_bare_ipv6_target:
            text = re.sub(re.escape(target), "<engine>", text, flags=re.IGNORECASE)

        for v in list(exact_variants):
            _append_host_variants(v, exact_variants, anchored_variants, ipv6_variants)

        # Pair each variant with its matching mode: "exact" (absolute path / host:port / [ipv6]),
        # "word" (bare hostnames and relative/abstract UDS names), or "ipv6" (bare IPv6 literals).
        candidates: dict[str, Literal["exact", "word", "ipv6"]] = {}
        for variant in exact_variants:
            if variant and (is_bare_ipv6_target or variant != target):
                candidates[variant] = "exact"
        for ipv6_host in ipv6_variants:
            if ipv6_host and ipv6_host not in candidates:
                candidates[ipv6_host] = "ipv6"
        for host in anchored_variants:
            if host and host not in candidates:
                candidates[host] = "word"

        for variant, mode in sorted(candidates.items(), key=lambda kv: len(kv[0]), reverse=True):
            if mode == "ipv6":
                text = _redact_ipv6_variant(text, variant)
            elif mode == "word":
                escaped = re.escape(variant)
                text = re.sub(
                    f"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])",
                    "<engine>",
                    text,
                    flags=re.IGNORECASE,
                )
            else:
                text = re.sub(re.escape(variant), "<engine>", text, flags=re.IGNORECASE)
        return text
    return _GRPC_ADDRESS_RE.sub("<engine>", text)


def error_code_to_http_status(code: int) -> HTTPStatus:
    """Map trtllm.engine.v1.ErrorCode integer to HTTPStatus."""
    return _ERROR_CODE_HTTP_STATUS.get(int(code), HTTPStatus.INTERNAL_SERVER_ERROR)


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

    Carries the full trtllm.engine.v1 ErrorInfo fields plus the mapped HTTPStatus.
    Inherits from ``RequestError`` when available so OpenAI/Anthropic/Responses
    stream classifiers recognize engine-side rejections natively.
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

    def __reduce__(self) -> tuple[object, ...]:
        # Rebuild without __init__: ``args`` already holds the formatted message, and
        # ``__dict__`` holds the structured fields that BaseException.__setstate__ restores.
        return (copyreg.__newobj__, (type(self), *self.args), self.__dict__.copy())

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

    has_field_fn = getattr(error_info, "HasField", None)
    raw_field_name = (
        str(getattr(error_info, "field"))
        if callable(has_field_fn) and has_field_fn("field")
        else None
    )
    field_name = redact_addresses(raw_field_name, target) if raw_field_name is not None else None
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
