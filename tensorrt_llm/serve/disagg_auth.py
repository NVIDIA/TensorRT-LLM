# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import binascii
import hashlib
import hmac
import json
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import TypeVar, overload

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.conversation_id import (
    SUBAGENT_AFFINITY_HEADER,
    extract_subagent_affinity_id_from_headers,
    get_request_conversation_id,
    get_request_subagent_affinity_id,
)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionResponse,
    CompletionResponse,
    DisaggregatedParams,
    ResponsesResponse,
    UCompletionRequest,
)

INTERNAL_DISAGG_AUTH_HEADER = "x-trtllm-disagg-auth"
SUBAGENT_AFFINITY_AUTH_HEADER = "x-trtllm-subagent-affinity-auth"
SIGNED_HANDOFF_OPAQUE_MAGIC = b"\x00TRTLLM_SH1\x00"
_SIGNED_HANDOFF_B64_PREFIX = base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC).decode("ascii")
_SIGNED_HANDOFF_B64_PREFIX_LEN = len(_SIGNED_HANDOFF_B64_PREFIX)
_BASE64_DATA_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
_REDACTED_OPAQUE_STATE = "[REDACTED]"
_OPAQUE_STATE_FIELD_NAMES = frozenset({"encoded_opaque_state", "opaque_state"})
_OPAQUE_STATE_KV_RE = re.compile(
    r"""(["']?(?:encoded_)?opaque_state["']?\s*[:=]\s*)"""
    r"""(?:b?"(?:\\.|[^"\\])+"|b?'(?:\\.|[^'\\])+')"""
)
_SIGNED_HANDOFF_B64_RE = re.compile(re.escape(_SIGNED_HANDOFF_B64_PREFIX) + r"[A-Za-z0-9+/=]*")
_QUOTED_LITERAL_RE = re.compile(r'b?"(?:\\.|[^"\\])*"|' + r"b?'(?:\\.|[^'\\])*'")
_RAW_MAGIC_RE = re.compile(r"""(?:\x00|\\x00)TRTLLM_SH1(?:\x00|\\x00)[^\s'",}\])]*""")
_SIGNATURE_PREFIX = "sha256="
_INTERNAL_DISAGG_AUTH_FIELDS = ("encoded_opaque_state", "ctx_info_endpoint")
_MISSING_AUTH_KEY_WARNING = (
    "Internal disaggregated authentication key is required for protected "
    "disaggregated request fields. In a future release the requirement to "
    "use internal_request_auth_key will be enforced. Please update workflow "
    "accordingly."
)
_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR = (
    "SignedHandoff disaggregated opaque state requires internal_request_auth_key"
)
_ResponseT = TypeVar(
    "_ResponseT", bound=ChatCompletionResponse | CompletionResponse | ResponsesResponse
)


def is_signed_handoff_opaque_state(encoded_opaque_state: object) -> bool:
    """Return whether ``encoded_opaque_state`` begins with ``SIGNED_HANDOFF_OPAQUE_MAGIC``."""
    if not isinstance(encoded_opaque_state, str) or not encoded_opaque_state.isascii():
        return False
    prefix = encoded_opaque_state[:_SIGNED_HANDOFF_B64_PREFIX_LEN]
    if len(prefix) < _SIGNED_HANDOFF_B64_PREFIX_LEN or not all(
        ch in _BASE64_DATA_CHARS for ch in prefix
    ):
        chars: list[str] = []
        for ch in encoded_opaque_state:
            if ch in _BASE64_DATA_CHARS:
                chars.append(ch)
                if len(chars) == _SIGNED_HANDOFF_B64_PREFIX_LEN:
                    break
            elif ch == "=" and chars:
                return False
        if len(chars) < _SIGNED_HANDOFF_B64_PREFIX_LEN:
            return False
        prefix = "".join(chars)
    try:
        return base64.b64decode(prefix, validate=True) == SIGNED_HANDOFF_OPAQUE_MAGIC
    except (binascii.Error, ValueError):
        return False


def _request_has_signed_handoff_opaque_state(request: UCompletionRequest) -> bool:
    params = getattr(request, "disaggregated_params", None)
    return params is not None and is_signed_handoff_opaque_state(
        getattr(params, "encoded_opaque_state", None)
    )


def is_context_only_disagg_params(disaggregated_params: object) -> bool:
    """Return whether ``disaggregated_params`` represents a ``context_only`` handoff."""
    request_type = getattr(disaggregated_params, "request_type", None)
    return isinstance(request_type, str) and request_type.lower() == "context_only"


def _redact_quoted_magic(match: re.Match[str]) -> str:
    token = match.group(0)
    if "\x00TRTLLM_SH1\x00" in token or r"\x00TRTLLM_SH1\x00" in token:
        return f'"{_REDACTED_OPAQUE_STATE}"'
    return token


def redact_opaque_state_text(text: str) -> str:
    """Scrub ``encoded_opaque_state`` values and SignedHandoff envelopes from text."""
    if not text:
        return text
    if "opaque_state" in text:
        text = _OPAQUE_STATE_KV_RE.sub(rf'\1"{_REDACTED_OPAQUE_STATE}"', text)
    if _SIGNED_HANDOFF_B64_PREFIX in text:
        text = _SIGNED_HANDOFF_B64_RE.sub(_REDACTED_OPAQUE_STATE, text)
    if "TRTLLM_SH1" in text:
        text = _QUOTED_LITERAL_RE.sub(_redact_quoted_magic, text)
        text = _RAW_MAGIC_RE.sub(_REDACTED_OPAQUE_STATE, text)
    return text


@overload
def redact_opaque_state_chunk(chunk: bytes) -> bytes: ...


@overload
def redact_opaque_state_chunk(chunk: str) -> str: ...


def redact_opaque_state_chunk(chunk: str | bytes) -> str | bytes:
    """Scrub opaque-state values and SignedHandoff envelopes from an SSE chunk."""
    if isinstance(chunk, bytes):
        if (
            b"opaque_state" not in chunk
            and _SIGNED_HANDOFF_B64_PREFIX.encode("ascii") not in chunk
            and b"TRTLLM_SH1" not in chunk
        ):
            return chunk
        return redact_opaque_state_text(chunk.decode("utf-8", errors="replace")).encode("utf-8")
    return redact_opaque_state_text(chunk)


def redact_validation_error(exc: BaseException) -> str:
    """Format a validation exception with any opaque-state inputs redacted."""
    errors_fn = getattr(exc, "errors", None)
    if callable(errors_fn):
        try:
            errors = errors_fn()
        except (TypeError, ValueError, RuntimeError):
            errors = None
        if isinstance(errors, Sequence):
            changed = False
            sanitized: list[object] = []
            for err in errors:
                if (
                    isinstance(err, Mapping)
                    and isinstance(loc := err.get("loc"), (tuple, list))
                    and any(isinstance(p, str) and p in _OPAQUE_STATE_FIELD_NAMES for p in loc)
                    and err.get("input") is not None
                ):
                    sanitized.append({**err, "input": _REDACTED_OPAQUE_STATE})
                    changed = True
                else:
                    sanitized.append(err)
            if changed:
                return redact_opaque_state_text(str(sanitized))
    return redact_opaque_state_text(str(exc))


def _redact_params_copy(
    params: DisaggregatedParams | None, *, preserve_context_only: bool = False
) -> DisaggregatedParams | None:
    if params is None or params.encoded_opaque_state is None:
        return params
    if preserve_context_only and is_context_only_disagg_params(params):
        return params
    return params.model_copy(update={"encoded_opaque_state": None})


def redact_response_opaque_state(
    response: _ResponseT, *, preserve_context_only: bool = False
) -> _ResponseT:
    """Return ``response`` with ``encoded_opaque_state`` cleared when disallowed."""
    if isinstance(response, (ChatCompletionResponse, CompletionResponse)):
        new_choices: list[object] | None = None
        for idx, choice in enumerate(response.choices):
            redacted = _redact_params_copy(
                choice.disaggregated_params, preserve_context_only=preserve_context_only
            )
            if redacted is not choice.disaggregated_params:
                if new_choices is None:
                    new_choices = list(response.choices)
                new_choices[idx] = choice.model_copy(update={"disaggregated_params": redacted})
        return (
            response.model_copy(update={"choices": new_choices})
            if new_choices is not None
            else response
        )
    if isinstance(response, ResponsesResponse):
        redacted = _redact_params_copy(
            response.disaggregated_params, preserve_context_only=preserve_context_only
        )
        if redacted is not response.disaggregated_params:
            return response.model_copy(update={"disaggregated_params": redacted})
    return response


def redact_dumped_response_opaque_state(payload: dict[str, object]) -> dict[str, object]:
    """Clear ``encoded_opaque_state`` in a serialized response dict in-place."""
    containers: list[object] = [payload]
    choices = payload.get("choices")
    if isinstance(choices, list):
        containers.extend(choices)
    for item in containers:
        if isinstance(item, dict):
            params = item.get("disaggregated_params")
            if isinstance(params, dict) and params.get("encoded_opaque_state") is not None:
                params["encoded_opaque_state"] = None
    return payload


def get_internal_disagg_auth_fields() -> tuple[str, ...]:
    return _INTERNAL_DISAGG_AUTH_FIELDS


def _warn_missing_auth_key() -> None:
    warnings.warn(_MISSING_AUTH_KEY_WARNING, FutureWarning, stacklevel=2)


def request_requires_internal_disagg_auth(request: UCompletionRequest) -> bool:
    disaggregated_params = getattr(request, "disaggregated_params", None)
    return disaggregated_params is not None and any(
        getattr(disaggregated_params, field_name) is not None
        for field_name in get_internal_disagg_auth_fields()
    )


def _canonical_ctx_info_endpoint(endpoint: object) -> object:
    if isinstance(endpoint, list):
        return endpoint[0] if endpoint else None
    return endpoint


def _auth_payload(request: UCompletionRequest) -> bytes:
    disaggregated_params = request.disaggregated_params
    payload = {
        field_name: _canonical_ctx_info_endpoint(value)
        if field_name == "ctx_info_endpoint"
        else value
        for field_name in get_internal_disagg_auth_fields()
        for value in [getattr(disaggregated_params, field_name)]
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sign_request(internal_disagg_auth_key: str, request: UCompletionRequest) -> str:
    signature = hmac.new(
        internal_disagg_auth_key.encode("utf-8"), _auth_payload(request), hashlib.sha256
    ).hexdigest()
    return f"{_SIGNATURE_PREFIX}{signature}"


def build_internal_disagg_auth_headers(
    internal_disagg_auth_key: str | None,
    request: UCompletionRequest,
) -> dict[str, str]:
    if not request_requires_internal_disagg_auth(request):
        return {}
    if not internal_disagg_auth_key:
        if _request_has_signed_handoff_opaque_state(request):
            raise ValueError(_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR)
        _warn_missing_auth_key()
        return {}
    return {INTERNAL_DISAGG_AUTH_HEADER: _sign_request(internal_disagg_auth_key, request)}


def validate_internal_disagg_request(
    internal_disagg_auth_key: str | None,
    request: UCompletionRequest,
    headers: Mapping[str, str] | None,
) -> None:
    if not request_requires_internal_disagg_auth(request):
        return
    if not internal_disagg_auth_key:
        if _request_has_signed_handoff_opaque_state(request):
            raise ValueError(_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR)
        _warn_missing_auth_key()
        return

    expected = _sign_request(internal_disagg_auth_key, request)
    provided = None if headers is None else headers.get(INTERNAL_DISAGG_AUTH_HEADER)
    if provided is None or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise ValueError("Invalid internal disaggregated request authentication")


def _sign_subagent_affinity(
    key: str, request: UCompletionRequest, role: ServerRole, affinity_id: str
) -> str:
    params = request.disaggregated_params
    # Use a separate signature to preserve the existing KV-transfer protocol
    # during rolling upgrades. Bind the routing hint to its destination and
    # child's identity rather than issuing a reusable signature of the parent ID.
    payload = {
        "purpose": SUBAGENT_AFFINITY_HEADER,
        "role": role.name,
        "model": request.model,
        "conversation_id": get_request_conversation_id(request),
        "subagent_affinity_id": affinity_id,
        "request_type": None if params is None else params.request_type,
        "disagg_request_id": None if params is None else params.disagg_request_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signature = hmac.new(key.encode("utf-8"), encoded, hashlib.sha256).hexdigest()
    return f"{_SIGNATURE_PREFIX}{signature}"


def build_subagent_affinity_headers(
    key: str | None, request: UCompletionRequest, role: ServerRole
) -> dict[str, str]:
    """Authenticate the edge's affinity hint for a context or generation worker."""
    affinity_id = get_request_subagent_affinity_id(request)
    affinity_id = None if affinity_id is None else affinity_id.strip()
    if not affinity_id or role not in (ServerRole.CONTEXT, ServerRole.GENERATION):
        return {}
    if not key:
        raise ValueError("Subagent affinity requires internal_request_auth_key")
    return {
        SUBAGENT_AFFINITY_HEADER: affinity_id,
        SUBAGENT_AFFINITY_AUTH_HEADER: _sign_subagent_affinity(key, request, role, affinity_id),
    }


def validate_subagent_affinity(
    key: str | None,
    request: UCompletionRequest,
    role: ServerRole | None,
    headers: Mapping[str, str] | None,
) -> str | None:
    """Authenticate a worker routing hint, inferring an absent role from the request."""
    if role is None and request.disaggregated_params is not None:
        # Standalone workers may serve CTX/GEN requests without --server_role.
        # This identifies which signature to verify; it does not authorize the hint.
        role = {
            "context_only": ServerRole.CONTEXT,
            "generation_only": ServerRole.GENERATION,
        }.get(request.disaggregated_params.request_type)
    if headers is None or role is None or role not in (ServerRole.CONTEXT, ServerRole.GENERATION):
        return None
    affinity_id = extract_subagent_affinity_id_from_headers(headers)
    if affinity_id is None:
        return None
    if not key:
        raise ValueError("Subagent affinity requires internal_request_auth_key")
    expected = _sign_subagent_affinity(key, request, role, affinity_id)
    lower_headers = {name.lower(): value for name, value in headers.items()}
    provided = lower_headers.get(SUBAGENT_AFFINITY_AUTH_HEADER)
    if provided is None or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise ValueError("Invalid internal subagent affinity authentication")
    return affinity_id
