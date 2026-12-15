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
import warnings
from collections.abc import Mapping, Sequence
from typing import TypeVar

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
    decode_opaque_state,
)

INTERNAL_DISAGG_AUTH_HEADER = "x-trtllm-disagg-auth"
SUBAGENT_AFFINITY_AUTH_HEADER = "x-trtllm-subagent-affinity-auth"
SIGNED_HANDOFF_OPAQUE_MAGIC = b"\x00TRTLLM_SH1\x00"
_SIGNED_HANDOFF_B64_PREFIX = base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC).decode("ascii")
_REDACTED_OPAQUE_STATE = "[REDACTED]"
_OPAQUE_STATE_FIELD_NAMES = frozenset({"encoded_opaque_state", "opaque_state"})
_OPAQUE_STATE_SECRET_MARKERS = (_SIGNED_HANDOFF_B64_PREFIX, "TRTLLM_SH1", "opaque_state")
_MAX_REDACT_DEPTH = 32
_SIGNATURE_PREFIX = "sha256="
_INTERNAL_DISAGG_AUTH_FIELDS = ("encoded_opaque_state", "ctx_info_endpoint")
_MISSING_AUTH_KEY_WARNING = (
    "Internal disaggregated authentication key is required for protected "
    "disaggregated request fields. In a future release the requirement to "
    "use internal_request_auth_key will be enforced. Please update workflow "
    "accordingly."
)
_MISSING_AUTH_KEY_ERROR = "Protected disaggregated request fields require internal_request_auth_key"
_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR = (
    "SignedHandoff disaggregated opaque state requires internal_request_auth_key"
)
_ResponseT = TypeVar(
    "_ResponseT", bound=ChatCompletionResponse | CompletionResponse | ResponsesResponse
)


def is_signed_handoff_opaque_state(encoded_opaque_state: object) -> bool:
    """Return whether ``encoded_opaque_state`` decodes with ``SIGNED_HANDOFF_OPAQUE_MAGIC``."""
    if not isinstance(encoded_opaque_state, str) or not encoded_opaque_state:
        return False
    try:
        decoded = decode_opaque_state(encoded_opaque_state)
    except (binascii.Error, ValueError):
        return False
    return decoded is not None and decoded.startswith(SIGNED_HANDOFF_OPAQUE_MAGIC)


def _request_has_signed_handoff_opaque_state(request: UCompletionRequest) -> bool:
    params = getattr(request, "disaggregated_params", None)
    return params is not None and is_signed_handoff_opaque_state(
        getattr(params, "encoded_opaque_state", None)
    )


def is_context_only_disagg_params(disaggregated_params: object) -> bool:
    """Return whether ``disaggregated_params`` represents a ``context_only`` handoff."""
    request_type = getattr(disaggregated_params, "request_type", None)
    return isinstance(request_type, str) and request_type.lower() == "context_only"


def contains_opaque_state_secret(text: str) -> bool:
    """Return whether ``text`` contains an opaque-state or SignedHandoff marker."""
    return any(marker in text for marker in _OPAQUE_STATE_SECRET_MARKERS)


def sanitize_opaque_state_text(text: str, *, fallback: str = _REDACTED_OPAQUE_STATE) -> str:
    """Return ``fallback`` when ``text`` contains an opaque-state marker; else ``text``."""
    return fallback if contains_opaque_state_secret(text) else text


def redact_opaque_state_detail(value: object, *, _depth: int = 0) -> object:
    """Recursively redact opaque-state values from structured error details."""
    if _depth >= _MAX_REDACT_DEPTH:
        return _REDACTED_OPAQUE_STATE
    if isinstance(value, str):
        return sanitize_opaque_state_text(value)
    if isinstance(value, (bytes, bytearray)):
        decoded = bytes(value).decode("utf-8", errors="replace")
        return _REDACTED_OPAQUE_STATE if contains_opaque_state_secret(decoded) else value
    if isinstance(value, BaseException):
        return _REDACTED_OPAQUE_STATE if contains_opaque_state_secret(str(value)) else value
    if isinstance(value, Mapping):
        out = {
            k: (
                _REDACTED_OPAQUE_STATE
                if isinstance(k, str) and k in _OPAQUE_STATE_FIELD_NAMES and v is not None
                else redact_opaque_state_detail(v, _depth=_depth + 1)
            )
            for k, v in value.items()
        }
        return out if any(out[k] is not v for k, v in value.items()) else value
    if isinstance(value, (list, tuple)):
        items = [redact_opaque_state_detail(item, _depth=_depth + 1) for item in value]
        if not any(a is not b for a, b in zip(items, value)):
            return value
        return tuple(items) if isinstance(value, tuple) else items
    return value


def _redact_validation_entry(err: object) -> tuple[object, bool]:
    if not isinstance(err, Mapping):
        return err, False
    loc = err.get("loc")
    opaque_loc = isinstance(loc, (tuple, list)) and any(
        isinstance(part, str) and part in _OPAQUE_STATE_FIELD_NAMES for part in loc
    )
    new_err = dict(err)
    changed = False
    if opaque_loc and new_err.get("input") is not None:
        new_err["input"], changed = _REDACTED_OPAQUE_STATE, True
    elif "input" in new_err:
        redacted_input = redact_opaque_state_detail(new_err["input"])
        if redacted_input is not new_err["input"]:
            new_err["input"], changed = redacted_input, True
    msg = new_err.get("msg")
    if isinstance(msg, str) and contains_opaque_state_secret(msg):
        new_err["msg"], changed = _REDACTED_OPAQUE_STATE, True
    if "ctx" in new_err:
        redacted_ctx = redact_opaque_state_detail(new_err["ctx"])
        if redacted_ctx is not new_err["ctx"]:
            new_err["ctx"], changed = redacted_ctx, True
    return new_err, changed


def redact_validation_error(exc: BaseException) -> str:
    """Format a validation exception with any opaque-state inputs redacted."""
    errors_fn = getattr(exc, "errors", None)
    if callable(errors_fn):
        try:
            errors = errors_fn()
        except (TypeError, ValueError, RuntimeError):
            errors = None
        if isinstance(errors, Sequence):
            pairs = [_redact_validation_entry(err) for err in errors]
            if any(changed for _, changed in pairs):
                return str([entry for entry, _ in pairs])
    return sanitize_opaque_state_text(str(exc), fallback="Validation error")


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


def get_internal_disagg_auth_fields() -> tuple[str, ...]:
    return _INTERNAL_DISAGG_AUTH_FIELDS


def _handle_missing_auth_key(request: UCompletionRequest, *, require_key: bool) -> None:
    if _request_has_signed_handoff_opaque_state(request):
        raise ValueError(_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR)
    if require_key:
        raise ValueError(_MISSING_AUTH_KEY_ERROR)
    warnings.warn(_MISSING_AUTH_KEY_WARNING, FutureWarning, stacklevel=3)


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
    *,
    require_key: bool = False,
) -> dict[str, str]:
    if not request_requires_internal_disagg_auth(request):
        return {}
    if not internal_disagg_auth_key:
        _handle_missing_auth_key(request, require_key=require_key)
        return {}
    return {INTERNAL_DISAGG_AUTH_HEADER: _sign_request(internal_disagg_auth_key, request)}


def validate_internal_disagg_request(
    internal_disagg_auth_key: str | None,
    request: UCompletionRequest,
    headers: Mapping[str, str] | None,
    *,
    require_key: bool = False,
) -> None:
    if not request_requires_internal_disagg_auth(request):
        return
    if not internal_disagg_auth_key:
        _handle_missing_auth_key(request, require_key=require_key)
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
