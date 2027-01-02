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
import secrets
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import TypeVar

from pydantic import BaseModel

from tensorrt_llm.disaggregated_params import MULTIMODAL_HANDOFF_FIELDS, is_text_only_handoff
from tensorrt_llm.executor.context_cancellation import (
    CONTEXT_RESERVATION_AUTH_LIFETIME_MS,
    context_authorization_time_valid,
)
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
CONTEXT_CANCELLATION_AUTH_HEADER = "x-trtllm-context-cancellation-auth"
CONTEXT_PROBE_HEADER = "x-trtllm-context-cancellation-challenge"
_CONTEXT_PROBE_PATTERN = re.compile(r"[0-9a-f]{32}:([0-9]{1,16})")
SUBAGENT_AFFINITY_AUTH_HEADER = "x-trtllm-subagent-affinity-auth"
SIGNED_HANDOFF_OPAQUE_MAGIC = b"\x00TRTLLM_SH1\x00"
_SIGNED_HANDOFF_B64_PREFIX = base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC).decode("ascii")
_REDACTED_OPAQUE_STATE = "[REDACTED]"
_OPAQUE_STATE_FIELD_NAMES = frozenset({"encoded_opaque_state", "opaque_state"})
_OPAQUE_STATE_BYTES_FIELD_NAMES = frozenset(
    name.encode("ascii") for name in _OPAQUE_STATE_FIELD_NAMES
)
_HARD_OPAQUE_STATE_SECRET_MARKERS = (_SIGNED_HANDOFF_B64_PREFIX, "TRTLLM_SH1")
_OPAQUE_STATE_SECRET_MARKERS = (*_HARD_OPAQUE_STATE_SECRET_MARKERS, "opaque_state")
_MAX_REDACT_DEPTH = 32
_MAX_REDACT_NODES = 1024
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


def _has_secret(value: object) -> bool:
    try:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return contains_opaque_state_secret(bytes(value).decode("utf-8", errors="replace"))
        return contains_opaque_state_secret(str(value)) or contains_opaque_state_secret(repr(value))
    except Exception:
        return True


def _is_opaque_key(key: object) -> bool:
    return (isinstance(key, str) and key in _OPAQUE_STATE_FIELD_NAMES) or (
        isinstance(key, (bytes, bytearray)) and key in _OPAQUE_STATE_BYTES_FIELD_NAMES
    )


def _redact_detail(value: object, *, depth: int, budget: list[int]) -> object:
    if depth >= _MAX_REDACT_DEPTH or budget[0] <= 0:
        return _REDACTED_OPAQUE_STATE
    budget[0] -= 1
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return sanitize_opaque_state_text(value)
    if isinstance(value, BaseModel):
        try:
            dumped = value.model_dump(mode="python", warnings=False)
        except Exception:
            return _REDACTED_OPAQUE_STATE
        redacted = _redact_detail(dumped, depth=depth + 1, budget=budget)
        if redacted is not dumped:
            return redacted
        return _REDACTED_OPAQUE_STATE if _has_secret(value) else value
    if isinstance(value, Mapping):
        out: dict[object, object] = {}
        changed = False
        for k, v in value.items():
            is_field = _is_opaque_key(k)
            rk = (
                k
                if isinstance(k, str) and is_field
                else _redact_detail(k, depth=depth + 1, budget=budget)
            )
            try:
                hash(rk)
            except TypeError:
                rk = _REDACTED_OPAQUE_STATE
            rv = (
                _REDACTED_OPAQUE_STATE
                if is_field and v is not None
                else _redact_detail(v, depth=depth + 1, budget=budget)
            )
            if rk is not k or rv is not v:
                changed = True
            out[rk] = rv
        return out if changed else value
    if isinstance(value, (list, tuple)):
        items = [_redact_detail(item, depth=depth + 1, budget=budget) for item in value]
        if not any(a is not b for a, b in zip(items, value)):
            return value
        return tuple(items) if isinstance(value, tuple) else items
    return _REDACTED_OPAQUE_STATE if _has_secret(value) else value


def redact_opaque_state_detail(value: object) -> object:
    """Recursively redact opaque-state values from structured error details."""
    return _redact_detail(value, depth=0, budget=[_MAX_REDACT_NODES])


def _safe_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return sanitize_opaque_state_text(value)
    return _REDACTED_OPAQUE_STATE if _has_secret(value) else str(value)


def _redact_loc(loc: object) -> object:
    if isinstance(loc, (tuple, list)):
        items = [
            p
            if isinstance(p, str) and p in _OPAQUE_STATE_FIELD_NAMES
            else redact_opaque_state_detail(p)
            for p in loc
        ]
        return tuple(items) if isinstance(loc, tuple) else items
    if isinstance(loc, str) and loc in _OPAQUE_STATE_FIELD_NAMES:
        return loc
    return redact_opaque_state_detail(loc)


def redact_validation_errors(
    exc: BaseException, *, limit: int | None = None
) -> list[dict[str, object]] | None:
    """Project validation errors onto a safe ``[{type, loc, msg}]`` whitelist."""
    errors_fn = getattr(exc, "errors", None)
    if not callable(errors_fn):
        return None
    try:
        errors = errors_fn()
    except (TypeError, ValueError, RuntimeError):
        return None
    if not isinstance(errors, Sequence) or isinstance(errors, (str, bytes, bytearray)):
        return None
    selected = errors if limit is None else errors[:limit]
    return [
        {
            "type": _safe_text(err.get("type")),
            "loc": _redact_loc(err.get("loc")),
            "msg": _safe_text(err.get("msg")),
        }
        if isinstance(err, Mapping)
        else {"type": "validation_error", "loc": (), "msg": _safe_text(err)}
        for err in selected
    ]


def redact_validation_error(exc: BaseException) -> str:
    """Format a validation exception using only safe ``[{type, loc, msg}]`` fields."""
    projected = redact_validation_errors(exc)
    if projected is not None:
        try:
            rendered = str(projected)
        except Exception:
            return "Validation error"
        if not any(marker in rendered for marker in _HARD_OPAQUE_STATE_SECRET_MARKERS):
            return rendered
        return "Validation error"
    return "Validation error" if _has_secret(exc) else str(exc)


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
    return _INTERNAL_DISAGG_AUTH_FIELDS + MULTIMODAL_HANDOFF_FIELDS


def _handle_missing_auth_key(request: UCompletionRequest, *, require_key: bool) -> None:
    if _request_has_signed_handoff_opaque_state(request):
        raise ValueError(_MISSING_SIGNED_HANDOFF_AUTH_KEY_ERROR)
    if require_key:
        raise ValueError(_MISSING_AUTH_KEY_ERROR)
    warnings.warn(_MISSING_AUTH_KEY_WARNING, FutureWarning, stacklevel=3)


def request_requires_internal_disagg_auth(request: UCompletionRequest) -> bool:
    disaggregated_params = getattr(request, "disaggregated_params", None)
    return disaggregated_params is not None and (
        is_text_only_handoff(disaggregated_params)
        or any(
            getattr(disaggregated_params, field_name) is not None
            for field_name in get_internal_disagg_auth_fields()
        )
    )


def _canonical_ctx_info_endpoint(endpoint: object) -> object:
    if isinstance(endpoint, list):
        return endpoint[0] if endpoint else None
    return endpoint


def _auth_payload(request: UCompletionRequest) -> bytes:
    disaggregated_params = request.disaggregated_params
    assert disaggregated_params is not None
    payload = {
        field_name: _canonical_ctx_info_endpoint(value)
        if field_name == "ctx_info_endpoint"
        else value
        for field_name in _INTERNAL_DISAGG_AUTH_FIELDS
        for value in [getattr(disaggregated_params, field_name)]
    }
    # The multimodal handoff is signed only when present, so other requests
    # keep the signature that older routers and workers compute.
    if is_text_only_handoff(disaggregated_params):
        payload["trtllm_text_only"] = True
    if disaggregated_params.multimodal_input is not None:
        payload.update(disaggregated_params.model_dump(mode="json", include={"multimodal_input"}))
    if disaggregated_params.multimodal_prompt_length is not None:
        payload["multimodal_prompt_length"] = disaggregated_params.multimodal_prompt_length
    for name in ("mrope_position_ids_handle", "mrope_position_deltas_handle"):
        handle = getattr(disaggregated_params, name)
        if handle is not None:
            payload[name] = handle.model_dump(exclude={"data"})
            payload[name]["data_sha256"] = hashlib.sha256(
                handle.data.encode("utf-8", "surrogatepass")
            ).hexdigest()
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


def build_context_cancellation_headers(
    key: str | None, action: str, payload: Mapping[str, str | int | None]
) -> dict[str, str]:
    """Authenticate a context control action without permissive legacy fallback.

    Args:
        key: Required internal coordinator/worker secret.
        action: Reserve, submit, or cancel purpose of this message.
        payload: Exact fields authorized by the signature.

    Returns:
        The purpose-bound authentication header.

    Raises:
        ValueError: No internal key is configured.
    """
    if not key:
        raise ValueError("Context cancellation requires internal_request_auth_key")
    encoded = json.dumps(
        {"purpose": "context-cancellation-v1", "action": action, "payload": dict(payload)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    signature = hmac.new(key.encode("utf-8"), encoded, hashlib.sha256).hexdigest()
    return {CONTEXT_CANCELLATION_AUTH_HEADER: f"{_SIGNATURE_PREFIX}{signature}"}


def context_cancellation_reservation_payload(request_id: int) -> dict[str, str | int]:
    """Create one short-lived authorization, reused for any duplicate delivery.

    Args:
        request_id: Immutable pairing identity for this CTX request.

    Returns:
        The complete reserve body to authenticate, including its nonce and expiry.
    """
    return {
        "disagg_request_id": request_id,
        "authorization_id": secrets.token_hex(16),
        "authorization_expires_at_ms": time.time_ns() // 1_000_000
        + CONTEXT_RESERVATION_AUTH_LIFETIME_MS,
    }


def build_context_probe_headers(key: str | None) -> dict[str, str]:
    """Sign a fresh, short-lived challenge for a read-only CTX capability probe."""
    expiry = time.time_ns() // 1_000_000 + CONTEXT_RESERVATION_AUTH_LIFETIME_MS
    challenge = f"{secrets.token_hex(16)}:{expiry}"
    return {
        CONTEXT_PROBE_HEADER: challenge,
        **build_context_cancellation_headers(key, "probe", {"challenge": challenge}),
    }


def validate_context_probe(key: str | None, headers: Mapping[str, str]) -> str:
    """Accept only authenticated challenges in the same clock window as a reservation."""
    challenge = headers.get(CONTEXT_PROBE_HEADER, "")
    match = _CONTEXT_PROBE_PATTERN.fullmatch(challenge)
    if match is None:
        raise ValueError("Invalid context cancellation challenge")
    validate_context_cancellation_auth(key, "probe", {"challenge": challenge}, headers)
    if not context_authorization_time_valid(int(match[1]), time.time_ns() // 1_000_000):
        raise ValueError("Context cancellation challenge is outside its validity window")
    return challenge


def validate_context_cancellation_auth(
    key: str | None,
    action: str,
    payload: Mapping[str, str | int | None],
    headers: Mapping[str, str] | None,
) -> None:
    """Reject missing credentials or a signature for another action/identity.

    Args:
        key: Required internal coordinator/worker secret.
        action: The action being authorized.
        payload: Exact request fields to authenticate.
        headers: Incoming HTTP headers.

    Raises:
        ValueError: The key or signature is missing or invalid.
    """
    expected = build_context_cancellation_headers(key, action, payload)[
        CONTEXT_CANCELLATION_AUTH_HEADER
    ]
    provided = None if headers is None else headers.get(CONTEXT_CANCELLATION_AUTH_HEADER)
    if provided is None or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise ValueError("Invalid context cancellation authentication")


def context_cancellation_submission_payload(
    request: UCompletionRequest,
) -> dict[str, str | int | None] | None:
    """Bind the reserved token to this exact context-first submission.

    Args:
        request: Worker-bound completion, chat, or Responses request.

    Returns:
        The signed identity fields, or None for a request without a token.

    Raises:
        ValueError: A token is attached to a non-context-first request.
    """
    params = request.disaggregated_params
    if params is None or params.context_cancellation_token is None:
        return None
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

    if (
        params.request_type != "context_only"
        or params.schedule_style != DisaggScheduleStyle.CONTEXT_FIRST
        or type(params.disagg_request_id) is not int
        or params.disagg_request_id < 0
    ):
        raise ValueError("Context cancellation requires a context-first request identity")
    return {
        "token": params.context_cancellation_token,
        "model": request.model,
        "disagg_request_id": params.disagg_request_id,
    }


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
