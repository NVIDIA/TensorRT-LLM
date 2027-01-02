# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The disaggregated-serving handoff: KvSessionRef <-> DisaggregatedParams.

A context worker returns its handoff as a PrefillReady carrying a KvSessionRef;
a generation worker resumes it by echoing that session back on its request.
"""

import base64
import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any, Optional
from urllib.parse import urlsplit

from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict

from tensorrt_llm.disaggregated_params import (
    MIN_GLOBAL_ID,
    MULTIMODAL_HANDOFF_FIELDS,
    SIGNED_HANDOFF_OPAQUE_MAGIC,
    DisaggregatedParams,
    DisaggScheduleStyle,
    is_text_only_handoff,
)
from tensorrt_llm.inputs.multimodal import _MM_SPAN_FIELDS
from tensorrt_llm.llmapi.engine_client.result import Logprob

from .bindings import generation_pb2, kv_pb2
from .formatting import clamp_logprob

# OpenEngine has no native request-type field, so the phase of a disaggregated
# request is carried in the request's `extra` Struct under this key. A request
# that carries a `kv.session` handle is always treated as generation_only.
_REQUEST_TYPE_KEY = "request_type"


_DISAGG_REQUEST_TYPES = {"context_only", "generation_only", "context_and_generation"}


# generation_only is deliberately not in the set above: the phase needs the
# context handoff (an address plus an id), which only a kv.session can carry.
# Naming it through `extra` alone yields params whose every id and address field
# is None, and the engine then waits out its receive timeout on the executor
# loop against a session no context worker is keyed under -- the engine-wide
# stall _validate_kv_session exists to prevent, reached through the path that
# does not call it.
_EXTRA_REQUEST_TYPES = _DISAGG_REQUEST_TYPES - {"generation_only"}


def _struct_to_dict(struct: struct_pb2.Struct) -> dict[str, Any]:
    # Prepared media metadata is decoded separately, not as KV rendezvous state.
    return {
        key: MessageToDict(value)
        for key, value in struct.fields.items()
        if key != "trtllm_decode_preparation"
    }


def _endpoint_to_str(endpoints: Sequence[Any]) -> Optional[str]:
    if not endpoints:
        return None
    endpoint = endpoints[0]
    if not endpoint.host:
        return None
    return f"{endpoint.host}:{endpoint.port}" if endpoint.port else endpoint.host


def _split_endpoint(value: str) -> Optional[tuple[str, int, str]]:
    """Split an engine endpoint into (host, port, scheme).

    The engine's ctx_info_endpoint is an opaque URL, so a bare ``partition(":")``
    would take the scheme for the host and drop the rest.
    """
    try:
        parts = urlsplit(value if "://" in value else f"//{value}")
        host = parts.hostname or ""
        port = parts.port or 0
    except ValueError:
        return None
    if not host:
        return None
    return host, port, parts.scheme


def _serialize_first_gen_log_probs(first_gen_log_probs: Sequence[Any]) -> list[Any]:
    """Serialize first-gen logprobs into a Struct-storable form.

    ``list[dict[int, Logprob]] | list[float]``: each position is either a float
    (simple format) or a list of ``[token_id, logprob, rank]`` triples (verbose).
    """
    positions: list[Any] = []
    for pos in first_gen_log_probs:
        if isinstance(pos, dict):
            positions.append(
                [
                    [
                        int(token_id),
                        clamp_logprob(lp.logprob),
                        (lp.rank if lp.rank is not None else None),
                    ]
                    for token_id, lp in pos.items()
                ]
            )
        else:
            positions.append(clamp_logprob(pos))
    return positions


def _deserialize_first_gen_log_probs(positions: Sequence[Any]) -> list[Any]:
    """Inverse of :func:`_serialize_first_gen_log_probs`, rebuilding Logprob objects."""
    result: list[Any] = []
    for pos in positions:
        if isinstance(pos, list):
            result.append(
                {
                    int(token_id): Logprob(
                        logprob=clamp_logprob(logprob), rank=None if rank is None else int(rank)
                    )
                    for token_id, logprob, rank in pos
                }
            )
        else:
            result.append(clamp_logprob(pos))
    return result


_MAX_EXACT_FLOAT64_INT = 1 << 53
_MAX_GLOBAL_DISAGG_ID = (1 << 63) - 1
_MAX_GLOBAL_DISAGG_ID_DIGITS = len(str(_MAX_GLOBAL_DISAGG_ID))
_MAX_INT32 = (1 << 31) - 1
_MAX_UINT32 = (1 << 32) - 1


def _preview_repr(value: object, limit: int = 32) -> str:
    if isinstance(value, str):
        return f"{value[:limit]!r}... (len={len(value)})" if len(value) > limit else repr(value)
    if isinstance(value, (bytes, bytearray)):
        return (
            f"{type(value).__name__}({bytes(value[:limit])!r}..., len={len(value)})"
            if len(value) > limit
            else repr(value)
        )
    if isinstance(value, (Mapping, Sequence, set, frozenset)):
        return f"{type(value).__name__}(len={len(value)})"
    text = repr(value)
    return text if len(text) <= limit + 16 else f"{text[:limit]}... (len={len(text)})"


def _parse_strict_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    float_hint: str = "",
) -> int:
    """Parse an integer from a protobuf Struct number/int without truncating floats or bools."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got bool")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not value.is_integer() or abs(value) >= _MAX_EXACT_FLOAT64_INT:
            raise ValueError(
                f"{field_name} float exceeds exact 53-bit precision or is non-integer, "
                f"got {_preview_repr(value)}{float_hint}"
            )
        parsed = int(value)
    else:
        raise ValueError(f"{field_name} must be an integer, got {_preview_repr(value)}")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {parsed}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{field_name} must be <= {maximum}, got {parsed}")
    return parsed


def _parse_disagg_id(value: object, field_name: str, *, minimum: int = 0) -> int:
    """Parse a 63-bit disaggregated request id in ``[minimum, 2**63 - 1]``.

    Accepts unsigned decimal strings (lossless for 63-bit IDs across protobuf Struct
    doubles) or exact integers. Rejects float values at or above ``2**53`` because
    IEEE-754 float64 cannot represent them without silent low-bit rounding.
    """
    if isinstance(value, str):
        if not value or not value.isascii() or not value.isdigit():
            raise ValueError(
                f"{field_name} string must be an unsigned decimal integer, "
                f"got {_preview_repr(value)}"
            )
        stripped = value.lstrip("0") or "0"
        if len(stripped) > _MAX_GLOBAL_DISAGG_ID_DIGITS:
            raise ValueError(
                f"{field_name} must be in [{minimum}, {_MAX_GLOBAL_DISAGG_ID}], "
                f"got {len(stripped)}-digit value"
            )
        parsed = int(stripped)
    else:
        parsed = _parse_strict_int(
            value,
            field_name,
            float_hint=" (pass 64-bit IDs as a decimal string)",
        )
    if parsed < minimum or parsed > _MAX_GLOBAL_DISAGG_ID:
        raise ValueError(
            f"{field_name} must be in [{minimum}, {_MAX_GLOBAL_DISAGG_ID}], got {parsed}"
        )
    return parsed


def _parse_global_disagg_id(value: object, field_name: str) -> int:
    """Parse a global disaggregated request id in ``[MIN_GLOBAL_ID, 2**63 - 1]``."""
    return _parse_disagg_id(value, field_name, minimum=MIN_GLOBAL_ID)


def _is_signed_handoff_opaque_attr(opaque_attr: object) -> bool:
    if not isinstance(opaque_attr, str) or not opaque_attr:
        return False
    try:
        raw = base64.b64decode(opaque_attr, validate=True)
    except ValueError:
        return False
    return raw.startswith(SIGNED_HANDOFF_OPAQUE_MAGIC) and len(raw) > len(
        SIGNED_HANDOFF_OPAQUE_MAGIC
    )


def _validate_kv_session(
    session: Any, attrs: Mapping[str, Any], *, is_remote: bool = False
) -> None:
    """Reject a session the generation worker cannot resolve.

    The engine consumes the handoff on its executor loop with no timeout and no
    guard: a session naming an unreachable context worker blocks that loop
    indefinitely, so every later request on this engine stalls too. Validating
    what we can here turns an engine-wide hang into one INVALID_ARGUMENT.

    ``attrs`` is the caller's already-converted attributes Struct: converting it
    twice would walk the whole handoff -- including first_gen_log_probs -- twice
    per request on the decode server's event loop.
    """
    endpoint = attrs.get("ctx_info_endpoint") or _endpoint_to_str(session.endpoints)
    if endpoint:
        if not (is_remote and _is_signed_handoff_opaque_attr(attrs.get("opaque_state"))):
            parts = _split_endpoint(str(endpoint))
            if parts is None or not parts[1]:
                raise ValueError(
                    f"kv.session ctx_info_endpoint '{endpoint}' is not a usable address"
                )
    elif not attrs.get("opaque_state"):
        # One or the other locates the context worker: an endpoint on builds that
        # fetch its info over ZMQ, opaque_state on builds that carry it inline.
        raise ValueError("kv.session carries neither a ctx_info_endpoint nor an opaque_state")
    if not session.session_id and attrs.get("disagg_request_id") is None:
        raise ValueError("kv.session carries neither a session_id nor a disagg_request_id")


def disaggregated_params_from_request(
    request: generation_pb2.GenerateRequest,
    *,
    is_remote: bool = False,
) -> Optional[DisaggregatedParams]:
    """Map an OpenEngine request to TensorRT-LLM disaggregated-serving params.

    Returns None for a normal (aggregated) request. A ``kv.session`` handle marks
    a generation_only request and is decoded back into the context handoff
    (``opaque_state`` / ``ctx_request_id`` / ``first_gen_tokens`` / endpoint /
    dp_rank). Otherwise the phase comes from ``extra["request_type"]``.
    """
    has_session = request.HasField("kv") and request.kv.HasField("session")
    if has_session:
        session = request.kv.session
        attrs = _struct_to_dict(session.attributes_struct)
        _validate_kv_session(session, attrs, is_remote=is_remote)
        handoff = {}
        if attrs.get("trtllm_text_only") is True:
            if "multimodal_input" in attrs or any(name in attrs for name in _MM_SPAN_FIELDS):
                raise ValueError("A text-only kv.session cannot carry a multimodal identity")
            if not request.media:
                handoff.update(multimodal_positions=[], multimodal_lengths=[])
        use_context = not request.media and request.WhichOneof("input") == "token_ids"
        if use_context or "multimodal_input" in attrs:
            from tensorrt_llm._torch.shared_tensor import _SharedTensorRebuildMethodRegistry

            for name in (*MULTIMODAL_HANDOFF_FIELDS, *_MM_SPAN_FIELDS):
                # Local media keep their own positions. Compare only the item identity.
                if not use_context and name not in ("multimodal_input", "multimodal_prompt_length"):
                    continue
                if name not in attrs:
                    continue
                if not isinstance(attrs[name], str):
                    raise ValueError(f"kv.session {name} must be a JSON string")
                value = json.loads(attrs[name])
                if name in _MM_SPAN_FIELDS:
                    if not isinstance(value, list) or any(type(x) is not int for x in value):
                        raise ValueError(f"kv.session {name} must contain an integer list")
                    handoff[name] = value
                    continue
                if name == "multimodal_prompt_length":
                    if type(value) is not int or value <= 0:
                        raise ValueError("kv.session requires a positive multimodal prompt length")
                    handoff[name] = value
                    continue
                if not isinstance(value, dict):
                    raise ValueError(f"kv.session {name} must contain a JSON object")
                if name != "multimodal_input" and (
                    value.get("method_key") != _SharedTensorRebuildMethodRegistry.REBUILD_BYTES
                ):
                    raise ValueError("kv.session requires portable mRoPE handles")
                handoff[name] = value
        params = DisaggregatedParams(request_type="generation_only", **handoff)
        if session.session_id:
            try:
                params.ctx_request_id = int(session.session_id)
            except ValueError as error:
                raise ValueError(
                    "kv.session.session_id must be an integer context request id"
                ) from error
        # Prefer the verbatim endpoint; the structured fields are a fallback for
        # a peer that did not carry it.
        endpoint = attrs.get("ctx_info_endpoint") or _endpoint_to_str(session.endpoints)
        if endpoint:
            params.ctx_info_endpoint = str(endpoint)
        opaque_state = attrs.get("opaque_state")
        if opaque_state:
            params.opaque_state = base64.b64decode(opaque_state, validate=True)
        first_gen_tokens = attrs.get("first_gen_tokens")
        if first_gen_tokens:
            params.first_gen_tokens = [int(token) for token in first_gen_tokens]
        draft_tokens = attrs.get("draft_tokens")
        if draft_tokens:
            params.draft_tokens = [int(token) for token in draft_tokens]
        disagg_request_id = attrs.get("disagg_request_id")
        if disagg_request_id is not None:
            params.disagg_request_id = _parse_disagg_id(
                disagg_request_id,
                "kv.session.attributes_struct.disagg_request_id",
                minimum=0,
            )
        # ctx_dp_rank: prefer the attribute (preserves an explicit 0 and, by its
        # absence, an unset None) and fall back to the native dp_rank field.
        if "ctx_dp_rank" in attrs:
            params.ctx_dp_rank = _parse_strict_int(
                attrs["ctx_dp_rank"],
                "kv.session.attributes_struct.ctx_dp_rank",
                minimum=0,
                maximum=_MAX_INT32,
            )
        elif session.dp_rank:
            params.ctx_dp_rank = _parse_strict_int(
                session.dp_rank,
                "kv.session.dp_rank",
                minimum=0,
                maximum=_MAX_INT32,
            )
        schedule_style = attrs.get("schedule_style")
        if schedule_style is not None:
            params.schedule_style = DisaggScheduleStyle(
                _parse_strict_int(
                    schedule_style,
                    "kv.session.attributes_struct.schedule_style",
                )
            )
        ctx_usage = attrs.get("ctx_usage")
        if ctx_usage is not None:
            # Struct has only a double number type, so token counts come back as
            # floats; restore the integer typing the engine and Usage expect.
            params.ctx_usage = {
                key: int(value) if isinstance(value, float) and value.is_integer() else value
                for key, value in ctx_usage.items()
            }
        first_gen_log_probs = attrs.get("first_gen_log_probs")
        if first_gen_log_probs is not None:
            params.first_gen_log_probs = _deserialize_first_gen_log_probs(first_gen_log_probs)
        remote_tail_start = attrs.get("remote_tail_start")
        if remote_tail_start is not None:
            params.remote_tail_start = _parse_strict_int(
                remote_tail_start,
                "kv.session.attributes_struct.remote_tail_start",
                minimum=0,
                maximum=_MAX_UINT32,
            )
        return params

    extra = _struct_to_dict(request.extra) if request.HasField("extra") else {}
    request_type = extra.get(_REQUEST_TYPE_KEY)
    if request_type is None:
        return None
    if request_type == "generation_only":
        raise ValueError(
            "a generation_only request must carry its context handoff in "
            "kv.session; extra.request_type alone cannot address one"
        )
    if request_type not in _EXTRA_REQUEST_TYPES:
        raise ValueError(f"extra.{_REQUEST_TYPE_KEY} must be one of {sorted(_EXTRA_REQUEST_TYPES)}")
    params = DisaggregatedParams(request_type=request_type)
    if request_type == "context_only":
        raw_disagg_id = extra.get("disagg_request_id")
        if raw_disagg_id is not None:
            params.disagg_request_id = _parse_global_disagg_id(
                raw_disagg_id, "extra.disagg_request_id"
            )
        else:
            # Local context IDs can collide across independent prefill engines.
            params.disagg_request_id = MIN_GLOBAL_ID + secrets.randbelow((1 << 63) - MIN_GLOBAL_ID)
        raw_style = extra.get("schedule_style")
        if raw_style is not None:
            params.schedule_style = DisaggScheduleStyle(
                _parse_strict_int(raw_style, "extra.schedule_style")
            )
    return params


def prefill_ready_response(
    request_id: str,
    disaggregated_params: Any,
    transfer_backend: str,
    usage: Optional[generation_pb2.Usage] = None,
    decode_preparation: Optional[str] = None,
) -> generation_pb2.GenerateResponse:
    """Build the PrefillReady event a context worker returns after prefill.

    Packs the TensorRT-LLM context handoff into a KvSessionRef: ``ctx_request_id``
    -> session_id, ``ctx_dp_rank`` -> dp_rank, ``ctx_info_endpoint`` -> endpoint,
    and the fields with no native slot (opaque_state as base64, first/draft tokens,
    disagg_request_id, schedule_style, ctx_usage) into the
    session's attributes Struct.

    ``first_gen_log_probs`` is carried (serialized) so logprobs-in-disagg returns
    the first token's logprob on the generation worker. ``first_gen_logits`` is
    NOT carried: OpenEngine has no "return generation logits" request field, so it
    is never populated for a gRPC request (like beam search, it is unreachable).
    """
    ctx_request_id = disaggregated_params.ctx_request_id
    session = kv_pb2.KvSessionRef(
        session_id="" if ctx_request_id is None else str(ctx_request_id),
        transfer_backend=transfer_backend or "",
        dp_rank=disaggregated_params.ctx_dp_rank or 0,
    )
    attributes: dict[str, Any] = {}
    if decode_preparation is not None:
        attributes["trtllm_decode_preparation"] = decode_preparation
    if is_text_only_handoff(disaggregated_params):
        attributes["trtllm_text_only"] = True
    elif (
        getattr(disaggregated_params, "multimodal_positions", None)
        and getattr(disaggregated_params, "multimodal_input", None) is None
    ):
        # Preserve spans for validation even when the context has no item hashes.
        for name in _MM_SPAN_FIELDS:
            attributes[name] = json.dumps(getattr(disaggregated_params, name))
    # Struct stores numbers as doubles. JSON preserves int32 hash words and tensor shapes.
    for name in MULTIMODAL_HANDOFF_FIELDS:
        value = getattr(disaggregated_params, name, None)
        if value is not None:
            if name == "multimodal_input":
                value = asdict(value)
            attributes[name] = json.dumps(value, separators=(",", ":"), allow_nan=False)
    endpoint = disaggregated_params.ctx_info_endpoint
    if endpoint:
        # Carried verbatim as well as split: the generation worker connects a
        # ZMQ socket straight to this string, so any lossy round trip through
        # the structured fields would hand it an unusable address.
        attributes["ctx_info_endpoint"] = endpoint
        parts = _split_endpoint(endpoint)
        if parts is not None:
            host, port, scheme = parts
            session.endpoints.add(host=host, port=port, protocol=scheme or transfer_backend or "")
    opaque_state = disaggregated_params.opaque_state
    if opaque_state is not None:
        attributes["opaque_state"] = base64.b64encode(opaque_state).decode("utf-8")
    first_gen_tokens = disaggregated_params.first_gen_tokens
    if first_gen_tokens:
        attributes["first_gen_tokens"] = list(first_gen_tokens)
    draft_tokens = disaggregated_params.draft_tokens
    if draft_tokens:
        attributes["draft_tokens"] = list(draft_tokens)
    disagg_request_id = disaggregated_params.disagg_request_id
    if disagg_request_id is not None:
        attributes["disagg_request_id"] = str(disagg_request_id)
    ctx_dp_rank = disaggregated_params.ctx_dp_rank
    if ctx_dp_rank is not None:
        attributes["ctx_dp_rank"] = ctx_dp_rank
    schedule_style = disaggregated_params.schedule_style
    if schedule_style is not None:
        attributes["schedule_style"] = int(schedule_style)
    ctx_usage = disaggregated_params.ctx_usage
    if ctx_usage is not None:
        attributes["ctx_usage"] = dict(ctx_usage)
    first_gen_log_probs = disaggregated_params.first_gen_log_probs
    if first_gen_log_probs is not None:
        attributes["first_gen_log_probs"] = _serialize_first_gen_log_probs(first_gen_log_probs)
    remote_tail_start = getattr(disaggregated_params, "remote_tail_start", None)
    if remote_tail_start is not None:
        attributes["remote_tail_start"] = int(remote_tail_start)
    if attributes:
        struct = struct_pb2.Struct()
        struct.update(attributes)
        session.attributes_struct.CopyFrom(struct)
    return generation_pb2.GenerateResponse(
        request_id=request_id,
        prefill_ready=generation_pb2.PrefillReady(kv_session=session),
        usage=usage,
    )


__all__ = [
    "disaggregated_params_from_request",
    "prefill_ready_response",
]
