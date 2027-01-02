# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone gRPC disaggregated handoff codec.

``KvHandoff.request_digest`` is optional and engine-owned; this codec forwards
the raw ``SignedHandoff`` envelope verbatim without computing or verifying digests.
"""

from __future__ import annotations

import base64
import dataclasses
import enum
import hashlib
import hmac
import json
import math
import struct
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NoReturn, TypeAlias

from google.protobuf.message import DecodeError

from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.contracts.engine.v1.bindings import (
    capabilities_pb2,
    common_pb2,
    disagg_pb2,
    output_pb2,
    request_pb2,
)
from tensorrt_llm.disaggregated_params import (
    SIGNED_HANDOFF_OPAQUE_MAGIC,
    DisaggregatedParams,
    DisaggScheduleStyle,
)
from tensorrt_llm.executor.zmq_wire import tensor_handles

from .errors import EngineProtocolError, EngineValidationError, make_logprob

if TYPE_CHECKING:
    from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds

__all__ = [
    "ContextResponseHandoff",
    "ContextTerminalCase",
    "EncoderResponseHandoff",
    "GenerationRequestHandoff",
    "NATIVE_SCHEDULE_STYLE_TO_PROTO",
    "PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO",
    "PROMPT_EMBEDS_PROTO_TO_DTYPE_NAME",
    "PROTO_SCHEDULE_STYLE_TO_NATIVE",
    "SIGNED_HANDOFF_OPAQUE_MAGIC",
    "apply_context_request_disagg",
    "apply_encoder_request_disagg",
    "apply_generation_request_disagg",
    "build_generation_first_handoff",
    "build_generation_first_server_info_params",
    "decode_context_response",
    "decode_disagg_extra",
    "decode_encoder_handoff",
    "decode_encoder_response",
    "decode_prefill_usage",
    "decode_prompt_embeds_identity",
    "encode_disagg_extra",
    "encode_encoder_handoff",
    "encode_first_token_logprobs",
    "encode_prefill_usage",
    "encode_prompt_embeds_input",
    "encode_signed_encoder_handoff",
    "json_depth_exceeds",
    "opaque_state_has_prompt_embeds_identity",
    "reject_non_finite_json",
    "schedule_style_from_proto",
    "schedule_style_to_proto",
    "unwrap_signed_handoff_from_opaque_state",
    "validate_prompt_embeds_identity_fields",
    "wrap_signed_handoff_as_opaque_state",
]

_BytesLike: TypeAlias = bytes | bytearray | memoryview
_REQ_TYPE_TO_PHASE: dict[str, int] = {
    "context_and_generation": int(common_pb2.PHASE_AGGREGATED),
    "context_only": int(common_pb2.PHASE_CONTEXT_ONLY),
    "generation_only": int(common_pb2.PHASE_GENERATION_ONLY),
    "encoder_only": int(common_pb2.PHASE_ENCODER_ONLY),
}
NATIVE_SCHEDULE_STYLE_TO_PROTO: dict[int, int] = {
    int(DisaggScheduleStyle.CONTEXT_FIRST): int(common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST),
    int(DisaggScheduleStyle.GENERATION_FIRST): int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST),
}
PROTO_SCHEDULE_STYLE_TO_NATIVE: dict[int, DisaggScheduleStyle] = {
    v: DisaggScheduleStyle(k) for k, v in NATIVE_SCHEDULE_STYLE_TO_PROTO.items()
}
_STYLE_NAMES = {s.name.lower(): p for p, s in PROTO_SCHEDULE_STYLE_TO_NATIVE.items()}
_LAYOUT_FIELDS: tuple[str, ...] = (
    "prompt_token_ids",
    "multimodal_lengths",
    "multimodal_positions",
    "multimodal_embedding_lengths",
    "multimodal_item_run_cu_offsets",
    "multimodal_run_positions",
    "multimodal_run_lengths",
    "special_token_offsets",
    "item_types",
)
_LAYOUT_FIELDS_SET: frozenset[str] = frozenset(_LAYOUT_FIELDS)
_PROMPT_EMBEDS_IDENTITY_VERSION = 1
_I64_MAX = (1 << 63) - 1
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF
_BYTES_T = (bytes, bytearray, memoryview)
_HEX_LOWER_CHARS: frozenset[str] = frozenset("0123456789abcdef")


def reject_non_finite_json(token: str) -> object:
    """``json.loads(..., parse_constant=...)`` hook rejecting NaN/Infinity tokens."""
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def json_depth_exceeds(root: object, max_depth: int) -> bool:
    """Iteratively check whether nested dict/list containers exceed ``max_depth``."""
    stack: list[tuple[object, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            if depth > max_depth:
                return True
            for val in node.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
        elif isinstance(node, list):
            if depth > max_depth:
                return True
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
    return False


def opaque_state_has_prompt_embeds_identity(opaque_state: object) -> bool:
    """Return True when ``opaque_state`` wraps a SignedHandoff carrying ``prompt_embeds_identity``."""
    if not isinstance(opaque_state, _BYTES_T):
        return False
    raw_bytes = bytes(opaque_state)
    if not raw_bytes.startswith(SIGNED_HANDOFF_OPAQUE_MAGIC):
        return False
    payload = raw_bytes[len(SIGNED_HANDOFF_OPAQUE_MAGIC) :]
    if not payload:
        return False
    signed = disagg_pb2.SignedHandoff()
    kv = disagg_pb2.KvHandoff()
    try:
        signed.ParseFromString(payload)
        if not signed.handoff_bytes:
            return False
        kv.ParseFromString(signed.handoff_bytes)
    except DecodeError:
        return False
    return kv.HasField("prompt_embeds_identity")


class ContextTerminalCase(enum.Enum):
    """Row-level classification of context-only terminal responses.

    Describes the terminal row shape only; callers must inspect
    ``ContextResponseHandoff.needs_generation`` to decide whether to dispatch a
    generation leg.
    """

    CONTEXT_DONE = "context_done"
    EARLY_STOP_SKIP_GEN = "early_stop_skip_gen"
    REMOTE_TAIL = "remote_tail"


@dataclasses.dataclass(frozen=True, slots=True)
class ContextResponseHandoff:
    """Decoded context-only terminal metadata and native DisaggregatedParams.

    ``needs_generation`` is the sole dispatch signal: it is ``False`` both for
    ``EARLY_STOP_SKIP_GEN`` and for ``GENERATION_FIRST`` ``CONTEXT_DONE`` /
    ``REMOTE_TAIL`` rows (whose generation leg was already submitted with the
    rendezvous ticket). ``terminal_case`` classifies the context row only.
    """

    terminal_case: ContextTerminalCase
    needs_generation: bool
    finish_reason: Literal["length", "stop"]
    output_token_ids: list[int]
    completion_tokens: int
    disaggregated_params: DisaggregatedParams = dataclasses.field(repr=False)
    raw_signed_handoff: bytes | None = dataclasses.field(default=None, repr=False)
    kv_handoff: disagg_pb2.KvHandoff | None = dataclasses.field(default=None, repr=False)
    mrope_position_ids: object = dataclasses.field(default=None, repr=False)
    mrope_position_deltas: object = dataclasses.field(default=None, repr=False)
    encoded_media_refs: tuple[bytes, ...] = dataclasses.field(default=(), repr=False)


@dataclasses.dataclass(frozen=True, slots=True)
class EncoderResponseHandoff:
    """Decoded encoder-only terminal response (``FINISH_REASON_ENCODER_DONE``)."""

    disaggregated_params: DisaggregatedParams = dataclasses.field(repr=False)
    encoded_media_refs: tuple[bytes, ...] = dataclasses.field(default=(), repr=False)
    encoder_handoff: disagg_pb2.EncoderHandoff | None = dataclasses.field(default=None, repr=False)
    signed_encoder_handoff: disagg_pb2.SignedEncoderHandoff | None = dataclasses.field(
        default=None, repr=False
    )


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationRequestHandoff:
    """Authoritative envelope metadata resolved when mapping a generation-only request."""

    disagg_request_id: int
    schedule_style: DisaggScheduleStyle
    raw_signed_handoff: bytes = dataclasses.field(repr=False)
    kv_handoff: disagg_pb2.KvHandoff = dataclasses.field(repr=False)


def _herr(msg: str, field: str = "disagg.handoff") -> EngineValidationError:
    return EngineValidationError(msg, code=common_pb2.ERROR_CODE_HANDOFF_INVALID, field=field)


def _uint(value: object, max_v: int, field: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= max_v):
        raise EngineValidationError(f"{label} out of [0, {max_v}]: {value!r}.", field=field)
    return int(value)


def _validate_max_handoff_bytes(limit: int | None) -> int | None:
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise EngineValidationError(
            f"max_handoff_bytes must be a positive int: {limit!r}.", field="disagg.handoff"
        )
    return limit


def _check_handoff_size(size: int, limit: int | None, *, proto_err: bool) -> None:
    if limit is not None and size > limit:
        msg = f"SignedHandoff payload size {size} exceeds max_handoff_bytes={limit}."
        if proto_err:
            raise EngineProtocolError(msg)
        raise EngineValidationError(
            msg, code=common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG, field="disagg.handoff"
        )


def _byte_view(
    buf: object, *, proto_err: bool, missing_msg: str = "SignedHandoff payload must be bytes."
) -> memoryview:
    fail = EngineProtocolError if proto_err else _herr
    if not isinstance(buf, _BYTES_T):
        raise fail(missing_msg)
    try:
        mv = memoryview(buf)
        return mv.cast("B") if (mv.ndim != 1 or mv.format != "B") else mv
    except TypeError as exc:
        raise fail("Handoff payload must be a contiguous byte buffer.") from exc


def wrap_signed_handoff_as_opaque_state(raw_signed_handoff: _BytesLike) -> bytes:
    """Prepend ``SIGNED_HANDOFF_OPAQUE_MAGIC`` to raw ``SignedHandoff`` bytes verbatim."""
    if not isinstance(raw_signed_handoff, _BYTES_T):
        raise _herr("SignedHandoff payload must be bytes.")
    raw = bytes(raw_signed_handoff)
    if not raw or raw.startswith(SIGNED_HANDOFF_OPAQUE_MAGIC):
        raise _herr("SignedHandoff payload must be non-empty and unwrapped.")
    return SIGNED_HANDOFF_OPAQUE_MAGIC + raw


def unwrap_signed_handoff_from_opaque_state(
    opaque_state: _BytesLike | None,
    *,
    max_handoff_bytes: int | None = None,
) -> bytes:
    """Strip ``SIGNED_HANDOFF_OPAQUE_MAGIC`` and return raw ``SignedHandoff`` bytes verbatim."""
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    mv = _byte_view(
        opaque_state, proto_err=False, missing_msg="Missing gRPC SignedHandoff opaque_state."
    )
    magic_len = len(SIGNED_HANDOFF_OPAQUE_MAGIC)
    if len(mv) <= magic_len or mv[:magic_len].tobytes() != SIGNED_HANDOFF_OPAQUE_MAGIC:
        raise _herr("opaque_state lacks gRPC SignedHandoff magic prefix or payload.")
    _check_handoff_size(len(mv) - magic_len, limit, proto_err=False)
    return mv[magic_len:].tobytes()


def schedule_style_to_proto(
    style: DisaggScheduleStyle | int | str | None, *, allow_none: bool = False
) -> int:
    """Map native ``DisaggScheduleStyle`` (0/1) or name to proto ``ScheduleStyle`` (1/2)."""
    field_name = "disagg.schedule_style"
    if style is None:
        if allow_none:
            return int(common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
        raise EngineValidationError("schedule_style is required.", field=field_name)
    proto_value: int | None = None
    if isinstance(style, str):
        proto_value = _STYLE_NAMES.get(style.strip().lower())
    elif isinstance(style, int) and not isinstance(style, bool):
        proto_value = NATIVE_SCHEDULE_STYLE_TO_PROTO.get(int(style))
    if proto_value is None:
        raise EngineValidationError(f"Unknown schedule_style: {style!r}.", field=field_name)
    return proto_value


def schedule_style_from_proto(
    proto_style: int, *, allow_unspecified: bool = False
) -> DisaggScheduleStyle | None:
    """Map proto ``ScheduleStyle`` (1/2) to native ``DisaggScheduleStyle`` (0/1)."""
    field_name = "disagg.schedule_style"
    if isinstance(proto_style, bool) or not isinstance(proto_style, int):
        raise EngineValidationError("Proto ScheduleStyle must be int.", field=field_name)
    if proto_style == int(common_pb2.SCHEDULE_STYLE_UNSPECIFIED) and allow_unspecified:
        return None
    native_style = PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(proto_style))
    if native_style is None:
        raise EngineValidationError(
            f"Invalid proto ScheduleStyle: {proto_style}.", field=field_name
        )
    return native_style


def encode_prefill_usage(usage: object) -> common_pb2.PrefillUsage | None:
    """Encode native ``ctx_usage`` dict, ``UsageInfo``, or ``PrefillUsage`` to proto."""
    if usage is None:
        return None
    if isinstance(usage, common_pb2.PrefillUsage):
        return common_pb2.PrefillUsage(
            prompt_tokens=usage.prompt_tokens,
            cached_tokens=usage.cached_tokens,
        )
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details")
        raw_prompt_tokens = usage.get("prompt_tokens", 0)
        flat_cached_tokens = usage.get("cached_tokens", 0)
    else:
        details = getattr(usage, "prompt_tokens_details", None)
        raw_prompt_tokens = getattr(usage, "prompt_tokens", 0)
        flat_cached_tokens = getattr(usage, "cached_tokens", 0)
    nested_cached_tokens = (
        details.get("cached_tokens")
        if isinstance(details, Mapping)
        else getattr(details, "cached_tokens", None)
    )
    raw_cached_tokens = flat_cached_tokens if nested_cached_tokens is None else nested_cached_tokens
    field_name = "disagg.prefill_usage"
    return common_pb2.PrefillUsage(
        prompt_tokens=_uint(
            0 if raw_prompt_tokens is None else raw_prompt_tokens,
            _U32_MAX,
            field_name,
            "prompt_tokens",
        ),
        cached_tokens=_uint(
            0 if raw_cached_tokens is None else raw_cached_tokens,
            _U32_MAX,
            field_name,
            "cached_tokens",
        ),
    )


def decode_prefill_usage(msg: common_pb2.PrefillUsage) -> dict[str, object]:
    """Decode ``PrefillUsage`` into the native ``ctx_usage`` dictionary."""
    prompt_tokens = int(msg.prompt_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": int(msg.cached_tokens)},
    }


def encode_disagg_extra(
    ext_namespace: str,
    entries: Mapping[str, object],
    *,
    expected_kinds: Mapping[str, int] | None = None,
) -> common_pb2.TypedExtension:
    """Encode a ``disagg.*`` ``TypedExtension`` with deterministic key ordering."""
    ns = ext_namespace.strip()
    if not ns.startswith("disagg.") or len(ns) <= len("disagg."):
        raise EngineValidationError(
            f"Disagg extra namespace must start with 'disagg.', got {ext_namespace!r}.",
            field="disagg.extra",
        )
    valid_keys: list[str] = []
    for key in entries:
        if not isinstance(key, str) or not key.strip():
            raise EngineValidationError(
                f"Disagg extra key must be a non-empty string, got {key!r}.",
                field="disagg.extra",
            )
        valid_keys.append(key)
    ext = common_pb2.TypedExtension(ext_namespace=ns)
    for key in sorted(valid_keys):
        expected_kind = expected_kinds.get(key) if expected_kinds is not None else None
        try:
            tv = wire_codec.python_to_typed_value(entries[key], expected_kind=expected_kind)
            if tv.WhichOneof("value") == "json":
                json.loads(tv.json, parse_constant=reject_non_finite_json)
        except (TypeError, ValueError, RecursionError) as exc:
            raise EngineValidationError(
                f"Unsupported value for disagg extra '{ns}.{key}': {exc}",
                field=f"{ns}.{key}",
            ) from exc
        ext.entries.add(key=key, value=tv)
    return ext


def decode_disagg_extra(
    ext: common_pb2.TypedExtension,
) -> tuple[str, dict[str, object]]:
    """Decode a ``disagg.*`` ``TypedExtension`` into ``(ext_namespace, {key: value})``."""
    ns = str(ext.ext_namespace).strip()
    if not ns.startswith("disagg.") or len(ns) <= len("disagg."):
        raise EngineProtocolError(
            f"Disagg extra namespace must start with 'disagg.', got {ext.ext_namespace!r}."
        )
    out: dict[str, object] = {}
    for entry in ext.entries:
        key = str(entry.key)
        if not key.strip():
            raise EngineProtocolError("TypedExtension entry key must be non-empty.")
        if key in out:
            raise EngineProtocolError(f"Duplicate TypedExtension key: {key!r}")
        try:
            out[key] = wire_codec.typed_value_to_python(entry.value)
        except (TypeError, ValueError, RecursionError) as exc:
            raise EngineProtocolError(f"Malformed TypedExtension entry {key!r}: {exc}") from exc
    return ns, out


PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO: dict[str, int] = {
    "torch.float16": int(common_pb2.DTYPE_F16),
    "torch.bfloat16": int(common_pb2.DTYPE_BF16),
    "torch.float32": int(common_pb2.DTYPE_F32),
}
PROMPT_EMBEDS_PROTO_TO_DTYPE_NAME: dict[int, str] = {
    v: k for k, v in PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO.items()
}
_PROMPT_EMBEDS_PROTO_ITEMSIZE: dict[int, int] = {
    int(common_pb2.DTYPE_F16): 2,
    int(common_pb2.DTYPE_BF16): 2,
    int(common_pb2.DTYPE_F32): 4,
}


def validate_prompt_embeds_identity_fields(
    *,
    identity_version: int,
    dtype_proto: int,
    hidden_size: int,
    positions: Sequence[int],
    row_digests: bytes,
    digest: str,
    prompt_len: int | None = None,
    derived_cache_salt: str | None = None,
    inline_bytes: bytes | None = None,
    proto_err: bool = False,
    field: str = "prompt_embeds",
) -> None:
    """Validate PromptEmbeds identity metadata and verify canonical SHA-256 bindings."""

    def _fail(msg: str) -> NoReturn:
        if proto_err:
            raise EngineProtocolError(msg)
        raise EngineValidationError(msg, field=field)

    if (
        isinstance(identity_version, bool)
        or int(identity_version) != _PROMPT_EMBEDS_IDENTITY_VERSION
    ):
        _fail(
            f"Unsupported prompt_embeds identity_version={identity_version} "
            f"(expected {_PROMPT_EMBEDS_IDENTITY_VERSION})."
        )
    dtype_int = int(dtype_proto)
    dtype_name = PROMPT_EMBEDS_PROTO_TO_DTYPE_NAME.get(dtype_int)
    if dtype_name is None:
        _fail(f"Unsupported prompt_embeds dtype={dtype_proto}.")
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or not (1 <= hidden_size <= _U32_MAX)
    ):
        _fail("prompt_embeds.hidden_size must be a positive uint32.")
    pos_list = [int(p) for p in positions]
    if not pos_list:
        _fail("prompt_embeds.positions must be non-empty.")
    upper = _I64_MAX if prompt_len is None else min(prompt_len - 1, _I64_MAX)
    if any(p < 0 or p > upper for p in pos_list):
        if prompt_len is not None:
            _fail("prompt_embeds.positions must fall within [0, prompt_len).")
        _fail("prompt_embeds.positions must fall within [0, 2**63 - 1].")
    if any(pos_list[i] >= pos_list[i + 1] for i in range(len(pos_list) - 1)):
        _fail("prompt_embeds.positions must be strictly increasing.")
    if len(row_digests) != len(pos_list) * 32:
        _fail("prompt_embeds.row_digests length must equal 32 * len(positions).")
    if len(digest) != 64 or any(ch not in _HEX_LOWER_CHARS for ch in digest):
        _fail("prompt_embeds.digest must be a 64-char lowercase hex SHA-256.")
    if inline_bytes is not None:
        itemsize = _PROMPT_EMBEDS_PROTO_ITEMSIZE[dtype_int]
        row_bytes = hidden_size * itemsize
        expected_len = len(pos_list) * row_bytes
        if len(inline_bytes) != expected_len:
            _fail(
                f"prompt_embeds.embeds byte length {len(inline_bytes)} != expected {expected_len}."
            )
        prefix = f"prompt_embeds.v{_PROMPT_EMBEDS_IDENTITY_VERSION}|{dtype_name}|{hidden_size}|"
        base = hashlib.sha256(prefix.encode())
        mv = memoryview(inline_bytes)
        for idx in range(len(pos_list)):
            row_h = base.copy()
            row_h.update(mv[idx * row_bytes : (idx + 1) * row_bytes])
            if not hmac.compare_digest(row_digests[idx * 32 : (idx + 1) * 32], row_h.digest()):
                _fail("prompt_embeds.row_digests does not match inline embedding bytes.")
    dig_h = hashlib.sha256()
    dig_h.update(
        f"v{_PROMPT_EMBEDS_IDENTITY_VERSION}|{dtype_name}|{(len(pos_list), hidden_size)}|".encode()
    )
    dig_h.update(struct.pack(f"<{len(pos_list)}q", *pos_list))
    dig_h.update(row_digests)
    if not hmac.compare_digest(digest, dig_h.hexdigest()):
        _fail("prompt_embeds.digest does not match canonical identity SHA-256.")
    if derived_cache_salt is not None and (
        not derived_cache_salt.startswith("prompt_embeds.v1:")
        or len(derived_cache_salt.encode("utf-8")) > 256
    ):
        _fail(
            "PromptEmbedsIdentity.derived_cache_salt must start with "
            "'prompt_embeds.v1:' and be <= 256 bytes."
        )


def encode_prompt_embeds_input(pe: PromptEmbeds) -> request_pb2.PromptEmbedsInput:
    """Encode a native ``PromptEmbeds`` snapshot into ``request_pb2.PromptEmbedsInput``."""
    from tensorrt_llm.inputs.prompt_embeds import PROMPT_EMBEDS_IDENTITY_VERSION, PromptEmbeds

    if not isinstance(pe, PromptEmbeds):
        raise EngineValidationError(
            f"prompt_embeds must be PromptEmbeds, got {type(pe).__name__}.",
            field="prompt_embeds",
        )
    dtype_proto = PROMPT_EMBEDS_DTYPE_NAME_TO_PROTO.get(str(pe.dtype))
    if dtype_proto is None:
        raise EngineValidationError(
            f"Unsupported prompt_embeds dtype: {pe.dtype!r}.",
            field="prompt_embeds",
        )
    hidden_size = _uint(pe.hidden_size, _U32_MAX, "prompt_embeds", "hidden_size")
    positions = [int(p) for p in pe.positions.tolist()]
    raw_bytes: bytes | None = None
    dt: int | None = None
    shape: list[int] | None = None
    if pe.embeds is not None:
        dt, shape, raw_bytes = wire_codec.tensor_to_raw_bytes(pe.embeds)
        if int(dt) != dtype_proto:
            raise EngineValidationError(
                f"prompt_embeds.embeds dtype {dt} mismatches prompt_embeds.dtype {dtype_proto}.",
                field="prompt_embeds",
            )
        expected_shape = [len(positions), hidden_size]
        if list(shape) != expected_shape:
            raise EngineValidationError(
                f"prompt_embeds.embeds shape {list(shape)} != expected {expected_shape}.",
                field="prompt_embeds",
            )
    validate_prompt_embeds_identity_fields(
        identity_version=PROMPT_EMBEDS_IDENTITY_VERSION,
        dtype_proto=dtype_proto,
        hidden_size=hidden_size,
        positions=positions,
        row_digests=bytes(pe.row_digests),
        digest=str(pe.digest),
        inline_bytes=raw_bytes,
        proto_err=False,
        field="prompt_embeds",
    )
    msg = request_pb2.PromptEmbedsInput(
        positions=positions,
        hidden_size=hidden_size,
        dtype=dtype_proto,
        row_digests=bytes(pe.row_digests),
        digest=str(pe.digest),
        identity_version=PROMPT_EMBEDS_IDENTITY_VERSION,
        prefillable=bool(pe.prefillable),
    )
    if raw_bytes is not None and dt is not None and shape is not None:
        msg.embeds.CopyFrom(common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw_bytes))
    return msg


def decode_prompt_embeds_identity(ident: disagg_pb2.PromptEmbedsIdentity) -> PromptEmbeds:
    """Decode ``KvHandoff.prompt_embeds_identity`` into ``PromptEmbeds.identity_only()``."""
    import torch

    from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds

    validate_prompt_embeds_identity_fields(
        identity_version=int(ident.identity_version),
        dtype_proto=int(ident.dtype),
        hidden_size=int(ident.hidden_size),
        positions=ident.positions,
        row_digests=bytes(ident.row_digests),
        digest=str(ident.digest),
        derived_cache_salt=(
            str(ident.derived_cache_salt) if ident.HasField("derived_cache_salt") else None
        ),
        proto_err=True,
    )
    proto_to_torch = {
        int(common_pb2.DTYPE_F16): torch.float16,
        int(common_pb2.DTYPE_BF16): torch.bfloat16,
        int(common_pb2.DTYPE_F32): torch.float32,
    }
    positions_list = [int(p) for p in ident.positions]
    return PromptEmbeds(
        embeds=None,
        positions=torch.tensor(positions_list, dtype=torch.int64, device="cpu"),
        hidden_size=int(ident.hidden_size),
        dtype=proto_to_torch[int(ident.dtype)],
        row_digests=bytes(ident.row_digests),
        digest=str(ident.digest),
        prefillable=False,
    )


def _pack_mm_hashes(hashes: Sequence[Sequence[int]]) -> list[bytes]:
    packed: list[bytes] = []
    for item in hashes:
        if len(item) != 8 or any(isinstance(v, bool) or not isinstance(v, int) for v in item):
            raise EngineValidationError(
                "Each multimodal_hash entry must contain 8 int32 values.",
                field="encoder_handoff",
            )
        try:
            packed.append(struct.pack("<8i", *(int(v) for v in item)))
        except struct.error as exc:
            raise EngineValidationError(
                f"multimodal_hash value out of int32 range: {exc}",
                field="encoder_handoff",
            ) from exc
    return packed


def _coerce_encoded_media_ref_bytes(item: object) -> bytes:
    if isinstance(item, _BYTES_T):
        raw = bytes(item)
    elif isinstance(item, disagg_pb2.EncodedMediaRef):
        raw = bytes(item.opaque_state)
    else:
        opaque = getattr(item, "opaque_state", None)
        if not isinstance(opaque, _BYTES_T):
            raise EngineValidationError(
                f"EncodedMediaRef requires bytes opaque_state, got {type(item).__name__}.",
                field="encoder_handoff",
            )
        raw = bytes(opaque)
    if not raw:
        raise EngineValidationError(
            "EncodedMediaRef.opaque_state must be non-empty.",
            field="encoder_handoff",
        )
    return raw


def encode_encoder_handoff(
    params: DisaggregatedParams,
    *,
    encoded_media_refs: Sequence[object] | None = None,
) -> disagg_pb2.EncoderHandoff | None:
    """Encode E-P fields on ``DisaggregatedParams`` + ``EncodedMediaRef`` into ``EncoderHandoff``."""
    handles = params.multimodal_embedding_handles
    hashes = params.multimodal_hashes
    mrope_ids = params.mrope_position_ids_handle
    mrope_deltas = params.mrope_position_deltas_handle
    layout = params.multimodal_input_layout
    refs = list(encoded_media_refs) if encoded_media_refs is not None else []
    if (
        handles is None
        and hashes is None
        and mrope_ids is None
        and mrope_deltas is None
        and layout is None
        and not refs
    ):
        return None
    ho = disagg_pb2.EncoderHandoff()
    try:
        if handles is not None:
            if len(handles) == 0:
                ho.has_empty_embedding_handles = True
            else:
                for handle in handles:
                    ho.embedding_handles.append(
                        tensor_handles.encode_external_tensor_handle(handle)
                    )
        if mrope_ids is not None:
            ho.mrope_position_ids_handle.CopyFrom(
                tensor_handles.encode_external_tensor_handle(mrope_ids)
            )
        if mrope_deltas is not None:
            ho.mrope_position_deltas_handle.CopyFrom(
                tensor_handles.encode_external_tensor_handle(mrope_deltas)
            )
    except (TypeError, ValueError) as exc:
        raise EngineValidationError(
            f"Invalid external tensor handle in encoder_handoff: {exc}",
            field="encoder_handoff",
        ) from exc
    if hashes is not None:
        packed = _pack_mm_hashes(hashes)
        ho.multimodal_hashes.extend(packed)
        if not packed:
            ho.has_empty_multimodal_hashes = True
    if layout is not None:
        if isinstance(layout, Mapping):
            unknown = set(layout.keys()) - _LAYOUT_FIELDS_SET
            if unknown:
                raise EngineValidationError(
                    f"Unknown multimodal_input_layout field(s): {sorted(unknown)}",
                    field="encoder_handoff",
                )
            layout_dict = {k: v for k, v in layout.items() if v is not None}
        else:
            layout_dict = {
                f: val for f in _LAYOUT_FIELDS if (val := getattr(layout, f, None)) is not None
            }
        try:
            ho.multimodal_input_layout = json.dumps(
                layout_dict, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            raise EngineValidationError(
                f"Invalid multimodal_input_layout payload: {exc}",
                field="encoder_handoff",
            ) from exc
    for ref in refs:
        ho.encoded_media_refs.add(opaque_state=_coerce_encoded_media_ref_bytes(ref))
    return ho


_ENCODER_EP_ATTRS: tuple[str, ...] = (
    "multimodal_embedding_handles",
    "multimodal_hashes",
    "mrope_position_ids_handle",
    "mrope_position_deltas_handle",
    "multimodal_input_layout",
)


def _has_encoder_ep_fields(params: DisaggregatedParams | None) -> bool:
    return params is not None and any(
        getattr(params, attr) is not None for attr in _ENCODER_EP_ATTRS
    )


def _normalize_handle_for_mirror_eq(handle: object) -> object:
    try:
        return tensor_handles.decode_external_tensor_handle(
            tensor_handles.encode_external_tensor_handle(handle)
        )
    except (TypeError, ValueError):
        return handle


def encode_signed_encoder_handoff(
    params: DisaggregatedParams | None = None,
    *,
    encoded_media_refs: Sequence[object] | None = None,
    signed_encoder_handoff: disagg_pb2.SignedEncoderHandoff | None = None,
    signing_key: bytes | None = None,
    signing_key_id: str = "",
) -> disagg_pb2.SignedEncoderHandoff | None:
    """Return a ``SignedEncoderHandoff`` envelope (forwarded verbatim or freshly wrapped)."""
    if signed_encoder_handoff is not None:
        if not isinstance(signed_encoder_handoff, disagg_pb2.SignedEncoderHandoff):
            raise EngineValidationError(
                f"signed_encoder_handoff must be SignedEncoderHandoff, got "
                f"{type(signed_encoder_handoff).__name__}.",
                field="encoder_handoff",
            )
        if not signed_encoder_handoff.handoff_bytes:
            raise EngineValidationError(
                "signed_encoder_handoff.handoff_bytes must be non-empty.",
                code=common_pb2.ERROR_CODE_HANDOFF_INVALID,
                field="encoder_handoff",
            )
        has_ep = _has_encoder_ep_fields(params)
        if has_ep or encoded_media_refs:
            ho_in = disagg_pb2.EncoderHandoff()
            try:
                ho_in.ParseFromString(signed_encoder_handoff.handoff_bytes)
                signed_kwargs, signed_refs = decode_encoder_handoff(ho_in)
            except (DecodeError, EngineProtocolError) as exc:
                raise EngineValidationError(
                    f"Malformed EncoderHandoff in signed_encoder_handoff: {exc}",
                    code=common_pb2.ERROR_CODE_HANDOFF_INVALID,
                    field="encoder_handoff",
                ) from exc
            if encoded_media_refs:
                coerced_refs = tuple(_coerce_encoded_media_ref_bytes(r) for r in encoded_media_refs)
                if coerced_refs != signed_refs:
                    raise EngineValidationError(
                        "Mirror encoded_media_refs conflicts with signed_encoder_handoff.",
                        field="encoder_handoff",
                    )
            if has_ep and params is not None:
                signed_handles = signed_kwargs.get("multimodal_embedding_handles")
                for attr in _ENCODER_EP_ATTRS:
                    mirror_val = getattr(params, attr)
                    if mirror_val is None:
                        continue
                    signed_val = signed_kwargs.get(attr)
                    if attr == "multimodal_hashes" and signed_val is None:
                        if (
                            isinstance(signed_handles, list)
                            and signed_handles
                            and isinstance(mirror_val, list)
                            and len(mirror_val) == len(signed_handles)
                        ):
                            continue
                    if attr == "multimodal_embedding_handles" and isinstance(mirror_val, list):
                        if [_normalize_handle_for_mirror_eq(h) for h in mirror_val] == signed_val:
                            continue
                    elif attr in (
                        "mrope_position_ids_handle",
                        "mrope_position_deltas_handle",
                    ):
                        if _normalize_handle_for_mirror_eq(mirror_val) == signed_val:
                            continue
                    if signed_val != mirror_val:
                        raise EngineValidationError(
                            f"Mirror {attr} conflicts with signed_encoder_handoff.",
                            field="encoder_handoff",
                        )
        out = disagg_pb2.SignedEncoderHandoff()
        out.CopyFrom(signed_encoder_handoff)
        return out
    ho = encode_encoder_handoff(
        params if params is not None else DisaggregatedParams(),
        encoded_media_refs=encoded_media_refs,
    )
    if ho is None:
        return None
    return wire_codec.sign_encoder_handoff(ho, key=signing_key, key_id=signing_key_id)


def decode_encoder_handoff(
    ho: disagg_pb2.EncoderHandoff,
) -> tuple[dict[str, object], tuple[bytes, ...]]:
    """Decode ``EncoderHandoff`` into native ``DisaggregatedParams`` E-P kwargs + ``EncodedMediaRef`` bytes."""
    out: dict[str, object] = {}
    decoded_handles: list[dict[str, object]] | None = None
    decoded_hashes: list[list[int]] | None = None
    try:
        if ho.embedding_handles or ho.has_empty_embedding_handles:
            if ho.has_empty_embedding_handles and ho.embedding_handles:
                raise EngineProtocolError(
                    "EncoderHandoff sets has_empty_embedding_handles with non-empty embedding_handles."
                )
            decoded_handles = [
                tensor_handles.decode_external_tensor_handle(h) for h in ho.embedding_handles
            ]
            out["multimodal_embedding_handles"] = decoded_handles
        if ho.HasField("mrope_position_ids_handle"):
            out["mrope_position_ids_handle"] = tensor_handles.decode_external_tensor_handle(
                ho.mrope_position_ids_handle
            )
        if ho.HasField("mrope_position_deltas_handle"):
            out["mrope_position_deltas_handle"] = tensor_handles.decode_external_tensor_handle(
                ho.mrope_position_deltas_handle
            )
    except (TypeError, ValueError) as exc:
        raise EngineProtocolError(
            f"Malformed external tensor handle in EncoderHandoff: {exc}"
        ) from exc
    if ho.multimodal_hashes or ho.has_empty_multimodal_hashes:
        if ho.has_empty_multimodal_hashes and ho.multimodal_hashes:
            raise EngineProtocolError(
                "EncoderHandoff sets has_empty_multimodal_hashes with non-empty multimodal_hashes."
            )
        if any(len(digest) != 32 for digest in ho.multimodal_hashes):
            raise EngineProtocolError("EncoderHandoff.multimodal_hashes entry must be 32 bytes.")
        decoded_hashes = [list(struct.unpack("<8i", digest)) for digest in ho.multimodal_hashes]
        out["multimodal_hashes"] = decoded_hashes
    if decoded_handles is not None:
        if decoded_hashes is not None:
            if len(decoded_handles) != len(decoded_hashes):
                raise EngineProtocolError(
                    f"EncoderHandoff embedding_handles ({len(decoded_handles)}) and "
                    f"multimodal_hashes ({len(decoded_hashes)}) length mismatch."
                )
        elif not decoded_handles:
            raise EngineProtocolError(
                "EncoderHandoff with empty embedding_handles requires empty multimodal_hashes."
            )
    if ho.HasField("multimodal_input_layout"):
        try:
            raw_layout = json.loads(
                ho.multimodal_input_layout, parse_constant=reject_non_finite_json
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise EngineProtocolError(f"Invalid multimodal_input_layout JSON: {exc}") from exc
        if not isinstance(raw_layout, dict) or (set(raw_layout) - _LAYOUT_FIELDS_SET):
            raise EngineProtocolError("Invalid multimodal_input_layout keys.")
        try:
            from tensorrt_llm.inputs.multimodal import MultimodalInputLayout

            out["multimodal_input_layout"] = MultimodalInputLayout(**raw_layout)
        except (TypeError, ValueError) as exc:
            raise EngineProtocolError(f"Invalid MultimodalInputLayout payload: {exc}") from exc
    refs = tuple(bytes(r.opaque_state) for r in ho.encoded_media_refs)
    if any(not r for r in refs):
        raise EngineProtocolError("EncoderHandoff.encoded_media_refs contains empty opaque_state.")
    return out, refs


def _unwrap_per_beam_logprob_entry(entry: object) -> object:
    """Normalize single-wrapped nested list/tuple per-beam entries (e.g. ``[{tid: lp}]``)."""
    while isinstance(entry, (list, tuple)):
        if len(entry) == 0:
            return {}
        if len(entry) != 1:
            raise EngineValidationError(
                f"Expected single first-token logprob per beam, got sequence of length {len(entry)}.",
                field="disagg.handoff",
            )
        entry = entry[0]
    return entry


def encode_first_token_logprobs(
    first_gen_log_probs: Sequence[object],
    first_gen_tokens: Sequence[int] | None = None,
) -> list[disagg_pb2.FirstTokenLogprob]:
    """Encode native ``first_gen_log_probs`` losslessly using v1.5 ``TopLogprob.rank`` presence."""
    out: list[disagg_pb2.FirstTokenLogprob] = []
    for beam_idx, raw_entry in enumerate(first_gen_log_probs):
        entry = _unwrap_per_beam_logprob_entry(raw_entry)
        sampled_tid = (
            int(first_gen_tokens[beam_idx])
            if (first_gen_tokens is not None and beam_idx < len(first_gen_tokens))
            else -1
        )
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            out.append(
                disagg_pb2.FirstTokenLogprob(
                    token_id=sampled_tid,
                    logprob=float(entry),
                    rank=0,
                )
            )
            continue
        if not isinstance(entry, Mapping):
            raise EngineValidationError(
                f"Unsupported first_gen_log_probs entry type: {type(entry).__name__}.",
                field="disagg.handoff",
            )
        if not entry:
            out.append(disagg_pb2.FirstTokenLogprob(token_id=-1, logprob=float("nan"), rank=0))
            continue
        items = list(entry.items())
        if sampled_tid not in entry:
            sampled_tid = int(items[0][0])
        sampled_obj = entry[sampled_tid]
        sampled_lp = float(getattr(sampled_obj, "logprob", sampled_obj))
        sampled_rank_raw = getattr(sampled_obj, "rank", None)
        sampled_rank = (
            0
            if sampled_rank_raw is None
            else _uint(sampled_rank_raw, _U32_MAX, "disagg.handoff", "rank")
        )
        msg = disagg_pb2.FirstTokenLogprob(
            token_id=sampled_tid,
            logprob=sampled_lp,
            rank=sampled_rank,
        )
        for tid_raw, lp_obj in items:
            tid = int(tid_raw)
            lp_val = float(getattr(lp_obj, "logprob", lp_obj))
            rank_raw = getattr(lp_obj, "rank", None)
            cand = msg.topk.add(token_id=tid, logprob=lp_val)
            if rank_raw is not None:
                cand.rank = _uint(rank_raw, _U32_MAX, "disagg.handoff", "rank")
        out.append(msg)
    return out


def _decode_first_lps(
    entries: Sequence[disagg_pb2.FirstTokenLogprob],
    *,
    peer_protocol_minor: int | None = None,
) -> list[float | dict[int, object]]:
    decoded: list[float | dict[int, object]] = []
    use_explicit_presence = peer_protocol_minor is not None and peer_protocol_minor >= 5
    for entry in entries:
        token_id = int(entry.token_id)
        rank = int(entry.rank)
        if not entry.topk and rank == 0:
            logprob_value = float(entry.logprob)
            decoded.append({} if token_id == -1 and math.isnan(logprob_value) else logprob_value)
            continue
        sampled_cand = next((cand for cand in entry.topk if int(cand.token_id) == token_id), None)
        sampled_logprob = (
            float(sampled_cand.logprob) if sampled_cand is not None else float(entry.logprob)
        )
        if sampled_cand is not None and sampled_cand.HasField("rank"):
            sampled_rank: int | None = int(sampled_cand.rank)
        elif use_explicit_presence and sampled_cand is not None and rank == 0:
            sampled_rank = None
        else:
            sampled_rank = rank or None
        token_map: dict[int, object] = {
            token_id: make_logprob(logprob=sampled_logprob, rank=sampled_rank)
        }
        for position, cand in enumerate(entry.topk, 1):
            cand_id = int(cand.token_id)
            if cand_id == token_id:
                continue
            if cand.HasField("rank"):
                cand_rank: int | None = int(cand.rank)
            elif use_explicit_presence:
                cand_rank = None
            else:
                cand_rank = position
            token_map[cand_id] = make_logprob(logprob=float(cand.logprob), rank=cand_rank)
        decoded.append(token_map)
    return decoded


def _parse_handoff_readonly(
    raw: _BytesLike,
    *,
    proto_err: bool,
    max_handoff_bytes: int | None = None,
    require_unsigned_gen_first: bool = False,
) -> tuple[disagg_pb2.SignedHandoff, disagg_pb2.KvHandoff]:
    fail = EngineProtocolError if proto_err else _herr
    raw_mv = _byte_view(raw, proto_err=proto_err)
    _check_handoff_size(len(raw_mv), max_handoff_bytes, proto_err=proto_err)
    signed, kv = disagg_pb2.SignedHandoff(), disagg_pb2.KvHandoff()
    try:
        signed.ParseFromString(raw if isinstance(raw, bytes) else raw_mv.tobytes())
        if (
            not signed.handoff_bytes
            or (signed.key_id and not signed.mac)
            or (signed.mac and not signed.key_id.strip())
        ):
            raise fail("SignedHandoff requires handoff_bytes and valid mac/key_id pairing.")
        if signed.mac and len(signed.mac) != 32:
            raise fail("SignedHandoff.mac must be 32 bytes when present.")
        kv.ParseFromString(signed.handoff_bytes)
        if not kv.ctx_instance_id.strip():
            raise fail("KvHandoff requires a non-empty ctx_instance_id.")
        if (
            require_unsigned_gen_first
            and int(kv.schedule_style) == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
            and (signed.mac or signed.key_id)
        ):
            raise fail("GENERATION_FIRST SignedHandoff must not carry mac or key_id.")
    except DecodeError as exc:
        raise fail("Malformed SignedHandoff/KvHandoff protobuf payload.") from exc
    return signed, kv


def _validate_phase_and_fields(
    req: request_pb2.Request, params: DisaggregatedParams, expected_phase: int
) -> None:
    rt = params.request_type
    phase = _REQ_TYPE_TO_PHASE.get(rt.strip().lower()) if isinstance(rt, str) else None
    if phase != expected_phase:
        raise EngineValidationError(f"Unexpected request_type: {rt!r}.", field="phase")
    code = common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    if req.HasField("sampling") and int(req.sampling.num_sequences) > 1:
        raise EngineValidationError("num_sequences > 1.", code=code, field="sampling.num_sequences")


def apply_encoder_request_disagg(
    req: request_pb2.Request,
    params: DisaggregatedParams | None = None,
    *,
    disagg_request_id: int | None = None,
    disagg_extra: common_pb2.TypedExtension | None = None,
) -> None:
    """Populate ``PHASE_ENCODER_ONLY`` disaggregated fields."""
    if params is not None and params.request_type is not None:
        _validate_phase_and_fields(req, params, int(common_pb2.PHASE_ENCODER_ONLY))
    req.phase = common_pb2.PHASE_ENCODER_ONLY
    req.ClearField("disagg")
    req.disagg.SetInParent()
    rid = disagg_request_id
    if rid is None and params is not None:
        rid = params.disagg_request_id
    if rid is not None:
        req.disagg.request_id = _uint(rid, _U64_MAX, "disagg.request_id", "id")
    if disagg_extra is not None:
        req.disagg.extra.CopyFrom(disagg_extra)


def apply_context_request_disagg(
    req: request_pb2.Request,
    params: DisaggregatedParams,
    *,
    default_schedule_style: DisaggScheduleStyle | None = DisaggScheduleStyle.CONTEXT_FIRST,
    encoded_media_refs: Sequence[object] | None = None,
    signed_encoder_handoff: disagg_pb2.SignedEncoderHandoff | None = None,
    disagg_extra: common_pb2.TypedExtension | None = None,
) -> None:
    """Populate ``PHASE_CONTEXT_ONLY`` fields without altering ``stop.max_tokens``."""
    _validate_phase_and_fields(req, params, int(common_pb2.PHASE_CONTEXT_ONLY))
    style = params.schedule_style if params.schedule_style is not None else default_schedule_style
    proto_style = schedule_style_to_proto(style)
    request_id: int | None = None
    if params.disagg_request_id is not None:
        request_id = _uint(params.disagg_request_id, _U64_MAX, "disagg.request_id", "id")
    elif proto_style == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
        raise EngineValidationError("request_id required.", field="disagg.request_id")
    signed_enc = encode_signed_encoder_handoff(
        params,
        encoded_media_refs=encoded_media_refs,
        signed_encoder_handoff=signed_encoder_handoff,
    )
    req.phase = common_pb2.PHASE_CONTEXT_ONLY
    req.ClearField("disagg")
    req.ClearField("encoder_handoff")
    req.disagg.schedule_style = proto_style
    if request_id is not None:
        req.disagg.request_id = request_id
    if signed_enc is not None:
        req.encoder_handoff.CopyFrom(signed_enc)
    if disagg_extra is not None:
        req.disagg.extra.CopyFrom(disagg_extra)


def _parse_row_extra(
    row_extra: _BytesLike | output_pb2.RowExtra | None,
) -> output_pb2.RowExtra | None:
    if row_extra is None or isinstance(row_extra, output_pb2.RowExtra):
        return row_extra
    if isinstance(row_extra, _BYTES_T):
        extra = output_pb2.RowExtra()
        try:
            extra.ParseFromString(bytes(row_extra))
        except DecodeError as exc:
            raise EngineProtocolError("Malformed RowExtra protobuf payload.") from exc
        return extra
    raise EngineProtocolError(f"Unsupported row_extra type: {type(row_extra).__name__}")


def _kv_handoff_to_disaggregated_params(
    kv: disagg_pb2.KvHandoff,
    *,
    wrapped_opaque_state: bytes,
    ctx_usage: dict[str, object] | None,
    prefer_torch: bool,
    peer_protocol_minor: int | None = None,
) -> tuple[DisaggregatedParams, bool, object, object, tuple[bytes, ...]]:
    style = PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(kv.schedule_style))
    if style is None:
        raise EngineProtocolError(f"Invalid KvHandoff schedule_style: {kv.schedule_style}.")
    disagg_request_id = int(kv.disagg_request_id)
    ctx_request_id = (
        int(kv.ctx_engine_request_id) if kv.HasField("ctx_engine_request_id") else disagg_request_id
    )
    remote_tail_start = int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    is_tail = remote_tail_start is not None
    multimodal = kv.multimodal if kv.HasField("multimodal") else None
    first_gen_tokens: list[int] = []
    draft_tokens: list[int] | None = []
    first_gen_log_probs: list[float | dict[int, object]] | None = None
    first_gen_logits: list[object] | None = None
    mrope_ids: object = None
    mrope_deltas: object = None
    encoder_kwargs: dict[str, object] = {}
    encoded_refs: tuple[bytes, ...] = ()
    prompt_embeds_ident: PromptEmbeds | None = None
    try:
        if not is_tail:
            first_gen_tokens = [int(t) for t in kv.first_gen_tokens]
            draft_tokens = [int(t) for t in kv.draft_tokens] or None
            if kv.first_gen_logprobs:
                first_gen_log_probs = _decode_first_lps(
                    kv.first_gen_logprobs, peer_protocol_minor=peer_protocol_minor
                )
            if kv.first_gen_logits:
                first_gen_logits = [
                    wire_codec.inline_tensor_to_tensor(t, prefer_torch=prefer_torch)
                    for t in kv.first_gen_logits
                ]
        if multimodal is not None:
            if multimodal.HasField("mrope_position_ids"):
                mrope_ids = wire_codec.inline_tensor_to_tensor(
                    multimodal.mrope_position_ids, prefer_torch=prefer_torch
                )
            if multimodal.HasField("mrope_position_deltas"):
                mrope_deltas = wire_codec.inline_tensor_to_tensor(
                    multimodal.mrope_position_deltas, prefer_torch=prefer_torch
                )
        if kv.HasField("encoder"):
            encoder_kwargs, encoded_refs = decode_encoder_handoff(kv.encoder)
        if kv.HasField("prompt_embeds_identity"):
            prompt_embeds_ident = decode_prompt_embeds_identity(kv.prompt_embeds_identity)
        params = DisaggregatedParams(
            request_type="context_only",
            first_gen_tokens=first_gen_tokens,
            first_gen_log_probs=first_gen_log_probs,
            first_gen_logits=first_gen_logits,
            ctx_request_id=ctx_request_id,
            opaque_state=wrapped_opaque_state,
            draft_tokens=draft_tokens,
            disagg_request_id=disagg_request_id,
            ctx_dp_rank=int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None,
            ctx_info_endpoint=kv.ctx_endpoint or None,
            schedule_style=style,
            ctx_usage=ctx_usage,
            remote_tail_start=remote_tail_start,
            multimodal_positions=(
                list(multimodal.positions) if (multimodal and multimodal.positions) else None
            ),
            multimodal_lengths=(
                list(multimodal.lengths) if (multimodal and multimodal.lengths) else None
            ),
            prompt_embeds=prompt_embeds_ident,
            **encoder_kwargs,
        )
    except (ValueError, TypeError, AssertionError) as exc:
        raise EngineProtocolError(f"Malformed KvHandoff payload: {exc}") from exc
    return params, is_tail, mrope_ids, mrope_deltas, encoded_refs


def _parse_encoder_handoff_readonly(
    signed_enc: disagg_pb2.SignedEncoderHandoff,
    *,
    max_handoff_bytes: int | None = None,
    integrity_scheme: int | None = None,
    allowed_key_ids: Collection[str] | None = None,
) -> disagg_pb2.EncoderHandoff:
    """Validate outer ``SignedEncoderHandoff`` envelope and decode inner ``EncoderHandoff``."""
    _check_handoff_size(signed_enc.ByteSize(), max_handoff_bytes, proto_err=True)
    if (
        not signed_enc.handoff_bytes
        or (signed_enc.key_id and not signed_enc.mac)
        or (signed_enc.mac and not signed_enc.key_id.strip())
    ):
        raise EngineProtocolError(
            "SignedEncoderHandoff requires handoff_bytes and valid mac/key_id pairing."
        )
    if signed_enc.mac and len(signed_enc.mac) != 32:
        raise EngineProtocolError("SignedEncoderHandoff.mac must be 32 bytes when present.")
    if integrity_scheme is not None:
        scheme = int(integrity_scheme)
        if scheme == int(capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256):
            if len(signed_enc.mac) != 32 or not signed_enc.key_id.strip():
                raise EngineProtocolError(
                    "SignedEncoderHandoff requires 32-byte mac and key_id under HMAC_SHA256."
                )
            if allowed_key_ids:
                valid_keys = {str(k) for k in allowed_key_ids if str(k).strip()}
                if valid_keys and signed_enc.key_id not in valid_keys:
                    raise EngineProtocolError(
                        "SignedEncoderHandoff key_id is not accepted by integrity policy."
                    )
        elif scheme == int(capabilities_pb2.INTEGRITY_SCHEME_NONE):
            if signed_enc.mac or signed_enc.key_id:
                raise EngineProtocolError(
                    "SignedEncoderHandoff mac and key_id must be empty under INTEGRITY_SCHEME_NONE."
                )
        else:
            raise EngineProtocolError(
                f"Unsupported disagg integrity scheme for SignedEncoderHandoff: {scheme}."
            )
    ho = disagg_pb2.EncoderHandoff()
    try:
        ho.ParseFromString(signed_enc.handoff_bytes)
    except DecodeError as exc:
        raise EngineProtocolError(
            "Malformed EncoderHandoff bytes in SignedEncoderHandoff."
        ) from exc
    return ho


def decode_encoder_response(
    finish: int,
    *,
    row_extra: _BytesLike | output_pb2.RowExtra | None = None,
    row_tokens: Sequence[int] = (),
    max_handoff_bytes: int | None = None,
    integrity_scheme: int | None = None,
    allowed_key_ids: Collection[str] | None = None,
) -> EncoderResponseHandoff:
    """Decode a ``FINISH_REASON_ENCODER_DONE`` terminal row (dual-track)."""
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    if int(finish) != int(common_pb2.FINISH_REASON_ENCODER_DONE):
        raise EngineProtocolError(f"Unsupported encoder-only finish reason: {finish}")
    if row_tokens:
        raise EngineProtocolError("ENCODER_DONE requires empty tokens.")
    extra = _parse_row_extra(row_extra)
    if extra is None:
        raise EngineProtocolError("ENCODER_DONE row requires RowExtra payload.")
    if extra.HasField("handoff"):
        raise EngineProtocolError("ENCODER_DONE row must not carry RowExtra.handoff.")
    if extra.HasField("encoder_handoff"):
        signed_enc = disagg_pb2.SignedEncoderHandoff()
        signed_enc.CopyFrom(extra.encoder_handoff)
        ho = _parse_encoder_handoff_readonly(
            signed_enc,
            max_handoff_bytes=limit,
            integrity_scheme=integrity_scheme,
            allowed_key_ids=allowed_key_ids,
        )
    elif (
        extra.mm_embedding_handles
        or extra.has_empty_mm_embedding_handles
        or extra.HasField("mrope_position_ids_handle")
        or extra.HasField("mrope_position_deltas_handle")
    ):
        if integrity_scheme is not None and int(integrity_scheme) != int(
            capabilities_pb2.INTEGRITY_SCHEME_NONE
        ):
            raise EngineProtocolError(
                "Unsigned legacy RowExtra handles are forbidden when integrity protection is enabled."
            )
        ho = disagg_pb2.EncoderHandoff(
            embedding_handles=extra.mm_embedding_handles,
            has_empty_embedding_handles=extra.has_empty_mm_embedding_handles,
            has_empty_multimodal_hashes=(
                bool(extra.has_empty_mm_embedding_handles) and not extra.mm_embedding_handles
            ),
        )
        if extra.HasField("mrope_position_ids_handle"):
            ho.mrope_position_ids_handle.CopyFrom(extra.mrope_position_ids_handle)
        if extra.HasField("mrope_position_deltas_handle"):
            ho.mrope_position_deltas_handle.CopyFrom(extra.mrope_position_deltas_handle)
        signed_enc = wire_codec.sign_encoder_handoff(ho)
        _check_handoff_size(signed_enc.ByteSize(), limit, proto_err=True)
    else:
        raise EngineProtocolError("ENCODER_DONE row missing encoder_handoff or tensor handles.")
    enc_kwargs, refs = decode_encoder_handoff(ho)
    try:
        params = DisaggregatedParams(**enc_kwargs)
    except (ValueError, TypeError, AssertionError) as exc:
        raise EngineProtocolError(f"Malformed EncoderHandoff payload: {exc}") from exc
    return EncoderResponseHandoff(
        disaggregated_params=params,
        encoded_media_refs=refs,
        encoder_handoff=ho,
        signed_encoder_handoff=signed_enc,
    )


def decode_context_response(
    finish: int,
    *,
    raw_signed_handoff: _BytesLike | None = None,
    row_extra: _BytesLike | output_pb2.RowExtra | None = None,
    row_tokens: Sequence[int] = (),
    prefill_usage: common_pb2.PrefillUsage | None = None,
    usage: output_pb2.Usage | None = None,
    prefer_torch: bool = True,
    max_handoff_bytes: int | None = None,
    peer_protocol_minor: int | None = None,
) -> ContextResponseHandoff:
    """Decode a context-only terminal row across all three context terminal cases.

    Although ``common.proto`` documents ``FinalInfo.prefill_usage`` on
    ``FINISH_REASON_CONTEXT_DONE``, an omitted ``prefill_usage`` is accepted
    (yielding ``ctx_usage=None``) for compatibility with native TRT-LLM context
    workers that emit ``FinalInfo.prefill_usage`` only when ``ctx_usage`` is set.
    """
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    finish_reason = int(finish)
    extra = _parse_row_extra(row_extra)
    if extra is not None and extra.HasField("final_info"):
        final_info = extra.final_info
        if prefill_usage is None and final_info.HasField("prefill_usage"):
            prefill_usage = final_info.prefill_usage
        if usage is None and final_info.HasField("usage"):
            usage = final_info.usage
    ctx_usage = decode_prefill_usage(prefill_usage) if prefill_usage is not None else None
    if finish_reason in (
        common_pb2.FINISH_REASON_END_ID,
        common_pb2.FINISH_REASON_STOP_SEQUENCE,
    ):
        if raw_signed_handoff is not None or (extra is not None and extra.HasField("handoff")):
            raise EngineProtocolError("Early-stop context row must not carry a SignedHandoff.")
        emitted_tokens = [int(t) for t in row_tokens]
        if not emitted_tokens:
            raise EngineProtocolError("Early-stop context row must carry the sampled token.")
        completion_tokens = (
            int(usage.completion_tokens)
            if (usage and usage.completion_tokens)
            else len(emitted_tokens)
        )
        params = DisaggregatedParams(request_type="context_only", ctx_usage=ctx_usage)
        return ContextResponseHandoff(
            terminal_case=ContextTerminalCase.EARLY_STOP_SKIP_GEN,
            needs_generation=False,
            finish_reason="stop",
            output_token_ids=emitted_tokens,
            completion_tokens=completion_tokens,
            disaggregated_params=params,
        )
    if finish_reason != common_pb2.FINISH_REASON_CONTEXT_DONE:
        raise EngineProtocolError(f"Unsupported context-only finish reason: {finish_reason}")
    if row_tokens or (usage is not None and int(usage.completion_tokens) != 0):
        raise EngineProtocolError("CONTEXT_DONE requires empty tokens and completion_tokens=0.")
    if raw_signed_handoff is None:
        if extra is None or not extra.HasField("handoff"):
            raise EngineProtocolError("CONTEXT_DONE row requires SignedHandoff payload.")
        _check_handoff_size(extra.handoff.ByteSize(), limit, proto_err=True)
        raw_payload: _BytesLike = extra.handoff.SerializeToString()
    else:
        raw_payload = raw_signed_handoff
    _, kv = _parse_handoff_readonly(raw_payload, proto_err=True, max_handoff_bytes=limit)
    raw_bytes = raw_payload if isinstance(raw_payload, bytes) else bytes(raw_payload)
    try:
        wrapped = wrap_signed_handoff_as_opaque_state(raw_bytes)
    except EngineValidationError as exc:
        raise EngineProtocolError(f"Failed to wrap SignedHandoff payload: {exc}") from exc
    params, is_tail, mrope_ids, mrope_deltas, encoded_refs = _kv_handoff_to_disaggregated_params(
        kv,
        wrapped_opaque_state=wrapped,
        ctx_usage=ctx_usage,
        prefer_torch=prefer_torch,
        peer_protocol_minor=peer_protocol_minor,
    )
    is_gen_first = int(kv.schedule_style) == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
    terminal_case = ContextTerminalCase.REMOTE_TAIL if is_tail else ContextTerminalCase.CONTEXT_DONE
    return ContextResponseHandoff(
        terminal_case=terminal_case,
        needs_generation=not is_gen_first,
        finish_reason="length",
        output_token_ids=[],
        completion_tokens=0,
        disaggregated_params=params,
        raw_signed_handoff=raw_bytes,
        kv_handoff=kv,
        mrope_position_ids=mrope_ids,
        mrope_position_deltas=mrope_deltas,
        encoded_media_refs=encoded_refs,
    )


def _validate_rendezvous_ticket(ticket: object) -> disagg_pb2.RendezvousTicket:
    if not isinstance(ticket, disagg_pb2.RendezvousTicket):
        raise _herr("rendezvous_ticket must be a RendezvousTicket proto.")
    if not ticket.ctx_instance_id.strip():
        raise _herr("RendezvousTicket.ctx_instance_id must be non-empty.")
    if not ticket.transfer_backend.strip():
        raise _herr("RendezvousTicket.transfer_backend must be non-empty.")
    if not ticket.endpoint.strip():
        raise _herr("RendezvousTicket.endpoint must be non-empty.")
    if (
        (ticket.mac and len(ticket.mac) != 32)
        or (ticket.key_id and not ticket.mac)
        or (ticket.mac and not ticket.key_id.strip())
    ):
        raise _herr("RendezvousTicket mac/key_id pairing is invalid.")
    return ticket


def build_generation_first_handoff(
    ticket: disagg_pb2.RendezvousTicket,
    disagg_request_id: int,
    *,
    max_handoff_bytes: int | None = None,
) -> disagg_pb2.SignedHandoff:
    """Assemble the 7-field unsigned ``GENERATION_FIRST`` rendezvous ``SignedHandoff`` subset.

    Copies ``ticket`` verbatim into ``KvHandoff.rendezvous_ticket`` and derives
    ``ctx_instance_id``, ``ctx_dp_rank``, ``ctx_endpoint``, and ``transfer_backend``
    from ``ticket`` so outer routing fields match the signed ticket.
    """
    valid_ticket = _validate_rendezvous_ticket(ticket)
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    req_id = _uint(disagg_request_id, _U64_MAX, "disagg.request_id", "disagg_request_id")
    kv = disagg_pb2.KvHandoff(
        disagg_request_id=req_id,
        ctx_instance_id=valid_ticket.ctx_instance_id,
        ctx_endpoint=valid_ticket.endpoint,
        transfer_backend=valid_ticket.transfer_backend,
        schedule_style=common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
    )
    if valid_ticket.HasField("attention_dp_rank"):
        kv.ctx_dp_rank = int(valid_ticket.attention_dp_rank)
    kv.rendezvous_ticket.CopyFrom(valid_ticket)
    signed = disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString())
    _check_handoff_size(signed.ByteSize(), limit, proto_err=False)
    return signed


_GEN_FIRST_ALLOWED_FIELDS = frozenset(
    {
        "disagg_request_id",
        "ctx_instance_id",
        "transfer_backend",
        "schedule_style",
        "ctx_endpoint",
        "ctx_dp_rank",
        "rendezvous_ticket",
    }
)


def _validate_gen_first_kv_and_mirrors(
    kv: disagg_pb2.KvHandoff,
    params: DisaggregatedParams,
) -> disagg_pb2.RendezvousTicket:
    """Validate 7-field GENERATION_FIRST KvHandoff and outer mirror consistency against ticket."""
    if not kv.HasField("rendezvous_ticket"):
        raise _herr("GENERATION_FIRST KvHandoff requires rendezvous_ticket.")
    extras = [fd.name for fd, _ in kv.ListFields() if fd.name not in _GEN_FIRST_ALLOWED_FIELDS]
    if extras:
        raise _herr(f"GENERATION_FIRST KvHandoff carries disallowed field(s): {extras}.")
    ticket = _validate_rendezvous_ticket(kv.rendezvous_ticket)
    if (
        kv.ctx_instance_id != ticket.ctx_instance_id
        or kv.transfer_backend != ticket.transfer_backend
        or kv.ctx_endpoint != ticket.endpoint
    ):
        raise _herr("GENERATION_FIRST KvHandoff routing fields conflict with RendezvousTicket.")
    if kv.HasField("ctx_dp_rank") != ticket.HasField("attention_dp_rank") or (
        kv.HasField("ctx_dp_rank") and int(kv.ctx_dp_rank) != int(ticket.attention_dp_rank)
    ):
        raise _herr("GENERATION_FIRST KvHandoff ctx_dp_rank conflicts with RendezvousTicket.")
    if params.ctx_info_endpoint is not None and params.ctx_info_endpoint != ticket.endpoint:
        raise _herr("Mirror ctx_info_endpoint conflicts with RendezvousTicket.", "disagg.handoff")
    if params.ctx_dp_rank is not None:
        if not ticket.HasField("attention_dp_rank") or (
            _uint(params.ctx_dp_rank, _U32_MAX, "disagg.handoff", "ctx_dp_rank")
            != int(ticket.attention_dp_rank)
        ):
            raise _herr("Mirror ctx_dp_rank conflicts with RendezvousTicket.", "disagg.handoff")
    return ticket


def build_generation_first_server_info_params(
    rendezvous_tickets: Sequence[disagg_pb2.RendezvousTicket],
    *,
    attention_dp_size: int | None = None,
    max_handoff_bytes: int | None = None,
    expected_instance_id: str | None = None,
    expected_transfer_backend: str | None = None,
    require_mac: bool | None = None,
    valid_key_ids: frozenset[str] | None = None,
) -> dict[str, object]:
    """Synthesize ``/server_info.disaggregated_params`` from ``Capabilities.disagg.rendezvous``.

    Prefers a broadcast ticket (without ``attention_dp_rank``), which works for any
    attention-DP topology including hosts that omit ``Capabilities.parallel``. Falls back
    to a rank-targeted ticket only when ``attention_dp_size == 1`` and the ticket targets
    rank 0; multi-rank attention-DP hosts (or hosts with unknown ``attention_dp_size``)
    must advertise a broadcast ticket. Wraps a template 7-field unsigned ``SignedHandoff``
    (``disagg_request_id=0``) inside ``encoded_opaque_state`` so the orchestrator can
    relay the signed ``RendezvousTicket`` to the generation frontend without HTTP schema
    changes. Returns an empty dict when no valid matching ticket is present.
    """
    valid_tickets: list[disagg_pb2.RendezvousTicket] = []
    for raw_ticket in rendezvous_tickets:
        try:
            ticket = _validate_rendezvous_ticket(raw_ticket)
        except EngineValidationError:
            continue
        if expected_instance_id is not None and ticket.ctx_instance_id != expected_instance_id:
            continue
        if (
            expected_transfer_backend is not None
            and ticket.transfer_backend != expected_transfer_backend
        ):
            continue
        if require_mac is True:
            if len(ticket.mac) != 32 or not ticket.key_id.strip():
                continue
            if valid_key_ids is not None and ticket.key_id not in valid_key_ids:
                continue
        elif require_mac is False and (ticket.mac or ticket.key_id):
            continue
        valid_tickets.append(ticket)
    if not valid_tickets:
        return {}
    chosen = next(
        (t for t in valid_tickets if not t.HasField("attention_dp_rank")),
        None,
    )
    if chosen is None and attention_dp_size == 1:
        chosen = next(
            (t for t in valid_tickets if int(t.attention_dp_rank) == 0),
            None,
        )
    if chosen is None:
        return {}
    try:
        template = build_generation_first_handoff(chosen, 0, max_handoff_bytes=max_handoff_bytes)
    except EngineValidationError:
        return {}
    wrapped = wrap_signed_handoff_as_opaque_state(template.SerializeToString())
    return {
        "ctx_dp_rank": int(chosen.attention_dp_rank)
        if chosen.HasField("attention_dp_rank")
        else None,
        "ctx_info_endpoint": [chosen.endpoint],
        "encoded_opaque_state": base64.b64encode(wrapped).decode("ascii"),
    }


def apply_generation_request_disagg(
    req: request_pb2.Request,
    params: DisaggregatedParams,
    *,
    prompt_tail_omitted_tokens: int = 0,
    max_handoff_bytes: int | None = None,
    disagg_extra: common_pb2.TypedExtension | None = None,
) -> GenerationRequestHandoff:
    """Populate ``PHASE_GENERATION_ONLY`` using raw ``SignedHandoff`` as authoritative envelope.

    Populates only ``req.phase`` and ``req.disagg`` without modifying
    ``req.prompt_tokens``. When ``result.kv_handoff`` carries a non-empty
    ``expanded_prompt_tokens`` (media-mode rewrite), the caller is responsible
    for replacing ``req.prompt_tokens`` with those tokens per ``request.proto``.
    """
    _validate_phase_and_fields(req, params, int(common_pb2.PHASE_GENERATION_ONLY))
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    omitted_tokens = _uint(
        prompt_tail_omitted_tokens, _U32_MAX, "disagg.prompt_tail_omitted_tokens", "n"
    )
    raw = unwrap_signed_handoff_from_opaque_state(params.opaque_state, max_handoff_bytes=limit)
    signed, kv = _parse_handoff_readonly(
        raw, proto_err=False, max_handoff_bytes=limit, require_unsigned_gen_first=True
    )
    envelope_style = int(kv.schedule_style)
    outer_style = params.schedule_style
    if envelope_style not in PROTO_SCHEDULE_STYLE_TO_NATIVE:
        raise _herr(f"Invalid KvHandoff schedule_style: {envelope_style}.", "disagg.schedule_style")
    if outer_style is None and envelope_style == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
        raise _herr(
            "GENERATION_FIRST requires explicit schedule_style.",
            "disagg.schedule_style",
        )
    if outer_style is not None and schedule_style_to_proto(outer_style) != envelope_style:
        raise _herr("Mirror schedule_style conflicts with SignedHandoff.", "disagg.schedule_style")

    # For generation-first, verify RendezvousTicket subset and mirrors whenever a ticket
    # is present (both /server_info templates and pre-stamped envelopes), and never allow
    # an unstamped template sentinel (disagg_request_id=0) onto the wire.
    if envelope_style == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
        if int(kv.disagg_request_id) == 0:
            ticket = _validate_gen_first_kv_and_mirrors(kv, params)
            if params.disagg_request_id is None or params.disagg_request_id == 0:
                raise _herr(
                    "GENERATION_FIRST template requires a non-zero disagg_request_id.",
                    "disagg.request_id",
                )
            stamped_id = _uint(
                params.disagg_request_id, _U64_MAX, "disagg.request_id", "disagg_request_id"
            )
            signed = build_generation_first_handoff(ticket, stamped_id, max_handoff_bytes=limit)
            raw = signed.SerializeToString()
            kv = disagg_pb2.KvHandoff()
            kv.ParseFromString(signed.handoff_bytes)
        elif kv.HasField("rendezvous_ticket"):
            _validate_gen_first_kv_and_mirrors(kv, params)

    envelope_request_id = int(kv.disagg_request_id)
    expected_ctx_request_id = (
        int(kv.ctx_engine_request_id)
        if kv.HasField("ctx_engine_request_id")
        else envelope_request_id
    )
    envelope_remote_tail = int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    mirror_checks = (
        (
            params.disagg_request_id,
            envelope_request_id,
            _U64_MAX,
            "disagg.request_id",
            "disagg_request_id",
        ),
        (
            params.ctx_request_id,
            expected_ctx_request_id,
            _U64_MAX,
            "disagg.handoff",
            "ctx_request_id",
        ),
        (
            params.remote_tail_start,
            envelope_remote_tail,
            _U32_MAX,
            "disagg.handoff",
            "remote_tail_start",
        ),
    )
    for mirror_val, expected_val, max_val, field_name, label in mirror_checks:
        if mirror_val is not None and (
            expected_val is None or _uint(mirror_val, max_val, field_name, label) != expected_val
        ):
            raise _herr(f"Mirror {label} conflicts with SignedHandoff.", field_name)
    # request_digest hashes the full context prompt; omitting leading prompt tokens
    # on the wire replaces them with zeros and would break host digest verification.
    if omitted_tokens > 0 and (
        kv.HasField("remote_tail_start")
        or envelope_style == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
        or bool(kv.request_digest)
        or int(kv.digest_version) != 0
    ):
        raise EngineValidationError(
            "prompt_tail_omitted_tokens is incompatible with remote_tail_start, "
            "GENERATION_FIRST, or request_digest handoffs.",
            code=common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            field="disagg.prompt_tail_omitted_tokens",
        )
    prefill = encode_prefill_usage(params.ctx_usage)
    req.phase = common_pb2.PHASE_GENERATION_ONLY
    req.ClearField("disagg")
    req.disagg.request_id = envelope_request_id
    req.disagg.schedule_style = envelope_style
    req.disagg.handoff.CopyFrom(signed)
    if prefill is not None:
        req.disagg.prefill_usage.CopyFrom(prefill)
    if omitted_tokens:
        req.disagg.prompt_tail_omitted_tokens = omitted_tokens
    if disagg_extra is not None:
        req.disagg.extra.CopyFrom(disagg_extra)
    return GenerationRequestHandoff(
        envelope_request_id, PROTO_SCHEDULE_STYLE_TO_NATIVE[envelope_style], raw, kv
    )
