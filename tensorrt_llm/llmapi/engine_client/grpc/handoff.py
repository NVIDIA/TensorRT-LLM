# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone gRPC disaggregated handoff codec.

``KvHandoff.request_digest`` is optional and engine-owned; this codec forwards
the raw ``SignedHandoff`` envelope verbatim without computing or verifying digests.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias

from google.protobuf.message import DecodeError

from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.contracts.engine.v1.bindings import (
    common_pb2,
    disagg_pb2,
    output_pb2,
    request_pb2,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

from .errors import EngineProtocolError, EngineValidationError, make_logprob

__all__ = [
    "ContextResponseHandoff",
    "ContextTerminalCase",
    "GenerationRequestHandoff",
    "NATIVE_SCHEDULE_STYLE_TO_PROTO",
    "PROTO_SCHEDULE_STYLE_TO_NATIVE",
    "SIGNED_HANDOFF_OPAQUE_MAGIC",
    "apply_context_request_disagg",
    "apply_generation_request_disagg",
    "decode_context_response",
    "decode_prefill_usage",
    "encode_prefill_usage",
    "schedule_style_from_proto",
    "schedule_style_to_proto",
    "unwrap_signed_handoff_from_opaque_state",
    "wrap_signed_handoff_as_opaque_state",
]

_BytesLike: TypeAlias = bytes | bytearray | memoryview
SIGNED_HANDOFF_OPAQUE_MAGIC = b"\x00TRTLLM_SH1\x00"
_REQ_TYPE_TO_PHASE: dict[str, int] = {
    "context_and_generation": int(common_pb2.PHASE_AGGREGATED),
    "context_only": int(common_pb2.PHASE_CONTEXT_ONLY),
    "generation_only": int(common_pb2.PHASE_GENERATION_ONLY),
}
NATIVE_SCHEDULE_STYLE_TO_PROTO: dict[int, int] = {
    int(DisaggScheduleStyle.CONTEXT_FIRST): int(common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST),
    int(DisaggScheduleStyle.GENERATION_FIRST): int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST),
}
PROTO_SCHEDULE_STYLE_TO_NATIVE: dict[int, DisaggScheduleStyle] = {
    v: DisaggScheduleStyle(k) for k, v in NATIVE_SCHEDULE_STYLE_TO_PROTO.items()
}
_STYLE_NAMES = {s.name.lower(): p for p, s in PROTO_SCHEDULE_STYLE_TO_NATIVE.items()}
_UNSUPPORTED_FIELDS: tuple[str, ...] = (
    "multimodal_embedding_handles",
    "multimodal_hashes",
    "mrope_position_ids_handle",
    "mrope_position_deltas_handle",
    "multimodal_input_layout",
    "prompt_embeds",
)
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF
_BYTES_T = (bytes, bytearray, memoryview)


class ContextTerminalCase(enum.Enum):
    """Classification of context-only terminal responses."""

    CONTEXT_DONE = "context_done"
    EARLY_STOP_SKIP_GEN = "early_stop_skip_gen"
    REMOTE_TAIL_NEEDS_GEN = "remote_tail_needs_gen"


@dataclasses.dataclass(frozen=True, slots=True)
class ContextResponseHandoff:
    """Decoded context-only terminal metadata and native DisaggregatedParams."""

    terminal_case: ContextTerminalCase
    needs_generation: bool
    finish_reason: Literal["length", "stop"]
    output_token_ids: list[int]
    completion_tokens: int
    disaggregated_params: DisaggregatedParams = dataclasses.field(repr=False)
    raw_signed_handoff: bytes | None = dataclasses.field(default=None, repr=False)
    kv_handoff: disagg_pb2.KvHandoff | None = dataclasses.field(default=None, repr=False)


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationRequestHandoff:
    """Authoritative envelope metadata resolved when mapping a generation-only request."""

    disagg_request_id: int
    schedule_style: int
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
    fld = "disagg.schedule_style"
    if style is None:
        if allow_none:
            return int(common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
        raise EngineValidationError("schedule_style is required.", field=fld)
    val: int | None = None
    if isinstance(style, str):
        val = _STYLE_NAMES.get(style.strip().lower())
    elif isinstance(style, int) and not isinstance(style, bool):
        val = NATIVE_SCHEDULE_STYLE_TO_PROTO.get(int(style))
    if val is None:
        raise EngineValidationError(f"Unknown schedule_style: {style!r}.", field=fld)
    return val


def schedule_style_from_proto(
    proto_style: int, *, allow_unspecified: bool = False
) -> DisaggScheduleStyle | None:
    """Map proto ``ScheduleStyle`` (1/2) to native ``DisaggScheduleStyle`` (0/1)."""
    fld = "disagg.schedule_style"
    if isinstance(proto_style, bool) or not isinstance(proto_style, int):
        raise EngineValidationError("Proto ScheduleStyle must be int.", field=fld)
    if proto_style == int(common_pb2.SCHEDULE_STYLE_UNSPECIFIED) and allow_unspecified:
        return None
    if (native := PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(proto_style))) is None:
        raise EngineValidationError(f"Invalid proto ScheduleStyle: {proto_style}.", field=fld)
    return native


def encode_prefill_usage(usage: object) -> common_pb2.PrefillUsage | None:
    """Encode native ``ctx_usage`` dict, ``UsageInfo``, or ``PrefillUsage`` to proto."""
    if usage is None:
        return None
    if isinstance(usage, common_pb2.PrefillUsage):
        u = usage
        return common_pb2.PrefillUsage(prompt_tokens=u.prompt_tokens, cached_tokens=u.cached_tokens)
    k = "cached_tokens"
    if isinstance(usage, Mapping):
        det = usage.get("prompt_tokens_details")
        rp, rc0 = usage.get("prompt_tokens", 0), usage.get(k, 0)
    else:
        det = getattr(usage, "prompt_tokens_details", None)
        rp, rc0 = getattr(usage, "prompt_tokens", 0), getattr(usage, k, 0)
    dc = det.get(k) if isinstance(det, Mapping) else getattr(det, k, None)
    rc, fld = (rc0 if dc is None else dc), "disagg.prefill_usage"
    return common_pb2.PrefillUsage(
        prompt_tokens=_uint(0 if rp is None else rp, _U32_MAX, fld, "prompt_tokens"),
        cached_tokens=_uint(0 if rc is None else rc, _U32_MAX, fld, k),
    )


def decode_prefill_usage(msg: common_pb2.PrefillUsage) -> dict[str, object]:
    """Decode ``PrefillUsage`` into the native ``ctx_usage`` dictionary."""
    pt = int(msg.prompt_tokens)
    return {
        "prompt_tokens": pt,
        "completion_tokens": 0,
        "total_tokens": pt,
        "prompt_tokens_details": {"cached_tokens": int(msg.cached_tokens)},
    }


def _decode_first_lps(
    entries: Sequence[disagg_pb2.FirstTokenLogprob],
) -> list[float | dict[int, object]]:
    out: list[float | dict[int, object]] = []
    for e in entries:
        tid, rk = int(e.token_id), int(e.rank)
        if not e.topk and rk == 0:
            v = float(e.logprob)
            out.append({} if tid == -1 and math.isnan(v) else v)
            continue
        slp = next((float(c.logprob) for c in e.topk if int(c.token_id) == tid), float(e.logprob))
        rmap: dict[int, object] = {tid: make_logprob(logprob=slp, rank=rk or None)}
        for pos, c in enumerate(e.topk, 1):
            if (cid := int(c.token_id)) != tid:
                rmap[cid] = make_logprob(logprob=float(c.logprob), rank=pos)
        out.append(rmap)
    return out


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
        if not signed.handoff_bytes or (signed.key_id and not signed.mac):
            raise fail("SignedHandoff requires handoff_bytes and valid mac/key_id pairing.")
        if signed.mac and len(signed.mac) != 32:
            raise fail("SignedHandoff.mac must be 32 bytes when present.")
        kv.ParseFromString(signed.handoff_bytes)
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
    for name in _UNSUPPORTED_FIELDS:
        val = getattr(params, name, None)
        if val is not None and (not isinstance(val, (list, tuple, dict)) or len(val) > 0):
            raise EngineValidationError(f"{name} unsupported.", code=code, field="disagg")
    if req.HasField("sampling") and int(req.sampling.num_sequences) > 1:
        raise EngineValidationError("num_sequences > 1.", code=code, field="sampling.num_sequences")


def apply_context_request_disagg(
    req: request_pb2.Request,
    params: DisaggregatedParams,
    *,
    default_schedule_style: DisaggScheduleStyle | None = DisaggScheduleStyle.CONTEXT_FIRST,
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
    req.phase = common_pb2.PHASE_CONTEXT_ONLY
    req.ClearField("disagg")
    req.disagg.schedule_style = proto_style
    if request_id is not None:
        req.disagg.request_id = request_id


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
) -> tuple[DisaggregatedParams, bool]:
    style = PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(kv.schedule_style))
    if style is None:
        raise EngineProtocolError(f"Invalid KvHandoff schedule_style: {kv.schedule_style}.")
    did = int(kv.disagg_request_id)
    cid = int(kv.ctx_engine_request_id) if kv.HasField("ctx_engine_request_id") else did
    tail = int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    is_tail = tail is not None
    mm = kv.multimodal if kv.HasField("multimodal") else None
    first_gen_tokens: list[int] = []
    draft_tokens: list[int] | None = []
    first_gen_log_probs: list[float | dict[int, object]] | None = None
    first_gen_logits: list[object] | None = None
    try:
        if not is_tail:
            first_gen_tokens = [int(t) for t in kv.first_gen_tokens]
            draft_tokens = [int(t) for t in kv.draft_tokens] or None
            if kv.first_gen_logprobs:
                first_gen_log_probs = _decode_first_lps(kv.first_gen_logprobs)
            if kv.first_gen_logits:
                first_gen_logits = [
                    wire_codec.inline_tensor_to_tensor(t, prefer_torch=prefer_torch)
                    for t in kv.first_gen_logits
                ]
        params = DisaggregatedParams(
            request_type="context_only",
            first_gen_tokens=first_gen_tokens,
            first_gen_log_probs=first_gen_log_probs,
            first_gen_logits=first_gen_logits,
            ctx_request_id=cid,
            opaque_state=wrapped_opaque_state,
            draft_tokens=draft_tokens,
            disagg_request_id=did,
            ctx_dp_rank=int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None,
            ctx_info_endpoint=kv.ctx_endpoint or None,
            schedule_style=style,
            ctx_usage=ctx_usage,
            remote_tail_start=tail,
            multimodal_positions=list(mm.positions) if (mm and mm.positions) else None,
            multimodal_lengths=list(mm.lengths) if (mm and mm.lengths) else None,
        )
    except (ValueError, TypeError) as exc:
        raise EngineProtocolError(f"Malformed KvHandoff payload: {exc}") from exc
    return params, is_tail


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
) -> ContextResponseHandoff:
    """Decode a context-only terminal row across all three context terminal cases."""
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    fin = int(finish)
    extra = _parse_row_extra(row_extra)
    if extra is not None and extra.HasField("final_info"):
        final_info = extra.final_info
        if prefill_usage is None and final_info.HasField("prefill_usage"):
            prefill_usage = final_info.prefill_usage
        if usage is None and final_info.HasField("usage"):
            usage = final_info.usage
    ctx_usage = decode_prefill_usage(prefill_usage) if prefill_usage is not None else None
    if fin in (common_pb2.FINISH_REASON_END_ID, common_pb2.FINISH_REASON_STOP_SEQUENCE):
        if raw_signed_handoff is not None or (extra is not None and extra.HasField("handoff")):
            raise EngineProtocolError("Early-stop context row must not carry a SignedHandoff.")
        emitted = [int(t) for t in row_tokens]
        if not emitted:
            raise EngineProtocolError("Early-stop context row must carry the sampled token.")
        comp = int(usage.completion_tokens) if (usage and usage.completion_tokens) else len(emitted)
        params = DisaggregatedParams(request_type="context_only", ctx_usage=ctx_usage)
        return ContextResponseHandoff(
            terminal_case=ContextTerminalCase.EARLY_STOP_SKIP_GEN,
            needs_generation=False,
            finish_reason="stop",
            output_token_ids=emitted,
            completion_tokens=comp,
            disaggregated_params=params,
        )
    if fin != common_pb2.FINISH_REASON_CONTEXT_DONE:
        raise EngineProtocolError(f"Unsupported context-only finish reason: {fin}")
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
    params, is_tail = _kv_handoff_to_disaggregated_params(
        kv,
        wrapped_opaque_state=wrapped,
        ctx_usage=ctx_usage,
        prefer_torch=prefer_torch,
    )
    is_gen_first = int(kv.schedule_style) == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
    terminal_case = (
        ContextTerminalCase.REMOTE_TAIL_NEEDS_GEN if is_tail else ContextTerminalCase.CONTEXT_DONE
    )
    return ContextResponseHandoff(
        terminal_case=terminal_case,
        needs_generation=not is_gen_first,
        finish_reason="length",
        output_token_ids=[],
        completion_tokens=0,
        disaggregated_params=params,
        raw_signed_handoff=raw_bytes,
        kv_handoff=kv,
    )


def apply_generation_request_disagg(
    req: request_pb2.Request,
    params: DisaggregatedParams,
    *,
    prompt_tail_omitted_tokens: int = 0,
    max_handoff_bytes: int | None = None,
) -> GenerationRequestHandoff:
    """Populate ``PHASE_GENERATION_ONLY`` using raw ``SignedHandoff`` as authoritative envelope."""
    _validate_phase_and_fields(req, params, int(common_pb2.PHASE_GENERATION_ONLY))
    limit = _validate_max_handoff_bytes(max_handoff_bytes)
    omitted = _uint(prompt_tail_omitted_tokens, _U32_MAX, "disagg.prompt_tail_omitted_tokens", "n")
    raw = unwrap_signed_handoff_from_opaque_state(params.opaque_state, max_handoff_bytes=limit)
    signed, kv = _parse_handoff_readonly(
        raw, proto_err=False, max_handoff_bytes=limit, require_unsigned_gen_first=True
    )
    env_id = int(kv.disagg_request_id)
    exp_ctx = int(kv.ctx_engine_request_id) if kv.HasField("ctx_engine_request_id") else env_id
    env_tail = int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    for mirror, exp, max_v, fld, lbl in (
        (params.disagg_request_id, env_id, _U64_MAX, "disagg.request_id", "disagg_request_id"),
        (params.ctx_request_id, exp_ctx, _U64_MAX, "disagg.handoff", "ctx_request_id"),
        (params.remote_tail_start, env_tail, _U32_MAX, "disagg.handoff", "remote_tail_start"),
    ):
        if mirror is not None and (exp is None or _uint(mirror, max_v, fld, lbl) != exp):
            raise _herr(f"Mirror {lbl} conflicts with SignedHandoff.", fld)
    env_s, outer = int(kv.schedule_style), params.schedule_style
    if env_s not in PROTO_SCHEDULE_STYLE_TO_NATIVE:
        raise _herr(f"Invalid KvHandoff schedule_style: {env_s}.", "disagg.schedule_style")
    if outer is not None and schedule_style_to_proto(outer) != env_s:
        raise _herr("Mirror schedule_style conflicts with SignedHandoff.", "disagg.schedule_style")
    if omitted > 0 and (
        kv.HasField("remote_tail_start")
        or env_s == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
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
    req.disagg.request_id, req.disagg.schedule_style = env_id, env_s
    req.disagg.handoff.CopyFrom(signed)
    if prefill is not None:
        req.disagg.prefill_usage.CopyFrom(prefill)
    if omitted:
        req.disagg.prompt_tail_omitted_tokens = omitted
    return GenerationRequestHandoff(env_id, env_s, raw, kv)
