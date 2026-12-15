# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone gRPC disaggregated handoff codec and request-digest helpers."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import hmac
import math
from collections.abc import Mapping, Sequence
from struct import pack as _pack
from typing import Literal, TypeAlias

from google.protobuf.message import DecodeError, Message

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
    "REQUEST_DIGEST_ALLOWLIST_FIELD_NOS",
    "REQUEST_DIGEST_DOMAIN",
    "REQUEST_DIGEST_VERSION",
    "SIGNED_HANDOFF_OPAQUE_MAGIC",
    "apply_context_request_disagg",
    "apply_generation_request_disagg",
    "compute_request_digest",
    "decode_context_response",
    "decode_prefill_usage",
    "encode_prefill_usage",
    "encode_request_digest_tlv",
    "schedule_style_from_proto",
    "schedule_style_to_proto",
    "unwrap_signed_handoff_from_opaque_state",
    "verify_request_digest",
    "wrap_signed_handoff_as_opaque_state",
]

_BytesLike: TypeAlias = bytes | bytearray | memoryview
SIGNED_HANDOFF_OPAQUE_MAGIC = b"\x00TRTLLM_SH1\x00"
REQUEST_DIGEST_DOMAIN = b"trtllm.engine.v1.RequestDigest\x00"
REQUEST_DIGEST_VERSION = 1
# Canonical v1.2 KvHandoff.request_digest allowlist field numbers (ascending).
_ALLOW_FIELDS = (
    "3 4 200 210 220 230 240 250 260 270 271 272 280 290 300 301 302 310 320 330 "
    "331 332 340 350 400 410 420 430 440 450 460 470 480 501 503 505 530 540 550 660"
)
REQUEST_DIGEST_ALLOWLIST_FIELD_NOS: tuple[int, ...] = tuple(map(int, _ALLOW_FIELDS.split()))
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
_UNSUPPORTED_FIELDS: tuple[str, ...] = tuple(
    "multimodal_embedding_handles multimodal_hashes mrope_position_ids_handle "
    "mrope_position_deltas_handle multimodal_input_layout prompt_embeds".split()
)
_U32_MAX, _U64_MAX, _BYTES_T = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, (bytes, bytearray, memoryview)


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
    disaggregated_params: DisaggregatedParams
    raw_signed_handoff: bytes | None = None
    kv_handoff: disagg_pb2.KvHandoff | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationRequestHandoff:
    """Authoritative envelope metadata resolved when mapping a generation-only request."""

    disagg_request_id: int
    schedule_style: int
    raw_signed_handoff: bytes
    kv_handoff: disagg_pb2.KvHandoff


def _herr(msg: str, field: str = "disagg.handoff") -> EngineValidationError:
    return EngineValidationError(msg, code=common_pb2.ERROR_CODE_HANDOFF_INVALID, field=field)


def _uint(value: object, max_v: int, field: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= max_v):
        raise EngineValidationError(f"{label} out of [0, {max_v}]: {value!r}.", field=field)
    return int(value)


def wrap_signed_handoff_as_opaque_state(raw_signed_handoff: _BytesLike) -> bytes:
    """Prepend ``SIGNED_HANDOFF_OPAQUE_MAGIC`` to raw ``SignedHandoff`` bytes verbatim."""
    if not isinstance(raw_signed_handoff, _BYTES_T):
        raise _herr("SignedHandoff payload must be bytes.")
    raw = bytes(raw_signed_handoff)
    if not raw or raw.startswith(SIGNED_HANDOFF_OPAQUE_MAGIC):
        raise _herr("SignedHandoff payload must be non-empty and unwrapped.")
    return SIGNED_HANDOFF_OPAQUE_MAGIC + raw


def unwrap_signed_handoff_from_opaque_state(opaque_state: _BytesLike | None) -> bytes:
    """Strip ``SIGNED_HANDOFF_OPAQUE_MAGIC`` and return raw ``SignedHandoff`` bytes verbatim."""
    if not isinstance(opaque_state, _BYTES_T):
        raise _herr("Missing gRPC SignedHandoff opaque_state.")
    raw, magic = bytes(opaque_state), SIGNED_HANDOFF_OPAQUE_MAGIC
    if not raw.startswith(magic) or len(raw) == len(magic):
        raise _herr("opaque_state lacks gRPC SignedHandoff magic prefix or payload.")
    return raw[len(magic) :]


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


def _parse_handoff_readonly(raw: bytes, *, proto_err: bool) -> disagg_pb2.KvHandoff:
    fail = EngineProtocolError if proto_err else _herr
    signed, kv = disagg_pb2.SignedHandoff(), disagg_pb2.KvHandoff()
    try:
        signed.ParseFromString(raw)
        if not signed.handoff_bytes or (signed.key_id and not signed.mac):
            raise fail("SignedHandoff requires handoff_bytes and valid mac/key_id pairing.")
        kv.ParseFromString(signed.handoff_bytes)
    except DecodeError as exc:
        raise fail("Malformed SignedHandoff/KvHandoff protobuf payload.") from exc
    return kv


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
    req.phase = common_pb2.PHASE_CONTEXT_ONLY
    req.ClearField("disagg")
    req.disagg.schedule_style = proto_style
    if params.disagg_request_id is not None:
        req.disagg.request_id = _uint(params.disagg_request_id, _U64_MAX, "disagg.request_id", "id")
    elif proto_style == int(common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
        raise EngineValidationError("request_id required.", field="disagg.request_id")


def decode_context_response(
    finish: int,
    *,
    raw_signed_handoff: bytes | None = None,
    row_extra: _BytesLike | output_pb2.RowExtra | None = None,
    row_tokens: Sequence[int] = (),
    prefill_usage: common_pb2.PrefillUsage | None = None,
    usage: output_pb2.Usage | None = None,
    prefer_torch: bool = True,
) -> ContextResponseHandoff:
    """Decode a context-only terminal row across all three context terminal cases."""
    fin, extra = int(finish), row_extra if isinstance(row_extra, output_pb2.RowExtra) else None
    if isinstance(row_extra, _BYTES_T):
        extra = output_pb2.RowExtra()
        try:
            extra.ParseFromString(bytes(row_extra))
        except DecodeError as exc:
            raise EngineProtocolError("Malformed RowExtra protobuf payload.") from exc
    elif row_extra is not None and extra is None:
        raise EngineProtocolError(f"Unsupported row_extra type: {type(row_extra).__name__}")
    if extra is not None and extra.HasField("final_info"):
        fi = extra.final_info
        if prefill_usage is None and fi.HasField("prefill_usage"):
            prefill_usage = fi.prefill_usage
        usage = usage or (fi.usage if fi.HasField("usage") else None)
    ctx_usage = decode_prefill_usage(prefill_usage) if prefill_usage is not None else None
    if fin in (common_pb2.FINISH_REASON_END_ID, common_pb2.FINISH_REASON_STOP_SEQUENCE):
        if raw_signed_handoff is not None or (extra is not None and extra.HasField("handoff")):
            raise EngineProtocolError("Early-stop context row must not carry a SignedHandoff.")
        if not (emitted := [int(t) for t in row_tokens]):
            raise EngineProtocolError("Early-stop context row must carry the sampled token.")
        comp = int(usage.completion_tokens) if (usage and usage.completion_tokens) else len(emitted)
        dp = DisaggregatedParams(request_type="context_only", ctx_usage=ctx_usage)
        return ContextResponseHandoff(
            ContextTerminalCase.EARLY_STOP_SKIP_GEN, False, "stop", emitted, comp, dp
        )
    if fin != common_pb2.FINISH_REASON_CONTEXT_DONE:
        raise EngineProtocolError(f"Unsupported context-only finish reason: {fin}")
    if row_tokens or (usage is not None and int(usage.completion_tokens) != 0):
        raise EngineProtocolError("CONTEXT_DONE requires empty tokens and completion_tokens=0.")
    if raw_signed_handoff is None:
        if extra is None or not extra.HasField("handoff"):
            raise EngineProtocolError("CONTEXT_DONE row requires SignedHandoff payload.")
        raw_signed_handoff = extra.handoff.SerializeToString()
    wrapped = wrap_signed_handoff_as_opaque_state(raw_signed_handoff)
    kv = _parse_handoff_readonly(raw_signed_handoff, proto_err=True)
    if (style := PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(kv.schedule_style))) is None:
        raise EngineProtocolError(f"Invalid KvHandoff schedule_style: {kv.schedule_style}.")
    did = int(kv.disagg_request_id)
    cid = int(kv.ctx_engine_request_id) if kv.HasField("ctx_engine_request_id") else did
    tail = int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    mm, is_tail = (kv.multimodal if kv.HasField("multimodal") else None), (tail is not None)
    lps = None if is_tail or not kv.first_gen_logprobs else _decode_first_lps(kv.first_gen_logprobs)
    to_t, fg_l = wire_codec.inline_tensor_to_tensor, () if is_tail else kv.first_gen_logits
    logits = [to_t(t, prefer_torch=prefer_torch) for t in fg_l] or None
    dp = DisaggregatedParams(
        request_type="context_only",
        first_gen_tokens=[] if is_tail else [int(t) for t in kv.first_gen_tokens],
        first_gen_log_probs=lps,
        first_gen_logits=logits,
        ctx_request_id=cid,
        opaque_state=wrapped,
        draft_tokens=[] if is_tail else ([int(t) for t in kv.draft_tokens] or None),
        disagg_request_id=did,
        ctx_dp_rank=int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None,
        ctx_info_endpoint=kv.ctx_endpoint or None,
        schedule_style=style,
        ctx_usage=ctx_usage,
        remote_tail_start=tail,
        multimodal_positions=list(mm.positions) if (mm and mm.positions) else None,
        multimodal_lengths=list(mm.lengths) if (mm and mm.lengths) else None,
    )
    tc = ContextTerminalCase.REMOTE_TAIL_NEEDS_GEN if is_tail else ContextTerminalCase.CONTEXT_DONE
    return ContextResponseHandoff(tc, True, "length", [], 0, dp, raw_signed_handoff, kv)


def apply_generation_request_disagg(
    req: request_pb2.Request, params: DisaggregatedParams, *, prompt_tail_omitted_tokens: int = 0
) -> GenerationRequestHandoff:
    """Populate ``PHASE_GENERATION_ONLY`` using raw ``SignedHandoff`` as authoritative envelope."""
    _validate_phase_and_fields(req, params, int(common_pb2.PHASE_GENERATION_ONLY))
    omitted = _uint(prompt_tail_omitted_tokens, _U32_MAX, "disagg.prompt_tail_omitted_tokens", "n")
    raw = unwrap_signed_handoff_from_opaque_state(params.opaque_state)
    kv = _parse_handoff_readonly(raw, proto_err=False)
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
    env_s, unspec = int(kv.schedule_style), int(common_pb2.SCHEDULE_STYLE_UNSPECIFIED)
    if env_s != unspec:
        schedule_style_from_proto(env_s)
    ps = env_s if params.schedule_style is None else schedule_style_to_proto(params.schedule_style)
    if ps == unspec or (env_s != unspec and ps != env_s):
        raise _herr("schedule_style conflict or unspecified.", "disagg.schedule_style")
    req.phase = common_pb2.PHASE_GENERATION_ONLY
    req.ClearField("disagg")
    req.disagg.request_id, req.disagg.schedule_style = env_id, ps
    req.disagg.handoff.ParseFromString(raw)
    if (prefill := encode_prefill_usage(params.ctx_usage)) is not None:
        req.disagg.prefill_usage.CopyFrom(prefill)
    if omitted:
        req.disagg.prompt_tail_omitted_tokens = omitted
    return GenerationRequestHandoff(env_id, ps, raw, kv)


_S_SPEC = (
    "240:temperature:f 250:top_k:<I 260:top_p:f 270:top_p_decay:f 271:top_p_min:f "
    "272:top_p_reset_ids:<i 280:min_p:f 290:seed:<Q 300:repetition_penalty:f "
    "301:presence_penalty:f 302:frequency_penalty:f 310:prompt_ignore_length:<I "
    "320:no_repeat_ngram_size:<I 330:length_penalty:f 331:early_stopping:<i "
    "332:beam_search_diversity_rate:f"
)
_ST_SPEC = "400:max_tokens:<I 410:min_tokens:<I 420:end_id:<i 430:pad_id:<i"
_GUIDED_ORDER = ("json_schema", "json_object", "regex", "ebnf_grammar", "structural_tag", "choice")


def _pf32(v: float) -> bytes:
    return _pack("<I", 0x7FC00000) if math.isnan(v) else _pack("<f", 0.0 if not v else v)


def _pstr(t: str) -> bytes:
    return _pack("<I", len(b := t.encode("utf-8"))) + b


def _pi32(vs: Sequence[int]) -> bytes:
    return _pack(f"<I{len(vs)}i", len(vs), *(int(v) for v in vs))


def encode_request_digest_tlv(
    req: request_pb2.Request,
    *,
    expanded_prompt_tokens: Sequence[int] | None = None,
    digest_version: int = REQUEST_DIGEST_VERSION,
) -> bytes:
    """Encode a v1.2 ``Request`` into canonical ``request_digest`` TLV bytes."""
    if digest_version != REQUEST_DIGEST_VERSION:
        raise _herr(f"Unsupported request_digest version: {digest_version}")
    out = bytearray(REQUEST_DIGEST_DOMAIN) + _pack("<H", digest_version)

    def emit(fno: int, payload: bytes | None) -> None:
        out.extend(_pack("<HB", fno, 0 if payload is None else 1))
        if payload is not None:
            out.extend(payload)

    def emit_scalars(msg: Message | None, spec: str) -> None:
        for fno_s, attr, fmt in (item.split(":") for item in spec.split()):
            v = getattr(msg, attr) if (msg is not None and msg.HasField(attr)) else None
            p = None if v is None else (_pf32(float(v)) if fmt == "f" else _pack(fmt, int(v)))
            emit(int(fno_s), p)

    def emit_list(fno: int, parts: Sequence[bytes]) -> None:
        emit(fno, _pack("<I", len(parts)) + b"".join(parts) if parts else None)

    prompt = expanded_prompt_tokens if expanded_prompt_tokens is not None else req.prompt_tokens
    emit(3, _pi32(prompt))
    emit(4, _pi32(req.encoder_input_tokens) if req.encoder_input_tokens else None)
    s = req.sampling if req.HasField("sampling") else None
    emit(200, _pack("<I", int(s.num_sequences) if (s and s.num_sequences) else 1))
    emit(210, _pack("<I", int(s.beam_width) if (s and s.beam_width) else 1))
    emit_scalars(s, "220:num_return_beams:<I")
    bwa = list(s.beam_width_array) if s else []
    emit(230, _pack(f"<I{len(bwa)}I", len(bwa), *(int(w) for w in bwa)) if bwa else None)
    emit_scalars(s, _S_SPEC)
    lb = sorted((int(e.token_id), float(e.bias)) for e in s.logit_bias) if s else []
    emit_list(340, [_pack("<i", t) + _pf32(b) for t, b in lb])
    lpm = int(s.logprobs_mode) if s else 0
    emit(350, _pack("<I", lpm) if lpm != int(request_pb2.LOGPROBS_MODE_UNSPECIFIED) else None)
    st = req.stop if req.HasField("stop") else None
    emit_scalars(st, _ST_SPEC)
    emit(440, b"\x01" if (st and st.ignore_eos) else b"\x00")
    emit_list(450, [_pi32(x.tokens) for x in (st.sequences if st else ())])
    emit_list(460, [_pi32(x.tokens) for x in (st.bad_sequences if st else ())])
    op = req.output if req.HasField("output") else None
    tens = op.tensors if (op and op.HasField("tensors")) else None
    emit_scalars(op, "470:logprobs:<I")
    emit(480, b"\x01" if (not (op and op.HasField("logprob_rank")) or op.logprob_rank) else b"\x00")
    emit(501, b"\x01" if (tens and tens.generation_logits) else b"\x00")
    emit(503, b"\x01" if (tens and tens.routed_experts) else b"\x00")
    emit_list(505, [_pstr(x) for x in (tens.additional_generation if tens else ())])
    emit_list(530, [_pstr(x) for x in req.logits_processors])
    gp: bytes | None = None
    if req.HasField("guided") and (kind := req.guided.WhichOneof("kind")) is not None:
        code = _GUIDED_ORDER.index(kind) + 1
        if kind == "json_object":
            if not req.guided.json_object:
                raise EngineValidationError("json_object must be true.", field="guided.json_object")
            gp = _pack("<IB", code, 1)
        elif kind == "choice":
            cs = list(req.guided.choice.choices)
            gp = _pack("<II", code, len(cs)) + b"".join(_pstr(c) for c in cs)
        else:
            gp = _pack("<I", code) + _pstr(str(getattr(req.guided, kind)))
    emit(540, gp)
    lp: bytes | None = None
    if req.HasField("lora"):
        hp = req.lora.HasField("path")
        lp = _pack("<QB", int(req.lora.adapter_id), int(hp)) + (_pstr(req.lora.path) if hp else b"")
    emit(550, lp)
    salt = req.kv.cache_salt if (req.HasField("kv") and req.kv.HasField("cache_salt")) else None
    emit(660, _pstr(salt) if salt is not None else None)
    return bytes(out)


def compute_request_digest(
    req: request_pb2.Request,
    *,
    expanded_prompt_tokens: Sequence[int] | None = None,
    digest_version: int = REQUEST_DIGEST_VERSION,
) -> bytes:
    """Compute the 32-byte SHA-256 ``request_digest`` for a v1.2 ``Request``."""
    tlv = encode_request_digest_tlv(
        req, expanded_prompt_tokens=expanded_prompt_tokens, digest_version=digest_version
    )
    return hashlib.sha256(tlv).digest()


def verify_request_digest(
    req: request_pb2.Request,
    expected_digest: _BytesLike,
    *,
    digest_version: int = REQUEST_DIGEST_VERSION,
    expanded_prompt_tokens: Sequence[int] | None = None,
) -> None:
    """Verify ``req`` against ``expected_digest`` in constant time."""
    if not isinstance(expected_digest, _BYTES_T) or len(expected_digest) != 32:
        raise _herr("Expected request_digest must be 32 bytes.")
    got = compute_request_digest(
        req, expanded_prompt_tokens=expanded_prompt_tokens, digest_version=digest_version
    )
    if not hmac.compare_digest(got, bytes(expected_digest)):
        raise _herr("Request digest mismatch between context and generation legs.")
