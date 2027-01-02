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
from tensorrt_llm.disaggregated_params import (
    SIGNED_HANDOFF_OPAQUE_MAGIC,
    DisaggregatedParams,
    DisaggScheduleStyle,
)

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
    "build_generation_first_handoff",
    "build_generation_first_server_info_params",
    "decode_context_response",
    "decode_prefill_usage",
    "encode_prefill_usage",
    "schedule_style_from_proto",
    "schedule_style_to_proto",
    "unwrap_signed_handoff_from_opaque_state",
    "wrap_signed_handoff_as_opaque_state",
]

_BytesLike: TypeAlias = bytes | bytearray | memoryview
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


def _decode_first_lps(
    entries: Sequence[disagg_pb2.FirstTokenLogprob],
) -> list[float | dict[int, object]]:
    decoded: list[float | dict[int, object]] = []
    for entry in entries:
        token_id = int(entry.token_id)
        rank = int(entry.rank)
        if not entry.topk and rank == 0:
            logprob_value = float(entry.logprob)
            decoded.append({} if token_id == -1 and math.isnan(logprob_value) else logprob_value)
            continue
        sampled_logprob = next(
            (float(cand.logprob) for cand in entry.topk if int(cand.token_id) == token_id),
            float(entry.logprob),
        )
        token_map: dict[int, object] = {
            token_id: make_logprob(logprob=sampled_logprob, rank=rank or None)
        }
        for position, cand in enumerate(entry.topk, 1):
            cand_id = int(cand.token_id)
            if cand_id != token_id:
                token_map[cand_id] = make_logprob(logprob=float(cand.logprob), rank=position)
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
        if kv.HasField("prompt_embeds"):
            raise fail("KvHandoff.prompt_embeds is unsupported on this engine gRPC client.")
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
    params, is_tail = _kv_handoff_to_disaggregated_params(
        kv,
        wrapped_opaque_state=wrapped,
        ctx_usage=ctx_usage,
        prefer_torch=prefer_torch,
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
    return GenerationRequestHandoff(
        envelope_request_id, PROTO_SCHEDULE_STYLE_TO_NATIVE[envelope_style], raw, kv
    )
