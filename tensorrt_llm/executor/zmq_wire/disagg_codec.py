# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated-serving fields of trtllm.engine.v1 on the executor's ZeroMQ wire.

Requests:
  - ``DisaggregatedParams.request_type`` maps to ``Request.phase`` (AGGREGATED / CONTEXT_ONLY /
    GENERATION_ONLY).
  - ``disagg_request_id``, ``schedule_style`` and ``ctx_usage`` map to ``Request.disagg``
    (``request_id``, ``schedule_style``, ``prefill_usage``); ``orig_elapsed_s`` maps to
    ``Request.queue_age_us``.
  - A GENERATION_ONLY request carries the context phase's state as an unsigned ``SignedHandoff``
    (integrity scheme NONE: empty ``mac`` and ``key_id``) around a ``KvHandoff``.

Results:
  - A final result with ``context_phase_params`` that is not otherwise finished becomes a
    ``FINISH_REASON_CONTEXT_DONE`` row with no tokens; ``RowExtra.handoff`` carries the first
    generated tokens, their logprobs and logits, draft tokens, the remote-tail start, and mRoPE
    tensors.
  - ``ctx_usage`` maps to ``PromptInfo.prefill_usage`` on a non-final first row and to
    ``FinalInfo.prefill_usage`` on a final row.

Encoder disaggregation carries external tensor descriptors in Request.mm and
RowExtra. These descriptors are forwarded without opening the source tensors.
"""

from __future__ import annotations

import dataclasses
import json
import math
import struct
from typing import Callable, Mapping, Optional, Sequence, cast

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

from .codec import ZmqLogprob, _split_logprob_entry, decode_inline_tensor, encode_inline_tensor
from .tensor_handles import (
    decode_external_tensor_handle,
    encode_external_tensor_handle,
    is_local_tensor_handle,
)
from .transport import StrictProtoWireError

# ============================================================================
# Enum mappings
# ============================================================================

REQUEST_TYPE_TO_PHASE: dict[str, int] = {
    "context_and_generation": pb.common_pb2.PHASE_AGGREGATED,
    "context_only": pb.common_pb2.PHASE_CONTEXT_ONLY,
    "generation_only": pb.common_pb2.PHASE_GENERATION_ONLY,
}
PHASE_TO_REQUEST_TYPE: dict[int, str] = {v: k for k, v in REQUEST_TYPE_TO_PHASE.items()}

# tensorrt_llm.disaggregated_params.DisaggScheduleStyle values (CONTEXT_FIRST=0,
# GENERATION_FIRST=1) and their common_pb2.ScheduleStyle counterparts (0 is UNSPECIFIED).
NATIVE_SCHEDULE_STYLE_TO_PROTO: dict[int, int] = {
    0: pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
    1: pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
}
PROTO_SCHEDULE_STYLE_TO_NATIVE: dict[int, int] = {
    v: k for k, v in NATIVE_SCHEDULE_STYLE_TO_PROTO.items()
}
_SCHEDULE_STYLE_NAME_TO_PROTO: dict[str, int] = {
    "context_first": pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
    "generation_first": pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
}

_MROPE_FIELDS = {
    "mrope_position_ids_handle": "mrope_position_ids",
    "mrope_position_deltas_handle": "mrope_position_deltas",
}
_RESULT_MROPE_FIELDS = {field: field for field in _MROPE_FIELDS}
_LAYOUT_FIELDS = (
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


class DisaggNotSupportedError(StrictProtoWireError):
    """A request carries disaggregated-serving state the contract has no field for."""


def unsupported_request_reason(req: object) -> Optional[str]:
    """Return why a GenerationRequest cannot be encoded, or None if it can."""
    dp = getattr(req, "disaggregated_params", None)
    request_type = getattr(dp, "request_type", None)
    if request_type is not None and str(request_type).lower() not in REQUEST_TYPE_TO_PHASE:
        return f"its disaggregated request_type {request_type!r} is unknown"
    return None


def _encode_handles(
    value: object,
    encode_handle: Callable[
        [object], pb.common_pb2.ExternalTensorHandle
    ] = encode_external_tensor_handle,
) -> list[pb.common_pb2.ExternalTensorHandle]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("External tensor handles must be a sequence")
    return [encode_handle(handle) for handle in value]


def unsupported_result_reason(res: object) -> Optional[str]:
    """Return a field-specific error for malformed engine result descriptors."""
    for field in ("mm_embedding_handles", *_MROPE_FIELDS):
        value = getattr(res, field, None)
        if value is None:
            continue
        try:
            descriptors = (
                _encode_handles(value)
                if field == "mm_embedding_handles"
                else [encode_external_tensor_handle(value)]
            )
            if any(is_local_tensor_handle(handle) for handle in descriptors):
                return f"its {field} contains a process-local tensor handle"
        except (TypeError, ValueError) as exc:
            return f"its {field} is invalid: {exc}"
    return None


def _copy_handles(
    src: object,
    dst: ProtoMessage,
    names: Mapping[str, str],
    encode_handle: Callable[
        [object], pb.common_pb2.ExternalTensorHandle
    ] = encode_external_tensor_handle,
) -> None:
    for native, wire in names.items():
        value = getattr(src, native, None)
        if value is not None:
            getattr(dst, wire).CopyFrom(encode_handle(value))


def _restore_handles(
    src: ProtoMessage,
    names: Mapping[str, str],
    decode_handle: Callable[
        [pb.common_pb2.ExternalTensorHandle], object
    ] = decode_external_tensor_handle,
) -> dict[str, object]:
    return {
        native: decode_handle(getattr(src, wire))
        for native, wire in names.items()
        if src.HasField(wire)
    }


def _pack_hashes(hashes: object) -> list[bytes]:
    if not isinstance(hashes, (list, tuple)):
        raise TypeError("Multimodal hashes must be a sequence")
    packed = []
    for words in hashes:
        if (
            not isinstance(words, (list, tuple))
            or len(words) != 8
            or any(type(word) is not int or not -(2**31) <= word < 2**31 for word in words)
        ):
            raise ValueError("Multimodal hash must have eight int32 words")
        packed.append(struct.pack("<8i", *words))
    return packed


def encode_request_multimodal(
    dp: object,
    mm: pb.request_pb2.MultimodalInput,
    *,
    legacy_handoff: pb.disagg_pb2.SignedHandoff | None = None,
    encode_handle: Callable[[object], pb.common_pb2.ExternalTensorHandle],
) -> None:
    """Populate encoder-disaggregation fields independent of the request's MM mode."""
    handles = getattr(dp, "multimodal_embedding_handles", None)
    if handles is not None:
        encoded = _encode_handles(handles, encode_handle)
        mm.disagg_embedding_handles.extend(encoded)
        if not encoded:
            mm.has_empty_disagg_embedding_handles = True
    hashes = getattr(dp, "multimodal_hashes", None)
    if hashes is not None:
        packed = _pack_hashes(hashes)
        mm.multimodal_hashes.extend(packed)
        if not packed:
            mm.has_empty_multimodal_hashes = True
    _copy_handles(dp, mm, _MROPE_FIELDS, encode_handle)

    layout = getattr(dp, "multimodal_input_layout", None)
    if layout is not None:
        mm.multimodal_input_layout = json.dumps(
            {
                field: value
                for field in _LAYOUT_FIELDS
                if (value := getattr(layout, field)) is not None
            },
            separators=(",", ":"),
            allow_nan=False,
        )

    handoff_mm = _unpack_unsigned(legacy_handoff).multimodal if legacy_handoff is not None else None
    for field, wire, legacy_field in (
        ("multimodal_positions", "disagg_prompt_offsets", "positions"),
        ("multimodal_lengths", "disagg_token_lengths", "lengths"),
    ):
        values = getattr(dp, field, None)
        if values is not None:
            if (
                values
                and handoff_mm is not None
                and list(values) == list(getattr(handoff_mm, legacy_field))
            ):
                continue
            getattr(mm, wire).values.extend(values)


def _decode_request_multimodal(
    mm: pb.request_pb2.MultimodalInput,
    decode_handle: Callable[[pb.common_pb2.ExternalTensorHandle], object],
) -> dict[str, object]:
    params = _restore_handles(mm, _MROPE_FIELDS, decode_handle)
    if mm.disagg_embedding_handles or mm.has_empty_disagg_embedding_handles:
        params["multimodal_embedding_handles"] = [
            decode_handle(handle) for handle in mm.disagg_embedding_handles
        ]
    if mm.multimodal_hashes or mm.has_empty_multimodal_hashes:
        if any(len(digest) != 32 for digest in mm.multimodal_hashes):
            raise ValueError("Multimodal hash must contain 32 bytes")
        params["multimodal_hashes"] = [
            list(struct.unpack("<8i", digest)) for digest in mm.multimodal_hashes
        ]
    if mm.HasField("multimodal_input_layout"):
        layout = json.loads(mm.multimodal_input_layout)
        if not isinstance(layout, dict) or layout.keys() - set(_LAYOUT_FIELDS):
            raise ValueError("Invalid multimodal_input_layout object")
        params["multimodal_input_layout"] = layout
    for field, wire in (
        ("multimodal_positions", "disagg_prompt_offsets"),
        ("multimodal_lengths", "disagg_token_lengths"),
    ):
        if mm.HasField(wire):
            params[field] = list(getattr(mm, wire).values)
    return params


def encode_result_multimodal(res: object) -> pb.output_pb2.RowExtra | None:
    """Carry encoder exports on the first result row."""
    handles = getattr(res, "mm_embedding_handles", None)
    if handles is None and all(getattr(res, field, None) is None for field in _MROPE_FIELDS):
        return None
    extra = pb.output_pb2.RowExtra()
    if handles is not None:
        extra.mm_embedding_handles.extend(_encode_handles(handles))
        extra.has_empty_mm_embedding_handles = not extra.mm_embedding_handles
    _copy_handles(res, extra, _RESULT_MROPE_FIELDS)
    return extra


def apply_result_multimodal(res: object, extra: pb.output_pb2.RowExtra) -> None:
    if extra.mm_embedding_handles or extra.has_empty_mm_embedding_handles:
        res.mm_embedding_handles = [
            decode_external_tensor_handle(handle) for handle in extra.mm_embedding_handles
        ]
    for field, value in _restore_handles(extra, _RESULT_MROPE_FIELDS).items():
        setattr(res, field, value)


def schedule_style_to_proto(style: object) -> int:
    """Map a DisaggScheduleStyle, its integer value, or its lower-case name to ScheduleStyle."""
    if style is None:
        return pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    if isinstance(style, str):
        value = _SCHEDULE_STYLE_NAME_TO_PROTO.get(style.lower())
        if value is None:
            raise ValueError(f"Unknown disaggregated schedule_style: {style!r}")
        return value
    value = NATIVE_SCHEDULE_STYLE_TO_PROTO.get(int(style))
    if value is None:
        raise ValueError(f"Unknown disaggregated schedule_style: {style!r}")
    return value


def schedule_style_from_proto(value: int) -> Optional[int]:
    """Map a ScheduleStyle to the DisaggScheduleStyle integer value (None for UNSPECIFIED)."""
    if value == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
        return None
    native = PROTO_SCHEDULE_STYLE_TO_NATIVE.get(int(value))
    if native is None:
        raise ValueError(f"Unknown serve_engine.v1 ScheduleStyle: {int(value)}")
    return native


# ============================================================================
# Prefill usage and first-token logprobs
# ============================================================================


def encode_prefill_usage(usage: object) -> Optional[ProtoMessage]:
    """Encode a ctx_usage dict / UsageInfo / PrefillUsage into common_pb2.PrefillUsage."""
    if usage is None:
        return None
    if isinstance(usage, pb.common_pb2.PrefillUsage):
        return usage
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, Mapping) else None
        if cached is None:
            cached = usage.get("cached_tokens", 0)
        return pb.common_pb2.PrefillUsage(
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0), cached_tokens=int(cached or 0)
        )
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    if cached is None:
        cached = getattr(usage, "cached_tokens", 0)
    return pb.common_pb2.PrefillUsage(
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0), cached_tokens=int(cached or 0)
    )


def decode_prefill_usage(msg: ProtoMessage) -> dict[str, object]:
    """Decode common_pb2.PrefillUsage into the ctx_usage dict the engine and frontend read."""
    prompt_tokens = int(msg.prompt_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": int(msg.cached_tokens)},
    }


def _pick_first_token_id_from_mapping(entry: Mapping[int | str, object]) -> int:
    """Choose the best token id when first_gen_tokens is absent: smallest positive rank, else max logprob."""
    ranked: list[tuple[int, float, int]] = []
    unranked: list[tuple[float, int]] = []
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        lp_val = float(getattr(lp_obj, "logprob", lp_obj))
        rk_raw = getattr(lp_obj, "rank", None)
        rk_val = int(rk_raw) if rk_raw is not None else 0
        if rk_val > 0:
            ranked.append((rk_val, -lp_val, cid_i))
        else:
            unranked.append((lp_val, cid_i))
    if ranked:
        ranked.sort()
        return ranked[0][2]
    # Fall back to highest logprob (NaN treated as -inf so finite values win).
    return max(unranked, key=lambda item: (-math.inf if math.isnan(item[0]) else item[0]))[1]


def encode_first_token_logprobs(
    entries: Sequence[object], first_gen_tokens: Sequence[int]
) -> list[ProtoMessage]:
    """Encode one first-token logprob entry per output: a dict[token_id, Logprob] or a float."""
    out: list[ProtoMessage] = []
    for idx, entry in enumerate(entries):
        has_target = idx < len(first_gen_tokens)
        sampled_id: int | None = int(first_gen_tokens[idx]) if has_target else None
        if isinstance(entry, list) and len(entry) == 1:
            entry = entry[0]
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            out.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=sampled_id if sampled_id is not None else 0,
                    logprob=float(entry),
                    rank=0,
                )
            )
            continue
        if not isinstance(entry, Mapping):
            raise TypeError(f"Unsupported first-token logprob entry: {type(entry).__name__}")
        if not entry:
            # Sentinel (token_id=-1, logprob=NaN, rank=0, no topk) distinguishes {} from a scalar float.
            out.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=-1,
                    logprob=math.nan,
                    rank=0,
                )
            )
            continue
        if sampled_id is None:
            # No first_gen_tokens available (e.g. remote_tail_start): pick smallest positive rank,
            # falling back to highest logprob, rather than colliding with sentinel 0 or insertion order.
            sampled_id = _pick_first_token_id_from_mapping(entry)
        resolved_id, chosen_lp, chosen_rank, topk_cands = _split_logprob_entry(entry, sampled_id)
        rk_int = int(chosen_rank or 0)
        if rk_int == 0 and not topk_cands:
            # 1-entry dict {tid: Logprob(lp, rank=None)}: keep the token in topk so decode
            # recognizes a dict instead of a scalar float and preserves rank=None.
            topk_cands = [(resolved_id, chosen_lp)]
        out.append(
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=resolved_id,
                logprob=chosen_lp,
                rank=rk_int,
                topk=[pb.disagg_pb2.TopLogprob(token_id=t, logprob=lp) for t, lp in topk_cands],
            )
        )
    return out


def decode_first_token_logprobs(
    entries: Sequence[ProtoMessage],
) -> list[float | dict[int, ZmqLogprob]]:
    """Inverse of ``encode_first_token_logprobs``; reconstructs 1..k ranks plus out-of-top-k target."""
    out: list[float | dict[int, ZmqLogprob]] = []
    for entry in entries:
        tok_id = int(entry.token_id)
        rk = int(entry.rank)
        if not entry.topk and rk == 0:
            if tok_id == -1 and math.isnan(float(entry.logprob)):
                out.append({})
            else:
                out.append(float(entry.logprob))
            continue
        decoded: dict[int, ZmqLogprob] = {}
        has_tok = False
        for position, cand in enumerate(entry.topk, 1):
            cid = int(cand.token_id)
            if cid == tok_id:
                has_tok = True
                cand_rank: Optional[int] = rk if rk != 0 else None
            else:
                cand_rank = position
            decoded[cid] = ZmqLogprob(logprob=float(cand.logprob), rank=cand_rank)
        if not has_tok:
            decoded[tok_id] = ZmqLogprob(logprob=float(entry.logprob), rank=rk if rk != 0 else None)
        out.append(decoded)
    return out


def _sign_unsigned(handoff: ProtoMessage) -> ProtoMessage:
    """Wrap a KvHandoff in a SignedHandoff of integrity scheme NONE."""
    return wc.sign_handoff(handoff)


def _unpack_unsigned(signed: ProtoMessage) -> pb.disagg_pb2.KvHandoff:
    """Parse the KvHandoff of a SignedHandoff of integrity scheme NONE; a signed one is rejected."""
    if signed.mac or signed.key_id:
        raise DisaggNotSupportedError(
            "SignedHandoff carries a MAC; this wire accepts integrity scheme NONE only"
        )
    return cast(
        pb.disagg_pb2.KvHandoff, wc.verify_and_unpack_handoff(signed, require_signature=False)
    )


def _set_multimodal(
    handoff: ProtoMessage,
    positions: Sequence[int] | None,
    lengths: Sequence[int] | None,
    ids: object,
    deltas: object,
) -> None:
    if positions:
        handoff.multimodal.positions.extend(int(p) for p in positions)
    if lengths:
        handoff.multimodal.lengths.extend(int(n) for n in lengths)
    if ids is not None:
        handoff.multimodal.mrope_position_ids.CopyFrom(encode_inline_tensor(ids))
    if deltas is not None:
        handoff.multimodal.mrope_position_deltas.CopyFrom(encode_inline_tensor(deltas))


# ============================================================================
# Requests
# ============================================================================


def encode_request_disagg(
    dp: object, *, prompt_tail_omitted_tokens: int = 0
) -> tuple[int, Optional[pb.request_pb2.DisaggParams]]:
    """Encode DisaggregatedParams into (Request.phase, request_pb2.DisaggParams or None)."""
    if dp is None and not prompt_tail_omitted_tokens:
        return pb.common_pb2.PHASE_AGGREGATED, None
    request_type = str(getattr(dp, "request_type", None) or "context_and_generation").lower()
    phase = REQUEST_TYPE_TO_PHASE.get(request_type)
    if phase is None:
        raise ValueError(f"Unknown disaggregated request_type: {request_type!r}")

    msg = pb.request_pb2.DisaggParams(prompt_tail_omitted_tokens=prompt_tail_omitted_tokens)
    disagg_request_id = getattr(dp, "disagg_request_id", None)
    if disagg_request_id is not None:
        msg.request_id = int(disagg_request_id)
    msg.schedule_style = schedule_style_to_proto(getattr(dp, "schedule_style", None))
    prefill_usage = encode_prefill_usage(getattr(dp, "ctx_usage", None))
    if prefill_usage is not None:
        msg.prefill_usage.CopyFrom(prefill_usage)

    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        signed = getattr(dp, "signed_handoff", None)
        if isinstance(signed, pb.disagg_pb2.SignedHandoff):
            msg.handoff.CopyFrom(signed)
        else:
            msg.handoff.CopyFrom(_sign_unsigned(_handoff_from_params(dp, msg)))
    elif (
        phase == pb.common_pb2.PHASE_AGGREGATED
        and msg.ByteSize() == 0
        and getattr(dp, "orig_elapsed_s", None) is None
    ):
        return phase, None
    return phase, msg


def _handoff_from_params(dp: object, msg: ProtoMessage) -> ProtoMessage:
    handoff = pb.disagg_pb2.KvHandoff(
        disagg_request_id=int(getattr(dp, "disagg_request_id", None) or 0),
        ctx_instance_id=str(getattr(dp, "ctx_instance_id", "") or ""),
        ctx_endpoint=str(getattr(dp, "ctx_info_endpoint", None) or ""),
        transfer_backend=str(getattr(dp, "transfer_backend", "") or ""),
        schedule_style=msg.schedule_style,
    )
    ctx_request_id = getattr(dp, "ctx_request_id", None)
    if ctx_request_id is not None:
        handoff.ctx_engine_request_id = int(ctx_request_id)
    ctx_dp_rank = getattr(dp, "ctx_dp_rank", None)
    if ctx_dp_rank is not None:
        handoff.ctx_dp_rank = int(ctx_dp_rank)
    opaque_state = getattr(dp, "opaque_state", None)
    if opaque_state is not None:
        handoff.opaque_state = bytes(opaque_state)
    first_gen_tokens = getattr(dp, "first_gen_tokens", None) or ()
    handoff.first_gen_tokens.extend(int(t) for t in first_gen_tokens)
    first_gen_log_probs = getattr(dp, "first_gen_log_probs", None)
    if first_gen_log_probs:
        handoff.first_gen_logprobs.extend(
            encode_first_token_logprobs(first_gen_log_probs, first_gen_tokens)
        )
    for logits in getattr(dp, "first_gen_logits", None) or ():
        handoff.first_gen_logits.append(encode_inline_tensor(logits))
    handoff.draft_tokens.extend(int(t) for t in getattr(dp, "draft_tokens", None) or ())
    remote_tail_start = getattr(dp, "remote_tail_start", None)
    if remote_tail_start is not None:
        handoff.remote_tail_start = int(remote_tail_start)
    _set_multimodal(
        handoff,
        getattr(dp, "multimodal_positions", None),
        getattr(dp, "multimodal_lengths", None),
        None,
        None,
    )
    return handoff


def queue_age_us_from_params(dp: object) -> Optional[int]:
    """Request.queue_age_us for DisaggregatedParams.orig_elapsed_s (None when unset)."""
    orig_elapsed_s = getattr(dp, "orig_elapsed_s", None) if dp is not None else None
    if orig_elapsed_s is None:
        return None
    return max(0, int(round(float(orig_elapsed_s) * 1_000_000)))


def decode_handoff(signed: ProtoMessage, *, prefer_torch: bool = True) -> dict[str, object]:
    """Decode an unsigned SignedHandoff into a dict of its KvHandoff fields."""
    handoff = _unpack_unsigned(signed)
    multimodal = None
    if handoff.HasField("multimodal"):
        mm = handoff.multimodal
        multimodal = {
            "positions": list(mm.positions),
            "lengths": list(mm.lengths),
            "mrope_position_ids": (
                decode_inline_tensor(mm.mrope_position_ids, prefer_torch=prefer_torch)
                if mm.HasField("mrope_position_ids")
                else None
            ),
            "mrope_position_deltas": (
                decode_inline_tensor(mm.mrope_position_deltas, prefer_torch=prefer_torch)
                if mm.HasField("mrope_position_deltas")
                else None
            ),
        }
    return {
        "disagg_request_id": int(handoff.disagg_request_id),
        "ctx_instance_id": handoff.ctx_instance_id,
        "ctx_engine_request_id": (
            int(handoff.ctx_engine_request_id)
            if handoff.HasField("ctx_engine_request_id")
            else None
        ),
        "ctx_dp_rank": int(handoff.ctx_dp_rank) if handoff.HasField("ctx_dp_rank") else None,
        "ctx_endpoint": handoff.ctx_endpoint or None,
        "transfer_backend": handoff.transfer_backend,
        "opaque_state": bytes(handoff.opaque_state) if handoff.opaque_state else None,
        "schedule_style": schedule_style_from_proto(handoff.schedule_style),
        "first_gen_tokens": list(handoff.first_gen_tokens),
        "first_gen_logprobs": decode_first_token_logprobs(handoff.first_gen_logprobs),
        "first_gen_logits": [
            decode_inline_tensor(t, prefer_torch=prefer_torch) for t in handoff.first_gen_logits
        ],
        "draft_tokens": list(handoff.draft_tokens),
        "remote_tail_start": (
            int(handoff.remote_tail_start) if handoff.HasField("remote_tail_start") else None
        ),
        "multimodal": multimodal,
    }


def decode_request_disagg(
    req: pb.request_pb2.Request,
    *,
    prefer_torch: bool = True,
    decode_handle: Callable[
        [pb.common_pb2.ExternalTensorHandle], object
    ] = decode_external_tensor_handle,
) -> Optional[dict[str, object]]:
    """Decode Request.phase / Request.disagg into the fields of DisaggregatedParams.

    Returns None for an aggregated request without DisaggParams. A GENERATION_ONLY request must
    carry a handoff.
    """
    request_type = PHASE_TO_REQUEST_TYPE.get(int(req.phase))
    if request_type is None:
        raise ValueError(f"Request {int(req.handle)} has unknown phase {int(req.phase)}")
    multimodal = _decode_request_multimodal(req.mm, decode_handle) if req.HasField("mm") else {}
    if not req.HasField("disagg"):
        if req.phase == pb.common_pb2.PHASE_AGGREGATED and not multimodal:
            return None
        if req.phase != pb.common_pb2.PHASE_GENERATION_ONLY:
            return {"request_type": request_type, **multimodal}
    d = req.disagg
    params: dict[str, object] = {
        "request_type": request_type,
        "disagg_request_id": int(d.request_id) if d.HasField("request_id") else None,
        "schedule_style": schedule_style_from_proto(d.schedule_style),
        "ctx_usage": decode_prefill_usage(d.prefill_usage) if d.HasField("prefill_usage") else None,
    }
    if req.phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        if not d.HasField("handoff"):
            raise ValueError(f"GENERATION_ONLY request {int(req.handle)} carries no handoff")
        ho = decode_handoff(d.handoff, prefer_torch=prefer_torch)
        mm = ho["multimodal"] or {}
        if params["schedule_style"] is None:
            params["schedule_style"] = ho["schedule_style"]
        params.update(
            ctx_request_id=ho["ctx_engine_request_id"],
            ctx_dp_rank=ho["ctx_dp_rank"],
            ctx_info_endpoint=ho["ctx_endpoint"],
            opaque_state=ho["opaque_state"],
            first_gen_tokens=ho["first_gen_tokens"] or None,
            first_gen_log_probs=ho["first_gen_logprobs"] or None,
            first_gen_logits=ho["first_gen_logits"] or None,
            draft_tokens=ho["draft_tokens"] or None,
            remote_tail_start=ho["remote_tail_start"],
            multimodal_positions=mm.get("positions") or None,
            multimodal_lengths=mm.get("lengths") or None,
        )
    params.update(multimodal)
    if req.HasField("queue_age_us"):
        params["orig_elapsed_s"] = int(req.queue_age_us) / 1_000_000
    return params


# ============================================================================
# Results
# ============================================================================


@dataclasses.dataclass(slots=True)
class ZmqContextPhaseParams:
    """Duck-typed match for bindings.executor.ContextPhaseParams."""

    first_gen_tokens: list[int]
    req_id: int
    opaque_state: Optional[bytes] = None
    draft_tokens: Optional[list[int]] = None
    ctx_dp_rank: Optional[int] = None
    disagg_info_endpoint: Optional[str] = None


def result_has_handoff(res: object) -> bool:
    """Return True if an engine result ends a context phase with handoff state."""
    return (
        getattr(res, "context_phase_params", None) is not None
        or getattr(res, "signed_handoff", None) is not None
    )


def encode_result_handoff(
    res: object, handle: int, row_logprobs: Sequence[object] | None = None
) -> ProtoMessage:
    """Encode the context phase's handoff state of an engine result as an unsigned SignedHandoff.

    ``row_logprobs`` is the row's per-token logprobs; its first entry becomes the first-token
    logprob when the result carries no ``first_gen_log_probs``.
    """
    signed = getattr(res, "signed_handoff", None)
    if isinstance(signed, pb.disagg_pb2.SignedHandoff):
        return signed
    cpp = getattr(res, "context_phase_params", None)
    req_id = getattr(cpp, "req_id", None)
    req_id = int(handle) if req_id is None else int(req_id)
    handoff = pb.disagg_pb2.KvHandoff(
        disagg_request_id=req_id,
        ctx_engine_request_id=req_id,
        ctx_endpoint=str(getattr(cpp, "disagg_info_endpoint", None) or ""),
    )
    ctx_dp_rank = getattr(cpp, "ctx_dp_rank", None)
    if ctx_dp_rank is not None:
        handoff.ctx_dp_rank = int(ctx_dp_rank)
    opaque_state = getattr(cpp, "opaque_state", None)
    if opaque_state:
        handoff.opaque_state = bytes(opaque_state)
    first_gen_tokens = [int(t) for t in getattr(cpp, "first_gen_tokens", None) or ()]
    handoff.first_gen_tokens.extend(first_gen_tokens)
    first_gen_log_probs = getattr(res, "first_gen_log_probs", None)
    if first_gen_log_probs is None and row_logprobs:
        if len(first_gen_tokens) > 1 and len(row_logprobs) >= len(first_gen_tokens):
            first_gen_log_probs = list(row_logprobs[: len(first_gen_tokens)])
        else:
            first_gen_log_probs = [row_logprobs[0]]
    if first_gen_log_probs:
        handoff.first_gen_logprobs.extend(
            encode_first_token_logprobs(first_gen_log_probs, first_gen_tokens)
        )
    for logits in getattr(res, "first_gen_logits", None) or ():
        handoff.first_gen_logits.append(encode_inline_tensor(logits))
    handoff.draft_tokens.extend(int(t) for t in getattr(cpp, "draft_tokens", None) or ())
    remote_tail_start = getattr(res, "remote_tail_start", None)
    if remote_tail_start is not None:
        handoff.remote_tail_start = int(remote_tail_start)
    _set_multimodal(
        handoff,
        None,
        None,
        getattr(res, "mrope_position_ids", None),
        getattr(res, "mrope_position_deltas", None),
    )
    return _sign_unsigned(handoff)


def apply_result_handoff(res: object, signed: ProtoMessage, *, prefer_torch: bool = True) -> None:
    """Set the context-phase fields of a decoded ZmqStepResult from RowExtra.handoff.

    A CONTEXT_DONE row has no tokens; its first generated tokens become the output tokens, as on
    the pickle path.
    """
    ho = decode_handoff(signed, prefer_torch=prefer_torch)
    res.signed_handoff = signed
    res.context_phase_params = ZmqContextPhaseParams(
        first_gen_tokens=list(ho["first_gen_tokens"]),
        req_id=int(ho["disagg_request_id"]),
        opaque_state=ho["opaque_state"],
        draft_tokens=list(ho["draft_tokens"]) if ho["draft_tokens"] else None,
        ctx_dp_rank=ho["ctx_dp_rank"],
        disagg_info_endpoint=ho["ctx_endpoint"],
    )
    res.remote_tail_start = ho["remote_tail_start"]
    if ho["first_gen_logprobs"]:
        first_lps = list(ho["first_gen_logprobs"])
        res.first_gen_log_probs = first_lps
        if getattr(res, "log_probs", None) is None:
            res.log_probs = [[first_lps[0]]] if len(first_lps) == 1 else [[lp] for lp in first_lps]
    if ho["first_gen_logits"]:
        res.first_gen_logits = ho["first_gen_logits"]
    if ho["multimodal"] is not None:
        res.mrope_position_ids = ho["multimodal"]["mrope_position_ids"]
        res.mrope_position_deltas = ho["multimodal"]["mrope_position_deltas"]
    tokens = res.output_token_ids
    if tokens and not tokens[0] and ho["first_gen_tokens"]:
        res.output_token_ids = [list(ho["first_gen_tokens"])]
