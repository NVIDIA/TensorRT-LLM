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
from collections.abc import Callable
from typing import Mapping, Optional, Sequence, cast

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
    """A request or result carries disaggregated-serving state the contract cannot represent."""


_NESTED_FIRST_GEN_LOGPROBS_REASON = (
    "first_gen_log_probs uses nested per-beam list entries that serve_engine.v1 "
    "cannot round-trip without altering nesting shape"
)


def _first_token_entry_unsupported_reason(
    entry: Mapping[object, object],
    resolved_id: int,
    topk_cands: Sequence[tuple[int, float]],
) -> Optional[str]:
    """Return a reason if non-target candidate ranks in ``entry`` cannot round-trip via TopLogprob."""
    orig_ranks: dict[int, object] = {}
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        rk = getattr(lp_obj, "rank", None)
        orig_ranks[cid_i] = rk
        if cid_i != resolved_id and rk is None:
            return (
                "first_gen_log_probs contains an unranked candidate that TopLogprob "
                "cannot represent without inventing a rank"
            )
    for position, (cid, _lp) in enumerate(topk_cands, 1):
        if cid != resolved_id:
            orig_rk = orig_ranks.get(cid)
            if orig_rk is None or int(orig_rk) != position:
                return (
                    "first_gen_log_probs candidate ranks cannot be reconstructed positionally "
                    "by TopLogprob"
                )
    return None


def _first_token_logprobs_unsupported_reason(
    entries: object,
    first_gen_tokens: Sequence[int] | None = None,
) -> Optional[str]:
    """Return a reason if first-token logprobs cannot round-trip faithfully on serve_engine.v1."""
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, bytearray)):
        return None
    tokens = first_gen_tokens or ()
    for idx, entry in enumerate(entries):
        if isinstance(entry, (list, tuple)):
            return _NESTED_FIRST_GEN_LOGPROBS_REASON
        if not isinstance(entry, Mapping) or len(entry) <= 1:
            continue
        sampled_id: int | None = int(tokens[idx]) if idx < len(tokens) else None
        if sampled_id is None:
            sampled_id = _pick_first_token_id_from_mapping(entry)
        resolved_id, _chosen_lp, _chosen_rank, topk_cands = _split_logprob_entry(entry, sampled_id)
        reason = _first_token_entry_unsupported_reason(entry, resolved_id, topk_cands)
        if reason is not None:
            return reason
    return None


def _signed_handoff_unsupported_reason(signed: object) -> Optional[str]:
    if isinstance(signed, pb.disagg_pb2.SignedHandoff) and (signed.mac or signed.key_id):
        return (
            "SignedHandoff carries a MAC or key_id; serve_engine.v1 ZMQ wire accepts "
            "integrity scheme NONE only"
        )
    return None


def unsupported_request_reason(req: object) -> Optional[str]:
    """Return why a GenerationRequest cannot be encoded, or None if it can."""
    dp = getattr(req, "disaggregated_params", None)
    request_type = getattr(dp, "request_type", None)
    req_type_lower = str(request_type).lower() if request_type is not None else None
    if getattr(req, "_prompt_tail_tokens", 0) and req_type_lower != "generation_only":
        return "its prompt-tail transport requires a generation-only request"
    if dp is None:
        return None
    if req_type_lower is not None and req_type_lower not in REQUEST_TYPE_TO_PHASE:
        return f"its disaggregated request_type {request_type!r} is unknown"
    if getattr(dp, "context_cancellation_token", None) is not None:
        return "its disaggregated_params.context_cancellation_token has no serve_engine.v1 field"
    dp_pe = getattr(dp, "prompt_embeds", None)
    if dp_pe is not None and req_type_lower != "generation_only":
        return (
            "its disaggregated_params.prompt_embeds is only supported on generation_only requests"
        )
    signed_handoff = getattr(dp, "signed_handoff", None)
    signed_reason = _signed_handoff_unsupported_reason(signed_handoff)
    if signed_reason is not None:
        return signed_reason
    if req_type_lower == "generation_only" and not isinstance(
        signed_handoff, pb.disagg_pb2.SignedHandoff
    ):
        lp_reason = _first_token_logprobs_unsupported_reason(
            getattr(dp, "first_gen_log_probs", None),
            getattr(dp, "first_gen_tokens", None),
        )
        if lp_reason is not None:
            return lp_reason
    return None


def _inspect_serialized_cpp_result(res: object) -> object:
    """Return a temporary deserialized C++ Result via ``res.get_result()`` without mutating ``res._result``."""
    get_result = getattr(res, "get_result", None)
    if callable(get_result):
        try:
            return get_result()
        except (AttributeError, RuntimeError, TypeError):
            return None
    return None


def _inspect_context_phase_params(
    res: object,
    get_tmp_cpp_result: Optional[Callable[[], object]] = None,
    *,
    allow_non_final_serialized_cpp: bool = False,
) -> object:
    """Inspect ``context_phase_params`` without mutating serialized ``LlmResult._result``.

    For a serialized ``LlmResult`` (``res.__dict__["_result"]`` is ``bytes``),
    ``context_phase_params`` is not in ``LlmResult.py_result_properties``, so a
    plain ``getattr(res, "context_phase_params", None)`` delegates to the raw
    ``bytes`` object and returns ``None``. By default, non-final serialized chunks
    skip deserialization; set ``allow_non_final_serialized_cpp=True`` when a
    non-final chunk may carry ``context_phase_params`` (e.g. multi-sequence responses).
    """
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict):
        if "context_phase_params" in res_dict:
            return res_dict["context_phase_params"]
        if isinstance(res_dict.get("_result"), bytes):
            if not allow_non_final_serialized_cpp and not bool(res_dict.get("is_final", False)):
                return None
            tmp_res = (
                get_tmp_cpp_result()
                if get_tmp_cpp_result is not None
                else _inspect_serialized_cpp_result(res)
            )
            return getattr(tmp_res, "context_phase_params", None) if tmp_res is not None else None
    return getattr(res, "context_phase_params", None)


def _read_result_logprob_field(res: object, field_name: str) -> object:
    """Read ``first_gen_log_probs`` or ``log_probs`` without triggering ``LlmResult.deserialize()``."""
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
        if field_name in res_dict:
            return res_dict[field_name]
        py_res = res_dict.get("_py_result")
        if py_res is not None:
            return getattr(py_res, field_name, None)
        return None
    return getattr(res, field_name, None)


def _encode_handles(
    value: object,
    encode_handle: Callable[
        [object], pb.common_pb2.ExternalTensorHandle
    ] = encode_external_tensor_handle,
) -> list[pb.common_pb2.ExternalTensorHandle]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("External tensor handles must be a sequence")
    return [encode_handle(handle) for handle in value]


def unsupported_result_reason(
    res: object,
    *,
    allow_non_final_serialized_cpp: bool = False,
) -> Optional[str]:
    """Return why an engine result cannot be encoded, or None if it can."""
    if res is None:
        return None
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
    res_dict = getattr(res, "__dict__", None)
    tmp_cpp_loaded = False
    tmp_cpp_result: object = None

    def _get_tmp_cpp_result() -> object:
        nonlocal tmp_cpp_loaded, tmp_cpp_result
        if not tmp_cpp_loaded:
            tmp_cpp_loaded = True
            tmp_cpp_result = _inspect_serialized_cpp_result(res)
        return tmp_cpp_result

    signed_handoff = (
        res_dict.get("signed_handoff")
        if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes)
        else getattr(res, "signed_handoff", None)
    )
    if isinstance(signed_handoff, pb.disagg_pb2.SignedHandoff):
        signed_reason = _signed_handoff_unsupported_reason(signed_handoff)
        if signed_reason is not None:
            return signed_reason
        return None
    cpp = _inspect_context_phase_params(
        res,
        _get_tmp_cpp_result,
        allow_non_final_serialized_cpp=allow_non_final_serialized_cpp,
    )
    if cpp is not None or signed_handoff is not None:
        first_gen_tokens = [int(t) for t in getattr(cpp, "first_gen_tokens", None) or ()]
        first_gen_log_probs = _read_result_logprob_field(res, "first_gen_log_probs")
        if first_gen_log_probs is not None:
            lp_reason = _first_token_logprobs_unsupported_reason(
                first_gen_log_probs, first_gen_tokens
            )
            if lp_reason is not None:
                return lp_reason
        else:
            log_probs = _read_result_logprob_field(res, "log_probs")
            if (
                isinstance(log_probs, Sequence)
                and not isinstance(log_probs, (str, bytes, bytearray))
                and log_probs
            ):
                if len(log_probs) > 1:
                    has_entry = [
                        isinstance(seq_lp, Sequence)
                        and not isinstance(seq_lp, (str, bytes, bytearray))
                        and bool(seq_lp)
                        for seq_lp in log_probs
                    ]
                    for bi, seq_lp in enumerate(log_probs):
                        if has_entry[bi]:
                            beam_toks = [first_gen_tokens[bi]] if bi < len(first_gen_tokens) else ()
                            lp_reason = _first_token_logprobs_unsupported_reason(
                                [seq_lp[0]], beam_toks
                            )
                            if lp_reason is not None:
                                return lp_reason
                    if any(has_entry) and not all(has_entry):
                        return (
                            "multi-beam context_only result has partial per-beam log_probs "
                            "that cannot be aligned across all beams"
                        )
                elif (
                    isinstance(log_probs[0], Sequence)
                    and not isinstance(log_probs[0], (str, bytes, bytearray))
                    and log_probs[0]
                ):
                    row0 = log_probs[0]
                    if len(first_gen_tokens) > 1 and len(row0) > 1:
                        candidate_entries = list(row0[: len(first_gen_tokens)])
                    else:
                        candidate_entries = [row0[0]]
                    lp_reason = _first_token_logprobs_unsupported_reason(
                        candidate_entries, first_gen_tokens
                    )
                    if lp_reason is not None:
                        return lp_reason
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


def encode_prefill_usage(usage: object) -> pb.common_pb2.PrefillUsage | None:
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


def decode_prefill_usage(msg: pb.common_pb2.PrefillUsage) -> dict[str, object]:
    """Decode common_pb2.PrefillUsage into the ctx_usage dict the engine and frontend read."""
    prompt_tokens = int(msg.prompt_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "total_tokens": prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": int(msg.cached_tokens)},
    }


def _pick_first_token_id_from_mapping(entry: Mapping[int | str, object]) -> int:
    """Choose the sampled token id when first_gen_tokens is absent.

    When a mapping holds top-k candidates (ranks 1..k) plus a single out-of-top-k sampled token
    with rank > k, pick that out-of-top-k token so top-k candidates retain positional ranks 1..k.
    Otherwise pick the smallest positive rank, falling back to the highest logprob.
    """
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
        # If there are no unranked entries and the first n-1 ranked entries occupy consecutive
        # ranks 1..n-1 while the last entry has a strict gap (rank > n), that last entry is an
        # out-of-top-k sampled token (for example {0: rank=10, 42: rank=1}). Contiguous ranks
        # 1..n (like {0: rank=2, 42: rank=1}) keep rank-1 as the sampled token.
        if (
            not unranked
            and len(ranked) >= 2
            and [item[0] for item in ranked[:-1]] == list(range(1, len(ranked)))
            and ranked[-1][0] > len(ranked)
        ):
            return ranked[-1][2]
        return ranked[0][2]
    # Fall back to highest logprob (NaN treated as -inf so finite values win).
    return max(unranked, key=lambda item: (-math.inf if math.isnan(item[0]) else item[0]))[1]


def encode_first_token_logprobs(
    entries: Sequence[object], first_gen_tokens: Sequence[int]
) -> list[pb.disagg_pb2.FirstTokenLogprob]:
    """Encode one first-token logprob entry per output: a dict[token_id, Logprob] or a float."""
    out: list[pb.disagg_pb2.FirstTokenLogprob] = []
    for idx, entry in enumerate(entries):
        has_target = idx < len(first_gen_tokens)
        sampled_id: int | None = int(first_gen_tokens[idx]) if has_target else None
        if isinstance(entry, (list, tuple)):
            raise DisaggNotSupportedError(_NESTED_FIRST_GEN_LOGPROBS_REASON)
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
        entry_reason = _first_token_entry_unsupported_reason(entry, resolved_id, topk_cands)
        if entry_reason is not None:
            raise DisaggNotSupportedError(entry_reason)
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
    entries: Sequence[pb.disagg_pb2.FirstTokenLogprob],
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
        sampled_lp = float(entry.logprob)
        for cand in entry.topk:
            if int(cand.token_id) == tok_id:
                sampled_lp = float(cand.logprob)
        # Preserve native sampler invariant: sampled token is always the first dict key.
        decoded: dict[int, ZmqLogprob] = {
            tok_id: ZmqLogprob(logprob=sampled_lp, rank=rk if rk != 0 else None)
        }
        for position, cand in enumerate(entry.topk, 1):
            cid = int(cand.token_id)
            if cid == tok_id:
                continue
            decoded[cid] = ZmqLogprob(logprob=float(cand.logprob), rank=position)
        out.append(decoded)
    return out


def _sign_unsigned(handoff: pb.disagg_pb2.KvHandoff) -> pb.disagg_pb2.SignedHandoff:
    """Wrap a KvHandoff in a SignedHandoff of integrity scheme NONE."""
    return wc.sign_handoff(handoff)


def _unpack_unsigned(signed: pb.disagg_pb2.SignedHandoff) -> pb.disagg_pb2.KvHandoff:
    """Parse the KvHandoff of a SignedHandoff of integrity scheme NONE; a signed one is rejected."""
    signed = cast(pb.disagg_pb2.SignedHandoff, signed)
    if signed.mac or signed.key_id:
        raise DisaggNotSupportedError(
            "SignedHandoff carries a MAC; this wire accepts integrity scheme NONE only"
        )
    return cast(
        pb.disagg_pb2.KvHandoff, wc.verify_and_unpack_handoff(signed, require_signature=False)
    )


def _set_multimodal(
    handoff: pb.disagg_pb2.KvHandoff,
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
) -> tuple[int, pb.request_pb2.DisaggParams | None]:
    """Encode DisaggregatedParams into (Request.phase, request_pb2.DisaggParams or None)."""
    if dp is None and not prompt_tail_omitted_tokens:
        return pb.common_pb2.PHASE_AGGREGATED, None
    request_type = str(getattr(dp, "request_type", None) or "context_and_generation").lower()
    phase = REQUEST_TYPE_TO_PHASE.get(request_type)
    if phase is None:
        raise ValueError(f"Unknown disaggregated request_type: {request_type!r}")

    msg = pb.request_pb2.DisaggParams(prompt_tail_omitted_tokens=prompt_tail_omitted_tokens)
    disagg_request_id = getattr(dp, "disagg_request_id", None)
    ctx_request_id = getattr(dp, "ctx_request_id", None)
    if disagg_request_id is not None:
        msg.request_id = int(disagg_request_id)
    effective_pairing_id = (
        disagg_request_id
        if disagg_request_id is not None
        else (ctx_request_id if phase == pb.common_pb2.PHASE_GENERATION_ONLY else None)
    )
    msg.schedule_style = schedule_style_to_proto(getattr(dp, "schedule_style", None))
    prefill_usage = encode_prefill_usage(getattr(dp, "ctx_usage", None))
    if prefill_usage is not None:
        msg.prefill_usage.CopyFrom(prefill_usage)

    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        signed = getattr(dp, "signed_handoff", None)
        if isinstance(signed, pb.disagg_pb2.SignedHandoff):
            msg.handoff.CopyFrom(signed)
        else:
            msg.handoff.CopyFrom(
                _sign_unsigned(_handoff_from_params(dp, msg, effective_pairing_id))
            )
    elif (
        phase == pb.common_pb2.PHASE_AGGREGATED
        and msg.ByteSize() == 0
        and getattr(dp, "orig_elapsed_s", None) is None
    ):
        return phase, None
    return phase, msg


def _handoff_from_params(
    dp: object, msg: pb.request_pb2.DisaggParams, effective_pairing_id: Optional[int] = None
) -> pb.disagg_pb2.KvHandoff:
    if effective_pairing_id is None:
        disagg_request_id = getattr(dp, "disagg_request_id", None)
        effective_pairing_id = (
            disagg_request_id
            if disagg_request_id is not None
            else getattr(dp, "ctx_request_id", None)
        )
    handoff = pb.disagg_pb2.KvHandoff(
        disagg_request_id=int(effective_pairing_id) if effective_pairing_id is not None else 0,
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
    dp_prompt_embeds = getattr(dp, "prompt_embeds", None)
    if (
        dp_prompt_embeds is not None
        and msg.schedule_style != pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    ):
        from .prompt_embeds_codec import (
            encode_prompt_embeds_identity,
            validate_native_prompt_embeds,
        )

        validated = validate_native_prompt_embeds(dp_prompt_embeds, require_identity_only=True)
        handoff.prompt_embeds.CopyFrom(encode_prompt_embeds_identity(validated))
    return handoff


def signed_handoff_has_prompt_embeds(signed: pb.disagg_pb2.SignedHandoff) -> bool:
    """Return True if an unsigned SignedHandoff carries KvHandoff.prompt_embeds (v1.5+)."""
    return _unpack_unsigned(signed).HasField("prompt_embeds")


def queue_age_us_from_params(dp: object) -> Optional[int]:
    """Request.queue_age_us for DisaggregatedParams.orig_elapsed_s (None when unset)."""
    orig_elapsed_s = getattr(dp, "orig_elapsed_s", None) if dp is not None else None
    if orig_elapsed_s is None:
        return None
    return max(0, int(round(float(orig_elapsed_s) * 1_000_000)))


def decode_handoff(
    signed: pb.disagg_pb2.SignedHandoff, *, prefer_torch: bool = True
) -> dict[str, object]:
    """Decode an unsigned SignedHandoff into a dict of its KvHandoff fields."""
    handoff = _unpack_unsigned(signed)
    if handoff.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST and handoff.HasField(
        "prompt_embeds"
    ):
        raise ValueError("GENERATION_FIRST KvHandoff must not carry prompt_embeds")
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
    prompt_embeds = None
    if handoff.HasField("prompt_embeds"):
        from .prompt_embeds_codec import decode_prompt_embeds_identity

        prompt_embeds = decode_prompt_embeds_identity(handoff.prompt_embeds)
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
        "prompt_embeds": prompt_embeds,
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
        ctx_req_id = ho["ctx_engine_request_id"]
        if (
            ctx_req_id is None
            and params["disagg_request_id"] is None
            and ho["disagg_request_id"] is not None
        ):
            ho_disagg_id = int(ho["disagg_request_id"])
            if ho_disagg_id != 0:
                ctx_req_id = ho_disagg_id
        params.update(
            ctx_request_id=ctx_req_id,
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
            prompt_embeds=ho["prompt_embeds"],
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
    prompt_embeds: Optional[object] = None


def result_has_handoff(res: object) -> bool:
    """Return True if an engine result ends a context phase with handoff state."""
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
        if res_dict.get("signed_handoff") is not None:
            return True
        return _inspect_context_phase_params(res) is not None
    return (
        getattr(res, "context_phase_params", None) is not None
        or getattr(res, "signed_handoff", None) is not None
    )


def validate_signed_handoff_schedule(
    signed: pb.disagg_pb2.SignedHandoff,
    *,
    schedule_style: object = None,
) -> None:
    """Reject a KvHandoff that carries prompt_embeds under GENERATION_FIRST scheduling."""
    is_generation_first = (
        schedule_style_to_proto(schedule_style) == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    )
    if is_generation_first:
        handoff = _unpack_unsigned(signed)
        if handoff.HasField("prompt_embeds"):
            raise ValueError("GENERATION_FIRST KvHandoff must not carry prompt_embeds")
        return
    if not signed.mac and not signed.key_id:
        handoff = _unpack_unsigned(signed)
        if (
            handoff.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            and handoff.HasField("prompt_embeds")
        ):
            raise ValueError("GENERATION_FIRST KvHandoff must not carry prompt_embeds")


def encode_result_handoff(
    res: object,
    handle: int,
    row_logprobs: Sequence[object] | None = None,
    *,
    prompt_embeds: object = None,
    schedule_style: object = None,
) -> pb.disagg_pb2.SignedHandoff:
    """Encode the context phase's handoff state of an engine result as an unsigned SignedHandoff.

    ``row_logprobs`` is the row's per-token logprobs; its first entry becomes the first-token
    logprob when the result carries no ``first_gen_log_probs``. ``schedule_style`` is the
    originating context request's native ``DisaggScheduleStyle`` (enum, int, or name); when it
    is generation-first, ``KvHandoff.prompt_embeds`` is omitted even if the response handoff's
    own ``schedule_style`` is unspecified.
    """
    is_generation_first = (
        schedule_style_to_proto(schedule_style) == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    )
    cpp = getattr(res, "context_phase_params", None)
    pe = None if is_generation_first else prompt_embeds
    if pe is None and not is_generation_first:
        pe = getattr(cpp, "prompt_embeds", None)
    signed = getattr(res, "signed_handoff", None)
    if isinstance(signed, pb.disagg_pb2.SignedHandoff):
        if pe is None:
            validate_signed_handoff_schedule(signed, schedule_style=schedule_style)
            return signed
        handoff = _unpack_unsigned(signed)
        if handoff.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST:
            raise ValueError("GENERATION_FIRST KvHandoff must not carry prompt_embeds")
        from .prompt_embeds_codec import (
            decode_prompt_embeds_identity,
            encode_prompt_embeds_identity,
            prompt_embeds_identity_equal,
            validate_native_prompt_embeds,
        )

        validated_pe = validate_native_prompt_embeds(pe)
        if handoff.HasField("prompt_embeds"):
            existing_pe = decode_prompt_embeds_identity(handoff.prompt_embeds)
            if not prompt_embeds_identity_equal(existing_pe, validated_pe):
                raise ValueError(
                    "Existing SignedHandoff prompt_embeds identity does not match result prompt_embeds"
                )
            return signed
        handoff.prompt_embeds.CopyFrom(encode_prompt_embeds_identity(validated_pe))
        return _sign_unsigned(handoff)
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
        if len(first_gen_tokens) > 1 and len(row_logprobs) > 1:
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
    if pe is not None:
        from .prompt_embeds_codec import encode_prompt_embeds_identity

        handoff.prompt_embeds.CopyFrom(encode_prompt_embeds_identity(pe))
    return _sign_unsigned(handoff)


def apply_result_handoff(
    res: object, signed: pb.disagg_pb2.SignedHandoff, *, prefer_torch: bool = True
) -> None:
    """Set the context-phase fields of a decoded ZmqStepResult from RowExtra.handoff.

    A CONTEXT_DONE row has no tokens; its first generated tokens become the output tokens, as on
    the pickle path.
    """
    ho = decode_handoff(signed, prefer_torch=prefer_torch)
    res.signed_handoff = signed
    res.context_phase_params = ZmqContextPhaseParams(
        first_gen_tokens=list(ho["first_gen_tokens"]),
        req_id=int(
            ho["ctx_engine_request_id"]
            if ho["ctx_engine_request_id"] is not None
            else ho["disagg_request_id"]
        ),
        opaque_state=ho["opaque_state"],
        draft_tokens=list(ho["draft_tokens"]) if ho["draft_tokens"] else None,
        ctx_dp_rank=ho["ctx_dp_rank"],
        disagg_info_endpoint=ho["ctx_endpoint"],
        prompt_embeds=ho["prompt_embeds"],
    )
    res.remote_tail_start = ho["remote_tail_start"]
    first_lps = list(ho["first_gen_logprobs"]) if ho["first_gen_logprobs"] else None
    if first_lps is not None:
        res.first_gen_log_probs = first_lps
    if ho["first_gen_logits"]:
        res.first_gen_logits = ho["first_gen_logits"]
    if ho["multimodal"] is not None:
        res.mrope_position_ids = ho["multimodal"]["mrope_position_ids"]
        res.mrope_position_deltas = ho["multimodal"]["mrope_position_deltas"]
    tokens = res.output_token_ids
    if tokens and not tokens[0] and ho["first_gen_tokens"]:
        res.output_token_ids = [list(ho["first_gen_tokens"])]
        if first_lps is not None and getattr(res, "log_probs", None) is None:
            res.log_probs = [first_lps]
