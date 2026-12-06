# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated handoff conversion between trtllm.engine.v1 KvHandoff and native 18 HTTP fields.

- Context worker frontend unpacks ``SignedHandoff`` (unsigned or signed) -> native
  ``DisaggregatedParams`` (all 18 native fields including ``first_gen_tokens``,
  ``first_gen_log_probs``, ``first_gen_logits``, ``ctx_request_id``,
  ``opaque_state``/``encoded_opaque_state``, ``draft_tokens``, ``disagg_request_id``,
  ``ctx_dp_rank``, ``ctx_info_endpoint``, ``schedule_style``, ``ctx_usage``,
  ``remote_tail_start``, ``multimodal_positions``/``multimodal_lengths``, plus mRoPE /
  ``expanded_prompt_tokens`` / ``engine_state`` metadata compatibility).
- Generation worker frontend packs native ``DisaggregatedParams`` -> ``Request.phase`` +
  ``DisaggParams`` containing an unsigned ``SignedHandoff(KvHandoff)``.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import enum
import json
import math
import struct
from collections.abc import Mapping, Sequence

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blobs import decode_tensor_raw, encode_tensor_raw
from .errors import make_logprob

__all__ = [
    "ClientDisaggregatedParams",
    "ClientScheduleStyle",
    "disaggregated_params_to_proto",
    "native_schedule_style_to_proto",
    "proto_schedule_style_to_native",
    "signed_handoff_to_disaggregated_params",
    "signed_handoff_to_http_dict",
]

_ENGINE_STATE_ATTR_KEY = "_engine_handoff_state_b64"
_LEGACY_ENGINE_STATE_ATTR_KEY = "_serve_engine_state_b64"
_SIGNED_HANDOFF_ATTR_KEY = "_engine_signed_handoff_b64"


class ClientScheduleStyle(enum.IntEnum):
    """Fallback matching tensorrt_llm.disaggregated_params.DisaggScheduleStyle."""

    CONTEXT_FIRST = 0
    GENERATION_FIRST = 1


@dataclasses.dataclass(slots=True, kw_only=True)
class ClientDisaggregatedParams:
    """Native-compatible DisaggregatedParams container that does not require C++ bindings.

    Covers all 18 native HTTP/LLM fields plus optional mRoPE / expanded_prompt / engine_state fields.
    """

    request_type: str | None = None
    first_gen_tokens: list[int] | None = None
    first_gen_log_probs: list[object] | None = None
    first_gen_logits: list[object] | None = None
    ctx_request_id: int | None = None
    opaque_state: bytes | None = None
    encoded_opaque_state: str | None = None
    draft_tokens: list[int] | None = None
    disagg_request_id: int | None = None
    ctx_dp_rank: int | None = None
    ctx_info_endpoint: str | None = None
    schedule_style: object = None
    ctx_usage: dict[str, object] | None = None
    remote_tail_start: int | None = None
    multimodal_positions: list[int] | None = None
    multimodal_lengths: list[int] | None = None
    orig_elapsed_s: float | None = None
    # Extra handoff data preserved when present
    mrope_position_ids: object = None
    mrope_position_deltas: object = None
    expanded_prompt_tokens: list[int] | None = None
    engine_state: bytes | None = None
    engine_handoff_attributes: str | None = None
    return_prompt_token_ids_b64: bool = False
    resolved_thinking: bool | None = None
    signed_handoff_bytes: bytes | None = None
    ctx_instance_id: str | None = None
    transfer_backend: str | None = None
    request_digest: bytes | None = None
    digest_version: int | None = None
    expires_after_ms: int | None = None
    effective_max_tokens: int | None = None
    effective_max_tokens_clamped: bool | None = None
    rendezvous_ticket: bytes | None = None


_ExtendedDisaggregatedParams: type | None = None


def _unpickle_extended_disagg_params(state: dict[str, object]) -> object:
    """Reconstruct ``_ExtendedDisaggregatedParams`` in a fresh process (e.g. spawn worker)."""
    cls = _get_extended_disagg_cls()
    assert cls is not None
    return cls(**state)


def _get_extended_disagg_cls() -> type | None:
    """Lazily define and cache a module-level picklable DisaggregatedParams subclass."""
    global _ExtendedDisaggregatedParams
    if _ExtendedDisaggregatedParams is not None:
        return _ExtendedDisaggregatedParams
    from tensorrt_llm.disaggregated_params import DisaggregatedParams as NativeDisaggParams

    @dataclasses.dataclass(slots=True, kw_only=True)
    class _ExtendedDisaggregatedParamsCls(NativeDisaggParams):
        encoded_opaque_state: str | None = None
        mrope_position_ids: object = None
        mrope_position_deltas: object = None
        expanded_prompt_tokens: list[int] | None = None
        engine_state: bytes | None = None
        engine_handoff_attributes: str | None = None
        return_prompt_token_ids_b64: bool = False
        resolved_thinking: bool | None = None
        signed_handoff_bytes: bytes | None = None
        ctx_instance_id: str | None = None
        transfer_backend: str | None = None
        request_digest: bytes | None = None
        digest_version: int | None = None
        expires_after_ms: int | None = None
        effective_max_tokens: int | None = None
        effective_max_tokens_clamped: bool | None = None
        rendezvous_ticket: bytes | None = None

        def __reduce__(self) -> tuple[object, tuple[dict[str, object]]]:
            state = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
            return (_unpickle_extended_disagg_params, (state,))

    _ExtendedDisaggregatedParamsCls.__name__ = "_ExtendedDisaggregatedParams"
    _ExtendedDisaggregatedParamsCls.__qualname__ = "_ExtendedDisaggregatedParams"
    _ExtendedDisaggregatedParamsCls.__module__ = __name__
    _ExtendedDisaggregatedParams = _ExtendedDisaggregatedParamsCls
    return _ExtendedDisaggregatedParams


def _get_native_schedule_style_cls() -> type[enum.IntEnum]:
    try:
        from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

        return DisaggScheduleStyle
    except (ImportError, ModuleNotFoundError):
        return ClientScheduleStyle


def _make_disagg_params(**kwargs: object) -> object:
    """Create native LLM DisaggregatedParams if importable, otherwise ClientDisaggregatedParams.

    Any extra fields not in native DisaggregatedParams (e.g. engine_state, mrope_position_ids,
    expanded_prompt_tokens, engine_handoff_attributes, resolved_thinking, signed_handoff_bytes)
    are kept on a cached module-level picklable subclass or ClientDisaggregatedParams.
    """
    extra_keys = (
        "encoded_opaque_state",
        "mrope_position_ids",
        "mrope_position_deltas",
        "expanded_prompt_tokens",
        "engine_state",
        "engine_handoff_attributes",
        "return_prompt_token_ids_b64",
        "resolved_thinking",
        "signed_handoff_bytes",
        "ctx_instance_id",
        "transfer_backend",
        "request_digest",
        "digest_version",
        "expires_after_ms",
        "effective_max_tokens",
        "effective_max_tokens_clamped",
        "rendezvous_ticket",
    )
    extra = {k: kwargs.pop(k, None) for k in extra_keys if k in kwargs}
    try:
        ext_cls = _get_extended_disagg_cls()
        assert ext_cls is not None
        valid_fields = {f.name for f in dataclasses.fields(ext_cls)}
        init_kw = {k: v for k, v in kwargs.items() if k in valid_fields}
        for ext_k in extra_keys:
            if ext_k in extra and extra[ext_k] is not None and ext_k in valid_fields:
                init_kw[ext_k] = extra[ext_k]
        return ext_cls(**init_kw)
    except (ImportError, ModuleNotFoundError):
        all_kw: dict[str, object] = {**kwargs, **{k: v for k, v in extra.items() if v is not None}}
        opaque = all_kw.get("opaque_state")
        if isinstance(opaque, (bytes, bytearray)):
            all_kw.setdefault(
                "encoded_opaque_state",
                base64.b64encode(bytes(opaque)).decode("ascii"),
            )
        return ClientDisaggregatedParams(**all_kw)  # type: ignore[arg-type]


def proto_schedule_style_to_native(style: int) -> enum.IntEnum | None:
    cls = _get_native_schedule_style_cls()
    if style == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST:
        return cls.CONTEXT_FIRST
    if style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST:
        return cls.GENERATION_FIRST
    return None


def native_schedule_style_to_proto(style: object) -> int:
    if style is None:
        return pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    if isinstance(style, str):
        low = style.strip().lower().replace("-", "_")
        if low in ("context_first", "0"):
            return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        if low in ("generation_first", "1"):
            return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        raise ValueError(f"Unknown schedule_style: {style!r}")
    if isinstance(style, bool) or not isinstance(style, int):
        raise ValueError(f"Unknown schedule_style value: {style!r}")
    val = int(style)
    if val == 0:
        return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    if val == 1:
        return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    raise ValueError(f"Unknown schedule_style integer: {style!r}")


# ============================================================================
# First-gen logprobs & logits conversion
# ============================================================================


def _proto_first_gen_logprobs_to_native(
    entries: Sequence[ProtoMessage],
) -> list[dict[int, object]] | None:
    """Convert repeated disagg_pb2.FirstTokenLogprob -> native list[dict[int, Logprob]]."""
    if not entries:
        return None
    out: list[dict[int, object]] = []
    for entry in entries:
        pos: dict[int, object] = {}
        tid = int(entry.token_id)
        rank = int(entry.rank) if entry.rank > 0 else None
        pos[tid] = make_logprob(float(entry.logprob), rank=rank)
        for idx, cand in enumerate(entry.topk, start=1):
            ctid = int(cand.token_id)
            if ctid not in pos:
                pos[ctid] = make_logprob(float(cand.logprob), rank=idx)
        out.append(pos)
    return out


def _native_first_gen_logprobs_to_proto(
    first_gen_log_probs: Sequence[object] | None,
    first_gen_tokens: Sequence[int] | None,
) -> list[ProtoMessage]:
    """Convert native first_gen_log_probs into repeated disagg_pb2.FirstTokenLogprob."""
    if not first_gen_log_probs:
        return []
    result: list[ProtoMessage] = []
    tokens = list(first_gen_tokens) if first_gen_tokens else []
    for i, pos in enumerate(first_gen_log_probs):
        fallback_tid = int(tokens[i]) if i < len(tokens) else 0
        if isinstance(pos, (int, float)) and not isinstance(pos, bool):
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=fallback_tid,
                    logprob=float(pos),
                    rank=0,
                )
            )
            continue
        if isinstance(pos, Mapping):
            items = list(pos.items())
            if not items:
                continue
            by_tid = {int(k): v for k, v in items}
            first_tid = int(items[0][0])
            sampled_tid = fallback_tid if fallback_tid in by_tid else first_tid
            sampled_obj = by_tid[sampled_tid]
            sampled_lp = (
                float(sampled_obj["logprob"])
                if isinstance(sampled_obj, Mapping)
                else float(getattr(sampled_obj, "logprob", sampled_obj))
            )
            sampled_rank_raw = (
                sampled_obj.get("rank")
                if isinstance(sampled_obj, Mapping)
                else getattr(sampled_obj, "rank", None)
            )
            sampled_rank = int(sampled_rank_raw) if sampled_rank_raw is not None else 0
            topk = []
            for ctid, v in by_tid.items():
                clp = (
                    float(v["logprob"])
                    if isinstance(v, Mapping)
                    else float(getattr(v, "logprob", v))
                )
                topk.append(pb.disagg_pb2.TopLogprob(token_id=ctid, logprob=clp))
            topk.sort(key=lambda x: x.logprob, reverse=True)
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=int(sampled_tid),
                    logprob=sampled_lp,
                    rank=sampled_rank,
                    topk=topk,
                )
            )
            continue
        if isinstance(pos, (list, tuple)):
            if not pos:
                continue
            by_tid_list: dict[int, tuple[float, int]] = {}
            first_tid_opt: int | None = None
            for item in pos:
                if isinstance(item, Mapping):
                    ctid = int(item["token_id"])
                    clp = float(item["logprob"])
                    crank = int(item["rank"]) if item.get("rank") is not None else 0
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    ctid = int(item[0])
                    clp = float(item[1])
                    crank = int(item[2]) if len(item) >= 3 and item[2] is not None else 0
                else:
                    raise ValueError(f"Invalid first_gen_log_probs candidate: {item!r}")
                if first_tid_opt is None:
                    first_tid_opt = ctid
                by_tid_list[ctid] = (clp, crank)
            sampled_tid = fallback_tid if fallback_tid in by_tid_list else int(first_tid_opt or 0)
            sampled_lp, sampled_rank = by_tid_list[sampled_tid]
            topk = [
                pb.disagg_pb2.TopLogprob(token_id=ctid, logprob=clp)
                for ctid, (clp, _) in sorted(
                    by_tid_list.items(), key=lambda kv: kv[1][0], reverse=True
                )
            ]
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=sampled_tid,
                    logprob=sampled_lp,
                    rank=sampled_rank,
                    topk=topk,
                )
            )
            continue
        raise ValueError(f"Unsupported first_gen_log_probs[{i}] type: {type(pos).__name__}")
    return result


def _proto_inline_tensor_to_native(inline: ProtoMessage) -> object:
    return decode_tensor_raw(inline.dtype, list(inline.shape), inline.data, prefer_torch=True)


def _native_tensor_to_inline_proto(tensor: object) -> ProtoMessage:
    dt, shape, raw = encode_tensor_raw(tensor)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


def _bf16_bytes_to_fp16_bytes(raw: bytes) -> bytes:
    """Convert raw little-endian bfloat16 bytes to IEEE 754 float16 bytes."""
    if len(raw) % 2 != 0:
        raise ValueError(f"BF16 tensor byte length must be even, got {len(raw)}")
    n = len(raw) // 2
    if n == 0:
        return b""
    f32_buf = bytearray(n * 4)
    f32_buf[2::4] = raw[0::2]
    f32_buf[3::4] = raw[1::2]
    try:
        import numpy as np

        return np.frombuffer(f32_buf, dtype="<f4").astype("<f2").tobytes()
    except ImportError:
        vals = struct.unpack(f"<{n}f", f32_buf)
        safe_vals = [
            math.copysign(math.inf, v) if (math.isfinite(v) and abs(v) >= 65520.0) else v
            for v in vals
        ]
        return struct.pack(f"<{n}e", *safe_vals)


# ============================================================================
# Context direction: SignedHandoff -> Native DisaggregatedParams
# ============================================================================


def signed_handoff_to_disaggregated_params(
    signed_handoff: ProtoMessage,
    fallback_request_id: int | None = None,
    *,
    prefill_usage: ProtoMessage | None = None,
    verify_keys: Mapping[str, bytes] | None = None,
    require_signature: bool = False,
) -> object:
    """Unpack SignedHandoff -> native DisaggregatedParams (18 native fields).

    Compatible with unsigned envelopes (mac=b"") and signed envelopes when verify_keys are provided.
    Preserves the original SignedHandoff envelope bytes and forward-only metadata for round-trip.
    """
    if verify_keys is not None or require_signature:
        kv = wire_codec.verify_and_unpack_handoff(
            signed_handoff,
            verify_keys,
            require_signature=require_signature,
        )
    else:
        kv = pb.disagg_pb2.KvHandoff()
        try:
            kv.ParseFromString(signed_handoff.handoff_bytes)
        except DecodeError as exc:
            raise ValueError(f"Invalid KvHandoff protobuf bytes: {exc}") from exc

    disagg_req_id: int | None = (
        int(kv.disagg_request_id) if kv.disagg_request_id else fallback_request_id
    )
    ctx_req_id: int | None = (
        int(kv.ctx_engine_request_id)
        if kv.HasField("ctx_engine_request_id")
        else (disagg_req_id if disagg_req_id is not None else fallback_request_id)
    )
    ctx_dp_rank: int | None = int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None
    ctx_endpoint: str | None = kv.ctx_endpoint if kv.ctx_endpoint else None
    opaque_state: bytes | None = bytes(kv.opaque_state) if kv.opaque_state else None
    first_gen_tokens: list[int] | None = (
        [int(t) for t in kv.first_gen_tokens] if kv.first_gen_tokens else None
    )
    draft_tokens: list[int] | None = [int(t) for t in kv.draft_tokens] if kv.draft_tokens else None
    first_gen_log_probs = _proto_first_gen_logprobs_to_native(kv.first_gen_logprobs)
    first_gen_logits = (
        [_proto_inline_tensor_to_native(t) for t in kv.first_gen_logits]
        if kv.first_gen_logits
        else None
    )
    schedule_style = proto_schedule_style_to_native(kv.schedule_style)
    remote_tail_start: int | None = (
        int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    )

    mm_positions: list[int] | None = None
    mm_lengths: list[int] | None = None
    mrope_ids: object = None
    mrope_deltas: object = None
    if kv.HasField("multimodal"):
        mm = kv.multimodal
        if mm.positions and mm.lengths and len(mm.positions) == len(mm.lengths):
            pos_list = [int(p) for p in mm.positions]
            len_list = [int(length) for length in mm.lengths]
            if all(p >= 0 for p in pos_list) and all(length > 0 for length in len_list):
                mm_positions = pos_list
                mm_lengths = len_list
        if mm.HasField("mrope_position_ids") and mm.mrope_position_ids.data:
            mrope_ids = _proto_inline_tensor_to_native(mm.mrope_position_ids)
        if mm.HasField("mrope_position_deltas") and mm.mrope_position_deltas.data:
            mrope_deltas = _proto_inline_tensor_to_native(mm.mrope_position_deltas)

    expanded_prompt_tokens: list[int] | None = None
    if kv.HasField("expanded_prompt_tokens") and kv.expanded_prompt_tokens.tokens:
        expanded_prompt_tokens = [int(t) for t in kv.expanded_prompt_tokens.tokens]

    ctx_usage: dict[str, object] | None = None
    if prefill_usage is not None and (prefill_usage.prompt_tokens or prefill_usage.cached_tokens):
        ctx_usage = {
            "prompt_tokens": int(prefill_usage.prompt_tokens),
            "completion_tokens": 0,
            "total_tokens": int(prefill_usage.prompt_tokens),
            "prompt_tokens_details": {
                "cached_tokens": int(prefill_usage.cached_tokens),
            },
        }

    raw_signed_bytes: bytes | None = (
        signed_handoff.SerializeToString() if signed_handoff.handoff_bytes else None
    )
    ctx_instance_id: str | None = kv.ctx_instance_id if kv.ctx_instance_id else None
    ctx_transfer_backend: str | None = kv.transfer_backend if kv.transfer_backend else None
    request_digest: bytes | None = bytes(kv.request_digest) if kv.request_digest else None
    digest_version: int | None = int(kv.digest_version) if kv.digest_version else None
    expires_after_ms: int | None = int(kv.expires_after_ms) if kv.expires_after_ms else None
    effective_max_tokens: int | None = (
        int(kv.effective_max_tokens.value) if kv.HasField("effective_max_tokens") else None
    )
    effective_max_tokens_clamped: bool | None = (
        bool(kv.effective_max_tokens.clamped) if kv.HasField("effective_max_tokens") else None
    )
    rendezvous_ticket: bytes | None = (
        kv.rendezvous_ticket.SerializeToString() if kv.HasField("rendezvous_ticket") else None
    )

    engine_state: bytes | None = bytes(kv.engine_state) if kv.engine_state else None
    attrs_dict: dict[str, str] = {}
    if engine_state is not None:
        attrs_dict[_ENGINE_STATE_ATTR_KEY] = base64.b64encode(engine_state).decode("ascii")
    if raw_signed_bytes is not None:
        attrs_dict[_SIGNED_HANDOFF_ATTR_KEY] = base64.b64encode(raw_signed_bytes).decode("ascii")
    extra_attrs: str | None = json.dumps(attrs_dict, separators=(",", ":")) if attrs_dict else None

    return _make_disagg_params(
        request_type="context_only",
        first_gen_tokens=first_gen_tokens,
        first_gen_log_probs=first_gen_log_probs,
        first_gen_logits=first_gen_logits,
        ctx_request_id=ctx_req_id,
        opaque_state=opaque_state,
        draft_tokens=draft_tokens,
        disagg_request_id=disagg_req_id,
        ctx_dp_rank=ctx_dp_rank,
        ctx_info_endpoint=ctx_endpoint,
        schedule_style=schedule_style,
        ctx_usage=ctx_usage,
        remote_tail_start=remote_tail_start,
        multimodal_positions=mm_positions,
        multimodal_lengths=mm_lengths,
        mrope_position_ids=mrope_ids,
        mrope_position_deltas=mrope_deltas,
        expanded_prompt_tokens=expanded_prompt_tokens,
        engine_state=engine_state,
        engine_handoff_attributes=extra_attrs,
        signed_handoff_bytes=raw_signed_bytes,
        ctx_instance_id=ctx_instance_id,
        transfer_backend=ctx_transfer_backend,
        request_digest=request_digest,
        digest_version=digest_version,
        expires_after_ms=expires_after_ms,
        effective_max_tokens=effective_max_tokens,
        effective_max_tokens_clamped=effective_max_tokens_clamped,
        rendezvous_ticket=rendezvous_ticket,
    )


def signed_handoff_to_http_dict(
    signed_handoff: ProtoMessage,
    fallback_request_id: int | None = None,
    *,
    prefill_usage: ProtoMessage | None = None,
) -> dict[str, object]:
    """Serialize unpacked SignedHandoff directly to the native 18-field HTTP JSON dict."""
    params = signed_handoff_to_disaggregated_params(
        signed_handoff,
        fallback_request_id=fallback_request_id,
        prefill_usage=prefill_usage,
    )
    encoded_opaque: str | None = None
    raw_opaque = getattr(params, "opaque_state", None)
    if raw_opaque is not None:
        encoded_opaque = base64.b64encode(bytes(raw_opaque)).decode("ascii")
    elif getattr(params, "encoded_opaque_state", None) is not None:
        encoded_opaque = str(getattr(params, "encoded_opaque_state"))

    serialized_logprobs: list[object] | None = None
    fg_lps = getattr(params, "first_gen_log_probs", None)
    if fg_lps is not None:
        serialized_logprobs = []
        for pos in fg_lps:
            if isinstance(pos, Mapping):
                serialized_logprobs.append(
                    [
                        {
                            "token_id": int(tid),
                            "logprob": float(getattr(lp, "logprob", lp)),
                            "rank": getattr(lp, "rank", None),
                        }
                        for tid, lp in pos.items()
                    ]
                )
            else:
                serialized_logprobs.append(float(pos))

    serialized_logits: list[dict[str, object]] | None = None
    fg_logits = getattr(params, "first_gen_logits", None)
    if fg_logits is not None:
        serialized_logits = []
        for tensor in fg_logits:
            dt, shape, raw = encode_tensor_raw(tensor)
            if dt == pb.common_pb2.DTYPE_BF16:
                to_fn = getattr(tensor, "to", None)
                if callable(to_fn) and str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
                    import torch

                    dt, shape, raw = encode_tensor_raw(to_fn(torch.float16))
                else:
                    raw = _bf16_bytes_to_fp16_bytes(raw)
                    dt = pb.common_pb2.DTYPE_F16
            dtype_name = wire_codec.DTYPE_INFO[dt][0]
            serialized_logits.append(
                {
                    "data": base64.b64encode(raw).decode("ascii"),
                    "shape": shape,
                    "dtype": dtype_name,
                }
            )

    style = getattr(params, "schedule_style", None)
    out: dict[str, object] = {
        "request_type": getattr(params, "request_type", None) or "context_only",
        "first_gen_tokens": getattr(params, "first_gen_tokens", None),
        "first_gen_log_probs": serialized_logprobs,
        "first_gen_logits": serialized_logits,
        "ctx_request_id": getattr(params, "ctx_request_id", None),
        "encoded_opaque_state": encoded_opaque,
        "draft_tokens": getattr(params, "draft_tokens", None),
        "disagg_request_id": getattr(params, "disagg_request_id", None),
        "ctx_dp_rank": getattr(params, "ctx_dp_rank", None),
        "ctx_info_endpoint": getattr(params, "ctx_info_endpoint", None),
        "schedule_style": int(style) if style is not None else None,
        "ctx_usage": getattr(params, "ctx_usage", None),
        "remote_tail_start": getattr(params, "remote_tail_start", None),
        "multimodal_positions": getattr(params, "multimodal_positions", None),
        "multimodal_lengths": getattr(params, "multimodal_lengths", None),
    }
    extra_attrs = getattr(params, "engine_handoff_attributes", None)
    if extra_attrs is not None:
        out["engine_handoff_attributes"] = extra_attrs
    return out


# ============================================================================
# Generation / Context direction: Native DisaggregatedParams -> Request.phase + DisaggParams
# ============================================================================


def _extract_opaque_bytes(disagg_params: object) -> bytes:
    raw = getattr(disagg_params, "opaque_state", None)
    if raw is not None:
        return bytes(raw)
    encoded = getattr(disagg_params, "encoded_opaque_state", None)
    if encoded:
        try:
            return base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError(
                f"disaggregated_params.encoded_opaque_state is not valid base64: {exc}"
            ) from None
    return b""


def _extract_engine_state(disagg_params: object, extra_attrs_json: str | None = None) -> bytes:
    raw = getattr(disagg_params, "engine_state", None)
    if raw:
        return bytes(raw)
    attrs_str = extra_attrs_json or getattr(disagg_params, "engine_handoff_attributes", None)
    if isinstance(attrs_str, str) and attrs_str:
        try:
            parsed = json.loads(attrs_str)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            for key in (_ENGINE_STATE_ATTR_KEY, _LEGACY_ENGINE_STATE_ATTR_KEY):
                b64_val = parsed.get(key)
                if isinstance(b64_val, str):
                    try:
                        return base64.b64decode(b64_val, validate=True)
                    except binascii.Error as exc:
                        raise ValueError(f"Invalid base64 {key}: {exc}") from None
    return b""


def _extract_signed_handoff(
    disagg_params: object, extra_attrs_json: str | None = None
) -> ProtoMessage | None:
    raw = getattr(disagg_params, "signed_handoff_bytes", None)
    raw_bytes: bytes | None = None
    if isinstance(raw, (bytes, bytearray, memoryview)) and raw:
        raw_bytes = bytes(raw)
    else:
        for attrs_str in (
            extra_attrs_json,
            getattr(disagg_params, "engine_handoff_attributes", None),
        ):
            if not isinstance(attrs_str, str) or not attrs_str:
                continue
            try:
                parsed = json.loads(attrs_str)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, Mapping):
                b64_val = parsed.get(_SIGNED_HANDOFF_ATTR_KEY)
                if isinstance(b64_val, str) and b64_val:
                    try:
                        raw_bytes = base64.b64decode(b64_val, validate=True)
                    except binascii.Error as exc:
                        raise ValueError(
                            f"Invalid base64 {_SIGNED_HANDOFF_ATTR_KEY}: {exc}"
                        ) from None
                    break
    if not raw_bytes:
        return None
    signed = pb.disagg_pb2.SignedHandoff()
    try:
        signed.ParseFromString(raw_bytes)
    except DecodeError as exc:
        raise ValueError(f"Invalid SignedHandoff bytes: {exc}") from exc
    if not signed.handoff_bytes:
        return None
    return signed


def _extract_prefill_usage(ctx_usage: object) -> ProtoMessage | None:
    if ctx_usage is None:
        return None
    model_dump = getattr(ctx_usage, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        data: dict[str, object] = dict(dumped) if isinstance(dumped, Mapping) else {}
    elif isinstance(ctx_usage, Mapping):
        data = dict(ctx_usage)
    else:
        return None
    prompt_tokens = int(data.get("prompt_tokens") or 0)  # type: ignore[arg-type]
    cached_tokens = int(data.get("cached_tokens") or 0)  # type: ignore[arg-type]
    details = data.get("prompt_tokens_details")
    if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
        cached_tokens = int(details["cached_tokens"])  # type: ignore[arg-type]
    if prompt_tokens == 0 and cached_tokens == 0:
        return None
    return pb.common_pb2.PrefillUsage(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
    )


def disaggregated_params_to_proto(
    disagg_params: object | None,
    server_role: object | None = None,
    *,
    transfer_backend: str = "",
    ctx_instance_id: str = "",
    extra_handoff_attributes: str | None = None,
) -> tuple[int, ProtoMessage | None]:
    """Convert native DisaggregatedParams (LLM or HTTP) to (Request.phase, request_pb2.DisaggParams | None).

    - AGGREGATED / context_and_generation -> (PHASE_AGGREGATED, None)
    - CONTEXT_ONLY -> (PHASE_CONTEXT_ONLY, DisaggParams(request_id, schedule_style))
      (schedule_style defaults to CONTEXT_FIRST if unspecified)
    - GENERATION_ONLY -> (PHASE_GENERATION_ONLY, DisaggParams(request_id, schedule_style,
      SignedHandoff, prefill_usage)). Preserves any carried SignedHandoff envelope verbatim
      (mac, key_id, raw handoff_bytes, ctx transfer_backend, request_digest, effective_max_tokens,
      rendezvous_ticket) and only uses ``transfer_backend`` as a fallback when ctx transfer_backend
      is empty.
    """
    if disagg_params is None:
        return pb.common_pb2.PHASE_AGGREGATED, None

    req_type = getattr(disagg_params, "request_type", None)
    if req_type is None and server_role is not None:
        role_name = str(getattr(server_role, "name", str(server_role))).upper()
        if role_name == "CONTEXT":
            req_type = "context_only"
        elif role_name == "GENERATION":
            req_type = "generation_only"
        else:
            req_type = "context_and_generation"
    req_type_norm = str(req_type or "context_and_generation").lower()

    if req_type_norm == "context_and_generation":
        return pb.common_pb2.PHASE_AGGREGATED, None

    disagg_id = getattr(disagg_params, "disagg_request_id", None)
    ctx_req_id = getattr(disagg_params, "ctx_request_id", None)
    effective_id = disagg_id if disagg_id is not None else ctx_req_id

    raw_style = getattr(disagg_params, "schedule_style", None)
    proto_style = native_schedule_style_to_proto(raw_style)

    if req_type_norm == "context_only":
        if proto_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
            proto_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        dp = pb.request_pb2.DisaggParams(schedule_style=proto_style)
        if effective_id is not None:
            dp.request_id = int(effective_id)
        return pb.common_pb2.PHASE_CONTEXT_ONLY, dp

    if req_type_norm != "generation_only":
        raise ValueError(
            f"Unknown disaggregated_params.request_type={req_type!r}; "
            "expected 'context_only', 'generation_only', or 'context_and_generation'"
        )

    orig_signed = _extract_signed_handoff(disagg_params, extra_handoff_attributes)
    if orig_signed is not None:
        orig_kv = pb.disagg_pb2.KvHandoff()
        try:
            orig_kv.ParseFromString(orig_signed.handoff_bytes)
        except DecodeError as exc:
            raise ValueError(f"Invalid KvHandoff bytes inside SignedHandoff: {exc}") from exc
        if effective_id is None and orig_kv.disagg_request_id:
            effective_id = int(orig_kv.disagg_request_id)
        if raw_style is None and orig_kv.schedule_style != pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
            proto_style = int(orig_kv.schedule_style)
        if proto_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
            proto_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        signed = orig_signed
    else:
        if proto_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
            proto_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST

        kv = pb.disagg_pb2.KvHandoff(
            schedule_style=proto_style,
        )
        if effective_id is not None:
            kv.disagg_request_id = int(effective_id)
        eff_ctx_instance_id = getattr(disagg_params, "ctx_instance_id", None) or ctx_instance_id
        if eff_ctx_instance_id:
            kv.ctx_instance_id = str(eff_ctx_instance_id)
        if ctx_req_id is not None:
            kv.ctx_engine_request_id = int(ctx_req_id)
        ctx_dp_rank = getattr(disagg_params, "ctx_dp_rank", None)
        if ctx_dp_rank is not None:
            kv.ctx_dp_rank = int(ctx_dp_rank)
        ctx_endpoint = getattr(disagg_params, "ctx_info_endpoint", None)
        if ctx_endpoint:
            kv.ctx_endpoint = str(ctx_endpoint)
        ctx_tb = getattr(disagg_params, "transfer_backend", None) or ""
        if ctx_tb:
            kv.transfer_backend = str(ctx_tb)
        elif transfer_backend:
            kv.transfer_backend = transfer_backend
        opaque = _extract_opaque_bytes(disagg_params)
        if opaque:
            kv.opaque_state = opaque

        first_gen_tokens = getattr(disagg_params, "first_gen_tokens", None)
        if first_gen_tokens:
            kv.first_gen_tokens.extend(int(t) for t in first_gen_tokens)

        first_gen_log_probs = getattr(disagg_params, "first_gen_log_probs", None)
        if first_gen_log_probs:
            kv.first_gen_logprobs.extend(
                _native_first_gen_logprobs_to_proto(first_gen_log_probs, first_gen_tokens)
            )

        first_gen_logits = getattr(disagg_params, "first_gen_logits", None)
        if first_gen_logits:
            for tensor in first_gen_logits:
                kv.first_gen_logits.append(_native_tensor_to_inline_proto(tensor))

        draft_tokens = getattr(disagg_params, "draft_tokens", None)
        if draft_tokens:
            kv.draft_tokens.extend(int(t) for t in draft_tokens)

        remote_tail_start = getattr(disagg_params, "remote_tail_start", None)
        if remote_tail_start is not None:
            kv.remote_tail_start = int(remote_tail_start)

        mm_positions = getattr(disagg_params, "multimodal_positions", None)
        mm_lengths = getattr(disagg_params, "multimodal_lengths", None)
        valid_mm_spans = bool(mm_positions and mm_lengths and len(mm_positions) == len(mm_lengths))
        mrope_ids = getattr(disagg_params, "mrope_position_ids", None)
        mrope_deltas = getattr(disagg_params, "mrope_position_deltas", None)
        if valid_mm_spans or mrope_ids is not None or mrope_deltas is not None:
            mm_ho = pb.disagg_pb2.MultimodalHandoff()
            if valid_mm_spans:
                mm_ho.positions.extend(int(p) for p in mm_positions)
                mm_ho.lengths.extend(int(length) for length in mm_lengths)
            if mrope_ids is not None:
                mm_ho.mrope_position_ids.CopyFrom(_native_tensor_to_inline_proto(mrope_ids))
            if mrope_deltas is not None:
                mm_ho.mrope_position_deltas.CopyFrom(_native_tensor_to_inline_proto(mrope_deltas))
            kv.multimodal.CopyFrom(mm_ho)

        expanded_prompt = getattr(disagg_params, "expanded_prompt_tokens", None)
        if expanded_prompt:
            kv.expanded_prompt_tokens.tokens.extend(int(t) for t in expanded_prompt)

        request_digest = getattr(disagg_params, "request_digest", None)
        if isinstance(request_digest, (bytes, bytearray, memoryview)) and request_digest:
            kv.request_digest = bytes(request_digest)
        digest_version = getattr(disagg_params, "digest_version", None)
        if digest_version is not None and int(digest_version) > 0:
            kv.digest_version = int(digest_version)
        expires_after_ms = getattr(disagg_params, "expires_after_ms", None)
        if expires_after_ms is not None and int(expires_after_ms) > 0:
            kv.expires_after_ms = int(expires_after_ms)
        eff_max_tok = getattr(disagg_params, "effective_max_tokens", None)
        if eff_max_tok is not None:
            if isinstance(eff_max_tok, pb.disagg_pb2.EffectiveMaxTokens):
                kv.effective_max_tokens.CopyFrom(eff_max_tok)
            elif isinstance(eff_max_tok, Mapping):
                kv.effective_max_tokens.value = int(eff_max_tok.get("value", 0))  # type: ignore[arg-type]
                kv.effective_max_tokens.clamped = bool(eff_max_tok.get("clamped", False))
            else:
                kv.effective_max_tokens.value = int(eff_max_tok)
                kv.effective_max_tokens.clamped = bool(
                    getattr(disagg_params, "effective_max_tokens_clamped", False)
                )
        rticket = getattr(disagg_params, "rendezvous_ticket", None)
        if rticket is not None:
            if isinstance(rticket, pb.disagg_pb2.RendezvousTicket):
                kv.rendezvous_ticket.CopyFrom(rticket)
            elif isinstance(rticket, (bytes, bytearray, memoryview)) and rticket:
                try:
                    kv.rendezvous_ticket.ParseFromString(bytes(rticket))
                except DecodeError as exc:
                    raise ValueError(f"Invalid rendezvous_ticket bytes: {exc}") from exc

        engine_state = _extract_engine_state(disagg_params, extra_handoff_attributes)
        if engine_state:
            kv.engine_state = engine_state

        signed = wire_codec.sign_handoff(kv, key=None, key_id="")

    dp = pb.request_pb2.DisaggParams(
        schedule_style=proto_style,
        handoff=signed,
    )
    if effective_id is not None:
        dp.request_id = int(effective_id)
    prefill_usage = _extract_prefill_usage(getattr(disagg_params, "ctx_usage", None))
    if prefill_usage is not None:
        dp.prefill_usage.CopyFrom(prefill_usage)

    return pb.common_pb2.PHASE_GENERATION_ONLY, dp
