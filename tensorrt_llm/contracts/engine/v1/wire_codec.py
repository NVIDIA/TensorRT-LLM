# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame encoder/decoder, TensorRef/SHM/CUDA_IPC helpers, and TLV/HMAC helpers for trtllm.engine.v1.

Pure-Python + stdlib/array/memoryview helpers shared by both gRPC and ZMQ transports.
"""

from __future__ import annotations

import array
import contextlib
import dataclasses
import errno
import hashlib
import hmac
import json
import math
import mmap
import os
import re
import stat
import struct
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Mapping, Sequence, TypeVar

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.logger import logger

from . import _native
from . import bindings as pb

_MsgT = TypeVar("_MsgT", bound=ProtoMessage)

_SHM_SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHM_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SHM_PREFIX_LOCAL = threading.local()
_CUDA_IPC_HANDLE_BYTES = 64

# RowFlag bit constants matching common.proto RowFlag
ROW_FLAG_NONE = 0
ROW_FLAG_FIRST_ROW = 1
ROW_FLAG_SEQ_FINAL = 2
ROW_FLAG_REQUEST_DONE = 4
ROW_FLAG_HAS_EXTRA = 8
ROW_FLAG_HAS_LOGPROBS = 16
ROW_FLAG_OMIT_FIRST_LOGPROB = 32
ROW_FLAG_HAS_CUM_LOGPROB = 64

NO_STOP_INDEX = -1
NO_REPLACE_FROM = 0xFFFFFFFF
NO_EXTRA_INDEX = 0xFFFFFFFF

_IS_LITTLE_ENDIAN = sys.byteorder == "little"

# Mapping between common.proto DType and (struct_fmt / numpy_dtype_name / torch_dtype_name / itemsize)
DTYPE_INFO: dict[int, tuple[str, str, int]] = {
    pb.common_pb2.DTYPE_F32: ("float32", "float32", 4),
    pb.common_pb2.DTYPE_F16: ("float16", "float16", 2),
    pb.common_pb2.DTYPE_BF16: ("bfloat16", "bfloat16", 2),
    pb.common_pb2.DTYPE_FP8_E4M3: ("float8_e4m3fn", "float8_e4m3fn", 1),
    pb.common_pb2.DTYPE_I64: ("int64", "int64", 8),
    pb.common_pb2.DTYPE_I32: ("int32", "int32", 4),
    pb.common_pb2.DTYPE_I16: ("int16", "int16", 2),
    pb.common_pb2.DTYPE_I8: ("int8", "int8", 1),
    pb.common_pb2.DTYPE_U8: ("uint8", "uint8", 1),
    pb.common_pb2.DTYPE_BOOL: ("bool", "bool", 1),
    pb.common_pb2.DTYPE_F64: ("float64", "float64", 8),
}
_NAME_TO_DTYPE: dict[str, int] = {
    "float32": pb.common_pb2.DTYPE_F32,
    "torch.float32": pb.common_pb2.DTYPE_F32,
    "float16": pb.common_pb2.DTYPE_F16,
    "torch.float16": pb.common_pb2.DTYPE_F16,
    "bfloat16": pb.common_pb2.DTYPE_BF16,
    "torch.bfloat16": pb.common_pb2.DTYPE_BF16,
    "float8_e4m3fn": pb.common_pb2.DTYPE_FP8_E4M3,
    "torch.float8_e4m3fn": pb.common_pb2.DTYPE_FP8_E4M3,
    "int64": pb.common_pb2.DTYPE_I64,
    "torch.int64": pb.common_pb2.DTYPE_I64,
    "int32": pb.common_pb2.DTYPE_I32,
    "torch.int32": pb.common_pb2.DTYPE_I32,
    "int16": pb.common_pb2.DTYPE_I16,
    "torch.int16": pb.common_pb2.DTYPE_I16,
    "int8": pb.common_pb2.DTYPE_I8,
    "torch.int8": pb.common_pb2.DTYPE_I8,
    "uint8": pb.common_pb2.DTYPE_U8,
    "torch.uint8": pb.common_pb2.DTYPE_U8,
    "bool": pb.common_pb2.DTYPE_BOOL,
    "torch.bool": pb.common_pb2.DTYPE_BOOL,
    "float64": pb.common_pb2.DTYPE_F64,
    "torch.float64": pb.common_pb2.DTYPE_F64,
}


def _pack_array(typecode: str, values: Sequence[int | float]) -> bytes:
    arr = array.array(typecode, values)
    if not _IS_LITTLE_ENDIAN and arr.itemsize > 1:
        arr.byteswap()
    return arr.tobytes()


def _unpack_col(raw: bytes, fmt_char: str, expected_count: int, col_name: str) -> list[int | float]:
    itemsize = struct.calcsize(f"<{fmt_char}")
    expected_bytes = expected_count * itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Frame column {col_name!r} byte length {len(raw)} != expected {expected_bytes} "
            f"(count={expected_count}, itemsize={itemsize})"
        )
    if expected_count == 0:
        return []
    if _IS_LITTLE_ENDIAN:
        return memoryview(raw).cast(fmt_char).tolist()
    return list(struct.unpack(f"<{expected_count}{fmt_char}", raw))


@dataclasses.dataclass(slots=True)
class FrameRow:
    """One decoded or to-be-encoded output row in a columnar Frame."""

    handle: int
    tokens: list[int]
    finish: int = 0
    row_flags: int = 0
    seq: int = 0
    stop_index: int = NO_STOP_INDEX
    replace_from: int = NO_REPLACE_FROM
    cum_logprob: float | None = None
    decoding_iter: int = 0
    cached_tokens: int = 0
    # Per-token logprobs aligned with `tokens` (optional)
    lp_sampled: list[float] | None = None
    lp_rank: list[int] | None = None
    # Per-token top-k list: list[list[tuple[int, float]]] aligned with `tokens`
    lp_topk: list[list[tuple[int, float]]] | None = None
    # output_pb2.RowExtra, its serialized bytes, or None
    extra: ProtoMessage | bytes | bytearray | memoryview | None = None
    # Average decoded tokens per iteration so far (optional; NaN when omitted)
    avg_decoded_tokens_per_iter: float | None = None


def encode_frame(
    rows: Sequence[FrameRow],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    iteration_stats: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    lora_set_changed: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    backend: str | None = None,
) -> ProtoMessage:
    """Encode a sequence of FrameRow objects into a columnar output_pb2.Frame.

    ``backend`` selects the codec implementation (``'auto'``, ``'cpp'``, or ``'python'``).
    """
    native = _native.resolve(backend)
    if native is not None:
        return pb.output_pb2.Frame.FromString(
            native.encode_frame(
                rows,
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                emit_time_ns=emit_time_ns,
                acks=acks,
                iteration_stats=iteration_stats,
                lora_set_changed=lora_set_changed,
            )
        )
    return _encode_frame_python(
        rows,
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last,
        emit_time_ns=emit_time_ns,
        acks=acks,
        iteration_stats=iteration_stats,
        lora_set_changed=lora_set_changed,
    )


def _encode_frame_python(
    rows: Sequence[FrameRow],
    *,
    frame_seq: int,
    iter_first: int,
    iter_last: int,
    emit_time_ns: int,
    acks: Sequence[ProtoMessage | bytes | bytearray | memoryview],
    iteration_stats: Sequence[ProtoMessage | bytes | bytearray | memoryview],
    lora_set_changed: Sequence[ProtoMessage | bytes | bytearray | memoryview],
) -> ProtoMessage:
    n = len(rows)
    frame = pb.output_pb2.Frame(
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last or iter_first,
        emit_time_ns=emit_time_ns,
        n_rows=n,
    )
    if acks:
        frame.acks.extend(_coerce_message(pb.common_pb2.SubmitAck, a) for a in acks)
    if iteration_stats:
        frame.iteration_stats.extend(
            _coerce_message(pb.stats_pb2.IterationStats, s) for s in iteration_stats
        )
    if lora_set_changed:
        frame.lora_set_changed.extend(
            _coerce_message(pb.common_pb2.LoraSetChanged, item) for item in lora_set_changed
        )

    if n == 0:
        return frame

    handles: list[int] = []
    seqs: list[int] = []
    token_offsets: list[int] = [0]
    all_tokens: list[int] = []
    finishes: list[int] = []
    row_flags: list[int] = []
    stop_indices: list[int] = []
    replace_froms: list[int] = []
    cum_logprobs: list[float] = []
    decoding_iters: list[int] = []
    cached_tokens: list[int] = []
    avg_decoded_tokens_per_iters: list[float] = []
    extra_indices: list[int] = []
    extras: list[ProtoMessage | bytes | bytearray | memoryview] = []

    need_seq = False
    need_stop_index = False
    need_replace_from = False
    need_cum_logprob = False
    need_decoding_iter = False
    need_cached_tokens = False
    need_avg_decoded_tokens_per_iter = False
    need_lp_sampled = False
    need_lp_rank = False
    need_lp_topk = False

    for r in rows:
        if r.seq != 0:
            need_seq = True
        if r.stop_index != NO_STOP_INDEX:
            need_stop_index = True
        if r.replace_from != NO_REPLACE_FROM:
            need_replace_from = True
        if r.cum_logprob is not None:
            need_cum_logprob = True
        if r.decoding_iter != 0:
            need_decoding_iter = True
        if r.cached_tokens != 0:
            need_cached_tokens = True
        if r.avg_decoded_tokens_per_iter is not None:
            need_avg_decoded_tokens_per_iter = True
        if r.lp_sampled is not None:
            need_lp_sampled = True
        if r.lp_rank is not None:
            need_lp_rank = True
        if r.lp_topk is not None:
            need_lp_topk = True

    lp_sampled_all: list[float] = []
    lp_rank_all: list[int] = []
    lp_topk_offsets: list[int] = [0]
    lp_topk_ids: list[int] = []
    lp_topk_lps: list[float] = []

    for r in rows:
        handles.append(r.handle)
        seqs.append(r.seq)
        all_tokens.extend(r.tokens)
        token_offsets.append(len(all_tokens))
        finishes.append(r.finish)
        flags = r.row_flags
        if r.extra is not None:
            flags |= ROW_FLAG_HAS_EXTRA
            extra_indices.append(len(extras))
            extras.append(r.extra)
        else:
            flags &= ~ROW_FLAG_HAS_EXTRA
            extra_indices.append(NO_EXTRA_INDEX)
        if r.lp_sampled is not None:
            flags |= ROW_FLAG_HAS_LOGPROBS
        else:
            flags &= ~ROW_FLAG_HAS_LOGPROBS
        if r.cum_logprob is not None:
            flags |= ROW_FLAG_HAS_CUM_LOGPROB
        else:
            flags &= ~ROW_FLAG_HAS_CUM_LOGPROB
        row_flags.append(flags)
        stop_indices.append(r.stop_index)
        replace_froms.append(r.replace_from)
        cum_logprobs.append(float("nan") if r.cum_logprob is None else float(r.cum_logprob))
        decoding_iters.append(r.decoding_iter)
        cached_tokens.append(r.cached_tokens)
        avg_decoded_tokens_per_iters.append(
            math.nan
            if r.avg_decoded_tokens_per_iter is None
            else float(r.avg_decoded_tokens_per_iter)
        )

        nt = len(r.tokens)
        if need_lp_sampled:
            if r.lp_sampled is not None:
                if len(r.lp_sampled) != nt:
                    raise ValueError(f"lp_sampled length {len(r.lp_sampled)} != tokens {nt}")
                lp_sampled_all.extend(r.lp_sampled)
            else:
                lp_sampled_all.extend([float("nan")] * nt)
        if need_lp_rank:
            if r.lp_rank is not None:
                if len(r.lp_rank) != nt:
                    raise ValueError(f"lp_rank length {len(r.lp_rank)} != tokens {nt}")
                lp_rank_all.extend(r.lp_rank)
            else:
                lp_rank_all.extend([0] * nt)
        if need_lp_topk:
            if r.lp_topk is not None:
                if len(r.lp_topk) != nt:
                    raise ValueError(f"lp_topk length {len(r.lp_topk)} != tokens {nt}")
                for cand_list in r.lp_topk:
                    for cid, clp in cand_list:
                        lp_topk_ids.append(int(cid))
                        lp_topk_lps.append(float(clp))
                    lp_topk_offsets.append(len(lp_topk_ids))
            else:
                for _ in range(nt):
                    lp_topk_offsets.append(len(lp_topk_ids))

    frame.handle = _pack_array("Q", handles)
    if need_seq:
        frame.seq = _pack_array("I", seqs)
    frame.token_offsets = _pack_array("I", token_offsets)
    if all_tokens:
        frame.tokens = _pack_array("i", all_tokens)
    frame.finish = _pack_array("B", finishes)
    frame.row_flags = _pack_array("H", row_flags)
    if need_stop_index:
        frame.stop_index = _pack_array("i", stop_indices)
    if need_replace_from:
        frame.replace_from = _pack_array("I", replace_froms)
    if need_cum_logprob:
        frame.cum_logprob = _pack_array("d", cum_logprobs)
    if need_decoding_iter:
        frame.decoding_iter = _pack_array("I", decoding_iters)
    if need_cached_tokens:
        frame.cached_tokens = _pack_array("I", cached_tokens)
    if extras:
        frame.extra_index = _pack_array("I", extra_indices)
        frame.extras.extend(_coerce_message(pb.output_pb2.RowExtra, e) for e in extras)
    if need_avg_decoded_tokens_per_iter:
        frame.avg_decoded_tokens_per_iter = _pack_array("f", avg_decoded_tokens_per_iters)

    total_tokens = len(all_tokens)
    if total_tokens > 0:
        if need_lp_sampled:
            frame.lp_sampled = _pack_array("f", lp_sampled_all)
        if need_lp_rank:
            frame.lp_rank = _pack_array("I", lp_rank_all)
        if need_lp_topk:
            frame.lp_topk_offsets = _pack_array("I", lp_topk_offsets)
            if lp_topk_ids:
                frame.lp_topk_ids = _pack_array("i", lp_topk_ids)
                frame.lp_topk_logprobs = _pack_array("f", lp_topk_lps)

    return frame


def decode_frame(frame: ProtoMessage, *, backend: str | None = None) -> list[FrameRow]:
    """Decode a columnar output_pb2.Frame into FrameRow objects with strict CSR validation.

    ``backend`` selects the codec implementation (``'auto'``, ``'cpp'``, or ``'python'``).
    """
    native = _native.resolve(backend)
    if native is not None:
        _, rows = native.decode_frame(frame.SerializeToString(), FrameRow)
        return _parse_row_extras(rows)
    return _decode_frame_python(frame)


def _parse_row_extras(rows: list[FrameRow]) -> list[FrameRow]:
    """Turn the serialized RowExtra the native decoder leaves on rows into messages."""
    for row in rows:
        if row.extra is not None:
            row.extra = pb.output_pb2.RowExtra.FromString(row.extra)
    return rows


def _decode_frame_python(frame: ProtoMessage) -> list[FrameRow]:
    n = int(frame.n_rows)
    if n == 0:
        if len(frame.extras) > 0:
            raise ValueError(
                f"Frame has unreferenced extras: referenced 0 != len(extras) {len(frame.extras)}"
            )
        return []

    handles = _unpack_col(frame.handle, "Q", n, "handle")
    seqs = _unpack_col(frame.seq, "I", n, "seq") if frame.seq else [0] * n
    token_offsets = _unpack_col(frame.token_offsets, "I", n + 1, "token_offsets")
    if token_offsets[0] != 0:
        raise ValueError(f"token_offsets[0]={token_offsets[0]} != 0")
    for i in range(n):
        if token_offsets[i] > token_offsets[i + 1]:
            raise ValueError(
                f"token_offsets not monotonic at {i}: {token_offsets[i]} > {token_offsets[i + 1]}"
            )
    total_tokens = token_offsets[-1]
    all_tokens = _unpack_col(frame.tokens, "i", total_tokens, "tokens") if total_tokens > 0 else []
    if total_tokens == 0 and frame.tokens:
        raise ValueError(f"tokens column non-empty ({len(frame.tokens)}B) when total_tokens==0")

    finishes = _unpack_col(frame.finish, "B", n, "finish")
    row_flags = _unpack_col(frame.row_flags, "H", n, "row_flags")
    stop_indices = (
        _unpack_col(frame.stop_index, "i", n, "stop_index")
        if frame.stop_index
        else [NO_STOP_INDEX] * n
    )
    replace_froms = (
        _unpack_col(frame.replace_from, "I", n, "replace_from")
        if frame.replace_from
        else [NO_REPLACE_FROM] * n
    )
    cum_logprobs = (
        _unpack_col(frame.cum_logprob, "d", n, "cum_logprob") if frame.cum_logprob else None
    )
    decoding_iters = (
        _unpack_col(frame.decoding_iter, "I", n, "decoding_iter")
        if frame.decoding_iter
        else [0] * n
    )
    cached_tokens = (
        _unpack_col(frame.cached_tokens, "I", n, "cached_tokens")
        if frame.cached_tokens
        else [0] * n
    )

    extra_indices = (
        _unpack_col(frame.extra_index, "I", n, "extra_index") if frame.extra_index else None
    )
    avg_decoded_tokens_per_iters = (
        _unpack_col(frame.avg_decoded_tokens_per_iter, "f", n, "avg_decoded_tokens_per_iter")
        if frame.avg_decoded_tokens_per_iter
        else None
    )
    num_extras = len(frame.extras)

    lp_sampled_all = (
        _unpack_col(frame.lp_sampled, "f", total_tokens, "lp_sampled")
        if (frame.lp_sampled and total_tokens > 0)
        else None
    )
    lp_rank_all = (
        _unpack_col(frame.lp_rank, "I", total_tokens, "lp_rank")
        if (frame.lp_rank and total_tokens > 0)
        else None
    )
    lp_topk_offsets = (
        _unpack_col(frame.lp_topk_offsets, "I", total_tokens + 1, "lp_topk_offsets")
        if (frame.lp_topk_offsets and total_tokens > 0)
        else None
    )
    lp_topk_ids = None
    lp_topk_lps = None
    if lp_topk_offsets is not None:
        if lp_topk_offsets[0] != 0:
            raise ValueError(f"lp_topk_offsets[0]={lp_topk_offsets[0]} != 0")
        for i in range(total_tokens):
            if lp_topk_offsets[i] > lp_topk_offsets[i + 1]:
                raise ValueError(f"lp_topk_offsets not monotonic at {i}")
        total_cands = lp_topk_offsets[-1]
        lp_topk_ids = _unpack_col(frame.lp_topk_ids, "i", total_cands, "lp_topk_ids")
        lp_topk_lps = _unpack_col(frame.lp_topk_logprobs, "f", total_cands, "lp_topk_logprobs")

    seen_extra_indices: set[int] = set()
    rows: list[FrameRow] = []
    for i in range(n):
        t0, t1 = token_offsets[i], token_offsets[i + 1]
        toks = all_tokens[t0:t1]
        flags = row_flags[i]
        extra_obj = None
        if flags & ROW_FLAG_HAS_EXTRA:
            if extra_indices is None:
                raise ValueError(f"Row {i} sets HAS_EXTRA but extra_index column is absent")
            eidx = extra_indices[i]
            if eidx >= num_extras:
                raise ValueError(f"Row {i} extra_index {eidx} >= len(extras) {num_extras}")
            if eidx in seen_extra_indices:
                raise ValueError(f"Row {i} duplicates extra_index {eidx}")
            seen_extra_indices.add(eidx)
            extra_obj = frame.extras[eidx]

        has_cum_logprob = bool(flags & ROW_FLAG_HAS_CUM_LOGPROB)
        clp = None
        if has_cum_logprob:
            if cum_logprobs is None:
                raise ValueError(f"Row {i} sets HAS_CUM_LOGPROB but cum_logprob column is absent")
            clp = cum_logprobs[i]

        avg_dec = None
        if avg_decoded_tokens_per_iters is not None:
            v = avg_decoded_tokens_per_iters[i]
            if not math.isnan(v):
                avg_dec = v

        has_logprobs = bool(flags & ROW_FLAG_HAS_LOGPROBS)
        row_lp_sampled = None
        row_lp_rank = None
        row_lp_topk = None
        if has_logprobs and t1 > t0:
            if lp_sampled_all is None:
                raise ValueError(
                    f"Row {i} sets HAS_LOGPROBS with {t1 - t0} tokens but lp_sampled column is absent"
                )
            row_lp_sampled = lp_sampled_all[t0:t1]
            if lp_rank_all is not None:
                row_lp_rank = lp_rank_all[t0:t1]
            if lp_topk_offsets is not None and lp_topk_ids is not None and lp_topk_lps is not None:
                row_lp_topk = [
                    [
                        (lp_topk_ids[ci], lp_topk_lps[ci])
                        for ci in range(lp_topk_offsets[ti], lp_topk_offsets[ti + 1])
                    ]
                    for ti in range(t0, t1)
                ]

        rows.append(
            FrameRow(
                handle=handles[i],
                seq=seqs[i],
                tokens=toks,
                finish=finishes[i],
                row_flags=flags,
                stop_index=stop_indices[i],
                replace_from=replace_froms[i],
                cum_logprob=clp,
                decoding_iter=decoding_iters[i],
                cached_tokens=cached_tokens[i],
                lp_sampled=row_lp_sampled,
                lp_rank=row_lp_rank,
                lp_topk=row_lp_topk,
                extra=extra_obj,
                avg_decoded_tokens_per_iter=avg_dec,
            )
        )
    if len(seen_extra_indices) != num_extras:
        raise ValueError(
            f"Frame has unreferenced extras: referenced {len(seen_extra_indices)} != len(extras) {num_extras}"
        )
    return rows


# ============================================================================
# Serialized Frame / ServerMessage / ClientMessage helpers
# ============================================================================


@dataclasses.dataclass(slots=True)
class DecodedFrame:
    """A Frame decoded from its serialized bytes."""

    frame_seq: int
    iter_first: int
    iter_last: int
    emit_time_ns: int
    rows: list[FrameRow]
    acks: list[ProtoMessage]
    iteration_stats: list[ProtoMessage]
    lora_set_changed: list[ProtoMessage]


@dataclasses.dataclass(slots=True)
class ClientMessageView:
    """The fields of a ClientMessage that the engine reads, by payload ``kind``.

    ``kind`` is ``"submit_batch"``, ``"cancel_batch"``, ``"progress"``, ``"open"`` or
    None when no payload is set.
    """

    kind: str | None
    consumed_frame_seq: int = 0
    requests: list[ProtoMessage] = dataclasses.field(default_factory=list)
    cancels: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    cancel_all: bool = False
    cancel_all_reason: int = 0
    open: ProtoMessage | None = None


_SERVER_PAYLOAD_TYPES: dict[str, type[ProtoMessage]] = {
    "accepted": pb.session_pb2.SessionAccepted,
    "submit_ack": pb.common_pb2.SubmitAck,
    "notice": pb.session_pb2.SessionNotice,
    "iteration_stats": pb.stats_pb2.IterationStats,
    "lora_set_changed": pb.common_pb2.LoraSetChanged,
}


def _parse_message(message_type: type[_MsgT], data: bytes | bytearray | memoryview) -> _MsgT:
    raw = data if isinstance(data, bytes) else bytes(data)
    msg = message_type()
    try:
        msg.ParseFromString(raw)
    except DecodeError as exc:
        raise ValueError(f"malformed {message_type.DESCRIPTOR.name}: {exc}") from exc
    return msg


def _coerce_message(
    message_type: type[_MsgT],
    item: ProtoMessage | bytes | bytearray | memoryview,
) -> ProtoMessage:
    if isinstance(item, (bytes, bytearray, memoryview)):
        return _parse_message(message_type, item)
    return item


def _decoded_frame_from_native(
    decoded: tuple[tuple[object, ...], list[FrameRow]],
) -> DecodedFrame:
    header, rows = decoded
    frame_seq, iter_first, iter_last, emit_time_ns, _, acks, stats, lora = header
    return DecodedFrame(
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last,
        emit_time_ns=emit_time_ns,
        rows=_parse_row_extras(rows),
        acks=[pb.common_pb2.SubmitAck.FromString(b) for b in acks],
        iteration_stats=[pb.stats_pb2.IterationStats.FromString(b) for b in stats],
        lora_set_changed=[pb.common_pb2.LoraSetChanged.FromString(b) for b in lora],
    )


def _decoded_frame_from_message(frame: ProtoMessage) -> DecodedFrame:
    return DecodedFrame(
        frame_seq=frame.frame_seq,
        iter_first=frame.iter_first,
        iter_last=frame.iter_last,
        emit_time_ns=frame.emit_time_ns,
        rows=_decode_frame_python(frame),
        acks=list(frame.acks),
        iteration_stats=list(frame.iteration_stats),
        lora_set_changed=list(frame.lora_set_changed),
    )


def encode_frame_bytes(
    rows: Sequence[FrameRow],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    iteration_stats: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    lora_set_changed: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
    server_message: bool = False,
    backend: str | None = None,
) -> bytes:
    """``encode_frame(...)`` serialized, wrapped in ServerMessage{frame} when ``server_message``."""
    kwargs = dict(
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last,
        emit_time_ns=emit_time_ns,
        acks=acks,
        iteration_stats=iteration_stats,
        lora_set_changed=lora_set_changed,
    )
    native = _native.resolve(backend)
    if native is not None:
        return native.encode_frame(rows, server_message=server_message, **kwargs)
    frame = _encode_frame_python(rows, **kwargs)
    if server_message:
        return pb.session_pb2.ServerMessage(frame=frame).SerializeToString()
    return frame.SerializeToString()


def decode_frame_bytes(data: bytes, *, backend: str | None = None) -> DecodedFrame:
    """Decode serialized Frame bytes. Raises ValueError on malformed bytes or columns."""
    native = _native.resolve(backend)
    if native is not None:
        return _decoded_frame_from_native(native.decode_frame(data, FrameRow))
    return _decoded_frame_from_message(_parse_message(pb.output_pb2.Frame, data))


def parse_server_message(
    data: bytes, *, backend: str | None = None
) -> tuple[str | None, DecodedFrame | ProtoMessage | None]:
    """Parse ServerMessage bytes into ``(kind, payload)``.

    ``kind`` names the oneof payload (None when unset); a frame payload is a
    DecodedFrame, any other payload its message. Raises ValueError on malformed bytes.
    """
    native = _native.resolve(backend)
    if native is not None:
        kind, payload = native.parse_server_message(data, FrameRow)
        if kind is None:
            return None, None
        if kind == "frame":
            return kind, _decoded_frame_from_native(payload)
        return kind, _SERVER_PAYLOAD_TYPES[kind].FromString(payload)
    message = _parse_message(pb.session_pb2.ServerMessage, data)
    kind = message.WhichOneof("payload")
    if kind is None:
        return None, None
    if kind == "frame":
        return kind, _decoded_frame_from_message(message.frame)
    return kind, getattr(message, kind)


def parse_client_message(data: bytes, *, backend: str | None = None) -> ClientMessageView:
    """Parse and validate ClientMessage bytes. Raises ValueError on malformed bytes.

    The native parser hands each Request back as bytes that are parsed again here,
    which is slower than protobuf's own parser, so ``auto`` uses Python.
    """
    native = _native.resolve(backend, auto_native=False)
    if native is not None:
        parsed = native.parse_client_message(data)
        kind = parsed[0]
        if kind == "submit_batch":
            return ClientMessageView(
                kind=kind,
                consumed_frame_seq=parsed[1],
                requests=[pb.request_pb2.Request.FromString(b) for b in parsed[2]],
            )
        if kind == "cancel_batch":
            return ClientMessageView(
                kind=kind,
                consumed_frame_seq=parsed[1],
                cancel_all=parsed[2],
                cancel_all_reason=parsed[3],
                cancels=list(parsed[4]),
            )
        if kind == "progress":
            return ClientMessageView(kind=kind, consumed_frame_seq=parsed[1])
        if kind == "open":
            return ClientMessageView(
                kind=kind, open=pb.session_pb2.SessionOpen.FromString(parsed[1])
            )
        return ClientMessageView(kind=None)
    message = _parse_message(pb.session_pb2.ClientMessage, data)
    kind = message.WhichOneof("payload")
    if kind == "submit_batch":
        batch = message.submit_batch
        return ClientMessageView(
            kind=kind,
            consumed_frame_seq=batch.consumed_frame_seq,
            requests=list(batch.requests),
        )
    if kind == "cancel_batch":
        batch = message.cancel_batch
        return ClientMessageView(
            kind=kind,
            consumed_frame_seq=batch.consumed_frame_seq,
            cancel_all=batch.all,
            cancel_all_reason=batch.all_reason,
            cancels=[(item.handle, item.reason) for item in batch.cancels],
        )
    if kind == "progress":
        return ClientMessageView(kind=kind, consumed_frame_seq=message.progress.consumed_frame_seq)
    if kind == "open":
        return ClientMessageView(kind=kind, open=message.open)
    return ClientMessageView(kind=None)


def encode_submit_batch(
    requests: Sequence[ProtoMessage | bytes | bytearray | memoryview],
    *,
    consumed_frame_seq: int = 0,
    backend: str | None = None,
) -> bytes:
    """Serialized ClientMessage{submit_batch} carrying Request messages."""
    native = _native.resolve(backend)
    if native is not None:
        return native.encode_submit_batch(requests, consumed_frame_seq=consumed_frame_seq)
    parsed_requests = [_coerce_message(pb.request_pb2.Request, req) for req in requests]
    batch = pb.session_pb2.SubmitBatch(
        requests=parsed_requests, consumed_frame_seq=consumed_frame_seq
    )
    return pb.session_pb2.ClientMessage(submit_batch=batch).SerializeToString()


def encode_cancel_batch(
    cancels: Sequence[tuple[int, int]],
    *,
    cancel_all: bool = False,
    cancel_all_reason: int = 0,
    consumed_frame_seq: int = 0,
    backend: str | None = None,
) -> bytes:
    """Serialized ClientMessage{cancel_batch} from ``(handle, reason)`` pairs."""
    native = _native.resolve(backend)
    if native is not None:
        return native.encode_cancel_batch(
            cancels,
            all=cancel_all,
            all_reason=cancel_all_reason,
            consumed_frame_seq=consumed_frame_seq,
        )
    batch = pb.session_pb2.CancelBatch(
        cancels=[pb.session_pb2.CancelItem(handle=h, reason=r) for h, r in cancels],
        all=cancel_all,
        all_reason=cancel_all_reason,
        consumed_frame_seq=consumed_frame_seq,
    )
    return pb.session_pb2.ClientMessage(cancel_batch=batch).SerializeToString()


# ============================================================================
# TensorRef / InlineTensor / SHM / CUDA_IPC / Blob helpers
# ============================================================================


def dtype_from_tensor(tensor: object) -> int:
    name = str(getattr(tensor, "dtype", ""))
    dt = _NAME_TO_DTYPE.get(name)
    if dt is None:
        raise ValueError(f"Unsupported tensor dtype: {name!r}")
    return dt


def tensor_to_raw_bytes(tensor: object) -> tuple[int, list[int], bytes]:
    """Convert torch.Tensor or numpy.ndarray into (DType, shape, raw_le_bytes)."""
    dt, shape, mv = tensor_to_raw_view(tensor)
    return dt, shape, mv.tobytes()


def tensor_to_raw_view(tensor: object) -> tuple[int, list[int], memoryview]:
    """Convert torch.Tensor or numpy.ndarray into (DType, shape, 1D uint8 memoryview) without copying."""
    dt = dtype_from_tensor(tensor)
    itemsize = DTYPE_INFO[dt][2]
    if itemsize > 1 and not _IS_LITTLE_ENDIAN:
        raise NotImplementedError("serve_engine.v1 wire codec requires a little-endian host")
    shape = [int(d) for d in tensor.shape]
    numel = math.prod(shape)
    if numel == 0:
        return dt, shape, memoryview(b"")
    if hasattr(tensor, "detach"):  # torch.Tensor
        import torch

        t = tensor.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16 or (
            hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn
        ):
            arr = t.reshape(-1).view(torch.uint8).numpy()
        else:
            arr = t.reshape(-1).numpy()
        return dt, shape, memoryview(arr).cast("B")
    import numpy as np

    arr = np.ascontiguousarray(tensor).reshape(-1).view(np.uint8)
    return dt, shape, memoryview(arr).cast("B")


def raw_bytes_to_tensor(
    dtype: int,
    shape: Sequence[int],
    raw: bytes | bytearray | memoryview,
    *,
    prefer_torch: bool = True,
) -> object:
    """Reconstruct torch.Tensor (preferred if installed) or numpy.ndarray from (DType, shape, raw_bytes)."""
    info = DTYPE_INFO.get(dtype)
    if info is None:
        raise ValueError(f"Unsupported DType enum: {dtype}")
    np_name, torch_name, itemsize = info
    numel = 1
    for d in shape:
        dim = int(d)
        if dim < 0:
            raise ValueError(f"Negative dimension {dim} in tensor shape {list(shape)}")
        numel *= dim
    expected = numel * itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Tensor byte size {len(raw)} != expected {expected} for shape={list(shape)} dtype={torch_name}"
        )
    if prefer_torch:
        try:
            import torch

            tdtype = getattr(torch, torch_name, None)
            if tdtype is None:
                raise ValueError(f"Installed PyTorch does not support dtype {torch_name!r}")
            if numel == 0:
                return torch.empty(tuple(shape), dtype=tdtype)
            buf = raw if isinstance(raw, bytearray) else bytearray(raw)
            return torch.frombuffer(buf, dtype=torch.uint8).view(tdtype).reshape(tuple(shape))
        except ImportError:
            pass
    import numpy as np

    if np_name in ("bfloat16", "float8_e4m3fn"):
        # Fallback to uint8 view when torch is unavailable
        return np.frombuffer(raw, dtype=np.uint8).copy()
    return np.frombuffer(raw, dtype=np.dtype(np_name)).reshape(tuple(shape)).copy()


def tensor_to_inline_tensor(tensor: object) -> ProtoMessage:
    dt, shape, raw = tensor_to_raw_bytes(tensor)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


def inline_tensor_to_tensor(msg: ProtoMessage, *, prefer_torch: bool = True) -> object:
    return raw_bytes_to_tensor(msg.dtype, list(msg.shape), msg.data, prefer_torch=prefer_torch)


def _shm_root_dir() -> Path:
    shm_root = Path("/dev/shm")  # nosec B108
    if shm_root.is_dir() and os.access(shm_root, os.W_OK):
        return shm_root
    return Path(tempfile.gettempdir())


def _shm_path_for_name(name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid SHM name: {name!r}")
    if "\x00" in name:
        raise ValueError(f"Invalid SHM name containing NUL byte: {name!r}")
    # Strip at most one leading '/' (POSIX shm_open convention); reject any other separators.
    clean = name[1:] if name.startswith("/") else name
    if not clean or clean in (".", "..") or "/" in clean or "\\" in clean:
        raise ValueError(f"Invalid SHM segment name (path traversal rejected): {name!r}")
    if not _SHM_SAFE_BASENAME_RE.match(clean):
        raise ValueError(f"Invalid SHM segment name characters: {name!r}")
    root = _shm_root_dir().resolve()
    candidate = root / clean
    if candidate.parent.resolve() != root:
        raise ValueError(f"SHM path escapes root directory: {name!r}")
    return candidate


def _validate_shm_token(token: str) -> str:
    if not isinstance(token, str) or not _SHM_TOKEN_RE.fullmatch(token):
        raise ValueError(f"Invalid SHM token (must match [A-Za-z0-9_-]{{8,64}}): {token!r}")
    return token


@contextlib.contextmanager
def use_shm_token(token: str | None) -> Iterator[None]:
    """Bind a thread-local per-engine SHM token prefix for default-prefix write_shm_bytes calls."""
    validated = _validate_shm_token(token) if token is not None else None
    prev = getattr(_SHM_PREFIX_LOCAL, "token", None)
    _SHM_PREFIX_LOCAL.token = validated
    try:
        yield
    finally:
        _SHM_PREFIX_LOCAL.token = prev


def write_shm_bytes(
    raw: bytes | bytearray | memoryview, *, prefix: str = "trtllm_se_"
) -> ProtoMessage:
    """Write raw bytes-like buffer to a shared-memory file and return common_pb2.ShmLocation."""
    active_token = getattr(_SHM_PREFIX_LOCAL, "token", None)
    if prefix == "trtllm_se_" and active_token:
        name = f"/{prefix}{active_token}_{uuid.uuid4().hex}"
    else:
        name = f"/{prefix}{os.getpid()}_{uuid.uuid4().hex}"
    path = _shm_path_for_name(name)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    mv = memoryview(raw).cast("B")
    size = len(mv)
    fd = os.open(str(path), flags, 0o600)
    completed = False
    try:
        if size > 0:
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(fd, 0, size)
                except OSError as exc:
                    if exc.errno in (
                        errno.EOPNOTSUPP,
                        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
                    ):
                        os.ftruncate(fd, size)
                    else:
                        raise
            else:
                os.ftruncate(fd, size)
            with mmap.mmap(fd, size, access=mmap.ACCESS_WRITE) as mm:
                mm[:] = mv
        completed = True
    finally:
        os.close(fd)
        if not completed:
            try:
                os.unlink(str(path))
            except OSError:
                pass
    return pb.common_pb2.ShmLocation(name=name, offset=0, size=size)


def sweep_shm_token(token: str) -> int:
    """Unlink all regular, same-UID SHM segments matching a per-engine token; return unlink count."""
    validated = _validate_shm_token(token)
    segment_prefix = f"trtllm_se_{validated}_"
    try:
        entries = list(_shm_root_dir().iterdir())
    except OSError:
        return 0
    removed = 0
    for entry in entries:
        if not entry.name.startswith(segment_prefix):
            continue
        loc = pb.common_pb2.ShmLocation(name="/" + entry.name, offset=0, size=0)
        try:
            st = os.lstat(entry)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            continue
        try:
            unlink_shm(loc)
        except (OSError, ValueError, PermissionError):
            continue
        if not entry.exists():
            removed += 1
    return removed


def _read_shm_into_bytearray(loc: ProtoMessage, *, unlink: bool = False) -> bytearray:
    path = _shm_path_for_name(loc.name)
    offset = int(loc.offset)
    size = int(loc.size)
    if offset < 0 or size < 0:
        raise ValueError(f"Invalid SHM bounds: offset={offset}, size={size}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(str(path), open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"SHM target is not a regular file: {loc.name!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"SHM segment {loc.name!r} uid={st.st_uid} does not match current uid={os.getuid()}"
            )
        if offset + size > st.st_size:
            raise ValueError(
                f"SHM slice [{offset}:{offset + size}] exceeds segment size {st.st_size}"
            )
        buf = bytearray(size)
        if size > 0:
            with os.fdopen(fd, "rb") as f:
                fd = -1
                f.seek(offset)
                nread = f.readinto(buf)
                if nread != size:
                    raise ValueError(f"SHM short read: got {nread} bytes, expected {size}")
    finally:
        if fd >= 0:
            os.close(fd)

    if unlink:
        unlink_shm(loc)
    return buf


def read_shm_bytes(loc: ProtoMessage, *, unlink: bool = False) -> bytes:
    return bytes(_read_shm_into_bytearray(loc, unlink=unlink))


def read_shm_bytearray(loc: ProtoMessage, *, unlink: bool = False) -> bytearray:
    """Read an SHM slice directly into a fresh mutable bytearray (avoids bytes->bytearray copy)."""
    return _read_shm_into_bytearray(loc, unlink=unlink)


def unlink_shm(loc: ProtoMessage) -> None:
    path = _shm_path_for_name(loc.name)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing to unlink non-regular SHM path: {loc.name!r}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(
            f"Refusing to unlink SHM segment {loc.name!r} owned by uid={st.st_uid}"
        )
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def make_cuda_ipc_ref(tensor: object) -> tuple[ProtoMessage, object] | None:
    """Create a TensorRef using CUDA IPC if `tensor` is a CUDA torch.Tensor.

    Returns (TensorRef, keepalive_tensor) or None if unavailable.
    """
    if not (hasattr(tensor, "is_cuda") and tensor.is_cuda):
        return None
    t = tensor.detach().contiguous()
    storage = t.untyped_storage()
    try:
        # _share_cuda_() tuple:
        # (device, handle, size, offset, ref_cnt_handle, ref_cnt_offset, event_handle, sync)
        info = storage._share_cuda_()
    except RuntimeError as exc:
        logger.debug("CUDA IPC _share_cuda_ unavailable: %s", exc)
        return None
    if len(info) > 4 and info[4]:
        try:
            import torch

            torch.UntypedStorage._release_ipc_counter(info[4], info[5], device=info[0])
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            logger.warning("Failed to release CUDA IPC refcounter before fallback: %s", exc)
        logger.debug(
            "CUDA IPC skipped: storage carries a PyTorch caching-allocator ref_counter_handle, "
            "which CudaIpcLocation cannot transport; falling back to non-IPC delivery"
        )
        return None
    dev_idx = int(info[0])
    mem_handle = bytes(info[1])
    offset_bytes = int(info[3]) + int(t.storage_offset()) * int(t.element_size())
    event_handle = bytes(info[6]) if info[6] else b""
    dt = dtype_from_tensor(t)
    ref = pb.common_pb2.TensorRef(
        dtype=dt,
        shape=[int(d) for d in t.shape],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=dev_idx,
            mem_handle=mem_handle,
            offset=offset_bytes,
            size=t.numel() * t.element_size(),
            event_handle=event_handle,
        ),
        device=dev_idx,
    )
    return ref, t


def open_cuda_ipc_ref(ref: ProtoMessage) -> object:
    """Validate TensorRef.cuda_ipc and reject PyTorch caching-allocator reconstruction."""
    import torch

    loc = ref.cuda_ipc
    info = DTYPE_INFO.get(int(ref.dtype))
    if info is None:
        raise ValueError(f"Unsupported DType enum for CUDA IPC: {ref.dtype}")
    dev_idx = int(loc.device)
    dev_count = torch.cuda.device_count()
    if dev_idx < 0 or dev_idx >= dev_count:
        raise ValueError(f"CUDA IPC device {dev_idx} out of range [0, {dev_count})")
    if len(loc.mem_handle) != _CUDA_IPC_HANDLE_BYTES:
        raise ValueError(
            f"CUDA IPC mem_handle must be {_CUDA_IPC_HANDLE_BYTES} bytes, got {len(loc.mem_handle)}"
        )
    if len(loc.event_handle) not in (0, _CUDA_IPC_HANDLE_BYTES):
        raise ValueError(
            f"CUDA IPC event_handle must be 0 or {_CUDA_IPC_HANDLE_BYTES} bytes, "
            f"got {len(loc.event_handle)}"
        )
    offset = int(loc.offset)
    size = int(loc.size)
    if offset < 0 or size < 0:
        raise ValueError(f"Invalid CUDA IPC bounds: offset={offset}, size={size}")
    numel = 1
    for d in ref.shape:
        di = int(d)
        if di < 0:
            raise ValueError(f"Invalid negative dimension in CUDA IPC shape: {list(ref.shape)}")
        numel *= di
    expected_bytes = numel * info[2]
    if size != expected_bytes:
        raise ValueError(
            f"CUDA IPC size {size} != expected {expected_bytes} for shape={list(ref.shape)} "
            f"dtype={info[1]}"
        )
    raise NotImplementedError(
        "CudaIpcLocation does not carry PyTorch CUDA IPC refcounter metadata "
        "(ref_counter_handle / ref_counter_offset) required by "
        "torch.UntypedStorage._new_shared_cuda; CUDA IPC tensors cannot be safely "
        "reconstructed via the PyTorch caching allocator without refcounter handles"
    )


# ============================================================================
# TypedExtension helpers
# ============================================================================


def python_to_typed_value(value: object) -> ProtoMessage:
    """Convert a Python scalar/bytes/list/JSON value to common_pb2.TypedValue."""
    if isinstance(value, bool):
        return pb.common_pb2.TypedValue(bool_value=value)
    if isinstance(value, int):
        return pb.common_pb2.TypedValue(i64_value=value)
    if isinstance(value, float):
        return pb.common_pb2.TypedValue(f64_value=value)
    if isinstance(value, str):
        return pb.common_pb2.TypedValue(string_value=value)
    if isinstance(value, (bytes, bytearray)):
        return pb.common_pb2.TypedValue(bytes_value=bytes(value))
    if isinstance(value, (list, tuple)):
        if all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return pb.common_pb2.TypedValue(i64_list=pb.common_pb2.I64List(values=list(value)))
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            return pb.common_pb2.TypedValue(
                f64_list=pb.common_pb2.F64List(values=[float(x) for x in value])
            )
    return pb.common_pb2.TypedValue(json=json.dumps(value, sort_keys=True, separators=(",", ":")))


def typed_value_to_python(tv: ProtoMessage) -> object:
    kind = tv.WhichOneof("value")
    if kind == "bool_value":
        return bool(tv.bool_value)
    if kind == "i64_value":
        return int(tv.i64_value)
    if kind == "f64_value":
        return float(tv.f64_value)
    if kind == "string_value":
        return str(tv.string_value)
    if kind == "bytes_value":
        return bytes(tv.bytes_value)
    if kind == "i64_list":
        return list(tv.i64_list.values)
    if kind == "f64_list":
        return list(tv.f64_list.values)
    if kind == "json":
        return json.loads(tv.json)
    return None


def dict_to_typed_extension(namespace: str, mapping: Mapping[str, object]) -> ProtoMessage:
    entries = [
        pb.common_pb2.ExtensionEntry(key=str(k), value=python_to_typed_value(v))
        for k, v in sorted(mapping.items())
    ]
    return pb.common_pb2.TypedExtension(ext_namespace=namespace, entries=entries)


def typed_extension_to_dict(ext: ProtoMessage) -> dict[str, object]:
    return {e.key: typed_value_to_python(e.value) for e in ext.entries}


# ============================================================================
# SignedHandoff / RendezvousTicket HMAC helpers (kept in contract for custom engines & tests)
# ============================================================================

_SIGNED_HANDOFF_DOMAIN = b"trtllm.engine.v1.SignedHandoff\x00"


def sign_handoff(
    handoff_msg: ProtoMessage, key: bytes | None = None, key_id: str = ""
) -> ProtoMessage:
    """Wrap KvHandoff in SignedHandoff. When key is None/empty, emits an unsigned envelope."""
    raw = handoff_msg.SerializeToString()
    if not key:
        return pb.disagg_pb2.SignedHandoff(handoff_bytes=raw, mac=b"", key_id="")
    kid_bytes = key_id.encode("utf-8")
    mac = hmac.new(
        key,
        _SIGNED_HANDOFF_DOMAIN + struct.pack("<I", len(kid_bytes)) + kid_bytes + raw,
        hashlib.sha256,
    ).digest()
    return pb.disagg_pb2.SignedHandoff(handoff_bytes=raw, mac=mac, key_id=key_id)


def verify_and_unpack_handoff(
    signed: ProtoMessage,
    keys: Mapping[str, bytes] | None = None,
    *,
    require_signature: bool | None = None,
) -> ProtoMessage:
    """Verify MAC (if keys configured, required, or present) before parsing KvHandoff."""
    must_verify = bool(keys) if require_signature is None else bool(require_signature)
    if signed.key_id and not signed.mac:
        raise ValueError(f"SignedHandoff carries key_id={signed.key_id!r} with empty mac")
    if must_verify or signed.mac:
        if not signed.mac:
            raise ValueError("SignedHandoff missing required HMAC signature")
        if not keys or signed.key_id not in keys:
            raise ValueError(f"Unknown or missing HMAC key_id={signed.key_id!r}")
        kid_bytes = signed.key_id.encode("utf-8")
        expected = hmac.new(
            keys[signed.key_id],
            _SIGNED_HANDOFF_DOMAIN
            + struct.pack("<I", len(kid_bytes))
            + kid_bytes
            + signed.handoff_bytes,
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(expected, signed.mac):
            raise ValueError("SignedHandoff HMAC verification failed")
    handoff = pb.disagg_pb2.KvHandoff()
    handoff.ParseFromString(signed.handoff_bytes)
    return handoff
