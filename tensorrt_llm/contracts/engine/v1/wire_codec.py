# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame encoder/decoder, TensorRef/SHM/CUDA_IPC helpers, and TLV/HMAC helpers for trtllm.engine.v1.

Pure-Python + stdlib/array/memoryview helpers shared by both gRPC and ZMQ transports.
"""

from __future__ import annotations

import array
import contextlib
import ctypes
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
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.logger import logger

from . import _native
from . import bindings as pb

_MsgT = TypeVar("_MsgT", bound=ProtoMessage)

_SHM_SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHM_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SHM_DEFAULT_PREFIX = "trtllm_se_"
_SHM_OUTPUT_PREFIX = "trtllm_se_out_"
SHM_OUTPUT_PREFIX = _SHM_OUTPUT_PREFIX
_SHM_PREFIX_LOCAL = threading.local()
_CUDA_IPC_HANDLE_BYTES = 64
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
_CUDA_EVENT_DISABLE_TIMING = 0x2
_CUDA_EVENT_INTERPROCESS = 0x4
_CUDA_ERROR_NOT_READY = 600
_CUDA_IPC_DEFAULT_EVENT_TIMEOUT_S = 5.0
_CUDA_IPC_EVENT_POLL_INITIAL_S = 0.0005
_CUDA_IPC_EVENT_POLL_MAX_S = 0.005
_CUDA_IPC_ALLOC_ALIGN_BYTES = 2 * 1024 * 1024


def round_up_cuda_ipc_alloc_bytes(nbytes: int) -> int:
    """Round an exported CUDA IPC buffer byte size up to the 2 MiB IPC alignment boundary."""
    if nbytes <= 0:
        return 0
    return ((nbytes + _CUDA_IPC_ALLOC_ALIGN_BYTES - 1) // _CUDA_IPC_ALLOC_ALIGN_BYTES) * (
        _CUDA_IPC_ALLOC_ALIGN_BYTES
    )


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
        if isinstance(row.extra, (bytes, bytearray, memoryview)):
            raw = row.extra if isinstance(row.extra, bytes) else bytes(row.extra)
            row.extra = pb.output_pb2.RowExtra.FromString(raw)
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


_NativeFrameHeader = tuple[int, int, int, int, int, list[bytes], list[bytes], list[bytes]]


def _decoded_frame_from_native(
    decoded: tuple[_NativeFrameHeader, list[FrameRow]],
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
    native = _native.resolve(backend)
    if native is not None:
        return bytes(
            native.encode_frame(
                rows,
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                emit_time_ns=emit_time_ns,
                acks=acks,
                iteration_stats=iteration_stats,
                lora_set_changed=lora_set_changed,
                server_message=server_message,
            )
        )
    frame = _encode_frame_python(
        rows,
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last,
        emit_time_ns=emit_time_ns,
        acks=acks,
        iteration_stats=iteration_stats,
        lora_set_changed=lora_set_changed,
    )
    if server_message:
        return pb.session_pb2.ServerMessage(frame=frame).SerializeToString()
    return frame.SerializeToString()


def decode_frame_bytes(
    data: bytes | bytearray | memoryview, *, backend: str | None = None
) -> DecodedFrame:
    """Decode serialized Frame bytes. Raises ValueError on malformed bytes or columns."""
    native = _native.resolve(backend)
    if native is not None:
        return _decoded_frame_from_native(native.decode_frame(data, FrameRow))
    return _decoded_frame_from_message(_parse_message(pb.output_pb2.Frame, data))


def parse_server_message(
    data: bytes | bytearray | memoryview, *, backend: str | None = None
) -> tuple[str | None, DecodedFrame | ProtoMessage | None]:
    """Parse ServerMessage bytes into ``(kind, payload)``.

    ``kind`` names the oneof payload (None when unset); a frame payload is a
    DecodedFrame, any other payload its message. ``backend`` selects the codec
    implementation (``'auto'``, ``'cpp'``, or ``'python'``). Raises ValueError
    on malformed bytes.
    """
    native = _native.resolve(backend)
    if native is not None:
        kind, payload = native.parse_server_message(data, FrameRow)
        if kind is None:
            return None, None
        if kind == "frame":
            return kind, _decoded_frame_from_native(payload)
        payload_cls = _SERVER_PAYLOAD_TYPES.get(kind)
        if payload_cls is None:
            raise ValueError(f"Unsupported ServerMessage payload kind: {kind!r}")
        return kind, payload_cls.FromString(payload)
    message = _parse_message(pb.session_pb2.ServerMessage, data)
    kind = message.WhichOneof("payload")
    if kind is None:
        return None, None
    if kind == "frame":
        return kind, _decoded_frame_from_message(message.frame)
    return kind, getattr(message, kind)


def parse_client_message(
    data: bytes | bytearray | memoryview, *, backend: str | None = None
) -> ClientMessageView:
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
        raise NotImplementedError("trtllm.engine.v1 wire codec requires a little-endian host")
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


def _validate_shape_and_numel(shape: Sequence[int], label: str) -> tuple[list[int], int]:
    dims: list[int] = []
    numel = 1
    for d in shape:
        dim = int(d)
        if dim < 0:
            raise ValueError(f"Negative dimension {dim} in {label} shape {list(shape)}")
        dims.append(dim)
        numel *= dim
    return dims, numel


def raw_bytes_to_tensor(
    dtype: int,
    shape: Sequence[int],
    raw: bytes | bytearray | memoryview,
    *,
    prefer_torch: bool = True,
) -> object:
    """Reconstruct torch.Tensor (preferred if installed) or numpy.ndarray from (DType, shape, raw_bytes).

    When torch is unavailable (or ``prefer_torch=False``) and ``dtype`` is ``DTYPE_BF16`` or
    ``DTYPE_FP8_E4M3``, uses ``ml_dtypes`` when installed to preserve exact dtype and shape, and
    otherwise returns a shape-preserving ``uint8`` view: ``tuple(shape)`` for 1-byte ``fp8`` or
    ``(*tuple(shape), 2)`` for 2-byte ``bf16``.
    """
    info = DTYPE_INFO.get(dtype)
    if info is None:
        raise ValueError(f"Unsupported DType enum: {dtype}")
    np_name, torch_name, itemsize = info
    dims, numel = _validate_shape_and_numel(shape, "tensor")
    shape_tuple = tuple(dims)
    expected = numel * itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Tensor byte size {len(raw)} != expected {expected} for shape={dims} dtype={torch_name}"
        )
    if prefer_torch:
        try:
            import torch

            tdtype = getattr(torch, torch_name, None)
            if tdtype is None:
                raise ValueError(f"Installed PyTorch does not support dtype {torch_name!r}")
            if numel == 0:
                return torch.empty(shape_tuple, dtype=tdtype)
            buf = raw if isinstance(raw, bytearray) else bytearray(raw)
            return torch.frombuffer(buf, dtype=torch.uint8).view(tdtype).reshape(shape_tuple)
        except ImportError:
            pass
    import numpy as np

    if np_name in ("bfloat16", "float8_e4m3fn"):
        try:
            import ml_dtypes

            ml_dt = getattr(ml_dtypes, np_name, None)
            if ml_dt is not None:
                return np.frombuffer(raw, dtype=np.dtype(ml_dt)).reshape(shape_tuple).copy()
        except ImportError:
            pass
        u8_shape = (*shape_tuple, itemsize) if itemsize > 1 else shape_tuple
        return np.frombuffer(raw, dtype=np.uint8).reshape(u8_shape).copy()
    return np.frombuffer(raw, dtype=np.dtype(np_name)).reshape(shape_tuple).copy()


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


def _shm_path_for_name(name: str, *, required_prefix: str = _SHM_DEFAULT_PREFIX) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("invalid shared memory segment name")
    if "\x00" in name:
        raise ValueError("invalid shared memory segment name")
    # Strip at most one leading '/' (POSIX shm_open convention); reject any other separators.
    clean = name[1:] if name.startswith("/") else name
    if not clean or clean in (".", "..") or "/" in clean or "\\" in clean:
        raise ValueError("invalid shared memory segment name")
    if not _SHM_SAFE_BASENAME_RE.match(clean):
        raise ValueError("invalid shared memory segment name")
    if required_prefix and not clean.startswith(required_prefix):
        raise ValueError("invalid shared memory segment name")
    root = _shm_root_dir().resolve()
    candidate = root / clean
    if candidate.parent.resolve() != root:
        raise ValueError("invalid shared memory segment name")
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


def _write_all_fd(fd: int, mv: memoryview) -> None:
    written = 0
    total = len(mv)
    while written < total:
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError(errno.EIO, "short write to shared memory segment")
        written += n


def write_shm_bytes(
    raw: bytes | bytearray | memoryview, *, prefix: str = _SHM_DEFAULT_PREFIX
) -> ProtoMessage:
    """Write raw bytes-like buffer to a shared-memory file and return common_pb2.ShmLocation.

    Uses ``posix_fallocate`` + ``mmap`` on the primary path when supported, and falls back to
    looped ``os.write`` when ``posix_fallocate`` is unavailable or unsupported (``EOPNOTSUPP`` /
    ``ENOTSUP``) so exhausting ``/dev/shm`` raises a catchable ``OSError`` instead of ``SIGBUS``.
    """
    active_token = getattr(_SHM_PREFIX_LOCAL, "token", None)
    if prefix in (_SHM_DEFAULT_PREFIX, _SHM_OUTPUT_PREFIX) and active_token:
        name = f"/{prefix}{active_token}_{uuid.uuid4().hex}"
    else:
        name = f"/{prefix}{os.getpid()}_{uuid.uuid4().hex}"
    path = _shm_path_for_name(name, required_prefix=prefix)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    mv = memoryview(raw).cast("B")
    size = len(mv)
    fd = os.open(str(path), flags, 0o600)
    completed = False
    try:
        if size > 0:
            use_mmap = False
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(fd, 0, size)
                    use_mmap = True
                except OSError as exc:
                    if exc.errno not in (
                        errno.EOPNOTSUPP,
                        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
                    ):
                        raise
            if use_mmap:
                with mmap.mmap(fd, size, access=mmap.ACCESS_WRITE) as mm:
                    mm[:] = mv
            else:
                _write_all_fd(fd, mv)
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
    segment_prefixes = (
        f"{_SHM_DEFAULT_PREFIX}{validated}_",
        f"{_SHM_OUTPUT_PREFIX}{validated}_",
    )
    try:
        entries = list(_shm_root_dir().iterdir())
    except OSError:
        return 0
    removed = 0
    for entry in entries:
        if not entry.name.startswith(segment_prefixes):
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


def _open_shm_readonly_fd(
    loc: ProtoMessage,
    *,
    required_prefix: str = _SHM_DEFAULT_PREFIX,
) -> tuple[int, int]:
    """Open and validate an SHM segment file descriptor, returning ``(fd, file_size)``.

    Keeping the opened ``fd`` pinned lets callers release locks before performing blocking file
    reads without racing against concurrent ``unlink_shm`` calls.
    """
    path = _shm_path_for_name(loc.name, required_prefix=required_prefix)
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(path), open_flags)
    except OSError as exc:
        raise ValueError("shared memory segment is unavailable") from exc
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise ValueError("shared memory segment is unavailable") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("shared memory target is not a regular file")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError("shared memory segment is not owned by current user")
        return fd, int(st.st_size)
    except BaseException:
        os.close(fd)
        raise


def _read_shm_fd_into_bytearray(
    fd: int,
    file_size: int,
    *,
    offset: int,
    size: int,
    max_bytes: int | None = None,
) -> bytearray:
    """Read ``[offset, offset + size)`` from an already-opened SHM fd into a bytearray and close ``fd``."""
    try:
        if offset < 0 or size < 0:
            raise ValueError("invalid shared memory slice bounds")
        if max_bytes is not None and size > max_bytes:
            raise ValueError("shared memory slice exceeds max_bytes limit")
        if offset + size > file_size:
            raise ValueError("shared memory slice exceeds segment bounds")
        if size == 0:
            return bytearray()
        buf = bytearray(size)
        mv = memoryview(buf)
        total = 0
        try:
            with os.fdopen(fd, "rb") as f:
                fd = -1
                f.seek(offset)
                while total < size:
                    nread = f.readinto(mv[total:])
                    if not nread:
                        raise ValueError("shared memory short read")
                    total += nread
        except OSError as exc:
            raise ValueError("shared memory segment is unavailable") from exc
        finally:
            mv.release()
        return buf
    finally:
        if fd >= 0:
            os.close(fd)


def _read_shm_fd_slice(
    fd: int,
    file_size: int,
    *,
    offset: int,
    size: int,
    max_bytes: int | None = None,
) -> bytes:
    """Read ``[offset, offset + size)`` from an already-opened SHM fd and always close ``fd``."""
    return bytes(
        _read_shm_fd_into_bytearray(
            fd,
            file_size,
            offset=offset,
            size=size,
            max_bytes=max_bytes,
        )
    )


def _read_shm_into_bytearray(
    loc: ProtoMessage,
    *,
    unlink: bool = False,
    max_bytes: int | None = None,
    required_prefix: str = _SHM_DEFAULT_PREFIX,
) -> bytearray:
    offset = int(loc.offset)
    size = int(loc.size)
    if offset < 0 or size < 0:
        raise ValueError("invalid shared memory slice bounds")
    if max_bytes is not None and size > max_bytes:
        raise ValueError("shared memory slice exceeds max_bytes limit")

    fd, file_size = _open_shm_readonly_fd(loc, required_prefix=required_prefix)
    buf = _read_shm_fd_into_bytearray(
        fd,
        file_size,
        offset=offset,
        size=size,
        max_bytes=max_bytes,
    )

    if unlink:
        unlink_shm(loc, required_prefix=required_prefix)
    return buf


def read_shm_bytes(
    loc: ProtoMessage,
    *,
    unlink: bool = False,
    max_bytes: int | None = None,
    required_prefix: str = _SHM_DEFAULT_PREFIX,
) -> bytes:
    return bytes(
        _read_shm_into_bytearray(
            loc, unlink=unlink, max_bytes=max_bytes, required_prefix=required_prefix
        )
    )


def read_shm_bytearray(
    loc: ProtoMessage,
    *,
    unlink: bool = False,
    max_bytes: int | None = None,
    required_prefix: str = _SHM_DEFAULT_PREFIX,
) -> bytearray:
    """Read an SHM slice directly into a fresh mutable bytearray (avoids bytes->bytearray copy)."""
    return _read_shm_into_bytearray(
        loc, unlink=unlink, max_bytes=max_bytes, required_prefix=required_prefix
    )


def unlink_shm(loc: ProtoMessage, *, required_prefix: str = _SHM_DEFAULT_PREFIX) -> None:
    path = _shm_path_for_name(loc.name, required_prefix=required_prefix)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError("refusing to unlink non-regular shared memory path")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError("refusing to unlink shared memory segment owned by another user")
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _validate_cuda_ipc_handle_len(data: bytes, label: str, *, allow_empty: bool = False) -> None:
    if len(data) == _CUDA_IPC_HANDLE_BYTES or (allow_empty and len(data) == 0):
        return
    expected = f"0 or {_CUDA_IPC_HANDLE_BYTES}" if allow_empty else str(_CUDA_IPC_HANDLE_BYTES)
    raise ValueError(f"CUDA IPC {label} must be {expected} bytes, got {len(data)}")


class CudaIpcTimeoutError(TimeoutError):
    """Raised when waiting for a peer CUDA IPC producer event exceeds its deadline."""


class CudaIpcCancelledError(CudaIpcTimeoutError):
    """Raised when a CUDA IPC wait is aborted via a cooperative cancellation event."""


class _CudaIpcHandleStruct(ctypes.Structure):
    """By-value 64-byte ABI wrapper matching ``cudaIpcMemHandle_t`` / ``cudaIpcEventHandle_t``."""

    _fields_ = [("reserved", ctypes.c_char * _CUDA_IPC_HANDLE_BYTES)]


class _CudaPointerAttributesStruct(ctypes.Structure):
    """ABI wrapper matching CUDA 10+ ``struct cudaPointerAttributes``."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("devicePointer", ctypes.c_void_p),
        ("hostPointer", ctypes.c_void_p),
    ]


class _CudaBindingsHandle(Protocol):
    def getPtr(self) -> int: ...


class _CudaIpcEventKeepalive:
    """Owns a producer-side interprocess ``cudaEvent_t`` until the consumer releases it."""

    def __init__(
        self,
        destroy_fn: Callable[[object], object],
        event: object,
        device_index: int | None = None,
    ) -> None:
        self._destroy_fn = destroy_fn
        self._event: object | None = event
        self._device_index = device_index
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ev = self._event
        self._event = None
        if ev is None or sys.is_finalizing():
            return
        dev_idx = self._device_index
        try:
            if dev_idx is not None:
                torch_mod = sys.modules.get("torch")
                cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                if (
                    cuda_mod is not None
                    and callable(getattr(cuda_mod, "is_initialized", None))
                    and cuda_mod.is_initialized()
                ):
                    with cuda_mod.device(dev_idx):
                        self._destroy_fn(ev)
                    return
            self._destroy_fn(ev)
        except Exception as exc:
            logger.debug("Failed to destroy producer CUDA IPC event during cleanup: %s", exc)

    def __del__(self) -> None:
        self.close()


class _CudaIpcAllocationKeepalive:
    """Owns a dedicated ``cudaMalloc`` buffer exported via CUDA IPC until released."""

    def __init__(
        self,
        free_fn: Callable[[object], object],
        dev_ptr: object,
        *,
        device_index: int | None = None,
    ) -> None:
        self._free_fn = free_fn
        self._dev_ptr: object | None = dev_ptr
        self._device_index = device_index
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            ptr = self._dev_ptr
            if ptr is None:
                return
            self._dev_ptr = None
        dev_idx = self._device_index
        try:
            if dev_idx is not None:
                torch_mod = sys.modules.get("torch")
                cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                if (
                    cuda_mod is not None
                    and callable(getattr(cuda_mod, "is_initialized", None))
                    and cuda_mod.is_initialized()
                ):
                    with cuda_mod.device(dev_idx):
                        self._free_fn(ptr)
                    return
            self._free_fn(ptr)
        except Exception as exc:
            logger.debug("Failed to free dedicated CUDA IPC buffer during cleanup: %s", exc)

    def __del__(self) -> None:
        self.close()


def close_cuda_ipc_keepalive(keepalive: object) -> None:
    """Explicitly close any CUDA IPC event/allocation keepalives carried by ``make_cuda_ipc_ref``."""
    if keepalive is None:
        return
    if isinstance(keepalive, (_CudaIpcEventKeepalive, _CudaIpcAllocationKeepalive)):
        keepalive.close()
        return
    if isinstance(keepalive, tuple):
        for item in keepalive:
            if isinstance(item, (_CudaIpcEventKeepalive, _CudaIpcAllocationKeepalive)):
                item.close()


class _CudaIpcBackend:
    """Lazy wrapper around CUDA Runtime + Driver IPC primitives (no hard CUDA dep on CPU hosts)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode: str | None = None
        self._cudart: object = None
        self._cuda: object = None

    def _ensure_loaded(self) -> None:
        if self._mode is not None:
            return
        with self._lock:
            if self._mode is not None:
                return
            try:
                from cuda.bindings import driver as cuda_drv
                from cuda.bindings import runtime as cuda_rt

                self._cuda = cuda_drv
                self._cudart = cuda_rt
                self._mode = "cuda_bindings"
                return
            except ImportError:
                pass
            try:
                from cuda import cuda as legacy_cuda_drv
                from cuda import cudart as legacy_cuda_rt

                self._cuda = legacy_cuda_drv
                self._cudart = legacy_cuda_rt
                self._mode = "cuda_bindings"
                return
            except ImportError:
                pass

            libcudart = self._load_cdll(("libcudart.so", "libcudart.so.13", "libcudart.so.12"))
            libcuda = self._load_cdll(("libcuda.so.1", "libcuda.so"))
            if libcudart is None:
                raise RuntimeError(
                    "CUDA IPC requires cuda-bindings or libcudart.so, neither of which is available"
                )
            self._configure_ctypes(libcudart, libcuda)
            self._cudart = libcudart
            self._cuda = libcuda
            self._mode = "ctypes"

    @staticmethod
    def _load_cdll(names: tuple[str, ...]) -> ctypes.CDLL | None:
        for name in names:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        return None

    @staticmethod
    def _configure_ctypes(libcudart: object, libcuda: object | None) -> None:
        def _bind_rt(name: str, argtypes: list[object]) -> None:
            fn = getattr(libcudart, name)
            setattr(fn, "argtypes", argtypes)
            setattr(fn, "restype", ctypes.c_int)

        _bind_rt("cudaMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])
        _bind_rt("cudaFree", [ctypes.c_void_p])
        _bind_rt("cudaIpcGetMemHandle", [ctypes.c_void_p, ctypes.c_void_p])
        _bind_rt(
            "cudaIpcOpenMemHandle",
            [ctypes.POINTER(ctypes.c_void_p), _CudaIpcHandleStruct, ctypes.c_uint],
        )
        _bind_rt("cudaIpcCloseMemHandle", [ctypes.c_void_p])
        _bind_rt(
            "cudaEventCreateWithFlags",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
        )
        _bind_rt("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p])
        _bind_rt("cudaEventDestroy", [ctypes.c_void_p])
        _bind_rt("cudaIpcGetEventHandle", [ctypes.c_void_p, ctypes.c_void_p])
        _bind_rt(
            "cudaIpcOpenEventHandle",
            [ctypes.POINTER(ctypes.c_void_p), _CudaIpcHandleStruct],
        )
        _bind_rt("cudaStreamWaitEvent", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint])
        event_query_fn = getattr(libcudart, "cudaEventQuery", None)
        if event_query_fn is not None:
            setattr(event_query_fn, "argtypes", [ctypes.c_void_p])
            setattr(event_query_fn, "restype", ctypes.c_int)
        ptr_attrs_fn = getattr(libcudart, "cudaPointerGetAttributes", None)
        if ptr_attrs_fn is not None:
            setattr(
                ptr_attrs_fn,
                "argtypes",
                [ctypes.POINTER(_CudaPointerAttributesStruct), ctypes.c_void_p],
            )
            setattr(ptr_attrs_fn, "restype", ctypes.c_int)
        _bind_rt(
            "cudaMemcpyAsync",
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ],
        )
        _bind_rt(
            "cudaMemsetAsync",
            [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ],
        )
        _bind_rt("cudaStreamSynchronize", [ctypes.c_void_p])

        if libcuda is not None:
            for fn_name in ("cuMemGetAddressRange_v2", "cuMemGetAddressRange"):
                fn = getattr(libcuda, fn_name, None)
                if fn is not None:
                    setattr(
                        fn,
                        "argtypes",
                        [
                            ctypes.POINTER(ctypes.c_uint64),
                            ctypes.POINTER(ctypes.c_size_t),
                            ctypes.c_uint64,
                        ],
                    )
                    setattr(fn, "restype", ctypes.c_int)
                    break

    def _check_cuda_err(self, err: object, op: str, *, is_drv: bool = False) -> None:
        if self._mode == "cuda_bindings":
            lib = self._cuda if is_drv else self._cudart
            enum_cls = getattr(lib, "CUresult" if is_drv else "cudaError_t")
            ok_val = getattr(enum_cls, "CUDA_SUCCESS" if is_drv else "cudaSuccess")
            if err != ok_val:
                raise RuntimeError(f"{op} failed: {err!r}")
        elif int(err) != 0:
            err_type = "CUresult" if is_drv else "cudaError_t"
            raise RuntimeError(f"{op} failed with {err_type}={int(err)}")

    def _check_rt(self, err: object, op: str) -> None:
        self._check_cuda_err(err, op, is_drv=False)

    def _check_drv(self, err: object, op: str) -> None:
        self._check_cuda_err(err, op, is_drv=True)

    @staticmethod
    def _handle_to_bytes(handle: _CudaBindingsHandle) -> bytes:
        reserved = getattr(handle, "reserved", None)
        if reserved is not None:
            return bytes(reserved)
        return ctypes.string_at(handle.getPtr(), _CUDA_IPC_HANDLE_BYTES)

    @staticmethod
    def _bytes_to_handle(handle_cls: Callable[[], object], data: bytes) -> object:
        _validate_cuda_ipc_handle_len(data, "handle")
        handle = handle_cls()
        if hasattr(handle, "reserved"):
            try:
                setattr(handle, "reserved", data)
            except TypeError:
                setattr(handle, "reserved", list(data))
        else:
            ctypes.memmove(getattr(handle, "getPtr")(), data, _CUDA_IPC_HANDLE_BYTES)
        return handle

    def get_address_range(self, ptr: int) -> tuple[int, int]:
        self._ensure_loaded()
        if self._mode == "cuda_bindings":
            err, base_ptr, base_size = getattr(self._cuda, "cuMemGetAddressRange")(int(ptr))
            self._check_cuda_err(err, "cuMemGetAddressRange", is_drv=True)
            return int(base_ptr), int(base_size)
        if self._cuda is None:
            raise RuntimeError("libcuda.so is required for cuMemGetAddressRange")
        fn = getattr(self._cuda, "cuMemGetAddressRange_v2", None) or getattr(
            self._cuda, "cuMemGetAddressRange", None
        )
        if fn is None:
            raise RuntimeError("cuMemGetAddressRange symbol not found in libcuda")
        base_ptr = ctypes.c_uint64(0)
        base_size = ctypes.c_size_t(0)
        err = fn(ctypes.byref(base_ptr), ctypes.byref(base_size), ctypes.c_uint64(int(ptr)))
        self._check_cuda_err(err, "cuMemGetAddressRange", is_drv=True)
        return int(base_ptr.value), int(base_size.value)

    def get_mem_handle(self, base_ptr: int) -> bytes:
        self._ensure_loaded()
        get_handle_fn = getattr(self._cudart, "cudaIpcGetMemHandle")
        if self._mode == "cuda_bindings":
            err, handle = get_handle_fn(int(base_ptr))
            self._check_cuda_err(err, "cudaIpcGetMemHandle")
            return self._handle_to_bytes(handle)
        buf = (ctypes.c_char * _CUDA_IPC_HANDLE_BYTES)()
        err = get_handle_fn(ctypes.byref(buf), ctypes.c_void_p(int(base_ptr)))
        self._check_cuda_err(err, "cudaIpcGetMemHandle")
        return bytes(buf)

    def open_mem_handle(self, handle_bytes: bytes) -> int:
        self._ensure_loaded()
        _validate_cuda_ipc_handle_len(handle_bytes, "handle")
        open_fn = getattr(self._cudart, "cudaIpcOpenMemHandle")
        if self._mode == "cuda_bindings":
            handle = self._bytes_to_handle(
                getattr(self._cudart, "cudaIpcMemHandle_t"), handle_bytes
            )
            err, ptr = open_fn(handle, getattr(self._cudart, "cudaIpcMemLazyEnablePeerAccess"))
            self._check_cuda_err(err, "cudaIpcOpenMemHandle")
            return int(ptr)
        raw_handle = _CudaIpcHandleStruct.from_buffer_copy(handle_bytes)
        dev_ptr = ctypes.c_void_p(0)
        err = open_fn(
            ctypes.byref(dev_ptr), raw_handle, ctypes.c_uint(_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        )
        self._check_cuda_err(err, "cudaIpcOpenMemHandle")
        return int(dev_ptr.value or 0)

    def close_mem_handle(self, ptr: int) -> None:
        if not ptr:
            return
        self._ensure_loaded()
        close_fn = getattr(self._cudart, "cudaIpcCloseMemHandle")
        if self._mode == "cuda_bindings":
            (err,) = close_fn(int(ptr))
            self._check_cuda_err(err, "cudaIpcCloseMemHandle")
            return
        err = close_fn(ctypes.c_void_p(int(ptr)))
        self._check_cuda_err(err, "cudaIpcCloseMemHandle")

    def _destroy_event_best_effort(
        self, destroy_fn: Callable[[object], object], ev: object, context: str
    ) -> None:
        if self._mode == "ctypes" and not getattr(ev, "value", None):
            return
        try:
            destroy_fn(ev)
        except Exception as exc:
            logger.debug("Failed to destroy %s: %s", context, exc)

    def record_ipc_event(
        self, stream_ptr: int, *, device_index: int | None = None
    ) -> tuple[bytes, _CudaIpcEventKeepalive]:
        """Record an interprocess CUDA event on `stream_ptr` and return `(handle_bytes, keepalive)`.

        The caller MUST keep the returned ``_CudaIpcEventKeepalive`` alive until the consumer has
        opened the event handle; destroying the event immediately would let the driver reclaim the
        interprocess event as soon as the producer stream finishes.
        """
        self._ensure_loaded()
        flags = _CUDA_EVENT_DISABLE_TIMING | _CUDA_EVENT_INTERPROCESS
        create_fn = getattr(self._cudart, "cudaEventCreateWithFlags")
        record_fn = getattr(self._cudart, "cudaEventRecord")
        get_ev_handle_fn = getattr(self._cudart, "cudaIpcGetEventHandle")
        destroy_fn = getattr(self._cudart, "cudaEventDestroy")
        is_bindings = self._mode == "cuda_bindings"
        if is_bindings:
            err, ev = create_fn(flags)
        else:
            ev = ctypes.c_void_p(0)
            err = create_fn(ctypes.byref(ev), ctypes.c_uint(flags))
        self._check_cuda_err(err, "cudaEventCreateWithFlags")
        try:
            if is_bindings:
                (err,) = record_fn(ev, int(stream_ptr))
                self._check_cuda_err(err, "cudaEventRecord")
                err, ev_handle = get_ev_handle_fn(ev)
                self._check_cuda_err(err, "cudaIpcGetEventHandle")
                handle_bytes = self._handle_to_bytes(ev_handle)
            else:
                err = record_fn(ev, ctypes.c_void_p(int(stream_ptr)))
                self._check_cuda_err(err, "cudaEventRecord")
                buf = (ctypes.c_char * _CUDA_IPC_HANDLE_BYTES)()
                err = get_ev_handle_fn(ctypes.byref(buf), ev)
                self._check_cuda_err(err, "cudaIpcGetEventHandle")
                handle_bytes = bytes(buf)
        except BaseException:
            self._destroy_event_best_effort(destroy_fn, ev, "CUDA event after export error")
            raise
        return handle_bytes, _CudaIpcEventKeepalive(destroy_fn, ev, device_index=device_index)

    def get_pointer_device(self, ptr: int) -> int | None:
        """Return the CUDA device ordinal owning ``ptr`` via ``cudaPointerGetAttributes``.

        Returns ``None`` if ``cudaPointerGetAttributes`` is unavailable on the loaded backend.
        """
        self._ensure_loaded()
        fn = getattr(self._cudart, "cudaPointerGetAttributes", None)
        if fn is None:
            return None
        if self._mode == "cuda_bindings":
            err, attrs = fn(int(ptr))
            self._check_cuda_err(err, "cudaPointerGetAttributes")
            dev = getattr(attrs, "device", None)
            if dev is None:
                return None
            return int(dev)
        attrs = _CudaPointerAttributesStruct()
        err = fn(ctypes.byref(attrs), ctypes.c_void_p(int(ptr)))
        self._check_cuda_err(err, "cudaPointerGetAttributes")
        return int(attrs.device)

    def _is_event_ready(self, err: object) -> bool:
        """Interpret a ``cudaEventQuery`` return code.

        Returns ``True`` on ``cudaSuccess``, ``False`` on ``cudaErrorNotReady``, and raises
        ``RuntimeError`` on any other CUDA error.
        """
        if self._mode == "cuda_bindings":
            enum_cls = getattr(self._cudart, "cudaError_t")
            ok_val = getattr(enum_cls, "cudaSuccess")
            if err == ok_val:
                return True
            not_ready_val = getattr(enum_cls, "cudaErrorNotReady", _CUDA_ERROR_NOT_READY)
            if err == not_ready_val:
                return False
            self._check_cuda_err(err, "cudaEventQuery")
            return True
        code = int(err)
        if code == 0:
            return True
        if code == _CUDA_ERROR_NOT_READY:
            return False
        self._check_cuda_err(err, "cudaEventQuery")
        return True

    def wait_ipc_event(
        self,
        event_handle_bytes: bytes,
        stream_ptr: int,
        *,
        timeout_s: float | None = _CUDA_IPC_DEFAULT_EVENT_TIMEOUT_S,
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if not event_handle_bytes:
            return
        if cancel_event is not None and cancel_event.is_set():
            raise CudaIpcCancelledError("CUDA IPC wait cancelled")
        self._ensure_loaded()
        _validate_cuda_ipc_handle_len(event_handle_bytes, "event_handle")
        open_ev_fn = getattr(self._cudart, "cudaIpcOpenEventHandle")
        query_ev_fn = getattr(self._cudart, "cudaEventQuery", None)
        wait_fn = getattr(self._cudart, "cudaStreamWaitEvent")
        destroy_fn = getattr(self._cudart, "cudaEventDestroy")
        is_bindings = self._mode == "cuda_bindings"
        if is_bindings:
            ev_handle = self._bytes_to_handle(
                getattr(self._cudart, "cudaIpcEventHandle_t"), event_handle_bytes
            )
            err, ev = open_ev_fn(ev_handle)
        else:
            raw_handle = _CudaIpcHandleStruct.from_buffer_copy(event_handle_bytes)
            ev = ctypes.c_void_p(0)
            err = open_ev_fn(ctypes.byref(ev), raw_handle)
        self._check_cuda_err(err, "cudaIpcOpenEventHandle")
        try:
            if query_ev_fn is not None:
                eff_deadline: float | None = deadline
                if eff_deadline is None and timeout_s is not None:
                    eff_deadline = time.monotonic() + max(0.0, float(timeout_s))
                poll_s = _CUDA_IPC_EVENT_POLL_INITIAL_S
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise CudaIpcCancelledError("CUDA IPC wait cancelled")
                    if is_bindings:
                        (q_err,) = query_ev_fn(ev)
                    else:
                        q_err = query_ev_fn(ev)
                    if self._is_event_ready(q_err):
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        raise CudaIpcCancelledError("CUDA IPC wait cancelled")
                    if eff_deadline is not None:
                        remaining = eff_deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise CudaIpcTimeoutError(
                                "Timed out waiting for peer CUDA IPC event to complete"
                            )
                        sleep_s = min(poll_s, remaining)
                    else:
                        sleep_s = poll_s
                    if cancel_event is not None:
                        if cancel_event.wait(sleep_s):
                            raise CudaIpcCancelledError("CUDA IPC wait cancelled")
                    else:
                        time.sleep(sleep_s)
                    poll_s = min(poll_s * 2.0, _CUDA_IPC_EVENT_POLL_MAX_S)
            else:
                if cancel_event is not None and cancel_event.is_set():
                    raise CudaIpcCancelledError("CUDA IPC wait cancelled")
                if is_bindings:
                    (err,) = wait_fn(int(stream_ptr), ev, 0)
                else:
                    err = wait_fn(ctypes.c_void_p(int(stream_ptr)), ev, ctypes.c_uint(0))
                self._check_cuda_err(err, "cudaStreamWaitEvent")
        finally:
            self._destroy_event_best_effort(destroy_fn, ev, "opened CUDA IPC event")

    def alloc_ipc_buffer(
        self, nbytes: int, *, device_index: int | None = None
    ) -> tuple[int, _CudaIpcAllocationKeepalive]:
        """Allocate a dedicated ``cudaMalloc`` buffer scoped strictly to one exported tensor.

        Isolates exported IPC memory from PyTorch's caching allocator pool so a peer process
        calling ``cudaIpcOpenMemHandle`` can only map this tensor's exact bytes and cannot read
        neighboring tensors sharing the same caching-allocator segment.
        """
        self._ensure_loaded()
        malloc_fn = getattr(self._cudart, "cudaMalloc")
        free_fn = getattr(self._cudart, "cudaFree")
        if self._mode == "cuda_bindings":
            err, raw_ptr = malloc_fn(int(nbytes))
            self._check_cuda_err(err, "cudaMalloc")
            ptr_int = int(raw_ptr)
            if not ptr_int:
                raise RuntimeError("cudaMalloc returned null pointer")
            return ptr_int, _CudaIpcAllocationKeepalive(free_fn, ptr_int, device_index=device_index)
        dev_ptr = ctypes.c_void_p(0)
        err = malloc_fn(ctypes.byref(dev_ptr), ctypes.c_size_t(int(nbytes)))
        self._check_cuda_err(err, "cudaMalloc")
        ptr_int = int(dev_ptr.value or 0)
        if not ptr_int:
            raise RuntimeError("cudaMalloc returned null pointer")
        return ptr_int, _CudaIpcAllocationKeepalive(
            free_fn, ctypes.c_void_p(ptr_int), device_index=device_index
        )

    def memset_async(self, dst_ptr: int, value: int, nbytes: int, stream_ptr: int) -> None:
        if nbytes <= 0:
            return
        self._ensure_loaded()
        memset_fn = getattr(self._cudart, "cudaMemsetAsync")
        if self._mode == "cuda_bindings":
            (err,) = memset_fn(int(dst_ptr), int(value), int(nbytes), int(stream_ptr))
            self._check_cuda_err(err, "cudaMemsetAsync")
            return
        err = memset_fn(
            ctypes.c_void_p(int(dst_ptr)),
            ctypes.c_int(int(value)),
            ctypes.c_size_t(int(nbytes)),
            ctypes.c_void_p(int(stream_ptr)),
        )
        self._check_cuda_err(err, "cudaMemsetAsync")

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream_ptr: int) -> None:
        self._ensure_loaded()
        memcpy_fn = getattr(self._cudart, "cudaMemcpyAsync")
        if self._mode == "cuda_bindings":
            memcpy_kind = getattr(self._cudart, "cudaMemcpyKind")
            (err,) = memcpy_fn(
                int(dst_ptr),
                int(src_ptr),
                int(nbytes),
                getattr(memcpy_kind, "cudaMemcpyDeviceToDevice"),
                int(stream_ptr),
            )
            self._check_cuda_err(err, "cudaMemcpyAsync")
            return
        err = memcpy_fn(
            ctypes.c_void_p(int(dst_ptr)),
            ctypes.c_void_p(int(src_ptr)),
            ctypes.c_size_t(int(nbytes)),
            ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
            ctypes.c_void_p(int(stream_ptr)),
        )
        self._check_cuda_err(err, "cudaMemcpyAsync")

    def memcpy_d2d_and_sync(self, dst_ptr: int, src_ptr: int, nbytes: int, stream_ptr: int) -> None:
        self._ensure_loaded()
        self.memcpy_d2d_async(dst_ptr, src_ptr, nbytes, stream_ptr)
        sync_fn = getattr(self._cudart, "cudaStreamSynchronize")
        if self._mode == "cuda_bindings":
            (err,) = sync_fn(int(stream_ptr))
            self._check_cuda_err(err, "cudaStreamSynchronize")
            return
        err = sync_fn(ctypes.c_void_p(int(stream_ptr)))
        self._check_cuda_err(err, "cudaStreamSynchronize")


_CUDA_IPC = _CudaIpcBackend()


def close_cuda_ipc_handle(ptr: int) -> None:
    """Explicitly close a raw CUDA IPC pointer obtained via ``cudaIpcOpenMemHandle``."""
    _CUDA_IPC.close_mem_handle(ptr)


def make_cuda_ipc_ref(tensor: object) -> tuple[ProtoMessage, object] | None:
    """Create a TensorRef using raw CUDA Runtime IPC if ``tensor`` is a CUDA torch.Tensor.

    Returns ``(TensorRef, keepalive)`` or ``None`` if CUDA IPC is unavailable, where ``keepalive``
    is an opaque reference (the tensor for zero-byte tensors, or
    ``(tensor, alloc_keepalive, event_keepalive)`` for non-empty tensors). Non-empty tensors are
    copied into a dedicated 2 MiB-aligned ``cudaMalloc`` buffer (with trailing padding zeroed
    before recording the IPC event) so peers never gain access to neighboring tensors inside
    PyTorch's caching allocator or sub-allocated CUDA blocks. ``cuda_ipc.size`` remains the exact
    tensor byte length (``nbytes``) and ``cuda_ipc.offset`` is ``0``. The caller MUST keep
    ``keepalive`` alive until the consumer releases it (e.g., via ``BlobService.ReleaseBlobs`` or
    session teardown) and should call ``close_cuda_ipc_keepalive(keepalive)`` when releasing it so
    both the dedicated buffer and producer CUDA event are freed promptly on the originating device.
    """
    if not (hasattr(tensor, "is_cuda") and tensor.is_cuda):
        return None
    import torch

    t = tensor.detach().contiguous()
    dev_idx = (
        int(t.device.index) if t.device.index is not None else int(torch.cuda.current_device())
    )
    nbytes = int(t.numel()) * int(t.element_size())
    dt = dtype_from_tensor(t)

    if nbytes == 0:
        # Zero-byte tensors have no device bytes to map; emit an empty zeroed 64-byte handle so
        # consumers can reconstruct the empty tensor directly without calling cudaIpcOpenMemHandle.
        ref = pb.common_pb2.TensorRef(
            dtype=dt,
            shape=[int(d) for d in t.shape],
            cuda_ipc=pb.common_pb2.CudaIpcLocation(
                device=dev_idx,
                mem_handle=b"\x00" * _CUDA_IPC_HANDLE_BYTES,
                offset=0,
                size=0,
                event_handle=b"",
            ),
            device=dev_idx,
        )
        return ref, t

    data_ptr = int(t.data_ptr())
    alloc_bytes = round_up_cuda_ipc_alloc_bytes(nbytes)
    alloc_keepalive: _CudaIpcAllocationKeepalive | None = None
    event_keepalive: _CudaIpcEventKeepalive | None = None
    try:
        with torch.cuda.device(dev_idx):
            # Export a dedicated 2 MiB-aligned cudaMalloc allocation (CUDA Programming Guide
            # §4.17.1) scoped strictly to this tensor, with trailing padding zeroed before the IPC
            # event is recorded, so cudaIpcOpenMemHandle cannot expose neighboring tensors or
            # stale bytes from sub-allocated driver blocks.
            export_ptr, alloc_keepalive = _CUDA_IPC.alloc_ipc_buffer(
                alloc_bytes, device_index=dev_idx
            )
            stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
            _CUDA_IPC.memcpy_d2d_async(export_ptr, data_ptr, nbytes, stream_ptr)
            if alloc_bytes > nbytes:
                _CUDA_IPC.memset_async(export_ptr + nbytes, 0, alloc_bytes - nbytes, stream_ptr)
            mem_handle = _CUDA_IPC.get_mem_handle(export_ptr)
            event_handle, event_keepalive = _CUDA_IPC.record_ipc_event(
                stream_ptr, device_index=dev_idx
            )
    except (RuntimeError, OSError, ValueError, AttributeError) as exc:
        if event_keepalive is not None:
            event_keepalive.close()
        if alloc_keepalive is not None:
            alloc_keepalive.close()
        logger.debug("Raw CUDA IPC handle export unavailable: %s", exc)
        return None

    ref = pb.common_pb2.TensorRef(
        dtype=dt,
        shape=[int(d) for d in t.shape],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=dev_idx,
            mem_handle=mem_handle,
            offset=0,
            size=nbytes,
            event_handle=event_handle,
        ),
        device=dev_idx,
    )
    return ref, (t, alloc_keepalive, event_keepalive)


def open_cuda_ipc_ref(
    ref: ProtoMessage,
    *,
    byte_offset: int = 0,
    byte_length: int = 0,
    shape_override: Sequence[int] | None = None,
    max_bytes: int | None = None,
    target_device: int | None = None,
    timeout_s: float | None = _CUDA_IPC_DEFAULT_EVENT_TIMEOUT_S,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> object:
    """Reconstruct a CUDA torch.Tensor from ``TensorRef.cuda_ipc`` via raw CUDA Runtime IPC.

    Never switches the CUDA context to the producer-supplied ``cuda_ipc.device`` ordinal (which
    belongs to the producer's ``CUDA_VISIBLE_DEVICES`` namespace and is untrusted). Instead opens
    the raw ``cudaIpcMemHandle_t`` under the consumer/engine destination device (``target_device``
    if provided, otherwise ``torch.cuda.current_device()``), validates the opened allocation's
    device via ``cudaPointerGetAttributes`` (when supported) and address range bounds, polls
    ``event_handle`` with a bounded deadline and optional cooperative ``cancel_event`` via
    ``cudaEventQuery`` when present, copies the requested byte range into a newly allocated owning
    CUDA tensor on the destination device (avoiding unaligned-offset ``view()`` failures and
    decoupling consumer lifetime from the producer), synchronizes the copy stream, and immediately
    closes the IPC handle in a ``finally`` block.

    Note: CUDA Runtime prohibits calling ``cudaIpcOpenMemHandle`` in the same process that
    exported the handle (it raises ``cudaErrorInvalidContext`` / ``cudaErrorInvalidValue`` /
    ``cudaErrorPeerAccessUnsupported``); CUDA IPC is strictly cross-process.
    """
    import torch

    loc = ref.cuda_ipc
    info = DTYPE_INFO.get(int(ref.dtype))
    if info is None:
        raise ValueError(f"Unsupported DType enum for CUDA IPC: {ref.dtype}")
    _, torch_name, itemsize = info

    # Reject negative device ordinals as malformed input, without range-checking producer ordinals
    # against the consumer's device count or creating a CUDA context on a client-supplied ordinal.
    producer_dev = int(loc.device)
    if producer_dev < 0:
        raise ValueError(f"CUDA IPC device {producer_dev} out of range (must be >= 0)")
    if ref.HasField("device"):
        ref_dev = int(ref.device)
        if ref_dev < 0:
            raise ValueError(f"CUDA IPC TensorRef.device {ref_dev} out of range (must be >= 0)")

    dev_count = int(torch.cuda.device_count())
    if dev_count <= 0:
        raise ValueError("CUDA IPC requires at least one visible CUDA device")
    if target_device is not None:
        dst_dev = int(target_device)
        if dst_dev < 0 or dst_dev >= dev_count:
            raise ValueError(f"CUDA IPC target_device {dst_dev} out of range [0, {dev_count})")
    else:
        dst_dev = int(torch.cuda.current_device())
        if dst_dev < 0 or dst_dev >= dev_count:
            raise ValueError(f"CUDA IPC destination device {dst_dev} out of range [0, {dev_count})")

    _validate_cuda_ipc_handle_len(bytes(loc.mem_handle), "mem_handle")
    _validate_cuda_ipc_handle_len(bytes(loc.event_handle), "event_handle", allow_empty=True)

    base_offset = int(loc.offset)
    loc_size = int(loc.size)
    req_offset = int(byte_offset)
    req_length = int(byte_length)
    if base_offset < 0 or loc_size < 0:
        raise ValueError(f"Invalid CUDA IPC bounds: offset={base_offset}, size={loc_size}")
    if req_offset < 0 or req_length < 0:
        raise ValueError(
            f"Invalid CUDA IPC slice bounds: byte_offset={req_offset}, byte_length={req_length}"
        )
    if req_offset > loc_size:
        raise ValueError(f"CUDA IPC byte_offset {req_offset} exceeds location size {loc_size}")
    eff_len = req_length if req_length > 0 else (loc_size - req_offset)
    if req_offset + eff_len > loc_size:
        raise ValueError(
            f"CUDA IPC slice [{req_offset}, {req_offset + eff_len}) "
            f"exceeds location size {loc_size}"
        )

    raw_shape = shape_override if shape_override is not None else ref.shape
    dims, numel = _validate_shape_and_numel(raw_shape, "CUDA IPC")
    expected_bytes = numel * itemsize
    if eff_len != expected_bytes:
        raise ValueError(
            f"CUDA IPC size {eff_len} != expected {expected_bytes} for shape={dims} "
            f"dtype={torch_name}"
        )
    if max_bytes is not None and max_bytes > 0 and eff_len > max_bytes:
        raise ValueError(f"CUDA IPC size {eff_len} exceeds max_bytes={max_bytes}")

    tdtype = getattr(torch, torch_name, None)
    if tdtype is None:
        raise ValueError(f"Installed PyTorch does not support dtype {torch_name!r}")

    if cancel_event is not None and cancel_event.is_set():
        raise CudaIpcCancelledError("CUDA IPC wait cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise CudaIpcTimeoutError("Timed out waiting for peer CUDA IPC event to complete")

    if eff_len == 0:
        if loc.event_handle:
            with torch.cuda.device(dst_dev):
                stream_ptr = int(torch.cuda.current_stream(dst_dev).cuda_stream)
                _wait_ipc_event_bounded(
                    bytes(loc.event_handle),
                    stream_ptr,
                    timeout_s=timeout_s,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
        return torch.empty(tuple(dims), dtype=tdtype, device=f"cuda:{dst_dev}")

    with torch.cuda.device(dst_dev):
        opened_ptr = _CUDA_IPC.open_mem_handle(bytes(loc.mem_handle))
        primary_exc: BaseException | None = None
        try:
            get_ptr_dev = getattr(_CUDA_IPC, "get_pointer_device", None)
            if callable(get_ptr_dev):
                actual_dev = get_ptr_dev(opened_ptr)
                if actual_dev is not None:
                    actual_dev_int = int(actual_dev)
                    if actual_dev_int < 0 or actual_dev_int >= dev_count:
                        raise ValueError(
                            f"CUDA IPC opened pointer device {actual_dev_int} out of range "
                            f"[0, {dev_count})"
                        )
            mapped_base, mapped_size = _CUDA_IPC.get_address_range(opened_ptr)
            opened_delta = opened_ptr - mapped_base
            if (
                opened_delta < 0
                or mapped_size <= 0
                or opened_delta + base_offset + req_offset + eff_len > mapped_size
            ):
                raise ValueError(
                    f"CUDA IPC range [offset={base_offset + req_offset}, len={eff_len}) "
                    f"exceeds mapped allocation size {mapped_size}"
                )
            stream_ptr = int(torch.cuda.current_stream(dst_dev).cuda_stream)
            if loc.event_handle:
                _wait_ipc_event_bounded(
                    bytes(loc.event_handle),
                    stream_ptr,
                    timeout_s=timeout_s,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
            dst = torch.empty(tuple(dims), dtype=tdtype, device=f"cuda:{dst_dev}")
            src_ptr = opened_ptr + base_offset + req_offset
            _CUDA_IPC.memcpy_d2d_and_sync(int(dst.data_ptr()), src_ptr, eff_len, stream_ptr)
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            try:
                close_cuda_ipc_handle(opened_ptr)
            except Exception as close_exc:
                if primary_exc is None:
                    raise
                logger.debug(
                    "Failed to close CUDA IPC handle during exception cleanup: %s", close_exc
                )
    return dst


def _wait_ipc_event_bounded(
    event_handle_bytes: bytes,
    stream_ptr: int,
    *,
    timeout_s: float | None,
    deadline: float | None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Invoke ``_CUDA_IPC.wait_ipc_event`` forwarding bounded deadline/cancel kwargs when supported."""
    if isinstance(_CUDA_IPC, _CudaIpcBackend):
        _CUDA_IPC.wait_ipc_event(
            event_handle_bytes,
            stream_ptr,
            timeout_s=timeout_s,
            deadline=deadline,
            cancel_event=cancel_event,
        )
        return
    _CUDA_IPC.wait_ipc_event(event_handle_bytes, stream_ptr)


# ============================================================================
# TypedExtension helpers
# ============================================================================


def python_to_typed_value(
    value: object,
    *,
    expected_kind: int | None = None,
) -> ProtoMessage:
    """Convert a Python scalar/bytes/list/JSON value to common_pb2.TypedValue.

    When ``value`` is an empty list/tuple, ``expected_kind`` disambiguates between ``I64List``
    (``TYPED_VALUE_KIND_I64_LIST``), ``F64List`` (``TYPED_VALUE_KIND_F64_LIST``), and JSON
    (``TYPED_VALUE_KIND_JSON``); when ``expected_kind`` is omitted, an empty list defaults to
    ``I64List`` to preserve backwards compatibility with existing callers.
    """
    if expected_kind == pb.common_pb2.TYPED_VALUE_KIND_JSON:
        return pb.common_pb2.TypedValue(
            json=json.dumps(value, sort_keys=True, separators=(",", ":"))
        )
    if isinstance(value, bool):
        return pb.common_pb2.TypedValue(bool_value=value)
    if isinstance(value, int):
        if expected_kind == pb.common_pb2.TYPED_VALUE_KIND_F64:
            return pb.common_pb2.TypedValue(f64_value=float(value))
        return pb.common_pb2.TypedValue(i64_value=value)
    if isinstance(value, float):
        return pb.common_pb2.TypedValue(f64_value=value)
    if isinstance(value, str):
        return pb.common_pb2.TypedValue(string_value=value)
    if isinstance(value, (bytes, bytearray)):
        return pb.common_pb2.TypedValue(bytes_value=bytes(value))
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            if expected_kind == pb.common_pb2.TYPED_VALUE_KIND_F64_LIST:
                return pb.common_pb2.TypedValue(f64_list=pb.common_pb2.F64List(values=[]))
            return pb.common_pb2.TypedValue(i64_list=pb.common_pb2.I64List(values=[]))
        if expected_kind == pb.common_pb2.TYPED_VALUE_KIND_F64_LIST and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
        ):
            return pb.common_pb2.TypedValue(
                f64_list=pb.common_pb2.F64List(values=[float(x) for x in value])
            )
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


def dict_to_typed_extension(
    namespace: str,
    mapping: Mapping[str, object],
    *,
    key_kinds: Mapping[str, int] | None = None,
) -> ProtoMessage:
    entries = [
        pb.common_pb2.ExtensionEntry(
            key=str(k),
            value=python_to_typed_value(
                v,
                expected_kind=key_kinds.get(str(k)) if key_kinds is not None else None,
            ),
        )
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
