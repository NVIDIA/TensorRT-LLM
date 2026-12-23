# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full bidirectional trtllm.engine.v1 codec for the ZeroMQ executor transport.

Covers the feature families of aggregated serving:
  1. prompt_tokens, encoder_input_tokens, multimodal (MEDIA + PREPROCESSED + CAP-20 extensions
     + large tensors via INLINE / SHM / CUDA_IPC / BLOB_FETCH)
  2. SamplingParams (including beam search, sparse logit_bias, watermarking and decoder prefix)
  3. StopParams (stop and bad-word sequences, global and beginning-only token suppression)
  4. OutputOptions (logprobs, logprob_rank, prompt_logprobs, prompt_logprob_rank, tensors, metrics,
     return_expanded_prompt)
  5. n / best_of / beam search (num_sequences, beam_width, num_return_beams, beam_width_array,
     length_penalty, early_stopping, beam_search_diversity_rate, use_beam_search, replace_from)
  6. GuidedDecoding (all 6 kinds incl. choice), LoRA (LoraRef), named logits_processors
     (strict mode raises UnsupportedCallableError on arbitrary Python callables;
     thinking_token_budget is handled on the client layer without a wire field)
  7. SchedulingParams (6 fields) + queue_age_us + arrival_time_ns + TraceContext
  8. KvParams (cache_salt, retention incl. TokenRangeRetention, hints incl. KvHintAction)
  9. Disaggregated serving: Request.phase / Request.disagg, RowExtra.handoff,
     FINISH_REASON_CONTEXT_DONE and PromptInfo / FinalInfo.prefill_usage (see disagg_codec.py)
 10. CancelBatch (handles, reasons, all_flag, consumed_frame_seq)
 11. Columnar output Frame (13 hot columns incl. avg_decoded_tokens_per_iter + 5 logprobs columns
     + PromptInfo + FinalInfo + StepMetrics + ErrorInfo + SignedHandoff + append-only streaming
     OutputTensor segments)
 12. GenerationResult._handle_response duck-typed response interface (ZmqStepResponse)

This module avoids top-level imports of torch/numpy/bindings so it runs cleanly in pure-Python
CPU test environments as well as full GPU runtime environments.
"""

from __future__ import annotations

import array
import contextlib
import dataclasses
import datetime
import enum
import inspect
import json
import math
import struct
import sys
import threading
import time
import weakref
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Protocol, Sequence, TypeVar, cast

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import _native
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.logger import logger

from .tensor_handles import (
    _collect_external_tensor_handles,
    decode_external_tensor_handle,
    encode_external_tensor_handle,
    is_external_tensor_handle,
    is_local_tensor_handle,
    release_external_tensor_handle,
    request_tensor_handles,
)
from .transport import StrictProtoWireError, UnsupportedCallableError

_TMessage = TypeVar("_TMessage", bound=ProtoMessage)

_IS_LITTLE_ENDIAN = sys.byteorder == "little"


# ============================================================================
# Pure-Python Tensor Wrapper + BlobStore (works with or without torch/numpy)
# ============================================================================


@dataclasses.dataclass
class RawTensor:
    """Lightweight tensor container used when neither torch nor numpy is installed."""

    dtype: int  # common_pb2.DType enum int
    shape: tuple[int, ...]
    data: bytes
    device: Optional[int] = None

    @property
    def dtype_name(self) -> str:
        return wc.DTYPE_INFO[self.dtype][1]

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def to_list(self) -> list[int | float | bool]:
        """Decode flat little-endian numeric values (for assertions/debugging)."""
        fmt_map = {
            pb.common_pb2.DTYPE_F32: "f",
            pb.common_pb2.DTYPE_F64: "d",
            pb.common_pb2.DTYPE_I64: "q",
            pb.common_pb2.DTYPE_I32: "i",
            pb.common_pb2.DTYPE_I16: "h",
            pb.common_pb2.DTYPE_I8: "b",
            pb.common_pb2.DTYPE_U8: "B",
            pb.common_pb2.DTYPE_BOOL: "?",
        }
        ch = fmt_map.get(self.dtype)
        if ch is None:
            return list(self.data)
        itemsize = struct.calcsize(f"<{ch}")
        count = len(self.data) // itemsize
        if count == 0:
            return []
        return list(struct.unpack(f"<{count}{ch}", self.data))

    def tolist(self) -> list[int | float | bool]:
        """Alias matching torch.Tensor.tolist() / numpy.ndarray.tolist()."""
        return self.to_list()

    def reshape(self, *shape: int) -> "RawTensor":
        """Minimal reshape returning self (flat tolist() already returns 1D list)."""
        return self

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0


class _BlobStoreProtocol(Protocol):
    """Minimal structural interface for optional blob/SHM tracking stores."""

    def put_blob(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: int = 0,
        handle: Optional[int] = None,
        expected_digest: bytes = b"",
    ) -> pb.common_pb2.BlobLocation: ...

    def get_blob(
        self,
        blob_id: int,
        *,
        session_id: int = 0,
        offset: int = 0,
        length: int = 0,
    ) -> tuple[bytes, bytes]: ...

    def track_shm(self, session_id: int, handle: int, loc: pb.common_pb2.ShmLocation) -> None: ...

    def remove_shm(
        self, session_id: int, handle: int, loc: pb.common_pb2.ShmLocation, *, unlink: bool = True
    ) -> bool: ...

    def remove_blob(self, blob_id: int, *, session_id: int = 0) -> bool: ...

    def track_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        *,
        handle: Optional[int] = None,
    ) -> None: ...

    def remove_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: object,
        *,
        handle: Optional[int] = None,
    ) -> bool: ...


# ============================================================================
# TensorRef / InlineTensor helpers (support RawTensor, torch.Tensor, np.ndarray)
# ============================================================================


def _tensor_to_raw_view(
    tensor: object,
) -> tuple[int, list[int], bytes | bytearray | memoryview, Optional[int]]:
    if isinstance(tensor, RawTensor):
        return tensor.dtype, list(tensor.shape), tensor.data, tensor.device
    device = None
    if hasattr(tensor, "is_cuda") and tensor.is_cuda:
        device = int(tensor.device.index)
    dt, shape, mv = wc.tensor_to_raw_view(tensor)
    return dt, shape, mv, device


def _raw_to_tensor(
    dtype: int,
    shape: Sequence[int],
    raw: bytes | bytearray | memoryview,
    *,
    device: Optional[int] = None,
    prefer_torch: bool = True,
) -> object:
    if prefer_torch:
        try:
            import torch  # noqa: F401

            t = wc.raw_bytes_to_tensor(dtype, shape, raw, prefer_torch=True)
            if device is not None:
                try:
                    t = t.to(f"cuda:{device}")
                except (RuntimeError, ValueError, OSError):
                    pass
            return t
        except ImportError:
            pass
    try:
        import numpy  # noqa: F401

        return wc.raw_bytes_to_tensor(dtype, shape, raw, prefer_torch=False)
    except ImportError:
        info = wc.DTYPE_INFO.get(dtype)
        if info is None:
            raise ValueError(f"Unsupported DType enum: {dtype}") from None
        numel = 1
        dims: list[int] = []
        for d in shape:
            dim = int(d)
            if dim < 0:
                raise ValueError(
                    f"Negative dimension {dim} in tensor shape {list(shape)}"
                ) from None
            dims.append(dim)
            numel *= dim
        expected = numel * info[2]
        if len(raw) != expected:
            raise ValueError(
                f"Tensor byte size {len(raw)} != expected {expected} for shape={dims} dtype={info[1]}"
            ) from None
        return RawTensor(
            dtype=dtype,
            shape=tuple(dims),
            data=raw if isinstance(raw, bytes) else bytes(raw),
            device=device,
        )


def encode_tensor_ref(
    tensor: object,
    *,
    delivery_pref: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    handle: Optional[int] = None,
) -> pb.common_pb2.TensorRef:
    """Encode a tensor (RawTensor / torch.Tensor / np.ndarray) into common_pb2.TensorRef."""
    if isinstance(tensor, pb.common_pb2.TensorRef):
        return tensor

    dt, shape, raw_buf, device = _tensor_to_raw_view(tensor)

    # This encoder sends host bytes. CUDA IPC requires the original device allocation
    # and a producer that keeps it alive until the consumer releases it.
    chosen = None
    for pref in delivery_pref:
        if pref == pb.common_pb2.TENSOR_DELIVERY_INLINE:
            if len(raw_buf) <= max_inline_bytes:
                chosen = pref
                break
        elif pref == pb.common_pb2.TENSOR_DELIVERY_SHM:
            chosen = pref
            break
        elif pref == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH and blob_store is not None:
            chosen = pref
            break

    if chosen is None:
        if blob_store is not None:
            chosen = pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH
        else:
            chosen = pb.common_pb2.TENSOR_DELIVERY_INLINE

    ref = pb.common_pb2.TensorRef(dtype=dt, shape=shape)
    if device is not None:
        ref.device = int(device)

    if chosen == pb.common_pb2.TENSOR_DELIVERY_INLINE:
        ref.inline_bytes = raw_buf if isinstance(raw_buf, bytes) else bytes(raw_buf)
    elif chosen == pb.common_pb2.TENSOR_DELIVERY_SHM:
        loc = wc.write_shm_bytes(raw_buf)
        ref.shm.CopyFrom(loc)
        if blob_store is not None and handle is not None:
            blob_store.track_shm(session_id, handle, loc)
            _record_tracked_shm(blob_store, int(session_id), int(handle), loc)
        else:
            _record_untracked_shm(loc)
    elif chosen == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
        assert blob_store is not None
        loc = blob_store.put_blob(raw_buf, session_id=session_id, handle=handle)
        _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
        ref.blob.CopyFrom(loc)
    return ref


# SHM segments written by request/response encoders on this thread that no blob store tracks;
# only the reader unlinks them, so a frame that is never sent must unlink them itself.
_UNTRACKED_SHM = threading.local()

# Blob-store-tracked resources (SHM segments, blobs, CUDA IPC keepalives) allocated during an
# in-flight encode attempt on this thread, so a mid-batch failure rolls back only this call's
# allocations without touching preexisting resources on the same (session_id, handle).
_TRACKED_ENCODE_ROLLBACK = threading.local()


@dataclasses.dataclass(slots=True)
class _EncodeRollbackJournal:
    shm: list[tuple[_BlobStoreProtocol, int, int, pb.common_pb2.ShmLocation]] = dataclasses.field(
        default_factory=list
    )
    blobs: list[tuple[_BlobStoreProtocol, int, int]] = dataclasses.field(default_factory=list)
    cuda_ipc: list[tuple[_BlobStoreProtocol, int, Optional[int], object]] = dataclasses.field(
        default_factory=list
    )
    on_rollback: list[Callable[[], None]] = dataclasses.field(default_factory=list)

    def rollback(self) -> None:
        for store, sid, h, loc in reversed(self.shm):
            if hasattr(store, "remove_shm"):
                store.remove_shm(sid, h, loc, unlink=True)
            elif hasattr(store, "untrack_shm"):
                store.untrack_shm(sid, h, loc)
                unlink_untracked_shm([loc])
        for store, sid, bid in reversed(self.blobs):
            if hasattr(store, "remove_blob"):
                store.remove_blob(bid, session_id=sid)
            elif hasattr(store, "release_blob"):
                store.release_blob(bid, session_id=sid)
            elif hasattr(store, "release"):
                store.release(session_id=sid, blob_ids=(bid,))
        for store, sid, h, keepalive in reversed(self.cuda_ipc):
            if hasattr(store, "remove_cuda_ipc"):
                store.remove_cuda_ipc(sid, keepalive, handle=h)
            elif hasattr(store, "untrack_cuda_ipc"):
                store.untrack_cuda_ipc(sid, keepalive, handle=h)
        first_exc: BaseException | None = None
        try:
            for callback in reversed(self.on_rollback):
                try:
                    callback()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
        finally:
            self.shm.clear()
            self.blobs.clear()
            self.cuda_ipc.clear()
            self.on_rollback.clear()
        if first_exc is not None:
            raise first_exc

    def extend(self, other: _EncodeRollbackJournal) -> None:
        self.shm.extend(other.shm)
        self.blobs.extend(other.blobs)
        self.cuda_ipc.extend(other.cuda_ipc)
        self.on_rollback.extend(other.on_rollback)


def _record_encode_rollback(callback: Callable[[], None]) -> None:
    journal: Optional[_EncodeRollbackJournal] = getattr(_TRACKED_ENCODE_ROLLBACK, "journal", None)
    if journal is not None:
        journal.on_rollback.append(callback)


def _record_tracked_shm(
    store: _BlobStoreProtocol, session_id: int, handle: int, loc: pb.common_pb2.ShmLocation
) -> None:
    journal: Optional[_EncodeRollbackJournal] = getattr(_TRACKED_ENCODE_ROLLBACK, "journal", None)
    if journal is not None:
        entry = (store, session_id, handle, loc)
        if not journal.shm or journal.shm[-1] != entry:
            journal.shm.append(entry)


def _record_tracked_blob(store: _BlobStoreProtocol, session_id: int, blob_id: int) -> None:
    journal: Optional[_EncodeRollbackJournal] = getattr(_TRACKED_ENCODE_ROLLBACK, "journal", None)
    if journal is not None:
        entry = (store, session_id, blob_id)
        if not journal.blobs or journal.blobs[-1] != entry:
            journal.blobs.append(entry)


def _record_tracked_cuda_ipc(
    store: _BlobStoreProtocol,
    session_id: int,
    handle: Optional[int],
    keepalive_tensor: object,
) -> None:
    journal: Optional[_EncodeRollbackJournal] = getattr(_TRACKED_ENCODE_ROLLBACK, "journal", None)
    if journal is not None:
        entry = (store, session_id, handle, keepalive_tensor)
        if not journal.cuda_ipc or (
            journal.cuda_ipc[-1][0] is not store
            or journal.cuda_ipc[-1][1] != session_id
            or journal.cuda_ipc[-1][2] != handle
            or journal.cuda_ipc[-1][3] is not keepalive_tensor
        ):
            journal.cuda_ipc.append(entry)


def _record_untracked_shm(loc: pb.common_pb2.ShmLocation) -> None:
    written = getattr(_UNTRACKED_SHM, "locations", None)
    if written is not None:
        written.append(loc)


@contextlib.contextmanager
def capture_untracked_shm() -> Iterator[list[pb.common_pb2.ShmLocation]]:
    """Collect SHM locations written on this thread so callers can unlink them on send failure."""
    captured: list[pb.common_pb2.ShmLocation] = []
    outer = getattr(_UNTRACKED_SHM, "locations", None)
    _UNTRACKED_SHM.locations = captured
    try:
        yield captured
    finally:
        _UNTRACKED_SHM.locations = outer
        if outer is not None:
            outer.extend(captured)


@contextlib.contextmanager
def capture_encode_rollback() -> Iterator[_EncodeRollbackJournal]:
    """Collect encode rollback callbacks (e.g. REBUILD_LOCAL handle restoration) across a send."""
    journal = _EncodeRollbackJournal()
    outer: Optional[_EncodeRollbackJournal] = getattr(_TRACKED_ENCODE_ROLLBACK, "journal", None)
    _TRACKED_ENCODE_ROLLBACK.journal = journal
    try:
        yield journal
    finally:
        _TRACKED_ENCODE_ROLLBACK.journal = outer


def unlink_untracked_shm(locations: Sequence[pb.common_pb2.ShmLocation]) -> None:
    """Unlink SHM segments of an encoded frame that will not reach its reader."""
    for loc in locations:
        try:
            wc.unlink_shm(loc)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to unlink serve_engine SHM segment %s: %s", loc.name, exc)


def shm_locations_in(message: ProtoMessage) -> list[pb.common_pb2.ShmLocation]:
    """Return every common_pb2.ShmLocation inside a protobuf message."""
    return list(_messages_in(message, pb.common_pb2.ShmLocation))


def external_tensor_handles_in(
    message: ProtoMessage,
) -> Iterator[pb.common_pb2.ExternalTensorHandle]:
    return _messages_in(message, pb.common_pb2.ExternalTensorHandle)


def _messages_in(message: ProtoMessage, message_type: type[_TMessage]) -> Iterator[_TMessage]:
    stack: list[ProtoMessage] = [message]
    while stack:
        msg = stack.pop()
        if isinstance(msg, message_type):
            yield msg
            continue
        for field, value in msg.ListFields():
            if field.message_type is None:
                continue
            if field.is_repeated:
                if field.message_type.GetOptions().map_entry:
                    stack.extend(v for v in value.values() if hasattr(v, "ListFields"))
                else:
                    stack.extend(value)
            else:
                stack.append(value)


def decode_tensor_ref(
    ref: pb.common_pb2.TensorRef,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
) -> object:
    """Decode common_pb2.TensorRef into a torch.Tensor / np.ndarray / RawTensor."""
    loc_kind = ref.WhichOneof("location")
    device = ref.device if ref.HasField("device") else None
    if loc_kind == "inline_bytes":
        return _raw_to_tensor(
            ref.dtype,
            list(ref.shape),
            ref.inline_bytes,
            device=device,
            prefer_torch=prefer_torch,
        )
    if loc_kind == "shm":
        raw = wc.read_shm_bytearray(ref.shm, unlink=unlink_shm)
        return _raw_to_tensor(
            ref.dtype, list(ref.shape), raw, device=device, prefer_torch=prefer_torch
        )
    if loc_kind == "cuda_ipc":
        return wc.open_cuda_ipc_ref(ref)
    if loc_kind == "blob":
        if blob_store is None:
            raise ValueError(
                f"Cannot decode TensorRef.blob (blob_id={ref.blob.blob_id}) without blob_store"
            )
        raw, digest = blob_store.get_blob(ref.blob.blob_id, session_id=session_id)
        if ref.blob.digest and bytes(ref.blob.digest) != digest:
            raise ValueError(f"Blob {ref.blob.blob_id} SHA-256 verification failed")
        return _raw_to_tensor(
            ref.dtype, list(ref.shape), raw, device=device, prefer_torch=prefer_torch
        )
    raise ValueError(f"TensorRef missing location oneof (got {loc_kind!r})")


def encode_inline_tensor(tensor: object) -> pb.common_pb2.InlineTensor:
    if isinstance(tensor, pb.common_pb2.InlineTensor):
        return tensor
    dt, shape, raw_buf, _dev = _tensor_to_raw_view(tensor)
    raw = raw_buf if isinstance(raw_buf, bytes) else bytes(raw_buf)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


def decode_inline_tensor(msg: pb.common_pb2.InlineTensor, *, prefer_torch: bool = True) -> object:
    return _raw_to_tensor(msg.dtype, list(msg.shape), msg.data, prefer_torch=prefer_torch)


# ============================================================================
# FinishReason compatibility enum (mirrors bindings.executor.FinishReason 0..5 + protocol 6..7)
# ============================================================================


class ZmqFinishReason(enum.IntEnum):
    """Numeric FinishReason matching both common.proto FinishReason and bindings.executor.FinishReason."""

    NOT_FINISHED = 0
    END_ID = 1
    STOP_WORDS = 2
    LENGTH = 3
    TIMED_OUT = 4
    CANCELLED = 5
    ERROR = 6
    CONTEXT_DONE = 7


_FINISH_REASON_CACHE: dict[int, object] | None = None
_FINISH_REASON_TUPLE_CACHE: tuple[object, ...] | None = None
_FINISH_REASON_LOCK = threading.Lock()


def _init_finish_reason_caches() -> tuple[dict[int, object], tuple[object, ...]]:
    global _FINISH_REASON_CACHE, _FINISH_REASON_TUPLE_CACHE
    with _FINISH_REASON_LOCK:
        if _FINISH_REASON_CACHE is not None and _FINISH_REASON_TUPLE_CACHE is not None:
            return _FINISH_REASON_CACHE, _FINISH_REASON_TUPLE_CACHE
        try:
            from tensorrt_llm.bindings import executor as tllm

            mapping: dict[int, object] = {
                0: tllm.FinishReason.NOT_FINISHED,
                1: tllm.FinishReason.END_ID,
                2: tllm.FinishReason.STOP_WORDS,
                3: tllm.FinishReason.LENGTH,
                4: tllm.FinishReason.TIMED_OUT,
                5: tllm.FinishReason.CANCELLED,
                # Protocol CONTEXT_DONE (7) maps to NOT_FINISHED on GenerationResult._handle_sequence
                7: tllm.FinishReason.NOT_FINISHED,
            }
        except (ImportError, AttributeError):
            mapping = {
                0: ZmqFinishReason.NOT_FINISHED,
                1: ZmqFinishReason.END_ID,
                2: ZmqFinishReason.STOP_WORDS,
                3: ZmqFinishReason.LENGTH,
                4: ZmqFinishReason.TIMED_OUT,
                5: ZmqFinishReason.CANCELLED,
                7: ZmqFinishReason.NOT_FINISHED,
            }
        tup = tuple(mapping[i] for i in range(6))
        # Publish tuple before map so a lockless reader checking _FINISH_REASON_CACHE sees both set.
        _FINISH_REASON_TUPLE_CACHE = tup
        _FINISH_REASON_CACHE = mapping
        return mapping, tup


def _get_finish_reason_map() -> dict[int, object]:
    cached = _FINISH_REASON_CACHE
    if cached is not None:
        return cached
    return _init_finish_reason_caches()[0]


def _get_finish_reason_tuple() -> tuple[object, ...]:
    cached = _FINISH_REASON_TUPLE_CACHE
    if cached is not None:
        return cached
    return _init_finish_reason_caches()[1]


def _resolve_finish_reason_enum(code: int) -> object:
    """Return bindings.executor.FinishReason if installed, else ZmqFinishReason."""
    cached = _get_finish_reason_map().get(code)
    if cached is not None:
        return cached
    return ZmqFinishReason(code)


# ============================================================================
# Mapping tables for Request & Response enums
# ============================================================================

_MODALITY_STR_TO_PROTO: dict[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}
_PROTO_TO_MODALITY_STR: dict[int, str] = {v: k for k, v in _MODALITY_STR_TO_PROTO.items()}

_LORA_FORMAT_STR_TO_PROTO: dict[str, int] = {
    "hf": pb.common_pb2.LORA_FORMAT_HF,
    "nemo": pb.common_pb2.LORA_FORMAT_NEMO,
}
_PROTO_TO_LORA_FORMAT_STR: dict[int, str] = {
    pb.common_pb2.LORA_FORMAT_UNSPECIFIED: "hf",
    pb.common_pb2.LORA_FORMAT_HF: "hf",
    pb.common_pb2.LORA_FORMAT_NEMO: "nemo",
}

_LOGPROBS_MODE_STR_TO_PROTO: dict[str, int] = {
    "raw": pb.request_pb2.LOGPROBS_MODE_RAW,
    "processed": pb.request_pb2.LOGPROBS_MODE_PROCESSED,
}
_PROTO_TO_LOGPROBS_MODE_STR: dict[int, str] = {
    pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED: "raw",
    pb.request_pb2.LOGPROBS_MODE_RAW: "raw",
    pb.request_pb2.LOGPROBS_MODE_PROCESSED: "processed",
}


_INT_ARRAY_TYPECODES = frozenset({"b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"})


def _extract_tokens_list(obj: object) -> list[int]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, array.array):
        if obj.typecode in _INT_ARRAY_TYPECODES:
            return obj.tolist()
        return [int(x) for x in obj]
    if isinstance(obj, tuple):
        return [int(x) for x in obj]
    if hasattr(obj, "tolist"):
        dtype = getattr(obj, "dtype", None)
        kind = getattr(dtype, "kind", None)
        if kind in ("i", "u"):
            return obj.tolist()
        if hasattr(dtype, "is_floating_point"):
            is_int = (
                not bool(getattr(dtype, "is_floating_point", False))
                and not bool(getattr(dtype, "is_complex", False))
                and str(dtype) != "torch.bool"
            )
            if is_int:
                return obj.tolist()
        return [int(x) for x in obj.tolist()]
    return [int(x) for x in obj]


def _extend_sfixed32_tokens(dst: object, tokens: list[int]) -> None:
    """Extend a protobuf repeated sfixed32 field without per-element Python int() re-boxing."""
    if not tokens:
        return
    try:
        dst.extend(tokens)
    except TypeError:
        dst.extend(int(x) for x in tokens)


# ============================================================================
# Decoded Request representation (host/worker side)
# ============================================================================


@dataclasses.dataclass(slots=True)
class DecodedRequest:
    """Complete structured request decoded from request_pb2.Request on rank0/worker."""

    handle: int
    request_id: str
    prompt_tokens: list[int]
    encoder_input_tokens: list[int]
    streaming: bool
    queue_age_us: Optional[int]
    # Group 2: Sampling
    sampling: dict[str, object]
    # Group 3: Stop
    stop: dict[str, object]
    # Group 4: Output
    output: dict[str, object]
    # Group 5/6: Guided / LoRA / Named processors
    guided: Optional[dict[str, object]]
    lora: Optional[dict[str, object]]
    logits_processors: list[str]
    # Group 7: Scheduling + Trace
    sched: Optional[dict[str, object]]
    trace: Optional[dict[str, str]]
    # Group 8: KV
    kv: Optional[dict[str, object]]
    # Group 1: Multimodal (MEDIA or PREPROCESSED)
    mm: Optional[dict[str, object]]
    # Group 9: Disaggregated serving; DisaggregatedParams fields, None for an aggregated request
    disagg: Optional[dict[str, object]] = None
    # Same-machine monotonic steady-clock arrival timestamp (ns); None when unset
    arrival_time_ns: Optional[int] = None
    # Raw protobuf message preserved for zero-loss inspection / digest computation
    raw_proto: pb.request_pb2.Request | None = None
    prompt_tail_omitted_tokens: int = 0
    # Precomputed prompt embeddings (PromptEmbeds with rows or identity-only); None when unset
    prompt_embeds: Optional[object] = None


@dataclasses.dataclass(slots=True)
class DecodedCancelBatch:
    """Decoded CancelBatch message."""

    cancels: list[tuple[int, int]]  # list of (handle, CancelReason)
    all: bool
    all_reason: int
    consumed_frame_seq: int


# ============================================================================
# Request Encoding Helpers
# ============================================================================


# The high bit of the client-to-worker SubmitBatch sub-tag marks a dense bias length
# for a single IPC request. The protobuf payload retains only the non-zero biases.
DENSE_BIAS_SIZE_SUB_TAG = 1 << 31


def _is_sparse_embedding_bias(bias: object) -> bool:
    return isinstance(bias, tuple) and (not bias or isinstance(bias[0], (tuple, list)))


def dense_embedding_bias_size(sp: object) -> int | None:
    """Return the original dense bias length for the IPC worker's vocabulary check."""
    bias = getattr(sp, "embedding_bias", None)
    if (
        bias is None
        or getattr(sp, "logit_bias", None) is not None
        or _is_sparse_embedding_bias(bias)
    ):
        return None
    shape = getattr(bias, "shape", None)
    if shape is not None:
        if len(shape) != 1:
            raise ValueError(f"embedding_bias must be 1D, got shape {tuple(shape)}")
        size = int(shape[0])
    else:
        size = len(bias)
    if size >= DENSE_BIAS_SIZE_SUB_TAG:
        raise ValueError("embedding_bias length exceeds the ZeroMQ request limit")
    return size


def _extract_logit_bias(sp: object) -> list[pb.request_pb2.LogitBias]:
    """Extract sparse logit_bias entries from sparse pairs, dict, or dense tensor/list."""
    entries: list[pb.request_pb2.LogitBias] = []
    # Explicit sparse list/dict on sampling_params if present (e.g. logit_bias)
    sparse = getattr(sp, "logit_bias", None)
    if sparse is not None:
        if isinstance(sparse, Mapping):
            for tid, bias in sparse.items():
                val = float(bias)
                if val != 0.0:
                    entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=val))
            return entries
        for pair in sparse:
            tid, bias = pair
            val = float(bias)
            if val != 0.0:
                entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=val))
        return entries

    emb_bias = getattr(sp, "embedding_bias", None)
    if emb_bias is None:
        return entries

    # Sparse tuple form: tuple of (token_id, bias) pairs.
    # Preserve all entries (including bias == 0.0) so worker-side _validate_embedding_bias
    # still rejects out-of-range indices such as ((-1, 0.0),).
    if _is_sparse_embedding_bias(emb_bias):
        for tid, bias in emb_bias:
            entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=float(bias)))
        return entries

    # Dense RawTensor / torch.Tensor / np.ndarray / list[float]
    if isinstance(emb_bias, RawTensor):
        if len(emb_bias.shape) != 1:
            raise ValueError(f"embedding_bias must be 1D, got shape {emb_bias.shape}")
        vals = emb_bias.to_list()
    elif hasattr(emb_bias, "detach"):
        if len(emb_bias.shape) != 1:
            raise ValueError(f"embedding_bias must be 1D, got shape {tuple(emb_bias.shape)}")
        vals = emb_bias.detach().cpu().tolist()
    elif hasattr(emb_bias, "tolist"):
        shape = getattr(emb_bias, "shape", None)
        if shape is not None and len(shape) != 1:
            raise ValueError(f"embedding_bias must be 1D, got shape {tuple(shape)}")
        vals = emb_bias.tolist()
    else:
        vals = list(emb_bias)
        if any(isinstance(x, (list, tuple)) for x in vals):
            raise ValueError("embedding_bias must be 1D, got nested sequence")
    for tid, bias in enumerate(vals):
        fval = float(bias)
        # Rejected as PyExecutor admission rejects it: a value that float32 rounds to inf. A
        # slightly larger value than float32 max rounds to it, as the sparse form does on the wire.
        if not math.isfinite(fval) or abs(fval) >= 2.0**128 - 2.0**103:
            raise ValueError("embedding_bias values must be finite float32 numbers")
        if fval != 0.0:
            entries.append(pb.request_pb2.LogitBias(token_id=tid, bias=fval))
    return entries


def _encode_sampling_params(
    sp: object, msg: Optional[pb.request_pb2.SamplingParams] = None
) -> pb.request_pb2.SamplingParams:
    """Encode the engine-facing sampling fields into request_pb2.SamplingParams."""
    if msg is None:
        msg = pb.request_pb2.SamplingParams()
    use_beam = bool(getattr(sp, "use_beam_search", False))
    n = int(getattr(sp, "n", 1) or 1)
    best_of = getattr(sp, "best_of", None)
    best_of_val = int(best_of) if best_of is not None else n

    if use_beam:
        msg.use_beam_search = True
        msg.num_sequences = 1
        msg.beam_width = best_of_val
        if n != best_of_val or getattr(sp, "num_return_beams", None) is not None:
            nrb = getattr(sp, "num_return_beams", None)
            msg.num_return_beams = int(nrb if nrb is not None else n)
    else:
        msg.num_sequences = best_of_val
        msg.beam_width = int(getattr(sp, "beam_width", 1) or 1)
        nrb = getattr(sp, "num_return_beams", None)
        if nrb is not None:
            msg.num_return_beams = int(nrb)

    bwa = getattr(sp, "beam_width_array", None)
    if bwa:
        msg.beam_width_array.extend(int(x) for x in bwa)

    watermarking = getattr(sp, "watermarking", None)
    if watermarking is not None:
        msg.watermarking = watermarking
    msg.decoder_output_token_prefix.extend(getattr(sp, "_decoder_output_token_prefix", ()) or ())

    # All optional scalar fields
    optional_float_fields = (
        "temperature",
        "top_p",
        "top_p_decay",
        "top_p_min",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "length_penalty",
        "beam_search_diversity_rate",
    )
    for fname in optional_float_fields:
        val = getattr(sp, fname, None)
        if val is not None:
            setattr(msg, fname, float(val))

    optional_int_fields = (
        "top_k",
        "top_p_reset_ids",
        "seed",
        "prompt_ignore_length",
        "no_repeat_ngram_size",
        "early_stopping",
    )
    for fname in optional_int_fields:
        val = getattr(sp, fname, None)
        if val is not None:
            setattr(msg, fname, int(val))

    bias_entries = _extract_logit_bias(sp)
    if bias_entries:
        msg.logit_bias.extend(bias_entries)

    lp_mode = getattr(sp, "logprobs_mode", None)
    if lp_mode is not None:
        if isinstance(lp_mode, int):
            msg.logprobs_mode = lp_mode
        else:
            mode_str = str(getattr(lp_mode, "value", lp_mode)).lower()
            msg.logprobs_mode = _LOGPROBS_MODE_STR_TO_PROTO.get(
                mode_str, pb.request_pb2.LOGPROBS_MODE_RAW
            )
    return msg


def _encode_stop_params(
    sp: object, msg: Optional[pb.request_pb2.StopParams] = None
) -> pb.request_pb2.StopParams:
    """Encode limits, stop sequences, and token suppression."""
    if msg is None:
        msg = pb.request_pb2.StopParams()
    max_tokens = getattr(sp, "max_tokens", None)
    if max_tokens is not None:
        msg.max_tokens = int(max_tokens)
    min_tokens = getattr(sp, "min_tokens", None)
    if min_tokens is not None:
        msg.min_tokens = int(min_tokens)
    end_id = getattr(sp, "end_id", None)
    if end_id is not None:
        msg.end_id = int(end_id)
    pad_id = getattr(sp, "pad_id", None)
    if pad_id is not None:
        msg.pad_id = int(pad_id)
    ignore_eos = bool(getattr(sp, "ignore_eos", False))
    msg.ignore_eos = ignore_eos

    # Stop sequences: prefer _get_stop_words() if callable, else stop_token_ids + _stop_word_ids
    stop_seqs: list[list[int]] = []
    if not ignore_eos:
        explicit_seqs = getattr(sp, "stop_sequences", None)
        if explicit_seqs is not None:
            stop_seqs = [[int(t) for t in seq] for seq in explicit_seqs]
        elif callable(getattr(sp, "_get_stop_words", None)):
            stop_seqs = [[int(t) for t in seq] for seq in (sp._get_stop_words() or ())]
        else:
            for tid in getattr(sp, "stop_token_ids", None) or ():
                stop_seqs.append([int(tid)])
            for seq in getattr(sp, "_stop_word_ids", None) or ():
                stop_seqs.append([int(t) for t in seq])
    for seq in stop_seqs:
        msg.sequences.append(pb.common_pb2.TokenSeq(tokens=seq))

    # Bad sequences
    bad_seqs: list[list[int]] = []
    explicit_bad = getattr(sp, "bad_sequences", None)
    if explicit_bad is not None:
        bad_seqs = [[int(t) for t in seq] for seq in explicit_bad]
    elif callable(getattr(sp, "_get_bad_words", None)):
        bad_seqs = [[int(t) for t in seq] for seq in (sp._get_bad_words() or ())]
    else:
        for tid in getattr(sp, "bad_token_ids", None) or ():
            bad_seqs.append([int(tid)])
        for seq in getattr(sp, "_bad_word_ids", None) or ():
            bad_seqs.append([int(t) for t in seq])
    for seq in bad_seqs:
        msg.bad_sequences.append(pb.common_pb2.TokenSeq(tokens=seq))
    msg.begin_suppress_token_ids.extend(getattr(sp, "_begin_suppress_token_ids", ()))
    return msg


def _encode_output_options(sp: object, req: object) -> pb.request_pb2.OutputOptions | None:
    """Encode OutputOptions into request_pb2.OutputOptions."""
    msg = pb.request_pb2.OutputOptions()
    has_any = False

    logprobs = getattr(sp, "logprobs", None)
    if logprobs is not None:
        msg.logprobs = int(logprobs)
        has_any = True

    prompt_lp = getattr(sp, "prompt_logprobs", None)
    if prompt_lp is not None:
        msg.prompt_logprobs = int(prompt_lp)
        has_any = True

    lp_rank = getattr(sp, "logprob_rank", None)
    prompt_lp_rank = getattr(sp, "prompt_logprob_rank", None)
    lp_simple = bool(getattr(sp, "logprobs_simple_format", False))
    prompt_lp_simple = bool(getattr(sp, "prompt_logprobs_simple_format", False))
    gen_rank_inferred_false = False
    if lp_rank is not None:
        msg.logprob_rank = bool(lp_rank)
        has_any = True
    elif lp_simple and logprobs == 0:
        # Flat simple_format with top-k=0 needs only sampled logprob floats, not full-vocab ranks.
        msg.logprob_rank = False
        gen_rank_inferred_false = True
        has_any = True

    if prompt_lp_rank is not None:
        msg.prompt_logprob_rank = bool(prompt_lp_rank)
        has_any = True
    elif prompt_lp_simple and prompt_lp == 0:
        msg.prompt_logprob_rank = False
        has_any = True
    elif gen_rank_inferred_false and prompt_lp is not None:
        # Prevent prompt_logprob_rank from inheriting generation's inferred logprob_rank=False
        # when prompt logprobs are requested without prompt_logprobs_simple_format.
        msg.prompt_logprob_rank = True
        has_any = True

    # Tensors
    ctx_logits = bool(getattr(sp, "return_context_logits", False))
    gen_logits = bool(getattr(sp, "return_generation_logits", False))
    enc_out = bool(getattr(sp, "return_encoder_output", False))
    routed_exp = bool(getattr(sp, "return_routed_experts", False))
    add_ctx = list(getattr(sp, "additional_context_outputs", None) or ())
    add_gen = list(getattr(sp, "additional_generation_outputs", None) or ())
    add_model = list(getattr(sp, "additional_model_outputs", None) or ())
    # Legacy additional_model_outputs populates both context & generation unless split
    for name in add_model:
        if name not in add_ctx and name not in add_gen:
            add_gen.append(str(name))
    if ctx_logits or gen_logits or enc_out or routed_exp or add_ctx or add_gen:
        msg.tensors.context_logits = ctx_logits
        msg.tensors.generation_logits = gen_logits
        msg.tensors.encoder_output = enc_out
        msg.tensors.routed_experts = routed_exp
        msg.tensors.additional_context.extend(add_ctx)
        msg.tensors.additional_generation.extend(add_gen)
        has_any = True

    # Metrics
    perf = bool(getattr(sp, "return_perf_metrics", False))
    tb = bool(
        getattr(sp, "return_time_breakdown", False) or getattr(req, "return_time_breakdown", False)
    )
    dec_stats = bool(
        getattr(sp, "return_decoding_stats", False) or getattr(req, "return_decoding_stats", False)
    )
    if perf or tb or dec_stats:
        msg.metrics.perf = perf
        msg.metrics.time_breakdown = tb
        msg.metrics.decoding_stats = dec_stats
        has_any = True

    ret_exp = bool(
        getattr(sp, "return_expanded_prompt", False)
        or getattr(req, "return_expanded_prompt", False)
    )
    if ret_exp:
        msg.return_expanded_prompt = True
        has_any = True

    return msg if has_any else None


def _encode_guided_decoding(gd: object) -> Optional[pb.request_pb2.GuidedDecoding]:
    """Encode GuidedDecoding (all 6 kinds including choice)."""
    if gd is None:
        return None
    if isinstance(gd, pb.request_pb2.GuidedDecoding):
        return gd
    msg = pb.request_pb2.GuidedDecoding()

    if isinstance(gd, Mapping):
        json_schema = gd.get("json_schema")
        if json_schema is None:
            json_schema = gd.get("json")
        json_obj = gd.get("json_object", False)
        regex = gd.get("regex")
        grammar = gd.get("ebnf_grammar")
        if grammar is None:
            grammar = gd.get("grammar")
        stag = gd.get("structural_tag")
        choice = gd.get("choice")
        if choice is None:
            choice = gd.get("choices")
    else:
        json_schema = getattr(gd, "json_schema", None)
        if json_schema is None:
            json_schema = getattr(gd, "json", None)
        json_obj = bool(getattr(gd, "json_object", False))
        regex = getattr(gd, "regex", None)
        grammar = getattr(gd, "ebnf_grammar", None)
        if grammar is None:
            grammar = getattr(gd, "grammar", None)
        stag = getattr(gd, "structural_tag", None)
        choice = getattr(gd, "choice", None)
        if choice is None:
            choice = getattr(gd, "choices", None)

    if json_schema is not None:
        if isinstance(json_schema, str):
            msg.json_schema = json_schema
        elif hasattr(json_schema, "model_json_schema"):
            msg.json_schema = json.dumps(json_schema.model_json_schema())
        else:
            msg.json_schema = json.dumps(json_schema)
        return msg
    if json_obj:
        msg.json_object = True
        return msg
    if regex is not None:
        msg.regex = str(regex)
        return msg
    if grammar is not None:
        msg.ebnf_grammar = str(grammar)
        return msg
    if stag is not None:
        msg.structural_tag = str(stag)
        return msg
    if choice is not None:
        msg.choice.choices.extend(str(c) for c in choice)
        return msg
    return None


def _encode_processors(
    sp: object, req: object, stop: pb.request_pb2.StopParams, *, strict: bool
) -> list[str]:
    """Extract named logits_processors; reject arbitrary callables in strict mode.

    ``thinking_token_budget`` is enforced on the client layer and has no wire field.
    Any callable ``logits_processor`` is rejected in strict proto mode.
    """
    named_procs: list[str] = []

    # 1. Named logits processors list (string names)
    explicit_names = getattr(req, "logits_processors", None) or getattr(
        sp, "logits_processors", None
    )
    if explicit_names:
        for item in explicit_names:
            if isinstance(item, str):
                named_procs.append(item)
            else:
                if strict:
                    raise UnsupportedCallableError(
                        f"Arbitrary Python logits processor {item!r} cannot be sent in strict proto mode; "
                        "register a named processor on the engine instead."
                    )
                raise StrictProtoWireError(f"Non-string logits_processors entry: {item!r}")

    # 2. Legacy SamplingParams.logits_processor (named strings only in strict proto mode)
    raw_proc = getattr(sp, "logits_processor", None)
    if raw_proc is not None:
        proc_list = raw_proc if isinstance(raw_proc, (list, tuple)) else [raw_proc]
        for proc in proc_list:
            if proc is None:
                continue
            if isinstance(proc, str):
                named_procs.append(proc)
                continue
            # Keep torch and the legacy callback out of the codec's import path.
            from tensorrt_llm._whisper_logits import _WhisperSuppressTokensLogitsProcessor

            if type(proc) is _WhisperSuppressTokensLogitsProcessor:
                stop.suppress_token_ids.extend(proc.suppress_token_ids)
                stop.begin_suppress_token_ids.extend(proc.begin_suppress_token_ids)
                continue
            if strict:
                raise UnsupportedCallableError(
                    f"Arbitrary Python callable logits_processor ({type(proc).__qualname__}) "
                    "is rejected in strict proto mode; use a registered processor name instead."
                )
            raise UnsupportedCallableError(
                f"Cannot encode callable logits_processor ({type(proc).__qualname__}) into proto"
            )

    # 3. apply_batched_logits_processor legacy flag
    if (
        bool(getattr(sp, "apply_batched_logits_processor", False))
        and "default_batched" not in named_procs
    ):
        named_procs.append("default_batched")

    return named_procs


def _encode_lora(lora: object) -> pb.request_pb2.LoraRef | None:
    if lora is None:
        return None
    if isinstance(lora, pb.request_pb2.LoraRef):
        return lora
    if isinstance(lora, Mapping):
        adapter_id = int(lora["adapter_id"])
        name = str(lora.get("name", str(adapter_id)))
        path = lora.get("path")
        fmt = lora.get("format", "hf")
    else:
        adapter_id = int(getattr(lora, "adapter_id", getattr(lora, "lora_int_id", 0)))
        name = str(getattr(lora, "name", getattr(lora, "lora_name", str(adapter_id))))
        path = getattr(lora, "path", getattr(lora, "lora_path", None))
        fmt = getattr(lora, "ckpt_source", getattr(lora, "lora_ckpt_source", "hf"))
    msg = pb.request_pb2.LoraRef(adapter_id=adapter_id, name=name)
    if path is not None and path != "":
        msg.path = str(path)
    if isinstance(fmt, int):
        msg.format = fmt
    else:
        msg.format = _LORA_FORMAT_STR_TO_PROTO.get(str(fmt).lower(), pb.common_pb2.LORA_FORMAT_HF)
    return msg


def _encode_scheduling(req: object) -> pb.request_pb2.SchedulingParams | None:
    sched = getattr(req, "scheduling_params", None)
    conv = getattr(req, "conversation_params", None)
    priority = getattr(req, "priority", None)
    if sched is None and conv is None and priority is None:
        return None
    msg = pb.request_pb2.SchedulingParams()
    has_any = False
    if priority is not None:
        msg.priority = float(priority)
        has_any = True
    if sched is not None:
        dp_rank = getattr(sched, "attention_dp_rank", None)
        if dp_rank is not None:
            msg.attention_dp_rank = int(dp_rank)
            has_any = True
        dp_relax = getattr(sched, "attention_dp_relax", None)
        if dp_relax is not None:
            msg.attention_dp_relax = bool(dp_relax)
            has_any = True
        hierarchy = getattr(sched, "agent_hierarchy", None)
        if hierarchy:
            for agent_type, node_id in hierarchy:
                msg.agent_hierarchy.append(
                    pb.request_pb2.AgentHierarchyNode(
                        agent_type=str(agent_type), node_id=int(node_id)
                    )
                )
            has_any = True
        affinity = getattr(sched, "subagent_affinity_id", None)
        if affinity is not None:
            msg.subagent_affinity_id = str(affinity)
            has_any = True
        conv_id = getattr(sched, "conversation_id", None)
        if conv_id is not None:
            msg.conversation_id = str(conv_id)
            has_any = True
    if conv is not None:
        cid = getattr(conv, "conversation_id", None)
        if cid is not None:
            msg.conversation_id = str(cid)
            has_any = True
    return msg if has_any else None


_VALID_KV_TRANSFER_MODES: frozenset[int] = frozenset(
    {
        pb.request_pb2.KV_TRANSFER_MODE_DRAM,
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    }
)


def _timedelta_or_int_to_u32_ms(dur: object, field_name: str) -> int:
    """Convert a ``datetime.timedelta`` or integer milliseconds value to uint32 ms."""
    if isinstance(dur, bool):
        raise TypeError(f"{field_name} cannot be bool: {dur!r}")
    if isinstance(dur, datetime.timedelta):
        ms = dur // datetime.timedelta(milliseconds=1)
    elif hasattr(dur, "total_seconds"):
        ms = datetime.timedelta(seconds=float(dur.total_seconds())) // datetime.timedelta(
            milliseconds=1
        )
    else:
        ms = int(dur)
    if ms < 0 or ms > 0xFFFFFFFF:
        raise OverflowError(f"{field_name} {ms} out of uint32 range")
    return ms


def _encode_kv_params(req: object) -> Optional[pb.request_pb2.KvParams]:
    salt = getattr(req, "cache_salt", None)
    ret = getattr(req, "kv_cache_retention_config", None)
    hints = getattr(req, "kv_hints", None)
    if salt is None and ret is None and hints is None:
        return None
    msg = pb.request_pb2.KvParams()
    if salt is not None:
        msg.cache_salt = str(salt)
    if ret is not None:
        if isinstance(ret, pb.request_pb2.KvRetention):
            msg.retention.CopyFrom(ret)
        else:
            ranges = getattr(ret, "token_range_retention_configs", None)
            if ranges is None:
                ranges = getattr(ret, "ranges", ())
            for r in ranges or ():
                tr = pb.request_pb2.TokenRangeRetention(
                    token_start=int(getattr(r, "token_start", 0)),
                    priority=int(getattr(r, "priority", 35)),
                )
                te = getattr(r, "token_end", None)
                if te is not None:
                    tr.token_end = int(te)
                dur = getattr(r, "duration_ms", None)
                if dur is not None:
                    tr.duration_ms = _timedelta_or_int_to_u32_ms(
                        dur, "retention.ranges[].duration_ms"
                    )
                msg.retention.ranges.append(tr)
            dec_prio = getattr(ret, "decode_retention_priority", None)
            if dec_prio is None:
                dec_prio = getattr(ret, "decode_priority", 35)
            msg.retention.decode_priority = int(dec_prio if dec_prio is not None else 35)
            dec_dur = getattr(ret, "decode_duration_ms", None)
            if dec_dur is not None:
                msg.retention.decode_duration_ms = _timedelta_or_int_to_u32_ms(
                    dec_dur, "retention.decode_duration_ms"
                )
            tmode = getattr(ret, "transfer_mode", 0)
            if tmode is not None:
                if isinstance(tmode, bool):
                    raise ValueError(f"Unsupported KvCacheTransferMode: {tmode!r}")
                if isinstance(tmode, int):
                    tmode_val = int(tmode)
                    if tmode_val not in _VALID_KV_TRANSFER_MODES:
                        raise ValueError(f"Unsupported KvCacheTransferMode: {tmode!r}")
                    msg.retention.transfer_mode = tmode_val
                elif (
                    hasattr(tmode, "value")
                    and isinstance(tmode.value, int)
                    and not isinstance(tmode.value, bool)
                ):
                    tmode_val = int(tmode.value)
                    if tmode_val not in _VALID_KV_TRANSFER_MODES:
                        raise ValueError(f"Unsupported KvCacheTransferMode: {tmode!r}")
                    msg.retention.transfer_mode = tmode_val
                else:
                    tmode_name = str(getattr(tmode, "name", tmode)).upper()
                    tmode_map = {
                        "DRAM": pb.request_pb2.KV_TRANSFER_MODE_DRAM,
                        "GDS": pb.request_pb2.KV_TRANSFER_MODE_GDS,
                        "POSIX_DEBUG_FALLBACK": (
                            pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK
                        ),
                    }
                    if tmode_name not in tmode_map:
                        raise ValueError(f"Unsupported KvCacheTransferMode: {tmode!r}")
                    msg.retention.transfer_mode = tmode_map[tmode_name]
            directory = getattr(ret, "directory", None)
            if directory is not None:
                msg.retention.directory = str(directory)
    if hints is not None:
        if isinstance(hints, pb.request_pb2.KvHints):
            msg.hints.CopyFrom(hints)
        else:
            # Support KvHintsSnapshot (.wire_json), KvHintsEnvelope, or plain dict
            if hasattr(hints, "wire_json"):
                env_dict = json.loads(hints.wire_json.decode("utf-8"))
            elif hasattr(hints, "model_dump"):
                env_dict = hints.model_dump(mode="json")
            elif isinstance(hints, Mapping):
                env_dict = dict(hints)
            else:
                raise TypeError(f"Unsupported kv_hints type: {type(hints).__name__}")
            known_env = {"protocol_version", "message_id", "actions"}
            msg.hints.protocol_version = str(env_dict.get("protocol_version", "0.1"))
            msg.hints.message_id = str(env_dict.get("message_id", ""))
            extra_env = {k: v for k, v in env_dict.items() if k not in known_env}
            if extra_env:
                msg.hints.extra_fields = json.dumps(
                    extra_env, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            known_act = {"action_id", "action_type", "action_version", "payload"}
            for act in env_dict.get("actions", ()):
                if not isinstance(act, Mapping):
                    raise TypeError(
                        f"Expected mapping for kv_hints action, got {type(act).__name__}"
                    )
                act_msg = pb.request_pb2.KvHintAction(
                    action_id=str(act.get("action_id", "")),
                    action_type=str(act.get("action_type", "")),
                    action_version=str(act.get("action_version", "")),
                    payload=json.dumps(
                        act.get("payload", {}), sort_keys=True, separators=(",", ":")
                    ).encode("utf-8"),
                )
                extra_act = {k: v for k, v in act.items() if k not in known_act}
                if extra_act:
                    act_msg.extra_fields = json.dumps(
                        extra_act, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                msg.hints.actions.append(act_msg)
    return msg


def _encode_trace(headers: object) -> pb.request_pb2.TraceContext | None:
    if not headers:
        return None
    if isinstance(headers, pb.request_pb2.TraceContext):
        return headers
    tp = headers.get("traceparent", "")
    ts = headers.get("tracestate", "")
    if not tp and not ts:
        return None
    return pb.request_pb2.TraceContext(traceparent=str(tp), tracestate=str(ts))


_MM_ITEM_METADATA = "multimodal_encoder_item_metadata"
_MM_EMBEDDINGS = "multimodal_embedding"
_MAX_MODEL_INPUT_DEPTH = 24


def _is_multimodal_tensor(value: object) -> bool:
    if isinstance(value, (RawTensor, pb.common_pb2.TensorRef)):
        return True
    torch_tensor = getattr(sys.modules.get("torch"), "Tensor", ())
    return isinstance(value, torch_tensor)


def _materialize_local_tensor_handle(
    value: object,
    local_handles: dict[tuple[int, int], object] | None = None,
) -> tuple[tuple[int, int], object]:
    """Resolve a REBUILD_LOCAL handle (dict or protobuf) once per request with rollback."""
    local_dict = decode_external_tensor_handle(encode_external_tensor_handle(value))
    key = (int(local_dict["producer_pid"]), int(local_dict["local_token"]))
    if local_handles is not None and key in local_handles:
        return key, local_handles[key]
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm._torch.shared_tensor.shared_tensor import _LocalTensorStore

    token = key[1]
    try:
        tensor = SharedTensorContainer.from_dict(local_dict).get_local_view()
    except RuntimeError as exc:
        raise StrictProtoWireError(
            f"Cannot resolve local tensor handle on serve_engine.v1 wire: {exc}"
        ) from exc

    def _restore_local(tok: int = token, t: object = tensor) -> None:
        with _LocalTensorStore._lock:
            if tok not in _LocalTensorStore._store:
                _LocalTensorStore._store[tok] = t

    _record_encode_rollback(_restore_local)
    if local_handles is not None:
        local_handles[key] = tensor
    return key, tensor


def _encode_model_input(
    dst: pb.request_pb2.ModelInput,
    value: object,
    tensor_ref: Callable[[object], ProtoMessage],
    *,
    encode_handle: Callable[[object], pb.common_pb2.ExternalTensorHandle],
    add_embedding: Callable[[object], int] | None = None,
    local_handles: dict[tuple[int, int], object] | None = None,
    depth: int = 0,
) -> None:
    if depth > _MAX_MODEL_INPUT_DEPTH:
        raise TypeError("Multimodal model_input nesting is too deep")
    if _is_multimodal_tensor(value) or is_external_tensor_handle(value):
        if add_embedding is not None:
            dst.embedding_index = add_embedding(value)
        elif is_local_tensor_handle(value):
            _, tensor = _materialize_local_tensor_handle(value, local_handles)
            dst.tensor.CopyFrom(tensor_ref(tensor))
        elif is_external_tensor_handle(value):
            dst.external_tensor.CopyFrom(encode_handle(value))
        else:
            dst.tensor.CopyFrom(tensor_ref(value))
    elif value is None:
        dst.null_value.SetInParent()
    elif isinstance(value, bool):
        dst.bool_value = value
    elif isinstance(value, int):
        dst.i64_value = value
    elif isinstance(value, float):
        dst.f64_value = value
    elif isinstance(value, str):
        dst.string_value = value
    elif isinstance(value, bytes):
        dst.bytes_value = value
    elif isinstance(value, Mapping):
        dst.mapping.SetInParent()
        # An embedding item dict can also contain model-specific metadata tensors.
        item = "mm_embeddings" in value
        for key, val in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Unsupported model_input mapping key: {key!r}")
            _encode_model_input(
                dst.mapping.entries.add(path=key),
                val,
                tensor_ref,
                encode_handle=encode_handle,
                add_embedding=add_embedding if not item or key == "mm_embeddings" else None,
                local_handles=local_handles,
                depth=depth + 1,
            )
    elif isinstance(value, (list, tuple)):
        if isinstance(value, list) and all(type(v) is int for v in value):
            dst.i64_list.values.extend(value)
        elif isinstance(value, list) and all(type(v) is float for v in value):
            dst.f64_list.values.extend(value)
        else:
            dst.sequence.is_tuple = isinstance(value, tuple)
            for v in value:
                _encode_model_input(
                    dst.sequence.values.add(),
                    v,
                    tensor_ref,
                    encode_handle=encode_handle,
                    add_embedding=add_embedding,
                    local_handles=local_handles,
                    depth=depth + 1,
                )
    else:
        raise TypeError(f"Unsupported model_input value at {dst.path!r}: {type(value).__name__}")


def _decode_model_input(
    msg: pb.request_pb2.ModelInput,
    tensor_ref: Callable[[ProtoMessage], object],
    decode_handle: Callable[[pb.common_pb2.ExternalTensorHandle], object],
    embeddings: Sequence[object] = (),
    referenced_embeddings: Optional[set[int]] = None,
) -> object:
    kind = msg.WhichOneof("value")
    if kind == "tensor":
        return tensor_ref(msg.tensor)
    if kind == "external_tensor":
        return decode_handle(msg.external_tensor)
    if kind == "embedding_index":
        if msg.embedding_index >= len(embeddings):
            raise ValueError("Multimodal embedding index is out of range")
        if referenced_embeddings is not None:
            referenced_embeddings.add(msg.embedding_index)
        return embeddings[msg.embedding_index]
    if kind == "sequence":
        values = [
            _decode_model_input(v, tensor_ref, decode_handle, embeddings, referenced_embeddings)
            for v in msg.sequence.values
        ]
        return tuple(values) if msg.sequence.is_tuple else values
    if kind == "mapping":
        return _decode_model_input_mapping(
            msg.mapping.entries, tensor_ref, decode_handle, embeddings, referenced_embeddings
        )
    if kind in ("i64_list", "f64_list"):
        return list(getattr(msg, kind).values)
    if kind == "null_value":
        return None
    if kind is None:
        raise ValueError(f"Model input {msg.path!r} has no value")
    return getattr(msg, kind)


def _decode_model_input_mapping(
    entries: Sequence[pb.request_pb2.ModelInput],
    tensor_ref: Callable[[ProtoMessage], object],
    decode_handle: Callable[[pb.common_pb2.ExternalTensorHandle], object],
    embeddings: Sequence[object] = (),
    referenced_embeddings: Optional[set[int]] = None,
) -> dict[str, object]:
    out = {}
    for entry in entries:
        if entry.path in out:
            raise ValueError(f"Duplicate multimodal model_input path {entry.path!r}")
        out[entry.path] = _decode_model_input(
            entry, tensor_ref, decode_handle, embeddings, referenced_embeddings
        )
    return out


def _encode_item_metadata(meta: object, dst: pb.request_pb2.MultimodalItemMetadata) -> None:
    refs = getattr(meta, "item_refs", None)
    if refs is None:
        raise TypeError("Multimodal item metadata must supply item_refs")
    dst.SetInParent()
    for mod, idx in refs:
        dst.item_refs.add(modality=mod, index=idx)
    for field in ("encoder_token_lengths", "output_embedding_lengths"):
        lengths = getattr(meta, field, None)
        if lengths is not None:
            getattr(dst, field).values.extend(lengths)
    for mod, fields in (getattr(meta, "input_partitions", None) or {}).items():
        if not fields:
            dst.empty_partition_modalities.append(mod)
        for name, part in fields.items():
            pmsg = dst.partitions.add(modality=mod, field=name)
            axis = part.item_axis
            if axis is not None:
                if axis < 0:
                    pmsg.negative_item_axis = axis
                else:
                    pmsg.item_axis = axis
            if part.item_lengths is not None:
                pmsg.item_lengths.extend(part.item_lengths)
                pmsg.has_item_lengths = not part.item_lengths


def _set_embedding_item_metadata(msg: pb.request_pb2.MultimodalInput) -> None:
    """Associate embedding tensors with prompt items when the layout is one-to-one."""
    refs = msg.item_metadata.item_refs
    if not msg.embedding_items or (refs and len(refs) != len(msg.embedding_items)):
        return
    indices = {(ref.modality, ref.index): i for i, ref in enumerate(refs)}
    order = list(range(len(msg.embedding_items)))
    if msg.embedding_structure.WhichOneof("value") == "mapping":
        # Modality groups can be stored in a different order from prompt items.
        groups = msg.embedding_structure.mapping.entries
        if groups and all((group.path, 0) in indices for group in groups):
            order = [
                indices[ref.modality, ref.index]
                for group in groups
                for ref in sorted(refs, key=lambda ref: ref.index)
                if ref.modality == group.path
            ]
    if len(order) != len(msg.embedding_items):
        return
    for emb, i in zip(msg.embedding_items, order):
        if refs:
            emb.modality = refs[i].modality
        if len(msg.items) == len(msg.embedding_items):
            emb.item_hash = msg.items[i].hash
            emb.prompt_offset = msg.items[i].position
            emb.token_length = msg.items[i].length


def _encode_legacy_multimodal_inputs(
    mm_data: Mapping,
    msg: pb.request_pb2.MultimodalInput,
    tensor_ref: Callable[[object], ProtoMessage],
    encode_handle: Callable[[object], pb.common_pb2.ExternalTensorHandle],
    *,
    local_handles: dict[tuple[int, int], object] | None = None,
) -> None:
    # v1.2 peers cannot receive typed exports. Resolve CPU and local leases by
    # value, leaving them restorable until the containing request has been sent.
    if local_handles is None:
        local_handles = {}

    def _is_shared_tensor_dict(obj: object) -> bool:
        return is_local_tensor_handle(obj) or (
            isinstance(obj, Mapping)
            and "method_key" in obj
            and ("tensor_size" in obj and ("storage_handle" in obj or "local_token" in obj))
        )

    def _restore_cpu_handles(handles: list[tuple[dict[str, object], object]]) -> None:
        if not handles:
            return
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

        failed_exc: Exception | None = None
        for orig_dict, tensor in reversed(handles):
            try:
                rebuilt_dict = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
            except Exception as exc:
                if failed_exc is None:
                    failed_exc = exc
                continue
            orig_dict.clear()
            orig_dict.update(rebuilt_dict)
        handles.clear()
        if failed_exc is not None:
            err = StrictProtoWireError(
                f"Failed to restore shared tensor handle on serve_engine.v1 rollback: {failed_exc}"
            )
            err._unrecoverable_export = True
            raise err from failed_exc

    restorable_cpu_handles: list[tuple[dict[str, object], object]] = []
    resolved_handles: dict[int, object] = {}

    def _resolve_shared_tensor_dict(obj: object) -> object:
        if is_local_tensor_handle(obj):
            _, tensor = _materialize_local_tensor_handle(obj, local_handles)
            return tensor
        obj_id = id(obj)
        if obj_id in resolved_handles:
            return resolved_handles[obj_id]
        assert isinstance(obj, Mapping)
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
        from tensorrt_llm._torch.shared_tensor.shared_tensor import (
            _SharedTensorRebuildMethodRegistry,
        )

        method_key = obj.get("method_key")
        is_cpu = method_key == _SharedTensorRebuildMethodRegistry.REBUILD_CPU and isinstance(
            obj, dict
        )
        consumed_cpu = False
        try:
            container = SharedTensorContainer.from_dict(dict(obj))
            if is_cpu:
                # from_dict() has consumed the one-shot CPU handle; clear in place so error
                # cleanup cannot double-release it if get_local_view() fails.
                consumed_cpu = True
                obj.clear()
            tensor = container.get_local_view()
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            err = StrictProtoWireError(
                f"Cannot resolve shared tensor handle on serve_engine.v1 wire: {exc}"
            )
            if consumed_cpu:
                err._unrecoverable_export = True
            raise err from exc
        resolved_handles[obj_id] = tensor
        if is_cpu:
            restorable_cpu_handles.append((obj, tensor))
        return tensor

    def _validate_shared_tensor_dict(path: str, obj: object) -> None:
        if is_local_tensor_handle(obj):
            encode_external_tensor_handle(obj)
            return
        if not isinstance(obj, Mapping):
            return
        from tensorrt_llm._torch.shared_tensor.shared_tensor import (
            _SharedTensorRebuildMethodRegistry,
        )

        # CUDA IPC handles exported by this process cannot be reopened via get_local_view() in
        # the exporting process (cuIpcOpenEventHandle returns CUDA_ERROR_INVALID_CONTEXT). Reject
        # REBUILD_CUDA up front during read-only pre-validation before any sibling REBUILD_CPU
        # shared-memory handle in the same multimodal_data is consumed.
        if obj.get("method_key") == _SharedTensorRebuildMethodRegistry.REBUILD_CUDA:
            raise StrictProtoWireError(
                f"model_input {path!r} holds a REBUILD_CUDA SharedTensorContainer handle that "
                "cannot be resolved in the exporting process on serve_engine.v1 wire"
            )

    def _validate_model_inputs(prefix: str, obj: object, depth: int = 0) -> None:
        if depth > _MAX_MODEL_INPUT_DEPTH:
            raise TypeError("Multimodal model_input nesting is too deep")
        if isinstance(obj, Mapping):
            if prefix and not obj:
                raise TypeError(f"model_input {prefix!r} is an empty mapping")
            for k, v in obj.items():
                if k == "multimodal_encoder_item_metadata":
                    continue
                if (
                    not isinstance(k, str)
                    or "." in k
                    or k == "__list__"
                    or k.startswith("__str__:")
                ):
                    raise TypeError(f"model_input key {k!r} under {prefix!r} has no path form")
                path = f"{prefix}.{k}" if prefix else str(k)
                if _is_shared_tensor_dict(v):
                    _validate_shared_tensor_dict(path, v)
                    continue
                if isinstance(v, Mapping):
                    _validate_model_inputs(path, v, depth + 1)
                else:
                    _validate_model_input_value(path, v)

    def _is_numpy_value(val: object) -> bool:
        np_mod = sys.modules.get("numpy")
        return np_mod is not None and isinstance(val, (np_mod.generic, np_mod.ndarray))

    def _validate_model_input_value(path: str, val: object) -> None:
        if val is None:
            return  # Encode its presence so the v1.3 feature check can reject it.
        if isinstance(val, tuple):
            raise TypeError(
                f"model_input {path!r} holds tuple, which would decode as list on serve_engine.v1 wire"
            )
        if _is_numpy_value(val):
            raise TypeError(
                f"model_input {path!r} holds numpy value ({type(val).__name__}), which cannot "
                "round-trip losslessly on serve_engine.v1 wire"
            )
        if isinstance(val, (bool, int, float, str)):
            return
        if _is_shared_tensor_dict(val):
            _validate_shared_tensor_dict(path, val)
            return
        if isinstance(val, (RawTensor, pb.common_pb2.TensorRef)) or hasattr(val, "shape"):
            return
        if isinstance(val, list):
            if len(val) == 0:
                return
            if any(isinstance(x, tuple) or _is_numpy_value(x) for x in val):
                raise TypeError(f"Unsupported model_input list element type at {path!r}: {val!r}")
            if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
                return
            if all(isinstance(x, float) for x in val):
                return
            if all(
                isinstance(x, (RawTensor, pb.common_pb2.TensorRef, bool, int, float, str))
                or hasattr(x, "shape")
                or _is_shared_tensor_dict(x)
                for x in val
            ):
                for idx_i, elem in enumerate(val):
                    _validate_model_input_value(f"{path}.__list__.{idx_i}", elem)
                return
            raise TypeError(f"Unsupported model_input list at {path!r}: {val!r}")
        raise TypeError(f"Unsupported model_input value at {path!r}: {type(val).__name__}")

    def _flatten_model_inputs(prefix: str, obj: object) -> None:
        # Paths join nested keys with '.', and the decoder rebuilds the nesting from them, so a
        # structure the paths cannot express raises TypeError (auto mode then pickles).
        if isinstance(obj, Mapping):
            if prefix and not obj:
                raise TypeError(f"model_input {prefix!r} is an empty mapping")
            for k, v in obj.items():
                if k == "multimodal_encoder_item_metadata":
                    _encode_item_metadata(v, msg.item_metadata)
                    continue
                if (
                    not isinstance(k, str)
                    or "." in k
                    or k == "__list__"
                    or k.startswith("__str__:")
                ):
                    raise TypeError(f"model_input key {k!r} under {prefix!r} has no path form")
                path = f"{prefix}.{k}" if prefix else str(k)
                if id(v) in resolved_handles or _is_shared_tensor_dict(v):
                    _append_model_input(path, _resolve_shared_tensor_dict(v))
                elif isinstance(v, Mapping):
                    _flatten_model_inputs(path, v)
                else:
                    _append_model_input(path, v)

    def _append_model_input(path: str, value: object) -> None:
        if id(value) in resolved_handles or _is_shared_tensor_dict(value):
            value = _resolve_shared_tensor_dict(value)
        if (
            isinstance(value, list)
            and value
            and not (
                all(type(item) is int for item in value)
                or all(type(item) is float for item in value)
            )
        ):
            for index, item in enumerate(value):
                _append_model_input(f"{path}.__list__.{index}", item)
        else:
            _encode_model_input(
                msg.model_inputs.add(path=path),
                value,
                tensor_ref,
                encode_handle=encode_handle,
                local_handles=local_handles,
            )

    _validate_model_inputs("", mm_data)
    _record_encode_rollback(lambda: _restore_cpu_handles(restorable_cpu_handles))
    _flatten_model_inputs("", mm_data)


def _encode_multimodal(
    mm_params: object,
    *,
    delivery_pref: Sequence[int],
    max_inline_bytes: int,
    blob_store: Optional[_BlobStoreProtocol],
    session_id: int,
    handle: int,
    legacy_multimodal: bool = False,
    encode_handle: Callable[
        [object], pb.common_pb2.ExternalTensorHandle
    ] = encode_external_tensor_handle,
) -> pb.request_pb2.MultimodalInput | None:
    """Encode MultimodalInput (MEDIA or PREPROCESSED + CAP-20 extensions + large tensors)."""
    if mm_params is None:
        return None
    if isinstance(mm_params, pb.request_pb2.MultimodalInput):
        return mm_params

    msg = pb.request_pb2.MultimodalInput()

    # Check MEDIA mode first
    media_items = getattr(mm_params, "media", None)
    if media_items is None and isinstance(mm_params, Mapping):
        media_items = mm_params.get("media")
    if media_items:
        msg.mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
        for idx, item in enumerate(media_items):
            if isinstance(item, pb.request_pb2.MediaItem):
                msg.media.append(item)
                continue
            get_f = (
                (lambda k, d=None, o=item: o.get(k, d))
                if isinstance(item, Mapping)
                else (lambda k, d=None, o=item: getattr(o, k, d))
            )
            mod = get_f("modality", "image")
            mod_enum = (
                mod
                if isinstance(mod, int)
                else _MODALITY_STR_TO_PROTO.get(str(mod).lower(), pb.common_pb2.MODALITY_IMAGE)
            )
            mi = pb.request_pb2.MediaItem(
                modality=mod_enum,
                mime_type=str(get_f("mime_type", "") or ""),
                placeholder_index=int(get_f("placeholder_index", idx)),
            )
            uid = get_f("uuid")
            if uid is not None:
                mi.uuid = str(uid)
            url = get_f("url")
            data = get_f("data")
            blob = get_f("blob")
            if blob is not None:
                if isinstance(blob, pb.common_pb2.BlobLocation):
                    mi.blob.CopyFrom(blob)
                else:
                    mi.blob.blob_id = int(blob["blob_id"])
                    mi.blob.size = int(blob.get("size", 0))
                    if blob.get("digest"):
                        mi.blob.digest = bytes(blob["digest"])
            elif url is not None:
                mi.url = str(url)
            elif data is not None:
                raw_data = bytes(data)
                if len(raw_data) > max_inline_bytes and blob_store is not None:
                    loc = cast(
                        pb.common_pb2.BlobLocation,
                        blob_store.put_blob(raw_data, session_id=session_id, handle=handle),
                    )
                    _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
                    mi.blob.CopyFrom(loc)
                else:
                    mi.data = raw_data
            msg.media.append(mi)

        io_opts = (
            mm_params.get("io_options")
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "io_options", None)
        )
        if io_opts:
            msg.io_options.CopyFrom(wc.dict_to_typed_extension("mm.io", dict(io_opts)))
        proc_opts = (
            mm_params.get("processor_options")
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "processor_options", None)
        )
        if proc_opts:
            msg.processor_options.CopyFrom(
                wc.dict_to_typed_extension("mm.processor", dict(proc_opts))
            )
        return msg

    # PREPROCESSED mode (native MultimodalParams or dict)
    msg.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mm_input = (
        mm_params.get("multimodal_input")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "multimodal_input", None)
    )
    mm_data = (
        mm_params.get("multimodal_data")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "multimodal_data", None)
    )
    io_opts = (
        mm_params.get("io_options")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "io_options", None)
    )
    proc_opts = (
        mm_params.get("processor_options")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "processor_options", None)
    )
    if io_opts:
        msg.io_options.CopyFrom(wc.dict_to_typed_extension("mm.io", dict(io_opts)))
    if proc_opts:
        msg.processor_options.CopyFrom(wc.dict_to_typed_extension("mm.processor", dict(proc_opts)))

    # Items
    if mm_input is not None:
        hashes = getattr(mm_input, "multimodal_hashes", ()) or ()
        positions = getattr(mm_input, "multimodal_positions", ()) or ()
        lengths = getattr(mm_input, "multimodal_lengths", ()) or ()
        uuids = getattr(mm_input, "multimodal_uuids", None)
        if not legacy_multimodal:
            msg.has_null_uuids = uuids is not None and all(uuid is None for uuid in uuids)
        offsets = getattr(mm_input, "multimodal_item_run_cu_offsets", None)
        run_pos = getattr(mm_input, "multimodal_run_positions", None) or ()
        run_len = getattr(mm_input, "multimodal_run_lengths", None) or ()
        if not (len(hashes) == len(positions) == len(lengths)):
            raise ValueError(
                "Mismatched multimodal item metadata lengths: "
                f"hashes={len(hashes)}, positions={len(positions)}, lengths={len(lengths)}"
            )
        for i, h in enumerate(hashes):
            if isinstance(h, (bytes, bytearray)):
                h_bytes = bytes(h)
            else:
                h_bytes = struct.pack(f"<{len(h)}i", *[int(v) for v in h])
            item_msg = pb.request_pb2.MultimodalItem(
                hash=h_bytes,
                position=int(positions[i]),
                length=int(lengths[i]),
            )
            if uuids is not None and i < len(uuids) and uuids[i] is not None:
                item_msg.uuid = str(uuids[i])
            if offsets is not None and i + 1 < len(offsets):
                r0, r1 = int(offsets[i]), int(offsets[i + 1])
                item_msg.run_positions.extend(int(p) for p in run_pos[r0:r1])
                item_msg.run_lengths.extend(int(x) for x in run_len[r0:r1])
            msg.items.append(item_msg)

    def tensor_ref(value: object) -> ProtoMessage:
        return encode_tensor_ref(
            value,
            delivery_pref=delivery_pref,
            max_inline_bytes=max_inline_bytes,
            blob_store=blob_store,
            session_id=session_id,
            handle=handle,
        )

    embedding_indices: dict[object, int] = {}
    local_handles: dict[tuple[int, int], object] = {}

    def add_embedding(value: object) -> int:
        if is_local_tensor_handle(value):
            local_key, tensor = _materialize_local_tensor_handle(value, local_handles)
            key: object = ("local", *local_key)
            if key in embedding_indices:
                return embedding_indices[key]
            index = len(msg.embedding_items)
            embedding_indices[key] = index
            emb = msg.embedding_items.add()
            emb.tensor.CopyFrom(tensor_ref(tensor))
            return index
        key = id(value)
        if key in embedding_indices:
            return embedding_indices[key]
        index = len(msg.embedding_items)
        embedding_indices[key] = index
        emb = msg.embedding_items.add()
        if is_external_tensor_handle(value):
            emb.handle.CopyFrom(encode_handle(value))
        else:
            emb.tensor.CopyFrom(tensor_ref(value))
        return index

    def flatten_model_inputs(prefix: str, values: Mapping, depth: int = 0) -> None:
        # Keep qualified paths for ordinary model inputs. New typed value branches
        # describe tuples, nested sequence entries, nulls and empty mappings.
        if depth > _MAX_MODEL_INPUT_DEPTH:
            raise TypeError("Multimodal model_input nesting is too deep")
        for key, value in values.items():
            if (
                not isinstance(key, str)
                or not key
                or "." in key
                or key == "__list__"
                or key.startswith("__str__:")
            ):
                raise TypeError(f"model_input key {key!r} under {prefix!r} has no path form")
            if not prefix and key == _MM_ITEM_METADATA and value is not None:
                _encode_item_metadata(value, msg.item_metadata)
                continue
            if not prefix and key == _MM_EMBEDDINGS and value is not None:
                continue
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, Mapping) and value and not is_external_tensor_handle(value):
                flatten_model_inputs(path, value, depth + 1)
            else:
                _encode_model_input(
                    msg.model_inputs.add(path=path),
                    value,
                    tensor_ref,
                    encode_handle=encode_handle,
                    local_handles=local_handles,
                )

    embeddings = (
        mm_params.get("embeddings")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "embeddings", None)
    )
    # Older mapping-based callers supply indexed embedding pairs for field 7.
    if (
        isinstance(mm_params, Mapping)
        and isinstance(embeddings, (list, tuple))
        and embeddings
        and all(
            (isinstance(entry, tuple) and len(entry) == 2 and type(entry[0]) is int)
            or (isinstance(entry, Mapping) and {"item_index", "tensor"} <= entry.keys())
            for entry in embeddings
        )
    ):
        for entry in embeddings:
            index, tensor = (
                (entry["item_index"], entry["tensor"]) if isinstance(entry, Mapping) else entry
            )
            msg.embeddings.add(item_index=index, tensor=tensor_ref(tensor))
        embeddings = None
    if mm_data is not None:
        if not isinstance(mm_data, Mapping):
            raise TypeError("Multimodal data must be a mapping")
        if _MM_EMBEDDINGS in mm_data and mm_data[_MM_EMBEDDINGS] is not None:
            embeddings = mm_data[_MM_EMBEDDINGS]
        if legacy_multimodal:
            _encode_legacy_multimodal_inputs(
                mm_data, msg, tensor_ref, encode_handle, local_handles=local_handles
            )
            if _MM_EMBEDDINGS in mm_data and embeddings is mm_data[_MM_EMBEDDINGS]:
                embeddings = None
        else:
            flatten_model_inputs("", mm_data)

    explicit_meta = (
        mm_params.get("item_metadata")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "item_metadata", None)
    )
    if explicit_meta is not None and not msg.HasField("item_metadata"):
        _encode_item_metadata(explicit_meta, msg.item_metadata)
    if embeddings is not None:
        if msg.embeddings:
            raise TypeError("Multiple representations of multimodal embeddings")
        msg.mode = pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS
        _encode_model_input(
            msg.embedding_structure,
            embeddings,
            tensor_ref,
            encode_handle=encode_handle,
            add_embedding=add_embedding,
            local_handles=local_handles,
        )
        _set_embedding_item_metadata(msg)

    runtime = (
        mm_params.get("multimodal_runtime")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "multimodal_runtime", None)
    )
    if runtime is not None:
        msg.runtime.past_seen_token_num = runtime.past_seen_token_num
        msg.runtime.chunk_end_pos = runtime.chunk_end_pos
        msg.runtime.embed_mask_cumsum.CopyFrom(tensor_ref(runtime.embed_mask_cumsum))
    input_offset = (
        mm_params.get("input_ids_start_offset")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "input_ids_start_offset", None)
    )
    if input_offset:
        msg.input_ids_start_offset = input_offset

    return msg


def multimodal_requires_v1_3(mm: pb.request_pb2.MultimodalInput) -> bool:
    """Whether a peer before v1.3 would drop any multimodal request data."""
    return (
        mm.mode == pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS
        or any(field.number >= 9 for field, _ in mm.ListFields())
        or any(any(field.number >= 9 for field, _ in mi.ListFields()) for mi in mm.model_inputs)
        or bool(mm.item_metadata.empty_partition_modalities)
        or any(
            p.has_item_lengths or p.HasField("negative_item_axis")
            for p in mm.item_metadata.partitions
        )
    )


def uncarried_field_reason(req: object) -> Optional[str]:
    """Return why the request sets a field serve_engine.v1 cannot carry, if any."""
    if getattr(req, "prompt_adapter_request", None) is not None:
        return "its prompt_adapter_request is deprecated and unsupported by the PyTorch engine"
    mm_params = getattr(req, "multimodal_params", None)
    if mm_params is not None and not isinstance(mm_params, Mapping):
        if getattr(mm_params, "media", None):
            return (
                "its multimodal_params.media cannot be reconstructed into native "
                "MultimodalParams on the worker"
            )
        if isinstance(mm_params, pb.request_pb2.MultimodalInput):
            if mm_params.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA or mm_params.media:
                return (
                    "its MULTIMODAL_MODE_MEDIA input cannot be reconstructed into native "
                    "MultimodalParams on the worker"
                )
    return None


def encode_generation_requests(
    requests: Sequence[object],
    *,
    consumed_frame_seq: int = 0,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    delivery_pref: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    strict: bool = True,
    legacy_multimodal: bool = False,
) -> pb.session_pb2.ClientMessage:
    """Encode GenerationRequest objects into session_pb2.ClientMessage(submit_batch=...).

    Raises DisaggNotSupportedError for a request whose disaggregated-serving state has no
    serve_engine.v1 field (see disagg_codec.unsupported_request_reason), and
    StrictProtoWireError for one that sets a field with no serve_engine.v1 field
    (``uncarried_field_reason``). SHM segments written for a batch that raises are unlinked.
    """
    cmsg = pb.session_pb2.ClientMessage()
    batch = cmsg.submit_batch
    batch.consumed_frame_seq = int(consumed_frame_seq)
    seen_handles: set[int] = set()
    written_shm: list[pb.common_pb2.ShmLocation] = []
    outer_shm = getattr(_UNTRACKED_SHM, "locations", None)
    _UNTRACKED_SHM.locations = written_shm
    rollback_journal = _EncodeRollbackJournal()
    outer_journal: Optional[_EncodeRollbackJournal] = getattr(
        _TRACKED_ENCODE_ROLLBACK, "journal", None
    )
    _TRACKED_ENCODE_ROLLBACK.journal = rollback_journal
    encoded = False
    try:
        _encode_requests_into(
            batch,
            requests,
            seen_handles,
            blob_store=blob_store,
            session_id=session_id,
            delivery_pref=delivery_pref,
            max_inline_bytes=max_inline_bytes,
            strict=strict,
            legacy_multimodal=legacy_multimodal,
        )
        encoded = True
    finally:
        try:
            if not encoded:
                unlink_untracked_shm(written_shm)
                written_shm = []
                rollback_journal.rollback()
        finally:
            _UNTRACKED_SHM.locations = outer_shm
            if outer_shm is not None:
                outer_shm.extend(written_shm)
            _TRACKED_ENCODE_ROLLBACK.journal = outer_journal
            if encoded and outer_journal is not None:
                outer_journal.extend(rollback_journal)
    return cmsg


def _encode_requests_into(
    batch: pb.session_pb2.SubmitBatch,
    requests: Sequence[object],
    seen_handles: set[int],
    *,
    blob_store: Optional[_BlobStoreProtocol],
    session_id: int,
    delivery_pref: Sequence[int],
    max_inline_bytes: int,
    strict: bool,
    legacy_multimodal: bool,
) -> None:
    from . import disagg_codec

    for idx, req in enumerate(requests):
        if isinstance(req, pb.request_pb2.Request):
            if not req.HasField("handle"):
                raise ValueError("Request missing required handle")
            handle = int(req.handle)
            if handle in seen_handles:
                raise ValueError(f"Duplicate handle {handle} within SubmitBatch")
            seen_handles.add(handle)
            batch.requests.append(req)
            continue

        handle = getattr(req, "id", None)
        if handle is None:
            handle = getattr(req, "handle", idx)
        handle = int(handle)
        if handle in seen_handles:
            raise ValueError(f"Duplicate handle {handle} within SubmitBatch")
        seen_handles.add(handle)

        uncarried = uncarried_field_reason(req)
        if uncarried is not None:
            raise StrictProtoWireError(
                f"Request {handle} cannot use the serve_engine.v1 ZeroMQ wire: {uncarried}"
            )

        sp = req.sampling_params
        prompt_tokens = _extract_tokens_list(getattr(req, "prompt_token_ids", None))
        enc_tokens = _extract_tokens_list(getattr(req, "encoder_input_token_ids", None))

        reason = disagg_codec.unsupported_request_reason(req)
        if reason is not None:
            raise disagg_codec.DisaggNotSupportedError(
                f"Request {handle} cannot use the serve_engine.v1 ZeroMQ wire: {reason}"
            )
        dp = getattr(req, "disaggregated_params", None)
        tail = getattr(req, "_prompt_tail_tokens", 0)
        omitted = len(prompt_tokens) - tail if 0 < tail < len(prompt_tokens) else 0
        req_pe = getattr(req, "prompt_embeds", None)
        dp_pe = getattr(dp, "prompt_embeds", None) if dp is not None else None
        if omitted and (req_pe is not None or dp_pe is not None):
            raise ValueError("Prompt-tail omission is not supported with prompt_embeds")
        full_prompt_len = len(prompt_tokens)
        if omitted:
            prompt_tokens = prompt_tokens[omitted:]
        phase, disagg_msg = disagg_codec.encode_request_disagg(
            dp, prompt_tail_omitted_tokens=omitted
        )
        signed_ho = getattr(dp, "signed_handoff", None) if dp is not None else None
        handoff_pe = None
        if phase == pb.common_pb2.PHASE_GENERATION_ONLY and isinstance(
            signed_ho, pb.disagg_pb2.SignedHandoff
        ):
            handoff_pe = disagg_codec.decode_handoff(signed_ho)["prompt_embeds"]
            if handoff_pe is not None:
                if omitted:
                    raise ValueError("Prompt-tail omission is not supported with prompt_embeds")
                if int(handoff_pe.positions[-1]) >= full_prompt_len:
                    raise ValueError("SignedHandoff prompt_embeds positions exceed prompt length")

        pb_req = batch.requests.add()
        pb_req.handle = handle
        req_id_str = str(getattr(req, "request_id", "") or "")
        if req_id_str:
            pb_req.request_id = req_id_str
        _extend_sfixed32_tokens(pb_req.prompt_tokens, prompt_tokens)
        _extend_sfixed32_tokens(pb_req.encoder_input_tokens, enc_tokens)
        pb_req.phase = phase
        pb_req.streaming = bool(getattr(req, "streaming", False))
        if disagg_msg is not None:
            pb_req.disagg.CopyFrom(disagg_msg)

        if req_pe is not None or dp_pe is not None:
            from .prompt_embeds_codec import (
                encode_prompt_embeds,
                prompt_embeds_identity_equal,
                validate_native_prompt_embeds,
            )

            validated_dp_pe = (
                validate_native_prompt_embeds(
                    dp_pe, require_identity_only=True, prompt_len=full_prompt_len
                )
                if dp_pe is not None
                else None
            )
            validated_req_pe = (
                validate_native_prompt_embeds(req_pe, prompt_len=full_prompt_len)
                if req_pe is not None
                else None
            )
            if (
                validated_req_pe is not None
                and validated_dp_pe is not None
                and not prompt_embeds_identity_equal(validated_req_pe, validated_dp_pe)
            ):
                raise ValueError(
                    "Request.prompt_embeds and disaggregated_params.prompt_embeds identities "
                    "do not match"
                )
            if handoff_pe is not None:
                if validated_dp_pe is not None and not prompt_embeds_identity_equal(
                    validated_dp_pe, handoff_pe
                ):
                    raise ValueError(
                        "disaggregated_params.prompt_embeds does not match SignedHandoff"
                    )
                if validated_req_pe is not None and not prompt_embeds_identity_equal(
                    validated_req_pe, handoff_pe
                ):
                    raise ValueError("Request.prompt_embeds does not match SignedHandoff")
            is_gen_first = (
                disagg_msg is not None
                and disagg_msg.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            )
            wire_pe = None
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                if isinstance(signed_ho, pb.disagg_pb2.SignedHandoff):
                    if handoff_pe is None:
                        wire_pe = (
                            validated_req_pe if validated_req_pe is not None else validated_dp_pe
                        )
                elif is_gen_first:
                    wire_pe = validated_req_pe if validated_req_pe is not None else validated_dp_pe
                elif validated_dp_pe is None:
                    wire_pe = validated_req_pe
                # Context-first with dp_pe and no pre-existing SignedHandoff already carries
                # the identity in KvHandoff.prompt_embeds (field 23).
            else:
                wire_pe = validated_req_pe
            if wire_pe is not None:
                pb_req.prompt_embeds.CopyFrom(
                    encode_prompt_embeds(
                        wire_pe,
                        phase=phase,
                        prompt_len=full_prompt_len,
                        encode_tensor=lambda t: encode_tensor_ref(
                            t,
                            delivery_pref=delivery_pref,
                            max_inline_bytes=max_inline_bytes,
                            blob_store=blob_store,
                            session_id=session_id,
                            handle=handle,
                        ),
                    )
                )

        q_age = getattr(req, "queue_age_us", None)
        if q_age is None:
            q_age = disagg_codec.queue_age_us_from_params(dp)
        if q_age is not None:
            pb_req.queue_age_us = int(q_age)

        arr_time = getattr(req, "arrival_time", None)
        if arr_time is not None:
            arr_s = (
                float(arr_time.total_seconds())
                if hasattr(arr_time, "total_seconds")
                else float(arr_time)
            )
            if arr_s >= 0.0:
                pb_req.arrival_time_ns = int(round(arr_s * 1e9))
        else:
            arr_ns = getattr(req, "arrival_time_ns", None)
            if arr_ns is not None:
                pb_req.arrival_time_ns = int(arr_ns)

        # Sampling & Stop populated directly in-place on pb_req (avoids submessage CopyFrom).
        _encode_sampling_params(sp, pb_req.sampling)
        _encode_stop_params(sp, pb_req.stop)

        # Output options
        out_msg = _encode_output_options(sp, req)
        if out_msg is not None:
            pb_req.output.CopyFrom(out_msg)

        # Named logits processors (strict rejects arbitrary callables)
        proc_names = _encode_processors(sp, req, pb_req.stop, strict=strict)
        if proc_names:
            pb_req.logits_processors.extend(proc_names)

        # Guided decoding
        gd_msg = _encode_guided_decoding(getattr(sp, "guided_decoding", None))
        if gd_msg is not None:
            pb_req.guided.CopyFrom(gd_msg)

        # LoRA
        lora_msg = _encode_lora(getattr(req, "lora_request", None))
        if lora_msg is not None:
            pb_req.lora.CopyFrom(lora_msg)

        # Scheduling
        sched_msg = _encode_scheduling(req)
        if sched_msg is not None:
            pb_req.sched.CopyFrom(sched_msg)

        # KV
        kv_msg = _encode_kv_params(req)
        if kv_msg is not None:
            pb_req.kv.CopyFrom(kv_msg)

        # Trace
        trace_msg = _encode_trace(getattr(req, "trace_headers", None))
        if trace_msg is not None:
            pb_req.trace.CopyFrom(trace_msg)

        # Same-process dictionaries can appear in both processor inputs and the E/P handoff.
        encoded_handles: dict[int, pb.common_pb2.ExternalTensorHandle] = {}
        mm_params = getattr(req, "multimodal_params", None)
        pre_encoded_handles: list[object] = list(request_tensor_handles(req))
        if isinstance(mm_params, pb.request_pb2.MultimodalInput):
            pre_encoded_handles.extend(external_tensor_handles_in(mm_params))
        elif mm_params is not None and not isinstance(mm_params, Mapping):
            pre_encoded_handles.extend(
                _collect_external_tensor_handles(getattr(mm_params, "embeddings", None))
            )
        used_indices: set[int] = {
            int(existing.request_export_index)
            for existing in pre_encoded_handles
            if isinstance(existing, pb.common_pb2.ExternalTensorHandle)
            and existing.HasField("request_export_index")
        }
        next_index = 0

        def encode_handle(value: object) -> pb.common_pb2.ExternalTensorHandle:
            nonlocal next_index
            if isinstance(value, pb.common_pb2.ExternalTensorHandle) and value.HasField(
                "request_export_index"
            ):
                descriptor = encode_external_tensor_handle(value)
                used_indices.add(int(descriptor.request_export_index))
                return descriptor
            key = id(value)
            if key not in encoded_handles:
                descriptor = encode_external_tensor_handle(value)
                if descriptor is value:
                    copied = pb.common_pb2.ExternalTensorHandle()
                    copied.CopyFrom(descriptor)
                    descriptor = copied
                while next_index in used_indices:
                    next_index += 1
                descriptor.request_export_index = next_index
                used_indices.add(next_index)
                next_index += 1
                encoded_handles[key] = descriptor
            return encoded_handles[key]

        mm_msg = _encode_multimodal(
            mm_params,
            delivery_pref=delivery_pref,
            max_inline_bytes=max_inline_bytes,
            blob_store=blob_store,
            session_id=session_id,
            handle=handle,
            legacy_multimodal=legacy_multimodal,
            encode_handle=encode_handle,
        )
        if mm_msg is not None:
            pb_req.mm.CopyFrom(mm_msg)
        if dp is not None:
            handoff = (
                disagg_msg.handoff
                if legacy_multimodal and disagg_msg is not None and disagg_msg.HasField("handoff")
                else None
            )
            disagg_codec.encode_request_multimodal(
                dp, pb_req.mm, legacy_handoff=handoff, encode_handle=encode_handle
            )


# ============================================================================
# Request Decoding (SubmitBatch -> list[DecodedRequest])
# ============================================================================


def _decode_sampling_params(msg: pb.request_pb2.SamplingParams) -> dict[str, object]:
    out: dict[str, object] = {
        "num_sequences": int(msg.num_sequences) if msg.num_sequences else 1,
        "beam_width": int(msg.beam_width) if msg.beam_width else 0,
        "num_return_beams": int(msg.num_return_beams) if msg.HasField("num_return_beams") else None,
        "beam_width_array": list(msg.beam_width_array) if msg.beam_width_array else None,
        "decoder_output_token_prefix": tuple(msg.decoder_output_token_prefix),
        "logprobs_mode": _PROTO_TO_LOGPROBS_MODE_STR.get(msg.logprobs_mode, "raw"),
    }
    for fname in (
        "watermarking",
        "temperature",
        "top_k",
        "top_p",
        "top_p_decay",
        "top_p_min",
        "top_p_reset_ids",
        "min_p",
        "seed",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "prompt_ignore_length",
        "no_repeat_ngram_size",
        "length_penalty",
        "early_stopping",
        "beam_search_diversity_rate",
    ):
        out[fname] = getattr(msg, fname) if msg.HasField(fname) else None
    out["logit_bias"] = [(int(lb.token_id), float(lb.bias)) for lb in msg.logit_bias]
    if msg.HasField("use_beam_search"):
        out["use_beam_search"] = bool(msg.use_beam_search)
    return out


def _decode_stop_params(msg: pb.request_pb2.StopParams) -> dict[str, object]:
    return {
        "max_tokens": int(msg.max_tokens) if msg.HasField("max_tokens") else None,
        "min_tokens": int(msg.min_tokens) if msg.HasField("min_tokens") else None,
        "end_id": int(msg.end_id) if msg.HasField("end_id") else None,
        "pad_id": int(msg.pad_id) if msg.HasField("pad_id") else None,
        "ignore_eos": bool(msg.ignore_eos),
        "sequences": [list(s.tokens) for s in msg.sequences],
        "bad_sequences": [list(s.tokens) for s in msg.bad_sequences],
        "begin_suppress_token_ids": list(msg.begin_suppress_token_ids),
        "suppress_token_ids": list(msg.suppress_token_ids),
    }


def _decode_output_options(msg: pb.request_pb2.OutputOptions) -> dict[str, object]:
    logprob_rank_val = bool(msg.logprob_rank) if msg.HasField("logprob_rank") else True
    return {
        "logprobs": int(msg.logprobs) if msg.HasField("logprobs") else None,
        "logprob_rank": logprob_rank_val,
        "prompt_logprob_rank": (
            bool(msg.prompt_logprob_rank)
            if msg.HasField("prompt_logprob_rank")
            else logprob_rank_val
        ),
        "prompt_logprobs": int(msg.prompt_logprobs) if msg.HasField("prompt_logprobs") else None,
        "tensors": {
            "context_logits": bool(msg.tensors.context_logits),
            "generation_logits": bool(msg.tensors.generation_logits),
            "encoder_output": bool(msg.tensors.encoder_output),
            "routed_experts": bool(msg.tensors.routed_experts),
            "additional_context": list(msg.tensors.additional_context),
            "additional_generation": list(msg.tensors.additional_generation),
        },
        "metrics": {
            "perf": bool(msg.metrics.perf),
            "time_breakdown": bool(msg.metrics.time_breakdown),
            "decoding_stats": bool(msg.metrics.decoding_stats),
        },
        "return_expanded_prompt": bool(msg.return_expanded_prompt),
    }


def _decode_guided(msg: pb.request_pb2.GuidedDecoding) -> Optional[dict[str, object]]:
    kind = msg.WhichOneof("kind")
    if kind is None:
        return None
    if kind == "choice":
        return {"kind": "choice", "choices": list(msg.choice.choices)}
    return {"kind": kind, "value": getattr(msg, kind)}


def _decode_multimodal(
    msg: pb.request_pb2.MultimodalInput,
    *,
    blob_store: Optional[_BlobStoreProtocol],
    session_id: int,
    unlink_shm: bool,
    prefer_torch: bool,
    decode_handle: Callable[[pb.common_pb2.ExternalTensorHandle], object],
) -> Optional[dict[str, object]]:
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        if (
            msg.media
            or msg.HasField("io_options")
            or msg.HasField("processor_options")
            or msg.items
            or msg.model_inputs
            or msg.embeddings
            or msg.HasField("item_metadata")
            or msg.has_null_uuids
            or msg.embedding_items
            or msg.HasField("embedding_structure")
            or msg.HasField("runtime")
            or msg.HasField("input_ids_start_offset")
        ):
            raise ValueError("MULTIMODAL_MODE_NONE cannot carry multimodal payload fields")
        return None
    mode_name = {
        pb.request_pb2.MULTIMODAL_MODE_MEDIA: "media",
        pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED: "preprocessed",
        pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS: "embeddings",
    }.get(msg.mode)
    if mode_name is None:
        raise ValueError(f"Unsupported multimodal mode: {msg.mode}")
    res: dict[str, object] = {
        "mode": mode_name,
        "io_options": wc.typed_extension_to_dict(msg.io_options)
        if msg.HasField("io_options")
        else {},
        "processor_options": (
            wc.typed_extension_to_dict(msg.processor_options)
            if msg.HasField("processor_options")
            else {}
        ),
    }
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
        if msg.embeddings or msg.embedding_items or msg.HasField("embedding_structure"):
            raise ValueError("MULTIMODAL_MODE_MEDIA cannot carry multimodal embeddings")
        media_list = []
        for item in msg.media:
            src_kind = item.WhichOneof("source")
            entry: dict[str, object] = {
                "modality": _PROTO_TO_MODALITY_STR.get(item.modality, "image"),
                "mime_type": item.mime_type,
                "uuid": item.uuid if item.HasField("uuid") else None,
                "placeholder_index": int(item.placeholder_index),
                "source_kind": src_kind,
            }
            if src_kind == "url":
                entry["url"] = item.url
            elif src_kind == "data":
                entry["data"] = bytes(item.data)
            elif src_kind == "blob":
                entry["blob_id"] = int(item.blob.blob_id)
                if blob_store is not None:
                    raw, digest = blob_store.get_blob(item.blob.blob_id, session_id=session_id)
                    if item.blob.digest and bytes(item.blob.digest) != digest:
                        raise ValueError(f"Media blob {item.blob.blob_id} digest mismatch")
                    entry["data"] = raw
            media_list.append(entry)
        res["media"] = media_list
        return res

    def tensor_ref(ref: ProtoMessage) -> object:
        return decode_tensor_ref(
            ref,
            blob_store=blob_store,
            session_id=session_id,
            unlink_shm=unlink_shm,
            prefer_torch=prefer_torch,
        )

    res["items"] = [
        {
            "hash": bytes(it.hash),
            "hash_i32": list(struct.unpack(f"<{len(it.hash) // 4}i", it.hash))
            if len(it.hash) % 4 == 0
            else [],
            "uuid": it.uuid if it.HasField("uuid") else None,
            "position": int(it.position),
            "length": int(it.length),
            "run_positions": list(it.run_positions),
            "run_lengths": list(it.run_lengths),
        }
        for it in msg.items
    ]
    res["has_null_uuids"] = msg.has_null_uuids
    res["model_inputs"] = _decode_model_input_mapping(msg.model_inputs, tensor_ref, decode_handle)
    has_v13_embeddings = bool(msg.embedding_items or msg.HasField("embedding_structure"))
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED and has_v13_embeddings:
        raise ValueError(
            "MULTIMODAL_MODE_PREPROCESSED cannot carry embedding_items or embedding_structure"
        )
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_EMBEDDINGS and (
        not (msg.embeddings or has_v13_embeddings)
        or (
            msg.HasField("embedding_structure")
            and msg.embedding_structure.WhichOneof("value") == "null_value"
        )
    ):
        raise ValueError("MULTIMODAL_MODE_EMBEDDINGS requires an embeddings payload")
    if msg.embeddings and has_v13_embeddings:
        raise ValueError("Multiple representations of multimodal embeddings")
    if msg.embeddings:
        ordered = sorted(msg.embeddings, key=lambda emb: emb.item_index)
        if len({emb.item_index for emb in ordered}) != len(ordered):
            raise ValueError("Duplicate legacy multimodal embedding index")
        res["legacy_embeddings"] = True
        res["embeddings"] = [
            {"item_index": emb.item_index, "tensor": tensor_ref(emb.tensor)} for emb in ordered
        ]
    elif msg.embedding_items or msg.HasField("embedding_structure"):
        embeddings = []
        for emb in msg.embedding_items:
            payload = emb.WhichOneof("payload")
            if payload == "tensor":
                embeddings.append(tensor_ref(emb.tensor))
            elif payload == "handle":
                embeddings.append(decode_handle(emb.handle))
            else:
                raise ValueError("Multimodal embedding item has no tensor or handle")
        if msg.HasField("embedding_structure"):
            referenced_embeddings: set[int] = set()
            res["embeddings"] = _decode_model_input(
                msg.embedding_structure,
                tensor_ref,
                decode_handle,
                embeddings,
                referenced_embeddings,
            )
            if len(referenced_embeddings) != len(embeddings):
                raise ValueError("Unreferenced multimodal embedding_items in embedding_structure")
        else:
            res["embeddings"] = embeddings
        if (
            not msg.items
            and msg.embedding_items
            and all(
                emb.item_hash and emb.HasField("prompt_offset") and emb.HasField("token_length")
                for emb in msg.embedding_items
            )
        ):
            if any(len(emb.item_hash) != 32 for emb in msg.embedding_items):
                raise ValueError("Multimodal embedding hash must contain 32 bytes")
            res["items"] = [
                {
                    "hash_i32": list(struct.unpack("<8i", emb.item_hash)),
                    "position": emb.prompt_offset,
                    "length": emb.token_length,
                }
                for emb in msg.embedding_items
            ]

    if msg.HasField("runtime"):
        res["runtime"] = {
            "past_seen_token_num": msg.runtime.past_seen_token_num,
            "chunk_end_pos": msg.runtime.chunk_end_pos,
            "embed_mask_cumsum": tensor_ref(msg.runtime.embed_mask_cumsum),
        }
    res["input_ids_start_offset"] = msg.input_ids_start_offset

    if msg.HasField("item_metadata"):
        im = msg.item_metadata
        res["item_metadata"] = {
            "item_refs": [(r.modality, int(r.index)) for r in im.item_refs],
            "empty_partition_modalities": list(im.empty_partition_modalities),
            "encoder_token_lengths": (
                list(im.encoder_token_lengths.values)
                if im.HasField("encoder_token_lengths")
                else None
            ),
            "output_embedding_lengths": (
                list(im.output_embedding_lengths.values)
                if im.HasField("output_embedding_lengths")
                else None
            ),
            "partitions": [
                {
                    "modality": p.modality,
                    "field": p.field,
                    "item_axis": (
                        p.negative_item_axis
                        if p.HasField("negative_item_axis")
                        else p.item_axis
                        if p.HasField("item_axis")
                        else None
                    ),
                    "item_lengths": (
                        list(p.item_lengths) if p.item_lengths or p.has_item_lengths else None
                    ),
                }
                for p in im.partitions
            ],
        }
    else:
        res["item_metadata"] = None
    return res


def decode_request_proto(
    req: pb.request_pb2.Request,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
) -> DecodedRequest:
    """Decode one request_pb2.Request into a DecodedRequest."""
    from . import disagg_codec

    decoded_handles: dict[int, tuple[pb.common_pb2.ExternalTensorHandle, dict]] = {}

    def decode_handle(value: pb.common_pb2.ExternalTensorHandle) -> dict:
        if not value.HasField("request_export_index"):
            return decode_external_tensor_handle(value)
        index = value.request_export_index
        if index not in decoded_handles:
            decoded_handles[index] = (value, decode_external_tensor_handle(value))
        original, descriptor = decoded_handles[index]
        if value != original:
            raise ValueError("Conflicting descriptors for the same request export index")
        return descriptor

    try:
        if not req.HasField("handle"):
            raise ValueError("Request missing required handle")
        disagg = disagg_codec.decode_request_disagg(
            req, prefer_torch=prefer_torch, decode_handle=decode_handle
        )
        sampling = _decode_sampling_params(req.sampling)
        stop = _decode_stop_params(req.stop)
        output = _decode_output_options(req.output)
        guided = _decode_guided(req.guided) if req.HasField("guided") else None
        lora = None
        if req.HasField("lora"):
            lora = {
                "adapter_id": int(req.lora.adapter_id),
                "name": req.lora.name,
                "path": req.lora.path if req.lora.HasField("path") else None,
                "format": _PROTO_TO_LORA_FORMAT_STR.get(req.lora.format, "hf"),
            }
        sched = None
        if req.HasField("sched"):
            s = req.sched
            sched = {
                "priority": float(s.priority) if s.HasField("priority") else None,
                "attention_dp_rank": (
                    int(s.attention_dp_rank) if s.HasField("attention_dp_rank") else None
                ),
                "attention_dp_relax": (
                    bool(s.attention_dp_relax) if s.HasField("attention_dp_relax") else None
                ),
                "agent_hierarchy": [(n.agent_type, int(n.node_id)) for n in s.agent_hierarchy],
                "subagent_affinity_id": (
                    s.subagent_affinity_id if s.HasField("subagent_affinity_id") else None
                ),
                "conversation_id": s.conversation_id if s.HasField("conversation_id") else None,
            }
        trace = None
        if req.HasField("trace"):
            trace = {
                "traceparent": req.trace.traceparent,
                "tracestate": req.trace.tracestate,
            }
        kv = None
        if req.HasField("kv"):
            kv = {
                "cache_salt": req.kv.cache_salt if req.kv.HasField("cache_salt") else None,
                "retention": None,
                "hints": None,
            }
            if req.kv.HasField("retention"):
                r = req.kv.retention
                kv["retention"] = {
                    "ranges": [
                        {
                            "token_start": int(tr.token_start),
                            "token_end": int(tr.token_end) if tr.HasField("token_end") else None,
                            "priority": int(tr.priority),
                            "duration_ms": (
                                int(tr.duration_ms) if tr.HasField("duration_ms") else None
                            ),
                        }
                        for tr in r.ranges
                    ],
                    "decode_priority": int(r.decode_priority),
                    "decode_duration_ms": (
                        int(r.decode_duration_ms) if r.HasField("decode_duration_ms") else None
                    ),
                    "transfer_mode": int(r.transfer_mode),
                    "directory": r.directory if r.HasField("directory") else None,
                }
            if req.kv.HasField("hints"):
                h = req.kv.hints

                def _decode_json_object(raw: bytes, field_name: str) -> dict[str, object]:
                    parsed = json.loads(raw.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"kv.hints.{field_name} must decode to a JSON object, got "
                            f"{type(parsed).__name__}"
                        )
                    return parsed

                kv["hints"] = {
                    "protocol_version": h.protocol_version,
                    "message_id": h.message_id,
                    "extra_fields": (
                        _decode_json_object(h.extra_fields, "extra_fields")
                        if h.HasField("extra_fields")
                        else None
                    ),
                    "actions": [
                        {
                            "action_id": a.action_id,
                            "action_type": a.action_type,
                            "action_version": a.action_version,
                            "payload": _decode_json_object(a.payload, "actions[].payload")
                            if a.payload
                            else {},
                            "extra_fields": (
                                _decode_json_object(a.extra_fields, "actions[].extra_fields")
                                if a.HasField("extra_fields")
                                else None
                            ),
                        }
                        for a in h.actions
                    ],
                }
        mm = (
            _decode_multimodal(
                req.mm,
                blob_store=blob_store,
                session_id=session_id,
                unlink_shm=unlink_shm,
                prefer_torch=prefer_torch,
                decode_handle=decode_handle,
            )
            if req.HasField("mm")
            else None
        )

        handoff_pe = disagg.get("prompt_embeds") if disagg is not None else None
        has_req_pe = req.HasField("prompt_embeds")
        omitted = req.disagg.prompt_tail_omitted_tokens
        if omitted and (has_req_pe or handoff_pe is not None):
            raise ValueError("Prompt-tail omission is not supported with prompt_embeds")
        full_prompt_len = len(req.prompt_tokens) + omitted
        prompt_embeds = None
        if has_req_pe:
            from .prompt_embeds_codec import decode_prompt_embeds

            def _decode_pe_tensor(ref: pb.common_pb2.TensorRef) -> object:
                return decode_tensor_ref(
                    ref,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                    prefer_torch=True,
                )

            prompt_embeds = decode_prompt_embeds(
                req.prompt_embeds,
                phase=int(req.phase),
                prompt_len=full_prompt_len,
                decode_tensor=_decode_pe_tensor,
            )
        if handoff_pe is not None:
            if int(handoff_pe.positions[-1]) >= full_prompt_len:
                raise ValueError(
                    f"KvHandoff.prompt_embeds position {int(handoff_pe.positions[-1])} "
                    f"out of bounds for prompt length {full_prompt_len}"
                )
            if prompt_embeds is not None:
                from .prompt_embeds_codec import prompt_embeds_identity_equal

                if not prompt_embeds_identity_equal(prompt_embeds, handoff_pe):
                    raise ValueError(
                        "Request.prompt_embeds and KvHandoff.prompt_embeds identities do not match"
                    )
                if prompt_embeds.embeds is None:
                    prompt_embeds = handoff_pe
            else:
                prompt_embeds = handoff_pe
    except Exception:
        if unlink_shm:
            unlink_untracked_shm(shm_locations_in(req))
        raise

    return DecodedRequest(
        handle=int(req.handle),
        request_id=req.request_id,
        prompt_tokens=list(req.prompt_tokens),
        encoder_input_tokens=list(req.encoder_input_tokens),
        streaming=bool(req.streaming),
        queue_age_us=int(req.queue_age_us) if req.HasField("queue_age_us") else None,
        sampling=sampling,
        stop=stop,
        output=output,
        guided=guided,
        lora=lora,
        logits_processors=list(req.logits_processors),
        sched=sched,
        trace=trace,
        kv=kv,
        mm=mm,
        disagg=disagg,
        arrival_time_ns=int(req.arrival_time_ns) if req.HasField("arrival_time_ns") else None,
        raw_proto=req,
        prompt_tail_omitted_tokens=omitted,
        prompt_embeds=prompt_embeds,
    )


def decode_submit_batch(
    batch: pb.session_pb2.SubmitBatch | pb.session_pb2.ClientMessage,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
) -> list[DecodedRequest]:
    """Decode session_pb2.SubmitBatch (or ClientMessage) into list[DecodedRequest].

    Raises ValueError for an unknown phase, a GENERATION_ONLY request without a handoff, and
    DisaggNotSupportedError for a signed handoff (this wire accepts integrity scheme NONE only).
    """
    if isinstance(batch, pb.session_pb2.ClientMessage):
        if batch.WhichOneof("payload") != "submit_batch":
            raise ValueError(
                f"Expected submit_batch ClientMessage, got {batch.WhichOneof('payload')!r}"
            )
        batch = batch.submit_batch

    return [
        decode_request_proto(
            req,
            blob_store=blob_store,
            session_id=session_id,
            unlink_shm=unlink_shm,
            prefer_torch=prefer_torch,
        )
        for req in batch.requests
    ]


# ============================================================================
# CancelBatch Codec
# ============================================================================


def encode_cancel_batch(
    handles: Sequence[int] = (),
    *,
    reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
    reasons: Optional[Sequence[int]] = None,
    all_flag: bool = False,
    all_reason: Optional[int] = None,
    consumed_frame_seq: int = 0,
) -> pb.session_pb2.ClientMessage:
    """Encode a CancelBatch inside session_pb2.ClientMessage."""
    cb = pb.session_pb2.CancelBatch(
        all=bool(all_flag),
        all_reason=int(all_reason if all_reason is not None else reason),
        consumed_frame_seq=int(consumed_frame_seq),
    )
    for i, h in enumerate(handles):
        r = int(reasons[i]) if (reasons is not None and i < len(reasons)) else int(reason)
        cb.cancels.append(pb.session_pb2.CancelItem(handle=int(h), reason=r))
    return pb.session_pb2.ClientMessage(cancel_batch=cb)


def decode_cancel_batch(
    msg: pb.session_pb2.CancelBatch | pb.session_pb2.ClientMessage,
) -> DecodedCancelBatch:
    """Decode session_pb2.CancelBatch (or ClientMessage) into DecodedCancelBatch."""
    if isinstance(msg, pb.session_pb2.ClientMessage):
        if msg.WhichOneof("payload") != "cancel_batch":
            raise ValueError(
                f"Expected cancel_batch ClientMessage, got {msg.WhichOneof('payload')!r}"
            )
        msg = msg.cancel_batch
    return DecodedCancelBatch(
        cancels=[(int(c.handle), int(c.reason)) for c in msg.cancels],
        all=bool(msg.all),
        all_reason=int(msg.all_reason),
        consumed_frame_seq=int(msg.consumed_frame_seq),
    )


# ============================================================================
# PromptLogprobs columnar codec (supports inline, sharded has_more, SHM, BLOB)
# ============================================================================


@dataclasses.dataclass(slots=True)
class _FallbackLogprob:
    """Duck-typed fallback for tensorrt_llm.executor.logprobs.Logprob."""

    logprob: float
    rank: Optional[int] = None


if TYPE_CHECKING:
    from tensorrt_llm.executor.logprobs import Logprob as ZmqLogprob
else:
    try:
        from tensorrt_llm.executor.logprobs import Logprob as ZmqLogprob
    except ImportError:
        ZmqLogprob = _FallbackLogprob


def _pick_out_of_topk_fallback(
    raw_items: Sequence[tuple[int, float, int]],
) -> tuple[int, float, int]:
    """Choose the target (tid, lp, rank) from raw_items when the supplied target_tid is absent."""
    n_items = len(raw_items)
    if n_items >= 2:
        # 1. Rank strictly > n_items is unconditionally out-of-top-k.
        for it in raw_items:
            if it[2] > n_items:
                return it
        # 2. Duplicate rank marks an appended out-of-top-k target tied with a top-k candidate.
        seen_ranks: set[int] = set()
        for it in raw_items:
            if it[2] > 0:
                if it[2] in seen_ranks:
                    return it
                seen_ranks.add(it[2])
        # 3. Rank == n_items covers out-of-top-k rank == k + 1 while remaining lossless for
        #    pure top-k dicts (decode restores ranks 1..n_items).
        for it in raw_items:
            if it[2] == n_items:
                return it
    return raw_items[0]


def _split_logprob_entry(
    entry: Mapping[int | str, object], target_tid: int
) -> tuple[int, float, int, list[tuple[int, float]]]:
    """Split a native {token_id: Logprob} entry into (resolved_tid, sampled_lp, sampled_rank, topk_cands).

    Native logprob dicts store up to ``k`` top-k candidates (ranks 1..k) plus the
    sampled/target token if it fell outside top-k (rank > k, or tied with a top-k candidate).
    Keeping only the in-top-k candidates in ``topk_cands`` lets the columnar decoder reconstruct
    exact 1..k ranks for the top-k entries and restore the out-of-top-k target token with its
    full-vocab ``sampled_rank``.
    """
    chosen_lp = float("nan")
    chosen_rank = 0
    found_target = False
    raw_items: list[tuple[int, float, int]] = []
    for cid, lp_obj in entry.items():
        cid_i = int(cid)
        lp_val = float(getattr(lp_obj, "logprob", lp_obj))
        rk_val = int(getattr(lp_obj, "rank", 0) or 0)
        if cid_i == target_tid:
            found_target = True
            chosen_lp = lp_val
            chosen_rank = rk_val
        raw_items.append((cid_i, lp_val, rk_val))
    if not found_target and raw_items:
        fallback = _pick_out_of_topk_fallback(raw_items)
        target_tid = fallback[0]
        chosen_lp = fallback[1]
        chosen_rank = fallback[2]

    # When the entry holds only the target token (k=0), omit topk_cands so the decoder
    # restores {target_tid: Logprob(sampled_lp, chosen_rank)} from the sampled/rank columns.
    if len(raw_items) == 1 and raw_items[0][0] == target_tid and chosen_rank != 0:
        return target_tid, chosen_lp, chosen_rank, []

    # Separate in-top-k candidates from an appended out-of-top-k target token.
    non_target_count = sum(1 for cid_i, _, _ in raw_items if cid_i != target_tid)
    target_outside_topk = chosen_rank > 0 and chosen_rank > non_target_count + 1
    if not target_outside_topk and non_target_count > 0:
        non_target_ranks = [rk for cid_i, _, rk in raw_items if cid_i != target_tid and rk > 0]
        if len(non_target_ranks) == non_target_count:
            # Either non-target entries already occupy 1..k (covers tied target rank <= k,
            # out-of-top-k rank == k + 1, or an unranked target alongside ranked 1..k top-k
            # candidates), or all non-target ranks are <= k while target rank > k (covers tied
            # top-k candidates like [1, 1] with target rank 3).
            if sorted(non_target_ranks) == list(range(1, non_target_count + 1)) or (
                chosen_rank > non_target_count and max(non_target_ranks) <= non_target_count
            ):
                target_outside_topk = True

    cands_with_rank = [
        (cid_i, lp_val, rk_val)
        for cid_i, lp_val, rk_val in raw_items
        if not (target_outside_topk and cid_i == target_tid)
    ]
    if any(rk > 0 for _, _, rk in cands_with_rank):
        cands_with_rank.sort(
            key=lambda item: (item[2] if item[2] > 0 else len(cands_with_rank) + 1)
        )
    cands = [(cid_i, lp_val) for cid_i, lp_val, _ in cands_with_rank]
    return target_tid, chosen_lp, chosen_rank, cands


def _infer_prompt_logprob_target_id(entry: object) -> int:
    """Infer the target token id from a prompt_logprobs entry when prompt_token_ids are unavailable."""
    if not isinstance(entry, Mapping) or not entry:
        return 0
    raw_items = [
        (int(cid), float(getattr(lp_obj, "logprob", lp_obj)), int(getattr(lp_obj, "rank", 0) or 0))
        for cid, lp_obj in entry.items()
    ]
    return _pick_out_of_topk_fallback(raw_items)[0]


def encode_prompt_logprobs(
    entries: Sequence[object],
    target_token_ids: Sequence[int],
    *,
    start: int = 0,
    has_more: bool = False,
    max_inline_bytes: int = 0,
    delivery_pref: Sequence[int] = (pb.common_pb2.TENSOR_DELIVERY_INLINE,),
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    handle: Optional[int] = None,
) -> pb.output_pb2.PromptLogprobs:
    """Encode prompt logprobs into output_pb2.PromptLogprobs (inline, SHM, or Blob)."""
    count = len(entries)
    if len(target_token_ids) != count:
        raise ValueError(
            f"target_token_ids length {len(target_token_ids)} != entries length {count}"
        )
    ids: list[int] = [int(t) for t in target_token_ids]
    sampled: list[float] = []
    ranks: list[int] = []
    topk_offsets: list[int] = [0]
    topk_ids: list[int] = []
    topk_lps: list[float] = []
    has_rank = False
    has_topk = False

    for idx, entry in enumerate(entries):
        tid = ids[idx]
        if isinstance(entry, (int, float)):
            sampled.append(float(entry))
            ranks.append(0)
            topk_offsets.append(len(topk_ids))
        elif isinstance(entry, Mapping):
            resolved_tid, chosen_lp, chosen_rank, cands = _split_logprob_entry(entry, tid)
            ids[idx] = resolved_tid
            for cid_i, lp_val in cands:
                topk_ids.append(cid_i)
                topk_lps.append(lp_val)
            if chosen_rank != 0:
                has_rank = True
            if cands:
                has_topk = True
            sampled.append(chosen_lp)
            ranks.append(chosen_rank)
            topk_offsets.append(len(topk_ids))
        else:
            raise TypeError(f"Unsupported prompt_logprobs entry type: {type(entry).__name__}")

    inline_msg = pb.output_pb2.PromptLogprobs(
        start=int(start),
        count=count,
        has_more=bool(has_more),
    )
    if count > 0:
        inline_msg.ids = wc._pack_array("i", ids)
        inline_msg.sampled = wc._pack_array("f", sampled)
        if has_rank:
            inline_msg.rank = wc._pack_array("I", ranks)
        if has_topk:
            inline_msg.topk_offsets = wc._pack_array("I", topk_offsets)
            inline_msg.topk_ids = wc._pack_array("i", topk_ids)
            inline_msg.topk_logprobs = wc._pack_array("f", topk_lps)

    # Check if we need sideband SHM / BLOB delivery
    if max_inline_bytes > 0 and inline_msg.ByteSize() > max_inline_bytes:
        raw = inline_msg.SerializeToString()
        out = pb.output_pb2.PromptLogprobs(start=int(start), count=count, has_more=bool(has_more))
        for pref in delivery_pref:
            if pref == pb.common_pb2.TENSOR_DELIVERY_SHM:
                loc = wc.write_shm_bytes(raw)
                out.shm.CopyFrom(loc)
                if blob_store is not None and handle is not None:
                    blob_store.track_shm(session_id, handle, loc)
                    _record_tracked_shm(blob_store, int(session_id), int(handle), loc)
                else:
                    _record_untracked_shm(loc)
                return out
            if pref == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH and blob_store is not None:
                loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
                _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
                out.blob.CopyFrom(loc)
                return out
        if blob_store is not None:
            loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
            _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
            out.blob.CopyFrom(loc)
            return out
    return inline_msg


def decode_prompt_logprobs(
    msg: pb.output_pb2.PromptLogprobs,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    _allow_indirection: bool = True,
) -> dict[str, object]:
    """Decode output_pb2.PromptLogprobs (inline, SHM, or Blob) into structured prompt logprobs."""
    ref_kind = msg.WhichOneof("payload_ref")
    if ref_kind == "shm":
        if not _allow_indirection:
            raise ValueError("Nested PromptLogprobs.shm indirection is not allowed")
        raw = wc.read_shm_bytes(msg.shm, unlink=unlink_shm)
        inner = pb.output_pb2.PromptLogprobs()
        try:
            inner.ParseFromString(raw)
        except DecodeError as exc:
            raise ValueError(f"Malformed indirect PromptLogprobs.shm payload: {exc}") from exc
        return decode_prompt_logprobs(
            inner,
            blob_store=blob_store,
            session_id=session_id,
            _allow_indirection=False,
        )
    if ref_kind == "blob":
        if not _allow_indirection:
            raise ValueError("Nested PromptLogprobs.blob indirection is not allowed")
        if blob_store is None:
            raise ValueError("Cannot decode PromptLogprobs.blob without blob_store")
        raw, digest = blob_store.get_blob(msg.blob.blob_id, session_id=session_id)
        if msg.blob.digest and bytes(msg.blob.digest) != digest:
            raise ValueError("PromptLogprobs blob SHA-256 verification failed")
        inner = pb.output_pb2.PromptLogprobs()
        try:
            inner.ParseFromString(raw)
        except DecodeError as exc:
            raise ValueError(f"Malformed indirect PromptLogprobs.blob payload: {exc}") from exc
        return decode_prompt_logprobs(
            inner,
            blob_store=blob_store,
            session_id=session_id,
            _allow_indirection=False,
        )

    count = int(msg.count)
    if count == 0:
        return {
            "start": int(msg.start),
            "count": 0,
            "has_more": bool(msg.has_more),
            "entries": [],
            "ids": [],
        }
    ids = wc._unpack_col(msg.ids, "i", count, "prompt_logprobs.ids")
    sampled = wc._unpack_col(msg.sampled, "f", count, "prompt_logprobs.sampled")
    ranks = (
        wc._unpack_col(msg.rank, "I", count, "prompt_logprobs.rank") if msg.rank else [0] * count
    )
    if msg.topk_offsets:
        offs = wc._unpack_col(msg.topk_offsets, "I", count + 1, "prompt_logprobs.topk_offsets")
        if offs[0] != 0:
            raise ValueError(f"prompt_logprobs.topk_offsets[0]={offs[0]} != 0")
        for i in range(count):
            if offs[i] > offs[i + 1]:
                raise ValueError(
                    f"prompt_logprobs.topk_offsets not monotonic at {i}: {offs[i]} > {offs[i + 1]}"
                )
        total = offs[-1]
        t_ids = wc._unpack_col(msg.topk_ids, "i", total, "prompt_logprobs.topk_ids")
        t_lps = wc._unpack_col(msg.topk_logprobs, "f", total, "prompt_logprobs.topk_logprobs")
        entries: list[float | dict[int, ZmqLogprob]] = []
        for i in range(count):
            c0, c1 = offs[i], offs[i + 1]
            if c0 == c1 and ranks[i] == 0:
                entries.append(float(sampled[i]))
                continue
            tid = ids[i]
            # Preserve native prompt_logprobs order (executor/logprobs.py): top-k candidates
            # in rank order, with an out-of-top-k target token appended at the end.
            d: dict[int, ZmqLogprob] = {}
            target_in_topk = False
            for r_idx, ci in enumerate(range(c0, c1), 1):
                cid = t_ids[ci]
                if cid == tid:
                    target_in_topk = True
                    d[cid] = ZmqLogprob(logprob=t_lps[ci], rank=ranks[i] or None)
                else:
                    d[cid] = ZmqLogprob(logprob=t_lps[ci], rank=r_idx)
            if not target_in_topk:
                d[tid] = ZmqLogprob(logprob=sampled[i], rank=ranks[i] or None)
            entries.append(d)
    else:
        entries = [
            {ids[i]: ZmqLogprob(logprob=sampled[i], rank=ranks[i] or None)}
            if ranks[i] != 0
            else sampled[i]
            for i in range(count)
        ]
    return {
        "start": int(msg.start),
        "count": count,
        "has_more": bool(msg.has_more),
        "entries": entries,
        "ids": ids,
    }


# ============================================================================
# Duck-typed response objects compatible with GenerationResult._handle_response
# ============================================================================


@dataclasses.dataclass(slots=True)
class ZmqStepResult:
    """Duck-typed match for LlmResult consumed by GenerationResult._handle_response / _handle_sequence."""

    is_final: bool = False
    is_request_done: bool = False
    sequence_index: int = 0
    output_token_ids: list[list[int]] = dataclasses.field(default_factory=lambda: [[]])
    cum_log_probs: Optional[list[float]] = None
    log_probs: Optional[list[list[float | dict[int, ZmqLogprob]]]] = None
    finish_reasons: list[object] = dataclasses.field(
        default_factory=lambda: [_resolve_finish_reason_enum(0)]
    )
    stop_index: int = wc.NO_STOP_INDEX
    replace_from: int = wc.NO_REPLACE_FROM
    row_flags: int = 0
    context_phase_params: object = None
    signed_handoff: object = None
    context_logits: object = None
    generation_logits: object = None
    encoder_output: object = None
    routed_experts: object = None
    additional_context_outputs: Optional[dict[str, object]] = None
    additional_generation_outputs: Optional[dict[str, object]] = None
    request_perf_metrics: object = None
    time_breakdown_metrics: Optional[dict[str, object]] = None
    cached_tokens: int = 0
    ctx_computed_tokens: int = 0
    ctx_first_begin: int = -1
    ctx_num_chunks: int = 0
    decoding_iter: int = 0
    avg_decoded_tokens_per_iter: Optional[float] = None
    per_pos_drafted: Optional[list[int]] = None
    per_pos_accepted: Optional[list[int]] = None
    spec_dec_totals: Optional[tuple[int, int]] = None
    ctx_usage: Optional[dict[str, object]] = None
    usage: Optional[dict[str, int]] = None
    remote_tail_start: Optional[int] = None
    first_gen_log_probs: Optional[list[object]] = None
    first_gen_logits: Optional[list[object]] = None
    mm_embedding_handles: object = None
    mrope_position_ids: object = None
    mrope_position_deltas: object = None
    mrope_position_ids_handle: object = None
    mrope_position_deltas_handle: object = None
    prompt_logprobs: Optional[dict[str, object]] = None
    expanded_prompt_tokens: Optional[list[int]] = None
    prompt_len: Optional[int] = None
    effective_max_tokens: Optional[int] = None
    max_tokens_clamped: bool = False
    cancel_reason: int = 0
    streaming_tensor_ranges: list[tuple[int, str, tuple[int, int], object]] = dataclasses.field(
        default_factory=list
    )


class _FastZmqStepResult:
    """Slotted hot-path ZmqStepResult constructed by C++ decode_step_server_message_fast.

    Only the 13 per-step attributes occupy per-instance slots; cold/extra attributes resolve to
    read-only class defaults matching ``ZmqStepResult``, avoiding 30+ unnecessary slot stores on
    every decoded decode step while remaining fully compatible with ``GenerationResult._handle_response``.
    """

    __slots__ = (
        "is_final",
        "is_request_done",
        "sequence_index",
        "output_token_ids",
        "cum_log_probs",
        "log_probs",
        "finish_reasons",
        "stop_index",
        "replace_from",
        "row_flags",
        "cached_tokens",
        "decoding_iter",
        "avg_decoded_tokens_per_iter",
    )

    is_final: bool
    is_request_done: bool
    sequence_index: int
    output_token_ids: list[list[int]]
    cum_log_probs: Optional[list[Optional[float]]]
    log_probs: Optional[list[Optional[list[float | dict[int, ZmqLogprob]]]]]
    finish_reasons: list[ZmqFinishReason]
    stop_index: int
    replace_from: int
    row_flags: int
    cached_tokens: int
    decoding_iter: int
    avg_decoded_tokens_per_iter: Optional[float]

    context_phase_params: object = None
    signed_handoff: object = None
    context_logits: object = None
    generation_logits: object = None
    encoder_output: object = None
    routed_experts: object = None
    additional_context_outputs: Optional[dict[str, object]] = None
    additional_generation_outputs: Optional[dict[str, object]] = None
    request_perf_metrics: object = None
    time_breakdown_metrics: Optional[dict[str, object]] = None
    per_pos_drafted: Optional[list[int]] = None
    per_pos_accepted: Optional[list[int]] = None
    spec_dec_totals: Optional[tuple[int, int]] = None
    ctx_computed_tokens: int = 0
    ctx_first_begin: int = -1
    ctx_num_chunks: int = 0
    ctx_usage: Optional[dict[str, object]] = None
    usage: Optional[dict[str, int]] = None
    remote_tail_start: Optional[int] = None
    first_gen_log_probs: Optional[list[object]] = None
    first_gen_logits: Optional[list[object]] = None
    mm_embedding_handles: object = None
    mrope_position_ids: object = None
    mrope_position_deltas: object = None
    mrope_position_ids_handle: object = None
    mrope_position_deltas_handle: object = None
    prompt_logprobs: Optional[dict[str, object]] = None
    expanded_prompt_tokens: Optional[list[int]] = None
    prompt_len: Optional[int] = None
    effective_max_tokens: Optional[int] = None
    max_tokens_clamped: bool = False
    cancel_reason: int = 0
    streaming_tensor_ranges: tuple[tuple[int, str, tuple[int, int], object], ...] = ()


@dataclasses.dataclass(slots=True)
class ZmqStepResponse:
    """Duck-typed match for LlmResponse consumed by proxy.py and GenerationResult._handle_response.

    Satisfies `is_llm_response(rsp)` (`hasattr(rsp, "has_error")`), carries `client_id`,
    `request_id`, `error_msg`, `error_info`, and `result: ZmqStepResult | _FastZmqStepResult`.
    """

    client_id: int
    request_id: int
    result: Optional[ZmqStepResult | _FastZmqStepResult] = None
    error_msg: Optional[str] = None
    error_info: Optional[dict[str, object]] = None
    frame_seq: int = 0

    def has_error(self) -> bool:
        return self.error_msg is not None


# ============================================================================
# Response Encoding (Step responses -> ServerMessage(frame=...))
# ============================================================================


def _encode_timing(timing: object) -> pb.output_pb2.RequestTiming:
    if isinstance(timing, pb.output_pb2.RequestTiming):
        return timing
    # Native C++ bindings.executor.RequestPerfMetrics has .timing_metrics & .kv_cache_metrics
    tm = getattr(timing, "timing_metrics", None)
    if tm is not None:
        arr_s = (
            tm.arrival_time.total_seconds() if hasattr(tm.arrival_time, "total_seconds") else 0.0
        )
        sched_s = (
            tm.first_scheduled_time.total_seconds()
            if hasattr(tm.first_scheduled_time, "total_seconds")
            else 0.0
        )
        ft_s = (
            tm.first_token_time.total_seconds()
            if hasattr(tm.first_token_time, "total_seconds")
            else 0.0
        )
        lt_s = (
            tm.last_token_time.total_seconds()
            if hasattr(tm.last_token_time, "total_seconds")
            else 0.0
        )
        raw_last_iter = int(getattr(timing, "last_iter", 0) or 0)
        raw_iter = int(getattr(timing, "iter", 0) or 0)
        eff_last_iter = max(raw_last_iter, raw_iter)
        msg = pb.output_pb2.RequestTiming(
            host_accept_ns=int(round(arr_s * 1e9)),
            first_iter=int(getattr(timing, "first_iter", 0) or 0),
            last_iter=eff_last_iter,
        )
        if sched_s > 0.0:
            msg.first_scheduled_us = max(0, int(round((sched_s - arr_s) * 1e6)))
        if ft_s > 0.0:
            msg.first_token_us = max(0, int(round((ft_s - arr_s) * 1e6)))
        if lt_s > 0.0:
            msg.last_token_us = max(0, int(round((lt_s - arr_s) * 1e6)))
        kv_start = getattr(tm, "kv_cache_transfer_start", None)
        kv_end = getattr(tm, "kv_cache_transfer_end", None)
        if (
            kv_start is not None
            and hasattr(kv_start, "total_seconds")
            and kv_start.total_seconds() > 0
        ):
            msg.kv_transfer_start_us = max(0, int(round((kv_start.total_seconds() - arr_s) * 1e6)))
        if kv_end is not None and hasattr(kv_end, "total_seconds") and kv_end.total_seconds() > 0:
            msg.kv_transfer_end_us = max(0, int(round((kv_end.total_seconds() - arr_s) * 1e6)))
        kv_sz = getattr(tm, "kv_cache_size", 0)
        if kv_sz:
            msg.kv_transfer_bytes = int(kv_sz)
        local_sz = getattr(tm, "kv_cache_transfer_local_size", None)
        if local_sz is not None:
            msg.kv_transfer_local_bytes = int(local_sz)
        local_dur = getattr(tm, "kv_cache_transfer_local_duration", None)
        if local_dur is not None:
            msg.kv_transfer_local_duration_s = float(
                local_dur.total_seconds() if hasattr(local_dur, "total_seconds") else local_dur
            )
        kvm = getattr(timing, "kv_cache_metrics", None)
        if kvm is not None:
            reused = int(getattr(kvm, "num_reused_blocks", 0) or 0)
            missed = int(getattr(kvm, "num_missed_blocks", 0) or 0)
            msg.kv_blocks.allocated = int(getattr(kvm, "num_total_allocated_blocks", 0) or 0)
            msg.kv_blocks.new_blocks = int(getattr(kvm, "num_new_allocated_blocks", 0) or 0)
            msg.kv_blocks.reused = reused
            msg.kv_blocks.missed = missed
            hit_rate = getattr(kvm, "kv_cache_hit_rate", None)
            if hit_rate is not None and float(hit_rate) != 0.0:
                msg.kv_cache_hit_rate = float(hit_rate)
            elif reused + missed > 0:
                msg.kv_cache_hit_rate = float(reused) / float(reused + missed)
        return msg

    # Native RequestEventTiming -> float seconds dict (from _build_perf_metrics_dict)
    if isinstance(timing, Mapping):
        try:
            from tensorrt_llm.metrics.enums import RequestEventTiming

            if RequestEventTiming.ARRIVAL_TIME in timing:
                arr_s = float(timing.get(RequestEventTiming.ARRIVAL_TIME, 0.0) or 0.0)
                sched_s = float(timing.get(RequestEventTiming.FIRST_SCHEDULED_TIME, 0.0) or 0.0)
                ft_s = float(timing.get(RequestEventTiming.FIRST_TOKEN_TIME, 0.0) or 0.0)
                lt_s = float(timing.get(RequestEventTiming.LAST_TOKEN_TIME, 0.0) or 0.0)
                msg = pb.output_pb2.RequestTiming(
                    host_accept_ns=int(round(arr_s * 1e9)),
                )
                if sched_s > 0.0:
                    msg.first_scheduled_us = max(0, int(round((sched_s - arr_s) * 1e6)))
                if ft_s > 0.0:
                    msg.first_token_us = max(0, int(round((ft_s - arr_s) * 1e6)))
                if lt_s > 0.0:
                    msg.last_token_us = max(0, int(round((lt_s - arr_s) * 1e6)))
                kv_s = float(timing.get(RequestEventTiming.KV_CACHE_TRANSFER_START, 0.0) or 0.0)
                kv_e = float(timing.get(RequestEventTiming.KV_CACHE_TRANSFER_END, 0.0) or 0.0)
                if kv_s > 0:
                    msg.kv_transfer_start_us = max(0, int(round((kv_s - arr_s) * 1e6)))
                if kv_e > 0:
                    msg.kv_transfer_end_us = max(0, int(round((kv_e - arr_s) * 1e6)))
                kv_sz = timing.get(RequestEventTiming.KV_CACHE_SIZE, 0)
                if kv_sz:
                    msg.kv_transfer_bytes = int(kv_sz)
                local_sz = timing.get(RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE)
                if local_sz is not None:
                    msg.kv_transfer_local_bytes = int(local_sz)
                local_dur = timing.get(RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_DURATION)
                if local_dur is not None:
                    msg.kv_transfer_local_duration_s = float(
                        local_dur.total_seconds()
                        if hasattr(local_dur, "total_seconds")
                        else local_dur
                    )
                return msg
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            pass

    def get_f(k: str, d: object = None) -> object:
        return timing.get(k, d) if isinstance(timing, Mapping) else getattr(timing, k, d)

    raw_last_iter = int(get_f("last_iter", 0) or 0)
    raw_iter = int(get_f("iter", 0) or 0)
    eff_last_iter = max(raw_last_iter, raw_iter)
    msg = pb.output_pb2.RequestTiming(
        host_accept_ns=int(get_f("host_accept_ns", 0) or 0),
        kv_cache_hit_rate=float(get_f("kv_cache_hit_rate", 0.0) or 0.0),
        first_iter=int(get_f("first_iter", 0) or 0),
        last_iter=eff_last_iter,
    )
    for opt_k in (
        "first_scheduled_us",
        "first_token_us",
        "last_token_us",
        "kv_transfer_start_us",
        "kv_transfer_end_us",
        "kv_transfer_bytes",
        "kv_transfer_local_bytes",
    ):
        v = get_f(opt_k)
        if v is not None:
            setattr(msg, opt_k, int(v))
    if not msg.HasField("kv_transfer_local_bytes"):
        local_sz_fallback = get_f("kv_cache_transfer_local_size")
        if local_sz_fallback is not None:
            msg.kv_transfer_local_bytes = int(local_sz_fallback)
    local_dur_v = get_f("kv_transfer_local_duration_s")
    if local_dur_v is None:
        local_dur_v = get_f("kv_cache_transfer_local_duration")
    if local_dur_v is not None:
        msg.kv_transfer_local_duration_s = float(
            local_dur_v.total_seconds() if hasattr(local_dur_v, "total_seconds") else local_dur_v
        )
    kvb = get_f("kv_blocks")
    if kvb is not None:
        if isinstance(kvb, Mapping):
            msg.kv_blocks.allocated = int(kvb.get("allocated", 0))
            msg.kv_blocks.new_blocks = int(kvb.get("new_blocks", 0))
            msg.kv_blocks.reused = int(kvb.get("reused", 0))
            msg.kv_blocks.missed = int(kvb.get("missed", 0))
        else:
            msg.kv_blocks.allocated = int(getattr(kvb, "allocated", 0))
            msg.kv_blocks.new_blocks = int(getattr(kvb, "new_blocks", 0))
            msg.kv_blocks.reused = int(getattr(kvb, "reused", 0))
            msg.kv_blocks.missed = int(getattr(kvb, "missed", 0))
    return msg


def _encode_time_breakdown(
    tb: object,
    *,
    base_s: float = 0.0,
    max_inline_bytes: int = 0,
    delivery_pref: Sequence[int] = (pb.common_pb2.TENSOR_DELIVERY_INLINE,),
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    handle: Optional[int] = None,
) -> pb.output_pb2.TimeBreakdown:
    if isinstance(tb, pb.output_pb2.TimeBreakdown):
        return tb
    msg = pb.output_pb2.TimeBreakdown(
        steps_offset=int(tb.get("steps_offset", 0)),
        ctx_chunks_offset=int(tb.get("ctx_chunks_offset", 0)),
        has_more=bool(tb.get("has_more", False)),
    )
    ctx_gpu_fwd = tb.get("ctx_gpu_forward_ms")
    if ctx_gpu_fwd is None:
        ctx_gpu_fwd = tb.get("ctx_gpu_forward_time")
    if ctx_gpu_fwd is not None:
        msg.ctx_gpu_forward_ms = float(ctx_gpu_fwd)
    ctx_gpu_smp = tb.get("ctx_gpu_sample_ms")
    if ctx_gpu_smp is None:
        ctx_gpu_smp = tb.get("ctx_gpu_sample_time")
    if ctx_gpu_smp is not None:
        msg.ctx_gpu_sample_ms = float(ctx_gpu_smp)

    def _ts_to_us(st: Mapping[str, object], us_key: str, s_key: str) -> int:
        if us_key in st and st[us_key] is not None:
            return int(st[us_key])
        s_val = st.get(s_key)
        if s_val is None:
            return 0
        delta_s = float(s_val) - base_s
        return max(0, int(round(delta_s * 1e6)))

    for keys, target in (
        (("steps", "step_metrics"), msg.steps),
        (("ctx_chunks", "ctx_chunk_metrics"), msg.ctx_chunks),
    ):
        items = None
        for k in keys:
            if k in tb and tb[k] is not None:
                items = tb[k]
                break
        if not items:
            continue
        for st in items:
            sm = pb.output_pb2.StepTiming(
                forward_start_us=_ts_to_us(st, "forward_start_us", "forward_start_time"),
                forward_end_us=_ts_to_us(st, "forward_end_us", "forward_end_time"),
                sample_start_us=_ts_to_us(st, "sample_start_us", "sample_start_time"),
                sample_end_us=_ts_to_us(st, "sample_end_us", "sample_end_time"),
                token_us=_ts_to_us(st, "token_us", "token_time"),
            )
            if st.get("iter") is not None:
                sm.iter = int(st["iter"])
            gpu_fwd = st.get("gpu_forward_ms")
            if gpu_fwd is None:
                gpu_fwd = st.get("gpu_forward_time")
            if gpu_fwd is not None:
                sm.gpu_forward_ms = float(gpu_fwd)
            gpu_smp = st.get("gpu_sample_ms")
            if gpu_smp is None:
                gpu_smp = st.get("gpu_sample_time")
            if gpu_smp is not None:
                sm.gpu_sample_ms = float(gpu_smp)
            target.append(sm)

    if max_inline_bytes > 0 and msg.ByteSize() > max_inline_bytes:
        raw = msg.SerializeToString()
        out = pb.output_pb2.TimeBreakdown()
        for pref in delivery_pref:
            if pref == pb.common_pb2.TENSOR_DELIVERY_SHM:
                loc = wc.write_shm_bytes(raw)
                out.shm.CopyFrom(loc)
                if blob_store is not None and handle is not None:
                    blob_store.track_shm(session_id, handle, loc)
                    _record_tracked_shm(blob_store, int(session_id), int(handle), loc)
                else:
                    _record_untracked_shm(loc)
                return out
            if pref == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH and blob_store is not None:
                loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
                _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
                out.blob.CopyFrom(loc)
                return out
        if blob_store is not None:
            loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
            _record_tracked_blob(blob_store, int(session_id), int(loc.blob_id))
            out.blob.CopyFrom(loc)
            return out
    return msg


def _extract_row_logprobs(
    lp_seq: Sequence[object] | None, tokens: Sequence[int]
) -> tuple[
    Optional[list[float]],
    Optional[list[int]],
    Optional[list[list[tuple[int, float]]]],
    bool,
]:
    """Convert per-token logprobs (list[float] or list[dict[int, Logprob]]) into columnar lists.

    Returns ``(sampled, ranks, topk, omit_first)`` where ``omit_first`` is True when
    ``len(lp_seq) == len(tokens) - 1`` (disaggregated generation_only omitting token 0).
    """
    if lp_seq is None or len(tokens) == 0:
        return None, None, None, False
    sampled: list[float] = []
    ranks: list[int] = []
    topk: list[list[tuple[int, float]]] = []
    has_rank = False
    has_topk = False
    omit_first = False
    if len(lp_seq) > len(tokens):
        lp_seq = lp_seq[: len(tokens)]
        aligned_tokens = tokens
    elif len(lp_seq) == len(tokens) - 1:
        # Disaggregated generation_only without transferred first-token logprobs omits token 0.
        # Pad slot 0 with ordinary NaN so columns stay token-aligned and signal omission via
        # ROW_FLAG_OMIT_FIRST_LOGPROB.
        omit_first = True
        sampled.append(float("nan"))
        ranks.append(0)
        topk.append([])
        aligned_tokens = tokens[1:]
    elif len(lp_seq) == len(tokens):
        aligned_tokens = tokens
    else:
        raise ValueError(f"log_probs length {len(lp_seq)} != tokens length {len(tokens)}")
    for tid, entry in zip(aligned_tokens, lp_seq):
        if isinstance(entry, (int, float)):
            sampled.append(float(entry))
            ranks.append(0)
            topk.append([])
        elif isinstance(entry, Mapping):
            _, chosen_lp, chosen_rank, cands = _split_logprob_entry(entry, int(tid))
            if chosen_rank != 0:
                has_rank = True
            if cands:
                has_topk = True
            sampled.append(chosen_lp)
            ranks.append(chosen_rank)
            topk.append(cands)
        else:
            raise TypeError(f"Unsupported log_probs entry: {type(entry).__name__}")
    return sampled, (ranks if has_rank else None), (topk if has_topk else None), omit_first


def _has_active_spec_dec_stats(drafted: object, accepted: object, totals: object) -> bool:
    """Return True when speculative decoding counters contain any non-zero activity.

    PyExecutor's ``prepare_response()`` attaches zero-filled ``per_pos_drafted`` /
    ``per_pos_accepted`` lists (``[0] * 16``) to every decode step even without
    speculative decoding. On non-final streaming rows, ignore all-zero placeholders
    so ordinary decode steps stay on the RowExtra-free C++ fast path.
    """
    if drafted is not None:
        try:
            if any(int(x) != 0 for x in drafted):
                return True
        except (TypeError, ValueError):
            return True
    if accepted is not None:
        try:
            if any(int(x) != 0 for x in accepted):
                return True
        except (TypeError, ValueError):
            return True
    if totals is not None:
        try:
            if len(totals) >= 2 and (int(totals[0]) != 0 or int(totals[1]) != 0):
                return True
        except (TypeError, ValueError):
            return True
    return False


def _ctx_chunk_stats_triple(res: object) -> tuple[int, int, int] | None:
    """Return ``(computed_tokens, first_begin, num_chunks)`` when non-default, else ``None``."""
    computed_tokens = int(getattr(res, "ctx_computed_tokens", 0) or 0)
    first_begin = int(getattr(res, "ctx_first_begin", -1))
    num_chunks = int(getattr(res, "ctx_num_chunks", 0) or 0)
    if num_chunks > 0 or computed_tokens > 0 or first_begin >= 0:
        return (computed_tokens, first_begin, num_chunks)
    return None


def _has_ctx_chunk_stats(res: object) -> bool:
    """Return True when ``res`` carries non-default chunked-context prefill counters."""
    return _ctx_chunk_stats_triple(res) is not None


def _populate_ctx_chunk_stats(
    target: pb.output_pb2.PromptInfo | pb.output_pb2.FinalInfo, res: object
) -> None:
    """Copy chunked-context prefill counters from ``res`` onto ``target.ctx_chunks``."""
    stats = _ctx_chunk_stats_triple(res)
    if stats is None:
        return
    computed_tokens, first_begin, num_chunks = stats
    cc = target.ctx_chunks
    cc.computed_tokens = computed_tokens
    if first_begin >= 0:
        cc.first_begin = first_begin
    cc.num_chunks = num_chunks


def _restore_ctx_chunk_stats(res: ZmqStepResult, cc: pb.output_pb2.ContextChunkStats) -> None:
    """Restore chunked-context prefill counters from a decoded ContextChunkStats message."""
    res.ctx_computed_tokens = int(cc.computed_tokens)
    res.ctx_first_begin = int(cc.first_begin) if cc.HasField("first_begin") else -1
    res.ctx_num_chunks = int(cc.num_chunks)


def _finish_reason_to_proto_int(fr: object) -> int:
    if isinstance(fr, int):
        return int(fr)
    name = getattr(fr, "name", None)
    if name is not None:
        map_by_name = {
            "NOT_FINISHED": pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            "END_ID": pb.common_pb2.FINISH_REASON_END_ID,
            "STOP_WORDS": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
            "STOP_SEQUENCE": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
            "LENGTH": pb.common_pb2.FINISH_REASON_LENGTH,
            "TIMED_OUT": pb.common_pb2.FINISH_REASON_TIMED_OUT,
            "CANCELLED": pb.common_pb2.FINISH_REASON_CANCELLED,
            "ERROR": pb.common_pb2.FINISH_REASON_ERROR,
            "CONTEXT_DONE": pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
        }
        if name in map_by_name:
            return int(map_by_name[name])
    return int(fr)


def _unsupported_tensor_reason(tensor: object, field_name: str) -> Optional[str]:
    """Return why a single tensor cannot be encoded on the serve_engine.v1 wire, or None."""
    if isinstance(tensor, (RawTensor, pb.common_pb2.TensorRef, pb.common_pb2.InlineTensor)):
        if tensor.dtype in wc.DTYPE_INFO:
            return None
        return f"its {field_name} has unsupported tensor dtype {tensor.dtype!r}"
    dtype = getattr(tensor, "dtype", None)
    if dtype is not None and str(dtype) in wc._NAME_TO_DTYPE:
        return None
    dtype_repr = dtype if dtype is not None else type(tensor).__name__
    return f"its {field_name} has unsupported tensor dtype {dtype_repr!r}"


def _unsupported_tensor_mapping_reason(
    mapping: object, field_name: str, *, chunked: bool = False
) -> Optional[str]:
    if not isinstance(mapping, Mapping):
        return None
    for key, val in mapping.items():
        if val is None:
            continue
        if chunked and isinstance(val, (list, tuple)):
            for item in val:
                if item is None:
                    continue
                reason = _unsupported_tensor_reason(item, f"{field_name}[{key!r}]")
                if reason is not None:
                    return reason
        else:
            reason = _unsupported_tensor_reason(val, f"{field_name}[{key!r}]")
            if reason is not None:
                return reason
    return None


def unsupported_result_tensor_reason(res: object) -> Optional[str]:
    """Return why any tensor attached to ``res`` cannot be wire-encoded, or None.

    Inspects ``_py_result`` internals directly when ``res._result`` is still serialized C++ bytes
    so checking a response never triggers ``LlmResult.deserialize()`` on the hot path.
    """
    if res is None:
        return None

    res_dict = getattr(res, "__dict__", None)
    raw_cpp = res_dict.get("_result") if isinstance(res_dict, dict) else None
    py_res = res_dict.get("_py_result") if isinstance(res_dict, dict) else None

    if isinstance(raw_cpp, bytes) and py_res is not None:
        py_dict = getattr(py_res, "__dict__", None)
        get_py = py_dict.get if isinstance(py_dict, dict) else lambda k: getattr(py_res, k, None)

        for attr, field_name in (
            ("_context_logits", "context_logits"),
            ("_generation_logits", "generation_logits"),
        ):
            if field_name in res_dict:
                direct = res_dict[field_name]
                if direct is not None:
                    reason = _unsupported_tensor_reason(direct, field_name)
                    if reason is not None:
                        return reason
                continue
            storage = get_py(attr)
            if storage is None:
                continue
            inner = getattr(storage, "_storage", None)
            if inner is not None:
                reason = _unsupported_tensor_reason(inner, field_name)
                if reason is not None:
                    return reason
            else:
                frags = getattr(storage, "_device_fragments", None)
                if frags:
                    for frag in frags:
                        if frag is not None:
                            reason = _unsupported_tensor_reason(frag, field_name)
                            if reason is not None:
                                return reason
                elif hasattr(storage, "dtype"):
                    reason = _unsupported_tensor_reason(storage, field_name)
                    if reason is not None:
                        return reason

        if "encoder_output" in res_dict:
            direct_enc_out = res_dict["encoder_output"]
            if direct_enc_out is not None:
                reason = _unsupported_tensor_reason(direct_enc_out, "encoder_output")
                if reason is not None:
                    return reason
        else:
            enc_out = get_py("_encoder_output")
            if enc_out is not None:
                reason = _unsupported_tensor_reason(enc_out, "encoder_output")
                if reason is not None:
                    return reason

        routed = res_dict.get("routed_experts")
        if routed is not None:
            reason = _unsupported_tensor_reason(routed, "routed_experts")
            if reason is not None:
                return reason

        for attr, len_attr, field_name in (
            (
                "_additional_context_outputs",
                "_additional_context_output_lengths",
                "additional_context_outputs",
            ),
            (
                "_additional_generation_outputs",
                "_additional_generation_output_lengths",
                "additional_generation_outputs",
            ),
        ):
            if field_name in res_dict:
                direct_mapping = res_dict[field_name]
                if direct_mapping is not None:
                    reason = _unsupported_tensor_mapping_reason(direct_mapping, field_name)
                    if reason is not None:
                        return reason
                continue
            mapping = get_py(attr)
            if isinstance(mapping, Mapping) and mapping:
                lengths = get_py(len_attr)
                if isinstance(lengths, Mapping):
                    for key, limit in lengths.items():
                        chunks = mapping.get(key)
                        if not chunks:
                            continue
                        if isinstance(chunks, (list, tuple)):
                            for item in chunks[: int(limit)]:
                                if item is not None:
                                    reason = _unsupported_tensor_reason(
                                        item, f"{field_name}[{key!r}]"
                                    )
                                    if reason is not None:
                                        return reason
                        else:
                            reason = _unsupported_tensor_reason(chunks, f"{field_name}[{key!r}]")
                            if reason is not None:
                                return reason
                else:
                    reason = _unsupported_tensor_mapping_reason(mapping, field_name, chunked=True)
                    if reason is not None:
                        return reason

        for attr in ("mrope_position_ids", "mrope_position_deltas"):
            t_mrope = res_dict.get(attr)
            if t_mrope is not None:
                reason = _unsupported_tensor_reason(t_mrope, attr)
                if reason is not None:
                    return reason

        fg_logits = res_dict.get("first_gen_logits")
        if fg_logits:
            for item in fg_logits:
                if item is not None:
                    reason = _unsupported_tensor_reason(item, "first_gen_logits")
                    if reason is not None:
                        return reason

        stream_segs = res_dict.get("streaming_tensor_ranges")
        if stream_segs:
            for _kind, seg_name, _trange, seg_t in stream_segs:
                if seg_t is None:
                    continue
                label = (
                    f"streaming_tensor_ranges[{seg_name!r}]"
                    if seg_name
                    else "streaming_tensor_ranges"
                )
                reason = _unsupported_tensor_reason(seg_t, label)
                if reason is not None:
                    return reason
        return None

    for field_name in (
        "context_logits",
        "generation_logits",
        "encoder_output",
        "routed_experts",
        "mrope_position_ids",
        "mrope_position_deltas",
    ):
        tensor = getattr(res, field_name, None)
        if tensor is not None:
            reason = _unsupported_tensor_reason(tensor, field_name)
            if reason is not None:
                return reason

    fg_logits = getattr(res, "first_gen_logits", None)
    if fg_logits:
        for item in fg_logits:
            if item is not None:
                reason = _unsupported_tensor_reason(item, "first_gen_logits")
                if reason is not None:
                    return reason

    for field_name in ("additional_context_outputs", "additional_generation_outputs"):
        mapping = getattr(res, field_name, None)
        if mapping:
            reason = _unsupported_tensor_mapping_reason(mapping, field_name)
            if reason is not None:
                return reason

    stream_segs = getattr(res, "streaming_tensor_ranges", None)
    if stream_segs:
        for _kind, seg_name, _trange, seg_t in stream_segs:
            if seg_t is None:
                continue
            label = (
                f"streaming_tensor_ranges[{seg_name!r}]" if seg_name else "streaming_tensor_ranges"
            )
            reason = _unsupported_tensor_reason(seg_t, label)
            if reason is not None:
                return reason

    return None


def _build_frame_rows(
    responses: Sequence[object],
    *,
    tensor_delivery: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    prompt_token_ids_by_client: Optional[Mapping[int, Sequence[int]]] = None,
    first_gen_token_by_client: Optional[Mapping[int | tuple[int, int], int]] = None,
    suppress_ctx_chunks_cids: Optional[Collection[int]] = None,
    beam_cids: Optional[Collection[int]] = None,
    streaming_cids: Optional[Collection[int]] = None,
    prompt_len_by_client: Optional[Mapping[int, int]] = None,
    effective_max_tokens_by_client: Optional[Mapping[int, int | tuple[int, bool]]] = None,
    prior_token_counts: Optional[Mapping[tuple[int, int], int]] = None,
    prompt_embeds_by_client: Optional[Mapping[int, object]] = None,
) -> list[wc.FrameRow]:
    from tensorrt_llm.executor.utils import ErrorResponse, RequestRejectedError

    from . import disagg_codec

    frame_rows: list[wc.FrameRow] = []
    emitted_ctx_chunks_by_handle: dict[int, tuple[int, int, int]] = {}
    emitted_eff_max_handles: set[int] = set()
    batch_token_counts: dict[tuple[int, int], int] = {}

    for rsp in responses:
        if isinstance(rsp, wc.FrameRow):
            frame_rows.append(rsp)
            continue

        # Unwrap ResponseWrapper (attaches prompt logprobs & request_perf_metrics dict)
        wrapper_lp = None
        wrapper_perf = None
        if hasattr(rsp, "_response") and not hasattr(rsp, "has_error"):
            wrapper_lp = getattr(rsp, "logprobs", None)
            wrapper_perf = getattr(rsp, "request_perf_metrics", None)
            rsp = rsp._response
        elif (
            hasattr(rsp, "_response")
            and hasattr(rsp, "logprobs")
            and hasattr(rsp, "request_perf_metrics")
        ):
            wrapper_lp = getattr(rsp, "logprobs", None)
            wrapper_perf = getattr(rsp, "request_perf_metrics", None)
            rsp = rsp._response

        # Error response path
        if isinstance(rsp, ErrorResponse):
            has_err = True
        elif callable(getattr(rsp, "has_error", None)):
            has_err = bool(rsp.has_error())
        else:
            has_err = getattr(rsp, "error_msg", None) is not None
        raw_handle = getattr(rsp, "client_id", None)
        if raw_handle is None:
            raw_handle = getattr(rsp, "handle", None)
        handle = 0 if raw_handle is None else int(raw_handle)
        if has_err:
            raw_err = getattr(rsp, "error_msg", None)
            if raw_err is None:
                err_msg = "" if isinstance(rsp, ErrorResponse) else "unknown error"
            else:
                err_msg = str(raw_err)
            err_meta = getattr(rsp, "error_info", None) or {}
            # A client error keeps its kind, so the proxy can answer it as one.
            default_code = (
                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
                if isinstance(raw_err, RequestRejectedError)
                else pb.common_pb2.ERROR_CODE_INTERNAL
            )
            extra = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=int(err_meta.get("code", default_code)),
                    retry_scope=int(err_meta.get("retry_scope", pb.common_pb2.RETRY_SCOPE_NONE)),
                    message=err_msg,
                    engine_fatal=bool(err_meta.get("engine_fatal", False)),
                ),
                final_info=pb.output_pb2.FinalInfo(
                    usage=pb.output_pb2.Usage(
                        prompt_tokens=int(err_meta.get("prompt_tokens", 0)),
                        completion_tokens=int(err_meta.get("completion_tokens", 0)),
                        cached_tokens=int(err_meta.get("cached_tokens", 0)),
                    ),
                    decoding=pb.output_pb2.DecodingStats(
                        decoding_iter=int(err_meta.get("decoding_iter", 0)),
                        avg_decoded_tokens_per_iter=float(
                            err_meta.get("avg_decoded_tokens_per_iter", 0.0)
                        ),
                    ),
                ),
            )
            if err_meta.get("field") is not None:
                extra.error.field = str(err_meta["field"])
            frame_rows.append(
                wc.FrameRow(
                    handle=handle,
                    tokens=[],
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    row_flags=wc.ROW_FLAG_SEQ_FINAL
                    | wc.ROW_FLAG_REQUEST_DONE
                    | wc.ROW_FLAG_HAS_EXTRA,
                    extra=extra,
                )
            )
            continue

        res = rsp.result
        # Native PyExecutor produces LlmResult whose underlying C++ bindings.executor.Result
        # is still serialized bytes until deserialize() is called. Without deserializing first,
        # getattr(res, "finish_reasons", [0]) fails on bytes._result and falls back to [0]
        # (NOT_FINISHED), causing GenerationResult._handle_sequence to crash when is_final=True.
        if hasattr(res, "_result") and isinstance(getattr(res, "_result", None), bytes):
            res.deserialize()
        encoder_extra = disagg_codec.encode_result_multimodal(res)
        reason = disagg_codec.unsupported_result_reason(res)
        if reason is not None:
            raise disagg_codec.DisaggNotSupportedError(
                f"Result for request {handle} cannot use the serve_engine.v1 ZeroMQ wire: {reason}"
            )
        has_handoff = disagg_codec.result_has_handoff(res)
        ctx_usage = getattr(res, "ctx_usage", None)
        output_token_ids = getattr(res, "output_token_ids", [[]]) or [[]]
        finish_reasons = getattr(res, "finish_reasons", [0]) or [0]
        cum_lps = getattr(res, "cum_log_probs", None)
        log_probs = getattr(res, "log_probs", None)
        res_dict = getattr(res, "__dict__", None)
        is_final = bool(getattr(res, "is_final", False))
        is_seq_final = bool(getattr(res, "is_sequence_final", False))
        # ``is_request_done`` is a Python-only field (ZmqStepResult / mocks) that never exists on
        # C++ bindings.executor.Result; check __dict__ directly for dict-backed objects (including
        # LlmResult) to avoid firing LlmResult.__getattr__ -> AttributeError on every step.
        if isinstance(res_dict, dict):
            is_req_done = bool(res_dict.get("is_request_done", is_final))
        else:
            is_req_done = bool(getattr(res, "is_request_done", is_final))
        base_seq = int(getattr(res, "sequence_index", 0) or 0)
        stop_index = int(getattr(res, "stop_index", wc.NO_STOP_INDEX))
        replace_from = int(getattr(res, "replace_from", wc.NO_REPLACE_FROM))
        decoding_iter = int(getattr(res, "decoding_iter", 0) or 0)
        cached_tokens = int(getattr(res, "cached_tokens", 0) or 0)
        explicit_flags = int(getattr(res, "row_flags", 0) or 0)
        avg_d_raw = getattr(res, "avg_decoded_tokens_per_iter", None)
        avg_d_val: Optional[float] = float(avg_d_raw) if avg_d_raw is not None else None
        res_prompt_len_raw = getattr(res, "prompt_len", None)
        if res_prompt_len_raw:
            eff_prompt_len = int(res_prompt_len_raw)
        elif prompt_len_by_client is not None and handle in prompt_len_by_client:
            eff_prompt_len = int(prompt_len_by_client[handle])
        else:
            eff_prompt_len = int(res_prompt_len_raw or 0)
        is_beam_handle = beam_cids is not None and handle in beam_cids
        is_streaming_handle = streaming_cids is not None and handle in streaming_cids

        num_seqs = len(output_token_ids)
        for s_idx in range(num_seqs):
            seq_num = s_idx if num_seqs > 1 else base_seq
            toks = [int(t) for t in output_token_ids[s_idx]]
            fr_raw = finish_reasons[s_idx] if s_idx < len(finish_reasons) else finish_reasons[0]
            finish_code = _finish_reason_to_proto_int(fr_raw)
            not_finished = finish_code == pb.common_pb2.FINISH_REASON_NOT_FINISHED
            if has_handoff and is_final and not_finished:
                finish_code = pb.common_pb2.FINISH_REASON_CONTEXT_DONE
            context_done = finish_code == pb.common_pb2.FINISH_REASON_CONTEXT_DONE

            flags = explicit_flags
            if is_final or is_seq_final or finish_code != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
                flags |= wc.ROW_FLAG_SEQ_FINAL
            if is_req_done and s_idx == num_seqs - 1:
                flags |= wc.ROW_FLAG_REQUEST_DONE

            row_replace_from = replace_from
            if is_beam_handle and row_replace_from == wc.NO_REPLACE_FROM and not context_done:
                row_replace_from = 0

            tok_count_key = (handle, seq_num)
            prior_cnt = batch_token_counts.get(
                tok_count_key,
                prior_token_counts.get(tok_count_key, 0) if prior_token_counts is not None else 0,
            )

            clp = None
            if cum_lps is not None and s_idx < len(cum_lps) and cum_lps[s_idx] is not None:
                clp = float(cum_lps[s_idx])

            lp_s, lp_r, lp_tk, omit_first_lp = (None, None, None, False)
            row_lp = None
            if log_probs is not None and s_idx < len(log_probs) and log_probs[s_idx] is not None:
                row_lp = log_probs[s_idx]
                if not context_done:
                    lp_s, lp_r, lp_tk, omit_first_lp = _extract_row_logprobs(row_lp, toks)
            if lp_s is not None:
                flags |= wc.ROW_FLAG_HAS_LOGPROBS
                if omit_first_lp:
                    flags |= wc.ROW_FLAG_OMIT_FIRST_LOGPROB

            # Lazily allocate RowExtra only when at least one cold field is emitted.
            extra: pb.output_pb2.RowExtra | None = encoder_extra if s_idx == 0 else None

            def _ensure_extra() -> pb.output_pb2.RowExtra:
                nonlocal extra
                if extra is None:
                    extra = pb.output_pb2.RowExtra()
                return extra

            # PromptInfo (first row / prompt_logprobs / prompt-aligned tensors)
            wrapper_prompt_lp = (
                getattr(wrapper_lp, "prompt", None) if wrapper_lp is not None else None
            )
            suppress_ctx_chunks = (
                suppress_ctx_chunks_cids is not None and handle in suppress_ctx_chunks_cids
            )
            is_non_final_row = (flags & wc.ROW_FLAG_SEQ_FINAL) == 0
            ctx_stats_triple = (
                _ctx_chunk_stats_triple(res)
                if s_idx == 0 and is_non_final_row and not suppress_ctx_chunks
                else None
            )
            emit_ctx_chunks_for_row = (
                ctx_stats_triple is not None
                and emitted_ctx_chunks_by_handle.get(handle) != ctx_stats_triple
            )
            client_eff_max = (
                effective_max_tokens_by_client.get(handle)
                if effective_max_tokens_by_client is not None
                and handle not in emitted_eff_max_handles
                else None
            )
            has_prompt_info = s_idx == 0 and (
                (flags & wc.ROW_FLAG_FIRST_ROW) != 0
                or client_eff_max is not None
                or wrapper_prompt_lp is not None
                or getattr(res, "prompt_logprobs", None) is not None
                or getattr(res, "context_logits", None) is not None
                or getattr(res, "encoder_output", None) is not None
                or getattr(res, "additional_context_outputs", None) is not None
                or getattr(res, "expanded_prompt_tokens", None) is not None
                or emit_ctx_chunks_for_row
                or (is_non_final_row and ctx_usage is not None)
            )
            if has_prompt_info:
                pi = _ensure_extra().prompt_info
                pi.engine_request_id = int(getattr(rsp, "request_id", handle) or handle)
                pi.prompt_len = eff_prompt_len
                exp_pt = getattr(res, "expanded_prompt_tokens", None)
                if exp_pt:
                    pi.expanded_prompt_tokens.extend(int(t) for t in exp_pt)
                # The by-client entry is (limit, clamped), or a bare limit that is not clamped.
                # The result's own limit comes first; either side can report the clamp.
                entry_max, entry_clamped = (
                    client_eff_max if isinstance(client_eff_max, tuple) else (client_eff_max, False)
                )
                pi.max_tokens = int(getattr(res, "effective_max_tokens", None) or entry_max or 0)
                if client_eff_max is not None:
                    emitted_eff_max_handles.add(handle)
                pi.max_tokens_clamped = bool(
                    getattr(res, "max_tokens_clamped", False) or entry_clamped
                )
                if ctx_usage is not None and is_non_final_row:
                    pi.prefill_usage.CopyFrom(disagg_codec.encode_prefill_usage(ctx_usage))
                _populate_ctx_chunk_stats(pi, res)
                recorded_ctx_stats = (
                    ctx_stats_triple
                    if ctx_stats_triple is not None
                    else _ctx_chunk_stats_triple(res)
                )
                if recorded_ctx_stats is not None:
                    emitted_ctx_chunks_by_handle[handle] = recorded_ctx_stats

                plp = getattr(res, "prompt_logprobs", None)
                if plp is None and wrapper_prompt_lp is not None:
                    plp_entries_list = list(wrapper_prompt_lp)
                    inferred_ids: Optional[list[int]] = None
                    if prompt_token_ids_by_client is not None:
                        req_prompt_ids = prompt_token_ids_by_client.get(handle)
                        if req_prompt_ids is not None:
                            candidate_ids = [int(t) for t in req_prompt_ids[1:]]
                            last_entry = plp_entries_list[-1] if plp_entries_list else None
                            if (
                                first_gen_token_by_client is not None
                                and (handle, seq_num) in first_gen_token_by_client
                            ):
                                first_tok: Optional[int] = int(
                                    first_gen_token_by_client[(handle, seq_num)]
                                )
                            elif (
                                first_gen_token_by_client is not None
                                and handle in first_gen_token_by_client
                            ):
                                first_tok = int(first_gen_token_by_client[handle])
                            elif (
                                seq_num == 0
                                and toks
                                and (
                                    not isinstance(last_entry, Mapping)
                                    or int(toks[0]) in last_entry
                                )
                            ):
                                first_tok = int(toks[0])
                            elif last_entry is not None:
                                first_tok = _infer_prompt_logprob_target_id(last_entry)
                            else:
                                first_tok = None
                            if first_tok is not None:
                                candidate_ids.append(first_tok)
                            if len(candidate_ids) == len(plp_entries_list):
                                inferred_ids = candidate_ids
                    if inferred_ids is None:
                        inferred_ids = [
                            _infer_prompt_logprob_target_id(entry) for entry in plp_entries_list
                        ]
                    plp = {
                        "entries": plp_entries_list,
                        "ids": inferred_ids,
                        "start": 0,
                        "max_inline_bytes": max_inline_bytes,
                    }
                if plp is not None:
                    if isinstance(plp, pb.output_pb2.PromptLogprobs):
                        pi.prompt_logprobs.CopyFrom(plp)
                    elif isinstance(plp, Mapping):
                        pi.prompt_logprobs.CopyFrom(
                            encode_prompt_logprobs(
                                plp["entries"],
                                plp["ids"],
                                start=int(plp.get("start", 0)),
                                has_more=bool(plp.get("has_more", False)),
                                max_inline_bytes=int(plp.get("max_inline_bytes", max_inline_bytes)),
                                delivery_pref=tensor_delivery,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            )
                        )

                # Prompt-aligned tensors
                ctx_logits = getattr(res, "context_logits", None)
                if ctx_logits is not None:
                    pi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=eff_prompt_len),
                            ref=encode_tensor_ref(
                                ctx_logits,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                enc_out = getattr(res, "encoder_output", None)
                if enc_out is not None:
                    pi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT,
                            ref=encode_tensor_ref(
                                enc_out,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                add_ctx = getattr(res, "additional_context_outputs", None)
                if add_ctx:
                    for name, t in add_ctx.items():
                        pi.tensors.append(
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT,
                                name=str(name),
                                ref=encode_tensor_ref(
                                    t,
                                    delivery_pref=tensor_delivery,
                                    max_inline_bytes=max_inline_bytes,
                                    blob_store=blob_store,
                                    session_id=session_id,
                                    handle=handle,
                                ),
                            )
                        )

            # Streaming append-only OutputTensor segments (RowExtra.tensors[])
            stream_segs = getattr(res, "streaming_tensor_ranges", None) or ()
            for kind_val, name_val, trange, t_or_ref in stream_segs:
                out_tensor = pb.output_pb2.OutputTensor(
                    kind=int(kind_val),
                    token_range=pb.common_pb2.TokenRange(begin=int(trange[0]), end=int(trange[1])),
                )
                if name_val:
                    out_tensor.name = str(name_val)
                if t_or_ref is not None:
                    out_tensor.ref.CopyFrom(
                        encode_tensor_ref(
                            t_or_ref,
                            delivery_pref=tensor_delivery,
                            max_inline_bytes=max_inline_bytes,
                            blob_store=blob_store,
                            session_id=session_id,
                            handle=handle,
                        )
                    )
                _ensure_extra().tensors.append(out_tensor)

            # Output-aligned tensors for streaming requests (both non-final and SEQ_FINAL rows)
            # and non-final rows go in RowExtra.tensors[] with token_range=[begin, end).
            # ROUTED_EXPERTS stays in FinalInfo.tensors[] on SEQ_FINAL rows per output.proto.
            emit_extra_gen_tensors = (
                (is_streaming_handle or is_non_final_row) and not stream_segs and s_idx == 0
            )
            if emit_extra_gen_tensors:
                seg_begin = (
                    row_replace_from if row_replace_from != wc.NO_REPLACE_FROM else prior_cnt
                )
                seg_end = seg_begin + len(toks)
                stream_gen_logits = getattr(res, "generation_logits", None)
                if stream_gen_logits is not None:
                    _ensure_extra().tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=seg_begin, end=seg_end),
                            ref=encode_tensor_ref(
                                stream_gen_logits,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                stream_add_gen = getattr(res, "additional_generation_outputs", None)
                stream_rexp = getattr(res, "routed_experts", None)
                if stream_rexp is None and isinstance(stream_add_gen, Mapping):
                    stream_rexp = stream_add_gen.get("routed_experts")
                if stream_rexp is not None and is_non_final_row:
                    _ensure_extra().tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                            ref=encode_tensor_ref(
                                stream_rexp,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                if stream_add_gen:
                    extra_tensors = _ensure_extra().tensors
                    for name, t in stream_add_gen.items():
                        if stream_rexp is not None and str(name) == "routed_experts":
                            continue
                        extra_tensors.append(
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                name=str(name),
                                token_range=pb.common_pb2.TokenRange(begin=seg_begin, end=seg_end),
                                ref=encode_tensor_ref(
                                    t,
                                    delivery_pref=tensor_delivery,
                                    max_inline_bytes=max_inline_bytes,
                                    blob_store=blob_store,
                                    session_id=session_id,
                                    handle=handle,
                                ),
                            )
                        )

            # Intermediate streaming metrics on non-final rows (RowExtra.step_metrics)
            if is_non_final_row:
                step_perf = getattr(res, "request_perf_metrics", None)
                if step_perf is None and wrapper_perf:
                    step_perf = wrapper_perf
                step_drafted = getattr(res, "per_pos_drafted", None)
                step_accepted = getattr(res, "per_pos_accepted", None)
                step_totals = getattr(res, "spec_dec_totals", None)
                has_step_spec = _has_active_spec_dec_stats(step_drafted, step_accepted, step_totals)
                if step_perf is not None or has_step_spec:
                    sm = _ensure_extra().step_metrics
                    if step_perf is not None:
                        sm.timing.CopyFrom(_encode_timing(step_perf))
                    if has_step_spec:
                        spec_msg = pb.output_pb2.SpecDecodingStats()
                        if step_drafted:
                            spec_msg.drafted_per_pos.extend(int(x) for x in step_drafted)
                        if step_accepted:
                            spec_msg.accepted_per_pos.extend(int(x) for x in step_accepted)
                        if step_totals is not None:
                            # Native LlmResult.spec_dec_totals is (accepted, drafted)
                            spec_msg.total_accepted = int(step_totals[0])
                            spec_msg.total_drafted = int(step_totals[1])
                        sm.spec.CopyFrom(spec_msg)

            # The context phase's handoff (CONTEXT_DONE)
            if s_idx == 0 and has_handoff:
                handoff_lps: Sequence[object] | None = row_lp
                if (
                    context_done
                    and num_seqs > 1
                    and log_probs is not None
                    and len(log_probs) > 1
                    and getattr(res, "first_gen_log_probs", None) is None
                ):
                    beam_entries = [
                        log_probs[bi] if bi < len(log_probs) else None for bi in range(num_seqs)
                    ]
                    has_entry = [
                        isinstance(be, Sequence)
                        and not isinstance(be, (str, bytes, bytearray))
                        and bool(be)
                        for be in beam_entries
                    ]
                    if all(has_entry):
                        handoff_lps = [
                            be[0]
                            for be in beam_entries
                            if isinstance(be, Sequence)
                            and not isinstance(be, (str, bytes, bytearray))
                        ]
                    elif not any(has_entry):
                        handoff_lps = None
                    else:
                        raise disagg_codec.DisaggNotSupportedError(
                            "multi-beam context_only result has partial per-beam log_probs "
                            "that cannot be aligned across all beams"
                        )
                _ensure_extra().handoff.CopyFrom(
                    disagg_codec.encode_result_handoff(
                        res,
                        handle,
                        handoff_lps,
                        prompt_embeds=(
                            prompt_embeds_by_client.get(handle)
                            if prompt_embeds_by_client is not None
                            else None
                        ),
                    )
                )

            # FinalInfo on SEQ_FINAL
            if not is_non_final_row:
                fi = _ensure_extra().final_info
                usage_d = getattr(res, "usage", None) or {}
                if "prompt_tokens" in usage_d and usage_d["prompt_tokens"] is not None:
                    fi.usage.prompt_tokens = int(usage_d["prompt_tokens"])
                else:
                    fi.usage.prompt_tokens = eff_prompt_len
                if "completion_tokens" in usage_d and usage_d["completion_tokens"] is not None:
                    fi.usage.completion_tokens = int(usage_d["completion_tokens"])
                elif context_done:
                    fi.usage.completion_tokens = 0
                elif is_streaming_handle and prior_token_counts is not None:
                    fi.usage.completion_tokens = (
                        len(toks) if is_beam_handle else (prior_cnt + len(toks))
                    )
                else:
                    fi.usage.completion_tokens = len(toks)
                fi.usage.cached_tokens = int(usage_d.get("cached_tokens", cached_tokens))
                if ctx_usage is not None:
                    fi.prefill_usage.CopyFrom(disagg_codec.encode_prefill_usage(ctx_usage))
                _populate_ctx_chunk_stats(fi, res)

                fi.decoding.decoding_iter = decoding_iter
                fi.decoding.avg_decoded_tokens_per_iter = float(
                    avg_d_val if avg_d_val is not None else 0.0
                )

                drafted = getattr(res, "per_pos_drafted", None)
                accepted = getattr(res, "per_pos_accepted", None)
                totals = getattr(res, "spec_dec_totals", None)
                if drafted is not None or accepted is not None or totals is not None:
                    spec_msg = pb.output_pb2.SpecDecodingStats()
                    if drafted:
                        spec_msg.drafted_per_pos.extend(int(x) for x in drafted)
                    if accepted:
                        spec_msg.accepted_per_pos.extend(int(x) for x in accepted)
                    if totals is not None:
                        # Native LlmResult.spec_dec_totals is (accepted, drafted)
                        spec_msg.total_accepted = int(totals[0])
                        spec_msg.total_drafted = int(totals[1])
                    fi.spec.CopyFrom(spec_msg)

                perf = getattr(res, "request_perf_metrics", None)
                if perf is None and wrapper_perf:
                    perf = wrapper_perf
                base_s = 0.0
                if perf is not None:
                    timing_msg = _encode_timing(perf)
                    fi.timing.CopyFrom(timing_msg)
                    base_s = float(timing_msg.host_accept_ns) * 1e-9

                tb = getattr(res, "time_breakdown_metrics", None)
                if tb is not None:
                    if base_s == 0.0 and isinstance(tb, Mapping):
                        # If time_breakdown uses native steady-clock seconds without a positive
                        # RequestTiming anchor, anchor against the earliest step/chunk timestamp
                        # and store it in fi.timing.host_accept_ns so the proxy can restore it.
                        tb_times = [
                            float(st[k])
                            for list_k in ("step_metrics", "ctx_chunk_metrics")
                            for st in (tb.get(list_k) or ())
                            for k in (
                                "forward_start_time",
                                "forward_end_time",
                                "sample_start_time",
                                "sample_end_time",
                                "token_time",
                            )
                            if st.get(k) is not None
                        ]
                        if tb_times:
                            base_s = min(tb_times)
                            fi.timing.host_accept_ns = int(round(base_s * 1e9))
                    tb_max_inline = (
                        int(tb.get("max_inline_bytes", max_inline_bytes))
                        if isinstance(tb, Mapping)
                        else 0
                    )
                    fi.time_breakdown.CopyFrom(
                        _encode_time_breakdown(
                            tb,
                            base_s=base_s,
                            max_inline_bytes=tb_max_inline,
                            delivery_pref=tensor_delivery,
                            blob_store=blob_store,
                            session_id=session_id,
                            handle=handle,
                        )
                    )

                # Non-streaming final tensors (or routed_experts once on final)
                gen_logits = getattr(res, "generation_logits", None)
                if (
                    gen_logits is not None
                    and not stream_segs
                    and not is_streaming_handle
                    and s_idx == 0
                ):
                    fi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=len(toks)),
                            ref=encode_tensor_ref(
                                gen_logits,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                add_gen = getattr(res, "additional_generation_outputs", None)
                rexp = getattr(res, "routed_experts", None)
                if rexp is None and isinstance(add_gen, Mapping):
                    rexp = add_gen.get("routed_experts")
                if rexp is not None and s_idx == 0:
                    fi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                            ref=encode_tensor_ref(
                                rexp,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                if add_gen and not stream_segs and not is_streaming_handle and s_idx == 0:
                    for name, t in add_gen.items():
                        if rexp is not None and str(name) == "routed_experts":
                            continue
                        fi.tensors.append(
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                name=str(name),
                                ref=encode_tensor_ref(
                                    t,
                                    delivery_pref=tensor_delivery,
                                    max_inline_bytes=max_inline_bytes,
                                    blob_store=blob_store,
                                    session_id=session_id,
                                    handle=handle,
                                ),
                            )
                        )
                cancel_r = int(getattr(res, "cancel_reason", 0) or 0)
                if cancel_r:
                    fi.cancel_reason = cancel_r

            if is_streaming_handle and not context_done:
                batch_token_counts[tok_count_key] = (
                    len(toks) if is_beam_handle else (prior_cnt + len(toks))
                )

            frame_rows.append(
                wc.FrameRow(
                    handle=handle,
                    seq=seq_num,
                    tokens=[] if context_done else toks,
                    finish=finish_code,
                    row_flags=flags,
                    stop_index=stop_index,
                    replace_from=row_replace_from,
                    cum_logprob=clp,
                    decoding_iter=decoding_iter,
                    cached_tokens=cached_tokens,
                    avg_decoded_tokens_per_iter=avg_d_val,
                    lp_sampled=lp_s,
                    lp_rank=lp_r,
                    lp_topk=lp_tk,
                    extra=extra,
                )
            )

    return frame_rows


_SUPPRESS_CTX_CHUNKS_SUPPORT_CACHE: weakref.WeakKeyDictionary[object, tuple[object, bool]] = (
    weakref.WeakKeyDictionary()
)


def _native_supports_suppress_ctx_chunks(native: object, fn: object) -> bool:
    """Return whether ``native.encode_step_fast`` accepts ``suppress_ctx_chunks_cids``.

    Checks an explicit ``SUPPORTS_SUPPRESS_CTX_CHUNKS`` capability flag first and falls back to
    ``inspect.signature(fn)`` for mock modules or older builds without the flag. Results are
    cached weakly by ``native`` (keyed against ``fn`` identity) so capability detection runs once
    per native module without catching runtime ``TypeError`` from inside ``encode_step_fast``.
    """
    flag = getattr(native, "SUPPORTS_SUPPRESS_CTX_CHUNKS", None)
    if isinstance(flag, bool):
        return flag

    try:
        cached = _SUPPRESS_CTX_CHUNKS_SUPPORT_CACHE.get(native)
    except TypeError:
        cached = None
    if cached is not None and cached[0] is fn:
        return cached[1]

    supported = False
    if callable(fn):
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            param = sig.parameters.get("suppress_ctx_chunks_cids")
            supported = (
                param is not None and param.kind != inspect.Parameter.POSITIONAL_ONLY
            ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    with contextlib.suppress(TypeError):
        _SUPPRESS_CTX_CHUNKS_SUPPORT_CACHE[native] = (fn, supported)
    return supported


def encode_step_responses_bytes(
    responses: Sequence[object],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[ProtoMessage | bytes] = (),
    iteration_stats: Sequence[ProtoMessage | bytes] = (),
    lora_set_changed: Sequence[ProtoMessage | bytes] = (),
    tensor_delivery: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    prompt_token_ids_by_client: Optional[Mapping[int, Sequence[int]]] = None,
    first_gen_token_by_client: Optional[Mapping[int | tuple[int, int], int]] = None,
    suppress_ctx_chunks_cids: Optional[Collection[int]] = None,
    beam_cids: Optional[Collection[int]] = None,
    streaming_cids: Optional[Collection[int]] = None,
    prompt_len_by_client: Optional[Mapping[int, int]] = None,
    effective_max_tokens_by_client: Optional[Mapping[int, int | tuple[int, bool]]] = None,
    prior_token_counts: Optional[Mapping[tuple[int, int], int]] = None,
    prompt_embeds_by_client: Optional[Mapping[int, object]] = None,
    backend: str | None = None,
) -> bytes:
    """Encode step responses directly into serialized ServerMessage{frame} bytes.

    Uses the native C++ fast encoder when available and every response is a plain step row
    without RowExtra; otherwise builds FrameRow objects and encodes directly to ServerMessage
    bytes without a Frame.FromString / ServerMessage.SerializeToString round-trip.
    """
    ts = emit_time_ns or time.monotonic_ns()
    if (
        not acks
        and not iteration_stats
        and not lora_set_changed
        and not beam_cids
        and not effective_max_tokens_by_client
        and not prompt_embeds_by_client
    ):
        native = _native.resolve(backend)
        encode_step_fast = getattr(native, "encode_step_fast", None) if native is not None else None
        if callable(encode_step_fast):
            fast_bytes: Optional[bytes] = None
            if suppress_ctx_chunks_cids is not None:
                if _native_supports_suppress_ctx_chunks(native, encode_step_fast):
                    fast_bytes = encode_step_fast(
                        responses,
                        frame_seq=frame_seq,
                        iter_first=iter_first,
                        iter_last=iter_last,
                        emit_time_ns=ts,
                        server_message=True,
                        suppress_ctx_chunks_cids=suppress_ctx_chunks_cids,
                    )
            else:
                fast_bytes = encode_step_fast(
                    responses,
                    frame_seq=frame_seq,
                    iter_first=iter_first,
                    iter_last=iter_last,
                    emit_time_ns=ts,
                    server_message=True,
                )
            if fast_bytes is not None:
                return fast_bytes

    written_shm: list[pb.common_pb2.ShmLocation] = []
    outer_shm = getattr(_UNTRACKED_SHM, "locations", None)
    _UNTRACKED_SHM.locations = written_shm
    rollback_journal = _EncodeRollbackJournal()
    outer_journal: Optional[_EncodeRollbackJournal] = getattr(
        _TRACKED_ENCODE_ROLLBACK, "journal", None
    )
    _TRACKED_ENCODE_ROLLBACK.journal = rollback_journal
    encoded = False
    try:
        frame_rows = _build_frame_rows(
            responses,
            tensor_delivery=tensor_delivery,
            max_inline_bytes=max_inline_bytes,
            blob_store=blob_store,
            session_id=session_id,
            prompt_token_ids_by_client=prompt_token_ids_by_client,
            first_gen_token_by_client=first_gen_token_by_client,
            suppress_ctx_chunks_cids=suppress_ctx_chunks_cids,
            beam_cids=beam_cids,
            streaming_cids=streaming_cids,
            prompt_len_by_client=prompt_len_by_client,
            effective_max_tokens_by_client=effective_max_tokens_by_client,
            prior_token_counts=prior_token_counts,
            prompt_embeds_by_client=prompt_embeds_by_client,
        )
        out = wc.encode_frame_bytes(
            frame_rows,
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            emit_time_ns=ts,
            acks=acks,
            iteration_stats=iteration_stats,
            lora_set_changed=lora_set_changed,
            server_message=True,
            backend=backend,
        )
        encoded = True
        return out
    finally:
        try:
            if not encoded:
                unlink_untracked_shm(written_shm)
                rollback_journal.rollback()
        finally:
            _UNTRACKED_SHM.locations = outer_shm
            if encoded and outer_shm is not None:
                outer_shm.extend(written_shm)
            _TRACKED_ENCODE_ROLLBACK.journal = outer_journal
            if encoded and outer_journal is not None:
                outer_journal.extend(rollback_journal)


def encode_step_responses(
    responses: Sequence[object],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[ProtoMessage | bytes] = (),
    iteration_stats: Sequence[ProtoMessage | bytes] = (),
    lora_set_changed: Sequence[ProtoMessage | bytes] = (),
    tensor_delivery: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    prompt_token_ids_by_client: Optional[Mapping[int, Sequence[int]]] = None,
    first_gen_token_by_client: Optional[Mapping[int | tuple[int, int], int]] = None,
    suppress_ctx_chunks_cids: Optional[Collection[int]] = None,
    beam_cids: Optional[Collection[int]] = None,
    streaming_cids: Optional[Collection[int]] = None,
    prompt_len_by_client: Optional[Mapping[int, int]] = None,
    prior_token_counts: Optional[Mapping[tuple[int, int], int]] = None,
    prompt_embeds_by_client: Optional[Mapping[int, object]] = None,
) -> pb.session_pb2.ServerMessage:
    """Encode step responses (LlmResponse / ZmqStepResponse / dict) into ServerMessage(frame=...).

    Raises TypeError or ValueError for malformed external tensor descriptors and
    DisaggNotSupportedError for disaggregated state the ZeroMQ wire cannot represent.
    """
    written_shm: list[pb.common_pb2.ShmLocation] = []
    outer_shm = getattr(_UNTRACKED_SHM, "locations", None)
    _UNTRACKED_SHM.locations = written_shm
    rollback_journal = _EncodeRollbackJournal()
    outer_journal: Optional[_EncodeRollbackJournal] = getattr(
        _TRACKED_ENCODE_ROLLBACK, "journal", None
    )
    _TRACKED_ENCODE_ROLLBACK.journal = rollback_journal
    encoded = False
    try:
        frame_rows = _build_frame_rows(
            responses,
            tensor_delivery=tensor_delivery,
            max_inline_bytes=max_inline_bytes,
            blob_store=blob_store,
            session_id=session_id,
            prompt_token_ids_by_client=prompt_token_ids_by_client,
            first_gen_token_by_client=first_gen_token_by_client,
            suppress_ctx_chunks_cids=suppress_ctx_chunks_cids,
            beam_cids=beam_cids,
            streaming_cids=streaming_cids,
            prompt_len_by_client=prompt_len_by_client,
            prior_token_counts=prior_token_counts,
            prompt_embeds_by_client=prompt_embeds_by_client,
        )
        frame = wc.encode_frame(
            frame_rows,
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            emit_time_ns=emit_time_ns or time.monotonic_ns(),
            acks=acks,
            iteration_stats=iteration_stats,
            lora_set_changed=lora_set_changed,
        )
        out = pb.session_pb2.ServerMessage(frame=frame)
        encoded = True
        return out
    finally:
        try:
            if not encoded:
                unlink_untracked_shm(written_shm)
                rollback_journal.rollback()
        finally:
            _UNTRACKED_SHM.locations = outer_shm
            if encoded and outer_shm is not None:
                outer_shm.extend(written_shm)
            _TRACKED_ENCODE_ROLLBACK.journal = outer_journal
            if encoded and outer_journal is not None:
                outer_journal.extend(rollback_journal)


# ============================================================================
# Response Decoding (Frame / ServerMessage -> list[ZmqStepResponse])
# ============================================================================


def _decode_timing(msg: pb.output_pb2.RequestTiming) -> dict[str, object]:
    out: dict[str, object] = {
        "host_accept_ns": int(msg.host_accept_ns),
        "kv_cache_hit_rate": float(msg.kv_cache_hit_rate),
        "first_iter": int(msg.first_iter),
        "last_iter": int(msg.last_iter),
    }
    for opt_k in (
        "first_scheduled_us",
        "first_token_us",
        "last_token_us",
        "kv_transfer_start_us",
        "kv_transfer_end_us",
        "kv_transfer_bytes",
        "kv_transfer_local_bytes",
    ):
        if msg.HasField(opt_k):
            out[opt_k] = int(getattr(msg, opt_k))
    if msg.HasField("kv_transfer_local_duration_s"):
        out["kv_transfer_local_duration_s"] = float(msg.kv_transfer_local_duration_s)
    if msg.HasField("kv_blocks"):
        out["kv_blocks"] = {
            "allocated": int(msg.kv_blocks.allocated),
            "new_blocks": int(msg.kv_blocks.new_blocks),
            "reused": int(msg.kv_blocks.reused),
            "missed": int(msg.kv_blocks.missed),
        }
    return out


def _decode_time_breakdown(
    msg: pb.output_pb2.TimeBreakdown,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    _allow_indirection: bool = True,
) -> dict[str, object]:
    ref_kind = msg.WhichOneof("payload_ref")
    if ref_kind == "shm":
        if not _allow_indirection:
            raise ValueError("Nested TimeBreakdown.shm indirection is not allowed")
        raw = wc.read_shm_bytes(msg.shm, unlink=unlink_shm)
        inner = pb.output_pb2.TimeBreakdown()
        try:
            inner.ParseFromString(raw)
        except DecodeError as exc:
            raise ValueError(f"Malformed indirect TimeBreakdown.shm payload: {exc}") from exc
        return _decode_time_breakdown(
            inner,
            blob_store=blob_store,
            session_id=session_id,
            _allow_indirection=False,
        )
    if ref_kind == "blob":
        if not _allow_indirection:
            raise ValueError("Nested TimeBreakdown.blob indirection is not allowed")
        if blob_store is None:
            raise ValueError("Cannot decode TimeBreakdown.blob without blob_store")
        raw, digest = blob_store.get_blob(msg.blob.blob_id, session_id=session_id)
        if msg.blob.digest and bytes(msg.blob.digest) != digest:
            raise ValueError("TimeBreakdown blob SHA-256 verification failed")
        inner = pb.output_pb2.TimeBreakdown()
        try:
            inner.ParseFromString(raw)
        except DecodeError as exc:
            raise ValueError(f"Malformed indirect TimeBreakdown.blob payload: {exc}") from exc
        return _decode_time_breakdown(
            inner,
            blob_store=blob_store,
            session_id=session_id,
            _allow_indirection=False,
        )

    def _dec_step(st: pb.output_pb2.StepTiming) -> dict[str, object]:
        d: dict[str, object] = {
            "forward_start_us": int(st.forward_start_us),
            "forward_end_us": int(st.forward_end_us),
            "sample_start_us": int(st.sample_start_us),
            "sample_end_us": int(st.sample_end_us),
            "token_us": int(st.token_us),
        }
        if st.HasField("iter"):
            d["iter"] = int(st.iter)
        if st.HasField("gpu_forward_ms"):
            d["gpu_forward_ms"] = float(st.gpu_forward_ms)
        if st.HasField("gpu_sample_ms"):
            d["gpu_sample_ms"] = float(st.gpu_sample_ms)
        return d

    out: dict[str, object] = {
        "steps": [_dec_step(s) for s in msg.steps],
        "ctx_chunks": [_dec_step(s) for s in msg.ctx_chunks],
        "steps_offset": int(msg.steps_offset),
        "ctx_chunks_offset": int(msg.ctx_chunks_offset),
        "has_more": bool(msg.has_more),
    }
    if msg.HasField("ctx_gpu_forward_ms"):
        out["ctx_gpu_forward_ms"] = float(msg.ctx_gpu_forward_ms)
    if msg.HasField("ctx_gpu_sample_ms"):
        out["ctx_gpu_sample_ms"] = float(msg.ctx_gpu_sample_ms)
    return out


def _decode_single_non_error_row(
    row: wc.FrameRow,
    fseq: int,
    fr_map: Mapping[int, object],
    *,
    extra: pb.output_pb2.RowExtra | None,
    blob_store: Optional[_BlobStoreProtocol],
    session_id: int,
    unlink_shm: bool,
    prefer_torch: bool,
) -> ZmqStepResponse:
    """Decode one validated non-error ``FrameRow`` into a ``ZmqStepResponse``."""
    from . import disagg_codec

    # Reconstruct per-token logprobs
    log_probs_out: Optional[list[list[float | dict[int, ZmqLogprob]]]] = None
    if row.lp_sampled is not None:
        per_tok: list[float | dict[int, ZmqLogprob]] = []
        for ti, tok_id in enumerate(row.tokens):
            sampled_lp = row.lp_sampled[ti]
            rk = row.lp_rank[ti] if row.lp_rank is not None else 0
            cands = row.lp_topk[ti] if row.lp_topk is not None else []
            if cands or rk != 0:
                target_lp = sampled_lp
                for cid, clp in cands:
                    if cid == tok_id:
                        target_lp = clp
                # Preserve native sampler invariant: sampled token is always the first dict key.
                d: dict[int, ZmqLogprob] = {tok_id: ZmqLogprob(logprob=target_lp, rank=rk or None)}
                for r_idx, (cid, clp) in enumerate(cands, 1):
                    if cid == tok_id:
                        continue
                    d[cid] = ZmqLogprob(logprob=clp, rank=r_idx)
                per_tok.append(d)
            else:
                per_tok.append(sampled_lp)
        # Strip slot 0 padding inserted by _extract_row_logprobs when disaggregated
        # generation_only omits logprobs for token 0 (len(lp_seq) == len(tokens) - 1).
        if bool(row.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) and len(per_tok) >= 1:
            per_tok = per_tok[1:]
        log_probs_out = [per_tok]

    fr_enum = fr_map[row.finish]
    res = ZmqStepResult(
        is_final=bool(row.row_flags & wc.ROW_FLAG_SEQ_FINAL),
        is_request_done=bool(row.row_flags & wc.ROW_FLAG_REQUEST_DONE),
        sequence_index=row.seq,
        output_token_ids=[row.tokens if isinstance(row.tokens, list) else list(row.tokens)],
        cum_log_probs=[row.cum_logprob] if row.cum_logprob is not None else None,
        log_probs=log_probs_out,
        finish_reasons=[fr_enum],
        stop_index=row.stop_index,
        replace_from=row.replace_from,
        row_flags=row.row_flags,
        cached_tokens=row.cached_tokens,
        decoding_iter=row.decoding_iter,
        avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
    )

    req_id = row.handle
    if extra is not None:
        if extra.HasField("prompt_info"):
            pi = extra.prompt_info
            req_id = int(pi.engine_request_id) or row.handle
            res.prompt_len = int(pi.prompt_len)
            res.effective_max_tokens = int(pi.max_tokens)
            res.max_tokens_clamped = bool(pi.max_tokens_clamped)
            if pi.expanded_prompt_tokens:
                res.expanded_prompt_tokens = list(pi.expanded_prompt_tokens)
            if pi.HasField("prompt_logprobs"):
                res.prompt_logprobs = decode_prompt_logprobs(
                    pi.prompt_logprobs,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                )
            if pi.HasField("prefill_usage"):
                res.ctx_usage = disagg_codec.decode_prefill_usage(pi.prefill_usage)
            if pi.HasField("ctx_chunks"):
                _restore_ctx_chunk_stats(res, pi.ctx_chunks)
            for out_tensor in pi.tensors:
                t = decode_tensor_ref(
                    out_tensor.ref,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                    prefer_torch=prefer_torch,
                )
                if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS:
                    res.context_logits = t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT:
                    res.encoder_output = t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT:
                    if res.additional_context_outputs is None:
                        res.additional_context_outputs = {}
                    res.additional_context_outputs[out_tensor.name] = t

        if extra.HasField("handoff"):
            disagg_codec.apply_result_handoff(res, extra.handoff, prefer_torch=prefer_torch)

        # Streaming append-only OutputTensor segments
        for out_tensor in extra.tensors:
            decoded_t = (
                decode_tensor_ref(
                    out_tensor.ref,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                    prefer_torch=prefer_torch,
                )
                if out_tensor.HasField("ref")
                else None
            )
            trange = (int(out_tensor.token_range.begin), int(out_tensor.token_range.end))
            name = out_tensor.name if out_tensor.HasField("name") else ""
            res.streaming_tensor_ranges.append((int(out_tensor.kind), name, trange, decoded_t))
            if decoded_t is not None:
                if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                    res.generation_logits = decoded_t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                    res.routed_experts = decoded_t
                    if res.additional_generation_outputs is None:
                        res.additional_generation_outputs = {}
                    res.additional_generation_outputs["routed_experts"] = decoded_t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                    if res.additional_generation_outputs is None:
                        res.additional_generation_outputs = {}
                    res.additional_generation_outputs[name] = decoded_t

        if extra.HasField("step_metrics"):
            sm = extra.step_metrics
            if sm.HasField("timing"):
                res.request_perf_metrics = _decode_timing(sm.timing)
            if sm.HasField("spec"):
                res.per_pos_drafted = list(sm.spec.drafted_per_pos)
                res.per_pos_accepted = list(sm.spec.accepted_per_pos)
                res.spec_dec_totals = (
                    int(sm.spec.total_accepted),
                    int(sm.spec.total_drafted),
                )

        if extra.HasField("final_info"):
            fi = extra.final_info
            if fi.HasField("usage"):
                res.usage = {
                    "prompt_tokens": int(fi.usage.prompt_tokens),
                    "completion_tokens": int(fi.usage.completion_tokens),
                    "cached_tokens": int(fi.usage.cached_tokens),
                }
                if res.cached_tokens == 0:
                    res.cached_tokens = int(fi.usage.cached_tokens)
            if fi.HasField("prefill_usage"):
                res.ctx_usage = disagg_codec.decode_prefill_usage(fi.prefill_usage)
            if fi.HasField("ctx_chunks"):
                _restore_ctx_chunk_stats(res, fi.ctx_chunks)
            if fi.HasField("decoding"):
                if fi.decoding.decoding_iter:
                    res.decoding_iter = int(fi.decoding.decoding_iter)
                if (
                    fi.decoding.avg_decoded_tokens_per_iter
                    or res.avg_decoded_tokens_per_iter is None
                ):
                    res.avg_decoded_tokens_per_iter = float(fi.decoding.avg_decoded_tokens_per_iter)
            if fi.HasField("spec"):
                res.per_pos_drafted = list(fi.spec.drafted_per_pos)
                res.per_pos_accepted = list(fi.spec.accepted_per_pos)
                res.spec_dec_totals = (
                    int(fi.spec.total_accepted),
                    int(fi.spec.total_drafted),
                )
            if fi.HasField("timing"):
                res.request_perf_metrics = _decode_timing(fi.timing)
            if fi.HasField("time_breakdown"):
                res.time_breakdown_metrics = _decode_time_breakdown(
                    fi.time_breakdown,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                )
            if fi.cancel_reason:
                res.cancel_reason = int(fi.cancel_reason)
            for out_tensor in fi.tensors:
                t = decode_tensor_ref(
                    out_tensor.ref,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=unlink_shm,
                    prefer_torch=prefer_torch,
                )
                if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                    res.generation_logits = t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                    res.routed_experts = t
                    if res.additional_generation_outputs is None:
                        res.additional_generation_outputs = {}
                    res.additional_generation_outputs["routed_experts"] = t
                elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                    if res.additional_generation_outputs is None:
                        res.additional_generation_outputs = {}
                    res.additional_generation_outputs[out_tensor.name] = t

    if extra is not None:
        try:
            disagg_codec.apply_result_multimodal(res, extra)
        except (TypeError, ValueError) as exc:
            for handle in external_tensor_handles_in(extra):
                release_external_tensor_handle(handle)
            if unlink_shm:
                unlink_untracked_shm(shm_locations_in(extra))
            return ZmqStepResponse(
                client_id=row.handle,
                request_id=req_id,
                error_msg=f"Invalid multimodal result: {exc}",
                frame_seq=fseq,
            )

    return ZmqStepResponse(
        client_id=row.handle,
        request_id=req_id,
        result=res,
        frame_seq=fseq,
    )


def _decode_frame_rows(
    rows: Sequence[wc.FrameRow],
    fseq: int,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
    failed_handles_out: Optional[list[tuple[int, Exception]]] = None,
) -> list[ZmqStepResponse]:
    """Decode validated ``FrameRow`` objects into ``ZmqStepResponse`` objects."""
    responses: list[ZmqStepResponse] = []
    ctx_done_rows_by_handle: dict[int, list[ZmqStepResponse]] = {}
    fr_map = _get_finish_reason_map()

    for row in rows:
        extra = row.parsed_extra()
        # Error termination row (or unknown finish enum value treated as ERROR per common.proto)
        if row.finish == pb.common_pb2.FINISH_REASON_ERROR or row.finish not in fr_map:
            if row.finish == pb.common_pb2.FINISH_REASON_ERROR:
                err_msg = "Engine error"
            else:
                err_msg = f"Unknown finish reason code {row.finish}"
            err_info: dict[str, object] = {
                "code": int(pb.common_pb2.ERROR_CODE_INTERNAL),
                "retry_scope": int(pb.common_pb2.RETRY_SCOPE_NONE),
                "engine_fatal": False,
            }
            if extra is not None and extra.HasField("error"):
                e = extra.error
                err_msg = e.message or err_msg
                err_info = {
                    "code": int(e.code),
                    "retry_scope": int(e.retry_scope),
                    "field": e.field if e.HasField("field") else None,
                    "message": e.message,
                    "engine_fatal": bool(e.engine_fatal),
                }
            if unlink_shm and extra is not None:
                unlink_untracked_shm(shm_locations_in(extra))
            responses.append(
                ZmqStepResponse(
                    client_id=row.handle,
                    request_id=row.handle,
                    result=None,
                    error_msg=err_msg,
                    error_info=err_info,
                    frame_seq=fseq,
                )
            )
            continue

        if unlink_shm:
            try:
                step_rsp = _decode_single_non_error_row(
                    row,
                    fseq,
                    fr_map,
                    extra=extra,
                    blob_store=blob_store,
                    session_id=session_id,
                    unlink_shm=True,
                    prefer_torch=prefer_torch,
                )
            except (
                OSError,
                ValueError,
                TypeError,
                OverflowError,
                struct.error,
                RuntimeError,
                DecodeError,
            ) as row_exc:
                if extra is not None:
                    unlink_untracked_shm(shm_locations_in(extra))
                    for handle in external_tensor_handles_in(extra):
                        release_external_tensor_handle(handle)
                if failed_handles_out is not None:
                    failed_handles_out.append((row.handle, row_exc))
                generic_msg = "Failed to decode response payload"
                responses.append(
                    ZmqStepResponse(
                        client_id=row.handle,
                        request_id=row.handle,
                        result=None,
                        error_msg=generic_msg,
                        error_info={
                            "code": int(pb.common_pb2.ERROR_CODE_INTERNAL),
                            "retry_scope": int(pb.common_pb2.RETRY_SCOPE_NONE),
                            "message": generic_msg,
                            "engine_fatal": False,
                        },
                        frame_seq=fseq,
                    )
                )
                continue
        else:
            step_rsp = _decode_single_non_error_row(
                row,
                fseq,
                fr_map,
                extra=extra,
                blob_store=blob_store,
                session_id=session_id,
                unlink_shm=False,
                prefer_torch=prefer_torch,
            )

        responses.append(step_rsp)
        if row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE:
            ctx_done_rows_by_handle.setdefault(row.handle, []).append(step_rsp)

    # For CONTEXT_DONE responses, only row 0 carries RowExtra.handoff with the full per-beam
    # first_gen_tokens vector while sibling rows carry empty tokens. Distribute one first token to
    # each returned beam row (including beam_width > num_return_beams where len(first_tokens) >
    # len(group)) so downstream beam coalescing reconstructs [[t0], [t1], ...] instead of
    # [[t0, t1, ...], []].
    for group in ctx_done_rows_by_handle.values():
        handoff_row = next(
            (
                r
                for r in group
                if r.result is not None and r.result.context_phase_params is not None
            ),
            None,
        )
        if handoff_row is None or handoff_row.result is None:
            continue
        first_tokens = list(handoff_row.result.context_phase_params.first_gen_tokens or ())
        if not first_tokens or len(first_tokens) < len(group):
            continue
        first_lps = list(handoff_row.result.first_gen_log_probs or ())
        # Only redistribute for multi-row beam groups or explicit single-row beam-search truncation
        # (replace_from != NO_REPLACE_FROM); leave single-sequence multi-token context_only intact.
        is_beam_handoff = len(group) > 1 or (
            handoff_row.result.replace_from != wc.NO_REPLACE_FROM and len(first_tokens) > 1
        )
        if (
            is_beam_handoff
            and handoff_row.result.output_token_ids == [first_tokens]
            and all(
                r.result is not None and r.result.output_token_ids == [[]]
                for r in group
                if r is not handoff_row
            )
        ):
            ordered_group = sorted(
                group, key=lambda r: r.result.sequence_index if r.result is not None else 0
            )
            can_distribute_lps = len(first_lps) >= len(ordered_group) and all(
                r.result is not None and r.result.log_probs is None
                for r in ordered_group
                if r is not handoff_row
            )
            for idx, r in enumerate(ordered_group):
                if r.result is not None:
                    r.result.output_token_ids = [[first_tokens[idx]]]
                    if can_distribute_lps:
                        r.result.log_probs = [[first_lps[idx]]]

    return responses


def decode_step_server_message_bytes(
    payload: bytes,
    *,
    results_map: Mapping[int, object] | None = None,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
    backend: str | None = None,
    frame_metadata_out: Optional[dict[str, object]] = None,
    failed_handles_out: Optional[list[tuple[int, Exception]]] = None,
) -> tuple[Optional[int], list[ZmqStepResponse], bool]:
    """Decode serialized ``ServerMessage`` bytes directly without protobuf round-trips.

    Returns ``(frame_seq, responses, pre_finalized)`` where ``frame_seq`` is None when the
    ``ServerMessage`` carries a non-frame payload, and ``pre_finalized`` is True when the native
    C++ fast path already applied beam coalescing, ``is_final = is_request_done``, and
    ``logprobs_simple_format`` collapsing (so no RowExtra post-processing is needed).
    When ``frame_metadata_out`` is supplied, piggybacked ``acks``, ``iteration_stats``, and
    ``lora_set_changed`` lists from the decoded ``Frame`` are stored in it.
    """
    native = _native.resolve(backend)
    if native is not None and hasattr(native, "decode_step_server_message_fast"):
        fast = native.decode_step_server_message_fast(
            payload,
            results_map,
            response_type=ZmqStepResponse,
            result_type=_FastZmqStepResult,
            finish_reasons=_get_finish_reason_tuple(),
            logprob_type=ZmqLogprob,
        )
        if fast is not None:
            fseq, rsps = fast
            if frame_metadata_out is not None:
                frame_metadata_out["acks"] = []
                frame_metadata_out["iteration_stats"] = []
                frame_metadata_out["lora_set_changed"] = []
            return int(fseq), rsps, True

    try:
        kind, decoded = wc.parse_server_message(payload, backend=backend)
    except Exception:
        if unlink_shm:
            try:
                fallback_msg = pb.session_pb2.ServerMessage()
                fallback_msg.ParseFromString(payload)
                unlink_untracked_shm(shm_locations_in(fallback_msg))
            except (DecodeError, OSError, ValueError, TypeError, RuntimeError):
                pass
        raise
    if kind != "frame" or not isinstance(decoded, wc.DecodedFrame):
        return None, [], False
    if frame_metadata_out is not None:
        frame_metadata_out["acks"] = decoded.acks
        frame_metadata_out["iteration_stats"] = decoded.iteration_stats
        frame_metadata_out["lora_set_changed"] = decoded.lora_set_changed
    try:
        rsps = _decode_frame_rows(
            decoded.rows,
            int(decoded.frame_seq),
            blob_store=blob_store,
            session_id=session_id,
            unlink_shm=unlink_shm,
            prefer_torch=prefer_torch,
            failed_handles_out=failed_handles_out,
        )
    except Exception:
        if unlink_shm:
            for row in decoded.rows:
                if row.extra is not None:
                    unlink_untracked_shm(shm_locations_in(row.extra))
        raise
    return int(decoded.frame_seq), rsps, False


def decode_step_frame(
    frame: pb.output_pb2.Frame | pb.session_pb2.ServerMessage,
    *,
    blob_store: Optional[_BlobStoreProtocol] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
    failed_handles_out: Optional[list[tuple[int, Exception]]] = None,
) -> list[ZmqStepResponse]:
    """Decode output_pb2.Frame (or ServerMessage) into GenerationResult-compatible ZmqStepResponse objects.

    Raises DisaggNotSupportedError for a row whose handoff is signed (this wire accepts
    integrity scheme NONE only).
    """
    if isinstance(frame, pb.session_pb2.ServerMessage):
        if frame.WhichOneof("payload") != "frame":
            raise ValueError(f"Expected frame ServerMessage, got {frame.WhichOneof('payload')!r}")
        frame = frame.frame

    try:
        rows = wc.decode_frame(frame)
    except Exception:
        if unlink_shm:
            unlink_untracked_shm(shm_locations_in(frame))
        raise
    try:
        return _decode_frame_rows(
            rows,
            int(frame.frame_seq),
            blob_store=blob_store,
            session_id=session_id,
            unlink_shm=unlink_shm,
            prefer_torch=prefer_torch,
            failed_handles_out=failed_handles_out,
        )
    except Exception:
        if unlink_shm:
            for row in rows:
                if row.extra is not None:
                    unlink_untracked_shm(shm_locations_in(row.extra))
        raise


__all__ = [
    "DecodedCancelBatch",
    "DecodedRequest",
    "RawTensor",
    "ZmqFinishReason",
    "ZmqLogprob",
    "ZmqStepResponse",
    "ZmqStepResult",
    "capture_encode_rollback",
    "decode_cancel_batch",
    "decode_inline_tensor",
    "decode_prompt_logprobs",
    "decode_request_proto",
    "decode_step_frame",
    "decode_step_server_message_bytes",
    "decode_submit_batch",
    "decode_tensor_ref",
    "encode_cancel_batch",
    "encode_generation_requests",
    "encode_inline_tensor",
    "encode_prompt_logprobs",
    "encode_step_responses",
    "encode_step_responses_bytes",
    "encode_tensor_ref",
]
