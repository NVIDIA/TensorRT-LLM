# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BlobService client and local INLINE / SHM / CUDA_IPC / BLOB_FETCH tensor transport helpers."""

from __future__ import annotations

import base64
import hashlib
import logging
from collections.abc import AsyncIterator, Sequence

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

from .errors import EngineClientError, EngineProtocolError

__all__ = [
    "BlobClient",
    "DEFAULT_MAX_SHM_BYTES",
    "DEFAULT_UPLOAD_CHUNK_BYTES",
    "TensorData",
    "choose_tensor_delivery",
    "decode_tensor_raw",
    "encode_tensor_raw",
]

DEFAULT_UPLOAD_CHUNK_BYTES = 1 << 20  # 1 MiB chunks for UploadBlob streaming
DEFAULT_MAX_SHM_BYTES = 256 << 20  # 256 MiB fallback cap for inbound SHM/blob reads

logger = logging.getLogger(__name__)


class TensorData:
    """Lightweight CPU fallback container when neither torch nor numpy is installed."""

    __slots__ = ("dtype", "shape", "raw")

    def __init__(self, dtype: int, shape: Sequence[int], raw: bytes) -> None:
        self.dtype = int(dtype)
        self.shape = tuple(int(d) for d in shape)
        self.raw = bytes(raw)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TensorData):
            return NotImplemented
        return self.dtype == other.dtype and self.shape == other.shape and self.raw == other.raw

    def __repr__(self) -> str:
        return f"TensorData(dtype={self.dtype}, shape={self.shape}, nbytes={len(self.raw)})"


def encode_tensor_raw(tensor: object) -> tuple[int, list[int], bytes]:
    """Encode torch.Tensor, numpy.ndarray, TensorData, or (dtype, shape, data) dict to raw bytes."""
    if isinstance(tensor, TensorData):
        return tensor.dtype, list(tensor.shape), tensor.raw
    if isinstance(tensor, dict) and {"dtype", "shape", "data"}.issubset(tensor):
        dtype = tensor["dtype"]
        if isinstance(dtype, str):
            dt = wire_codec._NAME_TO_DTYPE.get(dtype)
            if dt is None:
                raise ValueError(f"Unsupported tensor dtype: {dtype!r}")
        else:
            dt = int(dtype)
        data = tensor["data"]
        if isinstance(data, str):
            raw = base64.b64decode(data)
        else:
            raw = bytes(data)
        return dt, [int(d) for d in tensor["shape"]], raw
    return wire_codec.tensor_to_raw_bytes(tensor)


def decode_tensor_raw(
    dtype: int,
    shape: Sequence[int],
    raw: bytes,
    *,
    prefer_torch: bool = True,
) -> object:
    """Decode (dtype, shape, raw bytes) to torch.Tensor, numpy.ndarray, or TensorData fallback."""
    info = wire_codec.DTYPE_INFO.get(int(dtype))
    if info is None:
        raise ValueError(f"Unsupported DType enum: {dtype}")
    numel = 1
    for d in shape:
        di = int(d)
        if di < 0:
            raise ValueError(f"Invalid negative dimension in tensor shape: {list(shape)}")
        numel *= di
    expected = numel * info[2]
    if len(raw) != expected:
        raise ValueError(
            f"Tensor byte size {len(raw)} != expected {expected} for shape={list(shape)} dtype={info[1]}"
        )
    try:
        return wire_codec.raw_bytes_to_tensor(dtype, shape, raw, prefer_torch=prefer_torch)
    except ImportError:
        return TensorData(dtype=dtype, shape=shape, raw=raw)


def choose_tensor_delivery(
    raw_size: int,
    *,
    supported_deliveries: Sequence[int] = (),
    max_inline_bytes: int = 0,
    prefer_shm: bool = False,
) -> int:
    """Select an upload/input tensor delivery mode from INLINE, SHM, or BLOB_FETCH."""
    raw_size = int(raw_size)
    if raw_size < 0:
        raise ValueError(f"Invalid negative tensor raw_size: {raw_size}")
    supported = (
        {int(d) for d in supported_deliveries}
        if supported_deliveries
        else {
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        }
    )
    if pb.common_pb2.TENSOR_DELIVERY_INLINE in supported and (
        max_inline_bytes <= 0 or raw_size <= max_inline_bytes
    ):
        return pb.common_pb2.TENSOR_DELIVERY_INLINE
    if prefer_shm and pb.common_pb2.TENSOR_DELIVERY_SHM in supported:
        return pb.common_pb2.TENSOR_DELIVERY_SHM
    if pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH in supported:
        return pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH
    if pb.common_pb2.TENSOR_DELIVERY_SHM in supported:
        return pb.common_pb2.TENSOR_DELIVERY_SHM
    raise ValueError(
        f"Cannot deliver tensor ({raw_size} B) under supported deliveries "
        f"{sorted(supported)} with max_inline_bytes={max_inline_bytes}"
    )


class BlobClient:
    """Async client for trtllm.engine.v1.BlobService plus local INLINE/SHM/CUDA_IPC resolvers."""

    def __init__(
        self,
        channel: grpc.aio.Channel | None,
        *,
        session_id: int = 0,
        timeout: float = 30.0,
        chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
        allowed_deliveries: Sequence[int] | None = None,
        max_shm_bytes: int = DEFAULT_MAX_SHM_BYTES,
    ) -> None:
        self._channel = channel
        self._stub: grpc_stubs.BlobServiceStub | None = (
            grpc_stubs.BlobServiceStub(channel) if channel is not None else None
        )
        self.session_id = int(session_id)
        self._timeout = float(timeout)
        self._chunk_bytes = max(1, int(chunk_bytes))
        self._max_shm_bytes = (
            int(max_shm_bytes) if int(max_shm_bytes) > 0 else DEFAULT_MAX_SHM_BYTES
        )
        self._owned_shm: list[ProtoMessage] = []
        self._owned_shm_by_handle: dict[int, list[ProtoMessage]] = {}
        self._allowed_deliveries: frozenset[int] = (
            frozenset(int(d) for d in allowed_deliveries)
            if allowed_deliveries is not None
            else frozenset(
                {
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                }
            )
        )

    def rebind_channel(self, channel: grpc.aio.Channel | None) -> None:
        """Update the underlying gRPC channel and stub in place (preserving shared references)."""
        self._channel = channel
        self._stub = grpc_stubs.BlobServiceStub(channel) if channel is not None else None

    def set_session_id(self, session_id: int) -> None:
        self.session_id = int(session_id)

    def set_max_shm_bytes(self, max_bytes: int | None) -> None:
        """Set byte cap enforced on inbound SHM reads (<=0/None resets to DEFAULT_MAX_SHM_BYTES)."""
        if max_bytes is None or int(max_bytes) <= 0:
            self._max_shm_bytes = DEFAULT_MAX_SHM_BYTES
        else:
            self._max_shm_bytes = int(max_bytes)

    def set_allowed_deliveries(self, deliveries: Sequence[int]) -> None:
        """Restrict accepted inbound tensor/payload delivery mechanisms to the negotiated set."""
        self._allowed_deliveries = frozenset(int(d) for d in deliveries) | {
            pb.common_pb2.TENSOR_DELIVERY_INLINE
        }

    def register_owned_shm(self, loc: ProtoMessage, *, handle: int = 0) -> None:
        h = int(handle)
        if h != 0:
            self._owned_shm_by_handle.setdefault(h, []).append(loc)
        else:
            self._owned_shm.append(loc)

    def transfer_handle_shm(self, old_handle: int, new_handle: int) -> None:
        """Move client-owned SHM segments from *old_handle* to *new_handle* (e.g. continuation leg)."""
        oh = int(old_handle)
        nh = int(new_handle)
        if oh == nh or oh == 0 or nh == 0:
            return
        locs = self._owned_shm_by_handle.pop(oh, None)
        if locs:
            self._owned_shm_by_handle.setdefault(nh, []).extend(locs)

    def _require_stub(self) -> grpc_stubs.BlobServiceStub:
        if self._stub is None:
            raise EngineClientError(
                "BlobClient has no gRPC channel configured for remote Blob RPCs"
            )
        return self._stub

    async def fetch_blob(
        self,
        blob_id: int,
        *,
        offset: int = 0,
        length: int = 0,
        session_id: int | None = None,
        expected_digest: bytes = b"",
        timeout: float | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """Fetch raw bytes from BlobService.FetchBlob, validating chunk continuity and SHA-256."""
        stub = self._require_stub()
        sid = self.session_id if session_id is None else int(session_id)
        req_offset = int(offset)
        req_length = int(length)
        if req_offset < 0 or req_length < 0:
            raise EngineProtocolError(
                f"BlobService.FetchBlob({blob_id}) invalid bounds: "
                f"offset={req_offset}, length={req_length}"
            )
        cap = self._max_shm_bytes if (max_bytes is None or int(max_bytes) <= 0) else int(max_bytes)
        if req_length > 0 and req_length > cap:
            raise EngineProtocolError(
                f"BlobService.FetchBlob({blob_id}) requested length {req_length} "
                f"exceeds max_bytes={cap}"
            )
        effective_max = min(req_length, cap) if req_length > 0 else cap

        req = pb.control_pb2.FetchBlobRequest(
            session_id=sid,
            blob_id=int(blob_id),
            offset=req_offset,
            length=req_length,
        )
        chunks: list[bytes] = []
        total_bytes = 0
        expected_offset = req_offset
        final_digest = b""
        saw_eof = False
        call = stub.FetchBlob(req, timeout=self._timeout if timeout is None else timeout)
        try:
            async for chunk in call:
                if saw_eof:
                    raise EngineProtocolError(
                        f"BlobService.FetchBlob({blob_id}) sent chunk after eof"
                    )
                if chunk.offset != expected_offset:
                    raise EngineProtocolError(
                        f"BlobService.FetchBlob({blob_id}) offset mismatch: "
                        f"got {chunk.offset}, expected {expected_offset}"
                    )
                if chunk.data:
                    chunk_len = len(chunk.data)
                    if total_bytes + chunk_len > effective_max:
                        raise EngineProtocolError(
                            f"BlobService.FetchBlob({blob_id}) streamed bytes "
                            f"{total_bytes + chunk_len} exceeds limit {effective_max}"
                        )
                    chunks.append(chunk.data)
                    total_bytes += chunk_len
                    expected_offset += chunk_len
                if chunk.eof:
                    saw_eof = True
                    if chunk.digest:
                        final_digest = bytes(chunk.digest)
        except BaseException:
            try:
                call.cancel()
            except Exception:
                pass
            raise

        if not saw_eof:
            raise EngineProtocolError(
                f"BlobService.FetchBlob({blob_id}) stream ended before eof=True "
                f"(received {total_bytes} bytes)"
            )
        raw = b"".join(chunks)
        if req_length > 0 and len(raw) != req_length:
            raise EngineProtocolError(
                f"BlobService.FetchBlob({blob_id}) returned {len(raw)} bytes != requested {req_length}"
            )
        digest_to_check = expected_digest or final_digest
        if digest_to_check:
            actual = hashlib.sha256(raw).digest()
            if actual != digest_to_check:
                raise EngineProtocolError(
                    f"BlobService.FetchBlob({blob_id}) SHA-256 digest mismatch"
                )
        return raw

    async def upload_blob(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: int | None = None,
        with_digest: bool = True,
        timeout: float | None = None,
    ) -> ProtoMessage:
        """Stream bytes to BlobService.UploadBlob and return common_pb2.BlobLocation."""
        stub = self._require_stub()
        raw = bytes(data)
        sid = self.session_id if session_id is None else int(session_id)
        digest = hashlib.sha256(raw).digest() if with_digest else b""

        async def _req_iter() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(
                    session_id=sid,
                    total_size=len(raw),
                    digest=digest,
                )
            )
            step = self._chunk_bytes
            for pos in range(0, len(raw), step):
                yield pb.control_pb2.UploadBlobRequest(chunk=raw[pos : pos + step])

        call = stub.UploadBlob(_req_iter(), timeout=self._timeout if timeout is None else timeout)
        try:
            resp = await call
        except BaseException:
            try:
                call.cancel()
            except Exception:
                pass
            raise
        return resp.blob

    async def release_blobs(
        self,
        *,
        blob_ids: Sequence[int] = (),
        handles: Sequence[int] = (),
        session_id: int | None = None,
        timeout: float | None = None,
    ) -> int:
        """Release remote blobs by blob_id and/or request handle; returns released_count."""
        if not blob_ids and not handles:
            return 0
        stub = self._require_stub()
        sid = self.session_id if session_id is None else int(session_id)
        req = pb.control_pb2.ReleaseBlobsRequest(
            session_id=sid,
            blob_ids=[int(b) for b in blob_ids],
            handles=[int(h) for h in handles],
        )
        resp = await stub.ReleaseBlobs(req, timeout=self._timeout if timeout is None else timeout)
        return int(resp.released_count)

    async def make_tensor_ref(
        self,
        tensor: object,
        *,
        supported_deliveries: Sequence[int] = (),
        max_inline_bytes: int = 0,
        prefer_shm: bool = False,
        allow_cuda_ipc: bool = False,
        handle: int = 0,
    ) -> tuple[ProtoMessage, object | None]:
        """Build common_pb2.TensorRef using INLINE, SHM, CUDA_IPC, or UploadBlob.

        Returns (TensorRef, keepalive_or_none).
        """
        if (
            allow_cuda_ipc
            and pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in set(supported_deliveries)
            and bool(getattr(tensor, "is_cuda", False))
        ):
            ipc = wire_codec.make_cuda_ipc_ref(tensor)
            if ipc is not None:
                return ipc

        dt, shape, raw = encode_tensor_raw(tensor)
        delivery = choose_tensor_delivery(
            len(raw),
            supported_deliveries=supported_deliveries,
            max_inline_bytes=max_inline_bytes,
            prefer_shm=prefer_shm,
        )
        if delivery == pb.common_pb2.TENSOR_DELIVERY_INLINE:
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw), None
        if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
            loc = wire_codec.write_shm_bytes(raw)
            self.register_owned_shm(loc, handle=handle)
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, shm=loc), loc
        if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
            loc = await self.upload_blob(raw)
            return pb.common_pb2.TensorRef(dtype=dt, shape=shape, blob=loc), None
        raise ValueError(f"Unsupported tensor delivery mode: {delivery!r}")

    async def read_tensor_ref(
        self,
        ref: ProtoMessage,
        *,
        byte_offset: int = 0,
        byte_length: int = 0,
        shape_override: Sequence[int] | None = None,
        unlink_shm: bool = False,
        prefer_torch: bool = True,
        allow_shm: bool | None = None,
        allow_cuda_ipc: bool | None = None,
        allow_blob: bool | None = None,
        allow_grow: bool = False,
    ) -> object:
        """Resolve a common_pb2.TensorRef (INLINE / SHM / CUDA_IPC / BLOB_FETCH) into a tensor."""
        byte_offset = int(byte_offset)
        byte_length = int(byte_length)
        if byte_offset < 0 or byte_length < 0:
            raise EngineProtocolError(
                f"Invalid TensorRef slice bounds: byte_offset={byte_offset}, byte_length={byte_length}"
            )

        loc_kind = ref.WhichOneof("location")
        shape = list(shape_override) if shape_override is not None else list(ref.shape)

        if loc_kind == "inline_bytes":
            raw = bytes(ref.inline_bytes)
            if byte_offset or byte_length:
                if byte_offset > len(raw):
                    raise EngineProtocolError(
                        f"Inline TensorRef byte_offset {byte_offset} exceeds payload size {len(raw)}"
                    )
                eff_len = byte_length if byte_length > 0 else (len(raw) - byte_offset)
                if byte_offset + eff_len > len(raw):
                    raise EngineProtocolError(
                        f"Inline TensorRef slice [{byte_offset}, {byte_offset + eff_len}) "
                        f"exceeds payload size {len(raw)}"
                    )
                raw = raw[byte_offset : byte_offset + eff_len]
            return decode_tensor_raw(ref.dtype, shape, raw, prefer_torch=prefer_torch)

        if loc_kind == "shm":
            shm_ok = (
                (pb.common_pb2.TENSOR_DELIVERY_SHM in self._allowed_deliveries)
                if allow_shm is None
                else bool(allow_shm)
            )
            if not shm_ok:
                raise EngineProtocolError(
                    "Received TensorRef with shm location but TENSOR_DELIVERY_SHM was not negotiated"
                )
            loc = ref.shm
            if byte_offset or byte_length:
                if allow_grow and byte_length > 0:
                    eff_len = byte_length
                else:
                    if byte_offset > int(loc.size):
                        raise EngineProtocolError(
                            f"SHM byte_offset {byte_offset} exceeds location size {loc.size}"
                        )
                    eff_len = byte_length if byte_length > 0 else (int(loc.size) - byte_offset)
                    if byte_offset + eff_len > int(loc.size):
                        raise EngineProtocolError(
                            f"SHM slice [{byte_offset}, {byte_offset + eff_len}) exceeds location size {loc.size}"
                        )
                slice_loc = pb.common_pb2.ShmLocation(
                    name=loc.name,
                    offset=int(loc.offset) + byte_offset,
                    size=eff_len,
                )
                raw = wire_codec.read_shm_bytes(
                    slice_loc, unlink=unlink_shm, max_bytes=self._max_shm_bytes
                )
            else:
                raw = wire_codec.read_shm_bytes(
                    loc, unlink=unlink_shm, max_bytes=self._max_shm_bytes
                )
            return decode_tensor_raw(ref.dtype, shape, raw, prefer_torch=prefer_torch)

        if loc_kind == "cuda_ipc":
            ipc_ok = (
                (pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in self._allowed_deliveries)
                if allow_cuda_ipc is None
                else bool(allow_cuda_ipc)
            )
            if not ipc_ok:
                raise EngineProtocolError(
                    "Received TensorRef with cuda_ipc location but TENSOR_DELIVERY_CUDA_IPC "
                    "was not negotiated"
                )
            loc = ref.cuda_ipc
            if byte_offset or byte_length:
                if byte_offset > int(loc.size):
                    raise EngineProtocolError(
                        f"CUDA IPC byte_offset {byte_offset} exceeds location size {loc.size}"
                    )
                eff_len = byte_length if byte_length > 0 else (int(loc.size) - byte_offset)
                if byte_offset + eff_len > int(loc.size):
                    raise EngineProtocolError(
                        f"CUDA IPC slice [{byte_offset}, {byte_offset + eff_len}) exceeds location size {loc.size}"
                    )
            return wire_codec.open_cuda_ipc_ref(
                ref,
                byte_offset=byte_offset,
                byte_length=byte_length,
                shape_override=shape_override,
                max_bytes=self._max_shm_bytes,
            )

        if loc_kind == "blob":
            blob_ok = (
                (pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH in self._allowed_deliveries)
                if allow_blob is None
                else bool(allow_blob)
            )
            if not blob_ok:
                raise EngineProtocolError(
                    "Received TensorRef with blob location but TENSOR_DELIVERY_BLOB_FETCH "
                    "was not negotiated"
                )
            loc = ref.blob
            loc_size = int(loc.size)
            if byte_length > 0:
                if not allow_grow and loc_size > 0:
                    if byte_offset > loc_size:
                        raise EngineProtocolError(
                            f"Blob byte_offset {byte_offset} exceeds location size {loc_size}"
                        )
                    if byte_offset + byte_length > loc_size:
                        raise EngineProtocolError(
                            f"Blob slice [{byte_offset}, {byte_offset + byte_length}) "
                            f"exceeds location size {loc_size}"
                        )
                eff_len = byte_length
            elif byte_offset > 0:
                if not allow_grow and loc_size > 0:
                    if byte_offset > loc_size:
                        raise EngineProtocolError(
                            f"Blob byte_offset {byte_offset} exceeds location size {loc_size}"
                        )
                    eff_len = loc_size - byte_offset
                else:
                    eff_len = 0
            else:
                eff_len = 0 if allow_grow else loc_size

            expected_digest = (
                bytes(loc.digest)
                if (
                    not allow_grow
                    and loc.digest
                    and byte_offset == 0
                    and (byte_length == 0 or byte_length == loc_size)
                )
                else b""
            )
            raw = await self.fetch_blob(
                loc.blob_id,
                offset=byte_offset,
                length=eff_len,
                expected_digest=expected_digest,
            )
            return decode_tensor_raw(ref.dtype, shape, raw, prefer_torch=prefer_torch)

        raise EngineProtocolError(f"TensorRef has no location set (oneof={loc_kind!r})")

    async def read_payload_ref(
        self,
        *,
        shm: ProtoMessage | None = None,
        blob: ProtoMessage | None = None,
        unlink_shm: bool = False,
        allow_shm: bool | None = None,
        allow_blob: bool | None = None,
    ) -> bytes:
        """Read raw serialized protobuf payload from PromptLogprobs/TimeBreakdown payload_ref."""
        if shm is not None:
            shm_ok = (
                (pb.common_pb2.TENSOR_DELIVERY_SHM in self._allowed_deliveries)
                if allow_shm is None
                else bool(allow_shm)
            )
            if not shm_ok:
                raise EngineProtocolError(
                    "Received payload_ref with shm location but TENSOR_DELIVERY_SHM was not negotiated"
                )
            return wire_codec.read_shm_bytes(shm, unlink=unlink_shm, max_bytes=self._max_shm_bytes)
        if blob is not None:
            blob_ok = (
                (pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH in self._allowed_deliveries)
                if allow_blob is None
                else bool(allow_blob)
            )
            if not blob_ok:
                raise EngineProtocolError(
                    "Received payload_ref with blob location but TENSOR_DELIVERY_BLOB_FETCH "
                    "was not negotiated"
                )
            return await self.fetch_blob(
                blob.blob_id,
                offset=0,
                length=blob.size,
                expected_digest=bytes(blob.digest) if blob.digest else b"",
            )
        raise EngineProtocolError("Neither shm nor blob payload_ref was provided")

    def cleanup_handle_shm(self, handle: int) -> None:
        """Unlink client-created SHM segments belonging to one completed/aborted request handle."""
        h = int(handle)
        locs = self._owned_shm_by_handle.pop(h, ())
        for loc in locs:
            try:
                wire_codec.unlink_shm(loc)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Failed to unlink SHM segment %r for handle %d: %s",
                    getattr(loc, "name", ""),
                    h,
                    exc,
                )

    def cleanup_shm(self) -> None:
        """Unlink any client-created SHM segments."""
        for handle, locs in list(self._owned_shm_by_handle.items()):
            for loc in locs:
                try:
                    wire_codec.unlink_shm(loc)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Failed to unlink SHM segment %r for handle %d: %s",
                        getattr(loc, "name", ""),
                        handle,
                        exc,
                    )
        self._owned_shm_by_handle.clear()
        while self._owned_shm:
            loc = self._owned_shm.pop()
            try:
                wire_codec.unlink_shm(loc)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Failed to unlink SHM segment %r: %s",
                    getattr(loc, "name", ""),
                    exc,
                )
