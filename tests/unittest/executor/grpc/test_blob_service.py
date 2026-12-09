# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for BlobService, SHM, quotas, streaming tensors, and session cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import os
import struct
import sys
import threading
import time as _time
import tracemalloc
import types
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast
from unittest import mock

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_executor_grpc_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("conftest.py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_local_conftest = _load_local_conftest()
FakeLLM = _local_conftest.FakeLLM
make_raw_tensor_dict = _local_conftest.make_raw_tensor_dict
run_async = _local_conftest.run_async
running_server_channel = _local_conftest.running_server_channel

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec  # noqa: E402

if TYPE_CHECKING:
    from tensorrt_llm.executor.grpc._output_builder import StreamingTensorSegment
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@contextlib.asynccontextmanager
async def _open_active_session(ch: grpc.aio.Channel) -> AsyncIterator[int]:
    """Open a live SessionService.Stream session and yield its assigned ``session_id``."""
    sess_stub = grpc_stubs.SessionServiceStub(ch)
    call = sess_stub.Stream(timeout=30.0)
    await call.write(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                frontend_label="test-blob-service",
                want=pb.session_pb2.SessionPreferences(),
            )
        )
    )
    first = await asyncio.wait_for(call.read(), timeout=5.0)
    assert first.WhichOneof("payload") == "accepted"
    session_id = int(first.accepted.session_id)
    assert session_id > 0
    try:
        yield session_id
    finally:
        await call.done_writing()
        call.cancel()


async def _upload_blob(
    stub: grpc_stubs.BlobServiceStub,
    *,
    session_id: int,
    chunks: Sequence[bytes],
    total_size: int | None = None,
    digest: bytes | None = None,
) -> ProtoMessage:
    """Stream an UploadBlob header followed by ``chunks`` and return the UploadBlobResponse."""
    header_kwargs: dict[str, object] = {
        "session_id": session_id,
        "total_size": sum(len(c) for c in chunks) if total_size is None else total_size,
    }
    if digest is not None:
        header_kwargs["digest"] = digest

    async def _gen() -> AsyncIterator[ProtoMessage]:
        yield pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(**header_kwargs)
        )
        for chunk in chunks:
            yield pb.control_pb2.UploadBlobRequest(chunk=chunk)

    return await stub.UploadBlob(_gen())


async def _fetch_all_chunks(
    stub: grpc_stubs.BlobServiceStub,
    *,
    session_id: int,
    blob_id: int,
    offset: int = 0,
    length: int = 0,
) -> tuple[bytes, list[int], bytes]:
    """Drain a FetchBlob stream and return ``(payload_bytes, chunk_offsets, eof_digest)``."""
    chunks: list[bytes] = []
    offsets: list[int] = []
    eof_digest = b""
    async for ch_msg in stub.FetchBlob(
        pb.control_pb2.FetchBlobRequest(
            session_id=session_id,
            blob_id=blob_id,
            offset=offset,
            length=length,
        )
    ):
        chunks.append(ch_msg.data)
        offsets.append(ch_msg.offset)
        if ch_msg.eof:
            eof_digest = ch_msg.digest
    return b"".join(chunks), offsets, eof_digest


def _append_slice(
    tensor_slice: object,
    *,
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment],
    blob_store: BlobStore,
    handle: int,
    token_begin: int,
    token_end: int,
    session_id: int = 1,
    seq: int = 0,
    kind: int = pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
    name: str | None = None,
    replace_from: int = wire_codec.NO_REPLACE_FROM,
    preferred_deliveries: Sequence[int] | None = None,
) -> ProtoMessage:
    """Call ``append_streaming_tensor_slice`` with standard test defaults."""
    from tensorrt_llm.executor.grpc._output_builder import append_streaming_tensor_slice

    return append_streaming_tensor_slice(
        tensor_slice,
        segments=segments,
        handle=handle,
        seq=seq,
        kind=kind,
        name=name,
        token_begin=token_begin,
        token_end=token_end,
        blob_store=blob_store,
        session_id=session_id,
        replace_from=replace_from,
        preferred_deliveries=preferred_deliveries,
    )


def test_blob_upload_fetch_range_and_release() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "fake-model",
            session_blob_quota_bytes=1024,
            host_blob_quota_bytes=2048,
            blob_chunk_bytes=64,
        ) as (server, ch):
            stub = grpc_stubs.BlobServiceStub(ch)
            async with _open_active_session(ch) as sid:
                payload = bytes(range(256))  # 256 bytes
                expected_digest = hashlib.sha256(payload).digest()

                up_resp = await _upload_blob(
                    stub,
                    session_id=sid,
                    chunks=(payload[:100], payload[100:]),
                    digest=expected_digest,
                )
                assert up_resp.blob.blob_id > 0
                assert up_resp.blob.size == len(payload)
                assert up_resp.blob.digest == expected_digest
                assert server.blob_store.session_used_bytes(sid) == len(payload)

                # Fetch full blob in 64B chunks.
                full_bytes, offsets, last_digest = await _fetch_all_chunks(
                    stub,
                    session_id=sid,
                    blob_id=up_resp.blob.blob_id,
                    offset=0,
                    length=0,
                )
                assert full_bytes == payload
                assert offsets == [0, 64, 128, 192]
                assert last_digest == expected_digest

                # Fetch sub-range [50, 150).
                sub_bytes, _, sub_digest = await _fetch_all_chunks(
                    stub,
                    session_id=sid,
                    blob_id=up_resp.blob.blob_id,
                    offset=50,
                    length=100,
                )
                assert sub_bytes == payload[50:150]
                assert sub_digest == hashlib.sha256(payload[50:150]).digest()

                # Wrong session cannot read this session's blob -> NOT_FOUND.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await _fetch_all_chunks(stub, session_id=sid + 99, blob_id=up_resp.blob.blob_id)
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND

                # Upload exceeding session_blob_quota_bytes (1024) -> RESOURCE_EXHAUSTED.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await _upload_blob(stub, session_id=sid, chunks=(b"x" * 900,))
                assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

                # Digest mismatch -> INVALID_ARGUMENT.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await _upload_blob(stub, session_id=sid, chunks=(b"abcd",), digest=b"\x00" * 32)
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                # ReleaseBlobs by blob_id (idempotent).
                rel1 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=sid,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel1.released_count == 1
                assert server.blob_store.session_used_bytes(sid) == 0

                rel2 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=sid,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel2.released_count == 0

    run_async(_run())


def test_blob_release_by_handle_and_shm_cleanup() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "fake-model", enable_shm=True) as (server, ch):
            # Put a handle-scoped blob + a handle-scoped SHM segment.
            loc = server.blob_store.put_blob(10, b"hello-world", handle=7)
            shm_loc = wire_codec.write_shm_bytes(b"shm-payload-bytes")
            shm_path = wire_codec._shm_path_for_name(shm_loc.name)
            assert shm_path.exists()
            server.blob_store.register_shm(10, shm_loc, handle=7)

            # Verify SHM bytes readable via BlobStore.
            ref_shm = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_U8,
                shape=[len(b"shm-payload-bytes")],
                shm=shm_loc,
            )
            dt, shape, raw = server.blob_store.resolve_tensor_ref_bytes(ref_shm, session_id=10)
            assert dt == pb.common_pb2.DTYPE_U8
            assert shape == [len(b"shm-payload-bytes")]
            assert raw == b"shm-payload-bytes"

            stub = grpc_stubs.BlobServiceStub(ch)
            rel = await stub.ReleaseBlobs(
                pb.control_pb2.ReleaseBlobsRequest(session_id=10, handles=[7])
            )
            assert rel.released_count == 2
            assert not shm_path.exists()
            assert server.blob_store.session_used_bytes(10) == 0

            # Released blob now returns NOT_FOUND.
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await _fetch_all_chunks(stub, session_id=10, blob_id=loc.blob_id)
            assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND

    run_async(_run())


def test_security_shm_traversal_cuda_ipc_gating_blob_isolation_and_bounds(tmp_path: Path) -> None:
    """Verify SHM path safety, CUDA IPC gating, blob isolation, and handoff fail-closed rules."""
    # SHM path traversal / symlink / invalid characters rejected.
    for bad_name in ("", "../etc/passwd", "/../etc/passwd", "a/b", "a\\b", ".", "..", "foo\x00bar"):
        with pytest.raises(ValueError):
            wire_codec._shm_path_for_name(bad_name)
    # Valid flat segment name succeeds.
    ok_loc = wire_codec.write_shm_bytes(b"hello-shm")
    try:
        assert wire_codec.read_shm_bytes(ok_loc, unlink=False) == b"hello-shm"
        # Negative offset / size or out-of-bounds rejected.
        bad_off = types.SimpleNamespace(name=ok_loc.name, offset=-1, size=4)
        with pytest.raises(ValueError):
            wire_codec.read_shm_bytes(cast(ProtoMessage, bad_off))
        bad_oob = pb.common_pb2.ShmLocation(name=ok_loc.name, offset=4, size=100)
        with pytest.raises(ValueError):
            wire_codec.read_shm_bytes(bad_oob)
    finally:
        wire_codec.unlink_shm(ok_loc)

    # CUDA IPC handle length / negative bounds validation (even without GPU).
    bad_ipc = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[2, 2],
        device=0,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(mem_handle=b"short", offset=0, size=16),
    )
    with pytest.raises((ValueError, RuntimeError, ImportError)):
        wire_codec.open_cuda_ipc_ref(bad_ipc)

    # Handoff fail-closed when keys supplied or key_id set with empty mac.
    kv = pb.disagg_pb2.KvHandoff(disagg_request_id=77)
    unsigned_with_key_id = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=kv.SerializeToString(), key_id="k1", mac=b""
    )
    with pytest.raises(ValueError):
        wire_codec.verify_and_unpack_handoff(unsigned_with_key_id)
    unsigned = pb.disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString())
    with pytest.raises(ValueError):
        wire_codec.verify_and_unpack_handoff(unsigned, keys={"k1": b"secret"})

    async def _run() -> None:
        llm = FakeLLM()
        # Server with enable_shm=False, enable_cuda_ipc=False.
        async with running_server_channel(
            llm,
            "m-sec",
            enable_shm=False,
            enable_cuda_ipc=False,
        ) as (server, ch):
            from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError

            # blob_id is randomized (not sequential 1, 2, 3) and session_id=0 cannot bypass.
            loc1 = server.blob_store.put_blob(10, b"secret-10")
            loc2 = server.blob_store.put_blob(20, b"secret-20")
            assert loc1.blob_id != 1 or loc2.blob_id != 2
            with pytest.raises(BlobNotFoundError):
                server.blob_store.get_bytes(loc1.blob_id, session_id=0)
            with pytest.raises(BlobNotFoundError):
                server.blob_store.get_bytes(loc1.blob_id, session_id=20)
            assert server.blob_store.release_blob_ids(0, [loc1.blob_id]) == 0
            assert server.blob_store.get_bytes(loc1.blob_id, session_id=10) == b"secret-10"

            # Negative offset / length rejected.
            with pytest.raises(ValueError):
                server.blob_store.read_range(loc1.blob_id, session_id=10, offset=-1, length=2)
            with pytest.raises(ValueError):
                server.blob_store.read_range(loc1.blob_id, session_id=10, offset=0, length=-5)
            with pytest.raises(ValueError):
                server.blob_store.write_at_blob(10, loc1.blob_id, -1, b"x")

            # resolve_tensor_ref_bytes enforces enable_shm / enable_cuda_ipc.
            shm_loc = wire_codec.write_shm_bytes(b"abcd")
            try:
                ref_shm = pb.common_pb2.TensorRef(
                    dtype=pb.common_pb2.DTYPE_U8, shape=[4], shm=shm_loc
                )
                with pytest.raises(PermissionError):
                    server.blob_store.resolve_tensor_ref_bytes(ref_shm, session_id=10)
            finally:
                wire_codec.unlink_shm(shm_loc)
            with pytest.raises(PermissionError):
                server.blob_store.resolve_tensor_ref_bytes(bad_ipc, session_id=10)

            # gRPC BlobService rejects session_id == 0 with INVALID_ARGUMENT.
            stub = grpc_stubs.BlobServiceStub(ch)
            with pytest.raises(grpc.aio.AioRpcError) as exc_rel:
                await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(session_id=0, blob_ids=[loc1.blob_id])
                )
            assert exc_rel.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            with pytest.raises(grpc.aio.AioRpcError) as exc_fetch:
                await _fetch_all_chunks(stub, session_id=0, blob_id=loc1.blob_id)
            assert exc_fetch.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            with pytest.raises(grpc.aio.AioRpcError) as exc_up:
                await _upload_blob(stub, session_id=0, chunks=(b"abc",))
            assert exc_up.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    run_async(_run())


def test_shm_prefix_enforcement_in_blob_store_and_request_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BlobStore and request validation enforce the trtllm_se_ SHM prefix with sanitized errors."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore
    from tensorrt_llm.executor.grpc.capabilities import _validate_tensor_ref_location

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    # Non-trtllm_se_ prefix is rejected without echoing segment names across BlobStore and
    # capabilities request validation (wire_codec SHM primitives are covered by contract tests).
    store = BlobStore(enable_shm=True)
    for bad_name in ("seg_ok", "/other_prefix_123", "nccl_shm_0", "/TRTLLM_SE_upper"):
        bad_loc = pb.common_pb2.ShmLocation(name=bad_name, offset=0, size=4)
        bad_ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[4],
            shm=bad_loc,
        )
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_store:
            store.resolve_tensor_ref_bytes(bad_ref, session_id=1)
        assert bad_name not in str(exc_store.value)
        assert bad_name.lstrip("/") not in str(exc_store.value)

        req_err = _validate_tensor_ref_location(
            bad_ref,
            field="input.shm",
            allowed_deliveries={pb.common_pb2.TENSOR_DELIVERY_SHM},
            blob_store=store,
            session_id=1,
        )
        assert req_err is not None
        assert req_err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert bad_name not in req_err.message
        assert bad_name.lstrip("/") not in req_err.message

    # Valid trtllm_se_ segment passes both request validation and BlobStore resolution.
    payload = b"0123456789abcdef"  # 16 bytes
    loc = wire_codec.write_shm_bytes(payload)
    try:
        ok_ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(payload)],
            shm=loc,
        )
        assert (
            _validate_tensor_ref_location(
                ok_ref,
                field="input.shm",
                allowed_deliveries={pb.common_pb2.TENSOR_DELIVERY_SHM},
                blob_store=store,
                session_id=1,
            )
            is None
        )
        dt, shape, raw = store.resolve_tensor_ref_bytes(ok_ref, session_id=1)
        assert (dt, shape, raw) == (pb.common_pb2.DTYPE_U8, [len(payload)], payload)
    finally:
        wire_codec.unlink_shm(loc)


def test_blob_upload_inflight_quota_reservation_and_abort_release() -> None:
    """Concurrent UploadBlob streams cannot bypass quota and aborted streams release reservations."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "fake-model",
            session_blob_quota_bytes=100,
            host_blob_quota_bytes=150,
        ) as (server, ch):
            stub = grpc_stubs.BlobServiceStub(ch)
            async with _open_active_session(ch) as sid1, _open_active_session(ch) as sid2:
                # Stream 1 declares 80 bytes and pauses mid-upload while holding its reservation.
                stream1_reserved = asyncio.Event()
                allow_stream1_finish = asyncio.Event()

                async def _stream1() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=sid1, total_size=80)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"a" * 40)
                    # Wait until server observes the in-flight reservation.
                    for _ in range(50):
                        if server.blob_store.session_used_bytes(sid1) == 80:
                            break
                        await asyncio.sleep(0.01)
                    stream1_reserved.set()
                    await allow_stream1_finish.wait()
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"b" * 40)

                async def _run_stream1() -> ProtoMessage:
                    return await stub.UploadBlob(_stream1())

                task1 = asyncio.create_task(_run_stream1())
                await asyncio.wait_for(stream1_reserved.wait(), timeout=5.0)
                assert server.blob_store.session_used_bytes(sid1) == 80

                # Concurrent Stream 2 for same session asking for 40 bytes exceeds 100B session quota.
                with pytest.raises(grpc.aio.AioRpcError) as exc2:
                    await _upload_blob(stub, session_id=sid1, chunks=(b"c" * 40,))
                assert exc2.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert server.blob_store.session_used_bytes(sid1) == 80

                # Concurrent Stream 3 for another session asking for 80 bytes exceeds 150B host quota.
                with pytest.raises(grpc.aio.AioRpcError) as exc3:
                    await _upload_blob(stub, session_id=sid2, chunks=(b"d" * 80,))
                assert exc3.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert server.blob_store.session_used_bytes(sid2) == 0

                # Finish stream 1 cleanly and verify final accounting equals exact 80 bytes.
                allow_stream1_finish.set()
                resp1 = await task1
                assert resp1.blob.size == 80
                assert server.blob_store.session_used_bytes(sid1) == 80
                assert server.blob_store.host_used_bytes == 80

                # Stream 4 with total_size=0 (incremental chunk reservation) aborts on bad digest;
                # its reservation must be fully released.
                with pytest.raises(grpc.aio.AioRpcError) as exc4:
                    await _upload_blob(
                        stub,
                        session_id=sid2,
                        chunks=(b"e" * 50,),
                        total_size=0,
                        digest=b"\xff" * 32,
                    )
                assert exc4.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert server.blob_store.session_used_bytes(sid2) == 0
                assert server.blob_store.host_used_bytes == 80

                # Stream 5 declares 60 bytes then terminates short -> INVALID_ARGUMENT, releases quota.
                with pytest.raises(grpc.aio.AioRpcError) as exc5:
                    await _upload_blob(stub, session_id=sid2, chunks=(b"f" * 10,), total_size=60)
                assert exc5.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert server.blob_store.session_used_bytes(sid2) == 0
                assert server.blob_store.host_used_bytes == 80

                # Put blob directly with bytearray reuses buffer without extra copies.
                ba = bytearray(b"xyz123")
                loc = server.blob_store.put_blob(9, ba, is_input=True)
                assert loc.size == 6
                assert server.blob_store.get_bytes(loc.blob_id, session_id=9) == b"xyz123"

    run_async(_run())


def test_streaming_append_blob_pinned_and_activity_refresh_prevents_ttl_eviction() -> None:
    """Streaming append blobs are pinned while active and refresh activity on append/write_at/read."""
    from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError, BlobStore

    store = BlobStore(blob_ttl_ms=50)
    loc = store.create_append_blob(session_id=1, handle=10, initial_data=b"aaaa")
    bid = int(loc.blob_id)

    # Even after sleeping past blob_ttl_ms with NO activity (e.g., preempted request),
    # a pinned streaming append blob must NOT be evicted.
    _time.sleep(0.08)
    assert store.evict_expired() == 0
    assert store.append_blob(1, bid, b"bbbb") == 8
    assert store.write_at_blob(1, bid, 4, b"cccc") == 8
    chunk, _ = store.read_range(bid, session_id=1, offset=0, length=8)
    assert chunk == b"aaaacccc"

    # Once unpinned, read_range refreshes activity; after idle past TTL it is evicted.
    assert store.unpin_blob(1, bid) is True
    _time.sleep(0.03)
    chunk2, _ = store.read_range(bid, session_id=1, offset=0, length=4)
    assert chunk2 == b"aaaa"
    _time.sleep(0.03)
    # Still within 50ms of the read_range refresh.
    assert store.evict_expired() == 0
    _time.sleep(0.06)
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_bytes(bid, session_id=1)


def test_encode_tensor_ref_and_output_builder_reject_unnegotiated_delivery_and_enforce_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """encode_tensor_ref & _output_builder never fall back to unchecked inline or unnegotiated blob."""
    from tensorrt_llm.executor.grpc._output_builder import (
        build_prompt_logprobs_chunks,
        encode_output_tensor,
    )
    from tensorrt_llm.executor.grpc.blob_store import (
        BlobQuotaExceededError,
        BlobStore,
        TensorDeliveryError,
    )

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=16, host_quota_bytes=16, enable_shm=True)
    big_tensor = {"dtype": pb.common_pb2.DTYPE_U8, "shape": [64], "raw_bytes": b"x" * 64}
    big_raw_tuple = (pb.common_pb2.DTYPE_U8, [64], b"x" * 64)

    # 1) max_inline_bytes=0 means ZERO inline allowed (NOT unlimited) -> must raise TensorDeliveryError.
    with mock.patch.object(wire_codec, "tensor_to_raw_bytes", return_value=big_raw_tuple):
        with pytest.raises(TensorDeliveryError):
            store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=1,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
                max_inline_bytes=0,
            )

        # 2) INLINE-only with payload > max_inline_bytes -> must raise TensorDeliveryError (no silent inline).
        with pytest.raises(TensorDeliveryError):
            store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=1,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
                max_inline_bytes=32,
            )

    # 3) _output_builder.encode_output_tensor dict(raw_bytes) path:
    #    - INLINE-only over max_inline_bytes must NOT fall back to put_blob() when BLOB_FETCH unnegotiated.
    with pytest.raises(TensorDeliveryError):
        encode_output_tensor(
            big_tensor,
            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
            handle=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            max_inline_bytes=0,
        )

    #    - SHM delivery checks quota before creating SHM file (zero leaked files on quota failure).
    before = set(tmp_path.iterdir())
    with pytest.raises(BlobQuotaExceededError):
        encode_output_tensor(
            big_tensor,
            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
            handle=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
            max_inline_bytes=0,
        )
    assert set(tmp_path.iterdir()) == before

    # 4) build_prompt_logprobs_chunks oversized spill checks quota for SHM and rejects unnegotiated BLOB_FETCH.
    # Single entry with 100 top-k candidates is > 800 B (> minimum 512 B chunk budget), triggering spill.
    huge_plp = [{i: {"logprob": -0.1 * i, "rank": i + 1} for i in range(100)}]
    with pytest.raises(BlobQuotaExceededError):
        build_prompt_logprobs_chunks(
            [1],
            huge_plp,
            first_gen_token=2,
            want_top_k=100,
            want_rank=True,
            max_frame_bytes=64,
            blob_store=store,
            session_id=1,
            handle=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
        )
    assert set(tmp_path.iterdir()) == before

    with pytest.raises(TensorDeliveryError):
        build_prompt_logprobs_chunks(
            [1],
            huge_plp,
            first_gen_token=2,
            want_top_k=100,
            want_rank=True,
            max_frame_bytes=64,
            blob_store=store,
            session_id=1,
            handle=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
        )


def test_blob_store_explicitly_closes_cuda_ipc_event_keepalive_on_quota_error_and_drop() -> None:
    """BlobStore closes _CudaIpcEventKeepalive on quota error/drop and charges 2 MiB-rounded IPC size."""
    from tensorrt_llm.executor.grpc.blob_store import BlobQuotaExceededError, BlobStore

    two_mib = 2 * 1024 * 1024
    destroyed: list[object] = []
    ev1 = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-quota", device_index=None)
    ref1 = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_U8,
        shape=[64],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0, mem_handle=b"M" * 64, offset=0, size=64, event_handle=b"E" * 64
        ),
    )

    store_small = BlobStore(
        session_quota_bytes=two_mib - 1, host_quota_bytes=two_mib, enable_cuda_ipc=True
    )
    with mock.patch.object(wire_codec, "make_cuda_ipc_ref", return_value=(ref1, (object(), ev1))):
        with pytest.raises(BlobQuotaExceededError):
            store_small.encode_tensor_ref(
                object(),
                session_id=1,
                handle=1,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
                max_inline_bytes=0,
            )
    # Must be closed deterministically without waiting for GC.
    assert destroyed == ["ev-quota"]

    # Quota >= 2 MiB admits a 16-byte IPC export and accounts for the full 2 MiB rounded allocation.
    store = BlobStore(session_quota_bytes=two_mib, host_quota_bytes=two_mib, enable_cuda_ipc=True)
    ev2 = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-drop", device_index=None)
    ref2 = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_U8,
        shape=[16],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0, mem_handle=b"M" * 64, offset=0, size=16, event_handle=b"E" * 64
        ),
    )
    with mock.patch.object(wire_codec, "make_cuda_ipc_ref", return_value=(ref2, (object(), ev2))):
        got = store.encode_tensor_ref(
            object(),
            session_id=1,
            handle=2,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
            max_inline_bytes=0,
        )
    assert got.WhichOneof("location") == "cuda_ipc"
    assert store.session_used_bytes(1) == two_mib
    assert destroyed == ["ev-quota"]
    assert store.release_handles(1, [2]) == 1
    assert store.session_used_bytes(1) == 0
    assert destroyed == ["ev-quota", "ev-drop"]


def test_encode_tensor_ref_inline_then_cuda_ipc_and_streaming_delivery_negotiation() -> None:
    """[INLINE, CUDA_IPC] uses CUDA_IPC for oversized tensors; streaming slices require BLOB_FETCH."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore, TensorDeliveryError

    two_mib = 2 * 1024 * 1024
    store = BlobStore(session_quota_bytes=two_mib, host_quota_bytes=two_mib, enable_cuda_ipc=True)
    destroyed: list[object] = []
    ev = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-fallback", device_index=None)
    ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_U8,
        shape=[64],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0, mem_handle=b"M" * 64, offset=0, size=64, event_handle=b"E" * 64
        ),
    )
    big_raw = (pb.common_pb2.DTYPE_U8, [64], b"x" * 64)
    with (
        mock.patch.object(wire_codec, "tensor_to_raw_bytes", return_value=big_raw),
        mock.patch.object(wire_codec, "make_cuda_ipc_ref", return_value=(ref, (object(), ev))),
    ):
        got = store.encode_tensor_ref(
            object(),
            session_id=1,
            handle=10,
            preferred_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
            ),
            max_inline_bytes=16,
        )
    assert got.WhichOneof("location") == "cuda_ipc"
    assert store.session_used_bytes(1) == two_mib
    assert store.release_handles(1, [10]) == 1
    assert destroyed == ["ev-fallback"]

    with pytest.raises(TensorDeliveryError):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"abcd"},
            segments={},
            blob_store=store,
            handle=10,
            token_begin=0,
            token_end=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
        )


def test_streaming_tensor_slice_replace_from_truncates_stale_tail_and_preserves_1d_shape() -> None:
    """Short replace_from overwrites truncate trailing bytes/quota; 1D per-step slices keep [1, D] shape."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096)
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}

    # 1) Write 3 tokens of shape [3, 4] (12 bytes total), then overwrite from replace_from=1 with
    #    only 1 token (4 bytes) so the resulting segment has 2 tokens (8 bytes) with no stale tail.
    step1 = {
        "dtype": pb.common_pb2.DTYPE_U8,
        "shape": [3, 4],
        "raw_bytes": b"AAAABBBBCCCC",
    }
    out1 = _append_slice(
        step1,
        segments=segments,
        blob_store=store,
        handle=1,
        token_begin=0,
        token_end=3,
        session_id=7,
    )
    assert out1.HasField("ref")
    blob_id = int(out1.ref.blob.blob_id)
    assert list(out1.ref.shape) == [3, 4]
    assert store.get_bytes(blob_id, session_id=7) == b"AAAABBBBCCCC"
    assert store.session_used_bytes(7) == 12

    step2_shorter = {
        "dtype": pb.common_pb2.DTYPE_U8,
        "shape": [1, 4],
        "raw_bytes": b"DDDD",
    }
    out2 = _append_slice(
        step2_shorter,
        segments=segments,
        blob_store=store,
        handle=1,
        token_begin=1,
        token_end=2,
        session_id=7,
        replace_from=1,
    )
    assert not out2.HasField("ref")
    assert store.get_bytes(blob_id, session_id=7) == b"AAAADDDD"
    assert store.session_used_bytes(7) == 8
    seg = segments[(1, 0, pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "")]
    assert seg.tokens_written == 2

    # 2) 1D per-step feature vector [6] (e.g. a single-token logits vector) must NOT be sliced
    #    along axis 0 or lose its feature dimension D=6.
    one_d_step = {
        "dtype": pb.common_pb2.DTYPE_U8,
        "shape": [6],
        "raw_bytes": b"123456",
    }
    out_1d = _append_slice(
        one_d_step,
        segments=segments,
        blob_store=store,
        handle=2,
        token_begin=0,
        token_end=1,
        session_id=7,
    )
    assert out_1d.HasField("ref")
    assert list(out_1d.ref.shape) == [1, 6]
    assert store.get_bytes(int(out_1d.ref.blob.blob_id), session_id=7) == b"123456"
    seg_1d = segments[(2, 0, pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "")]
    assert seg_1d.trailing_shape == (6,)
    assert seg_1d.bytes_per_token == 6

    # Also verify non-dict array-like 1D object does not slice along feature axis.
    class _Fake1DArray:
        shape = (6,)

        def __getitem__(self, _idx: object) -> object:
            raise AssertionError("1D per-step tensor must not be sliced along axis 0")

    with mock.patch.object(
        wire_codec,
        "tensor_to_raw_bytes",
        return_value=(pb.common_pb2.DTYPE_U8, [6], b"ABCDEF"),
    ):
        out_1d_obj = _append_slice(
            _Fake1DArray(),
            segments=segments,
            blob_store=store,
            handle=3,
            token_begin=0,
            token_end=1,
            session_id=7,
        )
    assert list(out_1d_obj.ref.shape) == [1, 6]
    assert store.get_bytes(int(out_1d_obj.ref.blob.blob_id), session_id=7) == b"ABCDEF"


def _measure_peak_alloc_bytes(fn: Callable[[], object]) -> int:
    """Run ``fn`` and return its incremental peak heap allocation in bytes via tracemalloc."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        before_cur, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn()
        _, peak = tracemalloc.get_traced_memory()
        return max(0, peak - before_cur)
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_blob_store_get_blob_meta_no_copy_ownership_and_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_blob_meta returns (size, digest_hex) without copying bytes or reading SHM."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError, BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=8 * 1024 * 1024, host_quota_bytes=16 * 1024 * 1024)
    big_payload = bytearray(b"A" * (1024 * 1024))  # 1 MiB
    expected_digest = hashlib.sha256(big_payload).digest()
    expected_hex = expected_digest.hex()
    loc = store.put_blob(10, big_payload, compute_digest=True)
    bid = int(loc.blob_id)

    # Accepts both int and numeric str blob_id, validates ownership, and does not copy payload.
    meta_int: list[tuple[int, str]] = []
    with mock.patch.object(
        store,
        "get_bytes",
        side_effect=AssertionError("get_blob_meta must not delegate to get_bytes"),
    ):
        peak_alloc = _measure_peak_alloc_bytes(
            lambda: meta_int.append(store.get_blob_meta(bid, session_id=10))
        )
        assert meta_int == [(len(big_payload), expected_hex)]
        assert peak_alloc < 64 * 1024
        assert store.get_blob_meta(str(bid), session_id=10) == (len(big_payload), expected_hex)
        assert store.get_blob_meta(bid, session_id=None) == (len(big_payload), expected_hex)

    # Precomputed digest avoids re-hashing in put_blob and is returned by get_blob_meta.
    pre_payload = b"pre-hashed-payload"
    pre_digest = hashlib.sha256(pre_payload).digest()
    with mock.patch.object(
        blob_store_mod.hashlib,
        "sha256",
        side_effect=AssertionError("put_blob must not re-hash when digest is supplied"),
    ):
        pre_loc = store.put_blob(10, pre_payload, compute_digest=False, digest=pre_digest)
    assert store.get_blob_meta(int(pre_loc.blob_id), session_id=10) == (
        len(pre_payload),
        pre_digest.hex(),
    )

    # Blob without cached digest returns empty hex string.
    no_digest_loc = store.put_blob(10, b"no-digest", compute_digest=False)
    assert store.get_blob_meta(int(no_digest_loc.blob_id), session_id=10) == (9, "")

    # SHM record metadata lookup must not open or read the SHM file.
    shm_loc = wire_codec.write_shm_bytes(b"shm-meta-bytes-12345")
    shm_bid = store.register_shm(10, shm_loc, handle=5)
    try:
        with (
            mock.patch.object(
                blob_store_mod,
                "_open_shm_readonly_fd",
                side_effect=AssertionError("get_blob_meta must not open SHM"),
            ),
            mock.patch.object(
                wire_codec,
                "read_shm_bytes",
                side_effect=AssertionError("get_blob_meta must not read SHM"),
            ),
        ):
            assert store.get_blob_meta(shm_bid, session_id=10) == (20, "")
    finally:
        store.release_all()

    # Ownership, missing, and malformed blob_id checks raise BlobNotFoundError.
    live_loc = store.put_blob(10, b"owned-by-10")
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(int(live_loc.blob_id), session_id=20)
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(999_999_999, session_id=10)
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta("not-a-blob-id", session_id=10)

    # Expired unpinned blobs are evicted and rejected with BlobNotFoundError.
    ttl_store = BlobStore(blob_ttl_ms=20)
    exp_loc = ttl_store.put_blob(7, b"expires-soon")
    _time.sleep(0.05)
    with pytest.raises(BlobNotFoundError):
        ttl_store.get_blob_meta(int(exp_loc.blob_id), session_id=7)
    assert ttl_store.session_used_bytes(7) == 0


def test_blob_store_read_range_o_range_slicing_cached_digest_and_shm_outside_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read_range slices O(range) without full copy, reuses digest, and reads SHM outside _lock."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=8 * 1024 * 1024, host_quota_bytes=16 * 1024 * 1024)
    # 2 MiB patterned payload so slicing offsets are verified against distinct bytes.
    unit = bytes(range(256))
    payload = bytearray(unit * (8 * 1024))  # 2 MiB
    expected_full_digest = hashlib.sha256(payload).digest()
    loc = store.put_blob(1, payload, compute_digest=True)
    bid = int(loc.blob_id)

    # 1) O(range) sub-range read must not copy the full 2 MiB bytearray.
    sliced_res: list[tuple[bytes, bytes]] = []
    peak_alloc = _measure_peak_alloc_bytes(
        lambda: sliced_res.append(
            store.read_range(bid, session_id=1, offset=1_000_000, length=4096)
        )
    )
    chunk, digest = sliced_res[0]
    expected_slice = bytes(payload[1_000_000:1_004_096])
    assert chunk == expected_slice
    assert digest == hashlib.sha256(expected_slice).digest()
    assert peak_alloc < 128 * 1024

    # 2) Full-range read reuses cached rec.digest without re-hashing.
    with mock.patch.object(
        blob_store_mod.hashlib,
        "sha256",
        side_effect=AssertionError("full-range read_range must reuse cached digest"),
    ):
        full_chunk, full_digest = store.read_range(bid, session_id=1, offset=0, length=0)
        assert len(full_chunk) == len(payload)
        assert full_digest == expected_full_digest
        full_chunk2, full_digest2 = store.read_range(
            bid, session_id=1, offset=0, length=len(payload)
        )
        assert full_chunk2 == full_chunk
        assert full_digest2 == expected_full_digest

    # 3) Boundary reads: EOF returns empty bytes; length clamped at EOF; offset > total fails.
    eof_chunk, eof_digest = store.read_range(bid, session_id=1, offset=len(payload), length=0)
    assert eof_chunk == b""
    assert eof_digest == hashlib.sha256(b"").digest()
    tail_chunk, _ = store.read_range(bid, session_id=1, offset=len(payload) - 10, length=100)
    assert tail_chunk == bytes(payload[-10:])
    with pytest.raises(ValueError, match="exceeds blob size"):
        store.read_range(bid, session_id=1, offset=len(payload) + 1, length=1)

    # 4) SHM sub-slice and get_bytes read through pinned fd outside BlobStore._lock,
    #    surviving concurrent unlink while the read is in flight.
    shm_raw = bytes(range(128))
    raw_loc = wire_codec.write_shm_bytes(shm_raw)
    shm_path = wire_codec._shm_path_for_name(raw_loc.name)
    window_loc = pb.common_pb2.ShmLocation(name=raw_loc.name, offset=16, size=64)
    shm_bid = store.register_shm(1, window_loc, handle=11)

    lock_free_checks: list[bool] = []
    unlink_on_next_read = False
    real_read_shm_fd_slice = blob_store_mod._read_shm_fd_slice

    def _spy_read_shm_fd_slice(
        fd: int,
        file_size: int,
        *,
        offset: int,
        size: int,
        max_bytes: int | None = None,
    ) -> bytes:
        nonlocal unlink_on_next_read
        acquired_other_thread = False

        def _probe_lock() -> None:
            nonlocal acquired_other_thread
            if store._lock.acquire(blocking=False):
                acquired_other_thread = True
                store._lock.release()

        probe = threading.Thread(target=_probe_lock)
        probe.start()
        probe.join(timeout=2.0)
        lock_free_checks.append(acquired_other_thread)
        if unlink_on_next_read:
            unlink_on_next_read = False
            assert store.release_blob_ids(1, [shm_bid]) == 1
            assert not shm_path.exists()
        return real_read_shm_fd_slice(
            fd,
            file_size,
            offset=offset,
            size=size,
            max_bytes=max_bytes,
        )

    try:
        with (
            mock.patch.object(
                wire_codec,
                "read_shm_bytes",
                side_effect=AssertionError("SHM read must use pinned fd slice, not full read"),
            ),
            mock.patch.object(
                blob_store_mod,
                "_read_shm_fd_slice",
                side_effect=_spy_read_shm_fd_slice,
            ),
        ):
            # Sub-slice inside window [16, 80) -> [26, 46).
            sub_chunk, sub_digest = store.read_range(shm_bid, session_id=1, offset=10, length=20)
            assert sub_chunk == shm_raw[26:46]
            assert sub_digest == hashlib.sha256(shm_raw[26:46]).digest()
            assert lock_free_checks[-1] is True

            # Zero-length EOF slice closes fd cleanly.
            zero_chunk, zero_digest = store.read_range(shm_bid, session_id=1, offset=64, length=0)
            assert zero_chunk == b""
            assert zero_digest == hashlib.sha256(b"").digest()
            assert lock_free_checks[-1] is True

            # Out-of-bounds SHM offset rejected.
            with pytest.raises(ValueError, match="exceeds blob size"):
                store.read_range(shm_bid, session_id=1, offset=65, length=1)

            # get_bytes also reads outside _lock.
            full_shm = store.get_bytes(shm_bid, session_id=1)
            assert full_shm == shm_raw[16:80]
            assert lock_free_checks[-1] is True

            # Concurrent release/unlink while fd is pinned must not break in-flight read.
            unlink_on_next_read = True
            race_chunk, race_digest = store.read_range(shm_bid, session_id=1, offset=4, length=12)
            assert race_chunk == shm_raw[20:32]
            assert race_digest == hashlib.sha256(shm_raw[20:32]).digest()
            assert lock_free_checks[-1] is True
            assert not shm_path.exists()
    finally:
        store.release_all()
        if shm_path.exists():
            wire_codec.unlink_shm(raw_loc)


def test_blob_service_offloads_large_and_shm_fetch_and_single_hashes_large_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UploadBlob/FetchBlob offload >64 KiB and SHM work via to_thread without double-hashing."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "fake-model",
            session_blob_quota_bytes=512 * 1024,
            host_blob_quota_bytes=1024 * 1024,
            blob_chunk_bytes=32 * 1024,
            enable_shm=True,
        ) as (server, ch):
            payload = bytes((i * 17 + 3) & 0xFF for i in range(70 * 1024))  # 70 KiB > 64 KiB
            expected_digest = hashlib.sha256(payload).digest()
            shm_payload = bytes((i * 7 + 1) & 0xFF for i in range(64))
            expected_shm_sub_digest = hashlib.sha256(shm_payload[12:36]).digest()

            real_to_thread = asyncio.to_thread
            real_sha256 = hashlib.sha256
            to_thread_funcs: list[object] = []
            sha256_calls = 0

            async def _spy_to_thread(
                func: Callable[..., object], /, *args: object, **kwargs: object
            ) -> object:
                # Filter out NativeEngineTransport's background send_server_stream offload which
                # also uses asyncio.to_thread via the same stdlib asyncio module reference.
                if getattr(func, "__name__", None) != "send_server_stream" and (
                    type(func).__module__ != "nanobind"
                ):
                    to_thread_funcs.append(func)
                return await real_to_thread(func, *args, **kwargs)

            def _spy_sha256(data: bytes | bytearray | memoryview = b"") -> object:
                nonlocal sha256_calls
                sha256_calls += 1
                return real_sha256(data)

            stub = grpc_stubs.BlobServiceStub(ch)

            async with _open_active_session(ch) as sid:
                with (
                    mock.patch.object(
                        blob_store_mod.asyncio, "to_thread", side_effect=_spy_to_thread
                    ),
                    mock.patch.object(blob_store_mod.hashlib, "sha256", side_effect=_spy_sha256),
                ):
                    # 1) Large (>64 KiB) UploadBlob offloads SHA-256 and hashes only once.
                    up_resp = await _upload_blob(
                        stub,
                        session_id=sid,
                        chunks=(payload[: 35 * 1024], payload[35 * 1024 :]),
                        digest=expected_digest,
                    )
                    assert up_resp.blob.size == len(payload)
                    assert up_resp.blob.digest == expected_digest
                    assert len(to_thread_funcs) == 1
                    assert sha256_calls == 1

                    # 2) Small (<=64 KiB) in-memory FetchBlob sub-range stays inline (no to_thread).
                    to_thread_funcs.clear()
                    sha256_calls = 0
                    small_bytes, _, small_digest = await _fetch_all_chunks(
                        stub,
                        session_id=sid,
                        blob_id=up_resp.blob.blob_id,
                        offset=100,
                        length=32,
                    )
                    assert small_bytes == payload[100:132]
                    assert small_digest == real_sha256(payload[100:132]).digest()
                    assert to_thread_funcs == []
                    assert sha256_calls == 1

                    # 3) Large (>64 KiB) full FetchBlob offloads chunk reads via to_thread & reuses digest.
                    to_thread_funcs.clear()
                    sha256_calls = 0
                    big_bytes, _, big_digest = await _fetch_all_chunks(
                        stub,
                        session_id=sid,
                        blob_id=up_resp.blob.blob_id,
                        offset=0,
                        length=0,
                    )
                    assert big_bytes == payload
                    assert big_digest == expected_digest
                    assert len(to_thread_funcs) >= 1
                    assert getattr(to_thread_funcs[0], "__name__", "") in (
                        "open_fetch_reader",
                        "_open_with_cancel_cleanup",
                    )
                    assert sha256_calls == 0

                    # 4) Small SHM FetchBlob sub-slice still offloads via to_thread.
                    shm_loc = wire_codec.write_shm_bytes(shm_payload)
                    shm_bid = server.blob_store.register_shm(sid, shm_loc, handle=9)
                    to_thread_funcs.clear()
                    shm_bytes, shm_offsets, shm_digest = await _fetch_all_chunks(
                        stub,
                        session_id=sid,
                        blob_id=shm_bid,
                        offset=12,
                        length=24,
                    )
                    assert shm_bytes == shm_payload[12:36]
                    assert shm_offsets == [12]
                    assert shm_digest == expected_shm_sub_digest
                    assert len(to_thread_funcs) >= 1
                    assert getattr(to_thread_funcs[0], "__name__", "") in (
                        "open_fetch_reader",
                        "_open_with_cancel_cleanup",
                    )

                    # 5) SHM UID mismatch in FetchBlob maps PermissionError -> PERMISSION_DENIED.
                    real_fstat = os.fstat
                    foreign_uid = os.getuid() + 54321
                    shm_stat = os.stat(wire_codec._shm_path_for_name(shm_loc.name))

                    def _fake_fstat(fd: int) -> object:
                        st = real_fstat(fd)
                        if st.st_ino == shm_stat.st_ino and st.st_dev == shm_stat.st_dev:
                            return types.SimpleNamespace(
                                st_mode=st.st_mode, st_uid=foreign_uid, st_size=st.st_size
                            )
                        return st

                    with mock.patch.object(wire_codec.os, "fstat", side_effect=_fake_fstat):
                        with pytest.raises(grpc.aio.AioRpcError) as exc_perm:
                            await _fetch_all_chunks(
                                stub,
                                session_id=sid,
                                blob_id=shm_bid,
                                offset=0,
                                length=16,
                            )
                    assert exc_perm.value.code() == grpc.StatusCode.PERMISSION_DENIED
                    perm_details = exc_perm.value.details() or ""
                    assert perm_details == "shared memory segment is not owned by current user"
                    assert str(foreign_uid) not in perm_details
                    assert str(os.getuid()) not in perm_details
                    assert shm_loc.name not in perm_details
                    assert shm_loc.name.lstrip("/") not in perm_details
                    assert "/dev/shm" not in perm_details

    run_async(_run())


def test_blob_store_append_write_at_truncate_evict_expired_and_reject_external_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """append_blob/write_at_blob/truncate_blob evict expired blobs and reject external storage."""
    from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError, BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    # 1) append_blob evicts expired unpinned blobs in the same session before charging quota.
    store1 = BlobStore(session_quota_bytes=16, host_quota_bytes=16, blob_ttl_ms=20)
    expired_loc = store1.put_blob(1, b"0123456789")  # 10 B unpinned
    stream_loc = store1.create_append_blob(1, handle=1, initial_data=b"abcd")  # 4 B pinned
    assert store1.session_used_bytes(1) == 14
    _time.sleep(0.05)
    # Without _evict_expired_locked(), 14 + 6 = 20 > 16 would raise BlobQuotaExceededError.
    assert store1.append_blob(1, int(stream_loc.blob_id), b"efghij") == 10
    assert store1.session_used_bytes(1) == 10
    assert store1.host_used_bytes == 10
    assert store1.get_bytes(int(stream_loc.blob_id), session_id=1) == b"abcdefghij"
    with pytest.raises(BlobNotFoundError):
        store1.get_bytes(int(expired_loc.blob_id), session_id=1)

    # 2) write_at_blob evicts expired unpinned blobs across sessions before charging host quota.
    store2 = BlobStore(session_quota_bytes=16, host_quota_bytes=16, blob_ttl_ms=20)
    other_expired = store2.put_blob(2, b"x" * 10)  # 10 B unpinned in session 2
    s1_stream = store2.create_append_blob(1, handle=2, initial_data=b"abcd")  # 4 B pinned
    assert store2.host_used_bytes == 14
    _time.sleep(0.05)
    assert store2.write_at_blob(1, int(s1_stream.blob_id), 4, b"123456") == 10
    assert store2.session_used_bytes(2) == 0
    assert store2.session_used_bytes(1) == 10
    assert store2.host_used_bytes == 10
    assert store2.get_bytes(int(s1_stream.blob_id), session_id=1) == b"abcd123456"
    with pytest.raises(BlobNotFoundError):
        store2.get_bytes(int(other_expired.blob_id), session_id=2)

    # 3) append_blob / write_at_blob / truncate_blob evict an expired target instead of mutating.
    store3 = BlobStore(session_quota_bytes=64, host_quota_bytes=64, blob_ttl_ms=20)
    b1 = int(store3.put_blob(3, b"aaaa").blob_id)
    b2 = int(store3.put_blob(3, b"bbbb").blob_id)
    b3 = int(store3.put_blob(3, b"cccc").blob_id)
    _time.sleep(0.05)
    with pytest.raises(BlobNotFoundError):
        store3.append_blob(3, b1, b"x")
    with pytest.raises(BlobNotFoundError):
        store3.write_at_blob(3, b2, 0, b"x")
    with pytest.raises(BlobNotFoundError):
        store3.truncate_blob(3, b3, 1)
    assert store3.host_used_bytes == 0

    # 4) append_blob / write_at_blob / truncate_blob reject SHM and CUDA_IPC records.
    store4 = BlobStore(
        session_quota_bytes=1024,
        host_quota_bytes=1024,
        enable_shm=True,
        enable_cuda_ipc=True,
    )
    shm_loc = wire_codec.write_shm_bytes(b"external-shm-bytes")
    shm_path = wire_codec._shm_path_for_name(shm_loc.name)
    shm_bid = store4.register_shm(5, shm_loc, handle=1)
    destroyed: list[object] = []
    ev = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-ext", device_index=None)
    ipc_bid = store4.register_cuda_ipc(5, (object(), ev), size_bytes=32, handle=2)
    expected_used = len(b"external-shm-bytes") + 32
    try:
        for ext_bid in (shm_bid, ipc_bid):
            with pytest.raises(ValueError, match="external storage"):
                store4.append_blob(5, ext_bid, b"z")
            with pytest.raises(ValueError, match="external storage"):
                store4.write_at_blob(5, ext_bid, 0, b"z")
            with pytest.raises(ValueError, match="external storage"):
                store4.truncate_blob(5, ext_bid, 0)
        assert store4.session_used_bytes(5) == expected_used
    finally:
        assert store4.release_all() == 2
        assert not shm_path.exists()
        assert destroyed == ["ev-ext"]


def test_append_streaming_tensor_slice_validation_and_non_contiguous_offsets() -> None:
    """append_streaming_tensor_slice validates shapes/ranges/metadata and preserves byte offsets."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096)
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}
    kind = pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS

    # 1) Invalid token_range rejected.
    valid_step = {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"AAAA"}
    for bad_begin, bad_end in ((-1, 1), (2, 2), (3, 2)):
        with pytest.raises(ValueError, match="Invalid streaming tensor token_range"):
            _append_slice(
                valid_step,
                segments=segments,
                blob_store=store,
                handle=1,
                token_begin=bad_begin,
                token_end=bad_end,
            )

    # 2) Axis-0 shape and divisibility validation on dict(raw_bytes) inputs.
    # Lagging cumulative tensor: axis-0 has 2 rows but token_range is [2, 3) (n_tok=1, token_end=3).
    with pytest.raises(ValueError, match="axis-0 length 2 does not match token_range"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [2, 4], "raw_bytes": b"12345678"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=2,
            token_end=3,
        )
    # Undersized step tensor: axis-0 has 1 row for n_tok=2.
    with pytest.raises(ValueError, match="axis-0 length 1 does not match token_range"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"1234"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=0,
            token_end=2,
        )
    # 1D feature vector with n_tok > 1 and 0D scalar tensor rejected.
    with pytest.raises(ValueError, match="incompatible with token_range"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [4], "raw_bytes": b"1234"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=0,
            token_end=2,
        )
    with pytest.raises(ValueError, match="incompatible with token_range"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [], "raw_bytes": b"x"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=0,
            token_end=1,
        )
    # Cumulative raw byte length not divisible by axis-0 length.
    with pytest.raises(ValueError, match="not divisible by axis-0 length"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [3, 4], "raw_bytes": b"12345"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=0,
            token_end=1,
        )
    # Step raw byte length not divisible by n_tok.
    with pytest.raises(ValueError, match="not divisible by n_tok"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [2, 4], "raw_bytes": b"12345"},
            segments=segments,
            blob_store=store,
            handle=1,
            token_begin=0,
            token_end=2,
        )

    # Valid cumulative dict slice starting at token_begin=1 zero-pads leading token 0.
    out_cum = _append_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [3, 4], "raw_bytes": b"AAAABBBBCCCC"},
        segments=segments,
        blob_store=store,
        handle=2,
        token_begin=1,
        token_end=3,
    )
    assert out_cum.HasField("ref")
    assert list(out_cum.ref.shape) == [3, 4]
    assert store.get_bytes(int(out_cum.ref.blob.blob_id), session_id=1) == (
        b"\x00\x00\x00\x00BBBBCCCC"
    )

    # 3) Array-like path: lagging .shape fails before tensor_to_raw_bytes; valid cumulative slices.
    class _Fake2DArray:
        def __init__(self, rows: bytes, width: int) -> None:
            self._rows = rows
            self._width = width
            self.shape = (len(rows) // width, width)
            self.sliced_key: slice | None = None

        def __getitem__(self, idx: slice) -> _Fake2DArray:
            self.sliced_key = idx
            start = (idx.start or 0) * self._width
            stop = (idx.stop or self.shape[0]) * self._width
            return _Fake2DArray(self._rows[start:stop], self._width)

    lagging_arr = _Fake2DArray(b"12345678", 4)
    with mock.patch.object(
        wire_codec,
        "tensor_to_raw_bytes",
        side_effect=AssertionError("lagging array should fail before tensor_to_raw_bytes"),
    ):
        with pytest.raises(ValueError, match="axis-0 length 2 does not match token_range"):
            _append_slice(
                lagging_arr,
                segments=segments,
                blob_store=store,
                handle=3,
                token_begin=2,
                token_end=3,
            )

    cum_arr = _Fake2DArray(b"000011112222", 4)

    def _fake_2d_to_raw(obj: _Fake2DArray) -> tuple[int, list[int], bytes]:
        return pb.common_pb2.DTYPE_U8, list(obj.shape), obj._rows

    with mock.patch.object(wire_codec, "tensor_to_raw_bytes", side_effect=_fake_2d_to_raw):
        out_arr = _append_slice(
            cum_arr,
            segments=segments,
            blob_store=store,
            handle=3,
            token_begin=1,
            token_end=3,
        )
    assert cum_arr.sliced_key == slice(1, 3)
    assert store.get_bytes(int(out_arr.ref.blob.blob_id), session_id=1) == (
        b"\x00\x00\x00\x0011112222"
    )

    # Opaque object (no .shape attribute): post-conversion shape mismatch still raises ValueError.
    with mock.patch.object(
        wire_codec,
        "tensor_to_raw_bytes",
        return_value=(pb.common_pb2.DTYPE_U8, [2, 4], b"12345678"),
    ):
        with pytest.raises(ValueError, match="axis-0 length 2 does not match token_range"):
            _append_slice(
                object(),
                segments=segments,
                blob_store=store,
                handle=4,
                token_begin=2,
                token_end=3,
            )
    with mock.patch.object(
        wire_codec,
        "tensor_to_raw_bytes",
        return_value=(pb.common_pb2.DTYPE_U8, [], b"x"),
    ):
        with pytest.raises(ValueError, match="incompatible with token_range"):
            _append_slice(
                object(),
                segments=segments,
                blob_store=store,
                handle=4,
                token_begin=0,
                token_end=1,
            )

    # 4) Existing segment consistency checks (dtype, trailing_shape, byte length, replace_from).
    out_init = _append_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"AAAA"},
        segments=segments,
        blob_store=store,
        handle=10,
        name="hidden",
        token_begin=0,
        token_end=1,
    )
    bid = int(out_init.ref.blob.blob_id)
    seg = segments[(10, 0, kind, "hidden")]

    with pytest.raises(ValueError, match="dtype mismatch"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_I32, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            blob_store=store,
            handle=10,
            name="hidden",
            token_begin=1,
            token_end=2,
        )
    with pytest.raises(ValueError, match="trailing shape mismatch"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 8], "raw_bytes": b"BBBBBBBB"},
            segments=segments,
            blob_store=store,
            handle=10,
            name="hidden",
            token_begin=1,
            token_end=2,
        )
    with pytest.raises(ValueError, match="byte length mismatch"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BB"},
            segments=segments,
            blob_store=store,
            handle=10,
            name="hidden",
            token_begin=1,
            token_end=2,
        )
    with pytest.raises(ValueError, match="Invalid replace_from"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            blob_store=store,
            handle=10,
            name="hidden",
            token_begin=0,
            token_end=1,
            replace_from=-1,
        )
    with pytest.raises(ValueError, match="replace_from=0 does not match token_begin=1"):
        _append_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            blob_store=store,
            handle=10,
            name="hidden",
            token_begin=1,
            token_end=2,
            replace_from=0,
        )
    # Rejected writes must leave the existing blob and token counter untouched.
    assert store.get_bytes(bid, session_id=1) == b"AAAA"
    assert seg.tokens_written == 1

    # 5) Non-contiguous non-beam writes route via write_at_blob(truncate=False) & keep offsets.
    out_gap = _append_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"CCCC"},
        segments=segments,
        blob_store=store,
        handle=10,
        name="hidden",
        token_begin=2,
        token_end=3,
    )
    assert not out_gap.HasField("ref")
    assert out_gap.token_range.begin == 2
    assert out_gap.token_range.end == 3
    assert store.get_bytes(bid, session_id=1) == b"AAAA\x00\x00\x00\x00CCCC"
    assert seg.tokens_written == 3

    # Backfilling token [1, 2) without replace_from preserves token 2 ("CCCC") (no truncate).
    _append_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
        segments=segments,
        blob_store=store,
        handle=10,
        name="hidden",
        token_begin=1,
        token_end=2,
    )
    assert store.get_bytes(bid, session_id=1) == b"AAAABBBBCCCC"
    assert seg.tokens_written == 3

    # Contiguous append at [3, 4) continues cleanly.
    _append_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"DDDD"},
        segments=segments,
        blob_store=store,
        handle=10,
        name="hidden",
        token_begin=3,
        token_end=4,
    )
    assert store.get_bytes(bid, session_id=1) == b"AAAABBBBCCCCDDDD"
    assert seg.tokens_written == 4

    # 6) Multi-byte float32 (DTYPE_F32) slices with explicit BLOB_FETCH delivery: verify
    #    invalid token_range, lagging cumulative rejection, non-contiguous token_begin *
    #    bytes_per_token byte placement, and trailing shape mismatch.
    f32_deliveries = (pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,)
    with pytest.raises(ValueError, match="Invalid streaming tensor token_range"):
        _append_slice(
            make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 2], [1.0, 2.0]),
            segments=segments,
            blob_store=store,
            handle=20,
            token_begin=1,
            token_end=1,
            session_id=11,
            preferred_deliveries=f32_deliveries,
        )
    with pytest.raises(ValueError, match="axis-0 length 1 does not match token_range"):
        _append_slice(
            make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 2], [1.0, 2.0]),
            segments=segments,
            blob_store=store,
            handle=20,
            token_begin=0,
            token_end=2,
            session_id=11,
            preferred_deliveries=f32_deliveries,
        )
    out_f32 = _append_slice(
        make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 2], [1.0, 2.0]),
        segments=segments,
        blob_store=store,
        handle=20,
        token_begin=0,
        token_end=1,
        session_id=11,
        preferred_deliveries=f32_deliveries,
    )
    _append_slice(
        make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 2], [5.0, 6.0]),
        segments=segments,
        blob_store=store,
        handle=20,
        token_begin=2,
        token_end=3,
        session_id=11,
        preferred_deliveries=f32_deliveries,
    )
    raw_f32_seg = store.get_bytes(int(out_f32.ref.blob.blob_id), session_id=11)
    assert list(struct.unpack("<6f", raw_f32_seg)) == [1.0, 2.0, 0.0, 0.0, 5.0, 6.0]
    with pytest.raises(ValueError, match="trailing shape mismatch"):
        _append_slice(
            make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 3], [7.0, 8.0, 9.0]),
            segments=segments,
            blob_store=store,
            handle=20,
            token_begin=3,
            token_end=4,
            session_id=11,
            preferred_deliveries=f32_deliveries,
        )


def test_blob_store_sanitized_shm_errors_and_cuda_ipc_read_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SHM open/fstat/read failures return sanitized errors; CUDA IPC rejects host byte reads."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "fake-model",
            session_blob_quota_bytes=64 * 1024,
            host_blob_quota_bytes=128 * 1024,
            enable_shm=True,
            enable_cuda_ipc=True,
        ) as (server, ch):
            # 1) Externally unlinked SHM file raises sanitized ValueError on get_bytes/read_range
            #    and INVALID_ARGUMENT on FetchBlob without leaking paths or segment names.
            unlinked_loc = wire_codec.write_shm_bytes(b"0123456789abcdef")
            unlinked_path = wire_codec._shm_path_for_name(unlinked_loc.name)
            unlinked_bid = server.blob_store.register_shm(11, unlinked_loc, handle=1)
            unlinked_path.unlink()
            assert not unlinked_path.exists()

            for fn in (
                lambda: server.blob_store.get_bytes(unlinked_bid, session_id=11),
                lambda: server.blob_store.read_range(
                    unlinked_bid, session_id=11, offset=0, length=8
                ),
            ):
                with pytest.raises(ValueError) as exc_unlinked:
                    fn()
                msg = str(exc_unlinked.value)
                assert msg == "shared memory segment is unavailable"
                assert unlinked_loc.name not in msg
                assert unlinked_loc.name.lstrip("/") not in msg
                assert str(unlinked_path) not in msg
                assert "/dev/shm" not in msg

            # 2) Non-regular file, UID mismatch, OOB slice, and max_bytes errors are sanitized.
            shm_payload = b"abcdefghijklmnop"  # 16 bytes
            shm_loc = wire_codec.write_shm_bytes(shm_payload)
            shm_path = wire_codec._shm_path_for_name(shm_loc.name)
            shm_stat = os.stat(shm_path)
            shm_bid = server.blob_store.register_shm(11, shm_loc, handle=2)

            real_fstat = os.fstat
            foreign_uid = os.getuid() + 43210

            def _fake_non_reg_fstat(fd: int) -> object:
                st = real_fstat(fd)
                if st.st_ino == shm_stat.st_ino and st.st_dev == shm_stat.st_dev:
                    return types.SimpleNamespace(
                        st_mode=0o040755, st_uid=st.st_uid, st_size=st.st_size
                    )
                return st

            with mock.patch.object(wire_codec.os, "fstat", side_effect=_fake_non_reg_fstat):
                with pytest.raises(ValueError) as exc_nonreg:
                    server.blob_store.get_bytes(shm_bid, session_id=11)
            assert str(exc_nonreg.value) == "shared memory target is not a regular file"
            assert shm_loc.name.lstrip("/") not in str(exc_nonreg.value)

            def _fake_uid_fstat(fd: int) -> object:
                st = real_fstat(fd)
                if st.st_ino == shm_stat.st_ino and st.st_dev == shm_stat.st_dev:
                    return types.SimpleNamespace(
                        st_mode=st.st_mode, st_uid=foreign_uid, st_size=st.st_size
                    )
                return st

            with mock.patch.object(wire_codec.os, "fstat", side_effect=_fake_uid_fstat):
                with pytest.raises(PermissionError) as exc_uid:
                    server.blob_store.get_bytes(shm_bid, session_id=11)
            uid_msg = str(exc_uid.value)
            assert uid_msg == "shared memory segment is not owned by current user"
            assert str(foreign_uid) not in uid_msg
            assert str(os.getuid()) not in uid_msg
            assert shm_loc.name.lstrip("/") not in uid_msg

            # Truncated / oversized SHM location exceeds actual file size (16) without leaking 16.
            oversized_loc = pb.common_pb2.ShmLocation(name=shm_loc.name, offset=0, size=64)
            oversized_bid = server.blob_store.register_shm(11, oversized_loc, handle=3)
            with pytest.raises(ValueError) as exc_oob:
                server.blob_store.read_range(oversized_bid, session_id=11, offset=0, length=64)
            oob_msg = str(exc_oob.value)
            assert oob_msg == "shared memory slice exceeds segment bounds"
            assert "16" not in oob_msg
            assert "64" not in oob_msg
            assert shm_loc.name.lstrip("/") not in oob_msg

            # max_bytes cap in _read_shm_fd_slice does not leak cap value or segment name.
            small_store = BlobStore(session_quota_bytes=8, host_quota_bytes=64, enable_shm=True)
            fd, file_size = blob_store_mod._open_shm_readonly_fd(shm_loc)
            with pytest.raises(ValueError) as exc_max:
                blob_store_mod._read_shm_fd_slice(
                    fd,
                    file_size,
                    offset=0,
                    size=16,
                    max_bytes=small_store._max_shm_bytes(),
                )
            max_msg = str(exc_max.value)
            assert max_msg == "shared memory slice exceeds max_bytes limit"
            assert "8" not in max_msg
            assert "16" not in max_msg
            assert shm_loc.name.lstrip("/") not in max_msg

            # 3) CUDA_IPC record rejects get_bytes, read_range, and FetchBlob (never empty bytes).
            destroyed: list[object] = []
            ev = wire_codec._CudaIpcEventKeepalive(
                destroyed.append, "ev-cuda-ipc-read", device_index=None
            )
            ipc_bid = server.blob_store.register_cuda_ipc(
                11, (object(), ev), size_bytes=128, handle=4
            )
            assert (
                server.blob_store._should_offload_fetch(ipc_bid, session_id=11, offset=0, length=0)
                is False
            )
            with pytest.raises(ValueError, match="CUDA IPC"):
                server.blob_store.get_bytes(ipc_bid, session_id=11)
            with pytest.raises(ValueError, match="CUDA IPC"):
                server.blob_store.read_range(ipc_bid, session_id=11, offset=0, length=0)

            stub = grpc_stubs.BlobServiceStub(ch)

            with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_unlinked:
                await _fetch_all_chunks(
                    stub,
                    session_id=11,
                    blob_id=unlinked_bid,
                    offset=0,
                    length=8,
                )
            assert exc_fetch_unlinked.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            unlinked_details = exc_fetch_unlinked.value.details() or ""
            assert unlinked_details == "shared memory segment is unavailable"
            assert unlinked_loc.name not in unlinked_details
            assert unlinked_loc.name.lstrip("/") not in unlinked_details
            assert str(unlinked_path) not in unlinked_details
            assert "/dev/shm" not in unlinked_details

            with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_oob:
                await _fetch_all_chunks(
                    stub,
                    session_id=11,
                    blob_id=oversized_bid,
                    offset=0,
                    length=64,
                )
            assert exc_fetch_oob.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            oob_details = exc_fetch_oob.value.details() or ""
            assert oob_details == "shared memory slice exceeds segment bounds"
            assert "16" not in oob_details
            assert shm_loc.name.lstrip("/") not in oob_details

            with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_ipc:
                await _fetch_all_chunks(
                    stub,
                    session_id=11,
                    blob_id=ipc_bid,
                    offset=0,
                    length=0,
                )
            assert exc_fetch_ipc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "CUDA IPC" in (exc_fetch_ipc.value.details() or "")

            assert server.blob_store.release_handles(11, [4]) == 1
            assert destroyed == ["ev-cuda-ipc-read"]

    run_async(_run())


class _AbortCalled(RuntimeError):
    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(f"{code}: {details}")
        self.code = code
        self.details = details


class _FakeServicerContext:
    """Minimal grpc.aio.ServicerContext stub for direct BlobServiceServicer unit tests."""

    def __init__(self, *, cancelled: bool = False) -> None:
        self.aborted_code: grpc.StatusCode | None = None
        self.aborted_details: str = ""
        self._cancelled: bool = cancelled
        self._done_callbacks: list[Callable[[object], None]] = []

    def cancelled(self) -> bool:
        return self._cancelled

    def mark_cancelled(self) -> None:
        self._cancelled = True

    def add_done_callback(self, cb: Callable[[object], None]) -> None:
        self._done_callbacks.append(cb)

    def fire_done_callbacks(self) -> None:
        cbs = list(self._done_callbacks)
        self._done_callbacks.clear()
        for cb in cbs:
            cb(self)

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        self.aborted_code = code
        self.aborted_details = details
        raise _AbortCalled(code, details)


def test_upload_blob_fails_and_leaves_no_record_or_quota_after_session_release() -> None:
    """UploadBlob gated after reservation cannot commit after release_session() sweeps the session."""
    from tensorrt_llm.executor.grpc.blob_store import BlobServiceServicer, BlobStore

    async def _run() -> None:
        store = BlobStore(session_quota_bytes=1024, host_quota_bytes=2048)
        servicer = BlobServiceServicer(store)
        session_id = 77
        declared_size = 256
        payload = bytes((i * 13) & 0xFF for i in range(declared_size))

        reserved_evt = asyncio.Event()
        resume_evt = asyncio.Event()

        async def _gated_upload() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(
                    session_id=session_id,
                    total_size=declared_size,
                )
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=payload[:128])
            reserved_evt.set()
            await resume_evt.wait()
            yield pb.control_pb2.UploadBlobRequest(chunk=payload[128:])

        ctx = _FakeServicerContext()
        upload_task = asyncio.create_task(servicer.UploadBlob(_gated_upload(), ctx))
        await asyncio.wait_for(reserved_evt.wait(), timeout=5.0)
        # Wait until the server has observed the header reservation.
        for _ in range(50):
            if store.session_used_bytes(session_id) == declared_size:
                break
            await asyncio.sleep(0.005)
        assert store.session_used_bytes(session_id) == declared_size

        # Close and sweep the session while UploadBlob is paused mid-stream.
        store.release_session(session_id)
        assert not store.is_session_open(session_id)

        # Resume the upload so it reaches put_blob commit: must fail with FAILED_PRECONDITION
        # and leave zero blob records and zero quota charges.
        resume_evt.set()
        with pytest.raises(_AbortCalled) as exc_info:
            await asyncio.wait_for(upload_task, timeout=5.0)
        assert exc_info.value.code == grpc.StatusCode.FAILED_PRECONDITION
        assert store.session_used_bytes(session_id) == 0
        assert store.host_used_bytes == 0
        assert store.release_session(session_id) == 0

        # Also verify total_size=0 (incremental reservation) upload fails after release_session().
        store2 = BlobStore(session_quota_bytes=1024, host_quota_bytes=2048)
        servicer2 = BlobServiceServicer(store2)
        reserved_evt2 = asyncio.Event()
        resume_evt2 = asyncio.Event()

        async def _gated_zero_total_upload() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=88, total_size=0)
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=b"x" * 64)
            reserved_evt2.set()
            await resume_evt2.wait()
            yield pb.control_pb2.UploadBlobRequest(chunk=b"y" * 64)

        ctx2 = _FakeServicerContext()
        task2 = asyncio.create_task(servicer2.UploadBlob(_gated_zero_total_upload(), ctx2))
        await asyncio.wait_for(reserved_evt2.wait(), timeout=5.0)
        for _ in range(50):
            if store2.session_used_bytes(88) == 64:
                break
            await asyncio.sleep(0.005)
        assert store2.session_used_bytes(88) == 64

        store2.release_session(88)
        resume_evt2.set()
        with pytest.raises(_AbortCalled) as exc_info2:
            await asyncio.wait_for(task2, timeout=5.0)
        assert exc_info2.value.code == grpc.StatusCode.FAILED_PRECONDITION
        assert store2.session_used_bytes(88) == 0
        assert store2.host_used_bytes == 0
        assert store2.release_session(88) == 0

    run_async(_run())


def test_upload_blob_rejects_inactive_session_and_times_out_stalled_stream() -> None:
    """UploadBlob rejects inactive sessions before reserving quota and reclaims timed-out uploads."""
    from tensorrt_llm.executor.grpc.blob_store import BlobServiceServicer, BlobStore

    async def _run() -> None:
        active_sessions: set[int] = {10}
        store = BlobStore(session_quota_bytes=1024, host_quota_bytes=2048)
        servicer = BlobServiceServicer(
            store,
            is_session_active=lambda sid: sid in active_sessions,
            upload_idle_timeout_s=0.1,
        )

        # 1) Inactive / unknown session_id is rejected before any quota is reserved.
        async def _inactive_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=999, total_size=512)
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=b"a" * 512)

        ctx_inactive = _FakeServicerContext()
        with pytest.raises(_AbortCalled) as exc_inactive:
            await servicer.UploadBlob(_inactive_stream(), ctx_inactive)
        assert exc_inactive.value.code == grpc.StatusCode.FAILED_PRECONDITION
        assert store.session_used_bytes(999) == 0
        assert store.host_used_bytes == 0

        # 2) Session becoming inactive before commit fails without committing or leaking quota.
        mid_evt = asyncio.Event()
        go_evt = asyncio.Event()

        async def _closing_session_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=10, total_size=128)
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=b"b" * 64)
            mid_evt.set()
            await go_evt.wait()
            yield pb.control_pb2.UploadBlobRequest(chunk=b"c" * 64)

        ctx_closing = _FakeServicerContext()
        closing_task = asyncio.create_task(
            servicer.UploadBlob(_closing_session_stream(), ctx_closing)
        )
        await asyncio.wait_for(mid_evt.wait(), timeout=5.0)
        for _ in range(50):
            if store.session_used_bytes(10) == 128:
                break
            await asyncio.sleep(0.005)
        assert store.session_used_bytes(10) == 128

        active_sessions.discard(10)
        go_evt.set()
        with pytest.raises(_AbortCalled) as exc_closing:
            await asyncio.wait_for(closing_task, timeout=5.0)
        assert exc_closing.value.code == grpc.StatusCode.FAILED_PRECONDITION
        assert store.session_used_bytes(10) == 0
        assert store.host_used_bytes == 0

        # 3) Stalled active upload stream hits upload_idle_timeout_s -> DEADLINE_EXCEEDED
        #    and releases its reserved quota cleanly.
        active_sessions.add(10)
        stall_gate = asyncio.Event()

        async def _stalled_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=10, total_size=512)
            )
            await stall_gate.wait()
            yield pb.control_pb2.UploadBlobRequest(chunk=b"z" * 512)

        ctx_stall = _FakeServicerContext()
        with pytest.raises(_AbortCalled) as exc_stall:
            await asyncio.wait_for(
                servicer.UploadBlob(_stalled_stream(), ctx_stall),
                timeout=5.0,
            )
        assert exc_stall.value.code == grpc.StatusCode.DEADLINE_EXCEEDED
        assert store.session_used_bytes(10) == 0
        assert store.host_used_bytes == 0

    run_async(_run())


def test_fetch_blob_streams_bounded_chunks_without_retaining_full_copy_and_survives_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pausing a large FetchBlob after its first chunk does not retain a full-size copy."""
    from tensorrt_llm.executor.grpc.blob_store import (
        BlobNotFoundError,
        BlobQuotaExceededError,
        BlobServiceServicer,
        BlobStore,
    )

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        chunk_bytes = 64 * 1024  # 64 KiB chunks
        payload_size = 2 * 1024 * 1024  # 2 MiB blob
        store = BlobStore(
            session_quota_bytes=8 * 1024 * 1024,
            host_quota_bytes=16 * 1024 * 1024,
            chunk_bytes=chunk_bytes,
            enable_shm=True,
        )
        servicer = BlobServiceServicer(store)
        pattern = bytes((i * 31 + 7) & 0xFF for i in range(4096))
        payload = bytearray(pattern * (payload_size // len(pattern)))
        expected_sub_start = 10_000
        expected_sub_len = payload_size - 20_000
        expected_sub_digest = hashlib.sha256(
            memoryview(payload)[expected_sub_start : expected_sub_start + expected_sub_len]
        ).digest()
        loc = store.put_blob(55, payload, compute_digest=True)
        bid = int(loc.blob_id)

        # Pause a large sub-range FetchBlob after receiving only its first 64 KiB chunk and
        # verify incremental retained heap memory stays bounded well below the ~2 MiB range.
        ctx = _FakeServicerContext()
        req = pb.control_pb2.FetchBlobRequest(
            session_id=55,
            blob_id=bid,
            offset=expected_sub_start,
            length=expected_sub_len,
        )
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            before_cur, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            stream = servicer.FetchBlob(req, ctx)
            first_chunk = await stream.__anext__()
            after_first_cur, after_first_peak = tracemalloc.get_traced_memory()
            retained_after_first = max(0, after_first_cur - before_cur)
            peak_after_first = max(0, after_first_peak - before_cur)

            assert first_chunk.offset == expected_sub_start
            assert len(first_chunk.data) == chunk_bytes
            assert first_chunk.eof is False
            assert first_chunk.digest == b""
            # Must NOT have copied the full ~2 MiB range into a second buffer.
            assert retained_after_first < 512 * 1024
            assert peak_after_first < 512 * 1024

            # Release the blob while the fetch stream is paused mid-way: record is removed from
            # lookup immediately, pinned backing buffer lets remaining chunks complete cleanly,
            # and quota stays charged until the active reader finishes and closes.
            assert store.release_blob_ids(55, [bid]) == 1
            assert store.session_used_bytes(55) == payload_size
            assert store.host_used_bytes == payload_size
            with pytest.raises(BlobNotFoundError):
                store.get_blob_meta(bid, session_id=55)
            # A new allocation cannot spend the fetch-retained bytes until the reader closes.
            with pytest.raises(BlobQuotaExceededError):
                store.put_blob(55, bytearray(7 * 1024 * 1024), compute_digest=False)

            collected = bytearray(first_chunk.data)
            prev_end = first_chunk.offset + len(first_chunk.data)
            eof_digest = b""
            async for ch_msg in stream:
                assert ch_msg.offset == prev_end
                prev_end += len(ch_msg.data)
                collected.extend(ch_msg.data)
                if ch_msg.eof:
                    eof_digest = ch_msg.digest
            assert len(collected) == expected_sub_len
            assert bytes(collected) == bytes(
                memoryview(payload)[expected_sub_start : expected_sub_start + expected_sub_len]
            )
            assert eof_digest == expected_sub_digest
            assert store.session_used_bytes(55) == 0
            assert store.host_used_bytes == 0
        finally:
            if not was_tracing:
                tracemalloc.stop()

        # Also verify SHM FetchBlob streams bounded chunks, survives unlink mid-stream, and
        # keeps the unlinked SHM segment's quota charged until the reader closes.
        shm_payload = bytes(pattern * 8)  # 32 KiB
        shm_loc = wire_codec.write_shm_bytes(shm_payload)
        shm_path = wire_codec._shm_path_for_name(shm_loc.name)
        shm_bid = store.register_shm(55, shm_loc, handle=3)
        store.chunk_bytes = 8 * 1024  # 4 chunks of 8 KiB
        shm_req = pb.control_pb2.FetchBlobRequest(
            session_id=55,
            blob_id=shm_bid,
            offset=4096,
            length=20_000,
        )
        shm_stream = servicer.FetchBlob(shm_req, _FakeServicerContext())
        shm_first = await shm_stream.__anext__()
        assert shm_first.offset == 4096
        assert len(shm_first.data) == 8 * 1024
        assert shm_first.eof is False

        # Unlink the SHM segment while the fetch stream is paused after the first chunk.
        assert store.release_blob_ids(55, [shm_bid]) == 1
        assert not shm_path.exists()
        assert store.session_used_bytes(55) == len(shm_payload)
        assert store.host_used_bytes == len(shm_payload)
        with pytest.raises(BlobNotFoundError):
            store.get_blob_meta(shm_bid, session_id=55)

        shm_out = bytearray(shm_first.data)
        shm_digest = b""
        async for ch_msg in shm_stream:
            shm_out.extend(ch_msg.data)
            if ch_msg.eof:
                shm_digest = ch_msg.digest
        expected_shm = shm_payload[4096 : 4096 + 20_000]
        assert bytes(shm_out) == expected_shm
        assert shm_digest == hashlib.sha256(expected_shm).digest()
        assert store.session_used_bytes(55) == 0
        assert store.host_used_bytes == 0

    run_async(_run())


def test_encode_tensor_ref_honors_caller_delivery_preference_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """encode_raw_tensor_ref and encode_tensor_ref honor negotiated preference order even for small payloads."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096, enable_shm=True)
    small_payload = b"abcd"  # 4 B <= 64 B inline threshold
    large_payload = b"z" * 128  # 128 B > 64 B inline threshold
    shm_first = (
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    )
    inline_first = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    )
    blob_first = (
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
    )

    try:
        # 1) encode_raw_tensor_ref: [SHM, INLINE, BLOB_FETCH] selects SHM even when nbytes <= threshold.
        raw_shm_ref = store.encode_raw_tensor_ref(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(small_payload)],
            raw=small_payload,
            session_id=1,
            handle=1,
            inline_threshold_bytes=64,
            allowed_deliveries=shm_first,
        )
        assert raw_shm_ref.WhichOneof("location") == "shm"
        assert store.resolve_tensor_ref_bytes(raw_shm_ref, session_id=1) == (
            pb.common_pb2.DTYPE_U8,
            [len(small_payload)],
            small_payload,
        )

        # [BLOB_FETCH, INLINE] selects BLOB_FETCH even when nbytes <= threshold.
        raw_blob_ref = store.encode_raw_tensor_ref(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(small_payload)],
            raw=small_payload,
            session_id=1,
            handle=2,
            inline_threshold_bytes=64,
            allowed_deliveries=blob_first,
        )
        assert raw_blob_ref.WhichOneof("location") == "blob"
        assert store.resolve_tensor_ref_bytes(raw_blob_ref, session_id=1) == (
            pb.common_pb2.DTYPE_U8,
            [len(small_payload)],
            small_payload,
        )

        # [INLINE, SHM, BLOB_FETCH] selects INLINE for small payloads and falls back to SHM when oversized.
        raw_inline_ref = store.encode_raw_tensor_ref(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(small_payload)],
            raw=small_payload,
            session_id=1,
            handle=3,
            inline_threshold_bytes=64,
            allowed_deliveries=inline_first,
        )
        assert raw_inline_ref.WhichOneof("location") == "inline_bytes"
        assert raw_inline_ref.inline_bytes == small_payload

        raw_fallback_shm_ref = store.encode_raw_tensor_ref(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(large_payload)],
            raw=large_payload,
            session_id=1,
            handle=4,
            inline_threshold_bytes=64,
            allowed_deliveries=inline_first,
        )
        assert raw_fallback_shm_ref.WhichOneof("location") == "shm"
        assert store.resolve_tensor_ref_bytes(raw_fallback_shm_ref, session_id=1) == (
            pb.common_pb2.DTYPE_U8,
            [len(large_payload)],
            large_payload,
        )

        # 2) encode_tensor_ref: [SHM, INLINE, BLOB_FETCH] selects SHM even for small payloads.
        small_raw_tuple = (pb.common_pb2.DTYPE_U8, [len(small_payload)], small_payload)
        large_raw_tuple = (pb.common_pb2.DTYPE_U8, [len(large_payload)], large_payload)
        with mock.patch.object(wire_codec, "tensor_to_raw_bytes", return_value=small_raw_tuple):
            t_shm_ref = store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=5,
                preferred_deliveries=shm_first,
                max_inline_bytes=64,
            )
            assert t_shm_ref.WhichOneof("location") == "shm"
            assert store.resolve_tensor_ref_bytes(t_shm_ref, session_id=1) == (
                pb.common_pb2.DTYPE_U8,
                [len(small_payload)],
                small_payload,
            )

            # [INLINE, SHM, BLOB_FETCH] selects INLINE for small payloads.
            t_inline_ref = store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=6,
                preferred_deliveries=inline_first,
                max_inline_bytes=64,
            )
            assert t_inline_ref.WhichOneof("location") == "inline_bytes"
            assert t_inline_ref.inline_bytes == small_payload

        # [INLINE, SHM, BLOB_FETCH] falls back to SHM for payloads exceeding max_inline_bytes.
        with mock.patch.object(wire_codec, "tensor_to_raw_bytes", return_value=large_raw_tuple):
            t_fallback_shm_ref = store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=7,
                preferred_deliveries=inline_first,
                max_inline_bytes=64,
            )
            assert t_fallback_shm_ref.WhichOneof("location") == "shm"
            assert store.resolve_tensor_ref_bytes(t_fallback_shm_ref, session_id=1) == (
                pb.common_pb2.DTYPE_U8,
                [len(large_payload)],
                large_payload,
            )
    finally:
        store.release_all()


def test_fetch_blob_closes_late_reader_if_cancelled_during_open() -> None:
    """Cancelling FetchBlob while open_fetch_reader runs in a worker thread closes the eventual reader."""
    from tensorrt_llm.executor.grpc.blob_store import BlobServiceServicer, BlobStore

    async def _run() -> None:
        store = BlobStore(enable_shm=False, enable_cuda_ipc=False)
        servicer = BlobServiceServicer(store)
        ctx = _FakeServicerContext()
        open_entered = threading.Event()
        open_release = threading.Event()
        closed_readers: list[object] = []

        class _TrackedReader:
            total_len = 4
            base_offset = 0
            remaining = 4
            offload_chunks = False

            def close(self) -> None:
                closed_readers.append(self)

        def _gated_open(*_args: object, **_kwargs: object) -> _TrackedReader:
            open_entered.set()
            open_release.wait(timeout=5.0)
            return _TrackedReader()

        with (
            mock.patch.object(store, "_should_offload_fetch", return_value=True),
            mock.patch.object(store, "open_fetch_reader", side_effect=_gated_open),
        ):
            req = pb.control_pb2.FetchBlobRequest(session_id=1, blob_id=1, offset=0, length=4)
            agen = servicer.FetchBlob(req, ctx)
            task = asyncio.create_task(agen.__anext__())
            while not open_entered.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            open_release.set()
            for _ in range(100):
                if closed_readers:
                    break
                await asyncio.sleep(0.01)
            assert len(closed_readers) == 1

    run_async(_run())


def test_blob_store_put_shm_bytes_uses_output_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engine-created SHM output segments use the trtllm_se_out_ prefix and stay readable/unlinkable."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    assert wire_codec.SHM_OUTPUT_PREFIX == "trtllm_se_out_"
    assert wire_codec._SHM_OUTPUT_PREFIX == "trtllm_se_out_"

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096, enable_shm=True)
    try:
        loc = store.put_shm_bytes(1, b"engine-output-bytes", handle=9)
        clean_name = loc.name.lstrip("/")
        assert clean_name.startswith("trtllm_se_out_")
        assert clean_name.startswith(wire_codec._SHM_DEFAULT_PREFIX)
        assert wire_codec.read_shm_bytes(loc, unlink=False) == b"engine-output-bytes"

        # encode_raw_tensor_ref and encode_tensor_ref route SHM outputs through put_shm_bytes.
        raw_ref = store.encode_raw_tensor_ref(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[4],
            raw=b"abcd",
            session_id=1,
            handle=10,
            inline_threshold_bytes=0,
            allowed_deliveries=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
        )
        assert raw_ref.WhichOneof("location") == "shm"
        assert raw_ref.shm.name.lstrip("/").startswith("trtllm_se_out_")

        with mock.patch.object(
            wire_codec,
            "tensor_to_raw_bytes",
            return_value=(pb.common_pb2.DTYPE_U8, [4], b"efgh"),
        ):
            t_ref = store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=11,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
                max_inline_bytes=0,
            )
        assert t_ref.WhichOneof("location") == "shm"
        assert t_ref.shm.name.lstrip("/").startswith("trtllm_se_out_")
    finally:
        assert store.release_all() == 3
        assert list(tmp_path.iterdir()) == []


def test_upload_blob_cancelled_context_does_not_commit_and_post_commit_cancel_rolls_back() -> None:
    """UploadBlob aborts without committing on pre-commit cancel and rolls back on post-commit cancel."""
    from tensorrt_llm.executor.grpc.blob_store import (
        BlobNotFoundError,
        BlobServiceServicer,
        BlobStore,
    )

    async def _run() -> None:
        # 1) Stream ends after partial chunk with context already cancelled (no total_size / digest):
        #    must abort CANCELLED without committing a truncated record or retaining quota.
        store = BlobStore(session_quota_bytes=1024, host_quota_bytes=2048)
        servicer = BlobServiceServicer(store)
        ctx = _FakeServicerContext()

        async def _cancelled_partial_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=12, total_size=0)
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=b"partial-data")
            ctx.mark_cancelled()

        with pytest.raises(_AbortCalled) as exc_info:
            await servicer.UploadBlob(_cancelled_partial_stream(), ctx)
        assert exc_info.value.code == grpc.StatusCode.CANCELLED
        assert store.session_used_bytes(12) == 0
        assert store.host_used_bytes == 0
        assert store.release_session(12) == 0

        # 2) Post-commit cancellation via done callback rolls back the undelivered blob.
        store2 = BlobStore(session_quota_bytes=1024, host_quota_bytes=2048)
        servicer2 = BlobServiceServicer(store2)
        ctx2 = _FakeServicerContext()

        async def _complete_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=13, total_size=0)
            )
            yield pb.control_pb2.UploadBlobRequest(chunk=b"undelivered-reply-data")

        resp = await servicer2.UploadBlob(_complete_stream(), ctx2)
        bid = int(resp.blob.blob_id)
        assert store2.session_used_bytes(13) == len(b"undelivered-reply-data")
        assert store2.get_bytes(bid, session_id=13) == b"undelivered-reply-data"

        ctx2.mark_cancelled()
        ctx2.fire_done_callbacks()
        assert store2.session_used_bytes(13) == 0
        assert store2.host_used_bytes == 0
        with pytest.raises(BlobNotFoundError):
            store2.get_bytes(bid, session_id=13)

        # 3) Normal non-cancelled completion done callback preserves the committed blob.
        ctx3 = _FakeServicerContext()
        resp3 = await servicer2.UploadBlob(_complete_stream(), ctx3)
        bid3 = int(resp3.blob.blob_id)
        ctx3.fire_done_callbacks()
        assert store2.get_bytes(bid3, session_id=13) == b"undelivered-reply-data"

    run_async(_run())


def test_blob_store_activity_refresh_and_refcounted_pin_with_fake_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_blob_meta/get_bytes refresh TTL activity and refcounted pin_blob/unpin_blob prevent eviction."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError, BlobStore

    now = [1000.0]
    fake_time = types.SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(blob_store_mod, "time", fake_time)

    store = BlobStore(blob_ttl_ms=100)  # 0.1 s TTL
    bid_meta = int(store.put_blob(1, b"meta-reused", is_input=True).blob_id)
    bid_bytes = int(store.put_blob(1, b"bytes-reused", is_input=True).blob_id)
    bid_idle = int(store.put_blob(1, b"goes-idle", is_input=True).blob_id)

    # Advance 60ms: touch bid_meta via get_blob_meta and bid_bytes via get_bytes.
    now[0] += 0.060
    assert store.get_blob_meta(bid_meta, session_id=1)[0] == len(b"meta-reused")
    assert store.get_bytes(bid_bytes, session_id=1) == b"bytes-reused"

    # Advance another 60ms (120ms since creation, 60ms since refresh):
    # only bid_idle should expire; both refreshed blobs must remain live.
    now[0] += 0.060
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(bid_idle, session_id=1)
    assert store.get_blob_meta(bid_meta, session_id=1)[0] == len(b"meta-reused")
    assert store.get_bytes(bid_bytes, session_id=1) == b"bytes-reused"

    # Refcounted pin_blob / unpin_blob protects a reused input blob across long requests.
    assert store.pin_blob(bid_bytes, session_id=999) is False  # wrong session
    assert store.pin_blob(bid_bytes, session_id=1) is True
    assert store.pin_blob(bid_bytes, session_id=1) is True

    # Advance far past TTL: bid_meta expires, pinned bid_bytes survives.
    now[0] += 0.500
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(bid_meta, session_id=1)
    assert store.get_bytes(bid_bytes, session_id=1) == b"bytes-reused"

    # First unpin leaves pin_count=1 -> still protected from TTL eviction.
    assert store.unpin_blob(bid_bytes) is True
    now[0] += 0.500
    assert store.evict_expired() == 0
    assert store.get_bytes(bid_bytes, session_id=1) == b"bytes-reused"

    # Second unpin drops pin_count to 0 and resets TTL from unpin time.
    assert store.unpin_blob(bid_bytes) is True
    now[0] += 0.050
    assert store.evict_expired() == 0
    now[0] += 0.060  # 110ms since unpin > 100ms TTL
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_bytes(bid_bytes, session_id=1)
    # Unpinning a missing/evicted blob is idempotent.
    assert store.unpin_blob(bid_bytes) is False


def test_blob_store_cuda_ipc_output_records_pinned_against_ttl_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exported CUDA IPC records stay pinned against TTL eviction until explicit release."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    now = [2000.0]
    fake_time = types.SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(blob_store_mod, "time", fake_time)

    destroyed: list[object] = []
    ev1 = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-ipc-ttl-1", device_index=None)
    ev2 = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-ipc-ttl-2", device_index=None)

    store = BlobStore(
        session_quota_bytes=1024,
        host_quota_bytes=1024,
        blob_ttl_ms=50,
        enable_cuda_ipc=True,
    )
    ipc_bid1 = store.register_cuda_ipc(1, (object(), ev1), size_bytes=64, handle=10)
    ipc_bid2 = store.register_cuda_ipc(2, (object(), ev2), size_bytes=32, handle=20)
    regular_bid = int(store.put_blob(1, b"regular").blob_id)

    # Advance well past TTL: regular blob expires, but both CUDA IPC records stay pinned.
    now[0] += 10.0
    assert store.evict_expired() == 1
    assert destroyed == []
    assert store.get_blob_meta(ipc_bid1, session_id=1) == (64, "")
    assert store.get_blob_meta(ipc_bid2, session_id=2) == (32, "")
    assert regular_bid not in store._records

    # Explicit ReleaseBlobs frees ipc_bid1 and closes its event keepalive.
    assert store.release_blob_ids(1, [ipc_bid1]) == 1
    assert destroyed == ["ev-ipc-ttl-1"]
    assert store.session_used_bytes(1) == 0

    # Session cleanup frees ipc_bid2 and closes its event keepalive.
    assert store.release_session(2) == 1
    assert destroyed == ["ev-ipc-ttl-1", "ev-ipc-ttl-2"]
    assert store.session_used_bytes(2) == 0
    assert store.host_used_bytes == 0


def test_blob_store_lru_eviction_order_and_zero_byte_record_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_unpinned_lru evicts oldest-activity records first and max_records blocks zero-byte floods."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import (
        BlobNotFoundError,
        BlobQuotaExceededError,
        BlobServiceServicer,
        BlobStore,
    )

    now = [3000.0]
    fake_time = types.SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(blob_store_mod, "time", fake_time)

    store = BlobStore(blob_ttl_ms=100, max_records=4)
    b1 = int(store.put_blob(1, b"one").blob_id)
    now[0] += 0.020
    b2 = int(store.put_blob(1, b"two").blob_id)
    now[0] += 0.020
    b3 = int(store.put_blob(1, b"three").blob_id)
    assert list(store._unpinned_lru.keys()) == [b1, b2, b3]

    # Touch b1 at t=+0.050 so LRU order becomes [b2, b3, b1].
    now[0] += 0.010
    assert store.get_bytes(b1, session_id=1) == b"one"
    assert list(store._unpinned_lru.keys()) == [b2, b3, b1]

    # At t=+0.125: cutoff = 3000.025 -> b2 (created at +0.020) expires, b3 (+0.040) & b1 (+0.050) live.
    now[0] = 3000.125
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(b2, session_id=1)
    assert list(store._unpinned_lru.keys()) == [b3, b1]

    # At t=+0.145: cutoff = 3000.045 -> b3 expires, b1 still live.
    now[0] = 3000.145
    assert store.evict_expired() == 1
    with pytest.raises(BlobNotFoundError):
        store.get_blob_meta(b3, session_id=1)
    assert list(store._unpinned_lru.keys()) == [b1]

    # Zero-byte flood cannot grow _records past max_records.
    cap_store = BlobStore(session_quota_bytes=1024, host_quota_bytes=1024, max_records=3)
    for _ in range(3):
        loc = cap_store.put_blob(1, b"")
        assert loc.size == 0
    assert cap_store.host_used_bytes == 0
    with pytest.raises(BlobQuotaExceededError, match="record count limit"):
        cap_store.put_blob(1, b"")

    # UploadBlob with zero-byte payload also rejects with RESOURCE_EXHAUSTED when cap is full.
    async def _run_zero_upload() -> None:
        servicer = BlobServiceServicer(cap_store)
        ctx = _FakeServicerContext()

        async def _zero_stream() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=1, total_size=0)
            )

        with pytest.raises(_AbortCalled) as exc_info:
            await servicer.UploadBlob(_zero_stream(), ctx)
        assert exc_info.value.code == grpc.StatusCode.RESOURCE_EXHAUSTED

    run_async(_run_zero_upload())


def test_put_shm_bytes_reserves_quota_before_write_and_releases_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """put_shm_bytes reserves quota before writing to SHM so concurrent callers cannot over-allocate."""
    from tensorrt_llm.executor.grpc.blob_store import BlobQuotaExceededError, BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=100, host_quota_bytes=100, enable_shm=True)
    write_entered = threading.Event()
    release_write = threading.Event()
    real_write = wire_codec.write_shm_bytes

    def _gated_write(
        raw: bytes | bytearray | memoryview,
        *,
        prefix: str = wire_codec._SHM_DEFAULT_PREFIX,
    ) -> ProtoMessage:
        write_entered.set()
        assert release_write.wait(timeout=5.0)
        return real_write(raw, prefix=prefix)

    results: list[ProtoMessage] = []
    errors: list[BaseException] = []

    def _worker1() -> None:
        try:
            results.append(store.put_shm_bytes(1, b"a" * 80, handle=1))
        except BaseException as exc:
            errors.append(exc)

    try:
        with mock.patch.object(wire_codec, "write_shm_bytes", side_effect=_gated_write):
            t1 = threading.Thread(target=_worker1)
            t1.start()
            assert write_entered.wait(timeout=5.0)

            # Quota must already be reserved before write_shm_bytes completes.
            assert store.session_used_bytes(1) == 80
            assert store.host_used_bytes == 80

            # A concurrent caller asking for 40 bytes (> 20 remaining) must fail before touching SHM.
            with pytest.raises(BlobQuotaExceededError):
                store.put_shm_bytes(1, b"b" * 40, handle=2)

            release_write.set()
            t1.join(timeout=5.0)
            assert not t1.is_alive()

        assert errors == []
        assert len(results) == 1
        # Committed charge must not double-count the pre-reserved bytes.
        assert store.session_used_bytes(1) == 80
        assert store.host_used_bytes == 80
        assert len(list(tmp_path.iterdir())) == 1

        # Failure during write_shm_bytes releases the reservation cleanly.
        with mock.patch.object(
            wire_codec, "write_shm_bytes", side_effect=OSError("simulated ENOSPC")
        ):
            with pytest.raises(OSError, match="simulated ENOSPC"):
                store.put_shm_bytes(1, b"c" * 20, handle=3)
        assert store.session_used_bytes(1) == 80
        assert store.host_used_bytes == 80

        # Failure during register_shm releases both the reservation and the newly created SHM file.
        with mock.patch.object(
            store, "register_shm", side_effect=RuntimeError("simulated register failure")
        ):
            with pytest.raises(RuntimeError, match="simulated register failure"):
                store.put_shm_bytes(1, b"d" * 20, handle=4)
        assert store.session_used_bytes(1) == 80
        assert store.host_used_bytes == 80
        assert len(list(tmp_path.iterdir())) == 1
    finally:
        store.release_all()
        assert list(tmp_path.iterdir()) == []


def test_blob_store_max_shm_bytes_fallback_when_session_quota_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_max_shm_bytes falls back to host_quota_bytes (or None when both are 0) without a 256 MiB cap."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store_host_cap = BlobStore(
        session_quota_bytes=0,
        host_quota_bytes=512 * 1024 * 1024,
        enable_shm=True,
    )
    assert store_host_cap._max_shm_bytes() == 512 * 1024 * 1024

    store_unbounded = BlobStore(
        session_quota_bytes=0,
        host_quota_bytes=0,
        enable_shm=True,
    )
    assert store_unbounded._max_shm_bytes() is None

    store_session_cap = BlobStore(
        session_quota_bytes=128 * 1024,
        host_quota_bytes=512 * 1024,
        enable_shm=True,
    )
    assert store_session_cap._max_shm_bytes() == 128 * 1024

    store_host_tighter = BlobStore(
        session_quota_bytes=512 * 1024,
        host_quota_bytes=64 * 1024,
        enable_shm=True,
    )
    assert store_host_tighter._max_shm_bytes() == 64 * 1024

    # Verify SHM reads and FetchBlob readers work when _max_shm_bytes() is None.
    try:
        loc = store_unbounded.put_shm_bytes(7, b"unbounded-shm-data", handle=1)
        ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_U8,
            shape=[len(b"unbounded-shm-data")],
            shm=loc,
        )
        dt, shape, raw = store_unbounded.resolve_tensor_ref_bytes(ref, session_id=7)
        assert (dt, shape, raw) == (
            pb.common_pb2.DTYPE_U8,
            [len(b"unbounded-shm-data")],
            b"unbounded-shm-data",
        )
        bid = next(iter(store_unbounded._by_session[7]))
        assert store_unbounded.get_bytes(bid, session_id=7) == b"unbounded-shm-data"
        with store_unbounded.open_fetch_reader(bid, session_id=7) as reader:
            data, offset, eof, _digest = reader.read_chunk(1024)
            assert (data, offset, eof) == (b"unbounded-shm-data", 0, True)
    finally:
        store_unbounded.release_all()
        assert list(tmp_path.iterdir()) == []


def test_blob_store_release_shm_names_scopes_to_session_refunds_quota_and_unlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """release_shm_names drops matching SHM records for the owning session, refunds quota, and unlinks."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096, enable_shm=True)
    try:
        loc_s1_a = store.put_shm_bytes(1, b"11111111", handle=10)
        loc_s1_b = store.put_shm_bytes(1, b"2222222222", handle=10)
        loc_s2_a = store.put_shm_bytes(2, b"333333333333", handle=20)
        path_s1_a = wire_codec._shm_path_for_name(loc_s1_a.name)
        path_s1_b = wire_codec._shm_path_for_name(loc_s1_b.name)
        path_s2_a = wire_codec._shm_path_for_name(loc_s2_a.name)

        assert store.session_used_bytes(1) == 18
        assert store.session_used_bytes(2) == 12
        assert store.host_used_bytes == 30

        # Empty input is a no-op.
        assert store.release_shm_names(1, ()) == 0

        # Wrong session cannot release session 2's segment; matching session 1 segment is released.
        released = store.release_shm_names(1, [loc_s1_a.name, loc_s2_a.name, "/trtllm_se_missing"])
        assert released == 1
        assert not path_s1_a.exists()
        assert path_s1_b.exists()
        assert path_s2_a.exists()
        assert store.session_used_bytes(1) == 10
        assert store.session_used_bytes(2) == 12
        assert store.host_used_bytes == 22

        # Idempotent repeat release returns 0.
        assert store.release_shm_names(1, [loc_s1_a.name]) == 0

        # Releasing remaining records refunds quota to zero and unlinks all files.
        assert store.release_shm_names(1, [loc_s1_b.name]) == 1
        assert store.release_shm_names(2, [loc_s2_a.name]) == 1
        assert store.session_used_bytes(1) == 0
        assert store.session_used_bytes(2) == 0
        assert store.host_used_bytes == 0
        assert list(tmp_path.iterdir()) == []
    finally:
        store.release_all()


def test_lr2_04_upload_blob_allows_unlimited_when_both_quotas_zero() -> None:
    """UploadBlob does not apply a hidden 256 MiB cap when both session and host quotas are 0."""
    from tensorrt_llm.executor.grpc.blob_store import (
        DEFAULT_SESSION_BLOB_QUOTA_BYTES,
        BlobServiceServicer,
        BlobStore,
    )

    store = BlobStore(session_quota_bytes=0, host_quota_bytes=0, enable_shm=False)
    servicer = BlobServiceServicer(store)

    class _FakeCtx:
        def __init__(self) -> None:
            self.aborted: tuple[grpc.StatusCode, str] | None = None

        async def abort(self, code: grpc.StatusCode, details: str = "") -> object:
            self.aborted = (code, details)
            raise RuntimeError(f"aborted: {code} {details}")

    async def _run() -> None:
        # Declare a total_size > DEFAULT_SESSION_BLOB_QUOTA_BYTES (256 MiB) in header and
        # assert the quota pre-check does NOT reject with RESOURCE_EXHAUSTED (header-only
        # stream fails on size mismatch with INVALID_ARGUMENT instead).
        big_size = DEFAULT_SESSION_BLOB_QUOTA_BYTES + 1024

        async def _req_iter() -> AsyncIterator[ProtoMessage]:
            yield pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(session_id=1, total_size=big_size)
            )

        ctx = _FakeCtx()
        with pytest.raises(RuntimeError):
            await servicer.UploadBlob(_req_iter(), ctx)
        assert ctx.aborted is not None
        assert ctx.aborted[0] == grpc.StatusCode.INVALID_ARGUMENT

    try:
        run_async(_run())
    finally:
        store.release_all()


def test_blob_fetch_reader_defers_close_until_inflight_pread_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent close() during off-loop read_chunk() defers os.close(fd) and on_close()."""
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)
    store = BlobStore(session_quota_bytes=64 * 1024, host_quota_bytes=64 * 1024, enable_shm=True)
    try:
        payload = b"A" * 128
        loc = wire_codec.write_shm_bytes(payload)
        bid = store.register_shm(1, loc, handle=1)
        reader = store.open_fetch_reader(bid, session_id=1, offset=0, length=0)
        assert reader.is_shm

        entered = threading.Event()
        release = threading.Event()
        orig_pread = os.pread
        seen_fd_valid = False

        def _slow_pread(fd: int, n: int, off: int) -> bytes:
            nonlocal seen_fd_valid
            entered.set()
            release.wait(timeout=5.0)
            data = orig_pread(fd, n, off)
            seen_fd_valid = len(data) == n
            return data

        monkeypatch.setattr(os, "pread", _slow_pread)

        result_holder: list[tuple[bytes, int, bool, bytes]] = []
        err_holder: list[BaseException] = []

        def _worker() -> None:
            try:
                result_holder.append(reader.read_chunk(128))
            except BaseException as exc:
                err_holder.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        assert entered.wait(timeout=2.0)

        # Call close() while os.pread is active: fd and active_readers must stay alive.
        reader.close()
        assert reader._shm_fd >= 0
        with store._lock:
            assert store._records[bid].active_readers == 1

        release.set()
        t.join(timeout=2.0)
        assert not err_holder
        assert seen_fd_valid is True
        assert result_holder and result_holder[0][0] == payload
        # Once read_chunk exits, deferred close completes cleanly.
        assert reader._shm_fd == -1
        with store._lock:
            assert store._records[bid].active_readers == 0
    finally:
        store.release_all()


def test_blob_store_release_session_inputs_respects_is_input_and_active_readers() -> None:
    """release_session_inputs drops only is_input=True records for the session and defers active reader charge."""
    from tensorrt_llm.executor.grpc.blob_store import BlobNotFoundError, BlobStore

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096, enable_shm=False)
    try:
        in_a = int(store.put_blob(1, b"input-aaa", is_input=True).blob_id)
        in_b = int(store.put_blob(1, b"input-bbb", is_input=True).blob_id)
        out_a = int(store.put_blob(1, b"output-111", is_input=False).blob_id)
        other_in = int(store.put_blob(2, b"other-sess", is_input=True).blob_id)

        # Open an active FetchBlob reader on in_b so its quota refund is deferred until close().
        reader = store.open_fetch_reader(in_b, session_id=1, offset=0, length=0)
        try:
            released = store.release_session_inputs(1)
            assert released == 2
            with pytest.raises(BlobNotFoundError):
                store.get_bytes(in_a, session_id=1)
            with pytest.raises(BlobNotFoundError):
                store.get_bytes(in_b, session_id=1)
            # Output blob on session 1 and input blob on session 2 remain intact.
            assert store.get_bytes(out_a, session_id=1) == b"output-111"
            assert store.get_bytes(other_in, session_id=2) == b"other-sess"
            # in_b charge remains accounted while reader is open; in_a was refunded immediately.
            assert store.session_used_bytes(1) == len(b"output-111") + len(b"input-bbb")
            data, _off, eof, _dig = reader.read_chunk(64)
            assert data == b"input-bbb" and eof is True
        finally:
            reader.close()

        assert store.session_used_bytes(1) == len(b"output-111")
        # Idempotent repeat call releases 0.
        assert store.release_session_inputs(1) == 0
    finally:
        store.release_all()


def test_cuda_ipc_pre_alloc_rounded_quota_and_effective_upload_limit() -> None:
    """CUDA IPC reserves 2 MiB-aligned quota before allocation; UploadBlob uses effective quota."""
    from tensorrt_llm.executor.grpc.blob_store import BlobQuotaExceededError, BlobStore

    two_mib = 2 * 1024 * 1024

    class _FakeCudaTensor:
        is_cuda = True

        def numel(self) -> int:
            return 16

        def element_size(self) -> int:
            return 4

    # 1) Pre-allocation quota check rejects a CUDA tensor before make_cuda_ipc_ref is called.
    store_tight = BlobStore(
        session_quota_bytes=two_mib - 1,
        host_quota_bytes=4 * two_mib,
        enable_cuda_ipc=True,
        cuda_device_index=2,
    )
    make_called = 0

    def _fail_if_called(_tensor: object) -> object:
        nonlocal make_called
        make_called += 1
        raise AssertionError("make_cuda_ipc_ref must not run when 2 MiB-rounded quota fails")

    with mock.patch.object(wire_codec, "make_cuda_ipc_ref", side_effect=_fail_if_called):
        with pytest.raises(BlobQuotaExceededError):
            store_tight.encode_tensor_ref(
                _FakeCudaTensor(),
                session_id=1,
                handle=1,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
                max_inline_bytes=0,
            )
    assert make_called == 0
    assert store_tight.session_used_bytes(1) == 0

    # 2) When fallback delivery (BLOB_FETCH) is also negotiated and fits raw bytes, falls back cleanly.
    with (
        mock.patch.object(wire_codec, "make_cuda_ipc_ref", side_effect=_fail_if_called),
        mock.patch.object(
            wire_codec,
            "tensor_to_raw_bytes",
            return_value=(pb.common_pb2.DTYPE_U8, [64], b"x" * 64),
        ),
    ):
        ref_fb = store_tight.encode_tensor_ref(
            _FakeCudaTensor(),
            session_id=1,
            handle=2,
            preferred_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ),
            max_inline_bytes=0,
        )
    assert ref_fb.WhichOneof("location") == "blob"
    assert make_called == 0
    assert store_tight.session_used_bytes(1) == 64
    store_tight.release_all()

    # 3) resolve_tensor_ref_bytes forwards cuda_device_index as target_device to open_cuda_ipc_ref.
    seen_target_devices: list[int | None] = []

    def _fake_open_ipc(
        ref: ProtoMessage,
        *,
        max_bytes: int | None = None,
        target_device: int | None = None,
    ) -> object:
        del ref, max_bytes
        seen_target_devices.append(target_device)
        return "opened-cuda-tensor"

    ipc_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_U8,
        shape=[4],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0, mem_handle=b"M" * 64, offset=0, size=4, event_handle=b""
        ),
    )
    with (
        mock.patch.object(wire_codec, "open_cuda_ipc_ref", side_effect=_fake_open_ipc),
        mock.patch.object(
            wire_codec,
            "tensor_to_raw_bytes",
            return_value=(pb.common_pb2.DTYPE_U8, [4], b"abcd"),
        ),
    ):
        dt, shape, raw = store_tight.resolve_tensor_ref_bytes(ipc_ref, session_id=1)
    assert (dt, shape, raw) == (pb.common_pb2.DTYPE_U8, [4], b"abcd")
    assert seen_target_devices == [2]

    # 4) UploadBlob enforces effective_session_quota_bytes = min(session, host) when host < session.
    async def _run_upload() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "m-quota-host-smaller",
            session_blob_quota_bytes=1024,
            host_blob_quota_bytes=128,
            enable_shm=False,
        ) as (server, ch):
            assert server.capabilities.tensor.session_blob_quota_bytes == 128
            assert server.blob_store.effective_session_quota_bytes() == 128
            stub = grpc_stubs.BlobServiceStub(ch)
            async with _open_active_session(ch) as sid:

                async def _gen_oversized() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=sid, total_size=256)
                    )

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.UploadBlob(_gen_oversized())
                assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

    run_async(_run_upload())
