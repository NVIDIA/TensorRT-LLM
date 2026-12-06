# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for BlobService (CTL-11..CTL-13), SHM, quotas, and session cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time as _time
import types
from collections.abc import AsyncIterator
from pathlib import Path
from unittest import mock

import grpc
import pytest
from conftest import FakeLLM, run_async
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.grpc.engine import EngineGrpcServer

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def test_blob_upload_fetch_range_and_release() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "fake-model",
            session_blob_quota_bytes=1024,
            host_blob_quota_bytes=2048,
            blob_chunk_bytes=64,
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)

                payload = bytes(range(256))  # 256 bytes
                expected_digest = hashlib.sha256(payload).digest()

                async def _upload_gen() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=len(payload),
                            digest=expected_digest,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[:100])
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[100:])

                up_resp = await stub.UploadBlob(_upload_gen())
                assert up_resp.blob.blob_id > 0
                assert up_resp.blob.size == len(payload)
                assert up_resp.blob.digest == expected_digest
                assert server.blob_store.session_used_bytes(42) == len(payload)

                # Fetch full blob in 64B chunks.
                chunks: list[bytes] = []
                offsets: list[int] = []
                last_digest = b""
                async for ch_msg in stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(
                        session_id=42,
                        blob_id=up_resp.blob.blob_id,
                        offset=0,
                        length=0,
                    )
                ):
                    chunks.append(ch_msg.data)
                    offsets.append(ch_msg.offset)
                    if ch_msg.eof:
                        last_digest = ch_msg.digest
                assert b"".join(chunks) == payload
                assert offsets == [0, 64, 128, 192]
                assert last_digest == expected_digest

                # Fetch sub-range [50, 150).
                sub_chunks: list[bytes] = []
                sub_digest = b""
                async for ch_msg in stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(
                        session_id=42,
                        blob_id=up_resp.blob.blob_id,
                        offset=50,
                        length=100,
                    )
                ):
                    sub_chunks.append(ch_msg.data)
                    if ch_msg.eof:
                        sub_digest = ch_msg.digest
                assert b"".join(sub_chunks) == payload[50:150]
                assert sub_digest == hashlib.sha256(payload[50:150]).digest()

                # Wrong session cannot read session 42's blob -> NOT_FOUND.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=99,
                            blob_id=up_resp.blob.blob_id,
                        )
                    ):
                        pass
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND

                # Upload exceeding session_blob_quota_bytes (1024) -> RESOURCE_EXHAUSTED.
                async def _too_big() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=900,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"x" * 900)

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.UploadBlob(_too_big())
                assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

                # Digest mismatch -> INVALID_ARGUMENT.
                async def _bad_digest() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=42,
                            total_size=4,
                            digest=b"\x00" * 32,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"abcd")

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await stub.UploadBlob(_bad_digest())
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                # ReleaseBlobs by blob_id (idempotent).
                rel1 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=42,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel1.released_count == 1
                assert server.blob_store.session_used_bytes(42) == 0

                rel2 = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=42,
                        blob_ids=[up_resp.blob.blob_id],
                    )
                )
                assert rel2.released_count == 0
        finally:
            await server.stop()

    run_async(_run())


def test_blob_release_by_handle_and_shm_cleanup() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "fake-model", health_check_interval_s=0)
        await server.start()
        try:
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

            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)
                rel = await stub.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(session_id=10, handles=[7])
                )
                assert rel.released_count == 2
                assert not shm_path.exists()
                assert server.blob_store.session_used_bytes(10) == 0

                # Released blob now returns NOT_FOUND.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(session_id=10, blob_id=loc.blob_id)
                    ):
                        pass
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND
        finally:
            await server.stop()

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
            wire_codec.read_shm_bytes(bad_off)  # type: ignore[arg-type]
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
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-sec",
            enable_shm=False,
            enable_cuda_ipc=False,
            health_check_interval_s=0,
        )
        await server.start()
        try:
            from tensorrt_llm.grpc.engine.blob_store import BlobNotFoundError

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
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_rel:
                    await stub.ReleaseBlobs(
                        pb.control_pb2.ReleaseBlobsRequest(session_id=0, blob_ids=[loc1.blob_id])
                    )
                assert exc_rel.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                with pytest.raises(grpc.aio.AioRpcError) as exc_fetch:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(session_id=0, blob_id=loc1.blob_id)
                    ):
                        pass
                assert exc_fetch.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                async def _bad_up() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=0, total_size=3)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"abc")

                with pytest.raises(grpc.aio.AioRpcError) as exc_up:
                    await stub.UploadBlob(_bad_up())
                assert exc_up.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await server.stop()

    run_async(_run())


def test_shm_prefix_max_bytes_sanitized_errors_and_write_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SHM enforces trtllm_se_ prefix, max_bytes cap, sanitized errors, and write-failure unlink."""
    from tensorrt_llm.grpc.engine.blob_store import BlobStore
    from tensorrt_llm.grpc.engine.capabilities import _validate_tensor_ref_location

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    # Non-trtllm_se_ prefix is rejected even for otherwise safe basenames across
    # _shm_path_for_name, read_shm_bytes, unlink_shm, BlobStore, and request validation.
    store = BlobStore(enable_shm=True)
    for bad_name in ("seg_ok", "/other_prefix_123", "nccl_shm_0", "/TRTLLM_SE_upper"):
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_path:
            wire_codec._shm_path_for_name(bad_name)
        assert bad_name not in str(exc_path.value)
        assert bad_name.lstrip("/") not in str(exc_path.value)

        bad_loc = pb.common_pb2.ShmLocation(name=bad_name, offset=0, size=4)
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_read:
            wire_codec.read_shm_bytes(bad_loc, max_bytes=1024)
        assert bad_name not in str(exc_read.value)
        assert bad_name.lstrip("/") not in str(exc_read.value)

        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_unlink:
            wire_codec.unlink_shm(bad_loc)
        assert bad_name not in str(exc_unlink.value)
        assert bad_name.lstrip("/") not in str(exc_unlink.value)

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

    # Valid trtllm_se_ write and read.
    payload = b"0123456789abcdef"  # 16 bytes
    loc = wire_codec.write_shm_bytes(payload)
    shm_path = wire_codec._shm_path_for_name(loc.name)
    assert shm_path.exists()
    try:
        assert wire_codec.read_shm_bytes(loc, max_bytes=16) == payload

        # max_bytes enforced before reading/allocating.
        with pytest.raises(ValueError, match="exceeds max_bytes limit") as exc_max:
            wire_codec.read_shm_bytes(loc, max_bytes=8)
        assert loc.name not in str(exc_max.value)
        assert loc.name.lstrip("/") not in str(exc_max.value)

        # Out-of-bounds slice rejected without leaking segment name or exact file size (st_size == 16).
        oob_loc = pb.common_pb2.ShmLocation(name=loc.name, offset=0, size=100)
        with pytest.raises(ValueError, match="exceeds") as exc_oob:
            wire_codec.read_shm_bytes(oob_loc, max_bytes=1024)
        assert "16" not in str(exc_oob.value)
        assert loc.name not in str(exc_oob.value)
        assert loc.name.lstrip("/") not in str(exc_oob.value)

        # UID mismatch rejected with PermissionError without leaking segment name, st_uid, or current uid.
        real_fstat = os.fstat
        real_lstat = os.lstat
        fake_uid = os.getuid() + 12345

        def _fake_fstat(fd: int) -> types.SimpleNamespace:
            st = real_fstat(fd)
            return types.SimpleNamespace(st_mode=st.st_mode, st_uid=fake_uid, st_size=st.st_size)

        def _fake_lstat(path: Path | str) -> types.SimpleNamespace:
            st = real_lstat(path)
            return types.SimpleNamespace(st_mode=st.st_mode, st_uid=fake_uid, st_size=st.st_size)

        with mock.patch.object(wire_codec.os, "fstat", side_effect=_fake_fstat):
            with pytest.raises(PermissionError) as exc_uid:
                wire_codec.read_shm_bytes(loc, max_bytes=1024)
        assert str(fake_uid) not in str(exc_uid.value)
        assert str(os.getuid()) not in str(exc_uid.value)
        assert loc.name not in str(exc_uid.value)
        assert loc.name.lstrip("/") not in str(exc_uid.value)

        with mock.patch.object(wire_codec.os, "lstat", side_effect=_fake_lstat):
            with pytest.raises(PermissionError) as exc_unlink_uid:
                wire_codec.unlink_shm(loc)
        assert str(fake_uid) not in str(exc_unlink_uid.value)
        assert str(os.getuid()) not in str(exc_unlink_uid.value)
        assert loc.name not in str(exc_unlink_uid.value)
        assert loc.name.lstrip("/") not in str(exc_unlink_uid.value)
    finally:
        wire_codec.unlink_shm(loc)

    # write_shm_bytes cleans up partial SHM file when mmap fails.
    before_files = set(tmp_path.iterdir())
    with mock.patch.object(wire_codec.mmap, "mmap", side_effect=OSError("ENOSPC simulated")):
        with pytest.raises(OSError, match="ENOSPC simulated"):
            wire_codec.write_shm_bytes(b"will-fail")
    assert set(tmp_path.iterdir()) == before_files


def test_blob_upload_inflight_quota_reservation_and_abort_release() -> None:
    """Concurrent UploadBlob streams cannot bypass quota and aborted streams release reservations."""

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "fake-model",
            session_blob_quota_bytes=100,
            host_blob_quota_bytes=150,
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)

                # Stream 1 declares 80 bytes and pauses mid-upload while holding its reservation.
                stream1_reserved = asyncio.Event()
                allow_stream1_finish = asyncio.Event()

                async def _stream1() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=7, total_size=80)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"a" * 40)
                    # Wait until server observes the in-flight reservation.
                    for _ in range(50):
                        if server.blob_store.session_used_bytes(7) == 80:
                            break
                        await asyncio.sleep(0.01)
                    stream1_reserved.set()
                    await allow_stream1_finish.wait()
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"b" * 40)

                async def _run_stream1() -> ProtoMessage:
                    return await stub.UploadBlob(_stream1())

                task1 = asyncio.create_task(_run_stream1())
                await asyncio.wait_for(stream1_reserved.wait(), timeout=5.0)
                assert server.blob_store.session_used_bytes(7) == 80

                # Concurrent Stream 2 for same session asking for 40 bytes exceeds 100B session quota.
                async def _stream2_same_session() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=7, total_size=40)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"c" * 40)

                with pytest.raises(grpc.aio.AioRpcError) as exc2:
                    await stub.UploadBlob(_stream2_same_session())
                assert exc2.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert server.blob_store.session_used_bytes(7) == 80

                # Concurrent Stream 3 for another session asking for 80 bytes exceeds 150B host quota.
                async def _stream3_other_session() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=8, total_size=80)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"d" * 80)

                with pytest.raises(grpc.aio.AioRpcError) as exc3:
                    await stub.UploadBlob(_stream3_other_session())
                assert exc3.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert server.blob_store.session_used_bytes(8) == 0

                # Finish stream 1 cleanly and verify final accounting equals exact 80 bytes.
                allow_stream1_finish.set()
                resp1 = await task1
                assert resp1.blob.size == 80
                assert server.blob_store.session_used_bytes(7) == 80
                assert server.blob_store.host_used_bytes == 80

                # Stream 4 with total_size=0 (incremental chunk reservation) aborts on bad digest;
                # its reservation must be fully released.
                async def _stream4_abort_digest() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=8,
                            total_size=0,
                            digest=b"\xff" * 32,
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"e" * 50)

                with pytest.raises(grpc.aio.AioRpcError) as exc4:
                    await stub.UploadBlob(_stream4_abort_digest())
                assert exc4.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert server.blob_store.session_used_bytes(8) == 0
                assert server.blob_store.host_used_bytes == 80

                # Stream 5 declares 60 bytes then terminates short -> INVALID_ARGUMENT, releases quota.
                async def _stream5_short() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(session_id=8, total_size=60)
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=b"f" * 10)

                with pytest.raises(grpc.aio.AioRpcError) as exc5:
                    await stub.UploadBlob(_stream5_short())
                assert exc5.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert server.blob_store.session_used_bytes(8) == 0
                assert server.blob_store.host_used_bytes == 80

                # Put blob directly with bytearray reuses buffer without extra copies.
                ba = bytearray(b"xyz123")
                loc = server.blob_store.put_blob(9, ba, is_input=True)
                assert loc.size == 6
                assert server.blob_store.get_bytes(loc.blob_id, session_id=9) == b"xyz123"
        finally:
            await server.stop()

    run_async(_run())


def test_streaming_append_blob_pinned_and_activity_refresh_prevents_ttl_eviction() -> None:
    """Streaming append blobs are pinned while active and refresh activity on append/write_at/read."""
    from tensorrt_llm.grpc.engine.blob_store import BlobNotFoundError, BlobStore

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
    from tensorrt_llm.grpc.engine._output_builder import (
        build_prompt_logprobs_chunks,
        encode_output_tensor,
    )
    from tensorrt_llm.grpc.engine.blob_store import (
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
    """BlobStore explicitly closes _CudaIpcEventKeepalive on quota rejection and record release."""
    from tensorrt_llm.grpc.engine.blob_store import BlobQuotaExceededError, BlobStore

    destroyed: list[object] = []
    ev1 = wire_codec._CudaIpcEventKeepalive(destroyed.append, "ev-quota", device_index=None)
    ref1 = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_U8,
        shape=[64],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0, mem_handle=b"M" * 64, offset=0, size=64, event_handle=b"E" * 64
        ),
    )

    store = BlobStore(session_quota_bytes=32, host_quota_bytes=64, enable_cuda_ipc=True)
    with mock.patch.object(wire_codec, "make_cuda_ipc_ref", return_value=(ref1, (object(), ev1))):
        with pytest.raises(BlobQuotaExceededError):
            store.encode_tensor_ref(
                object(),
                session_id=1,
                handle=1,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
                max_inline_bytes=0,
            )
    # Must be closed deterministically without waiting for GC.
    assert destroyed == ["ev-quota"]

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
    assert destroyed == ["ev-quota"]
    assert store.release_handles(1, [2]) == 1
    assert destroyed == ["ev-quota", "ev-drop"]


def test_encode_tensor_ref_inline_then_cuda_ipc_and_streaming_delivery_negotiation() -> None:
    """[INLINE, CUDA_IPC] uses CUDA_IPC for oversized tensors; streaming slices require BLOB_FETCH."""
    from tensorrt_llm.grpc.engine._output_builder import append_streaming_tensor_slice
    from tensorrt_llm.grpc.engine.blob_store import BlobStore, TensorDeliveryError

    store = BlobStore(session_quota_bytes=1024, host_quota_bytes=1024, enable_cuda_ipc=True)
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
    assert store.release_handles(1, [10]) == 1
    assert destroyed == ["ev-fallback"]

    with pytest.raises(TensorDeliveryError):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"abcd"},
            segments={},
            handle=10,
            seq=0,
            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
            name=None,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
        )


def test_streaming_tensor_slice_replace_from_truncates_stale_tail_and_preserves_1d_shape() -> None:
    """Short replace_from overwrites truncate trailing bytes/quota; 1D per-step slices keep [1, D] shape."""
    from tensorrt_llm.grpc.engine._output_builder import (
        StreamingTensorSegment,
        append_streaming_tensor_slice,
    )
    from tensorrt_llm.grpc.engine.blob_store import BlobStore

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096)
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}

    # 1) Write 3 tokens of shape [3, 4] (12 bytes total), then overwrite from replace_from=1 with
    #    only 1 token (4 bytes) so the resulting segment has 2 tokens (8 bytes) with no stale tail.
    step1 = {
        "dtype": pb.common_pb2.DTYPE_U8,
        "shape": [3, 4],
        "raw_bytes": b"AAAABBBBCCCC",
    }
    out1 = append_streaming_tensor_slice(
        step1,
        segments=segments,
        handle=1,
        seq=0,
        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
        name=None,
        token_begin=0,
        token_end=3,
        blob_store=store,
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
    out2 = append_streaming_tensor_slice(
        step2_shorter,
        segments=segments,
        handle=1,
        seq=0,
        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
        name=None,
        token_begin=1,
        token_end=2,
        blob_store=store,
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
    out_1d = append_streaming_tensor_slice(
        one_d_step,
        segments=segments,
        handle=2,
        seq=0,
        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
        name=None,
        token_begin=0,
        token_end=1,
        blob_store=store,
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
        out_1d_obj = append_streaming_tensor_slice(
            _Fake1DArray(),
            segments=segments,
            handle=3,
            seq=0,
            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
            name=None,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=7,
        )
    assert list(out_1d_obj.ref.shape) == [1, 6]
    assert store.get_bytes(int(out_1d_obj.ref.blob.blob_id), session_id=7) == b"ABCDEF"
