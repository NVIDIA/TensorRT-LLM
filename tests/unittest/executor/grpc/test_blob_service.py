# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for BlobService (CTL-11..CTL-13), SHM, quotas, and session cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import os
import sys
import threading
import time as _time
import tracemalloc
import types
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import ModuleType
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
run_async = _local_conftest.run_async

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec  # noqa: E402
from tensorrt_llm.executor.grpc import EngineGrpcServer  # noqa: E402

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
    from tensorrt_llm.executor.grpc.blob_store import BlobStore
    from tensorrt_llm.executor.grpc.capabilities import _validate_tensor_ref_location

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
    """BlobStore explicitly closes _CudaIpcEventKeepalive on quota rejection and record release."""
    from tensorrt_llm.executor.grpc.blob_store import BlobQuotaExceededError, BlobStore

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
    from tensorrt_llm.executor.grpc._output_builder import append_streaming_tensor_slice
    from tensorrt_llm.executor.grpc.blob_store import BlobStore, TensorDeliveryError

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
    from tensorrt_llm.executor.grpc._output_builder import (
        StreamingTensorSegment,
        append_streaming_tensor_slice,
    )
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
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "fake-model",
            session_blob_quota_bytes=512 * 1024,
            host_blob_quota_bytes=1024 * 1024,
            blob_chunk_bytes=32 * 1024,
            enable_shm=True,
            health_check_interval_s=0,
        )
        await server.start()
        try:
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
                to_thread_funcs.append(func)
                return await real_to_thread(func, *args, **kwargs)

            def _spy_sha256(data: bytes | bytearray | memoryview = b"") -> object:
                nonlocal sha256_calls
                sha256_calls += 1
                return real_sha256(data)

            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)

                with (
                    mock.patch.object(
                        blob_store_mod.asyncio, "to_thread", side_effect=_spy_to_thread
                    ),
                    mock.patch.object(blob_store_mod.hashlib, "sha256", side_effect=_spy_sha256),
                ):
                    # 1) Large (>64 KiB) UploadBlob offloads SHA-256 and hashes only once.
                    async def _upload_large() -> AsyncIterator[ProtoMessage]:
                        yield pb.control_pb2.UploadBlobRequest(
                            header=pb.control_pb2.UploadBlobHeader(
                                session_id=42,
                                total_size=len(payload),
                                digest=expected_digest,
                            )
                        )
                        yield pb.control_pb2.UploadBlobRequest(chunk=payload[: 35 * 1024])
                        yield pb.control_pb2.UploadBlobRequest(chunk=payload[35 * 1024 :])

                    up_resp = await stub.UploadBlob(_upload_large())
                    assert up_resp.blob.size == len(payload)
                    assert up_resp.blob.digest == expected_digest
                    assert len(to_thread_funcs) == 1
                    assert sha256_calls == 1

                    # 2) Small (<=64 KiB) in-memory FetchBlob sub-range stays inline (no to_thread).
                    to_thread_funcs.clear()
                    sha256_calls = 0
                    small_chunks: list[bytes] = []
                    small_digest = b""
                    async for ch_msg in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=42,
                            blob_id=up_resp.blob.blob_id,
                            offset=100,
                            length=32,
                        )
                    ):
                        small_chunks.append(ch_msg.data)
                        if ch_msg.eof:
                            small_digest = ch_msg.digest
                    assert b"".join(small_chunks) == payload[100:132]
                    assert small_digest == real_sha256(payload[100:132]).digest()
                    assert to_thread_funcs == []
                    assert sha256_calls == 1

                    # 3) Large (>64 KiB) full FetchBlob offloads via to_thread & reuses digest.
                    to_thread_funcs.clear()
                    sha256_calls = 0
                    big_chunks: list[bytes] = []
                    big_digest = b""
                    async for ch_msg in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=42,
                            blob_id=up_resp.blob.blob_id,
                            offset=0,
                            length=0,
                        )
                    ):
                        big_chunks.append(ch_msg.data)
                        if ch_msg.eof:
                            big_digest = ch_msg.digest
                    assert b"".join(big_chunks) == payload
                    assert big_digest == expected_digest
                    assert len(to_thread_funcs) == 1
                    assert to_thread_funcs[0] == server.blob_store.read_range
                    assert sha256_calls == 0

                    # 4) Small SHM FetchBlob sub-slice still offloads via to_thread.
                    shm_loc = wire_codec.write_shm_bytes(shm_payload)
                    shm_bid = server.blob_store.register_shm(42, shm_loc, handle=9)
                    to_thread_funcs.clear()
                    shm_chunks: list[bytes] = []
                    shm_offsets: list[int] = []
                    shm_digest = b""
                    async for ch_msg in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=42,
                            blob_id=shm_bid,
                            offset=12,
                            length=24,
                        )
                    ):
                        shm_chunks.append(ch_msg.data)
                        shm_offsets.append(ch_msg.offset)
                        if ch_msg.eof:
                            shm_digest = ch_msg.digest
                    assert b"".join(shm_chunks) == shm_payload[12:36]
                    assert shm_offsets == [12]
                    assert shm_digest == expected_shm_sub_digest
                    assert len(to_thread_funcs) == 1
                    assert to_thread_funcs[0] == server.blob_store.read_range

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

                    with mock.patch.object(blob_store_mod.os, "fstat", side_effect=_fake_fstat):
                        with pytest.raises(grpc.aio.AioRpcError) as exc_perm:
                            async for _ in stub.FetchBlob(
                                pb.control_pb2.FetchBlobRequest(
                                    session_id=42,
                                    blob_id=shm_bid,
                                    offset=0,
                                    length=16,
                                )
                            ):
                                pass
                    assert exc_perm.value.code() == grpc.StatusCode.PERMISSION_DENIED
                    perm_details = exc_perm.value.details() or ""
                    assert perm_details == "shared memory segment is not owned by current user"
                    assert str(foreign_uid) not in perm_details
                    assert str(os.getuid()) not in perm_details
                    assert shm_loc.name not in perm_details
                    assert shm_loc.name.lstrip("/") not in perm_details
                    assert "/dev/shm" not in perm_details
        finally:
            await server.stop()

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
    from tensorrt_llm.executor.grpc._output_builder import (
        StreamingTensorSegment,
        append_streaming_tensor_slice,
    )
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    store = BlobStore(session_quota_bytes=4096, host_quota_bytes=4096)
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}
    kind = pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS

    # 1) Invalid token_range rejected.
    valid_step = {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"AAAA"}
    for bad_begin, bad_end in ((-1, 1), (2, 2), (3, 2)):
        with pytest.raises(ValueError, match="Invalid streaming tensor token_range"):
            append_streaming_tensor_slice(
                valid_step,
                segments=segments,
                handle=1,
                seq=0,
                kind=kind,
                name=None,
                token_begin=bad_begin,
                token_end=bad_end,
                blob_store=store,
                session_id=1,
            )

    # 2) Axis-0 shape and divisibility validation on dict(raw_bytes) inputs.
    # Lagging cumulative tensor: axis-0 has 2 rows but token_range is [2, 3) (n_tok=1, token_end=3).
    with pytest.raises(ValueError, match="axis-0 length 2 does not match token_range"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [2, 4], "raw_bytes": b"12345678"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=2,
            token_end=3,
            blob_store=store,
            session_id=1,
        )
    # Undersized step tensor: axis-0 has 1 row for n_tok=2.
    with pytest.raises(ValueError, match="axis-0 length 1 does not match token_range"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"1234"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=0,
            token_end=2,
            blob_store=store,
            session_id=1,
        )
    # 1D feature vector with n_tok > 1 and 0D scalar tensor rejected.
    with pytest.raises(ValueError, match="incompatible with token_range"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [4], "raw_bytes": b"1234"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=0,
            token_end=2,
            blob_store=store,
            session_id=1,
        )
    with pytest.raises(ValueError, match="incompatible with token_range"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [], "raw_bytes": b"x"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
        )
    # Cumulative raw byte length not divisible by axis-0 length.
    with pytest.raises(ValueError, match="not divisible by axis-0 length"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [3, 4], "raw_bytes": b"12345"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
        )
    # Step raw byte length not divisible by n_tok.
    with pytest.raises(ValueError, match="not divisible by n_tok"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [2, 4], "raw_bytes": b"12345"},
            segments=segments,
            handle=1,
            seq=0,
            kind=kind,
            name=None,
            token_begin=0,
            token_end=2,
            blob_store=store,
            session_id=1,
        )

    # Valid cumulative dict slice starting at token_begin=1 zero-pads leading token 0.
    out_cum = append_streaming_tensor_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [3, 4], "raw_bytes": b"AAAABBBBCCCC"},
        segments=segments,
        handle=2,
        seq=0,
        kind=kind,
        name=None,
        token_begin=1,
        token_end=3,
        blob_store=store,
        session_id=1,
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
            append_streaming_tensor_slice(
                lagging_arr,
                segments=segments,
                handle=3,
                seq=0,
                kind=kind,
                name=None,
                token_begin=2,
                token_end=3,
                blob_store=store,
                session_id=1,
            )

    cum_arr = _Fake2DArray(b"000011112222", 4)

    def _fake_2d_to_raw(obj: _Fake2DArray) -> tuple[int, list[int], bytes]:
        return pb.common_pb2.DTYPE_U8, list(obj.shape), obj._rows

    with mock.patch.object(wire_codec, "tensor_to_raw_bytes", side_effect=_fake_2d_to_raw):
        out_arr = append_streaming_tensor_slice(
            cum_arr,
            segments=segments,
            handle=3,
            seq=0,
            kind=kind,
            name=None,
            token_begin=1,
            token_end=3,
            blob_store=store,
            session_id=1,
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
            append_streaming_tensor_slice(
                object(),
                segments=segments,
                handle=4,
                seq=0,
                kind=kind,
                name=None,
                token_begin=2,
                token_end=3,
                blob_store=store,
                session_id=1,
            )
    with mock.patch.object(
        wire_codec,
        "tensor_to_raw_bytes",
        return_value=(pb.common_pb2.DTYPE_U8, [], b"x"),
    ):
        with pytest.raises(ValueError, match="incompatible with token_range"):
            append_streaming_tensor_slice(
                object(),
                segments=segments,
                handle=4,
                seq=0,
                kind=kind,
                name=None,
                token_begin=0,
                token_end=1,
                blob_store=store,
                session_id=1,
            )

    # 4) Existing segment consistency checks (dtype, trailing_shape, byte length, replace_from).
    out_init = append_streaming_tensor_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"AAAA"},
        segments=segments,
        handle=10,
        seq=0,
        kind=kind,
        name="hidden",
        token_begin=0,
        token_end=1,
        blob_store=store,
        session_id=1,
    )
    bid = int(out_init.ref.blob.blob_id)
    seg = segments[(10, 0, kind, "hidden")]

    with pytest.raises(ValueError, match="dtype mismatch"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_I32, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            handle=10,
            seq=0,
            kind=kind,
            name="hidden",
            token_begin=1,
            token_end=2,
            blob_store=store,
            session_id=1,
        )
    with pytest.raises(ValueError, match="trailing shape mismatch"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 8], "raw_bytes": b"BBBBBBBB"},
            segments=segments,
            handle=10,
            seq=0,
            kind=kind,
            name="hidden",
            token_begin=1,
            token_end=2,
            blob_store=store,
            session_id=1,
        )
    with pytest.raises(ValueError, match="byte length mismatch"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BB"},
            segments=segments,
            handle=10,
            seq=0,
            kind=kind,
            name="hidden",
            token_begin=1,
            token_end=2,
            blob_store=store,
            session_id=1,
        )
    with pytest.raises(ValueError, match="Invalid replace_from"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            handle=10,
            seq=0,
            kind=kind,
            name="hidden",
            token_begin=0,
            token_end=1,
            blob_store=store,
            session_id=1,
            replace_from=-1,
        )
    with pytest.raises(ValueError, match="replace_from=0 does not match token_begin=1"):
        append_streaming_tensor_slice(
            {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
            segments=segments,
            handle=10,
            seq=0,
            kind=kind,
            name="hidden",
            token_begin=1,
            token_end=2,
            blob_store=store,
            session_id=1,
            replace_from=0,
        )
    # Rejected writes must leave the existing blob and token counter untouched.
    assert store.get_bytes(bid, session_id=1) == b"AAAA"
    assert seg.tokens_written == 1

    # 5) Non-contiguous non-beam writes route via write_at_blob(truncate=False) & keep offsets.
    out_gap = append_streaming_tensor_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"CCCC"},
        segments=segments,
        handle=10,
        seq=0,
        kind=kind,
        name="hidden",
        token_begin=2,
        token_end=3,
        blob_store=store,
        session_id=1,
    )
    assert not out_gap.HasField("ref")
    assert out_gap.token_range.begin == 2
    assert out_gap.token_range.end == 3
    assert store.get_bytes(bid, session_id=1) == b"AAAA\x00\x00\x00\x00CCCC"
    assert seg.tokens_written == 3

    # Backfilling token [1, 2) without replace_from preserves token 2 ("CCCC") (no truncate).
    append_streaming_tensor_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"BBBB"},
        segments=segments,
        handle=10,
        seq=0,
        kind=kind,
        name="hidden",
        token_begin=1,
        token_end=2,
        blob_store=store,
        session_id=1,
    )
    assert store.get_bytes(bid, session_id=1) == b"AAAABBBBCCCC"
    assert seg.tokens_written == 3

    # Contiguous append at [3, 4) continues cleanly.
    append_streaming_tensor_slice(
        {"dtype": pb.common_pb2.DTYPE_U8, "shape": [1, 4], "raw_bytes": b"DDDD"},
        segments=segments,
        handle=10,
        seq=0,
        kind=kind,
        name="hidden",
        token_begin=3,
        token_end=4,
        blob_store=store,
        session_id=1,
    )
    assert store.get_bytes(bid, session_id=1) == b"AAAABBBBCCCCDDDD"
    assert seg.tokens_written == 4


def test_blob_store_sanitized_shm_errors_and_cuda_ipc_read_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SHM open/fstat/read failures return sanitized errors; CUDA IPC rejects host byte reads."""
    from tensorrt_llm.executor.grpc import blob_store as blob_store_mod
    from tensorrt_llm.executor.grpc.blob_store import BlobStore

    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "fake-model",
            session_blob_quota_bytes=64 * 1024,
            host_blob_quota_bytes=128 * 1024,
            enable_shm=True,
            enable_cuda_ipc=True,
            health_check_interval_s=0,
        )
        await server.start()
        try:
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

            with mock.patch.object(blob_store_mod.os, "fstat", side_effect=_fake_non_reg_fstat):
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

            with mock.patch.object(blob_store_mod.os, "fstat", side_effect=_fake_uid_fstat):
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

            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = grpc_stubs.BlobServiceStub(ch)

                with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_unlinked:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=11,
                            blob_id=unlinked_bid,
                            offset=0,
                            length=8,
                        )
                    ):
                        pass
                assert exc_fetch_unlinked.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                unlinked_details = exc_fetch_unlinked.value.details() or ""
                assert unlinked_details == "shared memory segment is unavailable"
                assert unlinked_loc.name not in unlinked_details
                assert unlinked_loc.name.lstrip("/") not in unlinked_details
                assert str(unlinked_path) not in unlinked_details
                assert "/dev/shm" not in unlinked_details

                with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_oob:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=11,
                            blob_id=oversized_bid,
                            offset=0,
                            length=64,
                        )
                    ):
                        pass
                assert exc_fetch_oob.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                oob_details = exc_fetch_oob.value.details() or ""
                assert oob_details == "shared memory slice exceeds segment bounds"
                assert "16" not in oob_details
                assert shm_loc.name.lstrip("/") not in oob_details

                with pytest.raises(grpc.aio.AioRpcError) as exc_fetch_ipc:
                    async for _ in stub.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=11,
                            blob_id=ipc_bid,
                            offset=0,
                            length=0,
                        )
                    ):
                        pass
                assert exc_fetch_ipc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert "CUDA IPC" in (exc_fetch_ipc.value.details() or "")

            assert server.blob_store.release_handles(11, [4]) == 1
            assert destroyed == ["ev-cuda-ipc-read"]
        finally:
            await server.stop()

    run_async(_run())
