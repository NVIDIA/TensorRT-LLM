# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for BlobService RPCs, quota/TTL/owner checks, UDS/SHM/CUDA IPC fast paths."""

from __future__ import annotations

import asyncio
import hashlib
import os
import socket
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import grpc
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import (
    CudaIpcRegistry,
    DirectBlobServiceConfig,
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    ShmSegmentManager,
    validate_uds_socket_permissions,
)
from tensorrt_llm.executor.request import GenerationRequest

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    def cancel(self) -> bool: ...


def _make_simple_llm_response(client_id: int, tokens: list[int]) -> LlmResponse:
    t_res = tllm.Result()
    t_res.is_final = True
    t_res.is_sequence_final = True
    t_res.output_token_ids = [list(tokens)]
    t_res.sequence_index = 0
    t_res.decoding_iter = 1
    t_res.finish_reasons = [tllm.FinishReason.END_ID]
    py_res = PyResult(prompt_len=3, max_new_tokens=16, return_log_probs=False)
    llm_res = LlmResult(t_res, py_res, is_final=True)
    return LlmResponse(client_id, result=llm_res, client_id=client_id)


class _SimpleWorker:
    def __init__(self) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine = None
        self.llm_args = None
        self.max_seq_len = 256
        self.vocab_size = 256
        self._lock = threading.Lock()
        self._next_cid = 10

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, _cid: int) -> None:
        return None

    def abort_request(self, _cid: int) -> None:
        return None

    def submit(self, request: GenerationRequest) -> None:
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        q.put([_make_simple_llm_response(int(request.id or 0), [7, 8, 9])])


async def _upload_chunks(
    session_id: int,
    payload: bytes,
    *,
    chunk_size: int = 16384,
    digest: bytes = b"",
    declared_size: int | None = None,
) -> AsyncIterator[pb.control_pb2.UploadBlobRequest]:
    yield pb.control_pb2.UploadBlobRequest(
        header=pb.control_pb2.UploadBlobHeader(
            session_id=session_id,
            total_size=len(payload) if declared_size is None else declared_size,
            digest=digest,
        )
    )
    for offset in range(0, len(payload), chunk_size):
        yield pb.control_pb2.UploadBlobRequest(chunk=payload[offset : offset + chunk_size])


@pytest.mark.asyncio
async def test_blob_service_upload_fetch_range_owner_and_release(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """BlobService UploadBlob/FetchBlob/ReleaseBlobs enforce SHA-256, range reads, owner, and quotas."""
    rm, sm = native_mods
    worker = _SimpleWorker()
    cfg = DirectGrpcServerConfig(
        endpoint="127.0.0.1:0",
        session_blob_quota_bytes=128 * 1024,
        host_blob_quota_bytes=256 * 1024,
        blob_ttl_ms=60_000,
        blob_fetch_chunk_bytes=16 * 1024,
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker), config=cfg, ring_module=rm, service_module=sm
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            blob_stub = grpc_stubs.BlobServiceStub(ch)
            payload = os.urandom(50_000)
            expected_sha = hashlib.sha256(payload).digest()

            # 1. Valid multi-chunk UploadBlob with SHA-256 verification.
            up_resp = await blob_stub.UploadBlob(
                _upload_chunks(101, payload, chunk_size=12_000, digest=expected_sha)
            )
            blob_id = int(up_resp.blob.blob_id)
            assert blob_id > 0
            assert up_resp.blob.size == len(payload)
            assert up_resp.blob.digest == expected_sha

            # 2. FetchBlob full range verifies chunk continuity and final-chunk SHA-256.
            got = bytearray()
            final_digest = b""
            async for chunk in blob_stub.FetchBlob(
                pb.control_pb2.FetchBlobRequest(session_id=101, blob_id=blob_id, offset=0, length=0)
            ):
                assert chunk.offset == len(got)
                got.extend(chunk.data)
                if chunk.eof:
                    final_digest = chunk.digest
            assert bytes(got) == payload
            assert final_digest == expected_sha

            # 3. FetchBlob partial range [1000, 1000 + 4096) returns exact slice & slice SHA-256.
            sub_got = bytearray()
            sub_digest = b""
            async for chunk in blob_stub.FetchBlob(
                pb.control_pb2.FetchBlobRequest(
                    session_id=101, blob_id=blob_id, offset=1000, length=4096
                )
            ):
                sub_got.extend(chunk.data)
                if chunk.eof:
                    sub_digest = chunk.digest
            assert bytes(sub_got) == payload[1000:5096]
            assert sub_digest == hashlib.sha256(payload[1000:5096]).digest()

            # 4. Cross-session fetch must fail with PERMISSION_DENIED.
            with pytest.raises(grpc.aio.AioRpcError) as denied_exc:
                async for _ in blob_stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=202, blob_id=blob_id)
                ):
                    pass
            assert denied_exc.value.code() == grpc.StatusCode.PERMISSION_DENIED

            # 5. Digest mismatch on UploadBlob fails DATA_LOSS and releases reserved quota.
            with pytest.raises(grpc.aio.AioRpcError) as bad_sha:
                await blob_stub.UploadBlob(_upload_chunks(101, b"hello-world", digest=b"\x00" * 32))
            assert bad_sha.value.code() == grpc.StatusCode.DATA_LOSS
            assert srv.blob_service.accounting_snapshot().blob_reserved_bytes == 0

            # 6. Quota overflow fails RESOURCE_EXHAUSTED cleanly.
            with pytest.raises(grpc.aio.AioRpcError) as quota_exc:
                await blob_stub.UploadBlob(_upload_chunks(101, b"z" * (100 * 1024)))
            assert quota_exc.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

            # 7. ReleaseBlobs is idempotent and frees quota immediately.
            rel1 = await blob_stub.ReleaseBlobs(
                pb.control_pb2.ReleaseBlobsRequest(session_id=101, blob_ids=[blob_id])
            )
            assert rel1.released_count == 1
            rel2 = await blob_stub.ReleaseBlobs(
                pb.control_pb2.ReleaseBlobsRequest(session_id=101, blob_ids=[blob_id])
            )
            assert rel2.released_count == 0
            assert srv.blob_service.accounting_snapshot().blob_bytes_used == 0
    finally:
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_blob_survives_request_done_and_nonblocking_concurrent_streams(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Output blobs stay readable after REQUEST_DONE, do not block SessionService, and sweep on TTL/close."""
    rm, sm = native_mods
    worker = _SimpleWorker()
    cfg = DirectGrpcServerConfig(
        endpoint="127.0.0.1:0",
        session_blob_quota_bytes=2 * 1024 * 1024,
        host_blob_quota_bytes=4 * 1024 * 1024,
        blob_ttl_ms=5000,
        blob_fetch_chunk_bytes=8192,
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker), config=cfg, ring_module=rm, service_module=sm
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            sess_stub = grpc_stubs.SessionServiceStub(ch)
            blob_stub = grpc_stubs.BlobServiceStub(ch)
            stream = cast(_AsyncBidiStream, sess_stub.Stream())
            await stream.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="blob-session",
                    )
                )
            )
            acc = await asyncio.wait_for(stream.read(), timeout=5.0)
            sid = int(acc.accepted.session_id)

            # Store an output blob associated with handle=1 before request finishes.
            blob_data = b"T" * 100_000
            loc = srv.blob_service.put_output_blob(sid, blob_data, handle=1)

            # Run handle=1 to REQUEST_DONE on SessionService.Stream while fetching the blob concurrently.
            async def _fetch_large() -> bytes:
                out = bytearray()
                async for c in blob_stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=sid, blob_id=loc.blob_id)
                ):
                    out.extend(c.data)
                return bytes(out)

            fetch_task = asyncio.create_task(_fetch_large())
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[
                            pb.request_pb2.Request(
                                handle=1,
                                prompt_tokens=[1, 2, 3],
                                streaming=True,
                                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
                            )
                        ]
                    )
                )
            )
            got_done = False
            for _ in range(8):
                msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                if msg.WhichOneof("payload") == "frame" and any(
                    r.handle == 1 for r in wire_codec.decode_frame(msg.frame)
                ):
                    got_done = True
                    break
            assert got_done
            assert await asyncio.wait_for(fetch_task, timeout=5.0) == blob_data

            # Unconsumed output blob MUST STILL be readable after REQUEST_DONE!
            assert srv.blob_service.read_blob(sid, int(loc.blob_id)) == blob_data

            # Closing the owning session reclaims the session's blobs automatically.
            stream.cancel()
            deadline = time.monotonic() + 3.0
            while (
                srv.blob_service.accounting_snapshot().blob_count > 0
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.02)
            assert srv.blob_service.accounting_snapshot().blob_count == 0

            # TTL expiry sweeps anonymous blobs automatically without touching longer-TTL entries.
            expired_before = srv.blob_service.native_store.stats().expired_count
            short_loc = srv.blob_service.put_output_blob(0, b"ephemeral", ttl_ms=80)
            long_loc = srv.blob_service.put_output_blob(0, b"persistent")
            await asyncio.sleep(0.15)
            srv.blob_service.sweep_expired()
            with pytest.raises(KeyError):
                srv.blob_service.read_blob(0, int(short_loc.blob_id))
            assert srv.blob_service.read_blob(0, int(long_loc.blob_id)) == b"persistent"
            assert srv.blob_service.native_store.stats().expired_count == expired_before + 1
            srv.blob_service.release_blobs(0, blob_ids=[int(long_loc.blob_id)])
    finally:
        srv.stop(grace_ms=500)


def test_uds_permissions_shm_manager_and_cuda_ipc_registry() -> None:
    """Validate local UDS 0600 permissions, POSIX SHM lifecycle/quotas, and CUDA IPC refcounting."""
    # 1. UDS socket permissions check (strict 0600 passes; 0644 or symlink rejected).
    with tempfile.TemporaryDirectory(prefix="tllm_uds_") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = str(Path(tmpdir) / "direct.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.bind(sock_path)
            os.chmod(sock_path, 0o600)
            validate_uds_socket_permissions(sock_path)
            os.chmod(sock_path, 0o644)
            with pytest.raises(PermissionError):
                validate_uds_socket_permissions(sock_path)
            link_path = str(Path(tmpdir) / "link.sock")
            os.symlink(sock_path, link_path)
            with pytest.raises(PermissionError):
                validate_uds_socket_permissions(link_path)

    # 2. POSIX SHM manager: export, read, bounds, quota, TTL, release_handles, zero-leak close.
    shm_mgr = ShmSegmentManager(
        session_quota_bytes=1024, host_quota_bytes=2048, default_ttl_ms=5000
    )
    try:
        loc1 = shm_mgr.export_bytes(session_id=1, data=b"A" * 512, handle=10)
        assert ShmSegmentManager.read_location(loc1) == b"A" * 512
        with pytest.raises(ValueError):
            ShmSegmentManager.read_location(
                pb.common_pb2.ShmLocation(name=loc1.name, offset=400, size=200)
            )
        with pytest.raises(MemoryError):
            shm_mgr.export_bytes(session_id=1, data=b"B" * 600, handle=11)
        assert shm_mgr.accounting() == (512, 1)
        assert shm_mgr.release_handles(1, [10]) == 1
        assert shm_mgr.accounting() == (0, 0)
        # Short TTL sweeps cleanly.
        shm_mgr.export_bytes(session_id=2, data=b"C" * 128, ttl_ms=50)
        time.sleep(0.08)
        assert shm_mgr.sweep_expired() == 1
        assert shm_mgr.accounting() == (0, 0)
    finally:
        shm_mgr.close()

    # 3. CUDA IPC registry: handle validation, refcounting, owner check, quota, release callbacks.
    ipc_reg = CudaIpcRegistry(
        session_quota_bytes=4096,
        host_quota_bytes=8192,
        default_ttl_ms=5000,
    )
    released_flags: list[int] = []
    valid_loc = pb.common_pb2.CudaIpcLocation(
        device=0,
        mem_handle=b"\x11" * 64,
        offset=0,
        size=2048,
        event_handle=b"\x22" * 64,
    )
    tok = ipc_reg.register_export(
        session_id=5,
        loc=valid_loc,
        handle=77,
        on_release=lambda: released_flags.append(1),
    )
    assert ipc_reg.accounting() == (2048, 1)
    assert ipc_reg.retain(5, tok) == 2
    with pytest.raises(PermissionError):
        ipc_reg.release(999, tok)
    assert not ipc_reg.release(5, tok)
    assert released_flags == []
    assert ipc_reg.release(5, tok)
    assert released_flags == [1]
    assert ipc_reg.accounting() == (0, 0)

    # Refcount>1 delays on_release until final release() even if release_handles/sweep runs first.
    delayed_flags: list[int] = []
    tok2 = ipc_reg.register_export(
        session_id=6,
        loc=valid_loc,
        handle=88,
        on_release=lambda: delayed_flags.append(1),
    )
    assert ipc_reg.retain(6, tok2) == 2
    assert ipc_reg.release_handles(6, [88]) == 1
    assert delayed_flags == []
    assert ipc_reg.release(6, tok2)
    assert delayed_flags == [1]

    # Quota overflow still fires on_release for expired entries evicted before raising MemoryError.
    exp_flags: list[int] = []
    ipc_reg.register_export(
        session_id=7,
        loc=valid_loc,
        handle=89,
        ttl_ms=30,
        on_release=lambda: exp_flags.append(1),
    )
    time.sleep(0.05)
    oversized_loc = pb.common_pb2.CudaIpcLocation(
        device=0, mem_handle=b"\x33" * 64, offset=0, size=100_000
    )
    with pytest.raises(MemoryError):
        ipc_reg.register_export(session_id=7, loc=oversized_loc, handle=90)
    assert exp_flags == [1]

    # Bad handle length or negative device is rejected.
    with pytest.raises(ValueError):
        ipc_reg.register_export(
            5, pb.common_pb2.CudaIpcLocation(device=-1, mem_handle=b"\x00" * 64, size=128)
        )
    with pytest.raises(ValueError):
        ipc_reg.register_export(
            5, pb.common_pb2.CudaIpcLocation(device=0, mem_handle=b"\x00" * 16, size=128)
        )
    # DirectBlobServiceConfig defaults sanity.
    cfg = DirectBlobServiceConfig()
    assert cfg.ephemeral_admin_ttl_ms > 0
