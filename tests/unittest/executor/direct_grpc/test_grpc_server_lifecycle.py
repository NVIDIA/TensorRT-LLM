# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle, health, UDS boundary, ControlService, and drain tests for DirectGrpcServer."""

from __future__ import annotations

import asyncio
import importlib
import os
import stat
import tempfile
import time
from pathlib import Path
from types import ModuleType

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.executor.grpc.server import (
    build_default_capabilities,
    load_direct_grpc_native_modules,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@pytest.fixture(scope="module")
def svc_mod() -> ModuleType:
    for name in (
        "tensorrt_llm.bindings.internal._direct_engine_service",
        "direct_engine_service_standalone",
    ):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            pass
    pytest.skip("neither _direct_engine_service nor direct_engine_service_standalone imports")
    raise AssertionError("unreachable")


def test_endpoint_boundary_policy_and_uds_permissions(svc_mod: ModuleType) -> None:
    for ok_ep in (
        "127.0.0.1:0",
        "127.0.0.1:50051",
        "[::1]:0",
        "localhost:50051",
        "unix:///tmp/direct_test.sock",
        "unix:/tmp/direct_test.sock",
    ):
        assert svc_mod.is_loopback_or_uds_endpoint(ok_ep), ok_ep

    for bad_ep in (
        "0.0.0.0:50051",
        "10.1.2.3:50051",
        "[::]:50051",
        "example.com:50051",
        "unix-abstract:direct_test",
        "unix://",
        "127.0.0.1:abc",
        "127.0.0.1:50051,0.0.0.0:50052",
        "",
    ):
        assert not svc_mod.is_loopback_or_uds_endpoint(bad_ep), bad_ep
        cfg = svc_mod.DirectServerConfig()
        cfg.bind_address = bad_ep
        cfg.allow_non_loopback_tcp = False
        with pytest.raises(ValueError):
            svc_mod.DirectGrpcServer(cfg)

    with tempfile.TemporaryDirectory(prefix="dg_uds_") as tmpdir:
        sock_path = Path(tmpdir) / "engine.sock"
        cfg = svc_mod.DirectServerConfig()
        cfg.bind_address = f"unix://{sock_path}"
        srv = svc_mod.DirectGrpcServer(cfg)
        srv.start()
        try:
            assert sock_path.exists()
            mode = stat.S_IMODE(os.stat(sock_path).st_mode)
            assert mode == 0o600
        finally:
            srv.stop(500)


def test_missing_native_extension_fails_hard_without_zmq_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted: list[str] = []

    def _boom(name: str) -> object:
        attempted.append(name)
        raise ImportError(f"missing {name}")

    monkeypatch.setattr(importlib, "import_module", _boom)
    with pytest.raises(RuntimeError, match="TRTLLM_ENABLE_ENGINE_GRPC=ON"):
        load_direct_grpc_native_modules()
    assert attempted == ["tensorrt_llm.bindings.internal._direct_ring"]
    assert not any("zmq" in mod for mod in attempted)


@pytest.mark.asyncio
async def test_health_control_service_and_drain_dead_lifecycle(svc_mod: ModuleType) -> None:
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.host_build = "test-build-w1"
    srv = svc_mod.DirectGrpcServer(cfg)
    caps = build_default_capabilities(model_name="unit-model", vocab_size=128)
    srv.update_capabilities_bytes(caps.SerializeToString())

    snap = svc_mod.LoadSnapshot()
    snap.running_requests = 3
    snap.queued_requests = 5
    snap.kv_blocks_used = 40
    snap.kv_blocks_total = 100
    snap.has_kv_blocks_free = True
    snap.kv_blocks_free = 60
    srv.update_load_snapshot(snap)

    kv_cap = pb.control_pb2.KvCapacityResponse(
        max_blocks=100,
        tokens_per_block=32,
        max_tokens=3200,
        host_blocks=20,
        kv_events_enabled=False,
    )
    srv.update_kv_capacity_bytes(kv_cap.SerializeToString())

    srv.start()
    try:
        endpoint = srv.bound_address
        assert srv.bound_port > 0
        async with grpc.aio.insecure_channel(endpoint) as ch:
            health_stub = health_pb2_grpc.HealthStub(ch)
            ctrl_stub = grpc_stubs.ControlServiceStub(ch)
            sess_stub = grpc_stubs.SessionServiceStub(ch)

            # Initially STARTING -> readiness NOT_SERVING, liveness SERVING.
            r_start = await health_stub.Check(
                health_pb2.HealthCheckRequest(service="readiness"), timeout=5.0
            )
            l_start = await health_stub.Check(
                health_pb2.HealthCheckRequest(service="liveness"), timeout=5.0
            )
            assert r_start.status == health_pb2.HealthCheckResponse.NOT_SERVING
            assert l_start.status == health_pb2.HealthCheckResponse.SERVING

            # Transition to SERVING -> readiness SERVING.
            srv.set_health_state(svc_mod.ServerHealthState.SERVING, "ready")
            for svc_name in ("", "liveness", "readiness", "inference"):
                h_resp = await health_stub.Check(
                    health_pb2.HealthCheckRequest(service=svc_name), timeout=5.0
                )
                assert h_resp.status == health_pb2.HealthCheckResponse.SERVING

            # ControlService unary snapshots (zero-GIL).
            ch_resp = await ctrl_stub.Health(pb.control_pb2.HealthRequest(), timeout=5.0)
            assert ch_resp.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(ch_resp.checks) >= 1 and ch_resp.checks[0].message == "ready"

            info_resp = await ctrl_stub.GetInfo(pb.control_pb2.GetInfoRequest(), timeout=5.0)
            assert info_resp.capabilities.model.name == "unit-model"
            assert info_resp.server.host_build == "test-build-w1"

            load_resp = await ctrl_stub.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=5.0)
            assert (load_resp.running_requests, load_resp.queued_requests) == (3, 5)
            assert load_resp.kv_blocks_free == 60

            kv_resp = await ctrl_stub.GetKvCapacity(
                pb.control_pb2.GetKvCapacityRequest(), timeout=5.0
            )
            assert (kv_resp.max_blocks, kv_resp.tokens_per_block, kv_resp.max_tokens) == (
                100,
                32,
                3200,
            )

            # Open a session, then trigger enter_draining() -> receives SessionNotice(DRAINING).
            stream = sess_stub.Stream()
            await stream.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="lifecycle-test",
                    )
                )
            )
            first = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert first.WhichOneof("payload") == "accepted"

            srv.enter_draining("draining for test")
            notice_msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert notice_msg.WhichOneof("payload") == "notice"
            assert notice_msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING

            # New SubmitBatch during draining is rejected with DRAINING.
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[
                            pb.request_pb2.Request(
                                handle=5,
                                prompt_tokens=[1, 2],
                                stop=pb.request_pb2.StopParams(end_id=2),
                            )
                        ]
                    )
                )
            )
            ack_msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert ack_msg.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_DRAINING

            # enter_dead() broadcasts ENGINE_DEAD and terminates stream.
            srv.enter_dead("fatal test")
            dead_msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert dead_msg.WhichOneof("payload") == "notice"
            assert dead_msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
            await stream.done_writing()
            try:
                await asyncio.wait_for(stream.read(), timeout=5.0)
            except grpc.aio.AioRpcError as exc:
                assert exc.code() == grpc.StatusCode.UNAVAILABLE
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_max_sessions_and_handshake_timeout(svc_mod: ModuleType) -> None:
    """Verify max_sessions cap and pre-handshake idle stream eviction."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.max_sessions = 1
    cfg.session_handshake_timeout_ms = 120
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities().SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING, "ready")
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stub = grpc_stubs.SessionServiceStub(ch)
            # 1. Occupy the single session slot with an accepted session.
            s1 = stub.Stream()
            await s1.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="slot-1",
                    )
                )
            )
            acc = await asyncio.wait_for(s1.read(), timeout=5.0)
            assert acc.WhichOneof("payload") == "accepted"

            # 2. A second concurrent stream must be rejected with RESOURCE_EXHAUSTED.
            s2 = stub.Stream()
            await s2.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="slot-2",
                    )
                )
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_cap:
                await asyncio.wait_for(s2.read(), timeout=3.0)
            assert exc_cap.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

            # Release slot 1 and wait briefly for OnDone() unregister.
            await s1.done_writing()
            deadline = time.monotonic() + 3.0
            while srv.active_session_count > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert srv.active_session_count == 0

            # 3. An unauthenticated stream that never sends SessionOpen must be evicted on timeout.
            s3 = stub.Stream()
            with pytest.raises(grpc.aio.AioRpcError) as exc_to:
                await asyncio.wait_for(s3.read(), timeout=3.0)
            assert exc_to.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    finally:
        srv.stop(500)
