# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle, health, UDS boundary, ControlService, and drain tests for DirectGrpcServer."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import os
import stat
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, cast

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.grpc.server import (
    DirectGrpcServerConfig,
    build_default_capabilities,
    load_direct_grpc_native_modules,
)

if TYPE_CHECKING:
    import grpc.aio

    class _AsyncHealthStub(health_pb2_grpc.HealthStub):
        Check: grpc.aio.UnaryUnaryMultiCallable[
            health_pb2.HealthCheckRequest, health_pb2.HealthCheckResponse
        ]
else:
    _AsyncHealthStub = health_pb2_grpc.HealthStub

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    async def done_writing(self) -> None: ...
    def cancel(self) -> bool: ...


def _open_msg(label: str, *, want_iteration_stats: bool = False) -> pb.session_pb2.ClientMessage:
    return pb.session_pb2.ClientMessage(
        open=pb.session_pb2.SessionOpen(
            version=pb.common_pb2.ProtocolVersion(major=1, minor=4),
            frontend_label=label,
            want=pb.session_pb2.SessionPreferences(want_iteration_stats=want_iteration_stats),
        )
    )


def _make_req(handle: int, *, request_id: str = "") -> pb.request_pb2.Request:
    return pb.request_pb2.Request(
        handle=handle,
        request_id=request_id,
        prompt_tokens=[1, 2],
        stop=pb.request_pb2.StopParams(end_id=2),
    )


async def _open_accepted_stream(
    stub: grpc_stubs.SessionServiceStub, label: str, *, want_iteration_stats: bool = False
) -> tuple[_AsyncBidiStream, pb.session_pb2.SessionAccepted]:
    stream = cast(_AsyncBidiStream, stub.Stream())
    await stream.write(_open_msg(label, want_iteration_stats=want_iteration_stats))
    acc = await asyncio.wait_for(stream.read(), timeout=5.0)
    assert acc.WhichOneof("payload") == "accepted"
    return stream, acc.accepted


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
        "unix://tmp/x.sock",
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

    # Relative unix:// form must be rejected regardless of allow_non_loopback_tcp.
    for allow_tcp in (False, True):
        cfg_rel = svc_mod.DirectServerConfig()
        cfg_rel.bind_address = "unix://tmp/x.sock"
        cfg_rel.allow_non_loopback_tcp = allow_tcp
        with pytest.raises(ValueError) as exc_rel:
            svc_mod.DirectGrpcServer(cfg_rel)
        msg = str(exc_rel.value)
        assert "unix:///" in msg and "unix:" in msg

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


def test_direct_server_config_validation_and_field_parity(svc_mod: ModuleType) -> None:
    """Verify DirectGrpcServer validates config in ctor and matches Python config fields/defaults."""
    native_default = svc_mod.DirectServerConfig()
    assert native_default.ingress_ring_capacity == 8192
    assert native_default.egress_ring_capacity == 8192
    assert native_default.session_soft_unconsumed_bytes == 16 * 1024 * 1024
    assert native_default.session_hard_unconsumed_bytes == 64 * 1024 * 1024
    assert native_default.max_concurrent_control_rpcs == 64
    assert native_default.control_rpc_timeout_ms == 5000

    py_only_fields = {
        "runtime_config",
        "blob_service_config",
        "control_handler_config",
        "disagg_config",
    }
    py_field_names = {
        ("bind_address" if f.name == "endpoint" else f.name)
        for f in dataclasses.fields(DirectGrpcServerConfig)
        if f.name not in py_only_fields
    }
    native_field_names = {
        name
        for name in dir(svc_mod.DirectServerConfig)
        if not name.startswith("_") and not callable(getattr(native_default, name))
    }
    assert py_field_names == native_field_names

    py_default = DirectGrpcServerConfig()
    assert py_default.ingress_ring_capacity is None
    assert py_default.egress_ring_capacity is None
    assert py_default.session_soft_unconsumed_bytes is None
    assert py_default.session_hard_unconsumed_bytes is None

    # max_inflight_requests == 0 means unlimited and must remain valid.
    cfg_unlimited = svc_mod.DirectServerConfig()
    cfg_unlimited.max_inflight_requests = 0
    _ = svc_mod.DirectGrpcServer(cfg_unlimited)

    invalid_mutations: tuple[tuple[str, int], ...] = (
        ("ingress_ring_capacity", 1),
        ("ingress_ring_capacity", 3),
        ("egress_ring_capacity", 0),
        ("egress_ring_capacity", 10000),
        ("session_soft_unconsumed_bytes", 0),
        ("max_frame_bytes", 0),
        ("max_rows_per_frame", 0),
        ("max_submit_batch", 0),
    )
    for attr, bad_val in invalid_mutations:
        bad_cfg = svc_mod.DirectServerConfig()
        setattr(bad_cfg, attr, bad_val)
        with pytest.raises(ValueError, match="."):
            svc_mod.DirectGrpcServer(bad_cfg)

    bad_wm = svc_mod.DirectServerConfig()
    bad_wm.session_soft_unconsumed_bytes = 4096
    bad_wm.session_hard_unconsumed_bytes = 2048
    with pytest.raises(ValueError, match="."):
        svc_mod.DirectGrpcServer(bad_wm)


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
    drain_batch = pb.session_pb2.SubmitBatch(requests=[_make_req(5, request_id="aa")])
    oversize_batch = pb.session_pb2.SubmitBatch(requests=[_make_req(6, request_id="aaa")])
    assert oversize_batch.ByteSize() == drain_batch.ByteSize() + 1

    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.host_build = "test-build-w1"
    cfg.max_submit_bytes = drain_batch.ByteSize()
    srv = svc_mod.DirectGrpcServer(cfg)
    caps = build_default_capabilities(model_name="unit-model", vocab_size=128)
    srv.update_capabilities_bytes(caps.SerializeToString())

    kv_cap = pb.control_pb2.KvCapacityResponse(
        max_blocks=100, tokens_per_block=32, max_tokens=3200, host_blocks=20
    )
    srv.update_kv_capacity_bytes(kv_cap.SerializeToString())

    srv.start()
    try:
        endpoint = srv.bound_address
        assert srv.bound_port > 0
        async with grpc.aio.insecure_channel(endpoint) as ch:
            health_stub = _AsyncHealthStub(ch)
            ctrl_stub = grpc_stubs.ControlServiceStub(ch)
            sess_stub = grpc_stubs.SessionServiceStub(ch)

            # Unpublished GetLoad must leave sampled_at_unix_nanos unset.
            unpub = await ctrl_stub.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=5.0)
            assert not unpub.HasField("sampled_at_unix_nanos")

            load_info = pb.control_pb2.LoadInfo(
                running_requests=3,
                queued_requests=5,
                kv_blocks_used=40,
                kv_blocks_total=100,
                kv_blocks_free=60,
                sampled_at_unix_nanos=123_456_789,
            )
            srv.update_load_info_bytes(load_info.SerializeToString())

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

            # ControlService unary snapshots (zero-GIL), including both executor_loop and adapter.
            ch_resp = await ctrl_stub.Health(pb.control_pb2.HealthRequest(), timeout=5.0)
            assert ch_resp.state == pb.control_pb2.HEALTH_STATE_SERVING
            checks = {c.name: c for c in ch_resp.checks}
            assert checks["executor_loop"].ok and checks["adapter"].ok
            assert checks["executor_loop"].message == "ready"

            info_resp = await ctrl_stub.GetInfo(pb.control_pb2.GetInfoRequest(), timeout=5.0)
            assert info_resp.capabilities.model.name == "unit-model"
            assert info_resp.server.host_build == "test-build-w1"

            load_resp = await ctrl_stub.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=5.0)
            assert (load_resp.running_requests, load_resp.queued_requests) == (3, 5)
            assert load_resp.kv_blocks_free == 60
            assert load_resp.HasField("sampled_at_unix_nanos")
            assert load_resp.sampled_at_unix_nanos == 123_456_789

            kv_resp = await ctrl_stub.GetKvCapacity(
                pb.control_pb2.GetKvCapacityRequest(), timeout=5.0
            )
            assert (kv_resp.max_blocks, kv_resp.tokens_per_block, kv_resp.max_tokens) == (
                100,
                32,
                3200,
            )

            # Open two sessions before draining: one tests exact max_submit_bytes, one ByteSize()+1.
            stream, _ = await _open_accepted_stream(sess_stub, "lifecycle-1")
            stream_oversize, _ = await _open_accepted_stream(sess_stub, "lifecycle-2")

            srv.enter_draining("draining for test")
            for strm in (stream, stream_oversize):
                notice_msg = await asyncio.wait_for(strm.read(), timeout=5.0)
                assert notice_msg.WhichOneof("payload") == "notice"
                assert notice_msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING

            # SubmitBatch equal to max_submit_bytes passes size check and gets DRAINING ack.
            await stream.write(pb.session_pb2.ClientMessage(submit_batch=drain_batch))
            ack_msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert ack_msg.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_DRAINING

            # SubmitBatch of max_submit_bytes + 1 closes the session with INVALID_ARGUMENT.
            with pytest.raises(grpc.aio.AioRpcError) as exc_big:
                await stream_oversize.write(
                    pb.session_pb2.ClientMessage(submit_batch=oversize_batch)
                )
                await asyncio.wait_for(stream_oversize.read(), timeout=5.0)
            assert exc_big.value.code() in (
                grpc.StatusCode.INVALID_ARGUMENT,
                grpc.StatusCode.CANCELLED,
            )

            # enter_dead() broadcasts ENGINE_DEAD, terminates stream with UNAVAILABLE, and is sticky.
            srv.enter_dead("fatal test")
            dead_msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert dead_msg.WhichOneof("payload") == "notice"
            assert dead_msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
            await stream.done_writing()
            with pytest.raises(grpc.aio.AioRpcError) as exc_dead:
                await asyncio.wait_for(stream.read(), timeout=5.0)
            assert exc_dead.value.code() == grpc.StatusCode.UNAVAILABLE

            srv.set_health_state(svc_mod.ServerHealthState.SERVING, "cannot recover")
            srv.enter_draining("cannot overwrite dead")
            assert srv.health_state == svc_mod.ServerHealthState.DEAD
            for svc_name in ("liveness", "readiness"):
                h_dead = await health_stub.Check(
                    health_pb2.HealthCheckRequest(service=svc_name), timeout=5.0
                )
                assert h_dead.status == health_pb2.HealthCheckResponse.NOT_SERVING
            ch_dead = await ctrl_stub.Health(pb.control_pb2.HealthRequest(), timeout=5.0)
            assert ch_dead.state == pb.control_pb2.HEALTH_STATE_DEAD
            dead_checks = {c.name: c for c in ch_dead.checks}
            assert "fatal test" in dead_checks["executor_loop"].message
            assert not dead_checks["adapter"].ok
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
            s1, _ = await _open_accepted_stream(stub, "slot-1")

            s2 = stub.Stream()
            with pytest.raises(grpc.aio.AioRpcError) as exc_cap:
                await s2.write(_open_msg("slot-2"))
                await asyncio.wait_for(s2.read(), timeout=3.0)
            assert exc_cap.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

            await s1.done_writing()
            deadline = time.monotonic() + 3.0
            while srv.active_session_count > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert srv.active_session_count == 0

            s3 = stub.Stream()
            with pytest.raises(grpc.aio.AioRpcError) as exc_to:
                await asyncio.wait_for(s3.read(), timeout=3.0)
            assert exc_to.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_large_duplicate_cancel_batch_keeps_session_open(svc_mod: ModuleType) -> None:
    """CancelBatch larger than 256 with duplicate handles must dedup and keep the session open."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.max_inflight_requests = 0
    cfg.max_submit_batch = 256
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING, "ready")
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stream, _ = await _open_accepted_stream(
                grpc_stubs.SessionServiceStub(ch), "cancel-burst"
            )
            for start, end in ((1, 201), (201, 301)):
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[_make_req(h) for h in range(start, end)]
                        )
                    )
                )
                ack = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected

            dup_cancels = [
                pb.session_pb2.CancelItem(
                    handle=h, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                )
                for h in list(range(1, 301)) * 2
            ]
            await stream.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(cancels=dup_cancels)
                )
            )
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[_make_req(301)])
                )
            )
            ack_after = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert (
                ack_after.WhichOneof("payload") == "submit_ack"
                and not ack_after.submit_ack.rejected
            )
            assert len(srv.poll_cancel_events()) == 300
            await stream.done_writing()
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_enter_dead_flushes_pending_outbox_rows_before_notice(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """enter_dead() must write pending outbox rows before ENGINE_DEAD notice and UNAVAILABLE."""
    rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    srv = sm.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING, "ready")
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stream, acc = await _open_accepted_stream(
                grpc_stubs.SessionServiceStub(ch), "dead-flush"
            )
            sid = int(acc.session_id)
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[_make_req(1)])
                )
            )
            ack = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected

            ob = srv.get_session_outbox(sid)
            assert ob is not None
            err_extra = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                    retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
                    message="fatal crash",
                    engine_fatal=True,
                )
            )
            row = rm.StepRow(
                handle=1,
                tokens=[],
                finish_reason=int(pb.common_pb2.FINISH_REASON_ERROR),
                row_flags=(
                    rm.ROW_FLAG_FIRST_ROW
                    | rm.ROW_FLAG_SEQ_FINAL
                    | rm.ROW_FLAG_REQUEST_DONE
                    | rm.ROW_FLAG_HAS_EXTRA
                ),
                row_extra=err_extra.SerializeToString(),
            )
            assert ob.push_step_rows([row], step_seq=1) == (1, rm.PushStatus.OK)
            srv.enter_dead("fatal crash")

            first = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert first.WhichOneof("payload") == "frame"
            decoded = wire_codec.decode_frame(first.frame)
            assert len(decoded) == 1 and decoded[0].handle == 1

            second = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert second.WhichOneof("payload") == "notice"
            assert second.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD

            await stream.done_writing()
            with pytest.raises(grpc.aio.AioRpcError) as exc_dead:
                await asyncio.wait_for(stream.read(), timeout=5.0)
            assert exc_dead.value.code() == grpc.StatusCode.UNAVAILABLE
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_egress_burst_past_ring_capacity_survives_until_stall_limit(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Pushing more rows than egress_ring_capacity while a write is held survives until stall."""
    rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.egress_ring_capacity = 16
    cfg.max_rows_per_frame = 4
    cfg.max_frame_bytes = 128 * 1024
    cfg.merge_unconsumed_bytes = 64 * 1024
    cfg.session_soft_unconsumed_bytes = 1024 * 1024
    cfg.session_hard_unconsumed_bytes = 4 * 1024 * 1024
    cfg.session_stall_timeout_ms = 400
    srv = sm.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING, "ready")
    try:
        opts = [("grpc.http2.bdp_probe", 0), ("grpc.http2.lookahead_bytes", 65536)]
        async with grpc.aio.insecure_channel(srv.bound_address, options=opts) as ch:
            stream, acc = await _open_accepted_stream(
                grpc_stubs.SessionServiceStub(ch), "burst-stall"
            )
            sid = int(acc.session_id)
            srv.poll_session_events()
            ob = srv.get_session_outbox(sid)
            assert ob is not None
            payload = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(message="x" * 16000)
            ).SerializeToString()

            for batch_idx in range(10):
                rows = [
                    rm.StepRow(
                        handle=batch_idx * 4 + off + 1,
                        tokens=[1],
                        row_flags=rm.ROW_FLAG_FIRST_ROW | rm.ROW_FLAG_HAS_EXTRA,
                        row_extra=payload,
                    )
                    for off in range(4)
                ]
                assert ob.push_step_rows(rows, step_seq=batch_idx + 1) == (4, rm.PushStatus.OK)
                srv.notify_session_egress(sid)
            assert srv.active_session_count == 1

            closed_reason: str | None = None
            deadline = time.monotonic() + 5.0
            while closed_reason is None and time.monotonic() < deadline:
                for ev in srv.poll_session_events():
                    if ev.kind == sm.SessionEventKind.CLOSED and int(ev.session_id) == sid:
                        closed_reason = ev.close_reason
                        break
                if closed_reason is None:
                    await asyncio.sleep(0.02)
            assert closed_reason is not None
            assert "slow consumer" in closed_reason.lower() or "stall" in closed_reason.lower()
            stream.cancel()
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_slow_consumer_close_ignored_during_graceful_finish_and_idle_cancel_batch(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """close_session_slow_consumer must not abort a gracefully finishing session; idle CancelBatch is O(1)."""
    rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    srv = sm.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING, "ready")
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stub = grpc_stubs.SessionServiceStub(ch)
            stream, acc = await _open_accepted_stream(stub, "graceful-guard")
            sid = int(acc.session_id)

            # Large CancelBatch on an idle session (zero active handles) must not stall or close.
            await stream.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(
                        cancels=[
                            pb.session_pb2.CancelItem(
                                handle=h, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                            )
                            for h in range(1, 5000)
                        ]
                    )
                )
            )
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[_make_req(1)])
                )
            )
            ack = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected
            assert srv.poll_cancel_events() == []

            # Queue a terminal row, transition to DEAD (graceful close after notice), and immediately
            # invoke close_session_slow_consumer: both the frame and ENGINE_DEAD notice must still arrive.
            ob = srv.get_session_outbox(sid)
            assert ob is not None
            row = rm.StepRow(
                handle=1,
                tokens=[7],
                finish_reason=int(pb.common_pb2.FINISH_REASON_ERROR),
                row_flags=rm.ROW_FLAG_FIRST_ROW | rm.ROW_FLAG_SEQ_FINAL | rm.ROW_FLAG_REQUEST_DONE,
            )
            assert ob.push_step_rows([row], step_seq=1) == (1, rm.PushStatus.OK)
            srv.enter_dead("fatal engine crash")
            srv.close_session_slow_consumer(sid, "spurious closed outbox")

            seen_frame = False
            seen_dead_notice = False
            terminal_code: grpc.StatusCode | None = None
            grpc_aio_eof = getattr(grpc.aio, "EOF", None)
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                    if msg is grpc_aio_eof:
                        break
                    kind = msg.WhichOneof("payload")
                    if kind == "frame" and msg.frame.n_rows > 0:
                        seen_frame = True
                    elif (
                        kind == "notice"
                        and msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    ):
                        seen_dead_notice = True
            except grpc.aio.AioRpcError as exc:
                terminal_code = exc.code()
            assert seen_frame and seen_dead_notice
            assert terminal_code == grpc.StatusCode.UNAVAILABLE
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_set_health_state_guarded_after_stop_and_ingress_full_phase_retry_scope(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify stop() health guard, ingress-full phase retry_scope, and cancel during drain."""
    _rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.ingress_ring_capacity = 2
    srv = sm.DirectGrpcServer(cfg)
    caps = build_default_capabilities(vocab_size=128)
    caps.disagg.transfer_backend = "NIXL"
    del caps.disagg.phases[:]
    caps.disagg.phases.extend(
        [
            pb.common_pb2.PHASE_AGGREGATED,
            pb.common_pb2.PHASE_CONTEXT_ONLY,
            pb.common_pb2.PHASE_GENERATION_ONLY,
        ]
    )
    srv.update_capabilities_bytes(caps.SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stub = grpc_stubs.SessionServiceStub(ch)
            stream = cast(_AsyncBidiStream, stub.Stream())
            await stream.write(_open_msg("phase-retry-scope"))
            acc = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert acc.WhichOneof("payload") == "accepted"

            # Fill the 2-slot ingress ring without draining it.
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[_make_req(1), _make_req(2)])
                )
            )
            ack1 = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack1.WhichOneof("payload") == "submit_ack" and not ack1.submit_ack.rejected

            # Next batch hits ingress ring full; each phase must receive its protocol retry_scope.
            r_agg = _make_req(10)
            r_ctx = _make_req(11)
            r_ctx.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
            r_ctx.disagg.request_id = 1001
            r_ctx.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
            r_gen = _make_req(12)
            r_gen.phase = pb.common_pb2.PHASE_GENERATION_ONLY
            r_gen.disagg.request_id = 1002
            r_gen.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
            gen_digest = sm.compute_request_digest_v1_bytes(r_gen.SerializeToString())
            gen_kv = pb.disagg_pb2.KvHandoff(
                disagg_request_id=1002,
                ctx_instance_id="ctx-0",
                ctx_endpoint="127.0.0.1:9000",
                transfer_backend="NIXL",
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                first_gen_tokens=[42],
                request_digest=gen_digest,
                digest_version=1,
                expires_after_ms=30000,
                effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=4),
            )
            r_gen.disagg.handoff.handoff_bytes = gen_kv.SerializeToString()
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[r_agg, r_ctx, r_gen])
                )
            )
            ack2 = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack2.WhichOneof("payload") == "submit_ack"
            by_h = {item.handle: item.error for item in ack2.submit_ack.rejected}
            assert set(by_h) == {10, 11, 12}
            assert by_h[10].code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert by_h[10].retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
            assert by_h[11].code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert by_h[11].retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
            assert by_h[12].code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert by_h[12].retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL

            srv.enter_draining("draining")
            stream.cancel()
    finally:
        srv.stop(500)

    # Late set_health_state(SERVING) after stop() must not revert health state; DEAD remains sticky.
    assert srv.health_state == sm.ServerHealthState.NOT_SERVING
    srv.set_health_state(sm.ServerHealthState.SERVING)
    assert srv.health_state == sm.ServerHealthState.NOT_SERVING
    srv.set_health_state(sm.ServerHealthState.DEAD, "late fatal")
    assert srv.health_state == sm.ServerHealthState.DEAD
    srv.set_health_state(sm.ServerHealthState.SERVING)
    assert srv.health_state == sm.ServerHealthState.DEAD


@pytest.mark.asyncio
async def test_cancel_during_finishing_drain_forces_immediate_close(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Peer cancel while finishing=true (enter_dead with blocked outbox) must close immediately."""
    rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.egress_ring_capacity = 16
    cfg.max_rows_per_frame = 4
    cfg.max_frame_bytes = 128 * 1024
    cfg.merge_unconsumed_bytes = 64 * 1024
    cfg.session_soft_unconsumed_bytes = 1024 * 1024
    cfg.session_hard_unconsumed_bytes = 4 * 1024 * 1024
    cfg.session_stall_timeout_ms = 5000
    srv = sm.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING)
    try:
        opts = [("grpc.http2.bdp_probe", 0), ("grpc.http2.lookahead_bytes", 65536)]
        async with grpc.aio.insecure_channel(srv.bound_address, options=opts) as ch:
            stream, acc = await _open_accepted_stream(
                grpc_stubs.SessionServiceStub(ch), "cancel-during-finishing"
            )
            sid = int(acc.session_id)
            srv.poll_session_events()

            # Fill HTTP/2 flow control with unread frames so enter_dead() stalls in finishing=true.
            ob = srv.get_session_outbox(sid)
            assert ob is not None
            payload = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(message="x" * 16000)
            ).SerializeToString()
            for batch_idx in range(10):
                rows = [
                    rm.StepRow(
                        handle=batch_idx * 4 + off + 1,
                        tokens=[7, 8],
                        row_flags=rm.ROW_FLAG_FIRST_ROW | rm.ROW_FLAG_HAS_EXTRA,
                        row_extra=payload,
                    )
                    for off in range(4)
                ]
                assert ob.push_step_rows(rows, step_seq=batch_idx + 1) == (4, rm.PushStatus.OK)
                srv.notify_session_egress(sid)

            srv.enter_dead("dead during blocked outbox")
            await asyncio.sleep(0.05)
            assert srv.get_session_outbox(sid) is not None
            assert srv.active_session_count == 1

            # OnCancel() must set forceImmediateClose=true even when finishing=true so the session
            # tears down promptly instead of waiting for stop().
            stream.cancel()
            deadline = asyncio.get_running_loop().time() + 2.0
            while srv.get_session_outbox(sid) is not None:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.01)
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_unary_control_unknown_method_truncation_and_oversized_payload_rejected(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """UnaryControlReactor rejects unknown methods before reading and caps control payloads at 4 KiB."""
    _rm, sm = native_mods
    cfg = sm.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    srv = sm.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(sm.ServerHealthState.SERVING)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            long_method = "/trtllm.engine.v1.ControlService/" + ("X" * 300)
            unknown_call = ch.unary_unary(
                long_method,
                request_serializer=lambda x: x,
                response_deserializer=lambda x: x,
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_unknown:
                await unknown_call(b"A" * 16384, timeout=5.0)
            assert exc_unknown.value.code() == grpc.StatusCode.UNIMPLEMENTED
            details = exc_unknown.value.details() or ""
            assert details.endswith("...")
            assert len(details) < 200

            oversized_health = ch.unary_unary(
                "/trtllm.engine.v1.ControlService/Health",
                request_serializer=lambda x: x,
                response_deserializer=lambda x: x,
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_big:
                await oversized_health(b"B" * 4097, timeout=5.0)
            assert exc_big.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "4096" in (exc_big.value.details() or "")
    finally:
        srv.stop(500)


class _RawControlStream(Protocol):
    def cancel(self) -> bool: ...
    async def read(self) -> object: ...


@asynccontextmanager
async def _stalled_control_server(
    svc_mod: ModuleType,
    *,
    control_rpc_timeout_ms: int,
    num_stalled: int = 1,
) -> AsyncIterator[
    tuple[
        grpc_stubs.ControlServiceStub,
        list[tuple[_RawControlStream, asyncio.Task[object]]],
    ]
]:
    """Start a single-slot control server and open HEADERS-only stalled control streams."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.max_concurrent_control_rpcs = 1
    cfg.control_rpc_timeout_ms = control_rpc_timeout_ms
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            await ch.channel_ready()
            # Open control streams sending HEADERS only (no DATA) so StartRead stalls on server.
            raw_health_stream = ch.stream_stream(
                "/trtllm.engine.v1.ControlService/Health",
                request_serializer=lambda x: x,
                response_deserializer=lambda x: x,
            )
            stalled_pairs: list[tuple[_RawControlStream, asyncio.Task[object]]] = []
            for _ in range(num_stalled):
                stalled = cast(_RawControlStream, raw_health_stream())
                reader: asyncio.Task[object] = asyncio.create_task(stalled.read())
                stalled_pairs.append((stalled, reader))
            ctrl = grpc_stubs.ControlServiceStub(ch)
            try:
                yield ctrl, stalled_pairs
            finally:
                for stalled, reader in stalled_pairs:
                    if not reader.done():
                        stalled.cancel()
                        try:
                            await asyncio.wait_for(reader, timeout=2.0)
                        except (
                            asyncio.CancelledError,
                            grpc.aio.AioRpcError,
                            asyncio.TimeoutError,
                        ):
                            pass
    finally:
        srv.stop(500)


async def _wait_for_control_health_serving(
    ctrl: grpc_stubs.ControlServiceStub,
    *,
    timeout_s: float = 3.0,
) -> None:
    """Poll ControlService/Health until the reclaimed concurrency slot accepts a request."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        try:
            resp = await ctrl.Health(pb.control_pb2.HealthRequest(), timeout=1.0)
            assert resp.state == pb.control_pb2.HEALTH_STATE_SERVING
            return
        except grpc.aio.AioRpcError as exc:
            if exc.code() != grpc.StatusCode.RESOURCE_EXHAUSTED:
                raise
        await asyncio.sleep(0.02)
    raise AssertionError("expected control slot to be freed within recovery timeout")


@pytest.mark.asyncio
async def test_unary_control_concurrency_cap_enforced(svc_mod: ModuleType) -> None:
    """Stalled control stream holds the single concurrency slot and triggers RESOURCE_EXHAUSTED."""
    async with _stalled_control_server(svc_mod, control_rpc_timeout_ms=10000, num_stalled=2) as (
        ctrl,
        stalled_pairs,
    ):
        # Neither HEADERS-only stream finishes on its own for 10 s, so whichever arrives first
        # holds the single slot and the second deterministically fails with RESOURCE_EXHAUSTED.
        task_to_stream = {reader: stream for stream, reader in stalled_pairs}
        done, pending = await asyncio.wait(
            list(task_to_stream),
            timeout=5.0,
            return_when=asyncio.FIRST_COMPLETED,
        )
        assert len(done) == 1 and len(pending) == 1
        loser_task = next(iter(done))
        winner_task = next(iter(pending))
        with pytest.raises(grpc.aio.AioRpcError) as exc_loser:
            await loser_task
        assert exc_loser.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

        with pytest.raises(grpc.aio.AioRpcError) as exc_health:
            await ctrl.Health(pb.control_pb2.HealthRequest(), timeout=1.0)
        assert exc_health.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

        task_to_stream[winner_task].cancel()
        with pytest.raises((asyncio.CancelledError, grpc.aio.AioRpcError)):
            await asyncio.wait_for(winner_task, timeout=2.0)

        await _wait_for_control_health_serving(ctrl)


@pytest.mark.asyncio
async def test_unary_control_watchdog_timeout_reclaims_slot(svc_mod: ModuleType) -> None:
    """Watchdog cancels a stalled control stream and frees its concurrency slot."""
    async with _stalled_control_server(svc_mod, control_rpc_timeout_ms=300) as (
        ctrl,
        stalled_pairs,
    ):
        (_stalled, stalled_reader) = stalled_pairs[0]
        with pytest.raises(grpc.aio.AioRpcError) as exc_stalled:
            await asyncio.wait_for(stalled_reader, timeout=3.0)
        assert exc_stalled.value.code() == grpc.StatusCode.CANCELLED

        await _wait_for_control_health_serving(ctrl)


async def _wait_for_count(
    getter: Callable[[], int],
    expected: int,
    *,
    timeout_s: float = 3.0,
    label: str = "count",
) -> None:
    """Poll ``getter()`` until it reaches ``expected`` or fail on deadline."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while getter() != expected:
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"timed out waiting for {label} == {expected} (got {getter()})")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_iteration_stats_queue_bounded_and_kv_stream_churn_preserves_open(
    svc_mod: ModuleType,
) -> None:
    """Slow stats subscribers drop oldest stats past cap; KV stream churn coalesces without evicting OPENED."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING)
    bridge = srv.control_bridge()
    bridge.set_handler_active(True)
    try:
        opts = [("grpc.http2.bdp_probe", 0), ("grpc.http2.lookahead_bytes", 65536)]
        async with grpc.aio.insecure_channel(srv.bound_address, options=opts) as ch:
            sess_stub = grpc_stubs.SessionServiceStub(ch)
            stream, acc = await _open_accepted_stream(
                sess_stub, "stats-bounded", want_iteration_stats=True
            )

            # Push 200 large stats without reading; bounded queue retains latest <= 64 + in-flight.
            pad = b'{"p":"' + (b"x" * 4096) + b'"}'
            for idx in range(1, 201):
                st = pb.stats_pb2.IterationStats(iter=idx, native_extra_json=pad)
                assert srv.push_iteration_stats_bytes(st.SerializeToString()) == int(acc.session_id)

            seen_iters: list[int] = []
            deadline = asyncio.get_running_loop().time() + 5.0
            while not seen_iters or seen_iters[-1] != 200:
                remaining = deadline - asyncio.get_running_loop().time()
                assert remaining > 0.0, (
                    f"timed out waiting for iter=200 (saw {len(seen_iters)} stats, "
                    f"last={seen_iters[-1] if seen_iters else None})"
                )
                msg = await asyncio.wait_for(stream.read(), timeout=remaining)
                if msg.WhichOneof("payload") == "iteration_stats":
                    seen_iters.append(int(msg.iteration_stats.iter))
            assert len(seen_iters) < 200
            assert seen_iters[-64:] == list(range(137, 201))
            stream.cancel()

            # Active KV stream A opens; repeated unpolled open/cancel churn coalesces in-place
            # so A's OPENED event is never evicted and the lifecycle queue stays compact.
            ctrl = grpc_stubs.ControlServiceStub(ch)
            sub_a = ctrl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest())
            await _wait_for_count(
                lambda: int(bridge.active_kv_stream_count), 1, label="active_kv_stream_count"
            )
            for _ in range(30):
                tmp = ctrl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest())
                await _wait_for_count(
                    lambda: int(bridge.active_kv_stream_count), 2, label="active_kv_stream_count"
                )
                tmp.cancel()
                await _wait_for_count(
                    lambda: int(bridge.active_kv_stream_count), 1, label="active_kv_stream_count"
                )
            events = bridge.poll_kv_stream_events()
            assert len(events) == 1 and events[0].kind == svc_mod.KvStreamEventKind.OPENED
            sub_a.cancel()
            await _wait_for_count(
                lambda: int(bridge.active_kv_stream_count), 0, label="active_kv_stream_count"
            )
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_deferred_health_probe_returns_resource_exhausted_when_control_bridge_full(
    svc_mod: ModuleType,
) -> None:
    """Health(probe=true) surfaces RESOURCE_EXHAUSTED (not UNIMPLEMENTED) when ControlDispatchBridge is full."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.max_concurrent_control_rpcs = 2
    cfg.control_rpc_timeout_ms = 10000
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING)
    bridge = srv.control_bridge()
    bridge.set_handler_active(True)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            await ch.channel_ready()
            ctrl = grpc_stubs.ControlServiceStub(ch)

            async def _run_kv() -> object:
                return await ctrl.GetKvEvents(
                    pb.control_pb2.GetKvEventsRequest(max_count=1), timeout=5.0
                )

            kv_tasks: list[asyncio.Task[object]] = [
                asyncio.create_task(_run_kv()) for _ in range(2)
            ]
            try:
                await _wait_for_count(
                    lambda: int(bridge.pending_unary_call_count),
                    2,
                    label="pending_unary_call_count",
                )
                with pytest.raises(grpc.aio.AioRpcError) as exc_probe:
                    await ctrl.Health(pb.control_pb2.HealthRequest(probe=True), timeout=2.0)
                assert exc_probe.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            finally:
                for task in kv_tasks:
                    task.cancel()
                for task in kv_tasks:
                    try:
                        await asyncio.wait_for(task, timeout=2.0)
                    except (asyncio.CancelledError, grpc.aio.AioRpcError, asyncio.TimeoutError):
                        pass
            await _wait_for_count(
                lambda: int(bridge.pending_unary_call_count),
                0,
                label="pending_unary_call_count",
            )
    finally:
        srv.stop(500)


@pytest.mark.asyncio
async def test_deferred_health_probe_cancel_clears_pending_unary_call(
    svc_mod: ModuleType,
) -> None:
    """Deadline-expired or cancelled Health(probe=true) calls leave zero pending bridge entries."""
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    cfg.max_concurrent_control_rpcs = 4
    cfg.control_rpc_timeout_ms = 10000
    srv = svc_mod.DirectGrpcServer(cfg)
    srv.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    srv.start()
    srv.set_health_state(svc_mod.ServerHealthState.SERVING)
    bridge = srv.control_bridge()
    bridge.set_handler_active(True)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            await ch.channel_ready()
            ctrl = grpc_stubs.ControlServiceStub(ch)

            with pytest.raises(grpc.aio.AioRpcError) as exc_dl:
                await ctrl.Health(pb.control_pb2.HealthRequest(probe=True), timeout=0.02)
            assert exc_dl.value.code() in (
                grpc.StatusCode.DEADLINE_EXCEEDED,
                grpc.StatusCode.CANCELLED,
            )
            await _wait_for_count(
                lambda: int(bridge.pending_unary_call_count),
                0,
                label="pending_unary_call_count",
            )

            async def _run_probe() -> object:
                return await ctrl.Health(pb.control_pb2.HealthRequest(probe=True), timeout=5.0)

            queued_probe: asyncio.Task[object] = asyncio.create_task(_run_probe())
            try:
                await _wait_for_count(
                    lambda: int(bridge.pending_unary_call_count),
                    1,
                    label="pending_unary_call_count",
                )
            finally:
                queued_probe.cancel()
                try:
                    await asyncio.wait_for(queued_probe, timeout=2.0)
                except (asyncio.CancelledError, grpc.aio.AioRpcError):
                    pass

            for _ in range(5):
                racy_probe: asyncio.Task[object] = asyncio.create_task(_run_probe())
                await asyncio.sleep(0.002)
                racy_probe.cancel()
                try:
                    await asyncio.wait_for(racy_probe, timeout=2.0)
                except (asyncio.CancelledError, grpc.aio.AioRpcError):
                    pass

            await _wait_for_count(
                lambda: int(bridge.pending_unary_call_count),
                0,
                label="pending_unary_call_count",
            )
    finally:
        srv.stop(500)
