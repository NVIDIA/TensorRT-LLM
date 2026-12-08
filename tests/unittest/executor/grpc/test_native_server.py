# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity, GIL-isolation, coalescing, and backpressure tests for the native C++ nanobind gRPC server."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import cast

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc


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
DyingRequestHandle = _local_conftest.DyingRequestHandle
EngineDeadError = _local_conftest.EngineDeadError
FakeLLM = _local_conftest.FakeLLM
FakeOutput = _local_conftest.FakeOutput
FakeRequestHandle = _local_conftest.FakeRequestHandle
FakeResult = _local_conftest.FakeResult
running_server = _local_conftest.running_server
running_server_channel = _local_conftest.running_server_channel

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec  # noqa: E402
from tensorrt_llm.executor.grpc import (  # noqa: E402
    EngineGrpcServer,
    NativeEngineTransport,
    is_native_available,
)
from tensorrt_llm.executor.grpc.blob_store import BlobServiceServicer, BlobStore  # noqa: E402
from tensorrt_llm.executor.grpc.native_server import (  # noqa: E402
    _NativeCppServer,
    _NativeServicerContext,
)
from tensorrt_llm.executor.grpc.session_servicer import (  # noqa: E402
    SessionServiceServicer,
    _SessionState,
)

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.threadleak(enabled=False),
]


def _native_extension_required() -> bool:
    """Return True when the native engine_service extension must be present (no silent skip)."""
    if os.environ.get("TRTLLM_REQUIRE_NATIVE_ENGINE_GRPC") == "1":
        return True
    try:
        return importlib.util.find_spec("tensorrt_llm.bindings.internal") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


_NATIVE_AVAILABLE = is_native_available()
_NATIVE_REQUIRED = _native_extension_required()

_requires_native = pytest.mark.skipif(
    not _NATIVE_AVAILABLE and not _NATIVE_REQUIRED,
    reason="Native nanobind C++ gRPC module (engine_service / _engine_service_native) not built",
)


def test_native_extension_available_when_required() -> None:
    """Fail loudly in wheel/CI jobs if bindings.internal exists without engine_service."""
    if _NATIVE_REQUIRED:
        assert _NATIVE_AVAILABLE, (
            "Native engine_service nanobind extension is required "
            "(TRTLLM_REQUIRE_NATIVE_ENGINE_GRPC=1 or tensorrt_llm.bindings.internal installed) "
            "but load_native_module() returned None"
        )


_TIGHT_HTTP2_CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.http2.bdp_probe", 0),
    ("grpc.http2.lookahead_bytes", 1024),
)

_BAD_PROTOBUF_BYTES = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"


def _require_cpp(srv: EngineGrpcServer) -> _NativeCppServer:
    """Return the non-None C++ native transport handle for a started native server."""
    assert srv.native_transport is not None
    cpp = srv.native_transport._cpp
    assert cpp is not None
    return cpp


def _serialize_frame_message(
    rows: Sequence[wire_codec.FrameRow],
    *,
    frame_seq: int,
    iter_first: int,
    iter_last: int | None = None,
) -> bytes:
    """Encode ``FrameRow`` items into a serialized ``ServerMessage(frame=...)`` payload."""
    frame = wire_codec.encode_frame(
        list(rows),
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_first if iter_last is None else iter_last,
    )
    return pb.session_pb2.ServerMessage(frame=frame).SerializeToString()


async def _open_native_session(
    ch: grpc.aio.Channel,
    *,
    frontend_label: str,
    timeout: float | None = 3.0,
    rpc_timeout: float | None = 30.0,
) -> tuple[grpc.aio.StreamStreamCall, asyncio.Queue[ProtoMessage | None], ProtoMessage]:
    """Open a ``SessionService.Stream``, complete the SessionOpen handshake, and return handles."""
    stub = grpc_stubs.SessionServiceStub(ch)
    out_q: asyncio.Queue[ProtoMessage | None] = asyncio.Queue()

    async def _req_iter() -> AsyncIterator[ProtoMessage]:
        while True:
            item = await out_q.get()
            if item is None:
                return
            yield item

    stream = stub.Stream(_req_iter(), timeout=rpc_timeout)
    await out_q.put(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                frontend_label=frontend_label,
            )
        )
    )
    read_coro = stream.read()
    accepted = await (
        asyncio.wait_for(read_coro, timeout=timeout) if timeout is not None else read_coro
    )
    assert accepted.WhichOneof("payload") == "accepted"
    return stream, out_q, accepted


async def _wait_for(
    predicate: Callable[[], bool],
    *,
    attempts: int = 20,
    delay_s: float = 0.01,
) -> None:
    """Poll ``predicate`` on the event loop until true or ``attempts`` ticks elapse."""
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(delay_s)


async def _run_single_prompt(
    address: str, prompt_tokens: list[int], max_tokens: int = 4
) -> tuple[list[int], int]:
    async with grpc.aio.insecure_channel(address) as ch:
        stream, out_q, _ = await _open_native_session(
            ch, frontend_label="test-native", timeout=5.0, rpc_timeout=30.0
        )

        await out_q.put(
            pb.session_pb2.ClientMessage(
                submit_batch=pb.session_pb2.SubmitBatch(
                    requests=[
                        pb.request_pb2.Request(
                            handle=101,
                            prompt_tokens=prompt_tokens,
                            streaming=True,
                            stop=pb.request_pb2.StopParams(max_tokens=max_tokens, end_id=2),
                        )
                    ],
                )
            )
        )

        tokens: list[int] = []
        finish_reason = 0
        while True:
            msg = await asyncio.wait_for(stream.read(), timeout=10.0)
            if msg == grpc.aio.EOF:
                break
            kind = msg.WhichOneof("payload")
            if kind == "frame":
                rows = wire_codec.decode_frame(msg.frame)
                for row in rows:
                    if row.handle == 101:
                        tokens.extend(row.tokens)
                        if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            finish_reason = row.finish
                            await out_q.put(
                                pb.session_pb2.ClientMessage(
                                    progress=pb.session_pb2.Progress(
                                        consumed_frame_seq=msg.frame.frame_seq
                                    )
                                )
                            )
                            await out_q.put(None)
                            return tokens, finish_reason
                await out_q.put(
                    pb.session_pb2.ClientMessage(
                        progress=pb.session_pb2.Progress(consumed_frame_seq=msg.frame.frame_seq)
                    )
                )
        return tokens, finish_reason


@_requires_native
def test_native_cpp_matches_python_parity() -> None:
    """C++ nanobind gRPC server produces identical outputs and RPC behavior to Python reference."""

    async def _run() -> None:
        steps = [
            FakeResult(
                prompt_token_ids=[1, 2, 3], outputs=[FakeOutput(index=0, token_ids=[11])], iter=1
            ),
            FakeResult(
                prompt_token_ids=[1, 2, 3],
                outputs=[FakeOutput(index=0, token_ids=[11, 12])],
                iter=2,
            ),
            FakeResult(
                prompt_token_ids=[1, 2, 3],
                outputs=[FakeOutput(index=0, token_ids=[11, 12, 13], finish_reason="length")],
                finished=True,
                iter=3,
            ),
        ]

        llm_py = FakeLLM()
        llm_cpp = FakeLLM()
        llm_py.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)
        llm_cpp.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)

        async with (
            running_server(
                llm_py,
                model="parity-model",
                server_impl="python",
                health_check_interval_s=1.0,
                grace=1.0,
            ) as srv_py,
            running_server(
                llm_cpp,
                model="parity-model",
                server_impl="cpp",
                health_check_interval_s=1.0,
                grace=1.0,
            ) as srv_cpp,
        ):
            assert srv_py.server_impl == "python"
            assert srv_cpp.server_impl == "cpp"

            toks_py, fin_py = await _run_single_prompt(srv_py.address, [1, 2, 3], max_tokens=3)
            toks_cpp, fin_cpp = await _run_single_prompt(srv_cpp.address, [1, 2, 3], max_tokens=3)
            assert toks_cpp == toks_py == [11, 12, 13]
            assert fin_cpp == fin_py == pb.common_pb2.FINISH_REASON_LENGTH

            # Verify GetInfo + Health + grpc.health.v1 + BlobService on C++ server.
            async with grpc.aio.insecure_channel(srv_cpp.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                hlth = health_pb2_grpc.HealthStub(ch)
                blob = grpc_stubs.BlobServiceStub(ch)

                info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert info.server.host_build.endswith("-cpp")
                assert info.capabilities.model.name == "parity-model"

                h_std = await hlth.Check(health_pb2.HealthCheckRequest(service="readiness"))
                assert h_std.status == health_pb2.HealthCheckResponse.SERVING

                h_ctl = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h_ctl.state == pb.control_pb2.HEALTH_STATE_SERVING

                await asyncio.sleep(0.05)
                load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert load.sampled_at_unix_nanos > 0

                # Open a real session so BlobService active-session ownership check passes.
                sess_stream, sess_q, sess_accepted = await _open_native_session(
                    ch, frontend_label="parity-blob-session", timeout=5.0, rpc_timeout=30.0
                )
                blob_sid = int(sess_accepted.accepted.session_id)
                try:
                    payload = b"hello-native-cpp-blob-payload" * 1024

                    async def _upload_chunks() -> AsyncIterator[ProtoMessage]:
                        yield pb.control_pb2.UploadBlobRequest(
                            header=pb.control_pb2.UploadBlobHeader(
                                session_id=blob_sid,
                                total_size=len(payload),
                            )
                        )
                        yield pb.control_pb2.UploadBlobRequest(chunk=payload[:4096])
                        yield pb.control_pb2.UploadBlobRequest(chunk=payload[4096:])

                    up_resp = await blob.UploadBlob(_upload_chunks())
                    assert up_resp.blob.blob_id > 0

                    fetched = bytearray()
                    async for chnk in blob.FetchBlob(
                        pb.control_pb2.FetchBlobRequest(
                            session_id=blob_sid, blob_id=up_resp.blob.blob_id
                        )
                    ):
                        fetched.extend(chnk.data)
                    assert bytes(fetched) == payload

                    rel = await blob.ReleaseBlobs(
                        pb.control_pb2.ReleaseBlobsRequest(
                            session_id=blob_sid, blob_ids=[up_resp.blob.blob_id]
                        )
                    )
                    assert rel.released_count == 1
                finally:
                    await sess_q.put(None)
                    sess_stream.cancel()

    asyncio.run(_run())


@_requires_native
def test_native_cpp_health_and_load_bypass_gil() -> None:
    """Verify health and cached GetLoad respond in milliseconds even while the Python GIL is held."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server(
            llm,
            model="gil-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as srv:
            await asyncio.sleep(0.35)
            addr = srv.address

            results: dict[str, int | float] = {}

            def _probe_from_thread() -> None:
                time.sleep(0.05)
                with grpc.insecure_channel(addr) as ch:
                    hlth = health_pb2_grpc.HealthStub(ch)
                    ctl = grpc_stubs.ControlServiceStub(ch)
                    t0 = time.monotonic()
                    r1 = hlth.Check(health_pb2.HealthCheckRequest(service="readiness"), timeout=1.0)
                    t1 = time.monotonic()
                    r2 = ctl.Health(pb.control_pb2.HealthRequest(probe=False), timeout=1.0)
                    t2 = time.monotonic()
                    r3 = ctl.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=1.0)
                    t3 = time.monotonic()
                    results["std_health_status"] = int(r1.status)
                    results["std_health_ms"] = (t1 - t0) * 1000.0
                    results["ctl_health_state"] = int(r2.state)
                    results["ctl_health_ms"] = (t2 - t1) * 1000.0
                    results["load_ts"] = int(r3.sampled_at_unix_nanos)
                    results["load_ms"] = (t3 - t2) * 1000.0

            t = threading.Thread(target=_probe_from_thread)
            t.start()

            deadline = time.monotonic() + 0.40
            acc = 0
            while time.monotonic() < deadline:
                acc += 1
            _ = acc

            t.join(timeout=3.0)
            assert not t.is_alive()
            assert results["std_health_status"] == health_pb2.HealthCheckResponse.SERVING
            assert results["ctl_health_state"] == pb.control_pb2.HEALTH_STATE_SERVING
            assert results["load_ts"] > 0
            assert results["std_health_ms"] < 150.0
            assert results["ctl_health_ms"] < 150.0
            assert results["load_ms"] < 150.0

    asyncio.run(_run())


@_requires_native
def test_native_cpp_getload_counters_visible_immediately_without_sleep() -> None:
    """disagg_counters must sync immediately into the C++ GetLoad snapshot on request acceptance."""

    async def _run() -> None:
        steps = [
            FakeResult(
                prompt_token_ids=[1, 2],
                outputs=[FakeOutput(index=0, token_ids=[11], finish_reason="length")],
                finished=True,
                iter=1,
            ),
        ]
        llm = FakeLLM()
        llm.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)
        async with running_server_channel(
            llm,
            model="counter-sync-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            await asyncio.sleep(0.05)
            ctl = grpc_stubs.ControlServiceStub(ch)
            before = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert before.disagg.accepted_aggregated == 0

            toks, fin = await _run_single_prompt(srv.address, [1, 2], max_tokens=1)
            assert toks == [11]
            assert fin == pb.common_pb2.FINISH_REASON_LENGTH

            after = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert after.disagg.accepted_aggregated == 1

    asyncio.run(_run())


class _FakeNativeMod:
    """Minimal stand-in for the compiled nanobind module to test bridge dispatch logic on CPU."""

    EVT_SESSION_OPENED = 1
    EVT_SESSION_MESSAGE = 2
    EVT_SESSION_CLIENT_EOF = 3
    EVT_SESSION_CANCELLED = 4
    EVT_UNARY_CALL = 5
    EVT_SERVER_STREAM_OPEN = 6
    EVT_CLIENT_STREAM_MSG = 7
    EVT_CLIENT_STREAM_EOF = 8
    EVT_CALL_CANCELLED = 9
    EVT_SESSION_UNSENT_FRAME = 10
    EVT_SERVER_STREAM_WRITABLE = 11

    def __init__(self) -> None:
        self.configured_sessions: list[tuple[int, int, int, int, int, int, int]] = []
        self.sent_session_messages: list[tuple[int, bytes, bool, bool, bool]] = []
        self.finished_sessions: list[tuple[int, int, str]] = []
        self.failed_calls: list[tuple[int, int, str]] = []
        self.replied_unaries: list[tuple[int, bytes]] = []
        self.finished_server_streams: list[tuple[int, int, str]] = []
        self.session_event_responses: list[object] = []
        self.control_event_responses: list[object] = []
        self.health_states: list[tuple[int, str, str, int]] = []
        self.health_executor_ok: list[bool | None] = []
        self.load_snapshots: list[bytes] = []
        self.load_snapshot_refresh_flags: list[bool] = []
        self.init_args: list[tuple[str, int, str, int]] = []
        self.init_extra_channel_args: list[list[tuple[str, int | str]] | None] = []
        self.stop_calls: list[float] = []
        self.lifecycle_log: list[str] = []
        self.send_session_message_result: bool = True
        self.send_server_stream_result: int | bool = 1
        self.reply_unary_result: bool | None = True
        self.send_server_stream_handler: Callable[[int, bytes], int | bool] | None = None
        self.drain_unsent_handler: Callable[[int], list[bytes]] | None = None
        self.on_stop_hook: Callable[[float], None] | None = None

    def NativeEngineGrpcServer(
        self,
        bind: str,
        max_bytes: int,
        affinity: str,
        max_send_bytes: int = -1,
        extra_channel_args: Sequence[tuple[str, int | str]] | None = None,
    ) -> _FakeNativeMod:
        self.init_args.append((bind, max_bytes, affinity, max_send_bytes))
        self.init_extra_channel_args.append(
            list(extra_channel_args) if extra_channel_args is not None else None
        )
        return self

    @property
    def port(self) -> int:
        return 43210

    @property
    def coalesced_frame_count(self) -> int:
        return 7

    def set_health_state(
        self,
        health_state: int,
        message: str = "",
        transfer_backend: str = "",
        active_handoffs: int = 0,
        executor_ok: bool | None = None,
    ) -> None:
        self.health_states.append((health_state, message, transfer_backend, active_handoffs))
        self.health_executor_ok.append(executor_ok)

    def set_load_snapshot(self, data: bytes, refresh_timestamp: bool = True) -> None:
        self.load_snapshots.append(bytes(data))
        self.load_snapshot_refresh_flags.append(bool(refresh_timestamp))

    def configure_session(
        self,
        stream_id: int,
        max_rows_per_frame: int,
        max_frame_bytes: int,
        merge_unconsumed_frames: int,
        merge_unconsumed_bytes: int,
        hard_unconsumed_bytes: int,
        stall_timeout_ms: int,
    ) -> None:
        self.configured_sessions.append(
            (
                stream_id,
                max_rows_per_frame,
                max_frame_bytes,
                merge_unconsumed_frames,
                merge_unconsumed_bytes,
                hard_unconsumed_bytes,
                stall_timeout_ms,
            )
        )

    def take_session_events(self, _timeout: float = 0.2) -> object:
        if not self.session_event_responses:
            return None
        nxt = self.session_event_responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def take_control_events(self, _timeout: float = 0.2) -> object:
        if not self.control_event_responses:
            return None
        nxt = self.control_event_responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def send_session_message(
        self,
        stream_id: int,
        raw: bytes,
        is_frame: bool = False,
        is_notice: bool = False,
        is_dead: bool = False,
    ) -> bool:
        if not self.send_session_message_result:
            return False
        self.sent_session_messages.append((stream_id, bytes(raw), is_frame, is_notice, is_dead))
        if is_notice:
            self.lifecycle_log.append(f"send_notice:{stream_id}")
        else:
            self.lifecycle_log.append(f"send_msg:{stream_id}")
        return True

    def drain_unsent_session_messages(self, stream_id: int) -> list[bytes]:
        if self.drain_unsent_handler is not None:
            return self.drain_unsent_handler(stream_id)
        return []

    def finish_session(self, stream_id: int, code: int, message: str) -> None:
        self.finished_sessions.append((stream_id, code, message))
        self.lifecycle_log.append(f"finish_session:{stream_id}:{code}")

    def fail_call(self, call_id: int, code: int, message: str) -> None:
        self.failed_calls.append((call_id, code, message))

    def reply_unary(self, call_id: int, data: bytes) -> bool | None:
        self.replied_unaries.append((call_id, data))
        return self.reply_unary_result

    def send_server_stream(self, call_id: int, data: bytes) -> int | bool:
        if self.send_server_stream_handler is not None:
            return self.send_server_stream_handler(call_id, bytes(data))
        return self.send_server_stream_result

    def finish_server_stream(self, call_id: int, code: int, message: str) -> None:
        self.finished_server_streams.append((call_id, code, message))

    def stop(self, grace: float = 1.0) -> None:
        if self.on_stop_hook is not None:
            self.on_stop_hook(grace)
        self.stop_calls.append(float(grace))
        self.lifecycle_log.append("cpp_stop")
        return None


class _DummySession:
    """Default no-op SessionService stub for CPU bridge unit tests."""

    async def Stream(
        self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        async for _ in req_iter:
            pass
        if False:
            yield pb.session_pb2.ServerMessage()


class _DummyControl:
    """Default no-op ControlService stub; subclasses override only the RPC under test."""

    async def GetInfo(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.GetInfoResponse()

    async def Health(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.HealthResponse()

    async def GetLoad(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.LoadInfo()

    async def GetKvCapacity(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.KvCapacityResponse()

    async def GetIterationStats(
        self, _req: ProtoMessage, _ctx: _NativeServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.GetIterationStatsResponse()

    async def GetKvEvents(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.stats_pb2.KvEventBatch()

    async def ReleaseHandoffs(
        self, _req: ProtoMessage, _ctx: _NativeServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.ReleaseHandoffsResponse()

    async def GetTransceiverState(
        self, _req: ProtoMessage, _ctx: _NativeServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.GetTransceiverStateResponse()

    async def LoraLoad(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.LoraLoadResponse()

    async def LoraUnload(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.LoraUnloadResponse()

    async def LoraList(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.LoraListResponse()

    async def Admin(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.AdminResponse()

    async def SubscribeKvEvents(
        self, _req: ProtoMessage, _ctx: _NativeServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        if False:
            yield pb.stats_pb2.KvEventBatch()


class _DummyBlob:
    """Default no-op BlobService stub; subclasses override only the RPC under test."""

    async def ReleaseBlobs(self, _req: ProtoMessage, _ctx: _NativeServicerContext) -> ProtoMessage:
        return pb.control_pb2.ReleaseBlobsResponse()

    async def UploadBlob(
        self, _req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.UploadBlobResponse()

    async def FetchBlob(
        self, _req: ProtoMessage, _ctx: _NativeServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        if False:
            yield pb.control_pb2.BlobChunk()


def _make_stub_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_servicer: object | None = None,
    control_servicer: object | None = None,
    blob_servicer: object | None = None,
) -> tuple[NativeEngineTransport, _FakeNativeMod]:
    fake_mod = _FakeNativeMod()
    monkeypatch.setattr(
        "tensorrt_llm.executor.grpc.native_server.load_native_module",
        lambda: fake_mod,
    )
    blob = blob_servicer if blob_servicer is not None else BlobServiceServicer(BlobStore())
    transport = NativeEngineTransport(
        bind_address="127.0.0.1:0",
        session_servicer=session_servicer if session_servicer is not None else _DummySession(),
        control_servicer=control_servicer if control_servicer is not None else _DummyControl(),
        blob_servicer=blob,
    )
    transport._loop = asyncio.get_running_loop()
    return transport, fake_mod


def test_native_bridge_empty_client_stream_eof_aborts_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty UploadBlob stream (EVT_CLIENT_STREAM_EOF before any msg) fails with INVALID_ARGUMENT."""

    async def _run() -> None:
        transport, fake_mod = _make_stub_transport(monkeypatch)

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    42,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
            ]
        )
        await _wait_for(lambda: bool(fake_mod.failed_calls), attempts=10)

        assert len(fake_mod.failed_calls) == 1
        call_id, code, details = fake_mod.failed_calls[0]
        assert call_id == 42
        assert code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
        assert "header" in details.lower() or "empty" in details.lower()
        assert 42 not in transport._client_streams

    asyncio.run(_run())


def test_native_bridge_malformed_protobuf_does_not_drop_healthy_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed protobuf in a batch only aborts the bad stream/call; healthy events still dispatch."""

    async def _run() -> None:
        received_sessions: dict[int, list[int]] = {1: [], 2: []}
        session_done = asyncio.Event()

        class _RecordingSession:
            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                async for msg in req_iter:
                    if msg.WhichOneof("payload") == "progress":
                        received_sessions[2].append(msg.progress.consumed_frame_seq)
                        session_done.set()
                if False:
                    yield pb.session_pb2.ServerMessage()

        transport, fake_mod = _make_stub_transport(
            monkeypatch, session_servicer=_RecordingSession()
        )

        valid_client_msg = pb.session_pb2.ClientMessage(
            progress=pb.session_pb2.Progress(consumed_frame_seq=9)
        ).SerializeToString()

        # 1) Session batch: open stream 1 & 2, corrupt message on stream 1, valid message on stream 2.
        transport._dispatch_session_events(
            [
                (fake_mod.EVT_SESSION_OPENED, 1, "", b"", []),
                (fake_mod.EVT_SESSION_OPENED, 2, "", b"", []),
                (fake_mod.EVT_SESSION_MESSAGE, 1, "", _BAD_PROTOBUF_BYTES, []),
                (fake_mod.EVT_SESSION_MESSAGE, 2, "", valid_client_msg, []),
            ]
        )
        await asyncio.wait_for(session_done.wait(), timeout=2.0)
        await _wait_for(lambda: 1 not in transport._session_streams)
        assert received_sessions[2] == [9]
        assert any(
            sid == 1 and code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
            for sid, code, _ in fake_mod.finished_sessions
        )
        assert 1 not in transport._session_streams
        assert 2 in transport._session_streams

        # 2) Control batch: corrupt UploadBlob chunk on call 10, followed by healthy UploadBlob on call 11
        #    and corrupt unary / server-stream requests.
        payload = b"ok-blob"
        hdr_bytes = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=7, total_size=len(payload))
        ).SerializeToString()
        chk_bytes = pb.control_pb2.UploadBlobRequest(chunk=payload).SerializeToString()

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    10,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    _BAD_PROTOBUF_BYTES,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    10,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    11,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    hdr_bytes,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    11,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    chk_bytes,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    11,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
                (
                    fake_mod.EVT_UNARY_CALL,
                    12,
                    "/trtllm.engine.v1.ControlService/GetInfo",
                    _BAD_PROTOBUF_BYTES,
                    [],
                ),
                (
                    fake_mod.EVT_SERVER_STREAM_OPEN,
                    13,
                    "/trtllm.engine.v1.BlobService/FetchBlob",
                    _BAD_PROTOBUF_BYTES,
                    [],
                ),
            ]
        )
        await _wait_for(lambda: bool(fake_mod.replied_unaries and fake_mod.finished_server_streams))

        call10_fails = [f for f in fake_mod.failed_calls if f[0] == 10]
        assert len(call10_fails) == 1
        assert call10_fails[0][1] == grpc.StatusCode.INVALID_ARGUMENT.value[0]
        assert any(cid == 11 for cid, _ in fake_mod.replied_unaries)
        assert any(
            cid == 12 and code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
            for cid, code, _ in fake_mod.failed_calls
        )
        assert any(
            cid == 13 and code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
            for cid, code, _ in fake_mod.finished_server_streams
        )

        transport._dispatch_session_events([(fake_mod.EVT_SESSION_CLIENT_EOF, 2, "", b"", [])])
        await asyncio.sleep(0.02)

    asyncio.run(_run())


def test_coalesced_frame_seq_max_drains_python_unacked_accounting() -> None:
    """Preserving max Python frame_seq across coalesced frames drains Python unacked_frames to 0."""

    async def _run() -> None:
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=1024 * 1024,
            merge_unconsumed_frames=2,
            merge_unconsumed_bytes=1024 * 1024,
            session_hard_unconsumed_bytes=16 * 1024 * 1024,
            session_stall_timeout_ms=30_000,
        )
        sess = _SessionState(
            servicer=cast(SessionServiceServicer, None),
            session_id=1,
            frontend_label="coalesce-test",
            effective_minor=1,
            capabilities=pb.capabilities_pb2.Capabilities(),
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )

        emitted: list[ProtoMessage] = []
        for step in range(1, 6):
            sess.enqueue_rows(
                [
                    wire_codec.FrameRow(
                        handle=101,
                        seq=0,
                        tokens=[10 + step],
                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                        row_flags=0,
                        avg_decoded_tokens_per_iter=float(step) * 0.5 if step % 2 == 1 else None,
                    )
                ],
                iter_no=step,
            )
            msg = sess.pop_next_server_message()
            assert msg is not None and msg.WhichOneof("payload") == "frame"
            emitted.append(msg.frame)

        assert [f.frame_seq for f in emitted] == [1, 2, 3, 4, 5]
        assert len(sess.unacked_frames) == 5

        coalesced_wire_seq = max(f.frame_seq for f in emitted[1:])
        assert coalesced_wire_seq == 5

        sess.advance_progress(emitted[0].frame_seq)
        assert len(sess.unacked_frames) == 4
        sess.advance_progress(coalesced_wire_seq)
        assert len(sess.unacked_frames) == 0
        assert sess.unacked_bytes == 0
        assert sess.unconsumed_frames == 0
        assert not sess.slow_consumer_tripped

    asyncio.run(_run())


@_requires_native
def test_native_cpp_empty_upload_blob_returns_invalid_argument() -> None:
    """End-to-end C++ native server rejects empty UploadBlob stream without hanging."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="empty-blob-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (_srv, ch):
            blob = grpc_stubs.BlobServiceStub(ch)

            async def _empty_iter() -> AsyncIterator[ProtoMessage]:
                if False:
                    yield pb.control_pb2.UploadBlobRequest()

            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await asyncio.wait_for(blob.UploadBlob(_empty_iter()), timeout=3.0)
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    asyncio.run(_run())


@_requires_native
def test_native_cpp_coalescing_preserves_max_frame_seq_avg_decoded_and_drains_unacked() -> None:
    """C++ coalescing increments coalesced_frame_count, keeps avg_decoded, and drains unacked."""

    async def _run() -> None:
        # Use a direct burst of frames sent through cpp.send_session_message so frames queue
        # deterministically inside C++ SessionSlot::outbox (bypassing Python-side coalescing) and
        # exercise C++ coalesceFrameInto(), max frame_seq preservation, and unacked drain.
        num_steps = 128
        llm = FakeLLM()
        # Constrain HTTP/2 initial stream window so unread server frames back up in C++ outbox.
        async with running_server_channel(
            llm,
            model="coalesce-native-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 2,
                "merge_unconsumed_bytes": 1,
                "max_rows_per_frame": 256,
            },
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(
                ch, frontend_label="coalesce-native", timeout=5.0, rpc_timeout=30.0
            )

            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            assert len(srv.native_transport._session_streams) == 1
            stream_id = next(iter(srv.native_transport._session_streams))
            sess = next(iter(srv.session_servicer._sessions.values()))

            # Inject serialized single-row frames directly into the C++ outbox back-to-back
            # (while the client is not reading and with large per-frame padding so TCP/HTTP2
            # flow control holds mWriting == true while later frames pile up in C++ outbox).
            for s in range(1, num_steps + 1):
                row = wire_codec.FrameRow(
                    handle=201,
                    seq=0,
                    tokens=[100 + s],
                    finish=(
                        pb.common_pb2.FINISH_REASON_LENGTH
                        if s == num_steps
                        else pb.common_pb2.FINISH_REASON_NOT_FINISHED
                    ),
                    row_flags=(
                        wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
                        if s == num_steps
                        else 0
                    ),
                    avg_decoded_tokens_per_iter=(float(s) * 0.25 if s % 2 == 1 else None),
                )
                raw = _serialize_frame_message([row], frame_seq=s, iter_first=s)
                # Mirror Python _SessionState unacked accounting so progress drain is also checked.
                sess.emitted_frame_seq = s
                sess.unacked_frames.append((s, len(raw)))
                sess.unacked_bytes += len(raw)
                ok = cpp.send_session_message(stream_id, raw, True, False, False)
                assert ok, f"send_session_message failed at step {s}"

            # Delay reading briefly while C++ outbox drains/coalesces.
            await asyncio.sleep(0.05)

            tokens: list[int] = []
            row_avgs: list[tuple[list[int], float | None]] = []
            last_seq = 0
            received_frame_count = 0
            received_row_count = 0
            while True:
                msg = await asyncio.wait_for(stream.read(), timeout=10.0)
                if msg == grpc.aio.EOF:
                    break
                if msg.WhichOneof("payload") != "frame":
                    continue
                received_frame_count += 1
                assert msg.frame.frame_seq > last_seq
                last_seq = int(msg.frame.frame_seq)
                rows = wire_codec.decode_frame(msg.frame)
                done = False
                for row in rows:
                    if row.handle == 201:
                        received_row_count += 1
                        tokens.extend(row.tokens)
                        row_avgs.append((list(row.tokens), row.avg_decoded_tokens_per_iter))
                        if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            done = True
                if done:
                    break

            assert srv.native_transport.coalesced_frame_count > 0, (
                "Expected C++ frame coalescing to trigger (coalesced_frame_count == 0)"
            )
            assert received_frame_count < num_steps
            assert received_row_count < num_steps
            assert last_seq == num_steps
            assert tokens == [100 + i for i in range(1, num_steps + 1)]
            for row_tokens, val in row_avgs:
                steps_in_row = [t - 100 for t in row_tokens]
                odd_steps = [s for s in steps_in_row if s % 2 == 1]
                if odd_steps:
                    assert val is not None and math.isclose(val, odd_steps[-1] * 0.25, rel_tol=1e-6)
                else:
                    assert val is None

            await out_q.put(
                pb.session_pb2.ClientMessage(
                    progress=pb.session_pb2.Progress(consumed_frame_seq=last_seq)
                )
            )
            await asyncio.sleep(0.05)
            for s_obj in srv.session_servicer._sessions.values():
                assert len(s_obj.unacked_frames) == 0
                assert s_obj.unacked_bytes == 0
                assert s_obj.emitted_frame_seq == s_obj.consumed_frame_seq
            await out_q.put(None)

    asyncio.run(_run())


def test_native_bridge_configure_session_preserves_explicit_zero_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_session forwards explicit 0 for disabled limits while keeping positive frame caps."""

    async def _run() -> None:
        class _AcceptZeroLimitsSession:
            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                yield pb.session_pb2.ServerMessage(
                    accepted=pb.session_pb2.SessionAccepted(
                        limits=pb.session_pb2.SessionLimits(
                            max_rows_per_frame=0,
                            max_frame_bytes=0,
                            merge_unconsumed_frames=0,
                            merge_unconsumed_bytes=0,
                            session_hard_unconsumed_bytes=0,
                            session_stall_timeout_ms=0,
                        )
                    )
                )
                ctx.set_code(grpc.StatusCode.RESOURCE_EXHAUSTED)
                ctx.set_details("session limit reached")
                if False:
                    async for _ in req_iter:
                        pass

        transport, fake_mod = _make_stub_transport(
            monkeypatch, session_servicer=_AcceptZeroLimitsSession()
        )

        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 5, "", b"", [])])
        await _wait_for(lambda: bool(fake_mod.finished_sessions))

        assert fake_mod.configured_sessions == [
            (5, 1024, 16 * 1024 * 1024, 0, 0, 0, 0),
        ]
        assert fake_mod.finished_sessions == [
            (5, grpc.StatusCode.RESOURCE_EXHAUSTED.value[0], "session limit reached"),
        ]

    asyncio.run(_run())


def test_native_bridge_run_unary_cancelled_error_calls_fail_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling an in-flight _run_unary task notifies C++ via fail_call(CANCELLED)."""

    async def _run() -> None:
        started = asyncio.Event()
        gate = asyncio.Event()

        class _SlowControl(_DummyControl):
            async def GetInfo(
                self, _req: ProtoMessage, _ctx: _NativeServicerContext
            ) -> ProtoMessage:
                started.set()
                await gate.wait()
                return pb.control_pb2.GetInfoResponse()

        transport, fake_mod = _make_stub_transport(monkeypatch, control_servicer=_SlowControl())

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_UNARY_CALL,
                    77,
                    "/trtllm.engine.v1.ControlService/GetInfo",
                    pb.control_pb2.GetInfoRequest().SerializeToString(),
                    [],
                )
            ]
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert len(transport._unary_calls) == 1
        _ctx, task = transport._unary_calls[77]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert fake_mod.failed_calls == [
            (77, grpc.StatusCode.CANCELLED.value[0], "cancelled"),
        ]

    asyncio.run(_run())


def test_native_bridge_server_stream_propagates_non_ok_ctx_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_server_stream forwards non-OK ctx.set_code()/set_details() instead of OK."""

    async def _run() -> None:
        class _StatusBlobServicer(_DummyBlob):
            async def FetchBlob(
                self, _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                ctx.set_code(grpc.StatusCode.NOT_FOUND)
                ctx.set_details("blob missing")
                if False:
                    yield pb.control_pb2.BlobChunk()

        transport, fake_mod = _make_stub_transport(monkeypatch, blob_servicer=_StatusBlobServicer())

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_SERVER_STREAM_OPEN,
                    88,
                    "/trtllm.engine.v1.BlobService/FetchBlob",
                    pb.control_pb2.FetchBlobRequest(session_id=1, blob_id=9).SerializeToString(),
                    [],
                )
            ]
        )
        await _wait_for(lambda: bool(fake_mod.finished_server_streams))

        assert fake_mod.finished_server_streams == [
            (88, grpc.StatusCode.NOT_FOUND.value[0], "blob missing"),
        ]

    asyncio.run(_run())


def test_native_bridge_pump_survives_exception_and_dispatches_binary_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pump threads survive transient exceptions and preserve binary *-bin metadata bytes."""

    async def _run() -> None:
        observed_session_meta: list[tuple[tuple[str, str | bytes], ...]] = []
        observed_control_meta: list[tuple[tuple[str, str | bytes], ...]] = []
        session_done = asyncio.Event()
        control_done = asyncio.Event()

        class _MetaSession:
            async def Stream(
                self, _req_iter: AsyncIterator[ProtoMessage], ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                observed_session_meta.append(ctx.invocation_metadata())
                session_done.set()
                if False:
                    yield pb.session_pb2.ServerMessage()

        class _MetaControl(_DummyControl):
            async def GetInfo(
                self, _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> ProtoMessage:
                observed_control_meta.append(ctx.invocation_metadata())
                control_done.set()
                return pb.control_pb2.GetInfoResponse()

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_MetaSession(),
            control_servicer=_MetaControl(),
        )

        bin_meta: list[tuple[str, str | bytes]] = [
            ("x-trace-bin", b"\x80\xff\xfe\x00"),
            ("x-text", "ok"),
        ]
        fake_mod.session_event_responses = [
            UnicodeDecodeError("utf-8", b"\x80", 0, 1, "transient"),
            [(fake_mod.EVT_SESSION_OPENED, 11, "", b"", bin_meta)],
            None,
        ]
        fake_mod.control_event_responses = [
            RuntimeError("transient"),
            [
                (
                    fake_mod.EVT_UNARY_CALL,
                    12,
                    "/trtllm.engine.v1.ControlService/GetInfo",
                    pb.control_pb2.GetInfoRequest().SerializeToString(),
                    bin_meta,
                )
            ],
            None,
        ]

        t_sess = threading.Thread(target=transport._pump_session_events, daemon=True)
        t_ctrl = threading.Thread(target=transport._pump_control_events, daemon=True)
        t_sess.start()
        t_ctrl.start()

        await asyncio.wait_for(session_done.wait(), timeout=2.0)
        await asyncio.wait_for(control_done.wait(), timeout=2.0)
        t_sess.join(timeout=2.0)
        t_ctrl.join(timeout=2.0)
        assert not t_sess.is_alive()
        assert not t_ctrl.is_alive()

        assert observed_session_meta == [tuple(bin_meta)]
        assert observed_control_meta == [tuple(bin_meta)]

    asyncio.run(_run())


def test_native_bridge_abort_rpc_bypasses_except_exception_and_drains_unsent_handoffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_AbortRpc inherits BaseException (not swallowed by except Exception) and C++ unsent frames release handoffs."""

    async def _run() -> None:
        released_batches: list[list[bytes]] = []

        class _CatchAllControl(_DummyControl):
            async def GetInfo(
                self, _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> ProtoMessage:
                try:
                    await ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "bad arg")
                except Exception:
                    await ctx.abort(grpc.StatusCode.INTERNAL, "must not swallow _AbortRpc")
                return pb.control_pb2.GetInfoResponse()

        class _UnsentHandoffSession:
            async def Stream(
                self, _req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                yield pb.session_pb2.ServerMessage(
                    frame=wire_codec.encode_frame(
                        [wire_codec.FrameRow(handle=1, tokens=[])],
                        frame_seq=1,
                        iter_first=1,
                    )
                )

            async def release_undelivered_raw_messages(self, raws: list[bytes]) -> int:
                released_batches.append(list(raws))
                return len(raws)

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_UnsentHandoffSession(),
            control_servicer=_CatchAllControl(),
        )

        await transport._run_unary(
            55,
            "/trtllm.engine.v1.ControlService/GetInfo",
            pb.control_pb2.GetInfoRequest().SerializeToString(),
            [],
        )
        assert fake_mod.failed_calls[-1] == (
            55,
            grpc.StatusCode.INVALID_ARGUMENT.value[0],
            "bad arg",
        )

        fake_cpp_unsent = [b"cpp-dropped-frame-bytes"]
        fake_mod.send_session_message_result = False
        fake_mod.drain_unsent_handler = lambda _sid: list(fake_cpp_unsent)
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 99, "", b"", [])])
        await _wait_for(lambda: bool(released_batches))
        assert len(released_batches) == 1
        assert fake_cpp_unsent[0] in released_batches[0]
        assert len(released_batches[0]) == 2

    asyncio.run(_run())


def test_native_bridge_clean_ok_skips_drain_and_unsent_event_and_post_stop_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean Status::OK does not steal outbox frames; EVT_SESSION_UNSENT_FRAME releases handoffs; stop() guards _cpp."""

    async def _run() -> None:
        drain_called = 0
        ok_stream_done = asyncio.Event()
        released_event = asyncio.Event()
        released_frames: list[bytes] = []

        class _CleanSession:
            async def Stream(
                self, _req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                yield pb.session_pb2.ServerMessage(
                    frame=wire_codec.encode_frame(
                        [wire_codec.FrameRow(handle=1, tokens=[42])],
                        frame_seq=1,
                        iter_first=1,
                    )
                )
                ok_stream_done.set()

            async def release_undelivered_raw_messages(self, raws: list[bytes]) -> int:
                released_frames.extend(raws)
                released_event.set()
                return len(raws)

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_CleanSession(),
        )

        def _fail_if_drained(_sid: int) -> list[bytes]:
            nonlocal drain_called
            drain_called += 1
            return [b"should-not-be-drained-on-ok"]

        fake_mod.drain_unsent_handler = _fail_if_drained

        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 77, "", b"", [])])
        await asyncio.wait_for(ok_stream_done.wait(), timeout=2.0)
        task = transport._session_streams.get(77)
        if task is not None:
            await asyncio.wait_for(task[2], timeout=2.0)
        assert drain_called == 0
        assert released_frames == []
        assert fake_mod.finished_sessions[-1] == (77, 0, "")

        late_inflight_frame = b"late-inflight-handoff-frame"
        transport._dispatch_session_events(
            [(fake_mod.EVT_SESSION_UNSENT_FRAME, 77, "", late_inflight_frame, [])]
        )
        await asyncio.wait_for(released_event.wait(), timeout=2.0)
        assert released_frames == [late_inflight_frame]

        await transport.stop(grace=0.1)
        assert transport._cpp is None
        assert transport.port == 43210
        assert transport.coalesced_frame_count == 7
        transport.set_health_state(3, "dead")
        transport.set_load_snapshot(pb.control_pb2.LoadInfo())
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 88, "", b"", [])])
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_UNARY_CALL,
                    88,
                    "/trtllm.engine.v1.ControlService/GetInfo",
                    b"",
                    [],
                )
            ]
        )

    asyncio.run(_run())


def test_native_bridge_cancelled_stream_reports_cancelled_and_stop_awaits_release_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled session stream finishes with CANCELLED (not OK); stop() awaits shielded release task."""

    async def _run() -> None:
        release_started = asyncio.Event()
        allow_release_finish = asyncio.Event()
        release_completed = False

        class _SlowReleaseSession:
            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                async for _ in req_iter:
                    pass
                yield pb.session_pb2.ServerMessage(
                    frame=wire_codec.encode_frame(
                        [wire_codec.FrameRow(handle=1, tokens=[7])],
                        frame_seq=1,
                        iter_first=1,
                    )
                )

            async def release_undelivered_raw_messages(self, raws: list[bytes]) -> int:
                nonlocal release_completed
                release_started.set()
                await allow_release_finish.wait()
                release_completed = True
                return len(raws)

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_SlowReleaseSession(),
        )

        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 41, "", b"", [])])
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_CANCELLED, 41, "", b"", [])])
        stream_entry = transport._session_streams.get(41)
        assert stream_entry is not None
        await asyncio.wait_for(stream_entry[2], timeout=2.0)
        assert fake_mod.finished_sessions[-1] == (
            41,
            grpc.StatusCode.CANCELLED.value[0],
            "cancelled",
        )

        fake_mod.send_session_message_result = False
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 42, "", b"", [])])
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_CLIENT_EOF, 42, "", b"", [])])
        await asyncio.wait_for(release_started.wait(), timeout=2.0)

        stop_task = asyncio.create_task(transport.stop(grace=1.0))
        await asyncio.sleep(0.05)
        assert not stop_task.done(), "stop() must wait for tracked release_undelivered task"
        assert release_completed is False
        allow_release_finish.set()
        await asyncio.wait_for(stop_task, timeout=2.0)
        assert release_completed is True

    asyncio.run(_run())


def test_native_bridge_closes_generators_on_break_and_reports_cancelled_server_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Breaking out of Stream/server-stream closes generators immediately; cancelled stream returns CANCELLED."""

    async def _run() -> None:
        session_finally_ran = False
        server_finally_ran = False

        class _ClosableSession:
            async def Stream(
                self, _req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                nonlocal session_finally_ran
                try:
                    yield pb.session_pb2.ServerMessage(
                        frame=wire_codec.encode_frame(
                            [wire_codec.FrameRow(handle=1, tokens=[1])],
                            frame_seq=1,
                            iter_first=1,
                        )
                    )
                    await asyncio.sleep(10)
                finally:
                    session_finally_ran = True

            async def release_undelivered_raw_messages(self, raws: list[bytes]) -> int:
                return len(raws)

        class _ClosableControl(_DummyControl):
            async def SubscribeKvEvents(
                self, _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                nonlocal server_finally_ran
                try:
                    yield pb.stats_pb2.KvEventBatch()
                    if ctx.cancelled():
                        return
                    yield pb.stats_pb2.KvEventBatch()
                finally:
                    server_finally_ran = True

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_ClosableSession(),
            control_servicer=_ClosableControl(),
        )

        fake_mod.send_session_message_result = False
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 101, "", b"", [])])
        entry = transport._session_streams.get(101)
        assert entry is not None
        await asyncio.wait_for(entry[2], timeout=2.0)
        assert session_finally_ran is True

        fake_mod.send_server_stream_result = False
        await transport._run_server_stream(
            102,
            "/trtllm.engine.v1.ControlService/SubscribeKvEvents",
            pb.control_pb2.SubscribeKvEventsRequest().SerializeToString(),
            _NativeServicerContext([]),
        )
        assert server_finally_ran is True
        assert fake_mod.finished_server_streams[-1] == (
            102,
            grpc.StatusCode.CANCELLED.value[0],
            "cancelled",
        )

    asyncio.run(_run())


@_requires_native
def test_native_cpp_health_sticky_dead_draining_checks_and_parse_cpu_list_edges() -> None:
    """Verify sticky HEALTH_STATE_DEAD, DRAINING executor_loop/transceiver ok=True, and core_affinity edge specs."""

    async def _run() -> None:
        # Exercise whitespace-padded and extreme-range core_affinity specs (must not hang or crash).
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="health-edge-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            grpc_core_affinity=" 0 , 0-2147483647 , bad-range ",
        ) as (srv, ch):
            assert srv.native_transport is not None
            ctl = grpc_stubs.ControlServiceStub(ch)
            hlth = health_pb2_grpc.HealthStub(ch)

            # During graceful draining (NOT_SERVING), executor_loop stays ok=True (aligned with Python).
            srv.native_transport.set_health_state(
                pb.control_pb2.HEALTH_STATE_NOT_SERVING,
                message="",
                transfer_backend="nixl",
                active_handoffs=3,
            )
            h_drain = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h_drain.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            assert h_drain.active_handoffs == 3
            checks_drain = {c.name: c for c in h_drain.checks}
            assert checks_drain["executor_loop"].ok is True
            assert checks_drain["adapter"].ok is True
            assert checks_drain["transceiver"].ok is True

            # NOT_SERVING with a non-empty non-draining message defaults executor_ok=False when omitted,
            # while explicit executor_ok=True/False always overrides the default.
            srv.native_transport.set_health_state(
                pb.control_pb2.HEALTH_STATE_NOT_SERVING,
                message="CUDA context error",
            )
            h_unhealthy_default = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h_unhealthy_default.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            checks_unhealthy = {c.name: c for c in h_unhealthy_default.checks}
            assert checks_unhealthy["executor_loop"].ok is False
            assert checks_unhealthy["executor_loop"].message == "CUDA context error"
            assert checks_unhealthy["transceiver"].ok is False

            srv.native_transport.set_health_state(
                pb.control_pb2.HEALTH_STATE_NOT_SERVING,
                message="custom maintenance pause",
                executor_ok=True,
            )
            h_explicit_ok = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            checks_explicit_ok = {c.name: c for c in h_explicit_ok.checks}
            assert checks_explicit_ok["executor_loop"].ok is True
            assert checks_explicit_ok["transceiver"].ok is True

            # UNSPECIFIED and STARTING stay uncoerced on the C++ fast path even when executor_ok=True
            # so startup Health(probe=False) never prematurely reports SERVING before the first probe.
            for transient_state in (
                pb.control_pb2.HEALTH_STATE_UNSPECIFIED,
                pb.control_pb2.HEALTH_STATE_STARTING,
            ):
                srv.native_transport.set_health_state(transient_state, message="", executor_ok=True)
                h_uncoerced = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h_uncoerced.state == transient_state
                checks_uncoerced = {c.name: c for c in h_uncoerced.checks}
                assert checks_uncoerced["executor_loop"].ok is True

                srv.native_transport.set_health_state(
                    transient_state, message="warmup failed", executor_ok=False
                )
                h_not_coerced = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h_not_coerced.state == transient_state
                checks_not_coerced = {c.name: c for c in h_not_coerced.checks}
                assert checks_not_coerced["executor_loop"].ok is False

            # Transition to DEAD must be sticky: subsequent SERVING update is ignored.
            srv.native_transport.set_health_state(
                pb.control_pb2.HEALTH_STATE_DEAD,
                message="engine dead",
            )
            srv.native_transport.set_health_state(
                pb.control_pb2.HEALTH_STATE_SERVING,
                message="",
            )
            h_dead = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h_dead.state == pb.control_pb2.HEALTH_STATE_DEAD
            checks_dead = {c.name: c for c in h_dead.checks}
            assert checks_dead["executor_loop"].ok is False
            assert checks_dead["adapter"].ok is False
            assert checks_dead["transceiver"].ok is False

            liveness = await hlth.Check(health_pb2.HealthCheckRequest(service="liveness"))
            assert liveness.status == health_pb2.HealthCheckResponse.NOT_SERVING

    asyncio.run(_run())


@_requires_native
def test_native_cpp_concurrent_stop_safe() -> None:
    """Concurrent NativeEngineGrpcServer.stop() calls wait for Shutdown/Wait instead of racing teardown."""
    # Run inside a fresh subprocess via python -c so multiprocessing 'spawn' does not re-import
    # this test module (which may sit outside sys.path when invoked via pytest) and so any crash /
    # stderr is captured cleanly.
    child_code = """
import sys, threading
from tensorrt_llm.executor.grpc.native_server import load_native_module

mod = load_native_module()
assert mod is not None, "load_native_module() returned None"
cpp_srv = mod.NativeEngineGrpcServer("127.0.0.1:0", 4 * 1024 * 1024, "")
barrier = threading.Barrier(3)
errors = []
err_lock = threading.Lock()

def _worker():
    try:
        barrier.wait(timeout=2.0)
        cpp_srv.stop(0.2)
    except BaseException as exc:
        with err_lock:
            errors.append(f"{type(exc).__name__}: {exc}")

threads = [threading.Thread(target=_worker) for _ in range(3)]
for t in threads:
    t.start()
for idx, t in enumerate(threads):
    t.join(timeout=5.0)
    if t.is_alive():
        with err_lock:
            errors.append(f"worker thread {idx} timed out inside cpp_srv.stop()")
if errors:
    print("; ".join(errors), file=sys.stderr)
    sys.exit(2)
"""
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Concurrent stop child exited with {proc.returncode}; "
        f"stdout={proc.stdout!r}; stderr={proc.stderr!r}"
    )


@_requires_native
def test_native_cpp_session_reactor_concurrent_try_cancel_and_finish_safe() -> None:
    """Concurrent slow-consumer TryCancel() and finishSession()/client cancel must not UAF or crash."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server(
            llm,
            model="try-cancel-race-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "session_hard_unconsumed_bytes": 16 * 1024,
                "session_stall_timeout_ms": 50,
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "max_frame_bytes": 2 * 1024 * 1024,
            },
        ) as srv:
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None

            # Use a constrained HTTP/2 receive window and unread frames to stall StartWrite()
            # while concurrently triggering slow-consumer TryCancel() and explicit finish_session()
            # / client stream cancellation across multiple iterations.
            for round_idx in range(4):
                async with grpc.aio.insecure_channel(
                    srv.address, options=list(_TIGHT_HTTP2_CHANNEL_OPTIONS)
                ) as ch:
                    stream, out_q, _ = await _open_native_session(
                        ch, frontend_label=f"try-cancel-race-{round_idx}"
                    )

                    assert srv.native_transport._session_streams
                    stream_id = max(srv.native_transport._session_streams)

                    # Build an oversized frame payload to saturate HTTP/2 flow control and trigger
                    # C++ slow-consumer enforcement + SessionReactor::tryCancelContext() while
                    # racing with explicit finish_session() and client-side cancellation.
                    big_tokens = [42] * 8192
                    raw_frames = [
                        _serialize_frame_message(
                            [
                                wire_codec.FrameRow(
                                    handle=500 + round_idx,
                                    seq=0,
                                    tokens=big_tokens,
                                    finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                )
                            ],
                            frame_seq=seq_no,
                            iter_first=seq_no,
                        )
                        for seq_no in range(1, 7)
                    ]

                    barrier = threading.Barrier(3)
                    worker_errors: list[BaseException] = []

                    def _flood_sender() -> None:
                        try:
                            barrier.wait(timeout=2.0)
                            for raw in raw_frames:
                                if not cpp.send_session_message(stream_id, raw, True, False, False):
                                    break
                        except BaseException as exc:
                            worker_errors.append(exc)

                    def _concurrent_finisher() -> None:
                        try:
                            barrier.wait(timeout=2.0)
                            cpp.finish_session(
                                stream_id,
                                grpc.StatusCode.UNAVAILABLE.value[0],
                                "concurrent finish during tryCancelContext",
                            )
                        except BaseException as exc:
                            worker_errors.append(exc)

                    t_send = threading.Thread(target=_flood_sender)
                    t_fin = threading.Thread(target=_concurrent_finisher)
                    t_send.start()
                    t_fin.start()
                    try:
                        barrier.wait(timeout=2.0)
                    except threading.BrokenBarrierError:
                        pass
                    if round_idx % 2 == 1:
                        stream.cancel()
                    await out_q.put(None)

                    await asyncio.to_thread(t_send.join, 5.0)
                    await asyncio.to_thread(t_fin.join, 5.0)
                    assert not t_send.is_alive()
                    assert not t_fin.is_alive()
                    assert worker_errors == []

                    try:
                        while True:
                            msg = await asyncio.wait_for(stream.read(), timeout=2.0)
                            if msg == grpc.aio.EOF:
                                break
                    except (grpc.aio.AioRpcError, asyncio.CancelledError):
                        pass

            # Server remains healthy and responsive after concurrent tryCancelContext/finish races.
            async with grpc.aio.insecure_channel(srv.address) as ch:
                hlth = health_pb2_grpc.HealthStub(ch)
                res = await asyncio.wait_for(
                    hlth.Check(health_pb2.HealthCheckRequest(service="liveness")),
                    timeout=2.0,
                )
                assert res.status == health_pb2.HealthCheckResponse.SERVING

    asyncio.run(_run())


def test_native_bridge_stop_flushes_draining_notice_and_rejects_new_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport.stop() flushes queued DRAINING notices before cpp.stop() and cancels contexts last."""

    async def _run() -> None:
        stream_ready = asyncio.Event()
        draining_queued = asyncio.Event()
        ctx_cancelled_at_cpp_stop: list[bool] = []
        session_ref: dict[str, _NativeServicerContext] = {}

        class _FakeSess:
            def __init__(self) -> None:
                self.closed = False
                self.outbox: list[ProtoMessage] = []
                self.inflight: dict[int, object] = {}

        class _DrainingSessionServicer:
            def __init__(self) -> None:
                self._sessions: dict[int, _FakeSess] = {}
                self.notice_enqueued = False

            def begin_draining(self, message: str = "server shutting down") -> None:
                self.notice_enqueued = True
                for sess in self._sessions.values():
                    sess.outbox.append(
                        pb.session_pb2.ServerMessage(
                            notice=pb.session_pb2.SessionNotice(
                                kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
                                message=message,
                            )
                        )
                    )
                draining_queued.set()

            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                sess = _FakeSess()
                self._sessions[1] = sess
                session_ref["ctx"] = ctx
                yield pb.session_pb2.ServerMessage(
                    accepted=pb.session_pb2.SessionAccepted(session_id=1)
                )
                stream_ready.set()
                await draining_queued.wait()
                # Yield every queued notice before observing ctx.cancelled().
                while sess.outbox:
                    yield sess.outbox.pop(0)
                # Keep stream open until Phase 3 closes req_iter / cancels ctx.
                async for _ in req_iter:
                    pass
                sess.closed = True

        servicer = _DrainingSessionServicer()
        transport, fake_mod = _make_stub_transport(monkeypatch, session_servicer=servicer)

        def _on_stop(_grace: float) -> None:
            ctx = session_ref.get("ctx")
            if ctx is not None:
                ctx_cancelled_at_cpp_stop.append(bool(ctx.cancelled()))

        fake_mod.on_stop_hook = _on_stop

        # Open session stream 50 and wait until accepted has been emitted.
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 50, "", b"", [])])
        await asyncio.wait_for(stream_ready.wait(), timeout=2.0)

        # Simulate EngineGrpcServer.stop(): enqueue DRAINING notice, then invoke transport.stop().
        servicer.begin_draining("server shutting down")
        stop_task = asyncio.create_task(transport.stop(grace=1.0))

        # Let stop() enter Phase 1 (setting _stopping=True) before dispatching a late session open.
        # Because _drain_sessions_before_stop yields 3 turns before Phase 2 sets _stopped=True,
        # dispatching after one yield exercises the exact _stopping rejection branch.
        await asyncio.sleep(0)
        assert transport._stopping is True
        assert transport._stopped is False
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 51, "", b"", [])])
        await asyncio.wait_for(stop_task, timeout=2.0)

        # DRAINING notice was delivered via send_session_message BEFORE cpp.stop() ran.
        assert "send_notice:50" in fake_mod.lifecycle_log
        assert "cpp_stop" in fake_mod.lifecycle_log
        assert fake_mod.lifecycle_log.index("send_notice:50") < fake_mod.lifecycle_log.index(
            "cpp_stop"
        )
        # Context was NOT cancelled before cpp.stop() (Phase 3 runs after Phase 2).
        assert ctx_cancelled_at_cpp_stop == [False]
        # Python must not overwrite stream 50's status with finish_session(CANCELLED) after _stopped.
        assert not any(sid == 50 for sid, _code, _msg in fake_mod.finished_sessions)
        # New session 51 arriving while _stopping was rejected with UNAVAILABLE.
        assert (
            51,
            grpc.StatusCode.UNAVAILABLE.value[0],
            "server shutting down",
        ) in fake_mod.finished_sessions
        # Verify the sent notice payload is SESSION_NOTICE_KIND_DRAINING.
        notice_msgs = [
            raw
            for sid, raw, _is_frame, is_notice, _is_dead in fake_mod.sent_session_messages
            if sid == 50 and is_notice
        ]
        assert len(notice_msgs) == 1
        parsed = pb.session_pb2.ServerMessage()
        parsed.ParseFromString(notice_msgs[0])
        assert parsed.WhichOneof("payload") == "notice"
        assert parsed.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING

    asyncio.run(_run())


@_requires_native
def test_native_cpp_stop_delivers_draining_notice_to_client() -> None:
    """End-to-end C++ server delivers SESSION_NOTICE_KIND_DRAINING during EngineGrpcServer.stop()."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="drain-notice-native-test",
            server_impl="cpp",
            grace=1.0,
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(ch, frontend_label="drain-client")

            stop_task = asyncio.create_task(srv.stop(grace=2.0))
            saw_draining = False
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=3.0)
                    if msg == grpc.aio.EOF:
                        break
                    if (
                        msg.WhichOneof("payload") == "notice"
                        and msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING
                    ):
                        saw_draining = True
                        await out_q.put(None)
                        break
            except grpc.aio.AioRpcError:
                pass
            await asyncio.wait_for(stop_task, timeout=5.0)
            assert saw_draining is True

    asyncio.run(_run())


def test_health_check_bounded_timeout_and_non_blocking_sync_native_health_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_check_engine_health() times out single-flight and _sync_native_health_state() never blocks the loop."""

    async def _run() -> None:
        fake_mod = _FakeNativeMod()
        monkeypatch.setattr(
            "tensorrt_llm.executor.grpc.native_server.load_native_module",
            lambda: fake_mod,
        )
        monkeypatch.setattr("tensorrt_llm.executor.grpc.server.is_native_available", lambda: True)
        monkeypatch.setattr("tensorrt_llm.executor.grpc.server._HEALTH_CHECK_TIMEOUT_SECONDS", 0.08)

        probe_release = threading.Event()
        probe_entered = threading.Event()
        probe_calls = 0
        block_probe = False

        llm = FakeLLM()

        def _custom_check_health() -> bool:
            nonlocal probe_calls
            probe_calls += 1
            if block_probe:
                probe_entered.set()
                probe_release.wait(timeout=5.0)
            return llm.healthy

        monkeypatch.setattr(llm, "_check_health", _custom_check_health)

        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            model="health-timeout-test",
            server_impl="cpp",
            health_check_interval_s=0.05,
        )
        # Constructor must NOT have invoked synchronous _check_health() on the event loop.
        assert probe_calls == 0

        await srv.start()
        try:
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING
            calls_after_start = probe_calls
            assert calls_after_start >= 1

            # _sync_native_health_state() and _sync_native_load_counters() must use cached
            # _last_engine_ok and never invoke _engine_is_healthy() synchronously on the loop.
            # Test immediately before the first 0.05s health_check_interval tick fires.
            assert srv._last_engine_ok is True
            srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_SERVING)
            srv._sync_native_load_counters()
            assert probe_calls == calls_after_start

            # Wedge the executor health probe: monitor must time out quickly, flip to NOT_SERVING
            # with executor_ok=False, and keep only a single probe thread in flight.
            block_probe = True
            await asyncio.to_thread(probe_entered.wait, 2.0)
            assert probe_entered.is_set()
            calls_when_wedged = probe_calls

            await _wait_for(
                lambda: srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING,
                attempts=40,
                delay_s=0.02,
            )
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            assert srv._last_engine_ok is False
            assert fake_mod.health_states[-1][0] == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            assert fake_mod.health_states[-1][1] == "executor unhealthy"
            assert fake_mod.health_executor_ok[-1] is False

            # Subsequent ticks while the same probe is still wedged must stay single-flight
            # (no piling up additional worker threads) and direct _sync_native_health_state /
            # _sync_native_load_counters stay non-blocking.
            await asyncio.sleep(0.12)
            assert probe_calls == calls_when_wedged
            t0 = time.monotonic()
            srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
            srv._sync_native_load_counters()
            assert (time.monotonic() - t0) < 0.05
            assert probe_calls == calls_when_wedged

            # Unblock probe and verify recovery back to SERVING with executor_ok=True.
            block_probe = False
            probe_release.set()
            await _wait_for(
                lambda: srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING,
                attempts=40,
                delay_s=0.02,
            )
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert srv._last_engine_ok is True
            assert fake_mod.health_states[-1][0] == pb.control_pb2.HEALTH_STATE_SERVING
            assert fake_mod.health_executor_ok[-1] is True
        finally:
            probe_release.set()
            await srv.stop(grace=0.5)

    asyncio.run(_run())


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_len_delim(field_num: int, body: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(body)) + body


@_requires_native
def test_native_cpp_peek_client_consumed_frame_seq_wire_all_variants_and_malformed() -> None:
    """Zero-allocation wire peeker matches protobuf across all ClientMessage payloads and bad bytes."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    peek = mod._peek_client_consumed_frame_seq_for_test

    # 1. SubmitBatch with large prompt payload + piggybacked consumed_frame_seq (field 2 -> field 2).
    submit_msg = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(
            requests=[
                pb.request_pb2.Request(
                    handle=1,
                    prompt_tokens=list(range(2048)),
                    streaming=True,
                ),
                pb.request_pb2.Request(handle=2, prompt_tokens=[7, 8, 9]),
            ],
            consumed_frame_seq=42_949_672_97,
        )
    )
    assert peek(submit_msg.SerializeToString()) == 42_949_672_97

    # SubmitBatch with consumed_frame_seq == 0 (omitted in proto3).
    submit_zero = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(
            requests=[pb.request_pb2.Request(handle=3, prompt_tokens=[1, 2])]
        )
    )
    assert peek(submit_zero.SerializeToString()) == 0

    # 2. CancelBatch with cancels[] + all + all_reason + consumed_frame_seq (field 3 -> field 4).
    cancel_msg = pb.session_pb2.ClientMessage(
        cancel_batch=pb.session_pb2.CancelBatch(
            cancels=[
                pb.session_pb2.CancelItem(
                    handle=11, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                ),
                pb.session_pb2.CancelItem(handle=12, reason=pb.common_pb2.CANCEL_REASON_DEADLINE),
            ],
            all=True,
            all_reason=pb.common_pb2.CANCEL_REASON_SHUTDOWN,
            consumed_frame_seq=987_654,
        )
    )
    assert peek(cancel_msg.SerializeToString()) == 987_654

    # 3. Standalone Progress (field 4 -> field 1), including max uint64 value.
    max_u64 = (1 << 64) - 1
    for seq in (0, 1, 127, 128, 16384, (1 << 53) + 17, max_u64):
        prog_msg = pb.session_pb2.ClientMessage(
            progress=pb.session_pb2.Progress(consumed_frame_seq=seq)
        )
        assert peek(prog_msg.SerializeToString()) == seq

    # 4. SessionOpen carries no consumed_frame_seq (field 1).
    open_msg = pb.session_pb2.ClientMessage(
        open=pb.session_pb2.SessionOpen(
            version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
            frontend_label="peeker-test",
        )
    )
    assert peek(open_msg.SerializeToString()) == 0

    # 5. Unknown fields (varint, 64-bit, length-delimited, 32-bit) around valid payload.
    unknown_prefix = (
        _encode_varint((99 << 3) | 0)
        + _encode_varint(123456)
        + _encode_varint((100 << 3) | 1)
        + b"\x01\x02\x03\x04\x05\x06\x07\x08"
        + _encode_len_delim(101, b"unknown-bytes")
        + _encode_varint((102 << 3) | 5)
        + b"\xaa\xbb\xcc\xdd"
    )
    prog_bytes = pb.session_pb2.ClientMessage(
        progress=pb.session_pb2.Progress(consumed_frame_seq=555)
    ).SerializeToString()
    assert peek(unknown_prefix + prog_bytes + unknown_prefix) == 555

    # Unknown fields inside submessage before consumed_frame_seq.
    sub_with_unknowns = (
        _encode_varint((77 << 3) | 1)
        + b"\x00" * 8
        + _encode_varint((78 << 3) | 5)
        + b"\x00" * 4
        + _encode_len_delim(79, b"skip-me")
        + _encode_varint((4 << 3) | 0)
        + _encode_varint(321)
    )
    assert peek(_encode_len_delim(3, sub_with_unknowns)) == 321

    # Protobuf oneof last-field-wins semantics (progress followed by open -> 0; open followed by progress -> 77).
    assert peek(prog_bytes + open_msg.SerializeToString()) == 0
    assert (
        peek(
            open_msg.SerializeToString()
            + pb.session_pb2.ClientMessage(
                progress=pb.session_pb2.Progress(consumed_frame_seq=77)
            ).SerializeToString()
        )
        == 77
    )

    # 6. Malformed / truncated / overlong / invalid wire types must safely return 0 (no crash/UB).
    valid_submit = submit_msg.SerializeToString()
    malformed_samples: list[bytes] = [
        b"",
        b"\x00",  # field number 0
        b"\x08",  # truncated varint
        b"\x12\xff\xff\xff\xff\x0f",  # length exceeds remaining buffer
        b"\x22\x05\x08\x01",  # submessage truncated
        b"\x22\x0b" + b"\x80" * 10 + b"\x01",  # 11-byte overlong varint
        b"\x22\x0b\x08" + b"\xff" * 9 + b"\x02",  # 10th byte sets bits above bit 63
        b"\x13\x00",  # deprecated group wire type 3
        b"\x14",  # group end wire type 4
        b"\x16",  # invalid wire type 6
        b"\x17",  # invalid wire type 7
        b"\x22\x04\x0d\x01\x02",  # truncated fixed32 inside submessage
        b"\x22\x05\x09\x01\x02\x03",  # truncated fixed64 inside submessage
        b"\xff" * 64,
    ]
    # Every non-empty strict prefix of a serialized Progress/SubmitBatch/CancelBatch must not crash.
    for sample in (
        valid_submit,
        cancel_msg.SerializeToString(),
        prog_bytes,
    ):
        for cut in range(1, min(len(sample), 48)):
            _ = peek(sample[:cut])
    for bad in malformed_samples:
        assert peek(bad) == 0


@_requires_native
def test_native_cpp_piggybacked_progress_and_coalesce_encoding_bytes_accounting() -> None:
    """Piggybacked SubmitBatch/CancelBatch/Progress advance C++ consumed_frame_seq and clear encoding_bytes."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="peek-backpressure-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 2,
                "merge_unconsumed_bytes": 1,
                "max_rows_per_frame": 64,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 30_000,
            },
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(
                ch, frontend_label="peek-bp", timeout=5.0, rpc_timeout=30.0
            )

            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            stream_id = next(iter(srv.native_transport._session_streams))

            # Enqueue 6 frames one by one and read each frame so C++ records 6 distinct
            # unacked_frames entries (seq 1..6) without coalescing, letting us verify exact
            # monotonic unacked_bytes drain on SubmitBatch, CancelBatch, and Progress.
            for seq in range(1, 7):
                raw = _serialize_frame_message(
                    [wire_codec.FrameRow(handle=301, seq=0, tokens=[10 + seq])],
                    frame_seq=seq,
                    iter_first=seq,
                )
                assert cpp.send_session_message(stream_id, raw, True, False, False)
                msg = await asyncio.wait_for(stream.read(), timeout=3.0)
                assert msg.WhichOneof("payload") == "frame"
                assert int(msg.frame.frame_seq) == seq

            stats_before = cpp._session_stats_for_test(stream_id)
            assert stats_before["found"] is True
            assert stats_before["emitted_frame_seq"] == 6
            assert stats_before["consumed_frame_seq"] == 0
            assert stats_before["unacked_bytes"] > 0
            assert stats_before["encoding_bytes"] == 0
            assert stats_before["stall_since_ns"] > 0

            async def _poll_stats_until(target_seq: int) -> dict[str, int | bool]:
                st: dict[str, int | bool] = {}
                for _ in range(50):
                    st = cpp._session_stats_for_test(stream_id)
                    if st["consumed_frame_seq"] >= target_seq:
                        return st
                    await asyncio.sleep(0.01)
                return st

            # 1) Piggyback consumed_frame_seq=2 on SubmitBatch (empty requests to avoid LLM work).
            await out_q.put(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(consumed_frame_seq=2)
                )
            )
            stats_after_submit = await _poll_stats_until(2)
            assert stats_after_submit["consumed_frame_seq"] == 2
            assert stats_after_submit["unacked_bytes"] < stats_before["unacked_bytes"]

            # 2) Piggyback consumed_frame_seq=4 on CancelBatch.
            await out_q.put(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(consumed_frame_seq=4)
                )
            )
            stats_after_cancel = await _poll_stats_until(4)
            assert stats_after_cancel["consumed_frame_seq"] == 4
            assert stats_after_cancel["unacked_bytes"] < stats_after_submit["unacked_bytes"]

            # 3) Standalone Progress advances consumed_frame_seq to 6, draining unacked_bytes & stall timer.
            await out_q.put(
                pb.session_pb2.ClientMessage(progress=pb.session_pb2.Progress(consumed_frame_seq=6))
            )
            stats_final = await _poll_stats_until(6)
            assert stats_final["consumed_frame_seq"] == 6
            assert stats_final["unacked_bytes"] == 0
            assert stats_final["outbox_bytes"] == 0
            assert stats_final["encoding_bytes"] == 0
            assert stats_final["stall_since_ns"] == 0

            await out_q.put(None)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_coalesce_backpressure_hard_limit_and_zero_leaked_encoding_bytes() -> None:
    """Hard unconsumed-byte limit trips cleanly under coalescing burst and never leaks encoding_bytes."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="coalesce-bp-limit-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 1,
                "merge_unconsumed_bytes": 1,
                "max_rows_per_frame": 16,
                "max_frame_bytes": 4096,
                "session_hard_unconsumed_bytes": 16 * 1024,
                "session_stall_timeout_ms": 30_000,
            },
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(
                ch, frontend_label="coalesce-bp-hard", timeout=5.0, rpc_timeout=30.0
            )

            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            stream_id = next(iter(srv.native_transport._session_streams))

            # Push ~2 KiB frames without reading or advancing consumed_frame_seq until
            # hardUnconsumedBytes (16 KiB) trips slow-consumer rejection.
            rejected_at = 0
            payload_tokens = list(range(512))
            for seq in range(1, 64):
                raw = _serialize_frame_message(
                    [wire_codec.FrameRow(handle=401, seq=0, tokens=payload_tokens)],
                    frame_seq=seq,
                    iter_first=seq,
                )
                ok = cpp.send_session_message(stream_id, raw, True, False, False)
                if not ok:
                    rejected_at = seq
                    break

            assert rejected_at > 0, (
                "Expected hardUnconsumedBytes slow-consumer limit to reject send_session_message"
            )

            # Wait briefly for any in-flight runCoalescedWrite to unwind; encoding_bytes must return to 0.
            st: dict[str, int | bool] = {}
            for _ in range(50):
                st = cpp._session_stats_for_test(stream_id)
                if not st["found"] or st["encoding_bytes"] == 0:
                    break
                await asyncio.sleep(0.01)
            if st["found"]:
                assert st["encoding_bytes"] == 0

            # Client stream should observe UNAVAILABLE (never overwritten with CANCELLED).
            err_code: grpc.StatusCode | None = None
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=3.0)
                    if msg == grpc.aio.EOF:
                        break
            except grpc.aio.AioRpcError as exc:
                err_code = exc.code()
            assert err_code == grpc.StatusCode.UNAVAILABLE

            await out_q.put(None)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_coalesce_in_row_pure_decode_folding_and_sparse_indices() -> None:
    """In-row folding merges pure-decode rows while keeping extra/logprobs/replace_from/FIRST_ROW intact."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    coalesce = mod._coalesce_frames_for_test

    # 1. Pure-decode folding across 3 frames for (handle=10, seq=0): merges into 1 row,
    #    concatenates tokens in order, takes max(decoding_iter, cached_tokens), keeps latest
    #    non-zero avg_decoded_tokens_per_iter, and propagates terminal finish/flags/stop_index
    #    when the incoming terminal row has no extra.
    f1 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[101],
                decoding_iter=1,
                cached_tokens=5,
                avg_decoded_tokens_per_iter=1.5,
            )
        ],
        frame_seq=1,
        iter_first=1,
        iter_last=1,
    )
    f2 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[102, 103],
                decoding_iter=2,
                cached_tokens=9,
                avg_decoded_tokens_per_iter=0.0,
            )
        ],
        frame_seq=2,
        iter_first=2,
        iter_last=2,
    )
    f3 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[104],
                finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                stop_index=2,
                decoding_iter=3,
                cached_tokens=7,
                avg_decoded_tokens_per_iter=2.25,
            )
        ],
        frame_seq=3,
        iter_first=3,
        iter_last=3,
    )

    m12_raw = coalesce(f1.SerializeToString(), f2.SerializeToString(), 4, 1024 * 1024)
    assert m12_raw is not None
    m12 = pb.output_pb2.Frame.FromString(m12_raw)
    rows12 = wire_codec.decode_frame(m12)
    assert m12.n_rows == 1
    assert len(rows12) == 1
    assert rows12[0].tokens == [101, 102, 103]
    assert rows12[0].decoding_iter == 2
    assert rows12[0].cached_tokens == 9
    assert rows12[0].avg_decoded_tokens_per_iter is not None
    assert math.isclose(rows12[0].avg_decoded_tokens_per_iter, 1.5, rel_tol=1e-6)

    m123_raw = coalesce(m12_raw, f3.SerializeToString(), 4, 1024 * 1024)
    assert m123_raw is not None
    m123 = pb.output_pb2.Frame.FromString(m123_raw)
    rows123 = wire_codec.decode_frame(m123)
    assert m123.n_rows == 1
    assert m123.iter_first == 1
    assert m123.iter_last == 3
    assert rows123[0].tokens == [101, 102, 103, 104]
    assert rows123[0].finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
    assert rows123[0].row_flags == (
        wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
    )
    assert rows123[0].stop_index == 2
    assert rows123[0].decoding_iter == 3
    assert rows123[0].cached_tokens == 9
    assert rows123[0].avg_decoded_tokens_per_iter is not None
    assert math.isclose(rows123[0].avg_decoded_tokens_per_iter, 2.25, rel_tol=1e-6)

    # 2. Mixed frame: rows with extra / logprobs / replace_from / FIRST_ROW must NOT fold,
    #    while pure-decode rows fold and all subsequent sparse extra/logprobs/replace_from indices
    #    remain exact.
    ex_prompt = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(engine_request_id=1, prompt_len=42, max_tokens=16)
    )
    ex_final_40 = pb.output_pb2.RowExtra(
        final_info=pb.output_pb2.FinalInfo(
            usage=pb.output_pb2.Usage(prompt_tokens=4, completion_tokens=7)
        )
    )
    ex_final_60 = pb.output_pb2.RowExtra(
        final_info=pb.output_pb2.FinalInfo(
            usage=pb.output_pb2.Usage(prompt_tokens=6, completion_tokens=9)
        )
    )

    dst_mixed = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(handle=10, seq=0, tokens=[100], decoding_iter=1),
            wire_codec.FrameRow(
                handle=20,
                seq=0,
                tokens=[200],
                lp_sampled=[-0.5],
                lp_rank=[1],
                lp_topk=[[(200, -0.5), (201, -1.25)]],
            ),
            wire_codec.FrameRow(
                handle=30,
                seq=0,
                tokens=[300],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                extra=ex_prompt,
            ),
            wire_codec.FrameRow(handle=40, seq=0, tokens=[400], decoding_iter=1),
            wire_codec.FrameRow(handle=70, seq=0, tokens=[700], decoding_iter=1),
        ],
        frame_seq=10,
        iter_first=10,
        iter_last=10,
    )
    src_mixed = wire_codec.encode_frame(
        [
            # Folds into dst row 0 (handle=10, seq=0)
            wire_codec.FrameRow(handle=10, seq=0, tokens=[101], decoding_iter=2),
            # Must NOT fold (dst row 1 has logprobs)
            wire_codec.FrameRow(handle=20, seq=0, tokens=[201]),
            # Must NOT fold (dst row 2 has extra)
            wire_codec.FrameRow(handle=30, seq=0, tokens=[301]),
            # Must NOT fold (incoming terminal row carries FinalInfo extra)
            wire_codec.FrameRow(
                handle=40,
                seq=0,
                tokens=[401],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                extra=ex_final_40,
            ),
            # Must NOT fold (replace_from set)
            wire_codec.FrameRow(handle=50, seq=0, tokens=[500], replace_from=0),
            # Trailing extra whose row index shifts because row 0 folded
            wire_codec.FrameRow(
                handle=60,
                seq=0,
                tokens=[600],
                finish=pb.common_pb2.FINISH_REASON_LENGTH,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                extra=ex_final_60,
            ),
            # Must NOT fold (incoming has ROW_FLAG_FIRST_ROW)
            wire_codec.FrameRow(
                handle=70,
                seq=0,
                tokens=[701],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
            ),
        ],
        frame_seq=11,
        iter_first=11,
        iter_last=11,
    )

    # 5 + 7 - 1 folded = 11 rows; passing max_rows=11 verifies the post-fold row count is checked.
    mixed_raw = coalesce(
        dst_mixed.SerializeToString(), src_mixed.SerializeToString(), 11, 1024 * 1024
    )
    assert mixed_raw is not None
    mixed_frame = pb.output_pb2.Frame.FromString(mixed_raw)
    assert mixed_frame.n_rows == 11
    assert len(mixed_frame.extras) == 3

    decoded = wire_codec.decode_frame(mixed_frame)
    assert len(decoded) == 11

    # Row 0: (10, 0) folded tokens=[100, 101], no extra/logprobs
    assert decoded[0].handle == 10
    assert decoded[0].tokens == [100, 101]
    assert decoded[0].decoding_iter == 2
    assert decoded[0].extra is None
    assert decoded[0].lp_sampled is None

    # Row 1: (20, 0) preserved its logprobs/rank/topk exactly despite row 0 growing by 1 token
    assert decoded[1].handle == 20
    assert decoded[1].tokens == [200]
    assert decoded[1].lp_sampled is not None and math.isclose(
        decoded[1].lp_sampled[0], -0.5, rel_tol=1e-6
    )
    assert decoded[1].lp_rank == [1]
    assert decoded[1].lp_topk is not None and len(decoded[1].lp_topk) == 1
    assert [cid for cid, _ in decoded[1].lp_topk[0]] == [200, 201]

    # Row 2: (30, 0) preserved PromptInfo extra
    assert decoded[2].handle == 30
    assert decoded[2].extra is not None
    assert decoded[2].extra.prompt_info.prompt_len == 42

    # Row 3 & Row 7: (40, 0) kept separate because terminal row had FinalInfo extra
    assert decoded[3].handle == 40 and decoded[3].tokens == [400] and decoded[3].extra is None
    assert decoded[7].handle == 40 and decoded[7].tokens == [401]
    assert decoded[7].extra is not None
    assert decoded[7].extra.final_info.usage.completion_tokens == 7

    # Row 8: (50, 0) preserved replace_from=0
    assert decoded[8].handle == 50
    assert decoded[8].replace_from == 0
    assert decoded[8].tokens == [500]

    # Row 9: (60, 0) preserved FinalInfo extra after row-index shift
    assert decoded[9].handle == 60
    assert decoded[9].extra is not None
    assert decoded[9].extra.final_info.usage.completion_tokens == 9

    # Row 4 & Row 10: (70, 0) kept separate because incoming had ROW_FLAG_FIRST_ROW
    assert decoded[4].handle == 70 and decoded[4].tokens == [700]
    assert decoded[10].handle == 70 and decoded[10].tokens == [701]
    assert decoded[10].row_flags & wire_codec.ROW_FLAG_FIRST_ROW


@_requires_native
def test_native_cpp_multi_session_concurrent_send_and_drain() -> None:
    """Two concurrent sessions stream, coalesce, and drain progress simultaneously under per-session locks."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server(
            llm,
            model="multi-session-lock-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 2,
                "merge_unconsumed_bytes": 1,
                "max_rows_per_frame": 128,
            },
        ) as srv:
            num_steps = 48

            async with (
                grpc.aio.insecure_channel(srv.address) as ch1,
                grpc.aio.insecure_channel(srv.address) as ch2,
            ):
                stream1, q1, _ = await _open_native_session(ch1, frontend_label="concurrent-s1")
                stream2, q2, _ = await _open_native_session(ch2, frontend_label="concurrent-s2")

                cpp = _require_cpp(srv)
                transport = srv.native_transport
                assert transport is not None
                await _wait_for(lambda: len(transport._session_streams) == 2, attempts=50)
                stream_ids = sorted(transport._session_streams.keys())
                assert len(stream_ids) == 2
                sid1, sid2 = stream_ids

                # Drive both sessions' C++ outboxes concurrently from separate OS threads while
                # both async clients read frames and send Progress ACKs simultaneously.
                send_errors: list[BaseException] = []
                start_barrier = threading.Barrier(2)

                def _sender(stream_id: int, handle: int, token_base: int) -> None:
                    try:
                        start_barrier.wait(timeout=3.0)
                        for step in range(1, num_steps + 1):
                            is_last = step == num_steps
                            raw = _serialize_frame_message(
                                [
                                    wire_codec.FrameRow(
                                        handle=handle,
                                        seq=0,
                                        tokens=[token_base + step],
                                        finish=(
                                            pb.common_pb2.FINISH_REASON_LENGTH
                                            if is_last
                                            else pb.common_pb2.FINISH_REASON_NOT_FINISHED
                                        ),
                                        row_flags=(
                                            wire_codec.ROW_FLAG_SEQ_FINAL
                                            | wire_codec.ROW_FLAG_REQUEST_DONE
                                            if is_last
                                            else 0
                                        ),
                                        decoding_iter=step,
                                    )
                                ],
                                frame_seq=step,
                                iter_first=step,
                            )
                            ok = cpp.send_session_message(stream_id, raw, True, False, False)
                            if not ok:
                                raise AssertionError(
                                    f"send_session_message failed stream={stream_id} step={step}"
                                )
                    except BaseException as exc:
                        send_errors.append(exc)

                async def _reader(
                    stream: grpc.aio.StreamStreamCall,
                    out_q: asyncio.Queue[ProtoMessage | None],
                    expected_handle: int,
                ) -> tuple[list[int], int]:
                    tokens: list[int] = []
                    last_seq = 0
                    while True:
                        msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                        if msg == grpc.aio.EOF:
                            break
                        if msg.WhichOneof("payload") != "frame":
                            continue
                        assert int(msg.frame.frame_seq) > last_seq
                        last_seq = int(msg.frame.frame_seq)
                        rows = wire_codec.decode_frame(msg.frame)
                        done = False
                        for row in rows:
                            assert row.handle == expected_handle
                            tokens.extend(row.tokens)
                            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done = True
                        await out_q.put(
                            pb.session_pb2.ClientMessage(
                                progress=pb.session_pb2.Progress(consumed_frame_seq=last_seq)
                            )
                        )
                        if done:
                            break
                    return tokens, last_seq

                t1 = threading.Thread(target=_sender, args=(sid1, 501, 1000))
                t2 = threading.Thread(target=_sender, args=(sid2, 502, 2000))
                t1.start()
                t2.start()

                (toks1, seq1), (toks2, seq2) = await asyncio.gather(
                    _reader(stream1, q1, 501),
                    _reader(stream2, q2, 502),
                )

                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                assert not t1.is_alive() and not t2.is_alive()
                assert send_errors == []

                assert seq1 == num_steps
                assert seq2 == num_steps
                assert toks1 == [1000 + i for i in range(1, num_steps + 1)]
                assert toks2 == [2000 + i for i in range(1, num_steps + 1)]

                # Verify both sessions drained unacked_bytes and encoding_bytes cleanly in C++.
                for sid in (sid1, sid2):
                    stats: dict[str, int | bool] = {}
                    for _ in range(50):
                        stats = cpp._session_stats_for_test(sid)
                        if (
                            stats.get("found")
                            and stats.get("consumed_frame_seq") == num_steps
                            and stats.get("unacked_bytes") == 0
                        ):
                            break
                        await asyncio.sleep(0.01)
                    assert stats.get("consumed_frame_seq") == num_steps
                    assert stats.get("unacked_bytes") == 0
                    assert stats.get("outbox_bytes") == 0
                    assert stats.get("encoding_bytes") == 0
                    assert stats.get("stall_since_ns") == 0

                await q1.put(None)
                await q2.put(None)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_coalesce_preserves_request_done_ordering_and_unknown_row_flags() -> None:
    """CoalesceFrameInto never reorders REQUEST_DONE ahead of sibling rows and preserves unknown flags."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    coalesce = mod._coalesce_frames_for_test

    # 1. Multi-sequence handle: dst has (h=1, seq=0) followed by (h=1, seq=1).
    #    src sends (h=1, seq=0) carrying ROW_FLAG_REQUEST_DONE. Folding seq=0 backwards into dst[0]
    #    would place REQUEST_DONE before dst[1] (seq=1), violating "last row of the request".
    dst_multi = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(handle=1, seq=0, tokens=[10], decoding_iter=1),
            wire_codec.FrameRow(handle=1, seq=1, tokens=[20], decoding_iter=1),
        ],
        frame_seq=1,
        iter_first=1,
        iter_last=1,
    )
    src_done_seq0 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=1,
                seq=0,
                tokens=[11],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                decoding_iter=2,
            )
        ],
        frame_seq=2,
        iter_first=2,
        iter_last=2,
    )
    m_multi_raw = coalesce(
        dst_multi.SerializeToString(), src_done_seq0.SerializeToString(), 8, 1024 * 1024
    )
    assert m_multi_raw is not None
    m_multi_rows = wire_codec.decode_frame(pb.output_pb2.Frame.FromString(m_multi_raw))
    assert len(m_multi_rows) == 3
    assert [(r.handle, r.seq, r.tokens) for r in m_multi_rows] == [
        (1, 0, [10]),
        (1, 1, [20]),
        (1, 0, [11]),
    ]
    assert not (m_multi_rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
    assert not (m_multi_rows[1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
    assert m_multi_rows[2].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE

    # 2. Retroactive undo inside src: dst has only (h=2, seq=0). src has (h=2, seq=0) with
    #    REQUEST_DONE followed by a non-folded sibling (h=2, seq=1). The earlier REQUEST_DONE fold
    #    must be undone so REQUEST_DONE is not placed ahead of a later row for handle 2.
    dst_retro = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=2, seq=0, tokens=[30], decoding_iter=1)],
        frame_seq=3,
        iter_first=3,
        iter_last=3,
    )
    src_retro = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=2,
                seq=0,
                tokens=[31],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                decoding_iter=2,
            ),
            wire_codec.FrameRow(
                handle=2,
                seq=1,
                tokens=[40],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                decoding_iter=2,
            ),
        ],
        frame_seq=4,
        iter_first=4,
        iter_last=4,
    )
    m_retro_raw = coalesce(
        dst_retro.SerializeToString(), src_retro.SerializeToString(), 8, 1024 * 1024
    )
    assert m_retro_raw is not None
    m_retro_rows = wire_codec.decode_frame(pb.output_pb2.Frame.FromString(m_retro_raw))
    assert len(m_retro_rows) == 3
    assert [(r.handle, r.seq, r.tokens) for r in m_retro_rows] == [
        (2, 0, [30]),
        (2, 0, [31]),
        (2, 1, [40]),
    ]
    assert not (m_retro_rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
    assert m_retro_rows[1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE

    # 3. Single-sequence terminal folding still folds when target is the last output row for handle.
    dst_single = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(handle=3, seq=0, tokens=[50], decoding_iter=1),
            wire_codec.FrameRow(handle=4, seq=0, tokens=[60], decoding_iter=1),
        ],
        frame_seq=5,
        iter_first=5,
        iter_last=5,
    )
    src_single = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=3,
                seq=0,
                tokens=[51],
                finish=pb.common_pb2.FINISH_REASON_LENGTH,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                decoding_iter=2,
            )
        ],
        frame_seq=6,
        iter_first=6,
        iter_last=6,
    )
    m_single_raw = coalesce(
        dst_single.SerializeToString(), src_single.SerializeToString(), 8, 1024 * 1024
    )
    assert m_single_raw is not None
    m_single_rows = wire_codec.decode_frame(pb.output_pb2.Frame.FromString(m_single_raw))
    assert len(m_single_rows) == 2
    assert m_single_rows[0].handle == 3
    assert m_single_rows[0].tokens == [50, 51]
    assert m_single_rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE

    # 4. Unknown / reserved high row_flags bits (bits 7..15) must block folding and never be stripped.
    high_bit_dst = 1 << 7
    high_bit_src = 1 << 15
    dst_unknown = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(handle=5, seq=0, tokens=[70], row_flags=high_bit_dst),
            wire_codec.FrameRow(handle=6, seq=0, tokens=[80], row_flags=0),
        ],
        frame_seq=7,
        iter_first=7,
        iter_last=7,
    )
    src_unknown = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(handle=5, seq=0, tokens=[71], row_flags=0),
            wire_codec.FrameRow(handle=6, seq=0, tokens=[81], row_flags=high_bit_src),
        ],
        frame_seq=8,
        iter_first=8,
        iter_last=8,
    )
    m_unk_raw = coalesce(
        dst_unknown.SerializeToString(), src_unknown.SerializeToString(), 8, 1024 * 1024
    )
    assert m_unk_raw is not None
    m_unk_rows = wire_codec.decode_frame(pb.output_pb2.Frame.FromString(m_unk_raw))
    assert len(m_unk_rows) == 4
    assert m_unk_rows[0].handle == 5 and m_unk_rows[0].row_flags == high_bit_dst
    assert m_unk_rows[1].handle == 6 and m_unk_rows[1].row_flags == 0
    assert m_unk_rows[2].handle == 5 and m_unk_rows[2].row_flags == 0
    assert m_unk_rows[3].handle == 6 and m_unk_rows[3].row_flags == high_bit_src


def test_native_bridge_malformed_message_keeps_stream_tracked_until_cleanup_and_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed ClientMessage / UploadBlob chunk keeps tasks tracked until cleanup and stop()."""

    async def _run() -> None:
        session_entered_cleanup = asyncio.Event()
        allow_session_cleanup = asyncio.Event()
        session_saw_stop_cancel = False
        session_cleanup_done = False

        client_entered_cleanup = asyncio.Event()
        allow_client_cleanup = asyncio.Event()
        client_saw_stop_cancel = False
        client_cleanup_done = False

        normal_cleanup_gate = asyncio.Event()
        normal_cleanup_done = False

        class _SlowCleanupSession:
            def __init__(self) -> None:
                self._call_no = 0

            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                nonlocal session_saw_stop_cancel, session_cleanup_done, normal_cleanup_done
                self._call_no += 1
                call_no = self._call_no
                try:
                    async for _ in req_iter:
                        pass
                finally:
                    if call_no == 1:
                        await normal_cleanup_gate.wait()
                        normal_cleanup_done = True
                    else:
                        session_entered_cleanup.set()
                        while not allow_session_cleanup.is_set():
                            try:
                                await allow_session_cleanup.wait()
                            except asyncio.CancelledError:
                                session_saw_stop_cancel = True
                        session_cleanup_done = True
                if False:
                    yield pb.session_pb2.ServerMessage()

        class _SlowCleanupBlob(_DummyBlob):
            async def UploadBlob(
                self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> ProtoMessage:
                nonlocal client_saw_stop_cancel, client_cleanup_done
                try:
                    async for _ in req_iter:
                        pass
                finally:
                    client_entered_cleanup.set()
                    while not allow_client_cleanup.is_set():
                        try:
                            await allow_client_cleanup.wait()
                        except asyncio.CancelledError:
                            client_saw_stop_cancel = True
                    client_cleanup_done = True
                return pb.control_pb2.UploadBlobResponse()

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_SlowCleanupSession(),
            blob_servicer=_SlowCleanupBlob(),
        )

        valid_hdr = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=3, total_size=16)
        ).SerializeToString()

        # 1) Normal cleanup path (stream 200): malformed ClientMessage keeps entry tracked while
        #    Stream finally runs, records INVALID_ARGUMENT on ctx (so _run_session_stream never
        #    overwrites it with OK/CANCELLED), and pops entry automatically once done.
        transport._dispatch_session_events(
            [
                (fake_mod.EVT_SESSION_OPENED, 200, "", b"", []),
                (fake_mod.EVT_SESSION_MESSAGE, 200, "", _BAD_PROTOBUF_BYTES, []),
            ]
        )
        assert 200 in transport._session_streams
        _, ctx200, task200 = transport._session_streams[200]
        assert ctx200._code == grpc.StatusCode.INVALID_ARGUMENT
        assert ctx200._details == "malformed ClientMessage"
        assert ctx200.cancelled() is True
        await asyncio.sleep(0.02)
        assert 200 in transport._session_streams
        normal_cleanup_gate.set()
        await asyncio.wait_for(task200, timeout=2.0)
        assert normal_cleanup_done is True
        assert 200 not in transport._session_streams
        s200_finishes = [f for f in fake_mod.finished_sessions if f[0] == 200]
        assert s200_finishes
        assert all(
            code == grpc.StatusCode.INVALID_ARGUMENT.value[0] for _, code, _ in s200_finishes
        )

        # 2) Pending cleanup awaited by stop(): malformed ClientMessage on stream 201 and
        #    malformed UploadBlob chunk on call 301 keep both tasks tracked so stop() cancels
        #    and awaits them before returning.
        transport._dispatch_session_events(
            [
                (fake_mod.EVT_SESSION_OPENED, 201, "", b"", []),
                (fake_mod.EVT_SESSION_MESSAGE, 201, "", _BAD_PROTOBUF_BYTES, []),
            ]
        )
        assert 201 in transport._session_streams
        _, sess_ctx, sess_task = transport._session_streams[201]
        assert sess_ctx._code == grpc.StatusCode.INVALID_ARGUMENT
        assert sess_ctx._details == "malformed ClientMessage"
        assert sess_ctx.cancelled() is True
        await asyncio.wait_for(session_entered_cleanup.wait(), timeout=2.0)
        assert 201 in transport._session_streams

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    301,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    valid_hdr,
                    [],
                ),
            ]
        )
        await asyncio.sleep(0)
        assert 301 in transport._client_streams
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    301,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    _BAD_PROTOBUF_BYTES,
                    [],
                ),
            ]
        )
        assert 301 in transport._client_streams
        _, cli_ctx, cli_task = transport._client_streams[301]
        assert cli_ctx._code == grpc.StatusCode.INVALID_ARGUMENT
        assert "malformed request" in cli_ctx._details
        assert cli_ctx.cancelled() is True
        await asyncio.wait_for(client_entered_cleanup.wait(), timeout=2.0)
        assert 301 in transport._client_streams

        stop_task = asyncio.create_task(transport.stop(grace=0.1))
        try:
            await asyncio.sleep(0.05)
            assert not stop_task.done(), "stop() must await tracked malformed stream cleanup tasks"
            assert session_saw_stop_cancel is True
            assert client_saw_stop_cancel is True
        finally:
            allow_session_cleanup.set()
            allow_client_cleanup.set()
        await asyncio.wait_for(stop_task, timeout=2.0)

        assert session_cleanup_done is True
        assert client_cleanup_done is True
        assert sess_task.done()
        assert cli_task.done()
        assert 201 not in transport._session_streams
        assert 301 not in transport._client_streams
        assert (
            201,
            grpc.StatusCode.INVALID_ARGUMENT.value[0],
            "malformed ClientMessage",
        ) in fake_mod.finished_sessions
        assert any(
            cid == 301 and code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
            for cid, code, _ in fake_mod.failed_calls
        )

    asyncio.run(_run())


def test_native_bridge_same_batch_valid_then_malformed_client_stream_evicts_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-batch valid + malformed EVT_CLIENT_STREAM_MSG cancels unstarted task and evicts entry."""

    async def _run() -> None:
        transport, fake_mod = _make_stub_transport(monkeypatch)

        valid_hdr = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=9, total_size=16)
        ).SerializeToString()

        # Both events arrive in one _dispatch_control_events batch so _run_client_stream
        # is cancelled before its first event-loop step.
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    401,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    valid_hdr,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    401,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    _BAD_PROTOBUF_BYTES,
                    [],
                ),
            ]
        )
        assert 401 in transport._client_streams
        q_iter, cli_ctx, cli_task = transport._client_streams[401]
        assert cli_ctx._code == grpc.StatusCode.INVALID_ARGUMENT
        assert cli_ctx.cancelled() is True

        # Let the cancelled task finalize and fire its done_callback.
        await asyncio.gather(cli_task, return_exceptions=True)
        await asyncio.sleep(0)

        assert cli_task.cancelled()
        assert 401 not in transport._client_streams
        assert q_iter._closed is True
        # Only the closing sentinel should remain in the queue (buffered payload dropped).
        drained: list[object] = []
        while not q_iter._queue.empty():
            drained.append(q_iter._queue.get_nowait())
        assert drained == [q_iter._sentinel]
        assert any(
            cid == 401 and code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
            for cid, code, _ in fake_mod.failed_calls
        )

    asyncio.run(_run())


@_requires_native
def test_native_cpp_graceful_drain_on_eof_and_stop_waits_for_coalescing_without_unavailable() -> (
    None
):
    """OnReadDone EOF and cpp.stop() drain coalescing/outbox frames gracefully with Status::OK."""

    async def _run() -> None:
        # Phase 1: Client half-closes (triggers OnReadDone(false)) while a burst of frames is
        # queued/coalescing in C++ outbox and Python calls finish_session(OK). Every frame must
        # arrive intact and the stream must terminate with clean EOF (OK), never UNAVAILABLE.
        num_frames = 32
        frame_tokens = 4096
        drain_limits = {
            "merge_unconsumed_frames": 1,
            "merge_unconsumed_bytes": 1,
            "max_rows_per_frame": 4,
            "max_frame_bytes": 64 * 1024,
            "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
            "session_stall_timeout_ms": 30_000,
        }

        async def _enqueue_burst(
            cpp_handle: _NativeCppServer, stream_id: int, token_base: int
        ) -> list[int]:
            expected: list[int] = []
            for idx in range(1, num_frames + 1):
                expected.append(idx)
                raw = _serialize_frame_message(
                    [
                        wire_codec.FrameRow(
                            handle=idx,
                            seq=0,
                            tokens=[token_base + idx] * frame_tokens,
                            decoding_iter=idx,
                        )
                    ],
                    frame_seq=idx,
                    iter_first=idx,
                )
                assert cpp_handle.send_session_message(stream_id, raw, True, False, False)
            stats = cpp_handle._session_stats_for_test(stream_id)
            assert stats["found"] is True
            assert (stats["outbox_bytes"] + stats["encoding_bytes"]) > 0
            return expected

        async def _read_all_handles(
            stream: grpc.aio.StreamStreamCall, token_base: int
        ) -> list[int]:
            got: list[int] = []
            while True:
                msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                if msg == grpc.aio.EOF:
                    break
                if msg.WhichOneof("payload") == "frame":
                    for row in wire_codec.decode_frame(msg.frame):
                        assert len(row.tokens) == frame_tokens
                        assert row.tokens[0] == token_base + row.handle
                        got.append(row.handle)
            return got

        llm1 = FakeLLM()
        async with running_server_channel(
            llm1,
            model="eof-drain-test",
            server_impl="cpp",
            grace=1.0,
            limits_overrides=drain_limits,
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv1, ch1):
            stream, out_q, _ = await _open_native_session(ch1, frontend_label="eof-drain-client")

            cpp1 = _require_cpp(srv1)
            assert srv1.native_transport is not None
            stream_id = next(iter(srv1.native_transport._session_streams))

            # Enqueue ~16 KiB frames (512 KiB total >> 64 KiB HTTP/2 window) across distinct
            # handles so frames back up in C++ outbox and off-lock coalescing splits across
            # multiple batches (pushing unmerged tail frames back onto outbox).
            expected_handles = await _enqueue_burst(cpp1, stream_id, 1000)

            # Half-close client stream (OnReadDone(false)) while outbound frames/coalescing
            # are still pending, then call finish_session(OK).
            await out_q.put(None)
            cpp1.finish_session(stream_id, 0, "")

            got_handles = await _read_all_handles(stream, 1000)
            assert got_handles == expected_handles
            assert await stream.code() == grpc.StatusCode.OK

        # Phase 2: NativeEngineGrpcServer.stop() while outbound frames are queued / actively
        # coalescing / writing must still drain every frame and finish with UNAVAILABLE (never OK)
        # when shutdown closes a session that did not explicitly finish_session(OK).
        llm2 = FakeLLM()
        async with running_server_channel(
            llm2,
            model="stop-drain-test",
            server_impl="cpp",
            grace=1.0,
            limits_overrides=drain_limits,
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv2, ch2):
            stream2, out_q2, _ = await _open_native_session(ch2, frontend_label="stop-drain-client")

            cpp2 = _require_cpp(srv2)
            assert srv2.native_transport is not None
            stream_id2 = next(iter(srv2.native_transport._session_streams))

            expected_handles2 = await _enqueue_burst(cpp2, stream_id2, 2000)

            # Start cpp.stop() first so stop() itself sets shutdownStatus=UNAVAILABLE while
            # preserving pending outbound frames, then half-close the client stream so
            # OnReadDone(false) runs with stopped == true.
            stop_fut = asyncio.create_task(asyncio.to_thread(cpp2.stop, 5.0))
            await asyncio.sleep(0.02)
            await out_q2.put(None)

            got_handles2: list[int] = []
            stop_err_code: grpc.StatusCode | None = None
            try:
                while True:
                    msg2 = await asyncio.wait_for(stream2.read(), timeout=5.0)
                    if msg2 == grpc.aio.EOF:
                        break
                    if msg2.WhichOneof("payload") == "frame":
                        for row2 in wire_codec.decode_frame(msg2.frame):
                            assert len(row2.tokens) == frame_tokens
                            assert row2.tokens[0] == 2000 + row2.handle
                            got_handles2.append(row2.handle)
            except grpc.aio.AioRpcError as exc:
                stop_err_code = exc.code()
            await asyncio.wait_for(stop_fut, timeout=5.0)
            if stop_err_code is None:
                stop_err_code = await stream2.code()
            assert got_handles2 == expected_handles2
            assert stop_err_code == grpc.StatusCode.UNAVAILABLE

    asyncio.run(_run())


@_requires_native
def test_native_cpp_health_watch_aba_flap_clears_stale_pending_status() -> None:
    """HealthWatchReactor clears mHasPending on A->B->A flap so stale status B is never emitted."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="health-watch-flap-test",
            server_impl="cpp",
            grace=1.0,
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv, ch):
            assert srv.native_transport is not None
            hlth = health_pb2_grpc.HealthStub(ch)
            ctl = grpc_stubs.ControlServiceStub(ch)
            watch = hlth.Watch(health_pb2.HealthCheckRequest(service="readiness"))
            status_q: asyncio.Queue[int | None] = asyncio.Queue()

            async def _reader() -> None:
                try:
                    while True:
                        msg = await watch.read()
                        if msg == grpc.aio.EOF:
                            await status_q.put(None)
                            break
                        await status_q.put(int(msg.status))
                except (asyncio.CancelledError, grpc.aio.AioRpcError):
                    pass

            reader_task: asyncio.Task[None] = asyncio.create_task(_reader())
            try:
                initial = await asyncio.wait_for(status_q.get(), timeout=3.0)
                assert initial is not None
                assert initial == int(health_pb2.HealthCheckResponse.SERVING)
                last_observed = initial

                # Each round triggers an immediate target -> other -> target (A -> B -> A) flap:
                # the first set_health_state(target) puts HealthWatchReactor into mWriting == true
                # with mLastSent == target; the second queues mPendingStatus == other; the third
                # reverts back to target (st == mLastSent) and MUST clear mHasPending = false.
                for round_idx in range(12):
                    if round_idx % 2 == 0:
                        target_proto = pb.control_pb2.HEALTH_STATE_NOT_SERVING
                        other_proto = pb.control_pb2.HEALTH_STATE_SERVING
                        target_std = int(health_pb2.HealthCheckResponse.NOT_SERVING)
                    else:
                        target_proto = pb.control_pb2.HEALTH_STATE_SERVING
                        other_proto = pb.control_pb2.HEALTH_STATE_NOT_SERVING
                        target_std = int(health_pb2.HealthCheckResponse.SERVING)

                    srv.native_transport.set_health_state(target_proto)
                    srv.native_transport.set_health_state(other_proto)
                    srv.native_transport.set_health_state(target_proto)

                    # Read first update (must reflect the new transition), then drain until quiet.
                    first = await asyncio.wait_for(status_q.get(), timeout=3.0)
                    assert first is not None
                    round_statuses = [first]
                    while True:
                        try:
                            nxt = await asyncio.wait_for(status_q.get(), timeout=0.06)
                        except asyncio.TimeoutError:
                            break
                        assert nxt is not None
                        round_statuses.append(nxt)

                    # Verify no duplicate consecutive status and final status matches target_std
                    # (never left stuck on stale intermediate status `other_std`).
                    prev = last_observed
                    for st in round_statuses:
                        assert st != prev, (
                            f"Duplicate consecutive HealthWatch status {st} in round {round_idx}"
                        )
                        prev = st
                    last_observed = round_statuses[-1]
                    assert last_observed == target_std, (
                        f"HealthWatch left on stale status {last_observed} != {target_std} "
                        f"after A->B->A flap in round {round_idx} (seq={round_statuses})"
                    )
                    h_ctl = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                    assert h_ctl.state == target_proto
            finally:
                watch.cancel()
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_engine_dead_bypasses_slow_consumer_and_preserves_session_accepted() -> None:
    """C++ bypasses slow-consumer limits on SessionAccepted and after ENGINE_DEAD (flag or wire peek)."""
    assert issubclass(EngineDeadError, RuntimeError)

    async def _run() -> None:
        # Phase 1: Full EngineGrpcServer(server_impl="cpp") path with hard limit smaller than
        # SessionAccepted (~948 B). Verifies SessionAccepted exemption and ENGINE_DEAD bypass of
        # both Python and C++ hardUnconsumedBytes backpressure.
        llm1 = FakeLLM()
        die_gate = asyncio.Event()
        setattr(
            llm1,
            "custom_handler",
            lambda inputs, **_kw: DyingRequestHandle(list(inputs["prompt_token_ids"]), die_gate),
        )
        async with running_server_channel(
            llm1,
            model="cpp-dead-bypass-e2e",
            server_impl="cpp",
            grace=1.0,
            limits_overrides={
                "session_soft_unconsumed_bytes": 200,
                "session_hard_unconsumed_bytes": 400,
                "session_stall_timeout_ms": 30_000,
            },
        ) as (srv1, ch):
            ctl = grpc_stubs.ControlServiceStub(ch)
            stream, out_q, accepted = await _open_native_session(ch, frontend_label="cpp-dead-e2e")
            assert accepted.ByteSize() > 400
            sid = accepted.accepted.session_id
            sess = srv1.session_servicer._sessions[sid]

            await out_q.put(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[
                            pb.request_pb2.Request(
                                handle=7,
                                prompt_tokens=[1, 2, 3],
                                streaming=True,
                                stop=pb.request_pb2.StopParams(max_tokens=4, end_id=2),
                            )
                        ]
                    )
                )
            )
            saw_step1 = False
            while not saw_step1:
                m = await asyncio.wait_for(stream.read(), timeout=3.0)
                if m.WhichOneof("payload") == "frame":
                    for r in wire_codec.decode_frame(m.frame):
                        if r.handle == 7 and r.tokens == [10]:
                            saw_step1 = True

            # Push Python unacked_bytes right under hard limit and trigger fatal EngineDeadError.
            sess.unacked_bytes = 390
            die_gate.set()

            term_row: wire_codec.FrameRow | None = None
            saw_dead_notice = False
            while True:
                m = await asyncio.wait_for(stream.read(), timeout=3.0)
                if m == grpc.aio.EOF:
                    break
                kind = m.WhichOneof("payload")
                if kind == "frame":
                    for r in wire_codec.decode_frame(m.frame):
                        if r.handle == 7 and (r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
                            term_row = r
                elif kind == "notice":
                    assert m.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    saw_dead_notice = True

            assert term_row is not None
            assert term_row.finish == pb.common_pb2.FINISH_REASON_ERROR
            assert term_row.extra is not None
            assert term_row.extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
            assert term_row.extra.error.engine_fatal is True
            assert saw_dead_notice is True
            assert not sess.slow_consumer_tripped
            assert await stream.code() == grpc.StatusCode.OK
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h.state == pb.control_pb2.HEALTH_STATE_DEAD
            await out_q.put(None)

        # Phase 2: Direct C++ wire-peek (is_notice_barrier=True, is_engine_dead=False) sets
        # SharedState::engineDead and bypasses both hardUnconsumedBytes and stallTimeoutMs sweep.
        llm2 = FakeLLM()
        async with running_server(
            llm2,
            model="cpp-dead-wire-peek",
            server_impl="cpp",
            grace=1.0,
            limits_overrides={
                "session_hard_unconsumed_bytes": 256,
                "session_stall_timeout_ms": 40,
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
            },
        ) as srv2:
            cpp2 = _require_cpp(srv2)
            transport2 = srv2.native_transport
            assert transport2 is not None

            async with (
                grpc.aio.insecure_channel(srv2.address) as ch_a,
                grpc.aio.insecure_channel(srv2.address) as ch_b,
            ):
                stream_a, q_a, _ = await _open_native_session(ch_a, frontend_label="dead-peek-a")
                stream_b, q_b, _ = await _open_native_session(ch_b, frontend_label="dead-peek-b")
                await _wait_for(lambda: len(transport2._session_streams) == 2, attempts=50)
                sid_a, sid_b = sorted(transport2._session_streams.keys())

                dead_notice_raw = pb.session_pb2.ServerMessage(
                    notice=pb.session_pb2.SessionNotice(
                        kind=pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
                        message="engine fatal via wire peek",
                    )
                ).SerializeToString()

                # Send ENGINE_DEAD notice on stream A with is_engine_dead=False so C++ must detect
                # it via peekEngineDeadNoticeWire(copy) and latch SharedState::engineDead = true.
                assert cpp2.send_session_message(sid_a, dead_notice_raw, False, True, False)
                msg_a = await asyncio.wait_for(stream_a.read(), timeout=3.0)
                assert msg_a.WhichOneof("payload") == "notice"
                assert msg_a.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                assert await asyncio.wait_for(stream_a.read(), timeout=3.0) == grpc.aio.EOF
                assert await stream_a.code() == grpc.StatusCode.OK

                # Now on stream B, push oversized frames (each >> 256 B hardUnconsumedBytes) without
                # sending Progress ACKs, sleep past 40ms stallTimeoutMs so takeSessionEvents() sweep
                # runs, then send one more frame + ENGINE_DEAD notice. Nothing may be dropped.
                big_payload = [99] * 256
                for seq_no in range(1, 5):
                    raw = _serialize_frame_message(
                        [wire_codec.FrameRow(handle=800 + seq_no, seq=0, tokens=big_payload)],
                        frame_seq=seq_no,
                        iter_first=seq_no,
                    )
                    assert len(raw) > 256
                    assert cpp2.send_session_message(sid_b, raw, True, False, False)

                await asyncio.sleep(0.12)

                raw5 = _serialize_frame_message(
                    [
                        wire_codec.FrameRow(
                            handle=805,
                            seq=0,
                            tokens=big_payload,
                            finish=pb.common_pb2.FINISH_REASON_ERROR,
                            row_flags=wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE,
                        )
                    ],
                    frame_seq=5,
                    iter_first=5,
                )
                assert cpp2.send_session_message(sid_b, raw5, True, False, False)
                assert cpp2.send_session_message(sid_b, dead_notice_raw, False, True, True)

                got_handles: list[int] = []
                saw_notice_b = False
                while True:
                    m_b = await asyncio.wait_for(stream_b.read(), timeout=3.0)
                    if m_b == grpc.aio.EOF:
                        break
                    kind_b = m_b.WhichOneof("payload")
                    if kind_b == "frame":
                        for r in wire_codec.decode_frame(m_b.frame):
                            got_handles.append(r.handle)
                    elif kind_b == "notice":
                        assert m_b.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                        saw_notice_b = True

                assert got_handles == [801, 802, 803, 804, 805]
                assert saw_notice_b is True
                assert await stream_b.code() == grpc.StatusCode.OK
                await q_a.put(None)
                await q_b.put(None)

    asyncio.run(_run())


def test_native_bridge_counter_only_load_snapshot_preserves_refresh_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counter-only load republish passes refresh_timestamp=False to C++ without resetting TTL."""

    async def _run() -> None:
        class _Counters:
            def has_activity(self) -> bool:
                return True

            def to_proto(self) -> ProtoMessage:
                return pb.control_pb2.DisaggLoadInfo(accepted_aggregated=3)

        class _DisaggCaps:
            transfer_backend = "nixl"

        class _Caps:
            disagg = _DisaggCaps()

        class _CounterSession(_DummySession):
            capabilities = _Caps()
            disagg_counters = _Counters()
            dropped_rows = 2

            def total_inflight_handles(self) -> int:
                return 5

        transport, fake_mod = _make_stub_transport(monkeypatch, session_servicer=_CounterSession())
        initial = pb.control_pb2.LoadInfo(sampled_at_unix_nanos=12345)
        transport.set_load_snapshot(initial)
        assert fake_mod.load_snapshot_refresh_flags == [True]

        transport.sync_disagg_counters_to_load_snapshot()
        assert fake_mod.load_snapshot_refresh_flags == [True, False]
        republished = pb.control_pb2.LoadInfo.FromString(fake_mod.load_snapshots[-1])
        assert republished.inflight_handles == 5
        assert republished.dropped_rows == 2
        assert republished.disagg.accepted_aggregated == 3

    asyncio.run(_run())


@_requires_native
def test_native_cpp_load_snapshot_counter_republish_does_not_extend_ttl() -> None:
    """C++ set_load_snapshot(refresh_timestamp=False) keeps original TTL so stale snapshots expire."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="load-ttl-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            assert srv.native_transport is not None
            cpp = _require_cpp(srv)
            ctl = grpc_stubs.ControlServiceStub(ch)

            # Pause background load refresh so this test directly controls snapshot updates.
            if srv.native_transport._load_refresh_task is not None:
                srv.native_transport._load_refresh_task.cancel()
                await asyncio.gather(
                    srv.native_transport._load_refresh_task, return_exceptions=True
                )
                srv.native_transport._load_refresh_task = None

            base_snap = pb.control_pb2.LoadInfo(sampled_at_unix_nanos=1111, inflight_handles=1)
            srv.native_transport.set_load_snapshot(base_snap, _refresh_steady_ts=True)
            meta_initial = cpp._load_snapshot_meta_for_test()
            assert meta_initial["size"] > 0
            ts_initial = meta_initial["updated_steady_ns"]
            assert ts_initial > 0

            # Age snapshot to 1.85s and publish a counter-only update (refresh_timestamp=False).
            cpp._age_load_snapshot_for_test(1_850_000_000)
            ts_aged = cpp._load_snapshot_meta_for_test()["updated_steady_ns"]
            assert ts_aged < ts_initial

            counter_snap = pb.control_pb2.LoadInfo(sampled_at_unix_nanos=1111, inflight_handles=9)
            srv.native_transport.set_load_snapshot(counter_snap, _refresh_steady_ts=False)
            assert cpp._load_snapshot_meta_for_test()["updated_steady_ns"] == ts_aged

            # Before original 2s expiry: fast path still serves the counter-updated cached snapshot.
            hit = await asyncio.wait_for(ctl.GetLoad(pb.control_pb2.GetLoadRequest()), timeout=3.0)
            assert hit.sampled_at_unix_nanos == 1111
            assert hit.inflight_handles == 9

            # Advance past the original 2s TTL with no further updates: must fall through to Python.
            await asyncio.sleep(0.25)
            fresh = await asyncio.wait_for(
                ctl.GetLoad(pb.control_pb2.GetLoadRequest()), timeout=3.0
            )
            assert fresh.sampled_at_unix_nanos != 1111

    asyncio.run(_run())


def test_native_bridge_forwards_separate_receive_and_send_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport forwards distinct receive and send message size limits to C++."""
    fake_mod = _FakeNativeMod()
    monkeypatch.setattr(
        "tensorrt_llm.executor.grpc.native_server.load_native_module",
        lambda: fake_mod,
    )
    transport = NativeEngineTransport(
        bind_address="127.0.0.1:0",
        session_servicer=_DummySession(),
        control_servicer=_DummyControl(),
        blob_servicer=_DummyBlob(),
        max_receive_message_bytes=256 * 1024,
        max_send_message_bytes=4 * 1024 * 1024,
    )
    assert transport.port == 43210
    assert fake_mod.init_args == [("127.0.0.1:0", 256 * 1024, "", 4 * 1024 * 1024)]


@_requires_native
def test_native_cpp_separate_receive_and_send_message_limits_parity() -> None:
    """Both python and cpp transports reject requests > recv limit while allowing responses > recv limit."""

    async def _run_for_impl(impl: str) -> None:
        recv_limit = 64 * 1024
        send_limit = 2 * 1024 * 1024
        large_payload = b"X" * (256 * 1024)
        small_chunk = b"Y" * (16 * 1024)
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model=f"limit-parity-{impl}",
            server_impl=impl,
            blob_chunk_bytes=512 * 1024,
            server_options=[
                ("grpc.max_receive_message_length", recv_limit),
                ("grpc.max_send_message_length", send_limit),
            ],
            channel_options=[
                ("grpc.max_receive_message_length", send_limit),
                ("grpc.max_send_message_length", send_limit),
            ],
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            blob = grpc_stubs.BlobServiceStub(ch)
            sess_stream, sess_q, sess_accepted = await _open_native_session(
                ch, frontend_label=f"limit-parity-{impl}", timeout=5.0, rpc_timeout=30.0
            )
            sid = int(sess_accepted.accepted.session_id)
            try:
                # 1) A single request message exceeding recv_limit must be rejected with RESOURCE_EXHAUSTED.
                async def _oversized_upload() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=sid, total_size=len(large_payload)
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=large_payload)

                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await asyncio.wait_for(blob.UploadBlob(_oversized_upload()), timeout=5.0)
                assert exc_info.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

                # 2) Store a 256 KiB blob (> recv_limit, < send_limit) directly and FetchBlob in one chunk:
                #    the response exceeds recv_limit and must succeed under send_limit.
                blob_ref = srv.blob_store.put_blob(session_id=sid, data=large_payload)
                fetched = bytearray()
                chunk_sizes: list[int] = []
                async for chunk in blob.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=sid, blob_id=blob_ref.blob_id),
                    timeout=10.0,
                ):
                    fetched.extend(chunk.data)
                    chunk_sizes.append(len(chunk.data))
                assert bytes(fetched) == large_payload
                assert max(chunk_sizes) > recv_limit

                # 3) Control check: chunks below recv_limit still upload cleanly.
                async def _small_upload() -> AsyncIterator[ProtoMessage]:
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=sid, total_size=len(small_chunk)
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=small_chunk)

                up = await asyncio.wait_for(blob.UploadBlob(_small_upload()), timeout=5.0)
                assert up.blob.blob_id > 0
            finally:
                await sess_q.put(None)
                sess_stream.cancel()

    async def _run() -> None:
        await _run_for_impl("python")
        await _run_for_impl("cpp")

    asyncio.run(_run())


def test_native_bridge_stop_bounds_stuck_handoff_cleanup_and_signals_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop() bounds both trailing-frame and scheduled handoff release waits and sets termination."""

    async def _run() -> None:
        trailing_started = asyncio.Event()
        trailing_cancelled = False
        scheduled_started = asyncio.Event()
        scheduled_cancelled = False
        never_event = asyncio.Event()

        class _HangingReleaseSession(_DummySession):
            def __init__(self) -> None:
                self._calls = 0

            async def release_undelivered_raw_messages(self, _raws: list[bytes]) -> int:
                nonlocal trailing_cancelled, scheduled_cancelled
                self._calls += 1
                call_no = self._calls
                if call_no == 1:
                    scheduled_started.set()
                    try:
                        await never_event.wait()
                    except asyncio.CancelledError:
                        scheduled_cancelled = True
                        raise
                else:
                    trailing_started.set()
                    try:
                        await never_event.wait()
                    except asyncio.CancelledError:
                        trailing_cancelled = True
                        raise
                return 0

        transport, fake_mod = _make_stub_transport(
            monkeypatch, session_servicer=_HangingReleaseSession()
        )
        transport._cleanup_timeout_s = 0.15

        # 1) Pre-schedule a stuck cleanup task via EVT_SESSION_UNSENT_FRAME.
        transport._dispatch_session_events(
            [(fake_mod.EVT_SESSION_UNSENT_FRAME, 10, "", b"stuck-scheduled-frame", [])]
        )
        await asyncio.wait_for(scheduled_started.wait(), timeout=2.0)

        # 2) Also leave a trailing unsent frame in C++ queue to exercise the trailing release loop.
        fake_mod.session_event_responses = [
            [(fake_mod.EVT_SESSION_UNSENT_FRAME, 11, "", b"stuck-trailing-frame", [])],
            [],
        ]

        t0 = time.monotonic()
        await asyncio.wait_for(transport.stop(grace=0.05), timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert trailing_started.is_set()
        assert trailing_cancelled is True
        assert scheduled_cancelled is True
        assert transport._cleanup_tasks == set()
        await asyncio.wait_for(transport.wait_for_termination(), timeout=1.0)

    asyncio.run(_run())


def test_native_bridge_stop_retry_after_waiter_cancellation_completes_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a waiter on stop() keeps shared shutdown running and a retry awaits completion."""

    async def _run() -> None:
        stop_entered = threading.Event()
        release_cpp_stop = threading.Event()

        transport, fake_mod = _make_stub_transport(monkeypatch)
        fake_mod.on_stop_hook = lambda _grace: (
            stop_entered.set(),
            release_cpp_stop.wait(timeout=5.0),
        )

        first_waiter = asyncio.create_task(transport.stop(grace=1.0))
        await asyncio.to_thread(stop_entered.wait, 2.0)
        assert stop_entered.is_set()

        # Cancel the first caller while C++ stop is still draining.
        first_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_waiter

        # Second stop() must still wait for actual completion rather than returning early.
        second_waiter = asyncio.create_task(transport.stop(grace=1.0))
        await asyncio.sleep(0.05)
        assert not second_waiter.done()

        release_cpp_stop.set()
        await asyncio.wait_for(second_waiter, timeout=2.0)
        await asyncio.wait_for(transport.wait_for_termination(), timeout=1.0)
        assert len(fake_mod.stop_calls) == 1

    asyncio.run(_run())


def test_native_bridge_pump_intake_backpressure_pauses_until_loop_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Event pump pauses take_events() once pending loop callbacks reach the intake budget."""

    async def _run() -> None:
        transport, fake_mod = _make_stub_transport(monkeypatch)
        transport._control_intake_budget._max_items = 2
        transport._control_intake_budget._max_bytes = 64

        batches_taken = 0
        taken_lock = threading.Lock()
        first_batch_taken = threading.Event()
        second_batch_taken = threading.Event()

        def _take_control(
            _timeout: float = 0.2,
        ) -> list[tuple[int, int, str, bytes, list[tuple[str, str | bytes]]]] | None:
            nonlocal batches_taken
            with taken_lock:
                batches_taken += 1
                idx = batches_taken
            if idx == 1:
                first_batch_taken.set()
                return [
                    (
                        fake_mod.EVT_UNARY_CALL,
                        1,
                        "/trtllm.engine.v1.ControlService/GetInfo",
                        b"a" * 32,
                        [],
                    ),
                    (
                        fake_mod.EVT_UNARY_CALL,
                        2,
                        "/trtllm.engine.v1.ControlService/GetInfo",
                        b"b" * 32,
                        [],
                    ),
                ]
            if idx == 2:
                second_batch_taken.set()
                return None
            return None

        monkeypatch.setattr(fake_mod, "take_control_events", _take_control)
        dispatched: list[int] = []
        monkeypatch.setattr(
            transport,
            "_dispatch_control_events",
            lambda batch: dispatched.append(len(batch)),
        )

        # Hold the event loop thread busy after starting the pump so the queued callback cannot run yet.
        pump = threading.Thread(target=transport._pump_control_events, daemon=True)
        pump.start()
        try:
            assert first_batch_taken.wait(timeout=2.0)
            # While the event loop has not yielded to run the callback, budget is full (2/2 items, 64/64 bytes).
            assert not second_batch_taken.wait(timeout=0.15)
            with taken_lock:
                assert batches_taken == 1

            # Yield to the event loop so the queued batch dispatches and releases capacity.
            await asyncio.sleep(0.05)
            assert await asyncio.to_thread(second_batch_taken.wait, 2.0)
            await asyncio.to_thread(pump.join, 2.0)
            assert not pump.is_alive()
            assert dispatched == [2]
        finally:
            transport._stopped = True
            transport._control_intake_budget.close()
            if pump.is_alive():
                await asyncio.to_thread(pump.join, 2.0)

    asyncio.run(_run())


def test_native_bridge_server_stream_send_runs_off_event_loop_for_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy native modules without EVT_SERVER_STREAM_WRITABLE still offload blocking sends."""

    async def _run() -> None:
        send_started = threading.Event()
        release_send = threading.Event()
        send_threads: list[int] = []
        loop_thread_id = threading.get_ident()
        chunks_produced = 0

        class _MultiChunkBlob(_DummyBlob):
            async def FetchBlob(
                self, _req: ProtoMessage, _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                nonlocal chunks_produced
                for idx in range(4):
                    chunks_produced += 1
                    yield pb.control_pb2.BlobChunk(data=bytes([idx]) * 16)

        transport, fake_mod = _make_stub_transport(monkeypatch, blob_servicer=_MultiChunkBlob())
        # Simulate an older compiled module that does not expose EVT_SERVER_STREAM_WRITABLE.
        monkeypatch.setattr(fake_mod, "EVT_SERVER_STREAM_WRITABLE", None)

        def _blocking_send(_call_id: int, _data: bytes) -> bool:
            send_threads.append(threading.get_ident())
            if len(send_threads) == 2:
                send_started.set()
                release_send.wait(timeout=5.0)
                return False
            return True

        fake_mod.send_server_stream_handler = _blocking_send

        ctx = _NativeServicerContext([])
        task = asyncio.create_task(
            transport._run_server_stream(
                501,
                "/trtllm.engine.v1.BlobService/FetchBlob",
                pb.control_pb2.FetchBlobRequest(session_id=1, blob_id=1).SerializeToString(),
                ctx,
            )
        )
        try:
            assert await asyncio.to_thread(send_started.wait, 2.0)
            # Event loop stayed responsive while the 2nd send was blocked in C++ backpressure.
            await asyncio.sleep(0.02)
            assert not task.done()
            assert chunks_produced == 2
            assert all(tid != loop_thread_id for tid in send_threads)
        finally:
            release_send.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert ctx.cancelled() is True
        assert fake_mod.finished_server_streams[-1] == (
            501,
            grpc.StatusCode.CANCELLED.value[0],
            "cancelled",
        )

    asyncio.run(_run())


def test_native_bridge_server_stream_nonblocking_full_resumes_without_executor_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-blocking FULL (2) parks on per-call asyncio.Event and resumes on EVT_SERVER_STREAM_WRITABLE."""
    import concurrent.futures

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        loop_thread_id = threading.get_ident()
        send_threads: list[int] = []
        sent_chunks: list[bytes] = []
        full_count = 0

        class _MultiChunkBlob(_DummyBlob):
            async def FetchBlob(
                self, _req: ProtoMessage, _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                for idx in range(3):
                    yield pb.control_pb2.BlobChunk(data=bytes([idx + 1]) * 16)

        transport, fake_mod = _make_stub_transport(monkeypatch, blob_servicer=_MultiChunkBlob())
        transport._loop = loop

        def _nonblocking_send(_call_id: int, data: bytes) -> int:
            nonlocal full_count
            send_threads.append(threading.get_ident())
            if len(sent_chunks) == 1 and full_count < 2:
                full_count += 1
                return 2  # FULL
            sent_chunks.append(data)
            return 1  # QUEUED

        fake_mod.send_server_stream_handler = _nonblocking_send

        # Saturate a 1-worker default executor to prove non-blocking server-stream backpressure
        # never uses or waits on default ThreadPoolExecutor workers.
        tiny_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        prev_pool = getattr(loop, "_default_executor", None)
        loop.set_default_executor(tiny_pool)
        release_blocker = threading.Event()
        blocker_entered = threading.Event()

        def _saturate_pool() -> None:
            blocker_entered.set()
            release_blocker.wait(timeout=5.0)

        blocker_fut = loop.run_in_executor(None, _saturate_pool)
        try:
            while not blocker_entered.is_set():
                await asyncio.sleep(0.01)

            ctx = _NativeServicerContext([])
            task = asyncio.create_task(
                transport._run_server_stream(
                    502,
                    "/trtllm.engine.v1.BlobService/FetchBlob",
                    pb.control_pb2.FetchBlobRequest(session_id=1, blob_id=1).SerializeToString(),
                    ctx,
                )
            )
            transport._register_server_stream(502, ctx, task)

            # Yield until first chunk is queued and second chunk hits FULL.
            for _ in range(20):
                if full_count == 1:
                    break
                await asyncio.sleep(0.01)
            assert full_count == 1
            assert len(sent_chunks) == 1
            assert not task.done()
            assert 502 in transport._server_stream_writable_events

            # First writable signal retries the exact same chunk and hits FULL once more.
            transport._dispatch_control_events(
                [(fake_mod.EVT_SERVER_STREAM_WRITABLE, 502, "", b"", [])]
            )
            for _ in range(20):
                if full_count == 2:
                    break
                await asyncio.sleep(0.01)
            assert full_count == 2
            assert len(sent_chunks) == 1
            assert not task.done()

            # Second writable signal succeeds and drains the remaining chunks on the loop thread.
            transport._dispatch_control_events(
                [(fake_mod.EVT_SERVER_STREAM_WRITABLE, 502, "", b"", [])]
            )
            await asyncio.wait_for(task, timeout=2.0)

            assert len(sent_chunks) == 3
            decoded = [pb.control_pb2.BlobChunk.FromString(raw).data for raw in sent_chunks]
            assert decoded == [b"\x01" * 16, b"\x02" * 16, b"\x03" * 16]
            assert all(tid == loop_thread_id for tid in send_threads)
            assert 502 not in transport._server_stream_writable_events
            assert fake_mod.finished_server_streams[-1] == (502, 0, "")
        finally:
            release_blocker.set()
            await blocker_fut
            if prev_pool is not None:
                loop.set_default_executor(prev_pool)
            else:
                setattr(loop, "_default_executor", None)
            tiny_pool.shutdown(wait=True)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_fetch_blob_write_backpressure_and_cancel_unblocks() -> None:
    """C++ ServerStreamReactor backpressures FetchBlob chunks under a tight outbox cap and unblocks on cancel."""

    async def _run() -> None:
        chunk_bytes = 64 * 1024
        total_bytes = 1024 * 1024
        payload = bytes(range(256)) * (total_bytes // 256)
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="blob-backpressure-test",
            server_impl="cpp",
            blob_chunk_bytes=chunk_bytes,
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            cpp = _require_cpp(srv)
            # Configure a small server-stream outbox cap (128 KiB) to trigger write backpressure.
            cpp._set_server_stream_max_outbox_bytes_for_test(128 * 1024)

            sess_stream, sess_q, sess_accepted = await _open_native_session(
                ch, frontend_label="blob-bp-session", timeout=5.0, rpc_timeout=30.0
            )
            sid = int(sess_accepted.accepted.session_id)
            try:
                ref = srv.blob_store.put_blob(session_id=sid, data=payload)
                blob = grpc_stubs.BlobServiceStub(ch)

                # 1) Full slow read still completes with exact bytes and digest.
                fetched = bytearray()
                async for chunk in blob.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=sid, blob_id=ref.blob_id),
                    timeout=15.0,
                ):
                    fetched.extend(chunk.data)
                assert bytes(fetched) == payload

                # 2) Start a second FetchBlob, read 1 chunk, pause so C++ outbox saturates, then cancel;
                #    server-side task must unblock cleanly and remain responsive.
                stream = blob.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=sid, blob_id=ref.blob_id),
                    timeout=15.0,
                )
                first = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert first != grpc.aio.EOF
                assert len(first.data) == chunk_bytes
                await asyncio.sleep(0.05)
                stream.cancel()

                transport = srv.native_transport
                assert transport is not None
                await _wait_for(
                    lambda: not transport._server_streams,
                    attempts=100,
                    delay_s=0.02,
                )
                assert not transport._server_streams
            finally:
                await sess_q.put(None)
                sess_stream.cancel()

    asyncio.run(_run())


def test_native_bridge_set_health_state_forwards_executor_ok_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport.set_health_state forwards explicit executor_ok and tolerates 4-arg stubs."""

    async def _run() -> None:
        transport, fake_mod = _make_stub_transport(monkeypatch)
        transport.set_health_state(
            pb.control_pb2.HEALTH_STATE_NOT_SERVING,
            message="gpu fault",
            transfer_backend="nixl",
            active_handoffs=2,
            executor_ok=False,
        )
        transport.set_health_state(
            pb.control_pb2.HEALTH_STATE_NOT_SERVING,
            message="",
            transfer_backend="nixl",
            active_handoffs=1,
        )
        assert fake_mod.health_states == [
            (pb.control_pb2.HEALTH_STATE_NOT_SERVING, "gpu fault", "nixl", 2),
            (pb.control_pb2.HEALTH_STATE_NOT_SERVING, "", "nixl", 1),
        ]
        assert fake_mod.health_executor_ok == [False, None]

        # Backward compatibility with 4-argument C++ / fake stubs that do not accept executor_ok.
        legacy_calls: list[tuple[int, str, str, int]] = []

        def _legacy_set_health_state(
            health_state: int,
            message: str = "",
            transfer_backend: str = "",
            active_handoffs: int = 0,
        ) -> None:
            legacy_calls.append((health_state, message, transfer_backend, active_handoffs))

        monkeypatch.setattr(fake_mod, "set_health_state", _legacy_set_health_state)
        transport.set_health_state(
            pb.control_pb2.HEALTH_STATE_SERVING,
            message="",
            transfer_backend="nixl",
            active_handoffs=0,
            executor_ok=True,
        )
        assert legacy_calls == [(pb.control_pb2.HEALTH_STATE_SERVING, "", "nixl", 0)]

    asyncio.run(_run())


@_requires_native
def test_native_cpp_warm_getload_rejects_malformed_request_with_invalid_argument() -> None:
    """Warm C++ GetLoad fast path parses GetLoadRequest and returns INVALID_ARGUMENT on bad bytes."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="getload-malformed-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            assert srv.native_transport is not None
            snap = pb.control_pb2.LoadInfo(sampled_at_unix_nanos=4242, inflight_handles=1)
            srv.native_transport.set_load_snapshot(snap, _refresh_steady_ts=True)

            ctl = grpc_stubs.ControlServiceStub(ch)
            ok_resp = await asyncio.wait_for(
                ctl.GetLoad(pb.control_pb2.GetLoadRequest()), timeout=3.0
            )
            assert ok_resp.sampled_at_unix_nanos == 4242

            raw_call = ch.unary_unary(
                "/trtllm.engine.v1.ControlService/GetLoad",
                request_serializer=lambda b: b,
                response_deserializer=lambda b: b,
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await asyncio.wait_for(raw_call(_BAD_PROTOBUF_BYTES), timeout=3.0)
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    asyncio.run(_run())


@_requires_native
def test_native_cpp_slow_consumer_abort_does_not_duplicate_rejected_frame_in_unsent() -> None:
    """When send_session_message() returns False on slow-consumer abort, the frame is not duplicated in C++ unsent."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="slow-consumer-no-dup-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "session_hard_unconsumed_bytes": 8 * 1024,
                "session_stall_timeout_ms": 30_000,
            },
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(
                ch, frontend_label="slow-consumer-no-dup", timeout=5.0, rpc_timeout=30.0
            )
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            stream_id = next(iter(srv.native_transport._session_streams))

            payload_tokens = list(range(1024))
            rejected_raw: bytes | None = None
            for seq in range(1, 32):
                raw = _serialize_frame_message(
                    [wire_codec.FrameRow(handle=900 + seq, seq=0, tokens=payload_tokens)],
                    frame_seq=seq,
                    iter_first=seq,
                )
                if not cpp.send_session_message(stream_id, raw, True, False, False):
                    rejected_raw = raw
                    break

            assert rejected_raw is not None, "Expected slow-consumer hard limit to reject frame"
            drained = [bytes(x) for x in cpp.drain_unsent_session_messages(stream_id)]
            assert rejected_raw not in drained
            await out_q.put(None)
            stream.cancel()

    asyncio.run(_run())


@_requires_native
def test_native_cpp_peek_frame_seq_wire_last_value_wins() -> None:
    """PeekFrameSeqWire scans full ServerMessage and Frame submessages with last-value-wins semantics."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    peek = mod._peek_frame_seq_for_test

    # Repeated frame_seq inside a single Frame submessage: last value wins.
    frame_repeated_seq = (
        _encode_varint((1 << 3) | 0)
        + _encode_varint(11)
        + _encode_varint((1 << 3) | 0)
        + _encode_varint(42)
    )
    assert peek(_encode_len_delim(2, frame_repeated_seq)) == 42

    # Split Frame submessages (field 2 repeated): later submessage overrides earlier frame_seq,
    # while a trailing Frame submessage without field 1 preserves the merged frame_seq.
    frame_only_seq_7 = _encode_varint((1 << 3) | 0) + _encode_varint(7)
    frame_only_seq_99 = _encode_varint((1 << 3) | 0) + _encode_varint(99)
    frame_only_n_rows = _encode_varint((4 << 3) | 0) + _encode_varint(1)
    assert (
        peek(_encode_len_delim(2, frame_only_seq_7) + _encode_len_delim(2, frame_only_seq_99)) == 99
    )
    assert (
        peek(_encode_len_delim(2, frame_only_seq_99) + _encode_len_delim(2, frame_only_n_rows))
        == 99
    )

    # Oneof last-field-wins: a later non-frame payload clears frame; a trailing frame restores it.
    notice_bytes = pb.session_pb2.ServerMessage(
        notice=pb.session_pb2.SessionNotice(kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING)
    ).SerializeToString()
    assert peek(_encode_len_delim(2, frame_only_seq_99) + notice_bytes) is None
    assert peek(notice_bytes + _encode_len_delim(2, frame_only_seq_7)) == 7

    # Malformed trailing bytes must fail rather than returning early on the first field.
    assert peek(_encode_len_delim(2, frame_only_seq_7) + b"\x08") is None


@_requires_native
def test_native_cpp_stop_unwinds_stalled_fetch_blob_server_stream_promptly() -> None:
    """ServerStreamReactor cancels stalled FetchBlob writes via TryCancel() during stop()."""

    async def _run() -> None:
        chunk_bytes = 64 * 1024
        total_bytes = 2 * 1024 * 1024
        payload = bytes(range(256)) * (total_bytes // 256)
        llm = FakeLLM()
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            model="blob-stop-unwind-test",
            server_impl="cpp",
            blob_chunk_bytes=chunk_bytes,
            health_check_interval_s=1.0,
        )
        await srv.start()
        try:
            cpp = _require_cpp(srv)
            cpp._set_server_stream_max_outbox_bytes_for_test(128 * 1024)
            async with grpc.aio.insecure_channel(
                srv.address, options=list(_TIGHT_HTTP2_CHANNEL_OPTIONS)
            ) as ch:
                sess_stream, sess_q, sess_accepted = await _open_native_session(
                    ch, frontend_label="blob-stop-unwind", timeout=5.0, rpc_timeout=30.0
                )
                sid = int(sess_accepted.accepted.session_id)
                ref = srv.blob_store.put_blob(session_id=sid, data=payload)
                blob = grpc_stubs.BlobServiceStub(ch)

                # Start FetchBlob and stop reading after 1 chunk so StartWrite stalls in flow control.
                fetch_stream = blob.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=sid, blob_id=ref.blob_id),
                    timeout=30.0,
                )
                first = await asyncio.wait_for(fetch_stream.read(), timeout=5.0)
                assert first != grpc.aio.EOF
                await asyncio.sleep(0.05)

                # Server stop() with a long grace deadline must unwind promptly via TryCancel()
                # instead of hanging until the 10s shutdown deadline.
                t0 = time.monotonic()
                await asyncio.wait_for(srv.stop(grace=10.0), timeout=4.0)
                elapsed = time.monotonic() - t0
                assert elapsed < 3.5

                await sess_q.put(None)
                sess_stream.cancel()
                fetch_stream.cancel()
        finally:
            await srv.stop(grace=0.5)

    asyncio.run(_run())


def test_native_bridge_upload_blob_cancel_cancels_task_and_rolls_back_undelivered_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EVT_CALL_CANCELLED cancels UploadBlob task; reply_unary()==False or late cancel rolls back blob."""

    async def _run() -> None:
        store = BlobStore(session_quota_bytes=1024 * 1024, host_quota_bytes=4 * 1024 * 1024)
        blob_servicer = BlobServiceServicer(store)
        transport, fake_mod = _make_stub_transport(monkeypatch, blob_servicer=blob_servicer)

        # 1) Stream cancelled mid-upload (total_size=0, no digest): task is cancelled and
        #    UploadBlob finally releases the quota reservation without committing any record.
        hdr_open = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=71, total_size=0)
        ).SerializeToString()
        chk1 = pb.control_pb2.UploadBlobRequest(chunk=b"partial-chunk-bytes").SerializeToString()
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    601,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    hdr_open,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    601,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    chk1,
                    [],
                ),
            ]
        )
        await _wait_for(lambda: store.session_used_bytes(71) == len(b"partial-chunk-bytes"))
        assert store.session_used_bytes(71) == len(b"partial-chunk-bytes")
        assert 601 in transport._client_streams
        _, ctx601, task601 = transport._client_streams[601]

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CALL_CANCELLED,
                    601,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                )
            ]
        )
        await asyncio.wait_for(asyncio.gather(task601, return_exceptions=True), timeout=2.0)
        assert ctx601.cancelled() is True
        assert ctx601.reply_committed is False
        assert store.session_used_bytes(71) == 0
        assert 601 not in transport._client_streams

        # 2) EOF arrived before cancel: handler commits blob, then cpp.reply_unary() returns False
        #    -> _finish_unary_reply marks ctx cancelled, sets reply_committed=False, and rolls back.
        fake_mod.reply_unary_result = False
        hdr_race = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=72, total_size=0)
        ).SerializeToString()
        chk_race = pb.control_pb2.UploadBlobRequest(chunk=b"raced-upload-bytes").SerializeToString()
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    602,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    hdr_race,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    602,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    chk_race,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    602,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
            ]
        )
        assert 602 in transport._client_streams
        _, ctx602, task602 = transport._client_streams[602]
        await asyncio.wait_for(task602, timeout=2.0)
        assert ctx602.reply_committed is False
        assert ctx602.cancelled() is True
        assert store.session_used_bytes(72) == 0
        assert 602 not in transport._client_stream_upload_sessions

        # 3) Post-reply EVT_CALL_CANCELLED: reply_unary() returned True, then C++ OnCancel emits
        #    kCallCancelled for call_id -> bridge rolls back the recorded upload commit.
        fake_mod.reply_unary_result = True
        hdr_late = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=73, total_size=0)
        ).SerializeToString()
        chk_late = pb.control_pb2.UploadBlobRequest(chunk=b"late-cancel-bytes").SerializeToString()
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    603,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    hdr_late,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    603,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    chk_late,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    603,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
            ]
        )
        _, ctx603, task603 = transport._client_streams[603]
        await asyncio.wait_for(task603, timeout=2.0)
        assert ctx603.reply_committed is True
        assert store.session_used_bytes(73) > 0

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CALL_CANCELLED,
                    603,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                )
            ]
        )
        assert store.session_used_bytes(73) == 0
        assert 603 not in transport._recent_upload_commits

        # 4) Legacy stub returning None from reply_unary is treated as committed (not rolled back).
        fake_mod.reply_unary_result = None
        hdr_legacy = pb.control_pb2.UploadBlobRequest(
            header=pb.control_pb2.UploadBlobHeader(session_id=74, total_size=0)
        ).SerializeToString()
        chk_legacy = pb.control_pb2.UploadBlobRequest(chunk=b"legacy-stub-ok").SerializeToString()
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    604,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    hdr_legacy,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_MSG,
                    604,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    chk_legacy,
                    [],
                ),
                (
                    fake_mod.EVT_CLIENT_STREAM_EOF,
                    604,
                    "/trtllm.engine.v1.BlobService/UploadBlob",
                    b"",
                    [],
                ),
            ]
        )
        _, ctx604, task604 = transport._client_streams[604]
        await asyncio.wait_for(task604, timeout=2.0)
        assert ctx604.reply_committed is True
        assert store.session_used_bytes(74) > 0

        # 5) Fallback rollback via store._release_blob_id_any_session when session_id is unknown.
        orphan_loc = store.put_blob(session_id=75, data=b"orphan-upload-bytes")
        assert store.session_used_bytes(75) == len(b"orphan-upload-bytes")
        transport._rollback_upload_blob_response(
            pb.control_pb2.UploadBlobResponse(blob=orphan_loc),
            session_id=0,
        )
        assert store.session_used_bytes(75) == 0

    asyncio.run(_run())


def test_native_bridge_extra_channel_args_validation_and_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport validates extra_channel_args types and forwards valid entries to C++."""
    fake_mod = _FakeNativeMod()
    monkeypatch.setattr(
        "tensorrt_llm.executor.grpc.native_server.load_native_module",
        lambda: fake_mod,
    )

    transport = NativeEngineTransport(
        bind_address="127.0.0.1:0",
        session_servicer=_DummySession(),
        control_servicer=_DummyControl(),
        blob_servicer=_DummyBlob(),
        max_receive_message_bytes=1024 * 1024,
        max_send_message_bytes=2 * 1024 * 1024,
        extra_channel_args=[
            ("grpc.keepalive_time_ms", 15000),
            ("grpc.primary_user_agent", "trtllm-test-agent"),
            # Message-length keys are filtered out because recv/send sizes pass separately.
            ("grpc.max_receive_message_length", 12345),
            ("grpc.max_send_message_length", 67890),
        ],
    )
    assert transport.port == 43210
    assert fake_mod.init_extra_channel_args == [
        [
            ("grpc.keepalive_time_ms", 15000),
            ("grpc.primary_user_agent", "trtllm-test-agent"),
        ]
    ]

    bad_cases: list[Sequence[tuple[object, object]]] = [
        [("", 1)],
        [(123, 1)],
        [("grpc.keepalive_time_ms", True)],
        [("grpc.keepalive_time_ms", 1.5)],
        [("grpc.keepalive_time_ms", None)],
        [("grpc.keepalive_time_ms", 1 << 40)],
    ]
    for bad_args in bad_cases:
        with pytest.raises(ValueError):
            NativeEngineTransport(
                bind_address="127.0.0.1:0",
                session_servicer=_DummySession(),
                control_servicer=_DummyControl(),
                blob_servicer=_DummyBlob(),
                extra_channel_args=bad_args,
            )


def test_native_bridge_begin_draining_rejects_new_sessions_with_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """begin_draining() on transport or session servicer rejects new EVT_SESSION_OPENED with UNAVAILABLE."""

    async def _run() -> None:
        class _DrainFlagSession(_DummySession):
            def __init__(self) -> None:
                self._draining = False

            def is_draining(self) -> bool:
                return self._draining

        servicer = _DrainFlagSession()
        transport, fake_mod = _make_stub_transport(monkeypatch, session_servicer=servicer)

        # 1) Servicer enters draining before transport.stop() is called: reject with UNAVAILABLE.
        servicer._draining = True
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 801, "", b"", [])])
        assert 801 not in transport._session_streams
        assert (
            801,
            grpc.StatusCode.UNAVAILABLE.value[0],
            "server shutting down",
        ) in fake_mod.finished_sessions

        # 2) Explicit transport.begin_draining() rejects new sessions even if servicer flag is False.
        servicer._draining = False
        transport.begin_draining()
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 802, "", b"", [])])
        assert 802 not in transport._session_streams
        assert (
            802,
            grpc.StatusCode.UNAVAILABLE.value[0],
            "server shutting down",
        ) in fake_mod.finished_sessions

    asyncio.run(_run())


def test_native_bridge_non_utf8_method_bytes_and_unary_cancel_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-UTF-8 method bytes keep healthy events; EVT_CALL_CANCELLED marks unary ctx safely."""

    async def _run() -> None:
        kv_started = asyncio.Event()
        kv_release = asyncio.Event()
        kv_saw_cancel: list[bool] = []
        admin_started = asyncio.Event()
        admin_release = asyncio.Event()
        admin_saw_cancel_exc = False
        admin_saw_ctx_cancelled: list[bool] = []
        info_calls = 0

        class _CancelAwareControl(_DummyControl):
            async def GetInfo(
                self, _req: ProtoMessage, _ctx: _NativeServicerContext
            ) -> ProtoMessage:
                nonlocal info_calls
                info_calls += 1
                return pb.control_pb2.GetInfoResponse()

            async def GetKvEvents(
                self, _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> ProtoMessage:
                kv_started.set()
                await kv_release.wait()
                kv_saw_cancel.append(ctx.cancelled())
                return pb.stats_pb2.KvEventBatch()

            async def Admin(self, _req: ProtoMessage, ctx: _NativeServicerContext) -> ProtoMessage:
                nonlocal admin_saw_cancel_exc
                admin_started.set()
                try:
                    await admin_release.wait()
                except asyncio.CancelledError:
                    admin_saw_cancel_exc = True
                    raise
                admin_saw_ctx_cancelled.append(ctx.cancelled())
                return pb.control_pb2.AdminResponse()

        transport, fake_mod = _make_stub_transport(
            monkeypatch, control_servicer=_CancelAwareControl()
        )

        # 1) Non-UTF-8 raw bytes method alongside a healthy GetInfo in the same batch.
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_UNARY_CALL,
                    901,
                    b"/trtllm.engine.v1.ControlService/\xff",
                    b"",
                    [],
                ),
                (
                    fake_mod.EVT_UNARY_CALL,
                    902,
                    "/trtllm.engine.v1.ControlService/GetInfo",
                    pb.control_pb2.GetInfoRequest().SerializeToString(),
                    [],
                ),
            ]
        )
        await _wait_for(lambda: info_calls == 1 and bool(fake_mod.failed_calls))
        assert info_calls == 1
        assert any(
            cid == 901 and code == grpc.StatusCode.UNIMPLEMENTED.value[0]
            for cid, code, _ in fake_mod.failed_calls
        )
        assert any(cid == 902 for cid, _ in fake_mod.replied_unaries)

        # 2) Unary call tracking and EVT_CALL_CANCELLED: marks ctx cancelled for both GetKvEvents
        #    and Admin without hard-cancelling Admin mid-flight.
        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_UNARY_CALL,
                    903,
                    "/trtllm.engine.v1.ControlService/GetKvEvents",
                    pb.control_pb2.GetKvEventsRequest().SerializeToString(),
                    [],
                ),
                (
                    fake_mod.EVT_UNARY_CALL,
                    904,
                    "/trtllm.engine.v1.ControlService/Admin",
                    pb.control_pb2.AdminRequest().SerializeToString(),
                    [],
                ),
            ]
        )
        await asyncio.wait_for(kv_started.wait(), timeout=2.0)
        await asyncio.wait_for(admin_started.wait(), timeout=2.0)
        assert 903 in transport._unary_calls
        assert 904 in transport._unary_calls
        kv_ctx, kv_task = transport._unary_calls[903]
        admin_ctx, admin_task = transport._unary_calls[904]

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CALL_CANCELLED,
                    903,
                    "/trtllm.engine.v1.ControlService/GetKvEvents",
                    b"",
                    [],
                ),
                (
                    fake_mod.EVT_CALL_CANCELLED,
                    904,
                    "/trtllm.engine.v1.ControlService/Admin",
                    b"",
                    [],
                ),
            ]
        )
        assert kv_ctx.cancelled() is True
        assert admin_ctx.cancelled() is True
        # Admin task must NOT be hard-cancelled mid-flight.
        await asyncio.sleep(0)
        assert not admin_task.cancelled()

        kv_release.set()
        admin_release.set()
        await asyncio.wait_for(asyncio.gather(kv_task, admin_task), timeout=2.0)
        assert kv_saw_cancel == [True]
        assert admin_saw_cancel_exc is False
        assert admin_saw_ctx_cancelled == [True]
        assert 903 not in transport._unary_calls
        assert 904 not in transport._unary_calls

    asyncio.run(_run())


@_requires_native
def test_native_cpp_control_allowlist_and_non_utf8_path_isolated() -> None:
    """Unknown or non-UTF-8 ControlService paths return UNIMPLEMENTED in C++ without dropping GetInfo."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="allowlist-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            assert srv.native_transport is not None
            ctl = grpc_stubs.ControlServiceStub(ch)

            # 1) Unknown ControlService path returns UNIMPLEMENTED directly in C++.
            unknown_call = ch.unary_unary(
                "/trtllm.engine.v1.ControlService/NoSuchRpc",
                request_serializer=lambda b: b,
                response_deserializer=lambda b: b,
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await asyncio.wait_for(unknown_call(b""), timeout=3.0)
            assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED

            # 2) Non-UTF-8 path alongside concurrent GetInfo does not drop GetInfo.
            bad_utf8_call = ch.unary_unary(
                "/trtllm.engine.v1.ControlService/\xff",
                request_serializer=lambda b: b,
                response_deserializer=lambda b: b,
            )

            async def _invoke_bad_utf8() -> bytes:
                return await bad_utf8_call(b"", timeout=3.0)

            bad_task = asyncio.create_task(_invoke_bad_utf8())
            info = await asyncio.wait_for(ctl.GetInfo(pb.control_pb2.GetInfoRequest()), timeout=3.0)
            assert info.capabilities.model.name == "allowlist-test"
            with pytest.raises(grpc.aio.AioRpcError) as bad_exc:
                await asyncio.wait_for(bad_task, timeout=3.0)
            assert bad_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            # 3) Every method in CONTROL_SERVICE_METHODS and BLOB_SERVICE_METHODS is routed
            #    (none gets C++ "unknown method" UNIMPLEMENTED).
            if srv.native_transport._load_refresh_task is not None:
                srv.native_transport._load_refresh_task.cancel()
                await asyncio.gather(
                    srv.native_transport._load_refresh_task, return_exceptions=True
                )
                srv.native_transport._load_refresh_task = None
            cpp = _require_cpp(srv)
            cpp.set_load_snapshot(b"")
            fallback_load = await asyncio.wait_for(
                ctl.GetLoad(pb.control_pb2.GetLoadRequest()), timeout=3.0
            )
            assert fallback_load.sampled_at_unix_nanos > 0

            for spec in grpc_stubs.CONTROL_SERVICE_METHODS.values():
                if spec.cardinality != "unary_unary":
                    continue
                raw_unary = ch.unary_unary(
                    spec.full_path,
                    request_serializer=lambda b: b,
                    response_deserializer=lambda b: b,
                )
                try:
                    await asyncio.wait_for(raw_unary(b""), timeout=3.0)
                except grpc.aio.AioRpcError as rpc_err:
                    assert "unknown method" not in (rpc_err.details() or "").lower(), (
                        f"ControlService method {spec.full_path} rejected as unknown"
                    )

    asyncio.run(_run())


@_requires_native
def test_native_cpp_non_ok_finish_preserves_exact_status_over_healthy_inflight_write() -> None:
    """Non-OK finish_session waits for a healthy in-flight write so client sees exact UNAVAILABLE/INVALID_ARGUMENT."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="b15-status-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 500,
            },
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(ch, frontend_label="b15-client")
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            stream_id = next(iter(srv.native_transport._session_streams))

            raw = _serialize_frame_message(
                [wire_codec.FrameRow(handle=1, seq=0, tokens=[1, 2, 3])],
                frame_seq=1,
                iter_first=1,
            )
            assert cpp.send_session_message(stream_id, raw, True, False, False)
            cpp.finish_session(
                stream_id,
                grpc.StatusCode.INVALID_ARGUMENT.value[0],
                "protocol violation",
            )

            err_code: grpc.StatusCode | None = None
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=3.0)
                    if msg == grpc.aio.EOF:
                        break
            except grpc.aio.AioRpcError as exc:
                err_code = exc.code()
            if err_code is None:
                err_code = await stream.code()
            assert err_code == grpc.StatusCode.INVALID_ARGUMENT
            await out_q.put(None)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_extra_channel_args_forwarded_and_validated() -> None:
    """Compiled NativeEngineGrpcServer accepts valid extra_channel_args and rejects invalid types."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    srv = mod.NativeEngineGrpcServer(
        "127.0.0.1:0",
        4 * 1024 * 1024,
        "",
        4 * 1024 * 1024,
        [("grpc.keepalive_time_ms", 20000), ("grpc.primary_user_agent", "trtllm-cpp-test")],
    )
    try:
        assert srv.port > 0
    finally:
        srv.stop(0.2)

    bad_args: list[tuple[str, int | str]] = [("grpc.keepalive_time_ms", True)]
    with pytest.raises(ValueError):
        mod.NativeEngineGrpcServer(
            "127.0.0.1:0",
            4 * 1024 * 1024,
            "",
            4 * 1024 * 1024,
            bad_args,
        )


@_requires_native
def test_native_cpp_unary_on_cancel_propagates_to_python_context() -> None:
    """Cancelling an in-flight unary RPC pushes EVT_CALL_CANCELLED so Python observes ctx.cancelled()."""

    async def _run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        observed_cancelled: list[bool] = []

        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="unary-cancel-cpp",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
        ) as (srv, ch):
            assert srv.native_transport is not None

            async def _slow_get_info(
                _req: ProtoMessage, ctx: _NativeServicerContext
            ) -> ProtoMessage:
                started.set()
                await _wait_for(lambda: ctx.cancelled(), attempts=150, delay_s=0.01)
                observed_cancelled.append(ctx.cancelled())
                release.set()
                return pb.control_pb2.GetInfoResponse()

            srv.native_transport._unary_handlers["/trtllm.engine.v1.ControlService/GetInfo"] = (
                pb.control_pb2.GetInfoRequest,
                _slow_get_info,
            )

            ctl = grpc_stubs.ControlServiceStub(ch)
            call = ctl.GetInfo(pb.control_pb2.GetInfoRequest(), timeout=5.0)
            await asyncio.wait_for(started.wait(), timeout=3.0)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await asyncio.wait_for(release.wait(), timeout=3.0)
            assert observed_cancelled == [True]

    asyncio.run(_run())


def test_native_bridge_stop_bounds_hung_session_release_undelivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hung release_undelivered_raw_messages in _run_session_stream finally never deadlocks stop()."""

    async def _run() -> None:
        release_started = asyncio.Event()
        release_cancelled = asyncio.Event()

        class _HungReleaseSession:
            async def Stream(
                self, req_iter: AsyncIterator[ProtoMessage], _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                async for _ in req_iter:
                    pass
                yield pb.session_pb2.ServerMessage(
                    frame=wire_codec.encode_frame(
                        [wire_codec.FrameRow(handle=1, tokens=[9])],
                        frame_seq=1,
                        iter_first=1,
                    )
                )

            async def release_undelivered_raw_messages(self, _raws: list[bytes]) -> int:
                release_started.set()
                try:
                    await asyncio.sleep(60.0)
                except asyncio.CancelledError:
                    release_cancelled.set()
                    raise
                return 0

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            session_servicer=_HungReleaseSession(),
        )
        transport._cleanup_timeout_s = 0.12

        # Active stream hits send failure and enters _run_session_stream finally with a hung release.
        fake_mod.send_session_message_result = False
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_OPENED, 951, "", b"", [])])
        transport._dispatch_session_events([(fake_mod.EVT_SESSION_CLIENT_EOF, 951, "", b"", [])])
        await asyncio.wait_for(release_started.wait(), timeout=2.0)

        t0 = time.monotonic()
        await asyncio.wait_for(transport.stop(grace=0.05), timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert transport._terminated.is_set()
        assert release_cancelled.is_set()

    asyncio.run(_run())


def test_native_bridge_server_stream_cancel_cancels_blocked_handler_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EVT_CALL_CANCELLED cancels blocked server-stream handler task promptly."""

    async def _run() -> None:
        stream_started = asyncio.Event()
        stream_cancelled = asyncio.Event()

        class _BlockingKvControl(_DummyControl):
            async def SubscribeKvEvents(
                self, _req: ProtoMessage, _ctx: _NativeServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                stream_started.set()
                try:
                    await asyncio.sleep(60.0)
                    yield pb.stats_pb2.KvEventBatch()
                except asyncio.CancelledError:
                    stream_cancelled.set()
                    raise

        transport, fake_mod = _make_stub_transport(
            monkeypatch,
            control_servicer=_BlockingKvControl(),
        )

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_SERVER_STREAM_OPEN,
                    961,
                    "/trtllm.engine.v1.ControlService/SubscribeKvEvents",
                    pb.control_pb2.SubscribeKvEventsRequest().SerializeToString(),
                    [],
                )
            ]
        )
        await asyncio.wait_for(stream_started.wait(), timeout=2.0)
        assert 961 in transport._server_streams
        ctx961, task961 = transport._server_streams[961]

        transport._dispatch_control_events(
            [
                (
                    fake_mod.EVT_CALL_CANCELLED,
                    961,
                    "/trtllm.engine.v1.ControlService/SubscribeKvEvents",
                    b"",
                    [],
                )
            ]
        )
        await asyncio.wait_for(stream_cancelled.wait(), timeout=2.0)
        await asyncio.wait_for(asyncio.gather(task961, return_exceptions=True), timeout=2.0)
        assert ctx961.cancelled() is True
        assert 961 not in transport._server_streams
        assert any(
            cid == 961 and code == grpc.StatusCode.CANCELLED.value[0]
            for cid, code, _ in fake_mod.finished_server_streams
        )

    asyncio.run(_run())


def test_native_bridge_double_start_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport.start() rejects double-start without spawning duplicate pump threads."""

    async def _run() -> None:
        transport, fake_mod = _make_stub_transport(monkeypatch)
        transport._loop = None
        fake_mod.session_event_responses = [None]
        fake_mod.control_event_responses = [None]

        await transport.start()
        first_session_thread = transport._session_thread
        first_control_thread = transport._control_thread
        first_refresh_task = transport._load_refresh_task
        try:
            with pytest.raises(RuntimeError, match="already been started"):
                await transport.start()
            assert transport._session_thread is first_session_thread
            assert transport._control_thread is first_control_thread
            assert transport._load_refresh_task is first_refresh_task
        finally:
            await transport.stop(grace=0.1)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_startup_health_stays_starting_until_first_probe() -> None:
    """Fresh NativeEngineGrpcServer reports HEALTH_STATE_STARTING and executor_ok=False before set_health_state."""

    async def _run() -> None:
        from tensorrt_llm.executor.grpc.native_server import load_native_module

        mod = load_native_module()
        assert mod is not None
        cpp = mod.NativeEngineGrpcServer("127.0.0.1:0", 4 * 1024 * 1024, "")
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{cpp.port}") as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                hlth = health_pb2_grpc.HealthStub(ch)

                h_start = await asyncio.wait_for(
                    ctl.Health(pb.control_pb2.HealthRequest(probe=False)), timeout=3.0
                )
                assert h_start.state == pb.control_pb2.HEALTH_STATE_STARTING
                checks_start = {c.name: c for c in h_start.checks}
                assert checks_start["executor_loop"].ok is False
                assert checks_start["adapter"].ok is True

                readiness = await asyncio.wait_for(
                    hlth.Check(health_pb2.HealthCheckRequest(service="readiness")), timeout=3.0
                )
                assert readiness.status == health_pb2.HealthCheckResponse.NOT_SERVING

                cpp.set_health_state(pb.control_pb2.HEALTH_STATE_SERVING, "", "", 0, True)
                h_serving = await asyncio.wait_for(
                    ctl.Health(pb.control_pb2.HealthRequest(probe=False)), timeout=3.0
                )
                assert h_serving.state == pb.control_pb2.HEALTH_STATE_SERVING
                checks_serving = {c.name: c for c in h_serving.checks}
                assert checks_serving["executor_loop"].ok is True
        finally:
            cpp.stop(0.2)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_peek_engine_dead_notice_merged_chunks_preserve_kind() -> None:
    """PeekEngineDeadNoticeWire preserves ENGINE_DEAD across merged notice chunks without kind."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    peek_dead = mod._peek_engine_dead_notice_for_test

    notice_dead_kind = _encode_varint((1 << 3) | 0) + _encode_varint(
        pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
    )
    notice_draining_kind = _encode_varint((1 << 3) | 0) + _encode_varint(
        pb.session_pb2.SESSION_NOTICE_KIND_DRAINING
    )
    notice_msg_only = _encode_len_delim(3, b"fatal crash details")

    # Merged notice field 4: first chunk sets kind=ENGINE_DEAD, second chunk only sets message.
    assert (
        peek_dead(_encode_len_delim(4, notice_dead_kind) + _encode_len_delim(4, notice_msg_only))
        is True
    )
    # Later notice chunk explicitly overriding kind to DRAINING clears ENGINE_DEAD.
    assert (
        peek_dead(
            _encode_len_delim(4, notice_dead_kind) + _encode_len_delim(4, notice_draining_kind)
        )
        is False
    )
    # Notice without kind at all is not ENGINE_DEAD.
    assert peek_dead(_encode_len_delim(4, notice_msg_only)) is False


@_requires_native
def test_native_cpp_stop_unwinds_stalled_non_ok_session_promptly() -> None:
    """NativeEngineGrpcServer.stop() cancels stalled non-OK SessionReactor instead of hanging full deadline."""

    async def _run() -> None:
        llm = FakeLLM()
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            model="session-stop-unwind-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 100,
            },
        )
        await srv.start()
        try:
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            async with grpc.aio.insecure_channel(
                srv.address, options=list(_TIGHT_HTTP2_CHANNEL_OPTIONS)
            ) as ch:
                sess_stream, sess_q, _ = await _open_native_session(
                    ch, frontend_label="stalled-session", timeout=5.0, rpc_timeout=30.0
                )
                stream_id = next(iter(srv.native_transport._session_streams))

                # Flood outbound frames without reading so StartWrite() stalls in HTTP/2 flow control.
                big_tokens = [42] * 32768
                for seq in range(1, 32):
                    raw = _serialize_frame_message(
                        [wire_codec.FrameRow(handle=1, seq=0, tokens=big_tokens)],
                        frame_seq=seq,
                        iter_first=seq,
                    )
                    if not cpp.send_session_message(stream_id, raw, True, False, False):
                        break
                # Wait past the 100ms non-OK write-cancel grace bound while StartWrite stays stalled.
                await asyncio.sleep(0.25)

                t0 = time.monotonic()
                await asyncio.wait_for(srv.stop(grace=10.0), timeout=4.0)
                elapsed = time.monotonic() - t0
                assert elapsed < 3.5

                await sess_q.put(None)
                sess_stream.cancel()
        finally:
            await srv.stop(grace=0.5)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_stop_unwinds_fresh_non_ok_stalled_session_under_500ms() -> None:
    """stop() immediately cancels a non-OK stalled SessionReactor even when StartWrite started <500ms ago."""

    async def _run() -> None:
        llm = FakeLLM()
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            model="session-stop-fresh-non-ok-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 30000,
            },
        )
        await srv.start()
        try:
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            async with grpc.aio.insecure_channel(
                srv.address, options=list(_TIGHT_HTTP2_CHANNEL_OPTIONS)
            ) as ch:
                sess_stream, sess_q, _ = await _open_native_session(
                    ch, frontend_label="fresh-stalled-non-ok", timeout=5.0, rpc_timeout=30.0
                )
                stream_id = next(iter(srv.native_transport._session_streams))

                big_tokens = [42] * 32768
                for seq in range(1, 32):
                    raw = _serialize_frame_message(
                        [wire_codec.FrameRow(handle=1, seq=0, tokens=big_tokens)],
                        frame_seq=seq,
                        iter_first=seq,
                    )
                    if not cpp.send_session_message(stream_id, raw, True, False, False):
                        break
                # Mark session non-OK (drainOutboxBeforeFinish=false) immediately (<500ms after write start)
                # and stop with a 10s deadline: must unwind immediately instead of stalling 10s.
                cpp.finish_session(
                    stream_id, int(grpc.StatusCode.UNAVAILABLE.value[0]), "forced stop"
                )

                t0 = time.monotonic()
                await asyncio.wait_for(srv.stop(grace=10.0), timeout=4.0)
                elapsed = time.monotonic() - t0
                assert elapsed < 3.5

                await sess_q.put(None)
                sess_stream.cancel()
        finally:
            await srv.stop(grace=0.5)

    asyncio.run(_run())


@_requires_native
def test_native_cpp_large_frame_skips_coalesce_when_pair_exceeds_max_frame_bytes() -> None:
    """SessionReactor skips coalescing when two backlogged frames exceed max_frame_bytes."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="large-frame-no-coalesce",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "max_frame_bytes": 1024,
                "merge_unconsumed_frames": 1,
                "merge_unconsumed_bytes": 1,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 0,
            },
        ) as (srv, ch):
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            sess_stream, sess_q, _ = await _open_native_session(
                ch, frontend_label="large-frame-client"
            )
            stream_id = next(iter(srv.native_transport._session_streams))

            # Each frame is > 600 bytes, so two frames together exceed max_frame_bytes=1024.
            large_tokens = [7] * 180
            for seq in range(1, 5):
                raw = _serialize_frame_message(
                    [wire_codec.FrameRow(handle=seq, seq=0, tokens=large_tokens)],
                    frame_seq=seq,
                    iter_first=seq,
                )
                assert len(raw) > 600
                assert cpp.send_session_message(stream_id, raw, True, False, False)

            received_seqs: list[int] = []
            while len(received_seqs) < 4:
                msg = await asyncio.wait_for(sess_stream.read(), timeout=3.0)
                assert msg != grpc.aio.EOF
                if msg.WhichOneof("payload") == "frame":
                    received_seqs.append(int(msg.frame.frame_seq))
            assert received_seqs == [1, 2, 3, 4]
            assert srv.native_transport.coalesced_frame_count == 0
            await sess_q.put(None)
            sess_stream.cancel()

    asyncio.run(_run())


def test_cr3_04_native_start_stops_cpp_listener_on_pump_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NativeEngineTransport.start() stops the C++ server if a pump thread fails to start."""
    import threading

    async def _run() -> None:
        transport, _fake_mod = _make_stub_transport(monkeypatch)
        cpp_handle = transport._cpp
        assert cpp_handle is not None
        orig_start = threading.Thread.start
        calls = 0

        def _fail_second_start(self_t: threading.Thread) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated control pump thread failure")
            orig_start(self_t)

        monkeypatch.setattr(threading.Thread, "start", _fail_second_start)
        with pytest.raises(RuntimeError, match="simulated control pump thread failure"):
            await transport.start()

        assert len(getattr(cpp_handle, "stop_calls", ())) == 1
        assert transport._cpp is None
        assert transport._stopped is True
        await asyncio.wait_for(transport.wait_for_termination(), timeout=1.0)
        with pytest.raises(RuntimeError, match="failed start"):
            await transport.start()

    asyncio.run(_run())


def test_native_stop_uses_dedicated_thread_and_queue_holds_intake_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cpp.stop() bypasses saturated default executor and _QueueAsyncIterator holds intake budget."""
    import concurrent.futures

    from tensorrt_llm.executor.grpc.native_server import _PumpIntakeBudget, _QueueAsyncIterator

    async def _run() -> None:
        # 1) Dedicated shutdown thread: saturate a 1-worker default ThreadPoolExecutor and ensure
        #    transport.stop() still runs cpp.stop() without deadlocking on the pool.
        loop = asyncio.get_running_loop()
        tiny_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        prev_pool = getattr(loop, "_default_executor", None)
        loop.set_default_executor(tiny_pool)
        release_blocker = threading.Event()
        blocker_entered = threading.Event()

        def _saturate_pool() -> None:
            blocker_entered.set()
            release_blocker.wait(timeout=5.0)

        blocker_fut = loop.run_in_executor(None, _saturate_pool)
        try:
            assert await asyncio.to_thread(lambda: True) if False else True
            while not blocker_entered.is_set():
                await asyncio.sleep(0.01)

            transport, _fake_mod = _make_stub_transport(monkeypatch)
            cpp_handle = transport._cpp
            assert cpp_handle is not None
            transport._started = True
            await asyncio.wait_for(transport.stop(grace=0.5), timeout=2.0)
            assert len(getattr(cpp_handle, "stop_calls", ())) == 1
        finally:
            release_blocker.set()
            await blocker_fut
            if prev_pool is not None:
                loop.set_default_executor(prev_pool)
            else:
                setattr(loop, "_default_executor", None)
            tiny_pool.shutdown(wait=True)

        # 2) Intake budget credit transfers to _QueueAsyncIterator until consumed or cleared.
        budget = _PumpIntakeBudget(max_items=2, max_bytes=100)
        q_iter = _QueueAsyncIterator(loop, on_release_budget=budget.release)
        msg1 = pb.session_pb2.ClientMessage()
        msg2 = pb.session_pb2.ClientMessage()
        budget.charge(2, 80)
        assert q_iter.push_on_loop(msg1, budget_items=1, budget_bytes=30)
        assert q_iter.push_on_loop(msg2, budget_items=1, budget_bytes=50)
        assert budget._pending_items == 2
        assert budget._pending_bytes == 80

        got1 = await q_iter.__anext__()
        assert got1 is msg1
        assert budget._pending_items == 1
        assert budget._pending_bytes == 50

        q_iter.clear_and_close()
        assert budget._pending_items == 0
        assert budget._pending_bytes == 0

    asyncio.run(_run())


@_requires_native
def test_native_cpp_coalesce_rejects_short_csr_and_malformed_dst_columns() -> None:
    """C++ coalesce validates dst/src columns upfront and handles short (<4B) CSR offset buffers."""
    from tensorrt_llm.executor.grpc.native_server import load_native_module

    mod = load_native_module()
    assert mod is not None
    coalesce = mod._coalesce_frames_for_test

    valid_src = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=1, seq=0, tokens=[10])],
        frame_seq=2,
        iter_first=2,
        iter_last=2,
    )

    # 1) Corrupted dst with 1-byte (<4B) token_offsets must be rejected cleanly (no OOB read).
    corrupt_dst = pb.output_pb2.Frame()
    corrupt_dst.CopyFrom(valid_src)
    corrupt_dst.frame_seq = 1
    corrupt_dst.token_offsets = b"\x00"  # < 4 bytes and invalid CSR
    assert (
        coalesce(corrupt_dst.SerializeToString(), valid_src.SerializeToString(), 8, 1024 * 1024)
        is None
    )

    # 2) Corrupted dst with truncated handle column must also be rejected even on append path.
    bad_handles_dst = pb.output_pb2.Frame()
    bad_handles_dst.CopyFrom(valid_src)
    bad_handles_dst.frame_seq = 1
    bad_handles_dst.handle = b"\x01\x02"  # wrong length for n_rows=1
    assert (
        coalesce(
            bad_handles_dst.SerializeToString(),
            valid_src.SerializeToString(),
            8,
            1024 * 1024,
        )
        is None
    )

    # 3) max_bytes=0 still enforces INT_MAX without overflowing or breaking normal coalescing.
    valid_dst = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=1, seq=0, tokens=[10])],
        frame_seq=1,
        iter_first=1,
        iter_last=1,
    )
    merged = coalesce(valid_dst.SerializeToString(), valid_src.SerializeToString(), 8, 0)
    assert merged is not None
    merged_rows = wire_codec.decode_frame(pb.output_pb2.Frame.FromString(merged))
    assert len(merged_rows) == 1
    assert merged_rows[0].tokens == [10, 10]


@_requires_native
def test_native_cpp_server_stream_abort_preserves_application_status_after_yield() -> None:
    """Server-stream RPC aborting after yielding a message preserves its non-OK status & details."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="stream-abort-status-test",
            server_impl="cpp",
            grace=1.0,
        ) as (srv, ch):

            async def _yielding_then_aborting(
                _req: ProtoMessage, ctx: grpc.aio.ServicerContext
            ) -> AsyncIterator[ProtoMessage]:
                yield pb.stats_pb2.KvEventBatch(events=[], truncated=False)
                await ctx.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "explicit stream application error",
                )

            assert srv.native_transport is not None
            srv.native_transport._server_stream_handlers[
                "/trtllm.engine.v1.ControlService/SubscribeKvEvents"
            ] = (pb.control_pb2.SubscribeKvEventsRequest, _yielding_then_aborting)

            ctl = grpc_stubs.ControlServiceStub(ch)
            call = ctl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest())
            first = await asyncio.wait_for(call.read(), timeout=3.0)
            assert first != grpc.aio.EOF
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await asyncio.wait_for(call.read(), timeout=3.0)
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "explicit stream application error" in (exc_info.value.details() or "")

    asyncio.run(_run())


@_requires_native
def test_native_cpp_stalled_slow_consumer_preserves_unavailable_after_server_ends_call() -> None:
    """Unread slow consumer sees UNAVAILABLE (not CANCELLED) even after server cancels stalled write."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            model="stalled-slow-consumer-status-test",
            server_impl="cpp",
            health_check_interval_s=1.0,
            grace=1.0,
            limits_overrides={
                "merge_unconsumed_frames": 0,
                "merge_unconsumed_bytes": 0,
                "session_hard_unconsumed_bytes": 64 * 1024 * 1024,
                "session_stall_timeout_ms": 100,
            },
            channel_options=_TIGHT_HTTP2_CHANNEL_OPTIONS,
        ) as (srv, ch):
            stream, out_q, _ = await _open_native_session(
                ch, frontend_label="stalled-slow-consumer", timeout=5.0, rpc_timeout=30.0
            )
            cpp = _require_cpp(srv)
            assert srv.native_transport is not None
            stream_id = next(iter(srv.native_transport._session_streams))

            # Flood outbound frames without reading so StartWrite() stalls in HTTP/2 flow control
            # and slow-consumer stall timeout triggers non-OK context cancellation.
            big_tokens = [7] * 32768
            for seq in range(1, 32):
                raw = _serialize_frame_message(
                    [wire_codec.FrameRow(handle=1, seq=0, tokens=big_tokens)],
                    frame_seq=seq,
                    iter_first=seq,
                )
                if not cpp.send_session_message(stream_id, raw, True, False, False):
                    break

            # Keep the client completely unread until the server has ended and evicted the call.
            await _wait_for(
                lambda: not cpp._session_stats_for_test(stream_id)["found"],
                attempts=200,
                delay_s=0.02,
            )
            assert cpp._session_stats_for_test(stream_id)["found"] is False

            # Reading now must observe UNAVAILABLE with the slow-consumer detail, never CANCELLED.
            err_code: grpc.StatusCode | None = None
            err_details = ""
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                    if msg == grpc.aio.EOF:
                        break
            except grpc.aio.AioRpcError as exc:
                err_code = exc.code()
                err_details = exc.details() or ""
            assert err_code == grpc.StatusCode.UNAVAILABLE, (
                f"Expected UNAVAILABLE, got {err_code} ({err_details!r})"
            )
            assert "slow consumer" in err_details.lower()

            await out_q.put(None)

    asyncio.run(_run())
