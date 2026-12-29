# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for remote gRPC clock calibration, GetLoad, and FrontendPostprocPool."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.request import GenerationRequest, PostprocArgs, PostprocParams
from tensorrt_llm.executor.utils import PostprocWorkerConfig
from tensorrt_llm.llmapi.engine_client.grpc.clock_sync import MonotonicClockCalibrator
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.llmapi.tokenizer import TokenizerBase
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.perf_metrics import (
    CLOCK_SYNC_HEADER,
    CROSS_HOST_ORDERING_INDETERMINABLE,
    ENGINE_CLOCK_SYNC_HEADER,
    adjusted_clock_from_headers,
    assess_cross_host_ordering,
    build_clock_sync_header,
    build_metrics_headers,
    build_metrics_record_from_headers,
    build_request_metrics_record,
    clock_sync_error_bound_from_headers,
    clock_sync_from_headers,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_C = pb.common_pb2
_ServicerCtx = grpc.aio.ServicerContext[object, object]


class _MockTok(TokenizerBase):
    name_or_path = "mock-clock-tok"
    _VOCAB = {0: "", 1: "<bos>", 2: "<eos>", 10: "hello", 11: " world", 12: " STOP", 13: " tail"}

    @property
    def vocab_size(self) -> int:
        return 64

    @property
    def eos_token_id(self) -> int:
        return 2

    @property
    def bos_token_id(self) -> int:
        return 1

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def tokenizer(self) -> _MockTok:
        return self

    def __len__(self) -> int:
        return 64

    def encode(self, text: str, add_special_tokens: bool = False, **_kwargs: object) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        if "STOP" in text:
            return [12]
        return [10]

    def decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = True,
        **_kwargs: object,
    ) -> str:
        del skip_special_tokens
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return "".join(self._VOCAB.get(i, f"<{i}>") for i in ids)

    def convert_ids_to_tokens(
        self, ids: int | list[int], skip_special_tokens: bool = False
    ) -> str | list[str]:
        del skip_special_tokens
        if isinstance(ids, int):
            return self._VOCAB.get(ids, f"<{ids}>")
        return [self._VOCAB.get(i, f"<{i}>") for i in ids]


@dataclasses.dataclass
class _MockEngineState:
    caps: pb.capabilities_pb2.Capabilities
    clock_shift_ns: int = 0
    omit_host_clock: bool = False
    tokens_to_emit: tuple[int, ...] = (10, 11)
    omit_final_row: bool = False
    kv_blocks_used: int = 12
    kv_blocks_total: int = 64
    running_requests: int = 3
    queued_requests: int = 1
    per_dp_rank: list[pb.control_pb2.DpRankLoad] = dataclasses.field(default_factory=list)
    want_iteration_stats_seen: list[bool] = dataclasses.field(default_factory=list)
    cancel_reasons: list[int] = dataclasses.field(default_factory=list)


class _MockEngineServer:
    def __init__(self, state: _MockEngineState) -> None:
        self.state = state
        self.endpoint = ""
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_evt: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._err: BaseException | None = None

    def _engine_clock_ns(self) -> int:
        if self.state.omit_host_clock:
            return 0
        return max(1, time.monotonic_ns() + self.state.clock_shift_ns)

    def start(self) -> str:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10.0)
        if self._err is not None:
            raise self._err
        return self.endpoint

    def stop(self) -> None:
        if self._loop is not None and self._stop_evt is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop_evt.set)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # pragma: no cover
            self._err = exc
            self._ready.set()
        finally:
            loop.close()

    async def _serve(self) -> None:
        st = self.state
        srv_self = self
        stop_evt = asyncio.Event()
        self._stop_evt = stop_evt

        class _Ctrl(grpc_stubs.ControlServiceServicer):
            async def GetInfo(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                return pb.control_pb2.GetInfoResponse(
                    capabilities=st.caps,
                    server=pb.control_pb2.ServerRuntimeInfo(
                        version=_C.ProtocolVersion(
                            major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                        ),
                        host_build="mock-w2-1.0",
                        started_at_unix_ms=1700000000000,
                        host_clock_ns=srv_self._engine_clock_ns(),
                    ),
                )

            async def Health(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

            async def GetLoad(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                return pb.control_pb2.LoadInfo(
                    running_requests=st.running_requests,
                    queued_requests=st.queued_requests,
                    kv_blocks_used=st.kv_blocks_used,
                    kv_blocks_total=st.kv_blocks_total,
                    per_dp_rank=st.per_dp_rank,
                )

        class _Sess(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
                context: _ServicerCtx,
            ) -> AsyncIterator[pb.session_pb2.ServerMessage]:
                del context
                out_q: asyncio.Queue[pb.session_pb2.ServerMessage | None] = asyncio.Queue()

                async def _reader() -> None:
                    frame_seq = 1
                    batch_seq = 0
                    emit_tasks: list[asyncio.Task[None]] = []
                    live_handles: set[int] = set()

                    async def _emit_request(handle: int, bseq: int) -> None:
                        nonlocal frame_seq
                        live_handles.add(handle)
                        accept_ns = srv_self._engine_clock_ns()
                        if accept_ns == 0:
                            # Emit a synthetic raw engine timestamp when host_clock_ns is omitted.
                            accept_ns = 9_000_000_000_000
                        toks = list(st.tokens_to_emit)
                        for idx, tok in enumerate(toks):
                            is_first = idx == 0
                            is_last = idx == len(toks) - 1
                            if is_last and st.omit_final_row:
                                return
                            flags = 0
                            if is_first:
                                flags |= wire_codec.ROW_FLAG_FIRST_ROW
                            extra: pb.output_pb2.RowExtra | None = None
                            if is_last:
                                live_handles.discard(handle)
                                flags |= (
                                    wire_codec.ROW_FLAG_SEQ_FINAL
                                    | wire_codec.ROW_FLAG_REQUEST_DONE
                                    | wire_codec.ROW_FLAG_HAS_EXTRA
                                )
                                extra = pb.output_pb2.RowExtra()
                                timing = pb.output_pb2.RequestTiming(
                                    host_accept_ns=accept_ns,
                                    first_scheduled_us=2000,
                                    first_token_us=5000,
                                    last_token_us=9000,
                                )
                                extra.final_info.timing.CopyFrom(timing)
                            row = wire_codec.FrameRow(
                                handle=handle,
                                seq=0,
                                tokens=[tok],
                                finish=(
                                    _C.FINISH_REASON_END_ID
                                    if is_last
                                    else _C.FINISH_REASON_NOT_FINISHED
                                ),
                                row_flags=flags,
                                extra=extra,
                            )
                            acks = [pb.common_pb2.SubmitAck(batch_seq=bseq)] if is_first else []
                            seq_no = frame_seq
                            frame_seq += 1
                            frame = wire_codec.encode_frame([row], frame_seq=seq_no, acks=acks)
                            await out_q.put(pb.session_pb2.ServerMessage(frame=frame))

                    try:
                        async for msg in request_iterator:
                            kind = msg.WhichOneof("payload")
                            if kind == "open":
                                st.want_iteration_stats_seen.append(
                                    bool(msg.open.want.want_iteration_stats)
                                )
                                await out_q.put(
                                    pb.session_pb2.ServerMessage(
                                        accepted=pb.session_pb2.SessionAccepted(
                                            session_id=1,
                                            version=_C.ProtocolVersion(
                                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                                            ),
                                            capabilities=st.caps,
                                            limits=pb.session_pb2.SessionLimits(
                                                max_request_bytes=64 * 1024 * 1024,
                                            ),
                                            host_clock_ns=srv_self._engine_clock_ns(),
                                        )
                                    )
                                )
                            elif kind == "cancel_batch":
                                for item in msg.cancel_batch.cancels:
                                    h = int(item.handle)
                                    st.cancel_reasons.append(int(item.reason))
                                    if h in live_handles:
                                        live_handles.discard(h)
                                        cancel_row = wire_codec.FrameRow(
                                            handle=h,
                                            seq=0,
                                            tokens=[],
                                            finish=_C.FINISH_REASON_CANCELLED,
                                            row_flags=(
                                                wire_codec.ROW_FLAG_SEQ_FINAL
                                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                            ),
                                        )
                                        seq_no = frame_seq
                                        frame_seq += 1
                                        frame = wire_codec.encode_frame(
                                            [cancel_row], frame_seq=seq_no
                                        )
                                        await out_q.put(pb.session_pb2.ServerMessage(frame=frame))
                            elif kind == "submit_batch":
                                batch_seq += 1
                                for req in msg.submit_batch.requests:
                                    emit_tasks.append(
                                        asyncio.create_task(
                                            _emit_request(int(req.handle), batch_seq)
                                        )
                                    )
                    finally:
                        for task in emit_tasks:
                            task.cancel()
                        await out_q.put(None)

                reader_task = asyncio.create_task(_reader())
                try:
                    while True:
                        item = await out_q.get()
                        if item is None:
                            break
                        yield item
                finally:
                    reader_task.cancel()

        server = grpc.aio.server()
        grpc_stubs.add_ControlServiceServicer_to_server(_Ctrl(), server)
        grpc_stubs.add_SessionServiceServicer_to_server(_Sess(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        self.endpoint = f"127.0.0.1:{port}"
        self._ready.set()
        await stop_evt.wait()
        await server.stop(grace=0.5)


@contextmanager
def _running_engine(state: _MockEngineState) -> Iterator[_MockEngineServer]:
    srv = _MockEngineServer(state)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def _base_caps(*, disagg_timeout_ms: int | None = None) -> pb.capabilities_pb2.Capabilities:
    caps = pb.capabilities_pb2.Capabilities()
    caps.model.max_batch_size = 16
    caps.model.max_seq_len = 2048
    caps.model.eos_token_ids.append(2)
    caps.kv.tokens_per_block = 64
    caps.metrics.perf = True
    caps.sampling.temperature.kind = pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    caps.sampling.temperature.min_value = 0.0
    caps.stop.max_sequences = 8
    caps.stop.max_sequence_len = 8
    if disagg_timeout_ms is not None:
        caps.disagg.transfer_backend = "nvlink_fabric"
        caps.disagg.instance_id = "ctx-0"
        caps.disagg.phases.extend([_C.PHASE_AGGREGATED, _C.PHASE_CONTEXT_ONLY])
        caps.disagg.schedule_styles.append(_C.SCHEDULE_STYLE_CONTEXT_FIRST)
        caps.disagg.kv_transfer_timeout_ms = disagg_timeout_ms
    return caps


# ---------------------------------------------------------------------------
# MonotonicClockCalibrator unit tests
# ---------------------------------------------------------------------------


def test_monotonic_clock_calibrator_min_rtt_local_reconnect_and_missing() -> None:
    local_cal = MonotonicClockCalibrator(is_local=True)
    snap_local = local_cal.snapshot()
    assert snap_local.calibrated is True
    assert snap_local.is_local is True
    assert snap_local.offset_ns == 0
    assert snap_local.error_bound_s == 0.0
    assert local_cal.needs_recalibration() is False

    cal = MonotonicClockCalibrator(is_local=False, drift_recalibrate_interval_s=10.0)
    assert cal.snapshot().calibrated is False
    assert cal.translate_engine_ns_to_frontend_s(5_000_000_000) is None
    assert cal.record_sample(100, 120, 0) is None  # missing host_clock_ns
    assert cal.record_sample(200, 100, 50) is None  # non-monotonic bracket

    # First sample: RTT = 10ms, midpoint = 1_005ms, engine = 2_005ms => offset = -1_000ms
    s1 = cal.record_sample(1_000_000_000, 1_010_000_000, 2_005_000_000, now_monotonic_s=100.0)
    assert s1 is not None and s1.calibrated is True
    assert s1.offset_ns == -1_000_000_000
    assert s1.error_bound_ns == 5_000_000

    # Worse RTT (20ms) keeps the tighter 10ms sample.
    s2 = cal.record_sample(1_000_000_000, 1_020_000_000, 2_050_000_000, now_monotonic_s=101.0)
    assert s2 is not None
    assert s2.offset_ns == -1_000_000_000
    assert s2.rtt_ns == 10_000_000
    assert s2.sample_count == 2

    # Tighter RTT (2ms) replaces offset and error bound.
    s3 = cal.record_sample(1_000_000_000, 1_002_000_000, 2_101_000_000, now_monotonic_s=102.0)
    assert s3 is not None
    assert s3.offset_ns == -1_100_000_000
    assert s3.error_bound_ns == 1_000_000

    # Periodic recalibration triggers after drift interval.
    assert cal.needs_recalibration(now_monotonic_s=105.0) is False
    assert cal.needs_recalibration(now_monotonic_s=113.0) is True

    # Reset on reconnect clears prior engine offset.
    cal.reset_for_reconnect()
    assert cal.snapshot().calibrated is False
    assert cal.translate_engine_ns_to_frontend_s(2_000_000_000) is None


# ---------------------------------------------------------------------------
# Real mock gRPC engine tests (clock sync, timeout, GetLoad)
# ---------------------------------------------------------------------------


def test_grpc_proxy_translates_engine_clock_to_frontend_and_suppresses_uncalibrated() -> None:
    # Engine monotonic clock is shifted +1,000s ahead of frontend clock.
    shift_ns = 1_000 * 1_000_000_000
    st = _MockEngineState(caps=_base_caps(disagg_timeout_ms=45000), clock_shift_ns=shift_ns)
    tok = _MockTok()
    with _running_engine(st) as srv:
        proxy = GenerationExecutorGrpcProxy(
            srv.endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            cal = proxy.clock_calibration
            assert cal.calibrated is True
            assert cal.is_local is False
            assert abs(cal.offset_s - (-1000.0)) < 1.0
            assert cal.error_bound_s is not None and cal.error_bound_s >= 0.0

            # engine_server_info exposes positive kv_transfer_timeout_ms.
            assert proxy.engine_server_info()["kv_transfer_timeout_ms"] == 45000
            # get_kv_cache_load bridges ControlService.GetLoad and stamps local wall clock.
            now_ns_before = time.time_ns()
            load = proxy.get_kv_cache_load()
            now_ns_after = time.time_ns()
            assert load["usedKvBlocks"] == 12
            assert load["totalKvBlocks"] == 64
            assert load["runningRequests"] == 3
            assert load["queuedRequests"] == 1
            assert load["ranks"] == [
                {
                    "rank": 0,
                    "usedKvBlocks": 12,
                    "totalKvBlocks": 64,
                    "runningRequests": 3,
                    "queuedRequests": 1,
                }
            ]
            assert now_ns_before <= int(load["timestampUnixNanos"]) <= now_ns_after

            # Multi-rank per_dp_rank conversion preserves queuedRequests for every rank.
            st.per_dp_rank = [
                pb.control_pb2.DpRankLoad(
                    dp_rank=0,
                    running_requests=2,
                    queued_requests=4,
                    kv_blocks_used=5,
                    kv_blocks_total=32,
                ),
                pb.control_pb2.DpRankLoad(
                    dp_rank=1,
                    running_requests=1,
                    queued_requests=3,
                    kv_blocks_used=7,
                    kv_blocks_total=32,
                ),
            ]
            prev_caps = pb.capabilities_pb2.Capabilities()
            prev_caps.CopyFrom(proxy._capabilities.capabilities)
            dp_caps = pb.capabilities_pb2.Capabilities()
            dp_caps.CopyFrom(prev_caps)
            dp_caps.sched.dp_targeting = True
            proxy._capabilities.update(dp_caps)
            try:
                dp_load = proxy.get_kv_cache_load()
                assert dp_load["ranks"] == [
                    {
                        "rank": 0,
                        "usedKvBlocks": 5,
                        "totalKvBlocks": 32,
                        "runningRequests": 2,
                        "queuedRequests": 4,
                    },
                    {
                        "rank": 1,
                        "usedKvBlocks": 7,
                        "totalKvBlocks": 32,
                        "runningRequests": 1,
                        "queuedRequests": 3,
                    },
                ]
                # DP targeting with unknown attention_dp_size (no parallel capability) and empty
                # per_dp_rank retains the single aggregate rank=0 row for backward compatibility.
                st.per_dp_rank = []
                unknown_dp_load = proxy.get_kv_cache_load()
                assert len(unknown_dp_load["ranks"]) == 1
                assert unknown_dp_load["ranks"][0]["rank"] == 0
                assert unknown_dp_load["ranks"][0]["totalKvBlocks"] == 64

                # Multi-DP targeting with known attention_dp_size > 1 and empty per_dp_rank must
                # leave ranks=[] instead of fabricating a single aggregate rank=0 entry.
                dp_caps.parallel.attention_dp_enabled = True
                dp_caps.parallel.attention_dp_size = 2
                proxy._capabilities.update(dp_caps)
                missing_rank_load = proxy.get_kv_cache_load()
                assert missing_rank_load["totalKvBlocks"] == 64
                assert missing_rank_load["ranks"] == []
            finally:
                proxy._capabilities.update(prev_caps)
                st.per_dp_rank = []

            # Empty LoadInfo (kv_blocks_total <= 0) must return {} instead of fabricating zeros.
            st.kv_blocks_total = 0
            assert proxy.get_kv_cache_load() == {}
            st.kv_blocks_total = 64

            # Periodic drift recalibration (include_handshake=False) picks up shifted engine clock
            # via fresh GetInfo rather than replaying stale SessionAccepted handshake timestamps.
            st.clock_shift_ns = 2_000 * 1_000_000_000
            proxy._run_coro_sync(proxy._calibrate_clock(reset_window=True, probes=2), timeout=5.0)
            assert abs(proxy.clock_calibration.offset_s - (-2000.0)) < 1.0
            st.clock_shift_ns = shift_ns
            proxy._run_coro_sync(proxy._calibrate_clock(reset_window=True, probes=2), timeout=5.0)

            t_before = time.monotonic()
            req = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(
                    max_tokens=4, temperature=0.0, end_id=2, return_perf_metrics=True
                ),
                streaming=False,
            )
            res = proxy.submit(req)
            out = RequestOutput._from_generation_result(res, "hello", tok)
            out.result(timeout=10.0)
            t_after = time.monotonic()
            rpm = out.outputs[0].request_perf_metrics
            assert rpm is not None
            arrival_s = rpm.timing_metrics.arrival_time.total_seconds()
            first_tok_s = rpm.timing_metrics.first_token_time.total_seconds()
            # Arrival must be in frontend clock domain T_F (NOT shifted by +1000s).
            assert t_before - 1.0 <= arrival_s <= t_after + 1.0
            # Engine-internal relative delta (5000us) is preserved accurately.
            assert abs((first_tok_s - arrival_s) - 0.005) < 1e-5
            # Unreached KV transfer timestamps remain 0.0.
            assert rpm.timing_metrics.kv_cache_transfer_start.total_seconds() == 0.0
            # submit() pre-seeds a shared per-sequence _grpc_clock_calibration dict on RequestOutput.
            assert (
                out.__dict__["_grpc_clock_calibration"] is res.__dict__["_grpc_clock_calibration"]
            )
            assert out.__dict__["_grpc_clock_calibration"][0]["calibrated"] is True
        finally:
            proxy.shutdown()

    # When engine omits host_clock_ns (0), proxy marks clock uncalibrated and must NOT
    # pass raw uncalibrated T_E timestamps into RequestPerfMetrics.
    st_uncal = _MockEngineState(caps=_base_caps(disagg_timeout_ms=0), omit_host_clock=True)
    with _running_engine(st_uncal) as srv_uncal:
        proxy_uncal = GenerationExecutorGrpcProxy(
            srv_uncal.endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            assert proxy_uncal.clock_calibration.calibrated is False
            # Proto3 uint32 default 0 is reported explicitly for disagg engines.
            assert proxy_uncal.engine_server_info()["kv_transfer_timeout_ms"] == 0
            import datetime

            from tensorrt_llm._utils import get_steady_clock_now_in_seconds
            from tensorrt_llm.metrics.enums import MetricNames

            explicit_arrival_s = get_steady_clock_now_in_seconds()
            req = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(
                    max_tokens=4, temperature=0.0, end_id=2, return_perf_metrics=True
                ),
                streaming=False,
                arrival_time=datetime.timedelta(seconds=explicit_arrival_s),
            )
            res = proxy_uncal.submit(req)
            out = RequestOutput._from_generation_result(res, "hello", tok)
            out.result(timeout=10.0)
            rpm = out.outputs[0].request_perf_metrics
            assert rpm is not None
            assert abs(rpm.timing_metrics.arrival_time.total_seconds() - explicit_arrival_s) < 1e-5
            assert abs(res.metrics_dict[MetricNames.REQUEST_QUEUE_TIME] - 0.002) < 1e-4
            assert abs(res.metrics_dict[MetricNames.PREFILL_TIME] - 0.003) < 1e-4
            assert abs(res.metrics_dict[MetricNames.TTFT] - 0.005) < 1e-4
            assert abs(res.metrics_dict[MetricNames.E2E] - 0.009) < 1e-4
            assert (
                out.__dict__["_grpc_clock_calibration"] is res.__dict__["_grpc_clock_calibration"]
            )
            uncal_slot = out.__dict__["_grpc_clock_calibration"][0]
            assert uncal_slot["calibrated"] is False
            assert uncal_slot["offset_ms"] is None
            assert uncal_slot["rtt_ms"] is None
            assert uncal_slot["error_bound_ms"] is None

            # Without an explicit arrival_time, anchor at frontend submit time and keep durations.
            t_sub_before = get_steady_clock_now_in_seconds()
            req_no_arrival = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(
                    max_tokens=4, temperature=0.0, end_id=2, return_perf_metrics=True
                ),
                streaming=False,
                arrival_time=None,
            )
            res_no_arrival = proxy_uncal.submit(req_no_arrival)
            t_sub_after = get_steady_clock_now_in_seconds()
            out_no_arrival = RequestOutput._from_generation_result(res_no_arrival, "hello", tok)
            out_no_arrival.result(timeout=10.0)
            rpm2 = out_no_arrival.outputs[0].request_perf_metrics
            assert rpm2 is not None
            arr2 = rpm2.timing_metrics.arrival_time.total_seconds()
            assert t_sub_before - 1e-3 <= arr2 <= t_sub_after + 1e-3
            assert abs(res_no_arrival.metrics_dict[MetricNames.REQUEST_QUEUE_TIME] - 0.002) < 1e-4
            assert abs(res_no_arrival.metrics_dict[MetricNames.PREFILL_TIME] - 0.003) < 1e-4
        finally:
            proxy_uncal.shutdown()


def test_cross_host_two_hop_no_double_shift_and_indeterminable_ordering() -> None:
    import datetime

    # True orchestrator time T_O = 500.0s, frontend T_F = 300.0s (T_O - T_F = +200s),
    # engine T_E already shifted to T_F by GrpcProxy: arrival_time = 300.004s.
    adjusted_f_to_o = AdjustedSteadyClock(reference_offset=200.0)
    timing = SimpleNamespace(
        arrival_time=datetime.timedelta(seconds=300.004),
        first_scheduled_time=datetime.timedelta(seconds=300.006),
        first_token_time=datetime.timedelta(seconds=300.020),
        last_token_time=datetime.timedelta(seconds=300.040),
        kv_cache_transfer_start=datetime.timedelta(seconds=0.0),
        kv_cache_transfer_end=datetime.timedelta(seconds=0.0),
        kv_cache_size=0,
    )
    kv_metrics = SimpleNamespace(
        num_total_allocated_blocks=4,
        num_new_allocated_blocks=4,
        num_reused_blocks=0,
        num_missed_blocks=4,
        kv_cache_hit_rate=0.0,
    )
    spec_metrics = SimpleNamespace(
        acceptance_rate=0.0, total_accepted_draft_tokens=0, total_draft_tokens=0
    )
    fake_output = SimpleNamespace(
        request_perf_metrics=SimpleNamespace(
            timing_metrics=timing,
            kv_cache_metrics=kv_metrics,
            speculative_decoding=spec_metrics,
            first_iter=1,
            last_iter=2,
        ),
        disaggregated_params=None,
    )
    fake_result = SimpleNamespace(request_id="req-1", outputs=[fake_output])
    # server_arrival_time & server_first_token_time are sampled from adjusted_f_to_o (in T_O).
    raw_request = SimpleNamespace(
        state=SimpleNamespace(
            server_arrival_time=500.001,
            server_first_token_time=500.025,
            input_processing_metrics=None,
        )
    )

    # Error bound 10ms spans the 3ms gap (500.001 -> 500.004) => ordering_indeterminable=True!
    rec_wide = build_request_metrics_record(
        fake_result,
        raw_request,
        adjusted_clock=adjusted_f_to_o,
        engine_clock_calibration={
            "calibrated": True,
            "is_local": False,
            "error_bound_ms": 10.0,
        },
    )
    assert rec_wide is not None
    phase_wide = rec_wide["phases"]["server"]
    assert abs(phase_wide["timing_metrics"]["arrival_time"] - 500.004) < 1e-6
    assert phase_wide["clock_sync"]["calibrated"] is True
    assert phase_wide["clock_sync"]["ordering_indeterminable"] is True
    assert "server_arrival_to_engine_arrival" in phase_wide["clock_sync"]["indeterminable_pairs"]

    # Tight error bound 0.5ms does NOT span either gap (3ms and 5ms) => determinable!
    rec_tight = build_request_metrics_record(
        fake_result,
        raw_request,
        adjusted_clock=adjusted_f_to_o,
        engine_clock_calibration={
            "calibrated": True,
            "is_local": False,
            "error_bound_ms": 0.5,
        },
    )
    assert rec_tight is not None
    phase_tight = rec_tight["phases"]["server"]
    assert phase_tight["clock_sync"]["ordering_indeterminable"] is False
    assert phase_tight["clock_sync"]["indeterminable_pairs"] == []

    # Propagate through HTTP headers to orchestrator: X-TRTLLM-Clock-Sync uses T_F' (= T_O),
    # so adjusted_clock_from_headers computes ~0 residual offset (ZERO double-shift!).
    headers = build_metrics_headers([rec_tight])
    assert ENGINE_CLOCK_SYNC_HEADER in headers
    headers[CLOCK_SYNC_HEADER] = build_clock_sync_header(500.001, 500.045)
    response_clock = adjusted_clock_from_headers(headers, 500.000, 500.046)
    http_err_s = clock_sync_error_bound_from_headers(headers, 500.000, 500.046)
    assert http_err_s is not None and abs(http_err_s - 0.001) < 1e-6

    orch_rec = build_metrics_record_from_headers(
        headers,
        "ctx",
        request_id="req-1",
        adjusted_clock=response_clock,
        http_error_bound_s=http_err_s,
    )
    assert orch_rec is not None
    ctx_phase = orch_rec["phases"]["ctx"]
    # Arrival remains at 500.004s (not shifted twice to 700.004s!).
    assert abs(ctx_phase["timing_metrics"]["arrival_time"] - 500.004) < 1e-4
    # Same-worker pairs cancel out the HTTP offset, so ordering uses engine bound alone (0.5ms),
    # while HTTP hop calibration is reported separately (1.0ms).
    assert abs(ctx_phase["clock_sync"]["error_bound_ms"] - 0.5) < 1e-3
    assert ctx_phase["clock_sync"]["ordering_indeterminable"] is False
    assert ctx_phase["clock_sync"]["http_calibrated"] is True
    assert abs(ctx_phase["clock_sync"]["http_error_bound_ms"] - 1.0) < 1e-3

    # Missing HTTP clock-sync header reports http_calibrated=False rather than 0ms error.
    no_http_headers = dict(headers)
    no_http_headers.pop(CLOCK_SYNC_HEADER)
    orch_no_http = build_metrics_record_from_headers(
        no_http_headers,
        "ctx",
        request_id="req-2",
        adjusted_clock=AdjustedSteadyClock(),
        http_error_bound_s=clock_sync_error_bound_from_headers(no_http_headers, 500.0, 500.05),
    )
    assert orch_no_http is not None
    no_http_sync = orch_no_http["phases"]["ctx"]["clock_sync"]
    assert no_http_sync["calibrated"] is True
    assert no_http_sync["http_calibrated"] is False
    assert no_http_sync["http_error_bound_ms"] is None

    # When worker dwell slightly exceeds client elapsed (e.g., 10 ppm clock-rate drift
    # over a 60 s non-streaming leg), the error bound is unknown (None) while
    # adjusted_clock_from_headers still applies the midpoint offset.
    drift_headers = {CLOCK_SYNC_HEADER: build_clock_sync_header(200.0, 260.000005)}
    assert clock_sync_error_bound_from_headers(drift_headers, 100.0, 160.0) is None
    drift_clock = adjusted_clock_from_headers(drift_headers, 100.0, 160.0)
    assert drift_clock.to_reference_time(210.0) == pytest.approx(109.9999975, abs=1e-6)
    # Reversed intervals return None and leave adjusted_clock_from_headers unadjusted.
    reversed_server_headers = {CLOCK_SYNC_HEADER: build_clock_sync_header(201.0, 200.0)}
    assert clock_sync_error_bound_from_headers(reversed_server_headers, 100.0, 102.0) is None
    assert (
        adjusted_clock_from_headers(reversed_server_headers, 100.0, 102.0).to_reference_time(10.0)
        == 10.0
    )
    assert clock_sync_error_bound_from_headers(headers, 500.05, 500.00) is None
    assert adjusted_clock_from_headers(headers, 500.05, 500.00).to_reference_time(10.0) == 10.0

    # Anchoring does not synthesize request_perf_metrics when FinalInfo.timing is absent.
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse, ZmqStepResult

    stub_proxy = object.__new__(GenerationExecutorGrpcProxy)
    tb_only_step = ZmqStepResult(is_final=True, is_request_done=True)
    tb_only_step.request_perf_metrics = None
    tb_only_step.time_breakdown_metrics = {"steps": []}
    sr = ZmqStepResponse(client_id=1, request_id=1, result=tb_only_step)
    stub_proxy._anchor_step_timing_to_frontend_clock([sr], {}, None)
    assert tb_only_step.request_perf_metrics is None

    # Uncalibrated or overlapping bound yields CROSS_HOST_ORDERING_INDETERMINABLE.
    assert assess_cross_host_ordering(10.0, 10.001, 0.002) == CROSS_HOST_ORDERING_INDETERMINABLE
    assert (
        assess_cross_host_ordering(10.0, 20.0, 0.001, calibrated=False)
        == CROSS_HOST_ORDERING_INDETERMINABLE
    )
    assert assess_cross_host_ordering(10.0, 10.010, 0.002) == "before"
    assert assess_cross_host_ordering(10.010, 10.0, 0.002) == "after"


# ---------------------------------------------------------------------------
# GrpcProxy FrontendPostprocPool & launcher-only isolation
# ---------------------------------------------------------------------------


def test_grpc_proxy_frontend_postproc_pool_streaming_formatter_and_stop_string() -> None:
    st = _MockEngineState(
        caps=_base_caps(),
        tokens_to_emit=(10, 11, 12, 13),
    )
    tok = _MockTok()
    with _running_engine(st) as srv:
        proxy = GenerationExecutorGrpcProxy(
            srv.endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            assert proxy.enable_postprocess_parallel is True

            # 1. Non-streaming with FrontendPostprocPool
            req1 = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, end_id=2),
                streaming=False,
            )
            out1 = RequestOutput._from_generation_result(proxy.submit(req1), "hi", tok)
            out1.result(timeout=10.0)
            assert out1.finished is True
            assert out1.outputs[0].text == "hello world STOP tail"

            # 2. Streaming with custom PostprocParams formatter
            def _fmt(record: object, _args: object) -> str:
                outputs = getattr(record, "outputs")
                return f"FMT:{outputs[0].text}"

            req2 = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, end_id=2),
                streaming=True,
                postproc_params=PostprocParams(
                    post_processor=_fmt,
                    postproc_args=PostprocArgs(),
                ),
            )
            out2 = RequestOutput._from_generation_result(proxy.submit(req2), "hi", tok)
            out2.result(timeout=10.0)
            assert out2.outputs[0]._postprocess_result == "FMT:hello world STOP tail"

            # 3. Stop-string abort propagates CANCEL_REASON_STOP_STRING to remote engine and
            # leaves client state registered until the answering CANCELLED terminal row cleans up.
            st.omit_final_row = True
            sp3 = SamplingParams(max_tokens=8, temperature=0.0, end_id=2, stop=["STOP"])._setup(
                tok, None, None
            )
            req3 = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=sp3,
                streaming=True,
            )
            out3 = RequestOutput._from_generation_result(proxy.submit(req3), "hi", tok)
            out3.result(timeout=10.0)
            assert out3.outputs[0].finish_reason == "stop"
            assert "STOP" not in out3.outputs[0].text
            deadline = time.monotonic() + 5.0
            while (
                st.cancel_reasons != [int(_C.CANCEL_REASON_STOP_STRING)]
                or bool(proxy._client_to_handle)
                or bool(proxy._stop_entries_by_client)
                or bool(proxy._results)
            ) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert st.cancel_reasons == [int(_C.CANCEL_REASON_STOP_STRING)]
            assert not proxy._client_to_handle
            assert not proxy._stop_entries_by_client
            assert not proxy._results
        finally:
            proxy.shutdown()


def test_grpc_proxy_multi_frontend_ipc_dir_and_launcher_only_stats() -> None:
    st = _MockEngineState(caps=_base_caps())
    tok = _MockTok()
    llm_args = SimpleNamespace(num_serve_frontends=4)
    with _running_engine(st) as srv:
        launcher = GenerationExecutorGrpcProxy(
            srv.endpoint,
            tokenizer=tok,
            llm_args=llm_args,
            want_iteration_stats=True,
            frontend_id=0,
            is_llm_executor=True,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        ipc_dir = launcher._multi_frontend_ipc_dir
        assert ipc_dir is not None and Path(ipc_dir).is_dir()

        attached = GenerationExecutorGrpcProxy(
            srv.endpoint,
            tokenizer=tok,
            llm_args=llm_args,
            want_iteration_stats=True,
            frontend_id=1,
            is_llm_executor=True,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            assert attached._multi_frontend_ipc_dir is None
            # Launcher requests iteration stats; attached frontend does not.
            assert st.want_iteration_stats_seen == [True, False]
        finally:
            attached.shutdown()
            launcher.shutdown()
        assert not Path(ipc_dir).exists()


def test_postproc_processor_prefers_explicit_tokenizer_and_perf_metrics_clamps_extreme_err() -> (
    None
):
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocProcessor
    from tensorrt_llm.serve.perf_metrics import (
        build_engine_clock_sync_header,
        parse_engine_clock_sync_header,
    )

    explicit_tok = _MockTok()
    # Non-existent tokenizer_dir must NOT be loaded when an explicit tokenizer is supplied.
    proc = PostprocProcessor(
        "/nonexistent/path/must-not-be-loaded",
        lambda inp, tok: SimpleNamespace(inp=inp, tok=tok),
        tokenizer=explicit_tok,
    )
    assert proc._tokenizer is explicit_tok

    # Extreme error bounds (> 1e12 ms) are rejected as uncalibrated rather than overflowing JSONL.
    assert parse_engine_clock_sync_header("calibrated=1;err_ms=1e308") == (False, None)
    assert build_engine_clock_sync_header({"calibrated": True, "error_bound_ms": 1e308}) == (
        "calibrated=0"
    )
    rec = build_metrics_record_from_headers(
        {ENGINE_CLOCK_SYNC_HEADER: "calibrated=1;err_ms=1e308"},
        "ctx",
        request_id="req-overflow",
    )
    assert rec is not None
    assert rec["metrics_headers"][ENGINE_CLOCK_SYNC_HEADER] == "calibrated=0"
    assert rec["phases"]["ctx"]["clock_sync"]["calibrated"] is False


def test_grpc_proxy_postproc_terminal_published_barrier_and_single_shutdown_error() -> None:
    from queue import Empty

    from tensorrt_llm.executor.utils import EngineDeadError

    st = _MockEngineState(caps=_base_caps(), tokens_to_emit=(10, 11))
    tok = _MockTok()
    with _running_engine(st) as srv:
        proxy = GenerationExecutorGrpcProxy(
            srv.endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            # 1. submit() pre-seeds _postproc_terminal_published so wait_first_completed()
            # waits until the shard actually enqueues the terminal output.
            req = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0, end_id=2),
                streaming=False,
            )
            gen_res = proxy.submit(req)
            published = getattr(gen_res, "_postproc_terminal_published", None)
            assert published is not None
            completed = list(proxy.wait_first_completed([gen_res]))
            assert completed == [gen_res]
            assert published.is_set()
            gen_res.result(timeout=5.0)
            assert gen_res.finished is True

            # 2. shutdown() delivers exactly one EngineDeadError to an in-flight postprocessed
            # streaming request instead of duplicating it across pool.shutdown() and sweep.
            st.omit_final_row = True
            stream_req = GenerationRequest(
                prompt_token_ids=[10],
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, end_id=2),
                streaming=True,
            )
            stream_res = proxy.submit(stream_req)
            deadline = time.monotonic() + 5.0
            while stream_res.queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not stream_res.queue.empty()
            # Drain non-final chunks so we count only terminal errors injected by shutdown().
            while True:
                try:
                    stream_res.queue.get_nowait()
                except Empty:
                    break
            proxy.shutdown()
            errors: list[object] = []
            while True:
                try:
                    errors.append(stream_res.queue.get_nowait())
                except Empty:
                    break
            assert len(errors) == 1 and isinstance(errors[0], EngineDeadError)
        finally:
            proxy.shutdown()


def test_grpc_proxy_postproc_pool_backpressure_and_front_of_queue_overflow() -> None:
    from queue import Queue

    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool
    from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineRequestError
    from tensorrt_llm.llmapi.utils import AsyncQueue, _SyncQueue

    # Block the single shard thread so submitted items pile up inside shard.queue while
    # result.queue stays empty.
    gate = threading.Event()
    entered = threading.Event()

    def _blocking_creator(inp: object, tok: object) -> object:
        del inp, tok
        entered.set()
        gate.wait()
        return SimpleNamespace(
            _handle_response=lambda *_a, **_kw: None,
            close=lambda: None,
        )

    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1),
        tokenizer=_MockTok(),
    )
    orig_creator = pool._shards[0].processor._record_creator
    pool._shards[0].processor._record_creator = _blocking_creator

    try:
        proxy = object.__new__(GenerationExecutorGrpcProxy)
        proxy._results_lock = threading.Lock()
        proxy._results = {}
        proxy._closing = False
        proxy._max_queued_responses = 2
        proxy._frontend_postproc_pool = pool
        proxy._loop = None
        proxy._thread = None
        proxy._clear_client_state_locked = lambda cid: proxy._results.pop(cid, None) and None  # type: ignore[assignment]
        proxy._handoff_tracker = lambda: SimpleNamespace(  # type: ignore[assignment]
            phase_for=lambda _cid: None,
            claim_release=lambda _cid: None,
        )
        proxy._schedule_handoff_release = lambda _key: None  # type: ignore[assignment]

        def _non_final_step(cid: int) -> ZmqStepResponse:
            return ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=SimpleNamespace(is_final=False),
            )

        class _FakeResult:
            def __init__(self, req_id: int, queue_obj: object) -> None:
                self.request_id = req_id
                self.queue = queue_obj
                self.sampling_params = SamplingParams(max_tokens=4)
                self.postproc_params = None
                self.disaggregated_params = None
                self._multimodal_hashes = None
                self._streaming = True
                self._generation_request = None
                self._aborted = False

            def abort(self) -> None:
                self._aborted = True

        # 1a. Queue has 1 unread item and 1 pending item in shard.queue -> next non-terminal
        # response overflows (1 + 1 >= 2) and must land at queue FRONT ahead of unread items.
        q: Queue[object] = Queue()
        q.put("earlier-unread-item")
        res = _FakeResult(7, q)
        proxy._results[7] = res  # type: ignore[assignment]
        proxy._deliver_responses([_non_final_step(7)])
        assert entered.wait(timeout=5.0)
        assert pool.pending_count(res) == 1  # type: ignore[arg-type]
        assert pool.buffered_count(res, lambda qq: int(getattr(qq, "qsize")())) == 2  # type: ignore[arg-type]

        proxy._deliver_responses([_non_final_step(7)])
        first_item = q.get(timeout=5.0)
        assert isinstance(first_item, ErrorResponse)
        assert isinstance(first_item.error_msg, EngineRequestError)
        assert first_item.error_msg.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
        assert q.get(timeout=5.0) == "earlier-unread-item"
        assert pool.pending_count(res) == 0  # type: ignore[arg-type]

        # 1b. Empty result.queue with a single 3-item batch triggers overflow on the 3rd item via
        # batch_postproc_counts (0 in queue + 2 in batch >= 2) and discards earlier batch items.
        q_empty: Queue[object] = Queue()
        res_batch = _FakeResult(9, q_empty)
        proxy._results[9] = res_batch  # type: ignore[assignment]
        proxy._deliver_responses([_non_final_step(9), _non_final_step(9), _non_final_step(9)])
        batch_err = q_empty.get(timeout=5.0)
        assert isinstance(batch_err, ErrorResponse)
        assert isinstance(batch_err.error_msg, EngineRequestError)
        assert batch_err.error_msg.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
        assert pool.pending_count(res_batch) == 0  # type: ignore[arg-type]

        # 2. Verify front=True delivery on _SyncQueue places the error ahead of buffered items
        # and notifies the asyncio loop.
        async def _verify_sync_queue_front() -> None:
            loop = asyncio.get_running_loop()
            aq = AsyncQueue()
            sq = _SyncQueue(aq, loop=loop)
            sq.put("buffered-chunk")
            sync_res = _FakeResult(8, sq)
            err = ErrorResponse(8, RuntimeError("overflow"), 8)
            pool.fail(sync_res, err, lambda _cid, _r: None, reason="slow_consumer", front=True)  # type: ignore[arg-type]
            got_first = await asyncio.wait_for(aq.get(), timeout=2.0)
            got_second = await asyncio.wait_for(aq.get(), timeout=2.0)
            assert got_first is err
            assert got_second == "buffered-chunk"

            # Verify put_front wakes a consumer already suspended on an empty AsyncQueue.
            aq_empty = AsyncQueue()
            sq_empty = _SyncQueue(aq_empty, loop=loop)
            waiter = asyncio.create_task(aq_empty.get())
            try:
                await asyncio.sleep(0)
                assert not waiter.done()
                empty_res = _FakeResult(10, sq_empty)
                wake_err = ErrorResponse(10, RuntimeError("wake"), 10)
                pool.fail(
                    empty_res,  # type: ignore[arg-type]
                    wake_err,
                    lambda _cid, _r: None,
                    reason="slow_consumer",
                    front=True,
                )
                assert await asyncio.wait_for(waiter, timeout=2.0) is wake_err
            finally:
                if not waiter.done():
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)

        asyncio.run(_verify_sync_queue_front())

        # 3. Verify normal non-final delivery decrements _pending_counts so a stream longer than
        # _max_queued_responses (2) completes without false ERROR_CODE_SLOW_CONSUMER aborts.
        from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResult
        from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker

        pool._shards[0].processor._record_creator = orig_creator
        gate.set()
        q_ok: Queue[object] = Queue()
        res_ok = _FakeResult(11, q_ok)
        proxy._results[11] = res_ok  # type: ignore[assignment]
        for tok_id in (10, 11, 12):
            real_step = ZmqStepResponse(
                client_id=11,
                request_id=11,
                result=ZmqStepResult(is_final=False, output_token_ids=[[tok_id]]),
            )
            proxy._deliver_responses([real_step])
            got_step = q_ok.get(timeout=5.0)
            assert isinstance(got_step, PostprocWorker.Output)
        # buffered_count acquires pool._lock, synchronizing past the worker's finally decrement.
        assert pool.buffered_count(res_ok, lambda _q: q_ok.qsize()) == 0  # type: ignore[arg-type]
        assert pool.pending_count(res_ok) == 0  # type: ignore[arg-type]
    finally:
        gate.set()
        pool.shutdown(timeout=5.0)


@pytest.mark.asyncio
async def test_per_request_fallback_clock_calibration_and_single_pass_header_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.serve.openai_server import OpenAIServer
    from tensorrt_llm.serve.perf_metrics import logger as pm_logger

    # 1. Calibrated remote proxy falling back to frontend anchor (host_accept_ns=0 or underflow)
    # must publish per-sequence _grpc_clock_calibration snapshots in the shared dict so a
    # RequestOutput created via RequestOutput._from_generation_result at submit() time observes
    # calibrated=False in OpenAIServer._extract_metrics without interference from other sequences.
    proxy = object.__new__(GenerationExecutorGrpcProxy)
    proxy._results_lock = threading.Lock()
    proxy._clock_calibrator = MonotonicClockCalibrator(is_local=False)
    proxy._clock_calibrator.record_sample(
        t_send_ns=1_000_000_000_000,
        t_recv_ns=1_000_002_000_000,
        engine_clock_ns=2_000_001_000_000,
    )
    snap = proxy.clock_calibration
    assert snap.calibrated is True

    req_zero = GenerationRequest(
        prompt_token_ids=[10],
        sampling_params=SamplingParams(
            max_tokens=4, n=2, best_of=2, temperature=1.0, return_perf_metrics=True
        ),
        streaming=False,
    )
    req_zero.set_id(1)
    gen_zero = GenerationResult(req_zero, executor=proxy)
    gen_zero.__dict__.setdefault("_grpc_clock_calibration", {})
    gen_zero.__dict__["_grpc_submit_time_s"] = 50.0
    # Shallow-copy GenerationResult.__dict__ before responses arrive, mirroring LLM.generate_async.
    req_out_zero = RequestOutput._from_generation_result(gen_zero)

    res_underflow = SimpleNamespace(
        request_id=2,
        _grpc_submit_time_s=50.0,
        _grpc_clock_calibration={},
    )
    timing_zero = {"host_accept_ns": 0}
    timing_seq1_cal = {"host_accept_ns": 2_000_005_000_000}
    timing_underflow = {"host_accept_ns": 100}  # 100 + (-1e12) <= 0 -> underflow fallback
    steps = [
        ZmqStepResponse(
            client_id=1,
            request_id=1,
            result=SimpleNamespace(sequence_index=0, request_perf_metrics=timing_zero),
        ),
        ZmqStepResponse(
            client_id=1,
            request_id=1,
            result=SimpleNamespace(sequence_index=1, request_perf_metrics=timing_seq1_cal),
        ),
        ZmqStepResponse(
            client_id=2,
            request_id=2,
            result=SimpleNamespace(sequence_index=0, request_perf_metrics=timing_underflow),
        ),
    ]
    proxy._anchor_step_timing_to_frontend_clock(
        steps,
        {1: gen_zero, 2: res_underflow},
        snap,  # type: ignore[arg-type]
    )
    # Sequence 0 fallback must remain calibrated=False even when sequence 1 is calibrated=True.
    assert timing_zero["host_accept_ns"] == int(round(50.0 * 1e9))
    assert timing_underflow["host_accept_ns"] == int(round(50.0 * 1e9))
    cal_zero = req_out_zero.__dict__["_grpc_clock_calibration"][0]
    cal_seq1 = req_out_zero.__dict__["_grpc_clock_calibration"][1]
    cal_underflow = res_underflow.__dict__["_grpc_clock_calibration"][0]
    assert cal_zero["calibrated"] is False
    assert cal_zero["offset_ms"] is None
    assert cal_zero["rtt_ms"] is None
    assert cal_zero["error_bound_ms"] is None
    assert cal_seq1["calibrated"] is True
    assert cal_underflow["calibrated"] is False
    assert cal_underflow["error_bound_ms"] is None

    # Any subsequent row for sequence 0 (including frames decoded ahead of a frontend stop-string
    # abort before abort_request() runs, or late CANCELLED rows) reuses the pinned anchor and must
    # not overwrite sequence 0's calibration snapshot.
    late_timing = {"host_accept_ns": 2_000_005_000_000}
    late_step = ZmqStepResponse(
        client_id=1,
        request_id=1,
        result=SimpleNamespace(sequence_index=0, request_perf_metrics=late_timing),
    )
    proxy._anchor_step_timing_to_frontend_clock(
        [late_step],
        {1: gen_zero},
        snap,
    )
    assert late_timing["host_accept_ns"] == int(round(50.0 * 1e9))
    assert req_out_zero.__dict__["_grpc_clock_calibration"][0] is cal_zero
    assert proxy.clock_calibration_info(req_out_zero)["calibrated"] is False

    # OpenAIServer._extract_metrics must see calibrated=False for outputs[0] (sequence 0) even
    # though sequence 1 and the proxy-wide clock_calibration_info() are calibrated=True.
    fake_server = SimpleNamespace(
        _collect_perf_metrics=True,
        _adjusted_steady_clock=AdjustedSteadyClock(),
        metrics_collector=None,
        _iteration_stats_collector_task=None,
        generator=SimpleNamespace(_executor=proxy),
        _is_external_grpc_engine=lambda: True,
        _keeps_metrics_record=lambda request: True,
    )

    perf = SimpleNamespace(
        first_iter=1,
        last_iter=2,
        timing_metrics=SimpleNamespace(
            arrival_time=SimpleNamespace(total_seconds=lambda: 50.0),
            first_scheduled_time=SimpleNamespace(total_seconds=lambda: 50.01),
            first_token_time=SimpleNamespace(total_seconds=lambda: 50.02),
            last_token_time=SimpleNamespace(total_seconds=lambda: 50.05),
            kv_cache_transfer_start=SimpleNamespace(total_seconds=lambda: 0.0),
            kv_cache_transfer_end=SimpleNamespace(total_seconds=lambda: 0.0),
            kv_cache_size=0,
        ),
        kv_cache_metrics=SimpleNamespace(
            num_total_allocated_blocks=0,
            num_new_allocated_blocks=0,
            num_reused_blocks=0,
            num_missed_blocks=0,
            kv_cache_hit_rate=0.0,
        ),
        speculative_decoding=SimpleNamespace(total_draft_tokens=0),
    )
    req_out_zero._done = True
    req_out_zero._outputs[0].request_perf_metrics = perf  # type: ignore[assignment]
    req_out_zero._outputs[1].request_perf_metrics = perf  # type: ignore[assignment]
    raw_req = SimpleNamespace(
        state=SimpleNamespace(
            server_arrival_time=49.99,
            server_first_token_time=50.025,
            perf_metrics_records=[],
            input_processing_metrics=None,
        )
    )
    await OpenAIServer._extract_metrics(fake_server, req_out_zero, raw_req)  # type: ignore[arg-type]
    assert len(raw_req.state.perf_metrics_records) == 1
    clock_sync = raw_req.state.perf_metrics_records[0]["phases"]["server"]["clock_sync"]
    assert clock_sync["calibrated"] is False
    assert clock_sync["error_bound_ms"] is None

    # When best_of > n reorders outputs[0] to sequence 1 (reindexing .index=0), _extract_metrics
    # must resolve sequence 1's calibrated=True snapshot rather than sequence 0's fallback.
    req_best = GenerationRequest(
        prompt_token_ids=[10],
        sampling_params=SamplingParams(
            max_tokens=4, n=1, best_of=2, temperature=1.0, return_perf_metrics=True
        ),
        streaming=False,
    )
    req_best.set_id(3)
    gen_best = GenerationResult(req_best, executor=proxy)
    gen_best.__dict__["_grpc_clock_calibration"] = {0: cal_zero, 1: cal_seq1}
    req_out_best = RequestOutput._from_generation_result(gen_best)
    req_out_best._done = True
    req_out_best._outputs[0].cumulative_logprob = -5.0
    req_out_best._outputs[0].request_perf_metrics = perf  # type: ignore[assignment]
    req_out_best._outputs[1].cumulative_logprob = -1.0
    req_out_best._outputs[1].request_perf_metrics = perf  # type: ignore[assignment]
    raw_req.state.perf_metrics_records.clear()
    await OpenAIServer._extract_metrics(fake_server, req_out_best, raw_req)  # type: ignore[arg-type]
    assert len(raw_req.state.perf_metrics_records) == 1
    assert (
        raw_req.state.perf_metrics_records[0]["phases"]["server"]["clock_sync"]["calibrated"]
        is True
    )

    # An unpopulated pre-seeded dict {} falls back to proxy.clock_calibration_info().
    req_out_zero.__dict__["_grpc_clock_calibration"] = {}
    raw_req.state.perf_metrics_records.clear()
    await OpenAIServer._extract_metrics(fake_server, req_out_zero, raw_req)  # type: ignore[arg-type]
    assert len(raw_req.state.perf_metrics_records) == 1
    assert (
        raw_req.state.perf_metrics_records[0]["phases"]["server"]["clock_sync"]["calibrated"]
        is True
    )

    # 2. clock_sync_from_headers parses X-TRTLLM-Clock-Sync once and logs only one warning on
    # malformed input.
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(pm_logger, "warning", lambda *args, **kwargs: warnings.append(args))
    clk, bound = clock_sync_from_headers({CLOCK_SYNC_HEADER: "malformed"}, 10.0, 11.0)
    assert clk.to_reference_time(5.0) == 5.0
    assert bound is None
    assert len(warnings) == 1

    valid_headers = {CLOCK_SYNC_HEADER: build_clock_sync_header(100.01, 100.03)}
    clk2, bound2 = clock_sync_from_headers(valid_headers, 50.0, 50.04)
    # offset = ((100.01 - 50.0) + (100.03 - 50.04)) / 2 = 50.0; excess = 0.04 - 0.02 = 0.02.
    assert clk2.to_reference_time(100.01) == pytest.approx(50.01)
    assert bound2 == pytest.approx(0.01)
    assert adjusted_clock_from_headers(valid_headers, 50.0, 50.04).to_reference_time(
        100.01
    ) == pytest.approx(50.01)
    assert clock_sync_error_bound_from_headers(valid_headers, 50.0, 50.04) == pytest.approx(0.01)
