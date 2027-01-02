# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle and fault-injection CPU tests for rank-0 direct gRPC serving."""

from __future__ import annotations

import asyncio
import os
import signal
import threading
import time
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
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    DirectRankLifecycleConfig,
    DirectRankLifecycleSupervisor,
    LifecycleExitReport,
    LifecyclePhase,
    make_supervised_leader_runner,
)
from tensorrt_llm.executor.grpc.lifecycle import EXIT_OK, EXIT_RANK_DEAD, EXIT_STARTUP_FAILED
from tensorrt_llm.executor.request import GenerationRequest

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    def cancel(self) -> bool: ...


def _make_step_llm_response(client_id: int, tokens: list[int], *, is_final: bool) -> LlmResponse:
    t_res = tllm.Result()
    t_res.is_final = is_final
    t_res.is_sequence_final = is_final
    t_res.output_token_ids = [list(tokens)]
    t_res.sequence_index = 0
    t_res.decoding_iter = 1
    t_res.finish_reasons = [
        tllm.FinishReason.END_ID if is_final else tllm.FinishReason.NOT_FINISHED
    ]
    py_res = PyResult(prompt_len=3, max_new_tokens=16, return_log_probs=False)
    llm_res = LlmResult(t_res, py_res, is_final=is_final)
    return LlmResponse(client_id, result=llm_res, client_id=client_id)


class _ControllableFakeWorker:
    """Fake worker allowing deterministic request holding/completion during fault injection."""

    def __init__(self, *, auto_finish: bool = True) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine = None
        self.llm_args = None
        self.max_seq_len = 256
        self.vocab_size = 256
        self._lock = threading.Lock()
        self._next_cid = 100
        self._auto_finish = auto_finish
        self.submitted_cids: list[int] = []
        self.aborted_cids: list[int] = []
        self.submitted_event = threading.Event()

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, _cid: int) -> None:
        return None

    def abort_request(self, client_id: int) -> None:
        with self._lock:
            self.aborted_cids.append(int(client_id))

    def finish_cid(self, client_id: int, tokens: list[int]) -> None:
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        q.put([_make_step_llm_response(client_id, tokens, is_final=True)])

    def submit(self, request: GenerationRequest) -> None:
        cid = int(request.id or 0)
        with self._lock:
            self.submitted_cids.append(cid)
        self.submitted_event.set()
        if self._auto_finish:
            self.finish_cid(cid, [11, 12])


def test_sigterm_during_synchronous_startup_interrupts_cleanly_and_restores_handlers(
    svc_mod: ModuleType,
) -> None:
    """Main-thread SIGTERM during synchronous startup aborts cleanly with exit code 143."""
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    startup_entered = threading.Event()
    startup_interrupted = threading.Event()
    seen_phase: list[LifecyclePhase] = []

    def _interrupt_startup() -> None:
        startup_interrupted.set()

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(install_signal_handlers=True, drain_grace_ms=200),
        interrupt_startup_fn=_interrupt_startup,
    )

    def _fire_sigterm() -> None:
        assert startup_entered.wait(timeout=3.0)
        os.kill(os.getpid(), signal.SIGTERM)

    killer = threading.Thread(target=_fire_sigterm, daemon=True)
    killer.start()

    def _slow_startup() -> DirectGrpcEngineServer:
        seen_phase.append(sup.phase)
        startup_entered.set()
        assert startup_interrupted.wait(timeout=3.0)
        raise RuntimeError("startup interrupted by SIGTERM")

    report = sup.run(_slow_startup, dead_state=svc_mod.ServerHealthState.DEAD)
    killer.join(timeout=2.0)

    assert seen_phase == [LifecyclePhase.STARTING]
    assert startup_interrupted.is_set()
    assert sup.stop_event.is_set()
    assert report.phase == LifecyclePhase.STOPPED
    assert report.signal_received == int(signal.SIGTERM)
    assert report.exit_code == 128 + int(signal.SIGTERM)
    assert signal.getsignal(signal.SIGTERM) == prev_sigterm


@pytest.mark.asyncio
async def test_startup_metrics_and_graceful_drain(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Supervisor records server startup metrics without overwriting GetInfo and drains inflight + handoffs."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=False)
    ready_server: list[DirectGrpcEngineServer] = []
    ready_ev = threading.Event()
    stop_ev = threading.Event()
    handoffs_left = [1]

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(
            install_signal_handlers=False,
            drain_grace_ms=3000,
            poll_interval_s=0.01,
        ),
        stop_event=stop_ev,
        active_handoffs_fn=lambda: handoffs_left[0],
        on_ready=lambda s: (ready_server.append(cast(DirectGrpcEngineServer, s)), ready_ev.set()),
    )
    reports: list[LifecycleExitReport] = []

    def _run() -> None:
        rep = sup.run(
            lambda: DirectGrpcEngineServer(
                worker=cast(BaseWorker, worker),
                config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
                ring_module=rm,
                service_module=sm,
            ),
            dead_state=sm.ServerHealthState.DEAD,
        )
        reports.append(rep)

    runner_thread = threading.Thread(target=_run, daemon=True)
    runner_thread.start()
    assert await asyncio.to_thread(ready_ev.wait, 5.0)
    srv = ready_server[0]

    async with grpc.aio.insecure_channel(srv.bound_address) as ch:
        ctrl = grpc_stubs.ControlServiceStub(ch)
        sess = grpc_stubs.SessionServiceStub(ch)
        info = await ctrl.GetInfo(pb.control_pb2.GetInfoRequest())
        assert "load_ms" not in info.server.startup_metrics_ms
        assert dict(info.server.startup_metrics_ms) == {}

        stream = cast(_AsyncBidiStream, sess.Stream())
        await stream.write(
            pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                    frontend_label="drain-test",
                )
            )
        )
        acc = await asyncio.wait_for(stream.read(), timeout=5.0)
        assert acc.WhichOneof("payload") == "accepted"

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
        assert await asyncio.to_thread(worker.submitted_event.wait, 5.0)

        # Trigger graceful drain; supervisor must emit DRAINING and wait for inflight + handoff.
        stop_ev.set()
        saw_draining = False
        for _ in range(5):
            msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            if (
                msg.WhichOneof("payload") == "notice"
                and msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING
            ):
                saw_draining = True
                break
        assert saw_draining
        assert runner_thread.is_alive()

        # Finish the in-flight request while active handoff still holds supervisor in DRAINING.
        worker.finish_cid(worker.submitted_cids[0], [55, 56])
        got_tokens: list[int] = []
        for _ in range(6):
            msg = await asyncio.wait_for(stream.read(), timeout=5.0)
            if msg.WhichOneof("payload") == "frame":
                for row in wire_codec.decode_frame(msg.frame):
                    if row.handle == 1:
                        got_tokens.extend(int(t) for t in row.tokens)
                if got_tokens:
                    break
        assert got_tokens == [55, 56]
        assert runner_thread.is_alive()
        # Now release the last active handoff so drain completes cleanly.
        handoffs_left[0] = 0
        stream.cancel()

    await asyncio.to_thread(runner_thread.join, 5.0)
    assert not runner_thread.is_alive()
    assert len(reports) == 1
    rep = reports[0]
    assert rep.exit_code == EXIT_OK
    assert rep.phase == LifecyclePhase.STOPPED
    assert "server_build_ms" in rep.startup_metrics_ms
    assert "server_start_ms" in rep.startup_metrics_ms
    assert "server_ready_ms" in rep.startup_metrics_ms
    assert "load_ms" not in rep.startup_metrics_ms
    assert "total_ready_ms" not in rep.startup_metrics_ms


@pytest.mark.asyncio
async def test_mid_run_peer_rank_death_emits_engine_dead_and_nonzero_exit(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Mid-run MPI peer rank death emits terminal ERROR(ENGINE_DEAD) + notice and exits non-zero."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=False)
    peer_alive = [True]
    rank_death_callbacks: list[str] = []
    ready_server: list[DirectGrpcEngineServer] = []
    ready_ev = threading.Event()
    exit_reports: list[LifecycleExitReport] = []
    stop_calls = [0]

    def _on_ready(s: DirectGrpcEngineServer) -> None:
        real_stop = s.stop

        def _stop_and_timeout(*, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
            stop_calls[0] += 1
            real_stop(grace_ms=grace_ms, runtime_timeout_s=runtime_timeout_s)
            raise TimeoutError("simulated timeout")

        setattr(s, "stop", _stop_and_timeout)
        ready_server.append(s)
        ready_ev.set()

    runner = make_supervised_leader_runner(
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        lifecycle_config=DirectRankLifecycleConfig(
            install_signal_handlers=False,
            poll_interval_s=0.01,
            fatal_flush_ms=400,
        ),
        peer_health_fn=lambda: (
            peer_alive[0],
            "" if peer_alive[0] else "MPI rank 1 exited SIGKILL",
        ),
        on_ready=_on_ready,
        on_rank_death=lambda msg: rank_death_callbacks.append(msg),
        on_exit=lambda r: exit_reports.append(r),
        ring_module=rm,
        service_module=sm,
    )
    t = threading.Thread(target=lambda: runner(cast(BaseWorker, worker)), daemon=True)
    t.start()
    assert await asyncio.to_thread(ready_ev.wait, 5.0)
    srv = ready_server[0]

    async with grpc.aio.insecure_channel(srv.bound_address) as ch:
        sess = grpc_stubs.SessionServiceStub(ch)
        stream = cast(_AsyncBidiStream, sess.Stream())
        await stream.write(
            pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                    frontend_label="fault-client",
                )
            )
        )
        acc = await asyncio.wait_for(stream.read(), timeout=5.0)
        assert acc.WhichOneof("payload") == "accepted"

        await stream.write(
            pb.session_pb2.ClientMessage(
                submit_batch=pb.session_pb2.SubmitBatch(
                    requests=[
                        pb.request_pb2.Request(
                            handle=10,
                            prompt_tokens=[1, 2],
                            streaming=True,
                            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
                        )
                    ]
                )
            )
        )
        assert await asyncio.to_thread(worker.submitted_event.wait, 5.0)

        # Inject mid-run peer rank death!
        peer_alive[0] = False
        saw_engine_dead_row = False
        saw_engine_dead_notice = False
        for _ in range(10):
            try:
                msg = await asyncio.wait_for(stream.read(), timeout=3.0)
            except (grpc.aio.AioRpcError, StopAsyncIteration):
                break
            kind = msg.WhichOneof("payload")
            if kind == "frame" and msg.frame.extras:
                if any(
                    ex.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD for ex in msg.frame.extras
                ):
                    saw_engine_dead_row = True
            elif (
                kind == "notice"
                and msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
            ):
                saw_engine_dead_notice = True
                break
        assert saw_engine_dead_row or saw_engine_dead_notice

    await asyncio.to_thread(t.join, 5.0)
    assert not t.is_alive()
    assert stop_calls[0] == 1
    assert len(exit_reports) == 1
    rep = exit_reports[0]
    assert rep.exit_code == EXIT_RANK_DEAD
    assert rep.rank_death_detected is True
    assert rank_death_callbacks and "rank 1" in rank_death_callbacks[0]


@pytest.mark.asyncio
async def test_single_frontend_disconnect_isolation_and_zero_thread_leak(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Abrupt disconnect of frontend A does not disrupt frontend B; repeated stop() leaves zero thread leaks."""
    rm, sm = native_mods
    baseline_threads = {t.name for t in threading.enumerate()}
    worker = _ControllableFakeWorker(auto_finish=True)
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            sess = grpc_stubs.SessionServiceStub(ch)
            stream_a = cast(_AsyncBidiStream, sess.Stream())
            stream_b = cast(_AsyncBidiStream, sess.Stream())
            for label, st in (("frontend-a", stream_a), ("frontend-b", stream_b)):
                await st.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                            frontend_label=label,
                        )
                    )
                )
                acc = await asyncio.wait_for(st.read(), timeout=5.0)
                assert acc.WhichOneof("payload") == "accepted"

            # Frontend A disconnects abruptly.
            stream_a.cancel()
            deadline = time.monotonic() + 3.0
            while srv.active_session_count > 1 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert srv.active_session_count == 1

            # Frontend B continues submitting & receiving frames completely unaffected.
            await stream_b.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[
                            pb.request_pb2.Request(
                                handle=99,
                                prompt_tokens=[5, 6, 7],
                                streaming=True,
                                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
                            )
                        ]
                    )
                )
            )
            got_b: list[int] = []
            for _ in range(8):
                msg = await asyncio.wait_for(stream_b.read(), timeout=5.0)
                if msg.WhichOneof("payload") == "frame":
                    for row in wire_codec.decode_frame(msg.frame):
                        if row.handle == 99:
                            got_b.extend(int(t) for t in row.tokens)
                    if got_b:
                        break
            assert got_b == [11, 12]
            stream_b.cancel()
    finally:
        # Idempotent repeated stop().
        srv.stop(grace_ms=500)
        srv.stop(grace_ms=500)

    # Verify zero leaked direct-grpc background threads.
    leaked = [
        t.name
        for t in threading.enumerate()
        if t.name not in baseline_threads and "direct-grpc" in t.name.lower()
    ]
    assert leaked == []


@pytest.mark.asyncio
async def test_peer_death_during_graceful_drain_exits_with_rank_dead_code(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Peer death occurring while draining must override EXIT_OK with EXIT_RANK_DEAD."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=False)
    peer_alive = [True]
    handoffs_left = [1]
    stop_ev = threading.Event()
    ready_ev = threading.Event()
    reports: list[LifecycleExitReport] = []

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(
            install_signal_handlers=False,
            drain_grace_ms=3000,
            poll_interval_s=0.01,
            fatal_flush_ms=100,
        ),
        stop_event=stop_ev,
        peer_health_fn=lambda: (peer_alive[0], "" if peer_alive[0] else "rank 1 died mid-drain"),
        active_handoffs_fn=lambda: handoffs_left[0],
        on_ready=lambda _s: ready_ev.set(),
    )

    def _run() -> None:
        reports.append(
            sup.run(
                lambda: DirectGrpcEngineServer(
                    worker=cast(BaseWorker, worker),
                    config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
                    ring_module=rm,
                    service_module=sm,
                ),
                dead_state=sm.ServerHealthState.DEAD,
            )
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert await asyncio.to_thread(ready_ev.wait, 5.0)
    stop_ev.set()
    await asyncio.sleep(0.05)
    peer_alive[0] = False
    await asyncio.to_thread(t.join, 5.0)
    assert not t.is_alive()
    assert len(reports) == 1
    assert reports[0].exit_code == EXIT_RANK_DEAD
    assert reports[0].rank_death_detected is True


def test_on_ready_exception_stops_started_server(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """If on_ready(server) raises, run() must stop the already-started server before propagating."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=True)
    created: list[DirectGrpcEngineServer] = []

    def _build() -> DirectGrpcEngineServer:
        srv = DirectGrpcEngineServer(
            worker=cast(BaseWorker, worker),
            config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
            ring_module=rm,
            service_module=sm,
        )
        created.append(srv)
        return srv

    def _boom(_srv: object) -> None:
        raise RuntimeError("on_ready boom")

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(install_signal_handlers=False, drain_grace_ms=100),
        on_ready=_boom,
    )
    with pytest.raises(RuntimeError, match="on_ready boom"):
        sup.run(_build, dead_state=sm.ServerHealthState.DEAD)
    assert len(created) == 1
    assert created[0].is_running is False


def test_on_ready_request_stop_returns_ok_with_single_stop_call(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Calling sup.request_stop() inside on_ready exits EXIT_OK/STOPPED with exactly one stop()."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=True)
    stop_calls = [0]
    created: list[DirectGrpcEngineServer] = []

    def _build() -> DirectGrpcEngineServer:
        srv = DirectGrpcEngineServer(
            worker=cast(BaseWorker, worker),
            config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
            ring_module=rm,
            service_module=sm,
        )
        real_stop = srv.stop

        def _counting_stop(*, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
            stop_calls[0] += 1
            real_stop(grace_ms=grace_ms, runtime_timeout_s=runtime_timeout_s)

        setattr(srv, "stop", _counting_stop)
        created.append(srv)
        return srv

    def _request_stop(_srv: object) -> None:
        sup.request_stop("on_ready stop")

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(
            install_signal_handlers=False,
            drain_grace_ms=100,
            fatal_flush_ms=50,
            poll_interval_s=0.01,
        ),
        on_ready=_request_stop,
    )
    report = sup.run(_build, dead_state=sm.ServerHealthState.DEAD)
    assert report.exit_code == EXIT_OK
    assert report.phase == LifecyclePhase.STOPPED
    assert stop_calls[0] == 1
    assert len(created) == 1
    assert created[0].is_running is False


def test_server_start_failure_returns_startup_failed_and_stops_once(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """An exception from server.start() returns EXIT_STARTUP_FAILED and invokes stop() once."""
    rm, sm = native_mods
    worker = _ControllableFakeWorker(auto_finish=True)
    stop_calls = [0]

    def _build() -> DirectGrpcEngineServer:
        srv = DirectGrpcEngineServer(
            worker=cast(BaseWorker, worker),
            config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
            ring_module=rm,
            service_module=sm,
        )
        real_stop = srv.stop

        def _fail_start(*, mark_serving: bool = True, startup_timeout_s: float = 10.0) -> str:
            del mark_serving, startup_timeout_s
            raise RuntimeError("simulated bind failure")

        def _counting_stop(*, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
            stop_calls[0] += 1
            real_stop(grace_ms=grace_ms, runtime_timeout_s=runtime_timeout_s)

        setattr(srv, "start", _fail_start)
        setattr(srv, "stop", _counting_stop)
        return srv

    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(install_signal_handlers=False, drain_grace_ms=100),
    )
    report = sup.run(_build, dead_state=sm.ServerHealthState.DEAD)
    assert report.exit_code == EXIT_STARTUP_FAILED
    assert report.phase == LifecyclePhase.DEAD
    assert "simulated bind failure" in report.reason
    assert stop_calls[0] == 1


def test_peer_rank_death_during_startup_failure_returns_rank_dead(
    svc_mod: ModuleType,
) -> None:
    """Peer rank death that sets stop_event during failed startup yields EXIT_RANK_DEAD."""
    rank_deaths: list[str] = []
    sup = DirectRankLifecycleSupervisor(
        config=DirectRankLifecycleConfig(install_signal_handlers=False, drain_grace_ms=100),
        on_rank_death=lambda msg: rank_deaths.append(msg),
    )

    def _build_with_peer_death() -> DirectGrpcEngineServer:
        sup.report_rank_death("peer rank 1 died during startup")
        raise RuntimeError("collective aborted")

    report = sup.run(_build_with_peer_death, dead_state=svc_mod.ServerHealthState.DEAD)
    assert report.exit_code == EXIT_RANK_DEAD
    assert report.phase == LifecyclePhase.DEAD
    assert report.rank_death_detected is True
    assert rank_deaths == ["peer rank 1 died during startup"]
