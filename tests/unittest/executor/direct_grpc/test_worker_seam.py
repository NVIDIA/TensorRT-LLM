# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for direct rank-0 worker seam and DR-03 B/A adapters."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm.bindings.executor import FinishReason as FR
from tensorrt_llm.executor import grpc as dg
from tensorrt_llm.executor import worker as worker_mod
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.grpc import CancelOutcome as CO
from tensorrt_llm.executor.grpc import DirectDispatchMode as Mode
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import PostprocWorkerConfig
from tensorrt_llm.executor.zmq_wire import control as zmq_control_mod
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only
MODES = [Mode.STEP_BATCHED, Mode.PER_REQUEST]
_RES_BASE: dict[str, object] = dict.fromkeys(
    "context_phase_params request_perf_metrics cum_log_probs log_probs generation_logits "
    "additional_context_outputs additional_generation_outputs context_logits".split()
) | {"decoding_iter": 1, "avg_decoded_tokens_per_iter": 1.0, "sequence_index": 0}


def _req() -> GenerationRequest:
    return GenerationRequest([1, 2, 3], SamplingParams(max_tokens=4), streaming=True)


def _rsp(cid: int, toks: list[int], final: bool = False, canc: bool = False) -> SimpleNamespace:
    fr = FR.CANCELLED if canc else (FR.END_ID if final else FR.NOT_FINISHED)
    res = SimpleNamespace(**_RES_BASE, is_final=final, finish_reasons=[fr], output_token_ids=[toks])
    return SimpleNamespace(client_id=cid, request_id=cid, result=res, has_error=lambda: False)


class _Sink:
    def __init__(self, *, reject: bool = False, boom: bool = False) -> None:
        self.reject, self.boom, self._ev = reject, boom, threading.Event()
        self.batches: list[list[dg.DirectResponseItem]] = []
        self.items: list[dg.DirectResponseItem] = []
        self.disconnects: list[str] = []

    def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
        if self.boom:
            raise RuntimeError("broken sink")
        if self.reject:
            return False
        self.batches.append(list(items))
        self.items.extend(items)
        self._ev.set()
        return True

    def on_backpressure_disconnect(self, reason: str) -> None:
        self.disconnects.append(reason)

    def wait_n(self, n: int) -> list[dg.DirectResponseItem]:
        end = time.monotonic() + 3.0
        while len(self.items) < n and time.monotonic() < end:
            self._ev.wait(0.02)
            self._ev.clear()
        return self.items


class _FakeWorker(BaseWorker):
    def __init__(
        self, on_submit: Callable[[GenerationRequest, _FakeWorker], object] | None = None
    ) -> None:
        self._on_submit, self.postproc_config = on_submit, PostprocWorkerConfig()
        self.result_queue = self.postproc_queues = self.frontend_result_queues = None
        self._collective_shutdown_failed = True
        self._error_queue: queue.Queue[Exception] = queue.Queue()
        self._results: dict[int, GenerationResult | None] = {}
        self._client_id_to_request_id: dict[int, int] = {}
        self._refused_client_ids: set[int] = set()
        self.aborted: list[int] = []
        self._delivered = threading.Event()
        eng = SimpleNamespace(
            await_responses=lambda timeout: [],
            _event_loop_error=None,
            _event_loop_error_delivered=self._delivered,
        )
        setattr(self, "engine", eng)
        self._await_response_helper = AwaitResponseHelper(self)

    def submit(self, request: GenerationRequest) -> GenerationResult:
        assert request.id is not None
        self._results[request.id] = res = GenerationResult(request, executor=self)
        if self._on_submit is not None:
            self._on_submit(request, self)
        self._client_id_to_request_id[request.id] = request.id + 1000
        return res

    def abort_request(self, client_id: int) -> None:
        self.aborted.append(client_id)

    def _pop_result(self, client_id: int) -> GenerationResult | None:
        self._client_id_to_request_id.pop(client_id, None)
        return self._results.pop(client_id, None)

    def deliver(self, rsps: list[object]) -> None:
        self._await_response_helper.process_and_handle_responses(rsps)


def _setup(
    mode: Mode,
    sinks: dict[str, _Sink],
    on_submit: Callable[[GenerationRequest, _FakeWorker], object] | None = None,
) -> tuple[_FakeWorker, dg.DirectWorkerAdapter]:
    w = _FakeWorker(on_submit)
    a = dg.DirectWorkerAdapter(w, mode=mode)
    for sid, sink in sinks.items():
        a.register_stream(sid, sink)
    return w, a


@pytest.mark.parametrize("mode", MODES)
def test_direct_adapter_isolation_cancel_races_and_backpressure(mode: Mode) -> None:
    sa, sb = _Sink(), _Sink()
    w, a = _setup(mode, {"alpha": sa, "beta": sb})
    a0, a1 = a.submit_request("alpha", 0, _req()), a.submit_request("alpha", 1, _req())
    b0 = a.submit_request("beta", 0, _req())
    assert len({a0, a1, b0}) == 3 and 0 not in {a0, a1, b0}
    assert a.resolve_client_id("alpha", 0) == a0 and a.resolve_stream_handle(b0) == ("beta", 0)
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            a.submit_request("alpha", bad, _req())
    assert a.cancel("alpha", 0) is CO.ABORTED_IN_FLIGHT
    assert a.cancel("alpha", 0) is CO.ALREADY_TERMINAL and w.aborted == [a0]
    w.deliver([_rsp(a0, [], True, True), _rsp(a1, [11], True), _rsp(b0, [22], True)])
    ia, ib = sa.wait_n(2), sb.wait_n(1)
    got_a = {(i.handle, i.is_cancelled, i.token_ids) for i in ia}
    assert got_a == {(0, True, ((),)), (1, False, ((11,),))}
    assert [(i.handle, i.is_cancelled, i.token_ids) for i in ib] == [(0, False, ((22,),))]
    if mode is Mode.STEP_BATCHED:
        assert len(sa.batches) == 1 and len(sb.batches) == 1
    with pytest.raises(ValueError, match="Duplicate handle"):
        a.submit_request("alpha", 0, _req())
    q = a.submit_request("alpha", 2, _req(), queued=True)
    assert a.cancel("alpha", 2) is CO.CANCELLED_QUEUED
    assert a.cancel("alpha", 2) is CO.ALREADY_TERMINAL
    assert a.flush_queued() == 0 and q not in w._results and sa.items[-1].is_cancelled
    a.close()
    ev, rel = threading.Event(), threading.Event()

    def _block(_r: GenerationRequest, _w: _FakeWorker) -> None:
        ev.set()
        rel.wait(2.0)

    rw, ra = _setup(mode, {"r": _Sink()}, _block)
    cids: list[int] = []
    t = threading.Thread(target=lambda: cids.append(ra.submit_request("r", 0, _req())))
    t.start()
    assert ev.wait(2.0) and ra.cancel("r", 0) is CO.DEFERRED_TO_SUBMIT
    rel.set()
    t.join(2.0)
    assert rw.aborted == cids
    ra.close()
    if mode is Mode.STEP_BATCHED:
        es = _Sink()
        ew, ea = _setup(
            mode, {"e": es}, lambda r, wk: wk.deliver([_rsp(int(r.id or 0), [7], True)])
        )
        cid_e = ea.submit_request("e", 0, _req())
        assert es.items[0].token_ids == ((7,),) and cid_e not in ew._client_id_to_request_id
        ea.close()
    for boom in (False, True):
        slow, fast = _Sink(reject=not boom, boom=boom), _Sink()
        w2, a2 = _setup(mode, {"slow": slow, "fast": fast})
        cs, cf = a2.submit_request("slow", 0, _req()), a2.submit_request("fast", 0, _req())
        w2.deliver([_rsp(cs, [1]), _rsp(cf, [9])])
        w2.deliver([_rsp(cf, [10], True)])
        got = fast.wait_n(2)
        assert [i.token_ids for i in got] == [((9,),), ((10,),)] and got[-1].is_final
        assert slow.disconnects and cs in w2.aborted and cf not in w2.aborted
        a2.close()


def test_async_per_request_and_event_loop_error_gate() -> None:
    async def _run() -> None:
        sa = _Sink()
        w, a = _setup(Mode.PER_REQUEST, {"a": sa})
        cid = a.submit_request("a", 0, _req())
        w.deliver([_rsp(cid, [5]), _rsp(cid, [6], True)])
        for _ in range(50):
            if len(sa.items) >= 2:
                break
            await asyncio.sleep(0.01)
        assert [(i.token_ids, i.is_final) for i in sa.items] == [(((5,),), False), (((6,),), True)]
        a.close()

    asyncio.run(_run())
    for mode, rej in ((MODES[0], False), (MODES[1], False), (MODES[0], True)):
        sink = _Sink(reject=rej)
        w, a = _setup(mode, {"s": sink})
        a.submit_request("s", 0, _req())
        setattr(w.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert w._await_response_helper(timeout=0.01) is False
        assert w._delivered.is_set() is (not rej)
        if not rej:
            assert "kv oom" in (sink.wait_n(1)[0].error_message or "")
        a.close()


def test_worker_main_direct_seam_and_zmq_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    comm = MagicMock(allgather=lambda v: [v])
    built: list[MagicMock] = []
    created: list[str] = []
    seen: list[object] = []
    wm, forbid = worker_mod.worker_main, MagicMock(side_effect=AssertionError("ZMQ forbidden"))

    def _mk_w(**_kw: object) -> MagicMock:
        w = MagicMock(proxy_holds_results=True)
        w.__enter__.return_value, w.engine.peer_response_packer = w, None
        w._await_response_helper.serve_engine_wire_mode = "off"
        built.append(w)
        return w

    def _q(*_a: object, name: str = "", **_kw: object) -> MagicMock:
        created.append(name)
        return MagicMock(notify_with_retry=lambda _m: True, get=lambda: None)

    def _set(**kw: object) -> None:
        for k, v in kw.items():
            monkeypatch.setattr(worker_mod, k, v)

    _set(mpi_comm=lambda: comm, mpi_rank=lambda: 0, set_mpi_session_cpp=lambda _c: None)
    _set(IpcQueue=forbid, FusedIpcQueue=forbid)
    monkeypatch.setattr(zmq_control_mod, "ZmqControlServer", forbid)
    base: dict[str, object] = {"worker_cls": _mk_w, "direct_leader_runner": seen.append}
    wm(None, "error", control_addr="inproc://x", **base)
    w = built[-1]
    assert len(seen) == 1 and w.proxy_holds_results is False
    assert w.engine.peer_response_packer is None and w.block_subordinates.call_count == 1
    _set(mpi_rank=lambda: 1)
    seen.clear()
    wm(None, "error", **base)
    assert seen == [] and built[-1].block_subordinates.call_count == 1
    with pytest.raises(ValueError, match="postprocess"):
        wm(None, "error", postproc_worker_config=PostprocWorkerConfig(1), **base)
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
    _set(mpi_rank=lambda: 0, IpcQueue=_q, FusedIpcQueue=_q)
    _set(capture_worker_process_identity=lambda _r: None)
    a = ("x", b"k")
    addrs = SimpleNamespace(frontend_result_queue_addrs=None, resource_governor_queue_addr=None)
    addrs.request_queue_addr = addrs.worker_init_status_queue_addr = addrs.result_queue_addr = a
    wm(addrs, "error", worker_cls=_mk_w)
    z = built[-1]
    assert {"worker_request_queue", "worker_result_queue"} <= set(created)
    assert z.proxy_holds_results is True and z.engine.peer_response_packer is not None
