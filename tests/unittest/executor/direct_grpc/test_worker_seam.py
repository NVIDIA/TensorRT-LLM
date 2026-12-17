# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the direct rank-0 worker seam and DirectWorkerAdapter."""

from __future__ import annotations

import base64
import contextlib
import gc
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.bindings.executor import FinishReason as FR
from tensorrt_llm.executor import grpc as dg
from tensorrt_llm.executor import worker as worker_mod
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.grpc import CancelOutcome as CO
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import PostprocWorkerConfig, RequestError, ResponseWrapper
from tensorrt_llm.executor.zmq_wire import control as zmq_control_mod
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.utils import ManagedThread
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _req() -> GenerationRequest:
    return GenerationRequest([1, 2, 3], SamplingParams(max_tokens=4), streaming=True)


def _tllm_result(
    beams: list[list[int]],
    final: bool = False,
    cancelled: bool = False,
    reasons: list[FR] | None = None,
    seq: int = 0,
) -> tllm.Result:
    res = tllm.Result()
    res.is_final = res.is_sequence_final = final
    res.output_token_ids, res.sequence_index = beams, seq
    r = FR.CANCELLED if cancelled else (FR.END_ID if final else FR.NOT_FINISHED)
    res.finish_reasons = reasons if reasons is not None else [r for _ in beams]
    return res


def _rsp(
    cid: int,
    toks: list[int] | None = None,
    *,
    beams: list[list[int]] | None = None,
    final: bool = False,
    cancelled: bool = False,
    reasons: list[FR] | None = None,
    seq: int = 0,
) -> LlmResponse:
    t_res = _tllm_result(beams or [toks or []], final, cancelled, reasons, seq)
    py_res = PyResult(prompt_len=1, max_new_tokens=4)
    return LlmResponse(cid, result=LlmResult(t_res, py_res, is_final=final), client_id=cid)


def _exporting_rsp(
    cid: int, toks: list[int] | None = None, *, final: bool = True, corrupt_bytes: bool = False
) -> tuple[LlmResponse, set[Path]]:
    py_res = PyResult(prompt_len=1, max_new_tokens=4)
    py_res.append_mm_embeddings(torch.ones(2, 1024), [1, 1])
    py_res.set_mrope_position(torch.zeros(3, 1024), torch.zeros(1024))
    handles = [
        *(py_res.mm_embedding_handles or ()),
        py_res.mrope_position_ids_handle,
        py_res.mrope_position_deltas_handle,
    ]
    files = {
        Path("/dev/shm") / base64.b64decode(h["storage_handle"]).decode().lstrip("/")
        for h in handles
        if h is not None
    }
    raw: bytes | tllm.Result = (
        b"corrupt"
        if corrupt_bytes
        else _tllm_result([toks if toks is not None else [1]], final=final)
    )
    return LlmResponse(cid, result=LlmResult(raw, py_res, is_final=final), client_id=cid), files


class _Sink:
    def __init__(self, *, reject: bool = False, boom: bool = False) -> None:
        self.reject, self.boom = reject, boom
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
        return True

    def on_backpressure_disconnect(self, reason: str) -> None:
        self.disconnects.append(reason)


class _FakeWorker(BaseWorker):
    def __init__(
        self, on_submit: Callable[[GenerationRequest, _FakeWorker], object] | None = None
    ) -> None:
        self._last_client_id, self.rank, self._on_submit = 0, 0, on_submit
        self.postproc_config = PostprocWorkerConfig()
        self.result_queue = self.postproc_queues = self.frontend_result_queues = None
        self.proxy_holds_results, self._collective_shutdown_failed = False, True
        self._error_queue: queue.Queue[Exception] = queue.Queue()
        self._results: dict[int, GenerationResult | None] = {}
        self._client_id_to_request_id: dict[int, int] = {}
        self._refused_client_ids: set[int] = set()
        self.aborted: list[int] = []
        self._results_lock, self._delivered = threading.RLock(), threading.Event()
        eng = SimpleNamespace(
            await_responses=lambda timeout: [],
            can_enqueue_requests=lambda: True,
            _event_loop_error=None,
            _event_loop_error_delivered=self._delivered,
        )
        setattr(self, "engine", eng)
        self._await_response_helper = AwaitResponseHelper(self)
        self._fake_thread = cast(
            ManagedThread, SimpleNamespace(is_alive=lambda: False, ident=None, start=lambda: None)
        )

    def submit(self, request: GenerationRequest) -> GenerationResult:
        worker_mod.GenerationExecutorWorker.start_thread(
            cast(worker_mod.GenerationExecutorWorker, self), self._fake_thread
        )
        assert request.id is not None
        res = GenerationResult(
            request, background_error_handler=self._handle_background_error, executor=self
        )
        self._results[request.id] = res
        if self._on_submit is not None:
            self._on_submit(request, self)
        self._client_id_to_request_id[request.id] = request.id + 1000
        return res

    def abort_request(self, client_id: int) -> None:
        self.aborted.append(client_id)

    def _pop_result(self, client_id: int) -> GenerationResult | None:
        with self._results_lock:
            self._client_id_to_request_id.pop(client_id, None)
            return self._results.pop(client_id, None)

    def deliver(self, rsps: Sequence[object]) -> None:
        self._await_response_helper.process_and_handle_responses(list(rsps))


@contextlib.contextmanager
def _open(
    sinks: dict[str, _Sink],
    on_submit: Callable[[GenerationRequest, _FakeWorker], object] | None = None,
) -> Iterator[tuple[_FakeWorker, dg.DirectWorkerAdapter]]:
    worker = _FakeWorker(on_submit)
    adapter = dg.DirectWorkerAdapter(worker)
    try:
        for sid, sink in sinks.items():
            adapter.register_stream(sid, sink)
        yield worker, adapter
    finally:
        adapter.close()


def test_stream_isolation_multibeam_n_sequences_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sa, sb = _Sink(), _Sink()
    with _open({"alpha": sa, "beta": sb}) as (w, a):
        a0, a1 = a.submit_request("alpha", 0, _req()), a.submit_request("alpha", 1, _req())
        b0 = a.submit_request("beta", 0, _req())
        assert len({a0, a1, b0}) == 3 and 0 not in {a0, a1, b0}
        assert a.resolve_client_id("alpha", 0) == a0
        assert a.resolve_stream_handle(b0) == ("beta", 0)
        assert a.cancel("alpha", 0) is CO.ABORTED_IN_FLIGHT
        assert a.cancel("alpha", 0) is CO.CANCEL_PENDING
        assert w.aborted == [a0]
        w.deliver(
            [
                _rsp(a0, [], final=True, cancelled=True),
                _rsp(a1, beams=[[11, 12], [13, 14]], final=True, reasons=[FR.END_ID, FR.LENGTH]),
                _rsp(b0, [22], final=True),
            ]
        )
        assert len(sa.batches) == 1 and len(sb.batches) == 1 and isinstance(sa.items[0], tuple)
        assert w._await_response_helper.handler_kind is AwaitResponseHelper.HandlerKind.ipc_batched
        by_h = {item.handle: item for item in sa.items}
        assert by_h[0].is_cancelled and by_h[0].finish_reasons == (FR.CANCELLED,)
        assert by_h[0].token_ids == ((),)
        assert by_h[1].token_ids == ((11, 12), (13, 14))
        assert by_h[1].finish_reasons == (FR.END_ID, FR.LENGTH)
        assert sb.items[0].token_ids == ((22,),) and not a._streams["alpha"].entries
        assert a.cancel("alpha", 0) is CO.NOT_FOUND

        # n > 1 distinct sequence_index + ResponseWrapper passthrough.
        cn = a.submit_request("beta", 2, _req())
        wrapped = ResponseWrapper(_rsp(cn, [31], final=True, seq=1))
        w.deliver([_rsp(cn, [30], final=False, seq=0)])
        assert a.resolve_client_id("beta", 2) == cn
        w.deliver([wrapped])
        assert a.resolve_client_id("beta", 2) is None and sb.items[-1].raw_response is wrapped
        got_n = [(i.sequence_index, i.token_ids, i.is_final) for i in sb.items[-2:]]
        assert got_n == [(0, ((30,),), False), (1, ((31,),), True)]

        # Direct tllm.Response and serialized LlmResult bytes both decode cleanly.
        ct = a.submit_request("beta", 3, _req())
        w.deliver([tllm.Response(ct, _tllm_result([[55, 56]], True), ct)])
        assert sb.items[-1].token_ids == ((55, 56),) and sb.items[-1].finish_reasons == (FR.END_ID,)
        monkeypatch.setattr(
            tllm,
            "deserialize_result",
            lambda b: _tllm_result([[77, 78]], True) if b == b"ok" else None,
        )
        cb = a.submit_request("beta", 4, _req())
        py_b = PyResult(prompt_len=1, max_new_tokens=4)
        w.deliver([LlmResponse(cb, result=LlmResult(b"ok", py_b, is_final=True), client_id=cb)])
        assert sb.items[-1].token_ids == ((77, 78),)

        # Queued cancel evicts request immediately from _queued.
        q = a.submit_request("alpha", 2, _req(), queued=True)
        assert q in a._queued and a.cancel("alpha", 2) is CO.CANCELLED_QUEUED
        assert q not in a._queued and a.cancel("alpha", 2) is CO.NOT_FOUND
        assert a.flush_queued() == 0 and q not in w._results and sa.items[-1].is_cancelled


@pytest.mark.parametrize("bad_handle", [-1, True, False, "0"])
def test_invalid_handle_rejected_on_clean_stream(bad_handle: object) -> None:
    handle = cast(int, bad_handle)
    with _open({"clean": _Sink()}) as (_w, a):
        with pytest.raises(ValueError, match="non-negative integer"):
            a.submit_request("clean", handle, _req())
        assert a.resolve_client_id("clean", handle) is None
        assert a.cancel("clean", handle) is CO.NOT_FOUND


def test_validation_duplicate_handles_and_overlapping_adapter() -> None:
    with _open({"alpha": _Sink()}) as (w, a):
        with pytest.raises(ValueError, match="non-empty string"):
            a.register_stream("", _Sink())
        with pytest.raises(ValueError, match="already registered"):
            a.register_stream("alpha", _Sink())
        with pytest.raises(KeyError, match="Unknown or disconnected"):
            a.submit_request("missing", 0, _req())
        preset = _req()
        preset.set_id(77)
        with pytest.raises(ValueError, match="already has an id"):
            a.submit_request("alpha", 9, preset, queued=True)
        assert not a._queued and a.resolve_client_id("alpha", 9) is None
        c1 = a.submit_request("alpha", 1, _req())
        with pytest.raises(ValueError, match="Duplicate handle"):
            a.submit_request("alpha", 1, _req())
        w.deliver([_rsp(c1, [7], final=True)])
        assert a.submit_request("alpha", 1, _req()) != c1
        with pytest.raises(RuntimeError, match="already has a result queue"):
            dg.DirectWorkerAdapter(w)
    with pytest.raises(RuntimeError, match="already has a result queue"):
        dg.DirectWorkerAdapter(w)


@pytest.mark.parametrize("during_submit", ["cancel", "unregister"])
def test_blocked_submit_races(during_submit: str) -> None:
    entered, release = threading.Event(), threading.Event()

    def _block(_r: GenerationRequest, _w: _FakeWorker) -> None:
        entered.set()
        release.wait(2.0)

    with _open({"r": _Sink()}, _block) as (w, a):
        cids: list[int] = []
        t = threading.Thread(target=lambda: cids.append(a.submit_request("r", 0, _req())))
        t.start()
        assert entered.wait(2.0)
        if during_submit == "cancel":
            assert a.cancel("r", 0) is CO.DEFERRED_TO_SUBMIT
            assert a.cancel("r", 0) is CO.CANCEL_PENDING
        else:
            a.unregister_stream("r")
        release.set()
        t.join(2.0)
        assert not t.is_alive() and len(cids) == 1
        assert w.aborted == cids


def test_early_final_and_unregister_late_final() -> None:
    es = _Sink()

    def _early_final(req: GenerationRequest, wk: _FakeWorker) -> None:
        assert req.id is not None
        wk.deliver([_rsp(req.id, [7], final=True)])

    with _open({"e": es}, _early_final) as (ew, ea):
        cid_e = ea.submit_request("e", 0, _req())
        assert es.items[0].token_ids == ((7,),)
        assert cid_e not in ew._client_id_to_request_id and cid_e not in ew._results

    with _open({"d": _Sink()}) as (dw, da):
        cid_d = da.submit_request("d", 0, _req())
        da.unregister_stream("d")
        assert cid_d in dw.aborted and cid_d in dw._results
        late_rsp, files = _exporting_rsp(cid_d, [], final=True)
        assert all(p.exists() for p in files)
        dw.deliver([late_rsp])
        del late_rsp
        gc.collect()
        assert cid_d not in dw._results and not any(p.exists() for p in files)


@pytest.mark.parametrize("boom", [False, True], ids=["reject", "raise"])
def test_backpressure_isolation_and_stream_reuse(boom: bool) -> None:
    slow, fast = _Sink(reject=not boom, boom=boom), _Sink()
    with _open({"slow": slow, "fast": fast}) as (w, a):
        cs, cf = a.submit_request("slow", 0, _req()), a.submit_request("fast", 0, _req())
        w.deliver([_rsp(cs, [1]), _rsp(cf, [9])])
        w.deliver([_rsp(cf, [10], final=True)])
        assert [i.token_ids for i in fast.items] == [((9,),), ((10,),)] and fast.items[-1].is_final
        assert slow.disconnects and cs in w.aborted and cf not in w.aborted
        new_s = _Sink()
        a.register_stream("slow", new_s)
        c_new = a.submit_request("slow", 0, _req())
        w.deliver([_rsp(cs, [88], final=True), _rsp(c_new, [99], final=True)])
        assert [i.token_ids for i in new_s.items] == [((99,),)]


_DROP_CASES = (
    "detached",
    "sink_reject",
    "sink_raise",
    "decode_error",
    "post_close",
    "worker_background_error",
)


@pytest.mark.parametrize("drop_case", _DROP_CASES)
def test_undelivered_exports_released(drop_case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sink_a = _Sink(reject=(drop_case == "sink_reject"), boom=(drop_case == "sink_raise"))
    sink_b = _Sink()
    if drop_case == "decode_error":
        monkeypatch.setattr(
            tllm, "deserialize_result", MagicMock(side_effect=RuntimeError("corrupt"))
        )
    with _open({"a": sink_a, "b": sink_b}) as (w, a):
        ca, cb = a.submit_request("a", 0, _req()), a.submit_request("b", 0, _req())
        rsp, files = _exporting_rsp(
            ca, [1], final=True, corrupt_bytes=(drop_case == "decode_error")
        )
        gc.collect()
        assert all(p.exists() for p in files)
        if drop_case == "post_close":
            a.close()
            w.deliver([rsp])
        elif drop_case == "worker_background_error":
            w._error_queue.put(RuntimeError("bg fail"))
            w.deliver([rsp])
            assert sink_a.items[0].is_error and "bg fail" in (sink_a.items[0].error_message or "")
            assert ca not in w._results
        else:
            if drop_case == "detached":
                a.unregister_stream("a")
            w.deliver([rsp, _rsp(cb, [42], final=True)])
            assert sink_b.items[0].token_ids == ((42,),)
            if drop_case in ("sink_reject", "sink_raise"):
                assert sink_a.disconnects
            elif drop_case == "decode_error":
                assert sink_a.items[0].is_error and "corrupt" in (
                    sink_a.items[0].error_message or ""
                )
        del rsp
        gc.collect()
        assert not any(p.exists() for p in files)


def test_close_notifies_live_entries_aborts_drains_and_put_error_pops() -> None:
    sa = _Sink()
    with _open({"a": sa}) as (w, a):
        c_live, c_q = (
            a.submit_request("a", 0, _req()),
            a.submit_request("a", 1, _req(), queued=True),
        )
        a.close()
        assert {i.handle for i in sa.items} == {0, 1}
        assert all(
            i.is_error and i.is_final and i.error_message == "adapter closed" for i in sa.items
        )
        assert c_live in w.aborted and c_q not in w._results and not a._queued
        late_rsp, files = _exporting_rsp(c_live, [5], final=True)
        assert all(p.exists() for p in files)
        w.deliver([late_rsp])
        del late_rsp
        gc.collect()
        assert not any(p.exists() for p in files) and len(sa.items) == 2
        with pytest.raises(RuntimeError, match="closed"):
            a.register_stream("b", _Sink())
        with pytest.raises(RuntimeError, match="closed"):
            a.submit_request("a", 2, _req())

    with _open({"a": _Sink()}) as (w2, a2):
        cid = a2.submit_request("a", 0, _req())
        w2.set_result_queue(
            SimpleNamespace(put=MagicMock(side_effect=RuntimeError("bridge put failed")))
        )
        with pytest.raises(RuntimeError, match="bridge put failed"):
            w2.deliver([_rsp(cid, [1], final=True)])
        assert cid not in w2._results


@pytest.mark.parametrize("reject_sink", [False, True], ids=["accept", "reject"])
def test_event_loop_error_broadcast_keeps_kill_gate_clear(reject_sink: bool) -> None:
    sink = _Sink(reject=reject_sink)
    with _open({"s": sink}) as (w, a):
        c_inf, c_q = a.submit_request("s", 0, _req()), a.submit_request("s", 1, _req(), queued=True)
        setattr(w.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert w._await_response_helper(timeout=0.01) is False
        assert w._await_response_helper.handler_kind is AwaitResponseHelper.HandlerKind.ipc_batched
        assert not w._delivered.is_set() and c_inf not in w._results and c_q not in w._results
        assert not a._queued
        if not reject_sink:
            assert {i.handle for i in sink.items} == {0, 1}
            assert all(
                i.is_error and "Event loop terminated with error: kv oom" in (i.error_message or "")
                for i in sink.items
            )
        else:
            assert sink.disconnects

    sink_q = _Sink()
    with _open({"q": sink_q}) as (wq, aq):
        aq.submit_request("q", 0, _req(), queued=True)
        setattr(wq.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert wq._await_response_helper(timeout=0.01) is False and not wq._delivered.is_set()
        assert aq.flush_queued() == 1 and len(sink_q.items) == 1
        assert sink_q.items[0].is_error and "kv oom" in (sink_q.items[0].error_message or "")


def test_start_thread_concurrent_first_submit_starts_once() -> None:
    for _ in range(20):
        stub, stop_ev = _FakeWorker(), threading.Event()
        err_q: queue.Queue[Exception] = queue.Queue()
        managed = ManagedThread(
            lambda: not stop_ev.wait(0.05), error_queue=err_q, name="test_start", stop_event=stop_ev
        )
        barrier, errors, err_lock = threading.Barrier(16), [], threading.Lock()

        def _caller() -> None:
            try:
                barrier.wait(timeout=5.0)
                worker_mod.GenerationExecutorWorker.start_thread(
                    cast(worker_mod.GenerationExecutorWorker, stub), managed
                )
            except BaseException as exc:
                with err_lock:
                    errors.append(exc)

        callers = [threading.Thread(target=_caller) for _ in range(16)]
        for c in callers:
            c.start()
        for c in callers:
            c.join(timeout=5.0)
            assert not c.is_alive()
        try:
            assert errors == [] and managed.is_alive() and managed.ident is not None
        finally:
            managed.stop()
            managed.join(timeout=2.0)
        assert not managed.is_alive() and err_q.empty()


def test_direct_worker_main_lifecycle_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch._dynamo.config as dynamo_config

    comm = MagicMock(allgather=lambda v: [v])
    built: list[MagicMock] = []
    seen: list[object] = []
    forbid = MagicMock(side_effect=AssertionError("ZMQ forbidden"))

    def _mk_w(**kw: object) -> MagicMock:
        w = MagicMock(proxy_holds_results=False, init_kw=kw)
        w.__enter__.return_value, w.engine.peer_response_packer = w, None
        w._await_response_helper.serve_engine_wire_mode = "off"
        built.append(w)
        return w

    def _set(**kw: object) -> None:
        for k, v in kw.items():
            monkeypatch.setattr(worker_mod, k, v)

    _set(mpi_comm=lambda: comm, mpi_rank=lambda: 0, set_mpi_session_cpp=lambda _c: None)
    _set(IpcQueue=forbid, FusedIpcQueue=forbid)
    monkeypatch.setattr(zmq_control_mod, "ZmqControlServer", forbid)

    monkeypatch.setenv("TRTLLM_WORKER_DISABLE_GC", "1")
    monkeypatch.delenv("TORCH_DYNAMO_RUN_GC_AFTER_COMPILE", raising=False)
    was_gc, prev_dynamo = gc.isenabled(), dynamo_config.run_gc_after_compile
    dynamo_config.run_gc_after_compile = True
    try:
        worker_mod.direct_worker_main("error", seen.append, worker_cls=_mk_w)
        assert not gc.isenabled() and dynamo_config.run_gc_after_compile is False
    finally:
        dynamo_config.run_gc_after_compile = prev_dynamo
        if was_gc:
            gc.enable()
    monkeypatch.delenv("TRTLLM_WORKER_DISABLE_GC", raising=False)
    w0 = built[-1]
    assert len(seen) == 1 and w0.init_kw["rpc_addr"] is None
    assert w0.engine.peer_response_packer is None and w0.block_subordinates.call_count == 1

    _set(mpi_rank=lambda: 1)
    seen.clear()
    worker_mod.direct_worker_main("error", None, worker_cls=_mk_w)
    assert seen == [] and built[-1].block_subordinates.call_count == 1

    n_built = len(built)
    _set(mpi_rank=lambda: 0)
    with pytest.raises(ValueError, match="requires a callable"):
        worker_mod.direct_worker_main("error", None, worker_cls=_mk_w)
    peer_comm = MagicMock(allgather=lambda v: ["Direct worker mode requires a callable.", v])
    _set(mpi_rank=lambda: 1, mpi_comm=lambda: peer_comm)
    with pytest.raises(ValueError, match="requires a callable"):
        worker_mod.direct_worker_main("error", None, worker_cls=_mk_w)
    assert len(built) == n_built

    _set(mpi_comm=lambda: comm, mpi_rank=lambda: 0)
    boom = MagicMock(side_effect=RuntimeError("CUDA out of memory"))
    with pytest.raises(
        RuntimeError, match=r"Executor worker returned error on rank 0: \[resource\]"
    ):
        worker_mod.direct_worker_main("error", seen.append, worker_cls=boom)

    def _q(*_a: object, **_kw: object) -> MagicMock:
        return MagicMock(notify_with_retry=lambda _m: True, get=lambda: None)

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
    _set(IpcQueue=_q, FusedIpcQueue=_q, capture_worker_process_identity=lambda _r: None)
    addr = ("x", b"k")
    addrs = SimpleNamespace(
        frontend_result_queue_addrs=None,
        resource_governor_queue_addr=None,
        request_queue_addr=addr,
        worker_init_status_queue_addr=addr,
        result_queue_addr=addr,
    )
    worker_mod.worker_main(addrs, "error", worker_cls=_mk_w)
    assert built[-1].engine.peer_response_packer is not None


def test_start_thread_surfaces_event_loop_error_before_and_while_alive() -> None:
    stub = _FakeWorker()
    stop_ev, err_q = threading.Event(), queue.Queue[Exception]()
    unstarted = ManagedThread(
        lambda: not stop_ev.wait(0.05), error_queue=err_q, name="cold_start", stop_event=stop_ev
    )
    setattr(stub.engine, "_event_loop_error", RuntimeError("kv oom"))
    with pytest.raises(RequestError, match="kv oom"):
        worker_mod.GenerationExecutorWorker.start_thread(
            cast(worker_mod.GenerationExecutorWorker, stub), unstarted
        )
    assert unstarted.ident is None and not unstarted.is_alive()

    setattr(stub.engine, "_event_loop_error", None)
    alive = ManagedThread(
        lambda: not stop_ev.wait(0.05), error_queue=err_q, name="alive_crash", stop_event=stop_ev
    )
    worker_mod.GenerationExecutorWorker.start_thread(
        cast(worker_mod.GenerationExecutorWorker, stub), alive
    )
    try:
        assert alive.is_alive()
        setattr(stub.engine, "_event_loop_error", RuntimeError("mid-flight crash"))
        with pytest.raises(RequestError, match="mid-flight crash"):
            worker_mod.GenerationExecutorWorker.start_thread(
                cast(worker_mod.GenerationExecutorWorker, stub), alive
            )
    finally:
        alive.stop()
        alive.join(timeout=2.0)


def test_step_batch_suppresses_post_final_and_aborts_non_final_decode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _Sink()
    monkeypatch.setattr(
        tllm, "deserialize_result", MagicMock(side_effect=RuntimeError("corrupt frame"))
    )
    with _open({"s": sink}) as (w, a):
        c1, c2 = a.submit_request("s", 0, _req()), a.submit_request("s", 1, _req())
        extra_final, files1 = _exporting_rsp(c1, [2], final=True)
        bad_non_final, files2 = _exporting_rsp(c2, final=False, corrupt_bytes=True)
        extra_after_err, files3 = _exporting_rsp(c2, [3], final=True)
        assert all(p.exists() for p in files1 | files2 | files3)
        a._on_step_batch([_rsp(c1, [1], final=True), extra_final])
        w.deliver([bad_non_final, extra_after_err])
        del extra_final, bad_non_final, extra_after_err
        gc.collect()
        assert not any(p.exists() for p in files1 | files2 | files3)
        assert [i.handle for i in sink.items] == [0, 1]
        assert sink.items[0].token_ids == ((1,),) and sink.items[0].is_final
        assert sink.items[1].is_error and "corrupt frame" in (sink.items[1].error_message or "")
        assert c2 in w.aborted and c1 not in w.aborted


def test_unsubmitted_request_multimodal_handles_released() -> None:
    def _mm_req() -> tuple[GenerationRequest, MagicMock]:
        req, rel = _req(), MagicMock()
        setattr(req, "multimodal_params", SimpleNamespace(release_handles=rel))
        return req, rel

    def _fail_submit(req: GenerationRequest, _w: _FakeWorker) -> None:
        if req.id == 1:
            raise RequestError("bad request")
        raise RuntimeError("unexpected submit error")

    with _open({"s": _Sink()}, _fail_submit) as (_w, a):
        r_req_err, rel_req_err = _mm_req()
        a.submit_request("s", 0, r_req_err)
        assert rel_req_err.call_count == 1
        r_exc, rel_exc = _mm_req()
        with pytest.raises(RuntimeError, match="unexpected submit error"):
            a.submit_request("s", 1, r_exc)
        assert rel_exc.call_count == 1

    with _open({"s": _Sink(), "u": _Sink()}) as (w, a):
        r_cancel, rel_cancel = _mm_req()
        r_unreg, rel_unreg = _mm_req()
        r_crash, rel_crash = _mm_req()
        a.submit_request("s", 0, r_cancel, queued=True)
        assert a.cancel("s", 0) is CO.CANCELLED_QUEUED and rel_cancel.call_count == 1
        a.submit_request("u", 0, r_unreg, queued=True)
        a.unregister_stream("u")
        assert rel_unreg.call_count == 1
        a.submit_request("s", 1, r_crash, queued=True)
        a.submit_request("s", 2, _req())
        setattr(w.engine, "_event_loop_error", RuntimeError("crash"))
        assert w._await_response_helper(timeout=0.01) is False
        assert rel_crash.call_count == 1

    with _open({"s": _Sink()}) as (_w, a):
        r_close, rel_close = _mm_req()
        a.submit_request("s", 0, r_close, queued=True)
        a.close()
        assert rel_close.call_count == 1


def test_retiring_blocks_handle_reuse_and_avoids_close_duplicate() -> None:
    in_push, allow_ret = threading.Event(), threading.Event()
    pushed: list[dg.DirectResponseItem] = []

    class _BlockingSink:
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if any(i.handle == 0 and not i.is_error for i in items):
                in_push.set()
                allow_ret.wait(2.0)
            pushed.extend(items)
            return True

        def on_backpressure_disconnect(self, _reason: str) -> None:
            pass

    w = _FakeWorker()
    a = dg.DirectWorkerAdapter(w)
    a.register_stream("s", _BlockingSink())
    c0, c1 = a.submit_request("s", 0, _req()), a.submit_request("s", 1, _req())
    t = threading.Thread(target=lambda: w.deliver([_rsp(c0, [7], final=True)]))
    t.start()
    assert in_push.wait(2.0)
    assert a.resolve_client_id("s", 0) is None and a.cancel("s", 0) is CO.NOT_FOUND
    with pytest.raises(ValueError, match="Duplicate handle"):
        a.submit_request("s", 0, _req())
    a.close()
    allow_ret.set()
    t.join(2.0)
    assert not t.is_alive() and c1 in w.aborted and c0 not in w.aborted
    by_h0 = [i for i in pushed if i.handle == 0]
    by_h1 = [i for i in pushed if i.handle == 1]
    assert len(by_h0) == 1 and by_h0[0].token_ids == ((7,),) and not by_h0[0].is_error
    assert len(by_h1) == 1 and by_h1[0].error_message == "adapter closed"


def test_release_failure_does_not_abort_healthy_stream_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.grpc import direct_adapter as da_mod

    monkeypatch.setattr(
        da_mod,
        "release_undelivered_response",
        MagicMock(side_effect=RuntimeError("corrupt shm handle")),
    )
    healthy = _Sink()
    with _open({"a": _Sink(), "b": healthy}) as (w, a):
        ca, cb = a.submit_request("a", 0, _req()), a.submit_request("b", 0, _req())
        a.unregister_stream("a")
        w.deliver([_rsp(ca, [1], final=True), _rsp(cb, [42], final=True)])
        assert [i.token_ids for i in healthy.items] == [((42,),)] and healthy.items[0].is_final
