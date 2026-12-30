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
from types import ModuleType, SimpleNamespace
from typing import Literal, cast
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
from tensorrt_llm.executor.grpc import direct_adapter as da_mod
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import (
    ErrorResponse,
    PostprocWorkerConfig,
    RequestError,
    RequestRejectedError,
    ResponseWrapper,
)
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
    assert len(py_res.mm_embedding_handles or ()) == 2
    assert (
        py_res.mrope_position_ids_handle is not None
        and py_res.mrope_position_deltas_handle is not None
    )
    handles = [
        *(py_res.mm_embedding_handles or ()),
        py_res.mrope_position_ids_handle,
        py_res.mrope_position_deltas_handle,
    ]
    files = {
        Path("/dev/shm") / base64.b64decode(h["storage_handle"]).decode().lstrip("/")
        for h in handles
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
        self,
        on_submit: Callable[[GenerationRequest, _FakeWorker], object] | None = None,
        on_before_store: Callable[[GenerationRequest, _FakeWorker], object] | None = None,
    ) -> None:
        self._last_client_id, self.rank = 0, 0
        self._on_submit, self._on_before_store = on_submit, on_before_store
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
        if self._on_before_store is not None:
            self._on_before_store(request, self)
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
    on_before_store: Callable[[GenerationRequest, _FakeWorker], object] | None = None,
) -> Iterator[tuple[_FakeWorker, dg.DirectWorkerAdapter]]:
    worker = _FakeWorker(on_submit, on_before_store)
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

        # Queued cancel evicts request immediately from _queued; healthy queued submit counts as 1.
        q = a.submit_request("alpha", 2, _req(), queued=True)
        assert q in a._queued and a.cancel("alpha", 2) is CO.CANCELLED_QUEUED
        assert q not in a._queued and a.cancel("alpha", 2) is CO.NOT_FOUND
        assert a.flush_queued() == 0 and q not in w._results and sa.items[-1].is_cancelled
        qh = a.submit_request("alpha", 3, _req(), queued=True)
        assert a.flush_queued() == 1 and qh in w._results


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
    wait_ok: list[bool] = []

    def _block(_r: GenerationRequest, _w: _FakeWorker) -> None:
        entered.set()
        wait_ok.append(release.wait(5.0))

    with _open({"r": _Sink()}, _block) as (w, a):
        cids: list[int] = []
        t = threading.Thread(target=lambda: cids.append(a.submit_request("r", 0, _req())))
        t.start()
        try:
            assert entered.wait(5.0)
            if during_submit == "cancel":
                assert a.cancel("r", 0) is CO.DEFERRED_TO_SUBMIT
                assert a.cancel("r", 0) is CO.CANCEL_PENDING
            else:
                a.unregister_stream("r")
        finally:
            release.set()
            t.join(5.0)
        assert not t.is_alive() and wait_ok == [True] and len(cids) == 1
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
            i.is_error
            and i.is_final
            and i.error_message == "adapter closed"
            and i.error_cause == "generic"
            for i in sa.items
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
                i.is_error
                and i.error_cause == "engine_dead"
                and "Event loop terminated with error: kv oom" in (i.error_message or "")
                for i in sink.items
            )
        else:
            assert sink.disconnects

    sink_q = _Sink()
    with _open({"q": sink_q}) as (wq, aq):
        aq.submit_request("q", 0, _req(), queued=True)
        setattr(wq.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert wq._await_response_helper(timeout=0.01) is False and not wq._delivered.is_set()
        assert aq.flush_queued() == 0 and len(sink_q.items) == 1
        assert (
            sink_q.items[0].is_error
            and sink_q.items[0].error_cause == "engine_dead"
            and "kv oom" in (sink_q.items[0].error_message or "")
        )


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


def test_start_thread_preserves_alive_path_and_raises_after_crash_exit() -> None:
    stub = _FakeWorker()
    stop_ev, err_q = threading.Event(), queue.Queue[Exception]()
    alive = ManagedThread(
        lambda: not stop_ev.wait(0.05), error_queue=err_q, name="alive_crash", stop_event=stop_ev
    )
    worker_mod.GenerationExecutorWorker.start_thread(
        cast(worker_mod.GenerationExecutorWorker, stub), alive
    )
    try:
        assert alive.is_alive()
        setattr(stub.engine, "_event_loop_error", RuntimeError("mid-flight crash"))
        # Default ZMQ path: alive response thread returns without raising so errors are not parked.
        worker_mod.GenerationExecutorWorker.start_thread(
            cast(worker_mod.GenerationExecutorWorker, stub), alive
        )
    finally:
        alive.stop()
        alive.join(timeout=2.0)
    assert not alive.is_alive() and alive.ident is not None
    with pytest.raises(RequestError, match="mid-flight crash"):
        worker_mod.GenerationExecutorWorker.start_thread(
            cast(worker_mod.GenerationExecutorWorker, stub), alive
        )
    assert not alive.is_alive()

    setattr(stub.engine, "_event_loop_error", None)
    worker_mod.GenerationExecutorWorker.start_thread(
        cast(worker_mod.GenerationExecutorWorker, stub), alive
    )
    assert not alive.is_alive()

    # Direct adapter rejects requests immediately once _event_loop_error is set and releases handles.
    sink = _Sink()
    with _open({"s": sink}) as (w, a):
        req_q, rel_q = _req(), MagicMock()
        setattr(req_q, "multimodal_params", SimpleNamespace(release_handles=rel_q))
        a.submit_request("s", 0, req_q, queued=True)
        setattr(w.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert a.flush_queued() == 0 and rel_q.call_count == 1
        assert len(sink.items) == 1 and sink.items[0].is_error
        assert "kv oom" in (sink.items[0].error_message or "") and not w._results


@pytest.mark.parametrize("with_existing", [False, True], ids=["alone", "with_in_flight"])
def test_mid_submit_crash_before_results_store_delivers_single_error(
    with_existing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = _Sink()
    triggered = False

    def _crash_before_store(_req: GenerationRequest, wk: _FakeWorker) -> None:
        nonlocal triggered
        if triggered:
            return
        triggered = True
        setattr(wk.engine, "_event_loop_error", RuntimeError("kv oom"))
        assert wk._await_response_helper(timeout=0.01) is False

    w = _FakeWorker()
    a = dg.DirectWorkerAdapter(w)
    try:
        a.register_stream("s", sink)
        c0 = a.submit_request("s", 0, _req()) if with_existing else None
        w._on_before_store = _crash_before_store
        c1 = a.submit_request("s", 1, _req())
        expected = {0, 1} if with_existing else {1}
        assert {i.handle for i in sink.items} == expected and len(sink.items) == len(expected)
        assert all(
            i.is_error and i.error_cause == "engine_dead" and "kv oom" in (i.error_message or "")
            for i in sink.items
        )
        assert c1 not in w._results and (c0 is None or c0 not in w._results)
    finally:
        a.close()

    # Concurrent broadcast + _finish on the same entry: broadcast snapshots cid, submitter pops
    # worker._results and pauses before _finish(), broadcast delivers first, then submitter
    # enters _finish() and hits the retiring/terminal guard so only one terminal item is emitted.
    sink_dup = _Sink()
    snapshotted, popped, delivered = threading.Event(), threading.Event(), threading.Event()
    wait_ok: list[bool] = []

    with _open({"s": sink_dup}) as (wd, ad):
        orig_finish = ad._finish
        finish_entered = 0

        def _paused_finish(
            entry: da_mod._Entry,
            err_msg: str | None = None,
            error_cause: Literal["generic", "engine_dead", "rejected"] = "generic",
        ) -> None:
            nonlocal finish_entered
            finish_entered += 1
            popped.set()
            wait_ok.append(delivered.wait(5.0))
            orig_finish(entry, err_msg, error_cause=error_cause)

        def _broadcast_worker() -> None:
            cids = list(wd._results.keys())
            snapshotted.set()
            wait_ok.append(popped.wait(5.0))
            for cid in cids:
                wd._pop_result(cid)
                ad._on_crash_item(ErrorResponse(cid, "race oom", cid))
            delivered.set()

        bcast_thread: list[threading.Thread] = []

        def _start_broadcast(_req: GenerationRequest, wk: _FakeWorker) -> None:
            setattr(wk.engine, "_event_loop_error", RuntimeError("race oom"))
            t = threading.Thread(target=_broadcast_worker)
            bcast_thread.append(t)
            t.start()
            wait_ok.append(snapshotted.wait(5.0))

        wd._on_submit = _start_broadcast
        monkeypatch.setattr(ad, "_finish", _paused_finish)
        try:
            cid = ad.submit_request("s", 0, _req())
        finally:
            popped.set()
            delivered.set()
            for t in bcast_thread:
                t.join(5.0)
        assert all(wait_ok) and len(wait_ok) == 3 and finish_entered == 1
        assert (
            len(sink_dup.items) == 1
            and sink_dup.items[0].is_error
            and sink_dup.items[0].error_cause == "engine_dead"
        )
        assert cid not in wd._results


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
            raise RequestRejectedError("rejected client input")
        if req.id == 2:
            raise RequestError("bad request")
        raise RuntimeError("unexpected submit error")

    sink_fail = _Sink()
    with _open({"s": sink_fail}, _fail_submit) as (_w, a):
        r_rej, rel_rej = _mm_req()
        a.submit_request("s", 0, r_rej)
        assert rel_rej.call_count == 1
        assert (
            len(sink_fail.items) == 1
            and sink_fail.items[0].is_error
            and sink_fail.items[0].error_cause == "rejected"
        )
        r_req_err, rel_req_err = _mm_req()
        a.submit_request("s", 1, r_req_err)
        assert rel_req_err.call_count == 1
        assert (
            len(sink_fail.items) == 2
            and sink_fail.items[1].is_error
            and sink_fail.items[1].error_cause == "generic"
        )
        r_exc, rel_exc = _mm_req()
        with pytest.raises(RuntimeError, match="unexpected submit error"):
            a.submit_request("s", 2, r_exc)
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
    wait_ok: list[bool] = []

    class _BlockingSink:
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if any(i.handle == 0 and not i.is_error for i in items):
                in_push.set()
                wait_ok.append(allow_ret.wait(5.0))
            pushed.extend(items)
            return True

        def on_backpressure_disconnect(self, _reason: str) -> None:
            pass

    w = _FakeWorker()
    a = dg.DirectWorkerAdapter(w)
    a.register_stream("s", _BlockingSink())
    stream = a._streams["s"]
    c0, c1 = a.submit_request("s", 0, _req()), a.submit_request("s", 1, _req())
    t = threading.Thread(target=lambda: w.deliver([_rsp(c0, [7], final=True)]))
    t.start()
    try:
        assert in_push.wait(5.0)
        assert a.resolve_client_id("s", 0) is None and a.cancel("s", 0) is CO.NOT_FOUND
        with pytest.raises(ValueError, match="Duplicate handle"):
            a.submit_request("s", 0, _req())
        a.close()
    finally:
        allow_ret.set()
        t.join(5.0)
    assert not t.is_alive() and wait_ok == [True] and stream.pushing == 0
    assert c1 in w.aborted and c0 not in w.aborted
    by_h0 = [i for i in pushed if i.handle == 0]
    by_h1 = [i for i in pushed if i.handle == 1]
    assert len(by_h0) == 1 and by_h0[0].token_ids == ((7,),) and not by_h0[0].is_error
    assert len(by_h1) == 1 and by_h1[0].error_message == "adapter closed"
    assert pushed[-1].error_message == "adapter closed"


def test_close_ordering_after_in_flight_pushes_and_rejecting_close_sink() -> None:
    # 1. Multi-stream step behind a slow sink + concurrent close(): every downstream stream
    #    receives its decided non-final token BEFORE its deferred "adapter closed" error.
    slow_entered, slow_release = threading.Event(), threading.Event()
    wait_ok: list[bool] = []
    slow_items: list[dg.DirectResponseItem] = []

    class _SlowSink:
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if any(not i.is_error for i in items):
                slow_entered.set()
                wait_ok.append(slow_release.wait(5.0))
            slow_items.extend(items)
            return True

        def on_backpressure_disconnect(self, _reason: str) -> None:
            pass

    w = _FakeWorker()
    a = dg.DirectWorkerAdapter(w)
    a.register_stream("slow", _SlowSink())
    s_slow = a._streams["slow"]
    downstream_sinks = {f"d{i}": _Sink() for i in range(6)}
    downstream_streams = []
    for sid, sink in downstream_sinks.items():
        a.register_stream(sid, sink)
        downstream_streams.append(a._streams[sid])
    c_slow = a.submit_request("slow", 0, _req())
    c_down = [a.submit_request(sid, 0, _req()) for sid in downstream_sinks]
    batch = [_rsp(c_slow, [1], final=False)] + [_rsp(c, [2], final=False) for c in c_down]
    t = threading.Thread(target=lambda: w.deliver(batch))
    t.start()
    try:
        assert slow_entered.wait(5.0)
        a.close()
    finally:
        slow_release.set()
        t.join(5.0)
    assert not t.is_alive() and wait_ok == [True] and s_slow.pushing == 0
    assert [i.error_message for i in slow_items] == [None, "adapter closed"]
    for sid, s_obj in zip(downstream_sinks, downstream_streams):
        items = downstream_sinks[sid].items
        assert s_obj.pushing == 0
        assert len(items) == 2 and not items[0].is_error and items[0].token_ids == ((2,),)
        assert items[1].is_error and items[1].error_message == "adapter closed"

    # 2. Crash with two queued entries on one stream + concurrent close(): no duplicate error,
    #    terminal close item for remaining entry arrives last, pushing == 0.
    q_entered, q_release = threading.Event(), threading.Event()
    q_wait_ok: list[bool] = []
    q_items: list[dg.DirectResponseItem] = []

    class _QueuedCrashSink:
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if {i.handle for i in items} == {0, 1, 2}:
                q_entered.set()
                q_wait_ok.append(q_release.wait(5.0))
            q_items.extend(items)
            return True

        def on_backpressure_disconnect(self, _reason: str) -> None:
            pass

    w2 = _FakeWorker()
    a2 = dg.DirectWorkerAdapter(w2)
    a2.register_stream("s", _QueuedCrashSink())
    s2 = a2._streams["s"]
    a2.submit_request("s", 0, _req())
    a2.submit_request("s", 1, _req(), queued=True)
    a2.submit_request("s", 2, _req(), queued=True)
    setattr(w2.engine, "_event_loop_error", RuntimeError("kv oom"))
    t2 = threading.Thread(target=lambda: w2._await_response_helper(timeout=0.01))
    t2.start()
    try:
        assert q_entered.wait(5.0)
        a2.close()
    finally:
        q_release.set()
        t2.join(5.0)
    assert not t2.is_alive() and q_wait_ok == [True] and s2.pushing == 0
    assert {i.handle for i in q_items} == {0, 1, 2} and len(q_items) == 3
    assert all(
        i.is_error and i.error_cause == "engine_dead" and "kv oom" in (i.error_message or "")
        for i in q_items
    )

    # 3. Rejecting or raising sink during close() still receives disconnect notice and aborts work.
    for boom in (False, True):
        bad = _Sink(reject=not boom, boom=boom)
        w3 = _FakeWorker()
        a3 = dg.DirectWorkerAdapter(w3)
        a3.register_stream("bad", bad)
        c3 = a3.submit_request("bad", 0, _req())
        a3.close()
        assert len(bad.disconnects) == 1 and c3 in w3.aborted

    # 4. close() racing a refused in-flight push carrying entry 0's final drops deferred close
    #    items and delivers one on_backpressure_disconnect instead.
    race_entered, race_release = threading.Event(), threading.Event()
    race_wait_ok: list[bool] = []
    race_after_refusal: list[dg.DirectResponseItem] = []
    race_disconnects: list[str] = []

    class _RefuseFirstAcceptLaterSink:
        def __init__(self) -> None:
            self._refused_first = False

        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if not self._refused_first:
                self._refused_first = True
                race_entered.set()
                race_wait_ok.append(race_release.wait(5.0))
                return False
            race_after_refusal.extend(items)
            return True

        def on_backpressure_disconnect(self, reason: str) -> None:
            race_disconnects.append(reason)

    w4 = _FakeWorker()
    a4 = dg.DirectWorkerAdapter(w4)
    a4.register_stream("race", _RefuseFirstAcceptLaterSink())
    s4 = a4._streams["race"]
    c4_0, c4_1 = a4.submit_request("race", 0, _req()), a4.submit_request("race", 1, _req())
    t4 = threading.Thread(target=lambda: w4.deliver([_rsp(c4_0, [9], final=True)]))
    t4.start()
    try:
        assert race_entered.wait(5.0)
        a4.close()
    finally:
        race_release.set()
        t4.join(5.0)
    assert not t4.is_alive() and race_wait_ok == [True] and s4.pushing == 0
    assert len(race_disconnects) == 1 and not race_after_refusal
    assert c4_1 in w4.aborted and c4_0 not in w4.aborted


def test_release_failure_does_not_abort_healthy_stream_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


def test_release_disagg_handles_and_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Queued and cancelled requests release disaggregated tensor handles exactly once."""
    import tensorrt_llm.executor.zmq_wire.tensor_handles as th_mod

    released: list[object] = []

    def _fake_collect(*containers: object) -> list[object]:
        out: list[object] = []
        for c in containers:
            if isinstance(c, list):
                out.extend(c)
            elif c is not None:
                out.append(c)
        return out

    monkeypatch.setattr(th_mod, "_collect_external_tensor_handles", _fake_collect)
    monkeypatch.setattr(th_mod, "release_external_tensor_handle", released.append)

    shared_h = object()
    only_dp_h = object()
    pos_h = object()
    deltas_h = object()
    mm_released: list[bool] = []

    class _FakeMM:
        multimodal_data = [shared_h]

        def release_handles(self) -> None:
            mm_released.append(True)

    class _FakeDP:
        multimodal_embedding_handles = [shared_h, only_dp_h]
        mrope_position_ids_handle = pos_h
        mrope_position_deltas_handle = deltas_h

    req = _req()
    setattr(req, "multimodal_params", _FakeMM())
    setattr(req, "disaggregated_params", _FakeDP())

    with _open({"s": _Sink()}) as (_w, a):
        a.submit_request("s", 1, req, queued=True)
        a.cancel("s", 1)

    assert mm_released == [True]
    assert released == [only_dp_h, pos_h, deltas_h]
    assert req.disaggregated_params.multimodal_embedding_handles is None
    assert req.disaggregated_params.mrope_position_ids_handle is None
    assert req.disaggregated_params.mrope_position_deltas_handle is None


def test_corrupt_final_response_skips_abort() -> None:
    """Corrupt ResponseWrapper with is_final=True must not call abort_request."""
    from tensorrt_llm.executor.utils import ResponseWrapper

    class _BadResult:
        is_final = True
        sequence_index = 0
        finish_reasons: list[object] = []

        @property
        def output_token_ids(self) -> object:
            raise RuntimeError("corrupt tokens")

    class _BadResp(da_mod.LlmResponse):
        def __init__(self, cid: int, final: bool) -> None:
            self.client_id = cid
            self._err = False
            self.result = _BadResult()
            self.result.is_final = final

        def has_error(self) -> bool:
            return False

    sink = _Sink()
    with _open({"s": sink}) as (w, a):
        c_final = a.submit_request("s", 1, _req())
        c_mid = a.submit_request("s", 2, _req())
        w.deliver(
            [
                ResponseWrapper(_BadResp(c_final, True)),
                ResponseWrapper(_BadResp(c_mid, False)),
            ]
        )
        assert c_final not in w.aborted
        assert c_mid in w.aborted
        assert len(sink.items) == 2
        assert all(item.is_error and item.is_final for item in sink.items)


def test_close_fences_submit_and_flush_queued_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify close() fences concurrent _exec_submit and flush_queued isolates bad requests."""
    sink_bad = _Sink()
    sink_good = _Sink()
    with _open({"bad": sink_bad, "good": sink_good}) as (w, a):
        orig_submit = w.submit

        def _flaky_submit(req: object) -> None:
            cid = getattr(req, "id", None)
            if cid == bad_cid:
                w._client_id_to_request_id[cid] = cid
                raise RuntimeError("unexpected submit boom")
            orig_submit(req)

        bad_cid = a.submit_request("bad", 1, _req(), queued=True)
        good_cid = a.submit_request("good", 1, _req(), queued=True)
        setattr(w, "submit", _flaky_submit)
        flushed = a.flush_queued()
        assert flushed == 1
        assert bad_cid in w.aborted
        assert len(sink_bad.items) == 1 and sink_bad.items[0].is_error
        w.deliver([_rsp(good_cid, [99], final=True)])
        assert [i.token_ids for i in sink_good.items] == [((99,),)]

    # Verify close() waits until a concurrent _exec_submit exits and aborts the late submission.
    entered = threading.Event()
    release = threading.Event()
    close_waiting = threading.Event()
    close_done = threading.Event()
    sub_cids: list[int] = []
    with _open({"s": _Sink()}) as (w, a):
        orig_sub = w.submit
        orig_wait = a._submit_cond.wait

        def _slow_submit(req: GenerationRequest) -> GenerationResult:
            entered.set()
            release.wait(timeout=5.0)
            return orig_sub(req)

        def _instrumented_wait(timeout: float | None = None) -> bool:
            close_waiting.set()
            return orig_wait(timeout)

        setattr(w, "submit", _slow_submit)
        monkeypatch.setattr(a._submit_cond, "wait", _instrumented_wait)
        t_sub = threading.Thread(
            target=lambda: sub_cids.append(a.submit_request("s", 1, _req())),
            daemon=True,
        )
        t_close = threading.Thread(target=lambda: (a.close(), close_done.set()), daemon=True)
        t_sub.start()
        try:
            assert entered.wait(timeout=5.0)
            t_close.start()
            assert close_waiting.wait(timeout=5.0)
            assert not close_done.is_set()
        finally:
            release.set()
            t_sub.join(timeout=5.0)
            t_close.join(timeout=5.0)
        assert not t_sub.is_alive() and not t_close.is_alive()
        assert close_done.is_set()
        assert len(sub_cids) == 1 and sub_cids[0] in w.aborted


def test_real_base_worker_submit_error_no_double_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BaseWorker.submit finally handle release is not doubled even under RpcWorkerMixin MRO."""
    import tensorrt_llm.executor.zmq_wire.tensor_handles as th_mod
    from tensorrt_llm.executor.utils import RequestError

    released: list[object] = []

    def _fake_collect(*objs: object) -> list[object]:
        out: list[object] = []
        for obj in objs:
            if isinstance(obj, list):
                out.extend(obj)
            elif obj is not None:
                out.append(obj)
        return out

    monkeypatch.setattr(th_mod, "_collect_external_tensor_handles", _fake_collect)
    monkeypatch.setattr(th_mod, "release_external_tensor_handle", released.append)

    class _MixinWrapper(BaseWorker):
        def submit(self, request: GenerationRequest) -> object:
            return super().submit(request)

    class _RealSubmitWorker(_MixinWrapper):
        def __init__(self) -> None:
            self.rank = 0
            self.result_queue = None
            self.postproc_queues = None
            self.frontend_result_queues = None
            self.proxy_holds_results = True
            self._results: dict[int, object] = {}
            self._client_id_to_request_id: dict[int, int] = {}
            self._next_cid = 0
            self.engine = SimpleNamespace(_event_loop_error=None)

        @property
        def enable_postprocess_parallel(self) -> bool:
            return False

        def start(self) -> None:
            return None

        def _get_next_client_id(self) -> int:
            self._next_cid += 1
            return self._next_cid

        def _get_logprob_params(self, request: object) -> None:
            return None

        def _handle_background_error(self) -> None:
            return None

        def set_result_queue(self, q: object) -> None:
            self.result_queue = q

        def _enqueue_request(self, request: object) -> int:
            raise RequestError("simulated enqueue failure")

    w = _RealSubmitWorker()
    a = dg.DirectWorkerAdapter(w)
    sink = _Sink()
    a.register_stream("s", sink)
    dp_handle = object()

    class _FakeDP:
        request_type = "context_only"
        context_cancellation_token = None
        multimodal_embedding_handles = [dp_handle]
        mrope_position_ids_handle = None
        mrope_position_deltas_handle = None

    req = GenerationRequest([1, 2], SamplingParams(max_tokens=1))
    setattr(req, "disaggregated_params", _FakeDP())
    a.submit_request("s", 1, req)
    assert released == [dp_handle]
    assert req.disaggregated_params.multimodal_embedding_handles is None
    a.close()


def test_multisession_crash_retires_all_streams_before_on_fatal_error() -> None:
    """Verify multi-session crash emits terminal ERROR rows for all active streams before DEAD."""
    events: list[tuple[str, object]] = []

    class _RecordingSink(_Sink):
        def __init__(self, sid: str) -> None:
            super().__init__()
            self._sid = sid

        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            for it in items:
                events.append((self._sid, it.handle))
            return super().try_push_batch(items)

    w = _FakeWorker()
    a = dg.DirectWorkerAdapter(w, on_fatal_error=lambda msg: events.append(("DEAD", msg)))
    s1, s2 = _RecordingSink("s1"), _RecordingSink("s2")
    a.register_stream("s1", s1)
    a.register_stream("s2", s2)
    cid1 = a.submit_request("s1", 10, _req())
    cid2 = a.submit_request("s2", 20, _req())
    # Worker broadcasts one ErrorResponse per pending client_id sequentially.
    a._on_crash_item(ErrorResponse(cid1, "CUDA OOM", cid1))
    a._on_crash_item(ErrorResponse(cid2, "CUDA OOM", cid2))
    assert events == [("s1", 10), ("s2", 20), ("DEAD", "CUDA OOM")]
    assert (
        len(s1.items) == 1
        and s1.items[0].is_error
        and s1.items[0].is_final
        and s1.items[0].error_cause == "engine_dead"
    )
    assert (
        len(s2.items) == 1
        and s2.items[0].is_error
        and s2.items[0].is_final
        and s2.items[0].error_cause == "engine_dead"
    )
    a.close()

    # When a sink is holding an in-flight push, crash errors still emit with engine_dead cause
    # while on_fatal_error waits until the held push completes.
    push_entered = threading.Event()
    push_release = threading.Event()
    held_events: list[tuple[str, object]] = []
    dead_msgs: list[str] = []

    class _HeldPushSink(_Sink):
        def __init__(self, sid: str, *, hold_non_error: bool = False) -> None:
            super().__init__()
            self._sid = sid
            self._hold_non_error = hold_non_error

        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if self._hold_non_error and any(not it.is_error for it in items):
                push_entered.set()
                push_release.wait(timeout=5.0)
            for it in items:
                held_events.append((self._sid, (it.handle, it.is_error, it.error_cause)))
            return super().try_push_batch(items)

    w2 = _FakeWorker()
    a2 = dg.DirectWorkerAdapter(
        w2,
        on_fatal_error=lambda msg: (held_events.append(("DEAD", msg)), dead_msgs.append(msg)),
    )
    hs1, hs2 = _HeldPushSink("s1", hold_non_error=True), _HeldPushSink("s2")
    a2.register_stream("s1", hs1)
    a2.register_stream("s2", hs2)
    hcid1 = a2.submit_request("s1", 10, _req())
    hcid2 = a2.submit_request("s2", 20, _req())
    t_push = threading.Thread(
        target=lambda: w2.deliver([_rsp(hcid1, [7], final=False)]),
        daemon=True,
    )
    t_push.start()
    try:
        assert push_entered.wait(timeout=5.0)
        assert a2.has_inflight_push() is True
        a2._on_crash_item(ErrorResponse(hcid2, "CUDA OOM", hcid2))
        assert dead_msgs == []
    finally:
        push_release.set()
        t_push.join(timeout=5.0)
    assert not t_push.is_alive()
    assert a2.has_inflight_push() is False
    assert a2.has_live_entries() is False
    assert dead_msgs == ["CUDA OOM"]
    assert held_events[-1] == ("DEAD", "CUDA OOM")
    for sink in (hs1, hs2):
        for handle in {it.handle for it in sink.items}:
            per_handle = [it for it in sink.items if it.handle == handle]
            assert not any(it.is_final or it.is_error for it in per_handle[:-1])
    a2.notify_fatal_error("CUDA OOM")
    a2.notify_fatal_error("CUDA OOM")
    assert dead_msgs == ["CUDA OOM"]
    assert any(it.is_error and it.error_cause == "engine_dead" for it in hs1.items)
    assert any(it.is_error and it.error_cause == "engine_dead" for it in hs2.items)
    a2.close()


def test_fatal_error_promotes_generic_errors_without_runtime_thread() -> None:
    """Adapter promotes generic errors to engine_dead once fatal error is recorded, keeping rejected."""
    sink = _Sink()
    with _open({"s": sink}) as (w, a):
        c_ok_generic = a.submit_request("s", 1, _req())
        w.deliver(
            [LlmResponse(c_ok_generic, error_msg="transient failure", client_id=c_ok_generic)]
        )
        assert len(sink.items) == 1
        assert sink.items[0].is_error and sink.items[0].error_cause == "generic"

        c_dead_rsp = a.submit_request("s", 2, _req())
        c_rejected = a.submit_request("s", 3, _req())
        c_close = a.submit_request("s", 4, _req())
        setattr(w.engine, "_fatal_error", RuntimeError("error budget exhausted"))

        w.deliver([LlmResponse(c_dead_rsp, error_msg="step aborted", client_id=c_dead_rsp)])
        assert len(sink.items) == 2
        assert sink.items[1].is_error and sink.items[1].error_cause == "engine_dead"

        assert w.result_queue is not None
        w.result_queue.put(
            [ErrorResponse(c_rejected, RequestRejectedError("prompt too long"), c_rejected)]
        )
        assert len(sink.items) == 3
        assert sink.items[2].is_error and sink.items[2].error_cause == "rejected"

        a.close()
        assert len(sink.items) == 4
        assert sink.items[3].handle == 4 and sink.items[3].is_error
        assert sink.items[3].error_cause == "engine_dead"
        assert c_close in w.aborted

    # Submit that sets _fatal_error and raises RequestError must emit one engine_dead row.
    def _fatal_request_error(_req_obj: GenerationRequest, worker_obj: _FakeWorker) -> None:
        setattr(worker_obj.engine, "_fatal_error", RuntimeError("engine crashed on submit"))
        raise RequestError("submit rejected after crash")

    sink_sub = _Sink()
    with _open({"s": sink_sub}, _fatal_request_error) as (_w_sub, a_sub):
        a_sub.submit_request("s", 10, _req())
        assert len(sink_sub.items) == 1
        assert sink_sub.items[0].is_error and sink_sub.items[0].error_cause == "engine_dead"


def test_direct_runtime_config_validation_and_stop_timeout_keeps_thread(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DirectRuntimeConfig rejects invalid values; stop timeout retains live thread ref."""
    for bad_batch in (0, -1):
        with pytest.raises(ValueError):
            dg.DirectRuntimeConfig(drain_batch_size=bad_batch)
    for bad_cap in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            dg.DirectRuntimeConfig(fatal_drain_timeout_s=bad_cap)
    assert dg.DirectRuntimeConfig(fatal_drain_timeout_s=0.0).fatal_drain_timeout_s == 0.0

    ring_mod, svc_mod = native_mods
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    native_srv = svc_mod.DirectGrpcServer(cfg)
    worker = _FakeWorker()
    runtime = dg.DirectRuntime(
        worker=worker,
        native_server=native_srv,
        ring_mod=ring_mod,
        service_mod=svc_mod,
    )
    in_drain = threading.Event()
    release_drain = threading.Event()
    orig_drain = runtime.drain_once

    def _blocking_drain() -> int:
        in_drain.set()
        release_drain.wait(timeout=5.0)
        return orig_drain()

    monkeypatch.setattr(runtime, "drain_once", _blocking_drain)
    runtime.start(timeout_s=5.0)
    try:
        assert in_drain.wait(timeout=5.0)
        with pytest.raises((TimeoutError, RuntimeError)):
            runtime.stop(timeout_s=0.05)
        assert runtime.is_alive is True
        assert runtime._thread is not None
        with pytest.raises(RuntimeError):
            runtime.start(timeout_s=1.0)
    finally:
        release_drain.set()
        runtime.stop(timeout_s=5.0)
        assert not runtime.is_alive
        native_srv.stop(500)


def test_runtime_crash_fences_deferred_close_before_enter_dead(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime loop crash must wait for in-flight pushes and deferred_close before enter_dead()."""
    ring_mod, svc_mod = native_mods
    cfg = svc_mod.DirectServerConfig()
    cfg.bind_address = "127.0.0.1:0"
    native_srv = svc_mod.DirectGrpcServer(cfg)
    worker = _FakeWorker()
    runtime = dg.DirectRuntime(
        worker=worker,
        native_server=native_srv,
        ring_mod=ring_mod,
        service_mod=svc_mod,
    )

    push_entered = threading.Event()
    push_release = threading.Event()
    close_entered = threading.Event()
    close_release = threading.Event()
    dead_called = threading.Event()
    events: list[str] = []

    class _TwoPhaseSink(_Sink):
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            if any(not it.is_error for it in items):
                events.append("normal_start")
                push_entered.set()
                push_release.wait(timeout=5.0)
                events.append("normal_end")
            else:
                events.append("close_start")
                close_entered.set()
                close_release.wait(timeout=5.0)
                events.append("close_end")
            return super().try_push_batch(items)

    sink = _TwoPhaseSink()
    runtime.adapter.register_stream("s1", sink)
    cid = runtime.adapter.submit_request("s1", 1, _req())

    orig_enter_dead = native_srv.enter_dead

    def _recording_enter_dead(msg: str = "engine dead") -> None:
        events.append("enter_dead")
        dead_called.set()
        orig_enter_dead(msg)

    monkeypatch.setattr(
        runtime,
        "_server",
        SimpleNamespace(
            ring_bridge=native_srv.ring_bridge,
            poll_session_events=native_srv.poll_session_events,
            poll_cancel_events=native_srv.poll_cancel_events,
            get_session_outbox=native_srv.get_session_outbox,
            notify_session_egress=native_srv.notify_session_egress,
            close_session_slow_consumer=native_srv.close_session_slow_consumer,
            enter_draining=native_srv.enter_draining,
            enter_dead=_recording_enter_dead,
            update_kv_capacity_bytes=native_srv.update_kv_capacity_bytes,
            update_load_info_bytes=native_srv.update_load_info_bytes,
            ingress_event_fd=native_srv.ingress_event_fd,
            ack_ingress_event=native_srv.ack_ingress_event,
        ),
    )

    crash_now = threading.Event()
    close_done = threading.Event()
    orig_drain = runtime.drain_once
    orig_close = runtime.adapter.close

    def _crashing_drain() -> int:
        if crash_now.is_set():
            raise RuntimeError("injected runtime crash")
        return orig_drain()

    def _recording_close(
        *, error_cause: Literal["generic", "engine_dead", "rejected"] = "generic"
    ) -> None:
        orig_close(error_cause=error_cause)
        close_done.set()

    monkeypatch.setattr(runtime, "drain_once", _crashing_drain)
    monkeypatch.setattr(runtime.adapter, "close", _recording_close)
    runtime.start(timeout_s=5.0)
    t_push = threading.Thread(
        target=lambda: worker.deliver([_rsp(cid, [7], final=False)]), daemon=True
    )
    t_push.start()
    try:
        assert push_entered.wait(timeout=5.0)
        crash_now.set()
        assert close_done.wait(timeout=5.0)
        # While normal push is held, enter_dead must not fire.
        assert not dead_called.wait(timeout=0.05)
        push_release.set()
        # Deferred close flush starts; enter_dead must STILL wait until close_end.
        assert close_entered.wait(timeout=5.0)
        assert not dead_called.wait(timeout=0.05)
        close_release.set()
        assert dead_called.wait(timeout=5.0)
    finally:
        push_release.set()
        close_release.set()
        t_push.join(timeout=5.0)
        runtime.stop(timeout_s=5.0)
        native_srv.stop(500)

    assert events == ["normal_start", "normal_end", "close_start", "close_end", "enter_dead"]
    assert any(it.is_error and it.error_cause == "engine_dead" for it in sink.items)


def test_fatal_drain_timeout_deterministic_clock(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DirectRuntimeConfig.fatal_drain_timeout_s deterministically controls sweep timing."""
    from tensorrt_llm.executor.grpc import direct_runtime as dr_mod

    ring_mod, svc_mod = native_mods
    now_box = [100.0]
    monkeypatch.setattr(dr_mod.time, "monotonic", lambda: now_box[0])

    def _make_rt(timeout_s: float) -> tuple[dg.DirectRuntime, list[str], list[str], _FakeWorker]:
        cfg = svc_mod.DirectServerConfig()
        cfg.bind_address = "127.0.0.1:0"
        native_srv = svc_mod.DirectGrpcServer(cfg)
        drains: list[str] = []
        sweeps: list[str] = []
        w = _FakeWorker()
        rt = dg.DirectRuntime(
            worker=w,
            native_server=native_srv,
            ring_mod=ring_mod,
            service_mod=svc_mod,
            config=dg.DirectRuntimeConfig(fatal_drain_timeout_s=timeout_s),
        )
        rt.adapter.register_stream("s1", _Sink())
        rt.adapter.submit_request("s1", 1, _req())
        monkeypatch.setattr(
            rt,
            "_server",
            SimpleNamespace(enter_draining=lambda msg: drains.append(msg)),
        )
        monkeypatch.setattr(rt.adapter, "handle_fatal_error", lambda msg: sweeps.append(msg))
        return rt, drains, sweeps, w

    rt, drains, sweeps, w = _make_rt(0.25)
    setattr(w.engine, "execution_error", RuntimeError("boom"))
    rt._check_fatal_error()
    assert drains == ["boom"] and sweeps == []
    now_box[0] = 100.24
    rt._check_fatal_error()
    assert drains == ["boom"] and sweeps == []
    now_box[0] = 100.25
    rt._check_fatal_error()
    assert drains == ["boom"] and sweeps == ["boom"]

    # Zero cap sweeps immediately on first observation.
    rt0, drains0, sweeps0, w0 = _make_rt(0.0)
    setattr(w0.engine, "execution_error", RuntimeError("instant"))
    rt0._check_fatal_error()
    assert sweeps0 == ["instant"] and drains0 == ["instant"]


def test_close_sync_push_drains_concurrent_pending_fatal() -> None:
    """Adapter.close() must fire deferred on_fatal_error once its synchronous close push exits."""
    w = _FakeWorker()
    fatal_msgs: list[str] = []
    close_entered = threading.Event()
    close_release = threading.Event()

    class _BlockingCloseSink(_Sink):
        def try_push_batch(self, items: Sequence[dg.DirectResponseItem]) -> bool:
            close_entered.set()
            close_release.wait(timeout=5.0)
            return super().try_push_batch(items)

    adapter = dg.DirectWorkerAdapter(w, on_fatal_error=fatal_msgs.append)
    sink = _BlockingCloseSink()
    adapter.register_stream("s1", sink)
    adapter.submit_request("s1", 1, _req())

    t_close = threading.Thread(target=lambda: adapter.close(error_cause="generic"), daemon=True)
    t_close.start()
    try:
        assert close_entered.wait(timeout=5.0)
        assert adapter.has_inflight_push() is True
        adapter.handle_fatal_error("CUDA OOM")
        assert fatal_msgs == []
        assert adapter.pending_fatal_message == "CUDA OOM"
        close_release.set()
        t_close.join(timeout=5.0)
        assert not t_close.is_alive()
    finally:
        close_release.set()
        t_close.join(timeout=5.0)

    assert adapter.has_inflight_push() is False
    assert adapter.pending_fatal_message is None
    assert fatal_msgs == ["CUDA OOM"]
