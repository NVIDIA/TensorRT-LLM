# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only unit tests for POSIX SHM relay, RequestMetaTable, and direct per-ADP PostprocWorker."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import pickle
import signal
import sys
import threading
import time
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import zmq

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker, pack_postproc_buckets
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.executor.postproc_worker import (
    PackedPostprocBucket,
    PackedPostprocDelivery,
    PostprocWorker,
)
from tensorrt_llm.executor.request import PostprocArgs, PostprocParams
from tensorrt_llm.executor.result import CompletionOutput
from tensorrt_llm.executor.shm_postproc_relay import ShmPostprocRelay, load_r0_nogil
from tensorrt_llm.executor.shm_postproc_relay_child import encode_packed_no_fp_list
from tensorrt_llm.executor.utils import ErrorResponse, namespace_client_id
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _shm_path(shm_name: str) -> Path:
    return Path("/dev/shm") / shm_name.lstrip("/")


def _plain_response(client_id: int, is_final: bool = False) -> LlmResponse:
    py_res = SimpleNamespace(
        context_logits=None,
        context_prompt_logprob_rows=None,
        generation_logits=None,
        log_probs=None,
        additional_context_outputs=None,
        additional_generation_outputs=None,
        encoder_output=None,
        mm_embedding_handles=None,
        mrope_position_ids_handle=None,
        mrope_position_deltas_handle=None,
    )
    res = LlmResult(b"tok", py_res, is_final=is_final)
    res.return_perf_metrics = False
    return LlmResponse(request_id=client_id + 100, result=res, client_id=client_id)


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM ring is Linux-only")
def test_shm_ring_wrap_and_abnormal_gc_unlink():
    """Verify ring wrap-around with >cap/2 payloads and automatic /dev/shm unlink on GC."""
    ext = load_r0_nogil()
    assert ext is not None, "bindings.internal.r0_nogil must be compiled into main bindings"

    cap = 1024 * 1024  # 1 MiB minimum
    shm_name = f"/trtllm_test_wrap_{os.getpid()}_{int(time.time() * 1000)}"
    writer = ext.ShmRingWriter(shm_name, cap)
    assert _shm_path(shm_name).exists()
    reader = ext.ShmRingReader(shm_name)
    writer.unlink_shm()
    assert not _shm_path(shm_name).exists()

    # Push >cap/2 payloads with distinct byte patterns across wraps to verify zero corruption/deadlock.
    payloads = [bytes([(wid * 37 + i) & 0xFF for i in range(600 * 1024)]) for wid in range(5)]
    received: list[tuple[int, int, bytes, bytes | None]] = []
    stop_drain = threading.Event()

    def _drain() -> None:
        while len(received) < 5 and not stop_drain.is_set():
            recs = reader.pop_batch(8, 50)
            received.extend(recs)

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    try:
        for wid, blob in enumerate(payloads):
            assert writer.push_frame(wid, 0, blob, None, 2000) is True
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert [(r[0], r[2]) for r in received] == list(enumerate(payloads))
    finally:
        stop_drain.set()
        t.join(timeout=2.0)
        assert not t.is_alive(), "Drain thread failed to exit before closing SHM reader"
        reader.close()
        assert writer.is_reader_closed() is True
        # Subsequent push must fail promptly rather than hang when reader is closed.
        assert writer.push_frame(0, 0, b"x", None, 200) is False
        writer.close(True)

    # Expired positive timeout during a wrapping push must return False promptly,
    # never converting left <= 0 into an unlimited wait (R-7).
    exp_name = f"/trtllm_test_exp_{os.getpid()}_{int(time.time() * 1000)}"
    exp_writer = ext.ShmRingWriter(exp_name, cap)
    exp_reader = ext.ShmRingReader(exp_name)
    exp_writer.unlink_shm()
    try:
        # Advance writePos past 60% of ring so next >50% frame must wrap and wait for space.
        assert exp_writer.push_frame(0, 0, b"a" * (700 * 1024), None, 200) is True
        t0 = time.monotonic()
        # Reader is alive and not draining; positive timeout must expire promptly.
        assert exp_writer.push_frame(0, 0, b"b" * (600 * 1024), None, 60) is False
        assert time.monotonic() - t0 < 2.0
    finally:
        exp_reader.close()
        exp_writer.close(True)

    # Abnormal drop (without calling close()) must unlink /dev/shm on GC.
    gc_name = f"/trtllm_test_gc_{os.getpid()}_{int(time.time() * 1000)}"
    orphan_writer = ext.ShmRingWriter(gc_name, cap)
    assert _shm_path(gc_name).exists()
    del orphan_writer
    gc.collect()
    assert not _shm_path(gc_name).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_postproc_relay_e2e_and_sigkill_cleanup():
    """Verify end-to-end SHM relay delivery, immediate /dev/shm unlink, and SIGKILL recovery."""
    chunks = [b"small", b"L" * 300]
    decoded = pickle.loads(encode_packed_no_fp_list(chunks))
    assert len(decoded) == 2
    assert all(type(x) is PackedPostprocDelivery and x.first_params is None for x in decoded)
    assert [x.raw_rsps for x in decoded] == chunks

    relay = ShmPostprocRelay(num_workers=2, capacity_mb=4)
    try:
        # Immediately unlinked after child attach: zero orphan /dev/shm files during runtime.
        assert not _shm_path(relay.shm_name).exists()
        assert relay.child_pid is not None

        clients = [
            ZeroMqQueue(address=q.address, is_server=False, name=f"test_ppw_rx_{i}")
            for i, q in enumerate(relay.proxy_queues)
        ]
        try:
            for c in clients:
                c.setup_lazily()
            relay.send_packed_batch([(0, b"p0"), (0, b"p1"), (1, b"p2")])
            relay.send_packed(0, b"with_fp", [(0, ("sp", None, None, True))])
            relay.send_generic(1, "hello")
            relay.proxy_queues[0].put(None)
            relay.proxy_queues[1].put(None)

            got0: list[object] = []
            while True:
                msg = clients[0].get(timeout=5.0)
                got0.extend(msg if isinstance(msg, list) else [msg])
                if None in got0:
                    break

            got1: list[object] = []
            while True:
                msg = clients[1].get(timeout=5.0)
                got1.extend(msg if isinstance(msg, list) else [msg])
                if None in got1:
                    break

            assert [type(x) for x in got0] == [
                PackedPostprocDelivery,
                PackedPostprocDelivery,
                PackedPostprocDelivery,
                type(None),
            ]
            d0, d1, d2 = got0[0], got0[1], got0[2]
            assert (
                isinstance(d0, PackedPostprocDelivery)
                and d0.raw_rsps == b"p0"
                and d0.first_params is None
            )
            assert (
                isinstance(d1, PackedPostprocDelivery)
                and d1.raw_rsps == b"p1"
                and d1.first_params is None
            )
            assert isinstance(d2, PackedPostprocDelivery) and d2.raw_rsps == b"with_fp"
            assert d2.first_params == [(0, ("sp", None, None, True))]
            assert isinstance(got1[0], PackedPostprocDelivery) and got1[0].raw_rsps == b"p2"
            assert got1[1] == "hello" and got1[2] is None
        finally:
            for c in clients:
                c.close()
    finally:
        relay.close()

    # Abnormal child death (SIGKILL): parent detects dead child without hanging and leaves no /dev/shm leak.
    relay2 = ShmPostprocRelay(num_workers=1, capacity_mb=4)
    pid2 = relay2.child_pid
    assert pid2 is not None
    assert not _shm_path(relay2.shm_name).exists()
    os.kill(pid2, signal.SIGKILL)
    proc2 = relay2._proc
    assert proc2 is not None
    deadline = time.monotonic() + 5.0
    while proc2.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        relay2.send_generic(0, "should-fail")
    relay2.close()
    assert not _shm_path(relay2.shm_name).exists()


def test_request_meta_table_and_packed_bucket_passthrough():
    """Verify RequestMetaTable duplicate-cid handling, rollback, and Rank-0 bucket passthrough."""
    ext = load_r0_nogil()
    assert ext is not None
    tbl = ext.RequestMetaTable()
    tbl.register_cid(10, True, False)
    tbl.register_cid(11, True, True)
    tbl.register_cid(12, False, False)

    # Duplicate cid 10 in one bucket emits first_params only once, and final erases it.
    ok, fidx, fin = tbl.scan_packed_meta([(10, False), (10, True), (11, False)])
    assert (ok, fidx, fin) == (True, [0], [10])
    assert tbl.size() == 2

    # Failing scan (cid 12 not passthrough-ok) must roll back tentative transmitted marks.
    tbl.register_cid(13, True, False)
    ok2, fidx2, fin2 = tbl.scan_packed_meta([(13, False), (12, False)])
    assert (ok2, fidx2, fin2) == (False, [], [])
    ok3, fidx3, fin3 = tbl.scan_packed_meta([(13, True)])
    assert (ok3, fidx3, fin3) == (True, [0], [13])

    # End-to-end pack_postproc_buckets -> AwaitResponseHelper.handle_for_ipc_batched.
    r1 = _plain_response(2, is_final=False)
    r2 = _plain_response(4, is_final=True)
    packed_pairs = pack_postproc_buckets([(102, r1), (104, r2)], num_postprocess_workers=2)
    assert len(packed_pairs) == 1
    _, bucket = packed_pairs[0]
    assert type(bucket) is PackedPostprocBucket and bucket.wid == 0

    sent: list[list[object]] = [[], []]
    meta_table = ext.RequestMetaTable()
    meta_table.register_cid(2, True, False)
    meta_table.register_cid(4, True, True)
    res2 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=False,
        _logprob_params=None,
    )
    res4 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=True,
        _logprob_params=None,
    )
    worker = SimpleNamespace(
        enable_postprocess_parallel=True,
        postproc_config=SimpleNamespace(num_postprocess_workers=2),
        postproc_queues=[SimpleNamespace(put=sent[i].append) for i in range(2)],
        frontend_result_queues=None,
        result_queue=None,
        _refused_client_ids=set(),
        _request_meta_table=meta_table,
        _has_background_error=lambda: False,
        _results={2: res2, 4: res4},
        _client_id_to_request_id={2: 102, 4: 104},
        _results_lock=RLock(),
    )
    worker._pop_result = BaseWorker._pop_result.__get__(worker, SimpleNamespace)

    AwaitResponseHelper(worker).handle_for_ipc_batched([bucket])
    assert len(sent[0]) == 1 and len(sent[1]) == 0
    delivery = sent[0][0][0]
    assert type(delivery) is PackedPostprocDelivery
    assert delivery.raw_rsps == bucket.raw_rsps
    assert delivery.first_params is not None and len(delivery.first_params) == 1
    assert delivery.first_params[0][0] == 0
    assert delivery.first_params[0][1] == (
        res2.sampling_params,
        res2.postproc_params,
        res2.disaggregated_params,
        res2._streaming,
    )
    assert res2._params_transmitted is True
    # Final cid 4 must be removed from both _results and _client_id_to_request_id.
    assert 4 not in worker._results
    assert 4 not in worker._client_id_to_request_id
    assert 2 in worker._results

    # Verify legacy first-response sets native transmitted bit so a later packed response
    # does not re-transmit first_params (Major #2).
    from tensorrt_llm.executor.base_worker import _get_params_for_first_rsp

    meta_table.register_cid(6, True, False)
    res6 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=False,
        _logprob_params=None,
    )
    worker._results[6] = res6
    sp6, _pp6, _dp6 = _get_params_for_first_rsp(worker, 6)
    assert sp6 is res6.sampling_params
    ok6, fidx6, fin6 = meta_table.scan_packed_meta([(6, True)])
    assert (ok6, fidx6, fin6) == (True, [], [6])

    # Verify strict per-wid FIFO ordering when an earlier fallback bucket buffers standard
    # items before a later passthrough bucket for the same wid (Major #5), AND delayed
    # retirement + ErrorResponse emission on failed relay push (Major #7 / Minor #2).
    events_in_order: list[object] = []
    err_out: list[object] = []

    class _StubRelay:
        def __init__(self, fail_batch: bool = False) -> None:
            self.fail_batch = fail_batch

        def send_packed_batch(self, items: list[tuple[int, bytes]]) -> None:
            if self.fail_batch:
                from tensorrt_llm.executor.shm_postproc_relay import PartialBatchPushError

                raise PartialBatchPushError(0, len(items))
            for wid, raw in items:
                events_in_order.append(("packed_no_fp", wid, raw))

        def send_packed(self, wid: int, raw: bytes, fp: object) -> None:
            events_in_order.append(("packed_fp", wid, raw, fp))

    class _StubQueue:
        def __init__(self, relay: _StubRelay) -> None:
            self._relay = relay

        def put(self, batch: object) -> None:
            events_in_order.append(("generic", batch))

    # Build bucket 1 (wid=0, cid=20 eligible + cid=22 ineligible so it falls back)
    # followed by bucket 2 (wid=0, cid=20 final, passthrough-eligible).
    r20_first = _plain_response(20, is_final=False)
    r22_inelig = _plain_response(22, is_final=False)
    r20_final = _plain_response(20, is_final=True)
    b1 = PackedPostprocBucket(
        0,
        [(20, False), (22, False)],
        pickle.dumps([r20_first, r22_inelig], protocol=pickle.HIGHEST_PROTOCOL),
    )
    b2 = PackedPostprocBucket(
        0,
        [(20, True)],
        pickle.dumps([r20_final], protocol=pickle.HIGHEST_PROTOCOL),
    )
    ord_meta = ext.RequestMetaTable()
    ord_meta.register_cid(20, True, False)
    ord_meta.register_cid(22, False, False)
    res20 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=False,
        _logprob_params=None,
    )
    res22 = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=False,
        _logprob_params=SimpleNamespace(prompt_logprobs=None),
    )
    stub_relay = _StubRelay()
    w_ord = SimpleNamespace(
        enable_postprocess_parallel=True,
        postproc_config=SimpleNamespace(num_postprocess_workers=2),
        postproc_queues=[_StubQueue(stub_relay), _StubQueue(stub_relay)],
        frontend_result_queues=None,
        result_queue=SimpleNamespace(put=err_out.extend),
        _refused_client_ids=set(),
        _request_meta_table=ord_meta,
        _has_background_error=lambda: False,
        _results={20: res20, 22: res22},
        _client_id_to_request_id={20: 120, 22: 122},
        _results_lock=RLock(),
    )
    w_ord._pop_result = BaseWorker._pop_result.__get__(w_ord, SimpleNamespace)
    AwaitResponseHelper(w_ord).handle_for_ipc_batched([b1, b2])
    # Fallback generic items from b1 MUST be flushed before b2's packed final!
    assert len(events_in_order) == 2
    assert events_in_order[0][0] == "generic"
    assert events_in_order[1][0] == "packed_no_fp"
    assert events_in_order[1][2] == b2.raw_rsps

    # Partial short batch write (1 of 2 committed): first final is retired cleanly without
    # error, and only the uncommitted second final receives an ErrorResponse (R-20).
    from tensorrt_llm.executor.shm_postproc_relay import PartialBatchPushError

    for cid, rid in ((30, 130), (31, 131)):
        ord_meta.register_cid(cid, True, True)
        w_ord._results[cid] = SimpleNamespace(
            sampling_params=SamplingParams(),
            postproc_params=None,
            disaggregated_params=None,
            _streaming=True,
            _params_transmitted=True,
            _logprob_params=None,
        )
        w_ord._client_id_to_request_id[cid] = rid

    def _partial_commit(items):
        events_in_order.append(("packed_batch", [w for w, _ in items[:1]]))
        raise PartialBatchPushError(1, len(items))

    stub_relay.send_packed_batch = _partial_commit
    b30 = PackedPostprocBucket(
        0,
        [(30, True)],
        pickle.dumps([_plain_response(30, is_final=True)], protocol=pickle.HIGHEST_PROTOCOL),
    )
    b31 = PackedPostprocBucket(
        0,
        [(31, True)],
        pickle.dumps([_plain_response(31, is_final=True)], protocol=pickle.HIGHEST_PROTOCOL),
    )
    with pytest.raises(PartialBatchPushError, match="short batch write 1/2"):
        AwaitResponseHelper(w_ord).handle_for_ipc_batched([b30, b31])
    assert 30 not in w_ord._results and 31 not in w_ord._results
    assert [e.client_id for e in err_out if isinstance(e, ErrorResponse)] == [31]

    # Preceding no-fp bucket flush failure before a following final with first_params must
    # also emit ErrorResponse for the following bucket's final cid (R-11).
    err_out.clear()
    for cid, rid, sent in ((32, 132, True), (33, 133, False)):
        ord_meta.register_cid(cid, True, sent)
        w_ord._results[cid] = SimpleNamespace(
            sampling_params=SamplingParams(),
            postproc_params=None,
            disaggregated_params=None,
            _streaming=True,
            _params_transmitted=sent,
            _logprob_params=None,
        )
        w_ord._client_id_to_request_id[cid] = rid

    def _fail_all(items):
        raise PartialBatchPushError(0, len(items))

    stub_relay.send_packed_batch = _fail_all
    b32 = PackedPostprocBucket(
        0,
        [(32, True)],
        pickle.dumps([_plain_response(32, is_final=True)], protocol=pickle.HIGHEST_PROTOCOL),
    )
    b33 = PackedPostprocBucket(
        0,
        [(33, True)],
        pickle.dumps([_plain_response(33, is_final=True)], protocol=pickle.HIGHEST_PROTOCOL),
    )
    with pytest.raises(PartialBatchPushError, match="short batch write 0/1"):
        AwaitResponseHelper(w_ord).handle_for_ipc_batched([b32, b33])
    assert sorted(e.client_id for e in err_out if isinstance(e, ErrorResponse)) == [32, 33]

    # Postprocess-only topology (no direct result_queue or frontend_result_queues):
    # short write surfaces the error via _error_queue and keeps _results intact (R-5).
    import queue as _queue

    err_q: _queue.Queue[Exception] = _queue.Queue()
    w_ord.result_queue = None
    w_ord.frontend_result_queues = None
    w_ord._error_queue = err_q
    ord_meta.register_cid(34, True, True)
    w_ord._results[34] = SimpleNamespace(
        sampling_params=SamplingParams(),
        postproc_params=None,
        disaggregated_params=None,
        _streaming=True,
        _params_transmitted=True,
        _logprob_params=None,
    )
    w_ord._client_id_to_request_id[34] = 134
    b34 = PackedPostprocBucket(
        0,
        [(34, True)],
        pickle.dumps([_plain_response(34, is_final=True)], protocol=pickle.HIGHEST_PROTOCOL),
    )
    with pytest.raises(PartialBatchPushError, match="short batch write 0/1"):
        AwaitResponseHelper(w_ord).handle_for_ipc_batched([b34])
    assert isinstance(err_q.get_nowait(), PartialBatchPushError)
    assert 34 in w_ord._results


def test_direct_per_adp_postproc_push_and_reg_fp_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify REG_FP pre-registration, out-of-order buffering, proxy stripping, and PyExecutor direct push."""
    monkeypatch.setattr(
        LlmResult,
        "get_result",
        lambda _self: SimpleNamespace(output_token_ids=[[1]]),
    )

    class _AsyncPipe:
        def __init__(self, items: list[object]) -> None:
            self._q: asyncio.Queue[object] = asyncio.Queue()
            for item in items:
                self._q.put_nowait(item)
            self.socket = None

        async def get_async(self) -> object:
            return await self._q.get()

        def put_nowait(self, item: object) -> None:
            self._q.put_nowait(item)

    class _Hook:
        def __init__(self) -> None:
            self.ended: list[tuple[int, str]] = []

        def on_request_end(self, req_id: int, reason: str) -> None:
            self.ended.append((req_id, reason))

    class _Record:
        def __init__(self, inp: PostprocWorker.Input, _tok: object) -> None:
            self.id = inp.rsp.client_id
            self.outputs = [CompletionOutput(index=0, text="ok")]
            self._done = False
            self._aborted = False
            self.postproc_params = inp.postproc_params
            self.metrics_dict = None
            self._disaggregated_params = inp.disaggregated_params

        def _handle_response(self, rsp: object) -> None:
            self.last_rsp = rsp

    async def _run_direct_loop() -> tuple[list[object], _Hook, dict[int, _Record]]:
        import torch

        from tensorrt_llm.executor.logprobs import (
            LogProbsResult,
            compute_prompt_logprobs,
            prompt_logprobs_from_reduced,
            reduce_prompt_logprobs,
        )

        hook = _Hook()
        worker = object.__new__(PostprocWorker)
        worker._records = {}
        worker._locally_finished_client_ids = {}
        worker._post_processor_hook = hook
        worker._record_creator = _Record
        worker._tokenizer = None
        worker._to_stop = asyncio.Event()
        worker._pre_reg_fp = {}
        worker._pending_direct = {}
        worker._fp_sp_table = {}
        seen_records: dict[int, _Record] = {}
        rec8_ready = asyncio.Event()
        err7_ready = asyncio.Event()

        def _make_rec(inp: PostprocWorker.Input, tok: object) -> _Record:
            rec = _Record(inp, tok)
            seen_records[rec.id] = rec
            if rec.id == 8:
                rec8_ready.set()
            return rec

        worker._record_creator = _make_rec

        orig_end = worker._end_record

        def _watched_end(cid: int, reason: str) -> None:
            orig_end(cid, reason)
            if cid == 7 and reason == "error":
                err7_ready.set()

        worker._end_record = _watched_end  # type: ignore[method-assign]

        # Synchronize on actual buffering into _pending_direct (no sleep-based races),
        # verify HMAC rejection on direct_pipe does not kill the worker loop (Major #9),
        # verify locally finished client_id is discarded rather than buffered (Minor #16),
        # and verify 7-field REG_FP prompt_logprobs for both dense (rsp-first) and compact
        # + full-vocab tail (REG_FP-first) paths (R-3, R-6, R-9, R-30).
        from tensorrt_llm.executor.ipc import HmacVerificationError

        # Dense context_logits response (arrives BEFORE 7-field REG_FP).
        from tensorrt_llm.executor.utils import ResponseWrapper

        dense_logits = torch.tensor([[0.2, 1.5, -0.3, 0.7], [-0.4, 0.1, 2.0, 0.3]])
        rsp7 = _plain_response(7, is_final=False)
        assert rsp7.result is not None
        rsp7.result._py_result.context_logits = dense_logits
        blob7 = pickle.dumps([rsp7], protocol=pickle.HIGHEST_PROTOCOL)

        # Compact rows + full-vocab normalized tail (arrives AFTER 7-field REG_FP).
        full_vocab_tail = torch.log_softmax(torch.tensor([[0.1, 0.4, 1.2, -0.5, 0.8]]), dim=-1)
        first_row_reduced = reduce_prompt_logprobs(
            torch.log_softmax(torch.tensor([[0.5, -0.2, 0.3, 1.1, -0.4]]), dim=-1),
            [2],
            0,
            normalized=True,
        )
        rsp8 = _plain_response(8, is_final=False)
        assert rsp8.result is not None
        rsp8.result._py_result.context_prompt_logprob_rows = [first_row_reduced]
        rsp8.result._py_result.context_prompt_last_logprobs = full_vocab_tail
        blob8 = pickle.dumps([rsp8], protocol=pickle.HIGHEST_PROTOCOL)

        worker._locally_finished_client_ids[99] = None
        rsp99 = _plain_response(99, is_final=True)
        blob99 = pickle.dumps([rsp99], protocol=pickle.HIGHEST_PROTOCOL)

        class _HmacThenAsyncPipe(_AsyncPipe):
            async def get_async(self) -> object:
                item = await super().get_async()
                if item == "__BAD_HMAC__":
                    raise HmacVerificationError("bad mac")
                return item

        direct_pipe = _HmacThenAsyncPipe([])
        meta_pipe = _AsyncPipe([])
        pull_pipe = _AsyncPipe([])
        worker._direct_pull_pipe = direct_pipe  # type: ignore[assignment]
        worker._meta_pull_pipe = meta_pipe  # type: ignore[assignment]
        worker._pull_pipe = pull_pipe  # type: ignore[assignment]

        buffered_event = asyncio.Event()

        class _WatchedPending(dict):
            def setdefault(self, key, default=None):
                res = super().setdefault(key, default)
                if key == 7:
                    buffered_event.set()
                return res

        worker._pending_direct = _WatchedPending()

        async def _feed() -> None:
            direct_pipe.put_nowait("__BAD_HMAC__")
            direct_pipe.put_nowait([PackedPostprocDelivery(blob99, None)])
            # cid 7: response arrives before 7-field REG_FP (dense prompt_logprobs).
            direct_pipe.put_nowait([PackedPostprocDelivery(blob7, None)])
            await asyncio.wait_for(buffered_event.wait(), timeout=5.0)
            assert 99 not in worker._pending_direct
            assert 7 in worker._pending_direct
            meta_pipe.put_nowait(
                (
                    "REG_FP",
                    7,
                    SamplingParams(prompt_logprobs=1),
                    None,
                    ("GD", [42], 1, 2),
                    True,
                    [0, 2],
                )
            )
            # cid 8: 7-field REG_FP arrives before response (compact + wide tail).
            meta_pipe.put_nowait(
                ("REG_FP", 8, SamplingParams(prompt_logprobs=0), None, None, True, [0, 2])
            )
            direct_pipe.put_nowait([PackedPostprocDelivery(blob8, None)])
            await asyncio.wait_for(rec8_ready.wait(), timeout=5.0)
            direct_pipe.put_nowait([ErrorResponse(7, "boom", 107)])
            await asyncio.wait_for(err7_ready.wait(), timeout=5.0)
            pull_pipe.put_nowait([None])

        outputs: list[object] = []

        async def _consume() -> None:
            async for batch in worker._mainloop():
                if batch is not None:
                    outputs.extend(batch)

        feeder = asyncio.create_task(_feed())
        consumer = asyncio.create_task(_consume())
        done, pending = await asyncio.wait(
            (feeder, consumer), timeout=10.0, return_when=asyncio.FIRST_EXCEPTION
        )
        if pending and any(not t.cancelled() and t.exception() is not None for t in done):
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        else:
            await asyncio.wait_for(asyncio.gather(feeder, consumer), timeout=10.0)
        for t in (feeder, consumer):
            if not t.cancelled():
                t.result()

        # Verify dense prompt_logprobs is NOT double-wrapped and matches Rank 0 computation.
        expected_dense = compute_prompt_logprobs(1, dense_logits, [2, 1])
        rec7_rsp = seen_records[7].last_rsp
        assert isinstance(rec7_rsp, ResponseWrapper)
        assert isinstance(rec7_rsp.logprobs, LogProbsResult)
        assert isinstance(rec7_rsp.logprobs.prompt, list)
        assert rec7_rsp.logprobs.prompt == expected_dense.prompt

        # Verify compact rows + reduced full-vocab tail matches Rank 0 reduction exactly.
        expected_compact_rows = torch.cat(
            [first_row_reduced, reduce_prompt_logprobs(full_vocab_tail, [1], 0, normalized=True)]
        )
        expected_compact = prompt_logprobs_from_reduced(expected_compact_rows, [2, 1], 0, False)
        rec8_rsp = seen_records[8].last_rsp
        assert isinstance(rec8_rsp, ResponseWrapper)
        assert isinstance(rec8_rsp.logprobs, LogProbsResult)
        assert rec8_rsp.logprobs.prompt == expected_compact
        return outputs, hook, seen_records

    outputs, hook, _seen = asyncio.run(_run_direct_loop())
    assert len(outputs) == 3
    assert isinstance(outputs[0], PostprocWorker.Output) and outputs[0].client_id == 7
    assert isinstance(outputs[1], PostprocWorker.Output) and outputs[1].client_id == 8
    assert isinstance(outputs[2], ErrorResponse) and outputs[2].client_id == 7
    assert hook.ended == [(7, "error")]

    # Verify GenerationExecutorProxy._send_request sends REG_FP and strips/restores postproc_params.
    meta_sent: list[list[object]] = [[], []]
    req_sent: list[object] = []
    proxy = object.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    proxy._request_sender = None
    proxy.request_queue = SimpleNamespace(put=lambda r: req_sent.append(r.postproc_params))
    proxy._direct_ppw_meta_queues = [SimpleNamespace(put=meta_sent[i].append) for i in range(2)]
    proxy._direct_ppw_meta_lock = threading.Lock()
    proxy._offload_direct_postproc_active = True
    proxy._offload_direct_ppw_file = None

    from tensorrt_llm.executor.request import GenerationRequest

    pp = PostprocParams(post_processor=None, postproc_args=PostprocArgs())
    dp = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[99],
        ctx_request_id=5,
        disagg_request_id=6,
    )
    req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(prompt_logprobs=1),
        postproc_params=pp,
        disaggregated_params=dp,
        streaming=True,
    )
    req.set_id(namespace_client_id(1, 3))
    proxy._send_request(req)
    assert req.postproc_params is pp  # restored in finally
    assert req_sent == [None]  # stripped on wire to Rank 0
    wid = req.id % 2
    assert len(meta_sent[wid]) == 1
    reg = meta_sent[wid][0]
    assert len(reg) == 7
    assert (
        reg[0] == "REG_FP"
        and reg[1] == req.id
        and reg[3] is pp
        and reg[4] == ("GD", [99], 5, 6)
        and reg[6] == [1, 2]
    )

    # Verify PyExecutor direct push over real TCP ZMQ PUSH/PULL bypasses tp_gather.
    hmac_key = os.urandom(32)
    pull_q = ZeroMqQueue(
        address=("tcp://127.0.0.1:*", hmac_key),
        is_server=True,
        socket_type=zmq.PULL,
        name="test_direct_pull",
    )
    try:
        ep_file = tmp_path / ".offnode_ppw_direct.json"
        ep_file.write_text(
            json.dumps({"ppw_direct_addrs": [[pull_q.address[0], hmac_key.hex()]], "num_ppw": 1}),
            encoding="utf-8",
        )
        exe = object.__new__(PyExecutor)
        exe.enable_attention_dp = True
        exe.gather_all_responses = False
        exe.dist = SimpleNamespace(
            world_size=2,
            rank=1,
            mapping=SimpleNamespace(tp_group=[0, 1]),
            tp_gather=lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("tp_gather must be bypassed on direct PPW path")
            ),
        )
        exe._direct_postproc_endpoints_file = str(ep_file)
        exe._direct_postproc_sender = None
        exe._maybe_record_hang_diagnostic_phase = lambda _p: None

        exe._gather_and_publish_responses([(107, _plain_response(7, is_final=True))])
        delivered = pull_q.get(timeout=5.0)
        assert isinstance(delivered, list) and type(delivered[0]) is PackedPostprocDelivery
        unpacked = pickle.loads(delivered[0].raw_rsps)
        assert len(unpacked) == 1 and unpacked[0].client_id == 7
        assert exe._direct_postproc_sender is not None
        exe._direct_postproc_sender.close()
    finally:
        pull_q.close()

    # Verify BaseWorker.submit skips local GenerationResult for attached frontends when direct PPW is active.
    from types import MethodType
    from unittest.mock import MagicMock

    attached_req = GenerationRequest(
        prompt_token_ids=[1, 2], sampling_params=SamplingParams(max_tokens=8)
    )
    attached_req.set_id(namespace_client_id(1, 9))
    launcher_req = GenerationRequest(
        prompt_token_ids=[1, 2], sampling_params=SamplingParams(max_tokens=8)
    )
    launcher_req.set_id(namespace_client_id(0, 10))
    bw = MagicMock(
        rank=0,
        proxy_holds_results=True,
        postproc_queues=None,
        enable_postprocess_parallel=True,
        _direct_postproc_enabled=True,
        _request_meta_table=None,
        _results={},
        _client_id_to_request_id={},
        _results_lock=RLock(),
    )
    bw._get_logprob_params = MethodType(BaseWorker._get_logprob_params, bw)
    bw._handle_background_error = MethodType(lambda self: None, bw)
    bw._enqueue_request = lambda r: r.id + 1

    assert BaseWorker.submit(bw, attached_req) is None
    assert attached_req.id not in bw._results
    assert bw._client_id_to_request_id[attached_req.id] == attached_req.id + 1

    res_launcher = BaseWorker.submit(bw, launcher_req)
    assert res_launcher is not None
    assert bw._results[launcher_req.id] is res_launcher


def test_review_fixes_regressions(tmp_path: Path, monkeypatch):
    """Focused regressions for PR review fixes: metadata publish, HMAC resilience, offload checks, LLM forwarding."""
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.py_executor import _DirectPostprocSender
    from tensorrt_llm.commands.serve import _offload_gen_instance_dir
    from tensorrt_llm.executor.ipc import HmacVerificationError
    from tensorrt_llm.executor.utils import _resolve_offload_ip, _write_private_json
    from tensorrt_llm.executor.worker import _incoming_requests

    # 1. Major #1: _handle_responses publishes execution metadata for fastActive non-emitting requests.
    req = SimpleNamespace(
        py_request_id=1,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        state_value=LlmRequestState.GENERATION_IN_PROGRESS.value,
        return_perf_metrics=False,
        streaming=False,
        is_generation_only_request=False,
        py_gen_first_emitted=False,
        py_decoding_iter=2,
        py_draft_tokens=[11, 12],
        draft_tokens=[],
        decoding_iter=0,
    )
    exe = object.__new__(PyExecutor)
    exe.dist = SimpleNamespace(rank=0)
    exe.active_requests = [req]
    exe.perf_manager = SimpleNamespace(enabled=False, get_timestamp=lambda: 0.0)
    exe.guided_decoder = None
    exe.stream_interval = 1
    exe.first_content_emit_iters = 1
    exe.enable_attention_dp = False
    exe.gather_all_responses = False
    exe._has_pending_preemption = lambda: False
    exe._enqueue_responses = lambda rsps: None
    exe._maybe_record_hang_diagnostic_phase = lambda _p: None
    exe.is_shutdown = False
    exe.force_terminate_ctx_for_partial_reuse = False

    # Call _handle_responses with no responses emitted; native metadata must still be published!
    terminated = exe._handle_responses()
    assert terminated == []
    assert req.decoding_iter == 2
    assert req.draft_tokens == [11, 12]

    # 2. Major #12: _incoming_requests drops HMAC failures in offload mode without terminating Rank 0.
    class _FakeReqQueue:
        def __init__(self) -> None:
            self._items: list[object] = ["__BAD_HMAC__", "good_req", None]

        def get(self) -> object:
            item = self._items.pop(0)
            if item == "__BAD_HMAC__":
                raise HmacVerificationError("forged frame")
            return item

    assert list(_incoming_requests(_FakeReqQueue(), ignore_hmac_errors=True)) == ["good_req"]

    # 3. Major #3/#4 & R-1/R-2/R-19: deterministic _DirectPostprocSender error propagation
    # for both send zmq.Again failures and setup failures (independent of host network state).
    from tensorrt_llm.executor import ipc as _ipc_mod

    ep_file = tmp_path / ".offnode_ppw_direct.json"
    ep_file.write_text(
        json.dumps(
            {"ppw_direct_addrs": [["tcp://127.0.0.1:19999", os.urandom(32).hex()]], "num_ppw": 1}
        ),
        encoding="utf-8",
    )
    linger_seen: list[int] = []

    class _FakeAgainQueue:
        def __init__(self, *_a, **_kw) -> None:
            self.socket = SimpleNamespace(
                setsockopt=lambda opt, val: linger_seen.append(val) if opt == zmq.LINGER else None
            )

        def setup_lazily(self) -> None:
            pass

        def put(self, _item) -> None:
            raise zmq.Again()

        def close(self) -> None:
            pass

    err_evt = threading.Event()
    errs_seen: list[Exception] = []

    def _on_err(exc: Exception) -> None:
        errs_seen.append(exc)
        err_evt.set()

    with monkeypatch.context() as mp:
        mp.setattr(_ipc_mod, "IpcQueue", _FakeAgainQueue)
        sender = _DirectPostprocSender(
            endpoints_file=str(ep_file),
            rank=0,
            world_size=2,
            send_timeout_ms=50,
            sndhwm=1,
            on_error=_on_err,
        )
        try:
            sender.send_responses([(1, _plain_response(1, is_final=False))])
            assert err_evt.wait(timeout=5.0), "DirectPostprocSender must invoke on_error on Again"
            assert linger_seen == [_ipc_mod.CLOSE_LINGER_MS]
            assert "PostprocWorker 0" in str(errs_seen[0])
            with pytest.raises(RuntimeError, match="PostprocWorker 0"):
                sender.send_responses([(2, _plain_response(2, is_final=False))])
        finally:
            sender.close()

    # Setup failure in sender thread must also be recorded and raised on next send_responses (R-1).
    class _FailSetupQueue(_FakeAgainQueue):
        def setup_lazily(self) -> None:
            raise OSError("bind/connect failed")

    setup_err_evt = threading.Event()
    setup_errs: list[Exception] = []

    def _on_setup_err(exc: Exception) -> None:
        setup_errs.append(exc)
        setup_err_evt.set()

    with monkeypatch.context() as mp:
        mp.setattr(_ipc_mod, "IpcQueue", _FailSetupQueue)
        sender2 = _DirectPostprocSender(
            endpoints_file=str(ep_file),
            rank=0,
            world_size=2,
            on_error=_on_setup_err,
        )
        try:
            assert setup_err_evt.wait(timeout=5.0)
            assert "setup failed" in str(setup_errs[0])
            with pytest.raises(RuntimeError, match="setup failed"):
                sender2.send_responses([(3, _plain_response(3, is_final=False))])
        finally:
            sender2.close()

    # 3b. R-4/R-10: relay child _send_with_optional_hmac raises on stalled lane (propagating
    # failure back to Rank 0) and keeps draining on graceful_drain=True.
    from tensorrt_llm.executor import shm_postproc_relay_child as _child_mod

    class _AlwaysAgainSock:
        def send(self, _payload, flags: int = 0) -> None:
            raise zmq.Again()

    with monkeypatch.context() as mp:
        mp.setattr(_child_mod, "_PEER_SEND_DEADLINE_S", 0.05)
        with pytest.raises(RuntimeError, match="lane 0 stalled"):
            _child_mod._send_with_optional_hmac(
                _AlwaysAgainSock(),  # type: ignore[arg-type]
                b"payload",
                None,
                wid=0,
                alive_fd=None,
                graceful_drain=False,
            )

    class _RetryOnceSock:
        def __init__(self) -> None:
            self.calls = 0

        def send(self, _payload, flags: int = 0) -> None:
            self.calls += 1
            if self.calls == 1:
                raise zmq.Again()

    retry_sock = _RetryOnceSock()
    with monkeypatch.context() as mp:
        mp.setattr(_child_mod, "_parent_pipe_closed", lambda _fd: True)
        assert (
            _child_mod._send_with_optional_hmac(
                retry_sock,  # type: ignore[arg-type]
                b"quit",
                None,
                wid=0,
                alive_fd=1,
                graceful_drain=True,
            )
            is True
        )
        assert retry_sock.calls == 2

    # 4. Major #18 & #24: _write_private_json creates 0600 files; _resolve_offload_ip handles loopback.
    sec_file = tmp_path / "secret.json"
    _write_private_json(str(sec_file), {"hmac": "abc"})
    assert (os.stat(sec_file).st_mode & 0o777) == 0o600
    assert _offload_gen_instance_dir(str(tmp_path / "cfg.yaml"), 1).endswith(".offnode_gen_1")

    import socket as _socket

    monkeypatch.setattr(
        _socket, "getaddrinfo", lambda *_a, **_kw: [(2, 1, 6, "", ("127.0.1.1", 0))]
    )

    class _FailSock:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def connect(self, _addr):
            raise OSError("no route")

    monkeypatch.setattr(_socket, "socket", lambda *_a, **_kw: _FailSock())
    assert _resolve_offload_ip(allow_loopback=True) == "127.0.0.1"
    with pytest.raises(RuntimeError, match="non-loopback"):
        _resolve_offload_ip(allow_loopback=False)

    # 5. Major #6/#13: PyExecutor.uses_direct_postproc is False when attention DP is off.
    exe_no_adp = object.__new__(PyExecutor)
    exe_no_adp.enable_attention_dp = False
    exe_no_adp.gather_all_responses = False
    exe_no_adp.dist = SimpleNamespace(world_size=2)
    exe_no_adp._direct_postproc_endpoints_file = str(ep_file)
    assert exe_no_adp.uses_direct_postproc is False

    # 6. Major #11: GenerationExecutorProxy rejects offload when num_postprocess_workers == 0.
    from tensorrt_llm.executor.utils import PostprocWorkerConfig

    fake_args = SimpleNamespace(
        num_serve_frontends=2,
        enable_resource_governor=False,
        gen_prompt_tail_tokens=0,
        garbage_collection_gen0_threshold=None,
    )
    with pytest.raises(ValueError, match="num_postprocess_workers > 0"):
        GenerationExecutorProxy(
            worker_kwargs={"llm_args": fake_args},
            model_world_size=1,
            mpi_session=MagicMock(n_workers=1),
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=0),
            offload_frontend_dir=str(tmp_path),
        )

    # 7. Minor #23 & R-18: production _TorchLLM._build_model forwards _offload_frontend_dir
    # (explicit and omitted -> None) to _executor_cls.create.
    from tensorrt_llm.llmapi import llm as _llm_mod
    from tensorrt_llm.llmapi.llm import BaseLLM, _TorchLLM

    captured_dirs: list[object] = []

    class _MockExecCls:
        @staticmethod
        def create(**kwargs):
            captured_dirs.append(kwargs.get("offload_frontend_dir"))
            return MagicMock()

    with monkeypatch.context() as mp:
        mp.setattr(BaseLLM, "_build_model", lambda _self: None)
        mp.setattr(_llm_mod, "external_mpi_comm_available", lambda _ws: False)
        mp.setattr(_llm_mod, "check_quantization_compute_capability", lambda _a: None)
        mp.setattr(_llm_mod, "check_architecture_registered", lambda _a, _c: None)
        mp.setattr(
            _llm_mod,
            "create_input_processor",
            lambda *_a, **_kw: SimpleNamespace(tokenizer=None),
        )
        for explicit in (str(tmp_path), None):
            llm_stub = object.__new__(_TorchLLM)
            llm_stub._executor_cls = _MockExecCls
            llm_stub.mpi_session = None
            llm_stub._hf_model_dir = tmp_path
            llm_stub._hf_model_config = None
            llm_stub._tokenizer = None
            llm_stub._is_attached_frontend = False
            llm_stub._try_load_tokenizer = lambda: None
            llm_stub._try_load_hf_model_config = lambda: None
            llm_stub._capture_usage_startup = lambda **_kw: None
            llm_stub._reject_token_encoder_config_without_buckets = lambda: None
            llm_stub._try_load_generation_config = lambda: None
            llm_stub._try_load_generation_config_explicit_values = lambda: set()
            if explicit is not None:
                llm_stub._offload_frontend_dir = explicit
            llm_stub.args = SimpleNamespace(
                gather_generation_logits=False,
                parallel_config=SimpleNamespace(world_size=1),
                num_postprocess_workers=0,
                postprocess_tokenizer_dir=None,
                post_processor_hook=None,
                encode_only=False,
                mm_encoder_only=False,
                trust_remote_code=False,
                enable_tokenization_cache=False,
                prompt_token_cache_config=None,
                multimodal_config=SimpleNamespace(
                    video_pruning_rate=None, vision_gpu_normalize=False
                ),
            )
            llm_stub._validate_args_for_torch_backend(
                {"_offload_frontend_dir": explicit} if explicit is not None else {}
            )
            llm_stub._build_model()
    assert captured_dirs == [str(tmp_path), None]

    # 8. R-27/28/29: GenerationExecutor.create routes to GenerationExecutorProxy whenever
    # offload_frontend_dir is set, even with TLLM_WORKER_USE_SINGLE_PROCESS=1 or return_logits=True.
    import platform as _platform

    from tensorrt_llm.executor import executor as _exec_mod
    from tensorrt_llm.executor import worker as _worker_mod
    from tensorrt_llm.executor.executor import GenerationExecutor
    from tensorrt_llm.llmapi.engine_client import proxy as _proxy_mod

    calls: list[tuple[str, object]] = []

    class _StubWorker:
        def __init__(self, *args, **kwargs):
            calls.append(("worker", kwargs.get("offload_frontend_dir")))

    class _StubProxy:
        def __init__(self, *args, **kwargs):
            calls.append(("proxy", kwargs.get("offload_frontend_dir")))

    with monkeypatch.context() as mp:
        mp.setattr(_worker_mod, "GenerationExecutorWorker", _StubWorker)
        mp.setattr(_proxy_mod, "GenerationExecutorProxy", _StubProxy)
        mp.setattr(_exec_mod, "need_spawn_mpi_workers", lambda _ws: False)
        mp.setattr(_exec_mod, "external_mpi_comm_available", lambda _ws: False)
        mp.setattr(_exec_mod, "mpi_world_size", lambda: 1)
        mp.setattr(_platform, "system", lambda: "Linux")

        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        GenerationExecutor.create(model_world_size=1, offload_frontend_dir=None)
        GenerationExecutor.create(model_world_size=1, offload_frontend_dir=str(tmp_path))

        mp.delenv("TLLM_WORKER_USE_SINGLE_PROCESS", raising=False)
        GenerationExecutor.create(
            model_world_size=1, return_logits=True, offload_frontend_dir=str(tmp_path)
        )

    assert calls == [
        ("worker", None),
        ("proxy", str(tmp_path)),
        ("proxy", str(tmp_path)),
    ]
