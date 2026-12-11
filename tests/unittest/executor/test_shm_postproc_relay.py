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
"""CPU-only unit tests for the opt-in Rank-0 POSIX SHM ring postprocess relay."""

from __future__ import annotations

import gc
import os
import pickle
import queue
import secrets
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq

from tensorrt_llm.executor.base_worker import AwaitResponseHelper
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.executor.shm_postproc_relay import (
    RelayLaneFaultError,
    RelayOversizeFrameError,
    ShmPostprocRelay,
    ShmProxyQueue,
    get_shm_postproc_relay_capacity_mb,
    is_shm_postproc_relay_enabled,
    load_shm_ring,
)
from tensorrt_llm.executor.utils import (
    ErrorResponse,
    PostprocWorkerConfig,
    WorkerCommIpcAddrs,
    namespace_client_id,
)

pytestmark = pytest.mark.cpu_only


def _open_rx(addr, name: str) -> ZeroMqQueue:
    q = ZeroMqQueue(addr, is_server=False, name=name)
    q.setup_lazily()
    return q


def _recv(q: ZeroMqQueue, stop) -> list[object]:
    out: list[object] = []
    while not stop(out):
        msg = q.get(timeout=5.0)
        out.extend(msg if isinstance(msg, list) else [msg])
    return out


class _FakeFinalRsp:
    def __init__(self, cid: int, rid: int, payload: bytes = b"", *, is_final: bool = True) -> None:
        self.client_id = cid
        self.request_id = rid
        self.result = SimpleNamespace(is_final=is_final, payload=payload)

    def has_error(self) -> bool:
        return False


def _make_res() -> SimpleNamespace:
    return SimpleNamespace(
        _params_transmitted=True,
        _streaming=False,
        _logprob_params=None,
        sampling_params=SimpleNamespace(return_perf_metrics=False),
        clear_logprob_params=lambda: None,
    )


def _make_worker(
    pp_queues,
    res: dict[int, object],
    id_map: dict[int, int],
    *,
    aborted: list[int] | None = None,
    err_q: object = None,
    n_workers: int = 2,
) -> SimpleNamespace:
    return SimpleNamespace(
        enable_postprocess_parallel=True,
        postproc_config=SimpleNamespace(num_postprocess_workers=n_workers),
        postproc_queues=pp_queues,
        frontend_result_queues=None,
        result_queue=None,
        _refused_client_ids=set(),
        _results=res,
        _client_id_to_request_id=id_map,
        _error_queue=err_q,
        _has_background_error=lambda: False,
        abort_request=(aborted.append if aborted is not None else lambda _: None),
        _pop_result=lambda c: (res.pop(c, None), id_map.pop(c, None)),
    )


def _final_rsp(cid: int, rid: int, payload: bytes = b"", *, is_final: bool = True) -> _FakeFinalRsp:
    return _FakeFinalRsp(cid, rid, payload, is_final=is_final)


def _wait_until(pred, timeout_s: float = 5.0) -> bool:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        if pred():
            return True
        time.sleep(0.005)
    return bool(pred())


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM ring is Linux-only")
def test_shm_ring_wrap_timeout_eexist_and_gc_unlink() -> None:
    """Verify wrap-around, EEXIST safety, oversized check, timeout, max_bytes, GC unlink."""
    ext = load_shm_ring()
    assert ext is not None, "bindings.internal.shm_ring must be compiled into bindings"
    cap, pid = 1024 * 1024, os.getpid()
    for bad in (("no_slash", cap), ("/a/b", cap), (f"/s_{pid}", 64 * 1024)):
        with pytest.raises(ValueError):
            ext.ShmRing(*bad)

    shm = f"/trtllm_wrap_{pid}_{secrets.token_hex(4)}"
    w = ext.ShmRing(shm, cap)
    shm_p = Path("/dev/shm") / shm.lstrip("/")
    with pytest.raises(RuntimeError):
        ext.ShmRing(shm, cap)
    assert shm_p.exists()
    r = ext.ShmRing(shm, 0)
    r.unlink_shm()
    assert not shm_p.exists()
    # Native ring accepts exact cap - 56 bytes and rejects cap - 55 bytes.
    assert w.push_frame(0, 1, b"x" * (cap - 56), 1, 100)
    assert len(r.pop_batch(1, 50)) == 1
    with pytest.raises(ValueError):
        w.push_frame(0, 1, b"x" * (cap - 55), 2, 100)

    payloads = [bytes([(i * 37 + j) & 0xFF for j in range(600 * 1024)]) for i in range(5)]
    rx: list[tuple[int, int, int, bytes]] = []
    stop, done = threading.Event(), threading.Event()

    def _drain() -> None:
        try:
            while len(rx) < len(payloads) and not stop.is_set():
                rx.extend(r.pop_batch(8, 50, 2 * 1024 * 1024))
        finally:
            done.set()

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    try:
        for wid, blob in enumerate(payloads):
            assert w.push_frame(wid, 1, blob, wid + 1, 2000)
        assert done.wait(timeout=5.0)
        assert [(x[0], x[2], x[3]) for x in rx] == [(i, i + 1, b) for i, b in enumerate(payloads)]
    finally:
        stop.set()
        t.join(timeout=2.0)
        r.close(False)
        assert not t.is_alive() and w.is_reader_closed() and not w.push_frame(0, 1, b"x", 0, 200)
        w.close(True)

    exp, gc_n = f"/trtllm_e_{pid}_{secrets.token_hex(4)}", f"/trtllm_g_{pid}_{secrets.token_hex(4)}"
    ew, er = ext.ShmRing(exp, cap), ext.ShmRing(exp, 0)
    ew.unlink_shm()
    try:
        for i in range(3):
            assert ew.push_frame(0, 1, b"a" * (250 * 1024), i + 1, 200)
        assert len(er.pop_batch(8, 50, 300 * 1024)) == 2 and len(er.pop_batch(8, 50)) == 1
        assert ew.push_frame(0, 1, b"a" * (700 * 1024), 4, 200)
        for timeout_ms, lo_s, hi_s in ((0, 0.0, 0.5), (60, 0.04, 2.0)):
            t0 = time.monotonic()
            assert not ew.push_frame(0, 1, b"b" * (600 * 1024), 5, timeout_ms)
            assert lo_s <= time.monotonic() - t0 < hi_s
        # Synchronize with push_frame actively inside waitSpace before closing writer.
        out_p: list[object] = []
        th = threading.Thread(
            target=lambda: out_p.append(ew.push_frame(0, 1, b"b" * (600 * 1024), 6, 5000))
        )
        th.start()
        assert _wait_until(ew.is_writer_waiting, timeout_s=2.0)
        ew.close(True)
        th.join(timeout=2.0)
        assert not th.is_alive() and out_p == [False]
    finally:
        er.close(False)
        ew.close(True)

    orphan = ext.ShmRing(gc_n, cap)
    gc_p = Path("/dev/shm") / gc_n.lstrip("/")
    assert gc_p.exists()
    del orphan
    gc.collect()
    assert not gc_p.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_e2e_sigkill_and_fault_isolation() -> None:
    """Verify E2E, refcounted close, fault isolation, terminal retention, multi-frontend, SIGKILL."""
    r1 = ShmPostprocRelay(2, 1, socket_sndhwm=1, lane_stall_timeout_s=3.0)
    c0, c1 = _open_rx(r1.proxy_queues[0].address, "s0"), _open_rx(r1.proxy_queues[1].address, "s1")
    try:
        assert not (Path("/dev/shm") / r1.shm_name.lstrip("/")).exists() and r1.child_pid
        burst = [f"slow_{i}_" + ("x" * 16384) for i in range(40)]
        for i, item in enumerate(burst):
            r1.proxy_queues[0].put([item])
            if i < 10:
                r1.proxy_queues[1].put([f"fast_{i}"])
        # Multi-item bucket larger than the 1 MiB ring must split cleanly without faulting the lane.
        big_bucket = [b"m" * (600 * 1024), b"n" * (600 * 1024)]
        r1.proxy_queues[1].put(big_bucket)
        # Singleton frames use the native ring limit: exact cap - 56 fits, cap - 55 rejects.
        cap1 = 1024 * 1024
        overhead = len(pickle.dumps([b"k" * (cap1 - 1024)], protocol=pickle.HIGHEST_PROTOCOL)) - (
            cap1 - 1024
        )
        max_blob = b"k" * (cap1 - 56 - overhead)
        assert len(pickle.dumps([max_blob], protocol=pickle.HIGHEST_PROTOCOL)) == cap1 - 56
        r1.proxy_queues[1].put([max_blob])
        with pytest.raises(RelayOversizeFrameError):
            r1.proxy_queues[1].put([max_blob + b"x"])
        assert not r1.faulted_lanes
        r1.proxy_queues[0].put(None)
        r1.proxy_queues[0].close()
        r1.proxy_queues[1].put(None)
        got1 = _recv(c1, lambda xs: None in xs)
        assert got1 == [f"fast_{i}" for i in range(10)] + big_bucket + [max_blob, None]
        assert _recv(c0, lambda xs: None in xs) == burst + [None] and not r1.faulted_lanes
    finally:
        for obj in (c0, c1, r1):
            obj.close()

    pulls = [ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name=f"fp_{i}") for i in range(2)]
    for p in pulls:
        p.setup_lazily()
    addrs = [p.address for p in pulls]
    r2 = ShmPostprocRelay(2, 4, proxy_result_addrs=addrs, socket_sndhwm=2, lane_stall_timeout_s=3.0)
    ipc_dir = Path(r2.addresses[0][0].removeprefix("ipc://")).parent
    rx1 = _open_rx(r2.proxy_queues[1].address, "healthy_1")
    err_q: queue.Queue[Exception] = queue.Queue()
    try:
        cid_f1, z32 = namespace_client_id(1, 8), b"z" * 32768
        aborted: list[int] = []
        res: dict[int, object] = {
            2: object(),
            1: object(),
            cid_f1: SimpleNamespace(_params_transmitted=True, _streaming=False),
        }
        id_map = {2: 102, 1: 101, cid_f1: 108}
        w = _make_worker(r2.proxy_queues, res, id_map, aborted=aborted, err_q=err_q)
        # Seed terminal + non-terminal requests on lane 0 while fault injection is disarmed.
        r2.proxy_queues[0].put([SimpleNamespace(rsp=_final_rsp(6, 106), d=z32)])
        for i in range(10):
            c = 2 if i % 2 == 0 else 4
            r2.proxy_queues[0].put(
                [SimpleNamespace(rsp=SimpleNamespace(client_id=c, request_id=100 + c), d=z32)]
            )
            r2.proxy_queues[1].put([f"ok_{i}"])
        # Trigger lane 0 fault explicitly (avoiding producer-vs-stall races under CI load).
        r2.mark_lane_faulted(0)
        assert _wait_until(lambda: 0 in r2.faulted_lanes) and 1 not in r2.faulted_lanes
        assert r2._res.proc.poll() is None
        AwaitResponseHelper(w).handle_for_ipc_batched([ErrorResponse(cid_f1, "x", 108)])
        e0, e1 = pulls[0].get(timeout=5.0), pulls[1].get(timeout=5.0)
        assert sorted((e.client_id, e.request_id) for e in e0) == [(2, 102), (4, 104), (6, 106)]
        assert [(e.client_id, e.request_id) for e in e1] == [(cid_f1, 108)]
        assert all(type(e) is ErrorResponse for e in (*e0, *e1)) and aborted == [2] and 1 in res
        assert err_q.empty()
        with pytest.raises(RelayLaneFaultError, match="lane 0"):
            r2.send_generic(0, "more")
        r2.proxy_queues[1].put(["after_fault"])
        assert _recv(rx1, lambda xs: len(xs) >= 11) == [f"ok_{i}" for i in range(10)] + [
            "after_fault"
        ]
        # Verify an unread final pushed >hwm sends ago remains reportable on worker death.
        r2.proxy_queues[1].put([SimpleNamespace(rsp=_final_rsp(11, 111))])
        for i in range(6):
            r2.proxy_queues[1].put([f"post_final_{i}"])
        assert _recv(rx1, lambda xs: len(xs) >= 7)
        # Faulting the remaining lane escalates an all-lanes RuntimeError to _error_queue.
        r2.mark_lane_faulted(1)
        AwaitResponseHelper(w).handle_for_ipc_batched([])
        e_all = pulls[0].get(timeout=5.0)
        assert (11, 111) in [(e.client_id, e.request_id) for e in e_all]
        assert isinstance(err_q.get(timeout=2.0), RuntimeError)

        # SIGKILL with a pending request must be detected on an empty poll (no new batch needed).
        r3 = ShmPostprocRelay(2, 4, proxy_result_addrs=addrs, lane_stall_timeout_s=3.0)
        ipc_dir3 = Path(r3.addresses[0][0].removeprefix("ipc://")).parent
        err_q3: queue.Queue[Exception] = queue.Queue()
        try:
            r3.proxy_queues[1].put([SimpleNamespace(rsp=_final_rsp(13, 113))])
            res3: dict[int, object] = {}
            w3 = _make_worker(r3.proxy_queues, res3, {}, err_q=err_q3)
            assert r3.child_pid is not None
            os.kill(r3.child_pid, signal.SIGKILL)
            r3._res.proc.wait(timeout=5.0)
            AwaitResponseHelper(w3).handle_for_ipc_batched([])
            dead_errs = pulls[0].get(timeout=5.0)
            assert [(e.client_id, e.request_id) for e in dead_errs] == [(13, 113)]
            assert isinstance(err_q3.get(timeout=2.0), RuntimeError)
        finally:
            r3.close()
            shutil.rmtree(ipc_dir3, ignore_errors=True)
            assert not (Path("/dev/shm") / r3.shm_name.lstrip("/")).exists()
    finally:
        for obj in (rx1, r2, *pulls):
            obj.close()
        shutil.rmtree(ipc_dir, ignore_errors=True)
        assert not (Path("/dev/shm") / r2.shm_name.lstrip("/")).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_edge_errors_and_producer_close_serialization() -> None:
    """Cover final-only fault catch, relay-wide send failure, frontend retry, and close lock."""
    # 1. Final-only RelayLaneFaultError(wid, ()) catch preserves (client_id, request_id) + lane 1.
    pulls = [ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name=f"fe_{i}") for i in range(2)]
    for p in pulls:
        p.setup_lazily()
    addrs = [p.address for p in pulls]
    r = ShmPostprocRelay(2, 1, proxy_result_addrs=addrs, lane_stall_timeout_s=3.0)
    ipc_dir = Path(r.addresses[0][0].removeprefix("ipc://")).parent
    try:
        sent_lane1: list[object] = []

        class _FaultQ(ShmProxyQueue):
            def put(self, obj):
                raise RelayLaneFaultError(0, ())

        class _OkQ(ShmProxyQueue):
            def put(self, obj):
                sent_lane1.append(obj)

        cid0 = 2
        cid1 = namespace_client_id(1, 3)
        res = {cid0: _make_res(), cid1: _make_res()}
        id_map = {cid0: 202, cid1: 203}
        w = _make_worker(
            [_FaultQ(0, r.addresses[0], r), _OkQ(1, r.addresses[1], r)],
            res,
            id_map,
            err_q=queue.Queue(),
        )
        AwaitResponseHelper(w).handle_for_ipc_batched(
            [_final_rsp(cid0, 202), _final_rsp(cid1, 203)]
        )
        e0 = pulls[0].get(timeout=5.0)
        assert [(e.client_id, e.request_id) for e in e0] == [(cid0, 202)]
        assert len(sent_lane1) == 1

        # 2. Mixed batch [A, oversized streaming chunk 2 B, C, D] delivers A, B's in-order
        # ErrorResponse (ending PostprocProcessor record + hook), C, and D without faulting lane 0.
        from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocProcessor

        rx0 = _open_rx(r.proxy_queues[0].address, "edge_lane0")
        try:
            ended_hooks: list[tuple[int, str]] = []
            proc = PostprocProcessor(tokenizer_dir=None, record_creator=lambda inp, _: None)
            proc._post_processor_hook = SimpleNamespace(
                on_request_end=lambda req_id, reason: ended_hooks.append((req_id, reason))
            )
            cid_a, cid_big, cid_c, cid_d, cid_ok = 2, 4, 6, 8, 5
            proc._records[cid_big] = SimpleNamespace(id=204)
            aborted_big: list[int] = []
            res_big = {
                cid_a: _make_res(),
                cid_big: _make_res(),
                cid_c: _make_res(),
                cid_d: _make_res(),
                cid_ok: _make_res(),
            }
            id_big = {cid_a: 202, cid_big: 204, cid_c: 206, cid_d: 208, cid_ok: 205}
            w_big = _make_worker(
                [r.proxy_queues[0], _OkQ(1, r.addresses[1], r)],
                res_big,
                id_big,
                aborted=aborted_big,
                err_q=queue.Queue(),
            )
            # Prior streaming chunk 1 on lane 0 followed by mixed batch with oversized chunk 2.
            AwaitResponseHelper(w_big).handle_for_ipc_batched(
                [_final_rsp(cid_big, 204, b"chunk1", is_final=False)]
            )
            AwaitResponseHelper(w_big).handle_for_ipc_batched(
                [
                    _final_rsp(cid_a, 202),
                    _final_rsp(cid_big, 204, b"x" * (1100 * 1024), is_final=False),
                    _final_rsp(cid_c, 206),
                    _final_rsp(cid_d, 208),
                    _final_rsp(cid_ok, 205),
                ]
            )
            got_lane0 = _recv(rx0, lambda xs: len(xs) >= 5)
            assert [x.rsp.client_id for x in got_lane0] == [cid_big, cid_a, cid_big, cid_c, cid_d]
            err_inp = got_lane0[2]
            assert isinstance(err_inp.rsp, ErrorResponse) and err_inp.rsp.request_id == 204
            out_err = proc.process(err_inp, cid_big)
            assert isinstance(out_err, ErrorResponse) and out_err.client_id == cid_big
            assert cid_big not in proc._records and ended_hooks == [(204, "error")]
            assert cid_big in aborted_big and cid_big not in res_big
            assert 0 not in r.faulted_lanes and len(sent_lane1) == 2
        finally:
            rx0.close()

        # 3. Two-frontend error delivery where second put() fails once, retries without resending #0.
        sent0, sent1, fail_once = [], [], [True]

        class _FlakyQ:
            def __init__(self, sink, fail: bool) -> None:
                self._sink, self._fail = sink, fail

            def put(self, items) -> None:
                if self._fail and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("transient frontend put failure")
                self._sink.append(items)

            def close(self) -> None:
                pass

        r._res.error_queues[:] = [_FlakyQ(sent0, False), _FlakyQ(sent1, True)]
        c_a, c_b = 10, namespace_client_id(1, 12)
        res_f = {c_a: object(), c_b: object()}
        w_f = _make_worker(r.proxy_queues, res_f, {c_a: 310, c_b: 312}, err_q=queue.Queue())
        r.mark_lane_faulted(0)
        AwaitResponseHelper(w_f).handle_for_ipc_batched([])
        assert len(sent0) == 1 and len(sent1) == 0 and c_a not in res_f and c_b in res_f
        AwaitResponseHelper(w_f).handle_for_ipc_batched([])
        assert len(sent0) == 1 and len(sent1) == 1 and c_b not in res_f
        assert [(e.client_id, e.request_id) for e in sent1[0]] == [(c_b, 312)]

        # 4. Relay-wide send failure finishes bounded frontend retry before escalating fatal error,
        # preserves succeeded puts, and deduplicates pending entries across repeated dead passes.
        assert r.child_pid is not None
        os.kill(r.child_pid, signal.SIGKILL)
        r._res.proc.wait(timeout=5.0)
        d0_sink, d1_sink, fail_dead_once = [], [], [True]

        ca, cb = 14, namespace_client_id(1, 15)
        res_d = {ca: _make_res(), cb: _make_res()}
        err_qd: queue.Queue[Exception] = queue.Queue()

        class _DeadFlakyQ:
            def __init__(self, sink, fail: bool) -> None:
                self._sink, self._fail = sink, fail

            def put(self, items) -> None:
                assert err_qd.empty()
                if self._fail and fail_dead_once[0]:
                    fail_dead_once[0] = False
                    raise RuntimeError("transient dead-relay frontend put failure")
                self._sink.append(items)

            def close(self) -> None:
                pass

        r._res.error_queues[:] = [_DeadFlakyQ(d0_sink, False), _DeadFlakyQ(d1_sink, True)]
        w_d = _make_worker(r.proxy_queues, res_d, {ca: 414, cb: 415}, err_q=err_qd)
        AwaitResponseHelper(w_d).handle_for_ipc_batched([_final_rsp(ca, 414), _final_rsp(cb, 415)])
        assert len(d0_sink) == 1 and len(d1_sink) == 1 and not r._pending_err_buckets
        assert [(e.client_id, e.request_id) for e in d0_sink[0]] == [(ca, 414)]
        assert [(e.client_id, e.request_id) for e in d1_sink[0]] == [(cb, 415)]
        assert isinstance(err_qd.get(timeout=2.0), RuntimeError)

        # Repeated dead passes with persistent frontend put failure do not duplicate pending buckets.
        class _AlwaysFailQ:
            def put(self, _items) -> None:
                raise RuntimeError("persistent frontend failure")

            def close(self) -> None:
                pass

        r._res.error_queues[:] = [_AlwaysFailQ(), _AlwaysFailQ()]
        cc = 16
        res_dup = {cc: _make_res()}
        err_qdup: queue.Queue[Exception] = queue.Queue()
        w_dup = _make_worker(r.proxy_queues, res_dup, {cc: 416}, err_q=err_qdup)
        AwaitResponseHelper(w_dup).handle_for_ipc_batched([_final_rsp(cc, 416, is_final=False)])
        AwaitResponseHelper(w_dup).handle_for_ipc_batched([_final_rsp(cc, 416, is_final=False)])
        assert not r._pending_err_buckets and cc not in res_dup
        assert isinstance(err_qdup.get(timeout=2.0), RuntimeError) and err_qdup.empty()
    finally:
        r.close()
        for p in pulls:
            p.close()
        shutil.rmtree(ipc_dir, ignore_errors=True)

    # 5. Natural stall detection on an unconnected lane faults only lane 0 with a single write.
    rs = ShmPostprocRelay(2, 1, socket_sndhwm=1, lane_stall_timeout_s=0.15)
    try:
        rs.proxy_queues[0].put([b"s" * 1024])
        assert _wait_until(lambda: 0 in rs.faulted_lanes, timeout_s=5.0)
        assert 1 not in rs.faulted_lanes and rs._res.proc.poll() is None
    finally:
        rs.close()

    # 6. Concurrent send_generic() blocked in push_frame and close() serialize without dual-push.
    r4 = ShmPostprocRelay(1, 1, lane_stall_timeout_s=3.0)
    entered, release, calls = threading.Event(), threading.Event(), []
    orig_writer = r4._res.writer
    try:

        def _blocking_push(wid, kind, data, seq=0, timeout_ms=5000):
            calls.append(kind)
            if kind == 1:
                entered.set()
                release.wait(timeout=2.0)
                return False
            return orig_writer.push_frame(wid, kind, data, seq, timeout_ms)

        r4._res.writer = SimpleNamespace(
            push_frame=_blocking_push,
            faulted_mask=lambda: 0,
            lane_ack_seq=lambda _: 0,
            close=lambda unlink_shm=False: (release.set(), orig_writer.close(unlink_shm)),
        )
        errs: list[Exception] = []
        th = threading.Thread(
            target=lambda: errs.append(pytest.raises(RuntimeError, r4.send_generic, 0, "x").value)
        )
        th.start()
        assert entered.wait(timeout=2.0)
        r4.close()
        th.join(timeout=2.0)
        assert not th.is_alive() and len(errs) == 1 and calls == [1]
    finally:
        release.set()
        r4.close()
        orig_writer.close(True)


def test_opt_in_default_off_fallback_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relay is default-OFF, falls back on init error, and retires remaining tasks on partial quit."""
    from tensorrt_llm.executor import worker as wm

    for k in ("TRTLLM_SHM_POSTPROC_RELAY", "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"):
        monkeypatch.delenv(k, raising=False)
    assert not is_shm_postproc_relay_enabled() and get_shm_postproc_relay_capacity_mb() == 64
    monkeypatch.setenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", "128")
    assert get_shm_postproc_relay_capacity_mb() == 128
    monkeypatch.setenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", "0")
    with pytest.raises(ValueError):
        get_shm_postproc_relay_capacity_mb()
    monkeypatch.delenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", raising=False)

    addr = ("ipc:///tmp/fake", b"k" * 32)
    comm = SimpleNamespace(barrier=lambda: None, allgather=lambda x: [x])
    ipc = SimpleNamespace(address=addr, notify_with_retry=lambda _: True, get=lambda: None)
    cases = ((False, False, 0, 2, []), (True, True, 1, 2, []), (True, False, 1, 0, [0, 1]))
    for on, fail_init, exp_r, exp_f, exp_q in cases:
        pool_m, relay_m, fused_m, term = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        pool_m.return_value._processes = {i: SimpleNamespace(terminate=term) for i in range(2)}
        quits: list[int] = []
        r_inst = SimpleNamespace(
            shm_name="/fake",
            proxy_queues=[SimpleNamespace(address=addr)] * 2,
            send_quit=lambda w, q=quits: (q.append(w), w == 0)[1],
            close=MagicMock(),
            mark_lane_faulted=MagicMock(),
        )
        if fail_init:
            relay_m.side_effect = RuntimeError("no shm")
        else:
            relay_m.return_value = r_inst
        fused_m.return_value = SimpleNamespace(address=addr, put=MagicMock())
        with monkeypatch.context() as mp:
            if on:
                mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", "1")
            else:
                mp.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
            mp.setattr(wm, "mpi_rank", lambda: 0)
            mp.setattr(wm, "mpi_comm", lambda: comm)
            mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
            mp.setattr(wm, "FusedIpcQueue", fused_m)
            mp.setattr(wm, "ShmPostprocRelay", relay_m)
            mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
            mp.setattr(wm, "ProcessPoolExecutor", pool_m)
            mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
            wm.worker_main(
                worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                log_level="info",
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                worker_cls=lambda **_: (_ for _ in ()).throw(RuntimeError("init fail")),
            )
        assert relay_m.call_count == exp_r and fused_m.call_count == exp_f and quits == exp_q
        assert r_inst.close.call_count == (0 if fail_init else exp_r) and term.call_count == 2
        pool_m.return_value.shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    # Normal shutdown cases:
    # (a) partial quit failure waits for pending healthy future f1 BEFORE terminating the pool;
    # (b) all send_quit() return True, yet f1 stays pending at deadline -> pool is terminated.
    class _DummyWorker:
        def __init__(self, **_) -> None:
            self.await_response_thread = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def block_subordinates(self) -> None:
            pass

        def set_postproc_queues(self, _) -> None:
            pass

        def start(self) -> None:
            pass

    for all_quits_ok in (False, True):
        pool_m, relay_m, term = MagicMock(), MagicMock(), MagicMock()
        f0, f1 = Future(), Future()
        if all_quits_ok:
            f0.set_result(None)
        pool_m.return_value.submit.side_effect = [f0, f1]
        pool_m.return_value._processes = {0: SimpleNamespace(terminate=term)}
        quits2: list[int] = []
        waited: list[list[Future[object]]] = []
        r_inst2 = SimpleNamespace(
            shm_name="/fake2",
            proxy_queues=[SimpleNamespace(address=addr)] * 2,
            send_quit=lambda w, q=quits2, ok=all_quits_ok: (q.append(w), ok or w == 1)[1],
            close=MagicMock(),
            mark_lane_faulted=MagicMock(),
        )
        relay_m.return_value = r_inst2

        def _fake_wait(
            futs,
            timeout=None,
            _t=term,
            _f0=f0,
            _f1=f1,
            _all_ok=all_quits_ok,
            _rec=waited,
        ):
            lst = list(futs)
            _rec.append(lst)
            assert _t.call_count == 0
            if not _all_ok:
                assert lst == [_f1]
                _f1.set_result(None)
                return {_f1}, set()
            assert lst == [_f0, _f1]
            return {_f0}, {_f1}

        with monkeypatch.context() as mp:
            mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", "1")
            mp.setattr(wm, "mpi_rank", lambda: 0)
            mp.setattr(wm, "mpi_comm", lambda: comm)
            mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
            mp.setattr(wm, "ShmPostprocRelay", relay_m)
            mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
            mp.setattr(wm, "ProcessPoolExecutor", pool_m)
            mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
            mp.setattr(wm, "wait_futures", _fake_wait)
            wm.worker_main(
                worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                log_level="info",
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                worker_cls=_DummyWorker,
            )
        assert quits2 == [0, 1] and len(waited) == 1 and term.call_count == 1
        assert r_inst2.close.call_count == 1
        pool_m.return_value.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
