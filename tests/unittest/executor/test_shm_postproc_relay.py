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

import collections
import dataclasses
import gc
import multiprocessing
import os
import pickle
import queue
import secrets
import signal
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq

from tensorrt_llm.executor import shm_postproc_relay as relay_mod
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.ipc import FusedIpcQueue, ZeroMqQueue
from tensorrt_llm.executor.shm_postproc_relay import (
    RelayFatalError,
    RelayLaneFaultError,
    RelayOversizeFrameError,
    ShmPostprocRelay,
    ShmProxyQueue,
    get_shm_postproc_relay_capacity_mb,
    is_shm_postproc_relay_enabled,
    load_shm_ring,
    validate_shm_postproc_relay_env,
)
from tensorrt_llm.executor.utils import (
    ErrorResponse,
    PostprocWorkerConfig,
    WorkerCommIpcAddrs,
    namespace_client_id,
)

pytestmark = pytest.mark.cpu_only


def _open_rx(addr: tuple[str, bytes | None], name: str) -> ZeroMqQueue:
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


@dataclasses.dataclass
class _MetaInput:
    rsp: object
    postproc_params: bytes | None = None


def _make_res(*, params_transmitted: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        _params_transmitted=params_transmitted,
        _streaming=False,
        _logprob_params=None,
        sampling_params=SimpleNamespace(return_perf_metrics=False),
        postproc_params=None,
        disaggregated_params=None,
        clear_logprob_params=lambda: None,
    )


def _make_worker(
    pp_queues,
    res: dict[int, object],
    id_map: dict[int, int],
    *,
    aborted: list[int] | None = None,
    err_q: queue.Queue[Exception] | None = None,
    n_workers: int = 2,
) -> SimpleNamespace:
    lock = threading.RLock()
    w = SimpleNamespace(
        enable_postprocess_parallel=True,
        postproc_config=SimpleNamespace(num_postprocess_workers=n_workers),
        postproc_queues=pp_queues,
        frontend_result_queues=None,
        result_queue=None,
        _results_lock=lock,
        _refused_client_ids=set(),
        _results=res,
        _client_id_to_request_id=id_map,
        _error_queue=err_q if err_q is not None else queue.Queue(),
        _fatal_error=None,
        _has_background_error=lambda: False,
        abort_request=(aborted.append if aborted is not None else lambda _: None),
        _pop_result=lambda c: (res.pop(c, None), id_map.pop(c, None)),
    )

    def _set_fatal(err: Exception) -> None:
        if w._fatal_error is None:
            w._fatal_error = err
            w._error_queue.put(err)

    w._set_fatal_error = _set_fatal
    w._retire_and_abort_client = MethodType(BaseWorker._retire_and_abort_client, w)
    return w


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
def test_shm_ring_wrap_timeout_wakeup_fork_and_gc_unlink() -> None:
    """Verify ring bounds, futex wakeup, wrap-around, EEXIST, fork close safety, and GC unlink."""
    ext = load_shm_ring()
    assert ext is not None, "bindings.internal.shm_ring must be compiled into bindings"
    cap, pid = 1024 * 1024, os.getpid()
    for bad in (("no_slash", cap), ("/a/b", cap), (f"/s_{pid}", 64 * 1024)):
        with pytest.raises(ValueError, match="Invalid ShmRing"):
            ext.ShmRing(*bad)

    shm = f"/trtllm_wrap_{pid}_{secrets.token_hex(4)}"
    w = ext.ShmRing(shm, cap)
    shm_p = Path("/dev/shm") / shm.lstrip("/")
    with pytest.raises(RuntimeError, match="shm_open"):
        ext.ShmRing(shm, cap)
    assert shm_p.exists()
    r = ext.ShmRing(shm, 0)
    r.unlink_shm()
    assert not shm_p.exists()

    # Exact native ring limit: cap - 56 fits, cap - 55 raises ValueError with sizes.
    assert w.push_frame(0, 1, b"x" * (cap - 56), 1, 100)
    assert len(r.pop_batch(1, 50)) == 1
    with pytest.raises(ValueError, match="exceeds ring capacity"):
        w.push_frame(0, 1, b"x" * (cap - 55), 2, 100)

    # Failed reader attach on invalid header must not write readerClosed or mutate shared bytes.
    bad_shm = f"/trtllm_badhdr_{pid}_{secrets.token_hex(4)}"
    bad_p = Path("/dev/shm") / bad_shm.lstrip("/")
    bad_p.write_bytes(b"\x00" * (4096 + cap))
    try:
        with pytest.raises(RuntimeError, match="invalid ring header"):
            ext.ShmRing(bad_shm, 0)
        assert bad_p.read_bytes()[:4096] == b"\x00" * 4096
    finally:
        bad_p.unlink(missing_ok=True)

    # Reader parked in futex wait wakes promptly on push (well under the 5s timeout).
    wake_res: list[object] = []
    wake_t0 = time.monotonic()
    rt = threading.Thread(target=lambda: wake_res.extend(r.pop_batch(1, 5000)))
    rt.start()
    assert _wait_until(r.is_reader_waiting, timeout_s=2.0)
    assert w.push_frame(0, 1, b"wake", 3, 500)
    rt.join(timeout=2.0)
    assert not rt.is_alive() and (time.monotonic() - wake_t0) < 1.0
    assert len(wake_res) == 1 and wake_res[0][3] == b"wake"

    # Multi-wrap integrity test.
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
        assert not t.is_alive() and w.is_reader_closed()
        assert not w.push_frame(0, 1, b"x", 0, 200)
        w.close(True)

    # Backpressure timeouts, fork close while parent push_frame is active, and close unblock.
    exp = f"/trtllm_e_{pid}_{secrets.token_hex(4)}"
    ew, er = ext.ShmRing(exp, cap), ext.ShmRing(exp, 0)
    ew.unlink_shm()
    try:
        for i in range(3):
            assert ew.push_frame(0, 1, b"a" * (250 * 1024), i + 1, 200)
        assert len(er.pop_batch(8, 50, 300 * 1024)) == 2
        assert len(er.pop_batch(8, 50)) == 1
        assert ew.push_frame(0, 1, b"a" * (700 * 1024), 4, 200)
        for timeout_ms, lo_s, hi_s in ((0, 0.0, 0.5), (60, 0.04, 2.0)):
            t0 = time.monotonic()
            assert not ew.push_frame(0, 1, b"b" * (600 * 1024), 5, timeout_ms)
            assert lo_s <= time.monotonic() - t0 < hi_s

        out_p: list[object] = []
        th = threading.Thread(
            target=lambda: out_p.append(ew.push_frame(0, 1, b"b" * (600 * 1024), 6, 5000))
        )
        th.start()
        assert _wait_until(ew.is_writer_waiting, timeout_s=2.0)

        # Forked child closing an inherited ring with mActiveOps > 0 must not deadlock.
        child_pid = os.fork()
        if child_pid == 0:
            try:
                ew.close(False)
                os._exit(0)
            except BaseException:
                os._exit(2)
        child_dl = time.monotonic() + 5.0
        child_status: int | None = None
        while time.monotonic() < child_dl:
            got_pid, st = os.waitpid(child_pid, os.WNOHANG)
            if got_pid == child_pid:
                child_status = st
                break
            time.sleep(0.01)
        if child_status is None:
            os.kill(child_pid, signal.SIGKILL)
            os.waitpid(child_pid, 0)
        assert child_status is not None and os.WIFEXITED(child_status)
        assert os.WEXITSTATUS(child_status) == 0

        ew.close(True)
        th.join(timeout=2.0)
        assert not th.is_alive() and out_p == [False]
    finally:
        er.close(False)
        ew.close(True)

    gc_n = f"/trtllm_g_{pid}_{secrets.token_hex(4)}"
    orphan = ext.ShmRing(gc_n, cap)
    gc_p = Path("/dev/shm") / gc_n.lstrip("/")
    assert gc_p.exists()
    del orphan
    gc.collect()
    assert not gc_p.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_e2e_split_and_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify burst delivery, multi-item splitting, exact cap-56 boundary, and quit drain."""
    from tensorrt_llm.executor import shm_postproc_relay as relay_mod

    real_ring_cls = relay_mod._load_shm_ring_cls()

    class _NoParentUnlinkWriter:
        def __init__(self, name: str, cap: int) -> None:
            self._inner = real_ring_cls(name, cap)

        def unlink_shm(self) -> None:
            pass

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    with monkeypatch.context() as mp:
        mp.setattr(relay_mod, "_load_shm_ring_cls", lambda: _NoParentUnlinkWriter)
        r1 = ShmPostprocRelay(2, 1, socket_sndhwm=1, lane_stall_timeout_s=3.0)
    c0 = _open_rx(r1.proxy_queues[0].address, "s0")
    c1 = _open_rx(r1.proxy_queues[1].address, "s1")
    ipc_dir = Path(r1.ipc_dir or "")
    try:
        # Child unlinks /dev/shm/<name> right after attach and runs in its own session.
        assert not (Path("/dev/shm") / r1.shm_name.lstrip("/")).exists()
        assert r1.child_pid is not None and os.getsid(r1.child_pid) == r1.child_pid
        assert ipc_dir.is_dir()
        burst = [f"slow_{i}_" + ("x" * 16384) for i in range(40)]
        for i, item in enumerate(burst):
            r1.proxy_queues[0].put([item])
            if i < 10:
                r1.proxy_queues[1].put([f"fast_{i}"])
        big_bucket = [b"m" * (600 * 1024), b"n" * (600 * 1024)]
        r1.proxy_queues[1].put(big_bucket)

        cap1 = 1024 * 1024
        overhead = len(pickle.dumps([b"k" * (cap1 - 1024)], protocol=pickle.HIGHEST_PROTOCOL)) - (
            cap1 - 1024
        )
        max_blob = b"k" * (cap1 - 56 - overhead)
        assert len(pickle.dumps([max_blob], protocol=pickle.HIGHEST_PROTOCOL)) == cap1 - 56
        r1.proxy_queues[1].put([max_blob])
        with pytest.raises(RelayOversizeFrameError, match="exceeds ring capacity"):
            r1.proxy_queues[1].put([max_blob + b"x"])
        assert not r1.faulted_lanes

        r1.proxy_queues[0].put(None)
        r1.proxy_queues[0].close()
        r1.proxy_queues[1].put(None)
        got1 = _recv(c1, lambda xs: None in xs)
        assert got1 == [f"fast_{i}" for i in range(10)] + big_bucket + [max_blob, None]
        assert _recv(c0, lambda xs: None in xs) == burst + [None]
        assert not r1.faulted_lanes
    finally:
        for obj in (c0, c1, r1):
            obj.close()
    assert not ipc_dir.exists()

    # Graceful close() must drain pending frames during _GRACEFUL_DRAIN_S instead of aborting on alive_fd EOF.
    rg = ShmPostprocRelay(1, 1, socket_sndhwm=1, lane_stall_timeout_s=5.0)
    rg_rx: ZeroMqQueue | None = None
    try:
        rg.proxy_queues[0].put(["drain_before_exit"])
        closer = threading.Thread(target=lambda: rg.close(timeout_s=2.0))
        closer.start()
        assert _wait_until(
            lambda: rg._res.closed and rg._res.writer.is_writer_closed(), timeout_s=2.0
        )
        rg_rx = _open_rx(rg.proxy_queues[0].address, "graceful_drain")
        assert _recv(rg_rx, lambda xs: len(xs) >= 1) == ["drain_before_exit"]
        closer.join(timeout=3.0)
        assert not closer.is_alive()
    finally:
        if rg_rx is not None:
            rg_rx.close()
        rg.close()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_fault_isolation_rerouting_ack_trim_and_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-frontend errors, sticky rerouting, ack trimming, all-lanes retry, and SIGKILL."""
    pulls = [ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name=f"fp_{i}") for i in range(2)]
    for p in pulls:
        p.setup_lazily()
    addrs = [p.address for p in pulls]
    r2 = ShmPostprocRelay(2, 4, proxy_result_addrs=addrs, socket_sndhwm=2, lane_stall_timeout_s=3.0)
    ipc_dir2 = Path(r2.ipc_dir or "")
    rx1 = _open_rx(r2.proxy_queues[1].address, "healthy_1")
    try:
        cid_f1, z32 = namespace_client_id(1, 8), b"z" * 32768
        aborted: list[int] = []
        res_new = _make_res(params_transmitted=False)
        res: dict[int, object] = {
            2: _make_res(),
            1: _make_res(),
            20: res_new,
            cid_f1: _make_res(),
        }
        id_map = {2: 102, 1: 101, 20: 120, cid_f1: 108}
        w = _make_worker(r2.proxy_queues, res, id_map, aborted=aborted)

        # Seed terminal + active requests on lane 0 and traffic on lane 1.
        r2.proxy_queues[0].put([SimpleNamespace(rsp=_final_rsp(6, 106), d=z32)])
        for i in range(10):
            c = 2 if i % 2 == 0 else 4
            r2.proxy_queues[0].put(
                [SimpleNamespace(rsp=_final_rsp(c, 100 + c, is_final=(c == 4)), d=z32)]
            )
            r2.proxy_queues[1].put([f"ok_{i}"])

        r2.mark_lane_faulted(0)
        assert _wait_until(lambda: 0 in r2.faulted_lanes) and 1 not in r2.faulted_lanes
        assert r2._res.proc is not None and r2._res.proc.poll() is None

        # Pending even client_id=20 (not yet transmitted) must survive lane 0 fault and reroute to lane 1.
        AwaitResponseHelper(w).handle_for_ipc_batched([ErrorResponse(cid_f1, "x", 108)])
        e0 = pulls[0].get(timeout=5.0)
        e1 = pulls[1].get(timeout=5.0)
        assert sorted((e.client_id, e.request_id) for e in e0) == [
            (2, 102),
            (4, 104),
            (6, 106),
        ]
        assert [(e.client_id, e.request_id) for e in e1] == [(cid_f1, 108)]
        assert 20 in res and 1 in res and aborted == [2] and w._fatal_error is None

        # Sticky rerouting: even client_id=20's first and second chunks both stay on healthy lane 1.
        AwaitResponseHelper(w).handle_for_ipc_batched([_final_rsp(20, 120, b"c1", is_final=False)])
        assert res_new._postproc_lane == 1
        AwaitResponseHelper(w).handle_for_ipc_batched([_final_rsp(20, 120, b"c2", is_final=True)])
        with pytest.raises(RelayLaneFaultError, match="lane 0"):
            r2.send_generic(0, ["more"])
        got1 = _recv(rx1, lambda xs: len(xs) >= 12)
        assert got1[:10] == [f"ok_{i}" for i in range(10)]
        assert [x.rsp.client_id for x in got1[10:12]] == [20, 20]

        # Verify lane_ack_seq advances past pushed terminal frame and trims _in_flight[1]
        # while _recent_terminals still reports the recent final when lane 1 faults.
        r2.proxy_queues[1].put([SimpleNamespace(rsp=_final_rsp(11, 111))])
        target_seq = r2._lane_seqs[1]
        assert _wait_until(lambda: int(r2._res.writer.lane_ack_seq(1)) >= target_seq)
        for i in range(6):
            r2.proxy_queues[1].put([f"post_final_{i}"])
        assert not r2._in_flight[1]
        assert _recv(rx1, lambda xs: len(xs) >= 7)

        # All-lanes fault retries pending frontend buckets BEFORE setting sticky _fatal_error.
        sent0, sent1, fail_once = [], [], [True]

        class _AllFaultFlakyQ:
            def __init__(self, sink: list[object], fail: bool) -> None:
                self._sink, self._fail = sink, fail

            def put(self, items: object) -> None:
                assert w._fatal_error is None
                if self._fail and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("transient all-lanes error put failure")
                self._sink.append(items)

            def close(self) -> None:
                pass

        cid_last_f1 = namespace_client_id(1, 21)
        res[cid_last_f1] = _make_res()
        id_map[cid_last_f1] = 121
        r2._res.err_queues.clear()
        r2._res.err_queues[0] = _AllFaultFlakyQ(sent0, False)
        r2._res.err_queues[1] = _AllFaultFlakyQ(sent1, True)
        r2.mark_lane_faulted(1)
        AwaitResponseHelper(w).handle_for_ipc_batched([])
        assert len(sent0) == 1 and len(sent1) == 1 and not r2._pending_err_buckets
        assert (11, 111) in [(e.client_id, e.request_id) for e in sent0[0]]
        assert [(e.client_id, e.request_id) for e in sent1[0]] == [(cid_last_f1, 121)]
        assert isinstance(w._fatal_error, RuntimeError)

        # SIGKILL detection on empty poll + automatic parent-owned ipc_dir cleanup on close().
        r3 = ShmPostprocRelay(2, 4, proxy_result_addrs=addrs, lane_stall_timeout_s=3.0)
        ipc_dir3 = Path(r3.ipc_dir or "")
        assert ipc_dir3.is_dir()
        try:
            r3.proxy_queues[1].put([SimpleNamespace(rsp=_final_rsp(13, 113))])
            w3 = _make_worker(r3.proxy_queues, {}, {})
            assert r3.child_pid is not None
            os.kill(r3.child_pid, signal.SIGKILL)
            assert r3._res.proc is not None
            r3._res.proc.wait(timeout=5.0)
            AwaitResponseHelper(w3).handle_for_ipc_batched([])
            dead_errs = pulls[0].get(timeout=5.0)
            assert [(e.client_id, e.request_id) for e in dead_errs] == [(13, 113)]
            assert isinstance(w3._fatal_error, RuntimeError)
        finally:
            r3.close()
        assert not ipc_dir3.exists()
        assert not (Path("/dev/shm") / r3.shm_name.lstrip("/")).exists()

        # Startup failure cleans up both /dev/shm and parent-owned ipc_dir.
        created_dirs: list[str] = []
        real_mkdtemp = relay_mod.tempfile.mkdtemp

        def _track_mkdtemp(*args, **kwargs):
            d = real_mkdtemp(*args, **kwargs)
            created_dirs.append(d)
            return d

        with monkeypatch.context() as mp:
            mp.setattr(relay_mod.tempfile, "mkdtemp", _track_mkdtemp)
            mp.setattr(
                relay_mod.subprocess,
                "Popen",
                lambda *_, **__: (_ for _ in ()).throw(OSError("spawn failed")),
            )
            with pytest.raises(OSError, match="spawn failed"):
                ShmPostprocRelay(1, 1)
        assert len(created_dirs) == 1 and not Path(created_dirs[0]).exists()
    finally:
        for obj in (rx1, r2, *pulls):
            obj.close()
    assert not ipc_dir2.exists()
    assert not (Path("/dev/shm") / r2.shm_name.lstrip("/")).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_stall_and_pending_cap_semantics() -> None:
    """Verify slow-start unconnected lanes survive while connected stalls and backlogs fault."""
    rs = ShmPostprocRelay(
        2,
        1,
        socket_sndhwm=1,
        lane_stall_timeout_s=0.15,
        max_lane_pending_bytes=16 * 1024,
    )
    rx0: ZeroMqQueue | None = None
    rx1: ZeroMqQueue | None = None
    try:
        # 1. Slow-starting unconnected lane 0 with a single 24 KiB frame (> 16 KiB pending cap)
        # must NOT fault before its peer connects, and must deliver once peer connects.
        big_single = b"L" * (24 * 1024)
        rs.proxy_queues[0].put([big_single])
        time.sleep(0.35)
        assert 0 not in rs.faulted_lanes
        rx0 = _open_rx(rs.proxy_queues[0].address, "late_peer_0")
        assert _recv(rx0, lambda xs: len(xs) >= 1) == [big_single]
        assert 0 not in rs.faulted_lanes

        # 2. Once connected (ever_sent=True), closing the peer and pushing tiny payloads
        # (well below the 16 KiB byte cap) past HWM faults lane 0 strictly via stall timeout.
        rx0.close()
        rx0 = None
        for _ in range(6):
            try:
                rs.proxy_queues[0].put([b"d" * 256])
            except RelayLaneFaultError:
                break
            if 0 in rs.faulted_lanes:
                break
            time.sleep(0.05)
        assert _wait_until(lambda: 0 in rs.faulted_lanes, timeout_s=5.0)
        assert 1 not in rs.faulted_lanes

        # 3. Lane 1 remains healthy: queueing two 12 KiB frames while unconnected exceeds
        # 16 KiB cap with len(pending) > 1 and faults lane 1 promptly.
        rs.proxy_queues[1].put([b"p" * (12 * 1024)])
        rs.proxy_queues[1].put([b"q" * (12 * 1024)])
        assert _wait_until(lambda: 1 in rs.faulted_lanes, timeout_s=5.0)
        assert rs._res.proc is not None and rs._res.proc.poll() is None
    finally:
        for obj in (rx0, rx1, rs):
            if obj is not None:
                obj.close()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_shm_relay_oversize_split_retries_and_race_safety() -> None:
    """Cover same-request suppression on split, frontend retries, lock reentrancy, and submit race."""
    pulls = [ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name=f"fe_{i}") for i in range(2)]
    for p in pulls:
        p.setup_lazily()
    addrs = [p.address for p in pulls]
    r = ShmPostprocRelay(2, 1, proxy_result_addrs=addrs, lane_stall_timeout_s=3.0)
    ipc_dir = Path(r.ipc_dir or "")
    try:
        sent_lane1: list[object] = []

        class _FaultQ(ShmProxyQueue):
            def put(self, obj: object) -> None:
                raise RelayLaneFaultError(0, ())

        class _OkQ(ShmProxyQueue):
            def put(self, obj: object) -> None:
                sent_lane1.append(obj)

        # 1. Final-only RelayLaneFaultError(0, ()) preserves (cid, rid) and healthy lane 1.
        cid0, cid1 = 2, namespace_client_id(1, 3)
        res = {cid0: _make_res(), cid1: _make_res()}
        id_map = {cid0: 202, cid1: 203}
        q_pair = [_FaultQ(r, 0, r.addresses[0]), _OkQ(r, 1, r.addresses[1])]
        orig_queues = r._queues
        r._queues = q_pair
        w = _make_worker(q_pair, res, id_map)
        AwaitResponseHelper(w).handle_for_ipc_batched(
            [_final_rsp(cid0, 202), _final_rsp(cid1, 203)]
        )
        r._queues = orig_queues
        e0 = pulls[0].get(timeout=5.0)
        assert [(e.client_id, e.request_id) for e in e0] == [(cid0, 202)]
        assert len(sent_lane1) == 1

        # 2. Mixed batch with [A, oversized streaming chunk 2 for cid_big, fitting final for
        # cid_big, C, D]: cid_big's trailing final is suppressed so only ONE ErrorResponse runs.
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
            id_big = {
                cid_a: 202,
                cid_big: 204,
                cid_c: 206,
                cid_d: 208,
                cid_ok: 205,
            }
            q_big = [r.proxy_queues[0], _OkQ(r, 1, r.addresses[1])]
            r._queues = q_big
            w_big = _make_worker(q_big, res_big, id_big, aborted=aborted_big)
            AwaitResponseHelper(w_big).handle_for_ipc_batched(
                [_final_rsp(cid_big, 204, b"chunk1", is_final=False)]
            )
            AwaitResponseHelper(w_big).handle_for_ipc_batched(
                [
                    _final_rsp(cid_a, 202),
                    _final_rsp(cid_big, 204, b"x" * (1100 * 1024), is_final=False),
                    _final_rsp(cid_big, 204, b"trailing_chunk", is_final=False),
                    _final_rsp(cid_c, 206),
                    _final_rsp(cid_d, 208),
                    _final_rsp(cid_ok, 205),
                ]
            )
            # Late engine final after abort/retire must be dropped as refused.
            AwaitResponseHelper(w_big).handle_for_ipc_batched(
                [_final_rsp(cid_big, 204, b"late_final", is_final=True)]
            )
            r._queues = orig_queues
            got_lane0 = _recv(rx0, lambda xs: len(xs) >= 5)
            assert [x.rsp.client_id for x in got_lane0] == [
                cid_big,
                cid_a,
                cid_big,
                cid_c,
                cid_d,
            ]
            err_inp = got_lane0[2]
            assert isinstance(err_inp.rsp, ErrorResponse) and err_inp.rsp.request_id == 204
            out_err = proc.process(err_inp, cid_big)
            assert isinstance(out_err, ErrorResponse) and out_err.client_id == cid_big
            assert cid_big not in proc._records and ended_hooks == [(204, "error")]
            assert cid_big in aborted_big and cid_big not in res_big
            assert cid_big not in w_big._refused_client_ids
            assert 0 not in r.faulted_lanes and len(sent_lane1) == 2

            # 2b. Oversized metadata on a dataclass Input does not cause recursive retry, and
            # an already-oversized ErrorResponse Input raises directly without re-entering send.
            meta_big = _MetaInput(
                rsp=_final_rsp(30, 330, b"ok"), postproc_params=b"m" * (1100 * 1024)
            )
            with pytest.raises(RelayOversizeFrameError) as meta_exc:
                r.send_generic(0, [meta_big])
            assert meta_exc.value.lane_routed_requests == ((30, 330),)
            got_meta = _recv(rx0, lambda xs: len(xs) >= 1)
            assert len(got_meta) == 1 and isinstance(got_meta[0].rsp, ErrorResponse)
            assert got_meta[0].postproc_params is None

            huge_err = _MetaInput(rsp=ErrorResponse(31, "e" * (1100 * 1024), 331))
            with pytest.raises(RelayOversizeFrameError) as err_exc:
                r.send_generic(0, [huge_err])
            assert err_exc.value.failed_requests == ((31, 331),)
            assert err_exc.value.lane_routed_requests == ()

            # 2c. Multi-item split with an oversized non-response blob (empty failed & routed)
            # still raises RelayOversizeFrameError instead of succeeding silently.
            with pytest.raises(RelayOversizeFrameError) as blob_exc:
                r.send_generic(0, [b"small_ok", b"b" * (1100 * 1024)])
            assert blob_exc.value.failed_requests == ()
            assert blob_exc.value.lane_routed_requests == ()
            assert _recv(rx0, lambda xs: len(xs) >= 1) == [b"small_ok"]
        finally:
            r._queues = orig_queues
            rx0.close()

        # 2d. Frontend error queue configures bounded SNDHWM/LINGER and sends non-blockingly.
        err_q0 = r.get_error_queue(0)
        assert err_q0 is not None
        err_q0.queue.setup_lazily()
        assert err_q0.queue.socket.getsockopt(zmq.SNDHWM) == relay_mod._ERROR_QUEUE_SNDHWM
        assert err_q0.queue.socket.getsockopt(zmq.LINGER) == 0
        nb_q = FusedIpcQueue(
            (f"ipc://{ipc_dir}/unbound_err.ipc", b"k" * 32),
            is_server=False,
            fuse_message=False,
            socket_type=zmq.PUSH,
            name="test_nb_err",
            socket_options={zmq.SNDHWM: 1, zmq.LINGER: 0},
        )
        try:
            t_nb = time.monotonic()
            with pytest.raises(zmq.Again):
                for i in range(4):
                    relay_mod._put_error_nonblocking(nb_q, [ErrorResponse(i, "e", i)])
            assert (time.monotonic() - t_nb) < 1.0
        finally:
            nb_q.close()

        # 3. Transient frontend put failure retries without resending succeeded frontend #0.
        sent0, sent1, fail_once = [], [], [True]

        class _FlakyQ:
            def __init__(self, sink: list[object], fail: bool) -> None:
                self._sink, self._fail = sink, fail

            def put(self, items: object) -> None:
                if self._fail and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("transient frontend put failure")
                self._sink.append(items)

            def close(self) -> None:
                pass

        r._res.err_queues.clear()
        r._res.err_queues[0] = _FlakyQ(sent0, False)
        r._res.err_queues[1] = _FlakyQ(sent1, True)
        c_a, c_b = 10, namespace_client_id(1, 12)
        res_f = {c_a: _make_res(), c_b: _make_res()}
        w_f = _make_worker(r.proxy_queues, res_f, {c_a: 310, c_b: 312})
        r.mark_lane_faulted(0)
        AwaitResponseHelper(w_f).handle_for_ipc_batched([])
        assert len(sent0) == 1 and len(sent1) == 0 and c_a not in res_f and c_b in res_f
        AwaitResponseHelper(w_f).handle_for_ipc_batched([])
        assert len(sent0) == 1 and len(sent1) == 1 and c_b not in res_f
        assert [(e.client_id, e.request_id) for e in sent1[0]] == [(c_b, 312)]

        # 4. Dead-relay retries finish before sticky _fatal_error + persistent failure dedup.
        assert r.child_pid is not None
        os.kill(r.child_pid, signal.SIGKILL)
        assert r._res.proc is not None
        r._res.proc.wait(timeout=5.0)
        d0_sink, d1_sink, fail_dead_once = [], [], [True]
        ca, cb = 14, namespace_client_id(1, 15)
        res_d = {ca: _make_res(), cb: _make_res()}
        w_d = _make_worker(r.proxy_queues, res_d, {ca: 414, cb: 415})

        class _DeadFlakyQ:
            def __init__(self, sink: list[object], fail: bool) -> None:
                self._sink, self._fail = sink, fail

            def put(self, items: object) -> None:
                assert w_d._fatal_error is None
                if self._fail and fail_dead_once[0]:
                    fail_dead_once[0] = False
                    raise RuntimeError("transient dead-relay frontend put failure")
                self._sink.append(items)

            def close(self) -> None:
                pass

        r._res.err_queues.clear()
        r._res.err_queues[0] = _DeadFlakyQ(d0_sink, False)
        r._res.err_queues[1] = _DeadFlakyQ(d1_sink, True)
        AwaitResponseHelper(w_d).handle_for_ipc_batched([_final_rsp(ca, 414), _final_rsp(cb, 415)])
        assert len(d0_sink) == 1 and len(d1_sink) == 1 and not r._pending_err_buckets
        assert isinstance(w_d._fatal_error, RuntimeError)

        put_calls: list[list[int]] = []

        class _AlwaysFailQ:
            def put(self, items: object) -> None:
                put_calls.append([e.client_id for e in items])  # type: ignore[union-attr]
                raise RuntimeError("persistent frontend failure")

            def close(self) -> None:
                pass

        r._res.err_queues[0] = _AlwaysFailQ()
        r._res.err_queues[1] = _AlwaysFailQ()
        cc = 16
        res_dup = {cc: _make_res()}
        w_dup = _make_worker(r.proxy_queues, res_dup, {cc: 416})
        AwaitResponseHelper(w_dup).handle_for_ipc_batched([_final_rsp(cc, 416, is_final=False)])
        calls_after_exhaust = len(put_calls)
        assert calls_after_exhaust == 1 + relay_mod._MAX_ERR_PUT_RETRIES
        assert cc not in res_dup and cc in r._exhausted_cids
        assert not r._pending_err_buckets and isinstance(w_dup._fatal_error, RuntimeError)
        assert w_dup._error_queue.qsize() == 1
        # Subsequent polls and responses must NOT reschedule or re-attempt exhausted client_id.
        AwaitResponseHelper(w_dup).handle_for_ipc_batched([_final_rsp(cc, 416, is_final=False)])
        AwaitResponseHelper(w_dup).handle_for_ipc_batched([])
        assert len(put_calls) == calls_after_exhaust
        assert w_dup._error_queue.qsize() == 1
    finally:
        r.close()
        for p in pulls:
            p.close()
    assert not ipc_dir.exists()

    # 5. Concurrent send_generic() blocked in push_frame and close() serialize (no subprocess).
    r4 = object.__new__(ShmPostprocRelay)
    r4._num_workers = 1
    r4._cap_bytes = 1024 * 1024
    r4._push_timeout_ms = 5000
    r4._faulted = set()
    r4._lane_seqs = [0]
    r4._in_flight = [collections.deque()]
    r4._recent_terminals = [collections.deque(maxlen=256)]
    r4._error_cls = ErrorResponse
    entered, release, calls = threading.Event(), threading.Event(), []

    def _blocking_push(wid, kind, data, seq=0, timeout_ms=5000):
        calls.append(kind)
        entered.set()
        release.wait(timeout=2.0)
        return False

    fake_writer = SimpleNamespace(
        push_frame=_blocking_push,
        faulted_mask=lambda: 0,
        lane_ack_seq=lambda _: 0,
        close=lambda unlink_shm=False: release.set(),
    )
    r4._res = relay_mod._RelayResources(fake_writer, None, None)
    r4._finalizer = SimpleNamespace(detach=lambda: None)
    errs: list[Exception] = []
    th = threading.Thread(
        target=lambda: errs.append(pytest.raises(RelayFatalError, r4.send_generic, 0, ["x"]).value)
    )
    th.start()
    assert entered.wait(timeout=2.0)
    r4.close()
    th.join(timeout=2.0)
    assert not th.is_alive() and len(errs) == 1 and calls == [1]

    # 6. _LIVE_LOCK is reentrant so GC finalizer running while lock is held cannot deadlock.
    re_res = relay_mod._RelayResources(
        SimpleNamespace(close=lambda unlink_shm=False: None), None, None
    )
    with relay_mod._LIVE_LOCK:
        relay_mod._LIVE_RES.add(re_res)
        relay_mod._finalize_relay(re_res)
    assert re_res.closed and re_res not in relay_mod._LIVE_RES

    # 7. BaseWorker.submit() + _retire_and_abort_client() race aborts by request_id without leak.
    aborted_rids: list[int] = []
    bw = object.__new__(BaseWorker)
    bw.doing_shutdown = True
    bw.rank = 0
    bw._results_lock = threading.RLock()
    bw._results = {}
    bw._client_id_to_request_id = {}
    bw._refused_client_ids = set()
    bw._wire_request_origins = None
    bw.proxy_holds_results = True
    bw.postproc_config = PostprocWorkerConfig(num_postprocess_workers=0)
    bw.postproc_queues = None
    bw._get_logprob_params = lambda _req: None
    bw._handle_background_error = lambda: None
    bw.start = lambda: None

    def _enqueue_then_retire(_req):
        assert bw._retire_and_abort_client(77)
        return 7700

    def _abort(cid: int) -> None:
        if (rid := bw._client_id_to_request_id.get(cid)) is not None:
            aborted_rids.append(rid)

    bw._enqueue_request = _enqueue_then_retire
    bw.abort_request = _abort
    fake_req = SimpleNamespace(
        id=77,
        set_id=lambda _i: None,
        sampling_params=SimpleNamespace(max_tokens=1, return_perf_metrics=False),
        disaggregated_params=None,
        multimodal_params=None,
    )
    bw.submit(fake_req)
    assert aborted_rids == [7700]
    assert 77 not in bw._results and 77 not in bw._client_id_to_request_id

    # If abort_request raises during late cancellation cleanup, submit() still pops result entries.
    bw._results.clear()
    bw._client_id_to_request_id.clear()
    bw._refused_client_ids.clear()
    bw.abort_request = lambda _cid: (_ for _ in ()).throw(RuntimeError("already aborted"))
    bw.submit(fake_req)
    assert 77 not in bw._results and 77 not in bw._client_id_to_request_id


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX SHM relay is Linux-only")
def test_real_postproc_worker_e2e_and_per_lane_crash_isolation() -> None:
    """Verify real PostprocWorker E2E delivery and per-lane SIGKILL crash isolation."""
    from tensorrt_llm.executor import worker as wm
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker

    pull = ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name="real_pp_proxy")
    pull.setup_lazily()
    relay = ShmPostprocRelay(2, 1, proxy_result_addrs=[pull.address], lane_stall_timeout_s=5.0)
    shutting_down = False
    pools, futs = wm._start_relay_postproc_pools(
        relay,
        relay.proxy_queues,
        [pull.address],
        PostprocWorkerConfig(num_postprocess_workers=2),
        lambda: shutting_down,
    )
    try:
        # Verify lane 1 processes a real PostprocWorker.Input(ErrorResponse) end-to-end.
        relay.proxy_queues[1].put([PostprocWorker.Input(rsp=ErrorResponse(11, "err11", 111))])
        got = pull.get(timeout=10.0)
        items = got if isinstance(got, list) else [got]
        assert any(isinstance(x, ErrorResponse) and x.client_id == 11 for x in items)

        # SIGKILL lane 0's worker process: only lane 0 faults, lane 1 stays alive and responsive.
        assert _wait_until(lambda: bool(pools[0]._processes), timeout_s=5.0)
        p0 = next(iter(pools[0]._processes.values()))
        os.kill(p0.pid, signal.SIGKILL)
        assert _wait_until(lambda: 0 in relay.faulted_lanes, timeout_s=10.0)
        assert 1 not in relay.faulted_lanes and not futs[1].done()

        relay.proxy_queues[1].put([PostprocWorker.Input(rsp=ErrorResponse(13, "err13", 113))])
        got2 = pull.get(timeout=10.0)
        items2 = got2 if isinstance(got2, list) else [got2]
        assert any(isinstance(x, ErrorResponse) and x.client_id == 13 for x in items2)

        # Clean quit for healthy lane 1.
        shutting_down = True
        relay.send_quit(1)
        futs[1].result(timeout=5.0)
    finally:
        shutting_down = True
        wm._terminate_postproc_pools(pools)
        relay.close()
        pull.close()


def test_opt_in_env_validation_worker_lifecycle_and_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate env parsing, worker_main fallback/cleanup/shutdown, fatal error gate, and RPC warn."""
    from tensorrt_llm.executor import worker as wm
    from tensorrt_llm.executor.rpc_worker_mixin import RpcWorkerMixin

    for k in ("TRTLLM_SHM_POSTPROC_RELAY", "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"):
        monkeypatch.delenv(k, raising=False)
    assert not is_shm_postproc_relay_enabled() and get_shm_postproc_relay_capacity_mb() == 64
    assert validate_shm_postproc_relay_env({"TRTLLM_SHM_POSTPROC_RELAY": "yes"}) == (True, 64)
    assert validate_shm_postproc_relay_env(
        {
            "TRTLLM_SHM_POSTPROC_RELAY": "0",
            "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB": "invalid_when_off",
        }
    ) == (False, 64)
    monkeypatch.setenv("TRTLLM_SHM_POSTPROC_RELAY", "invalid_bool")
    with pytest.raises(ValueError, match="TRTLLM_SHM_POSTPROC_RELAY"):
        is_shm_postproc_relay_enabled()
    monkeypatch.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
    monkeypatch.setenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", "128")
    assert get_shm_postproc_relay_capacity_mb() == 128
    for bad_cap in ("0", "abc", "4096"):
        monkeypatch.setenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", bad_cap)
        with pytest.raises(ValueError, match="TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"):
            get_shm_postproc_relay_capacity_mb()
    monkeypatch.delenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", raising=False)

    addr = ("ipc:///tmp/fake", b"k" * 32)
    comm = SimpleNamespace(barrier=lambda: None, allgather=lambda x: [x])
    ipc = SimpleNamespace(address=addr, notify_with_retry=lambda _: True, get=lambda: None)

    def _mock_proc(*, alive_after_term: bool = False) -> MagicMock:
        p = MagicMock(spec=multiprocessing.Process)
        p.is_alive.return_value = alive_after_term
        return p

    # 1. Default-OFF, malformed capacity fallback, init-error fallback, and startup cleanup.
    for on_val, cap_val, fail_init, exp_r, exp_f in (
        (None, None, False, 0, 2),
        ("1", "bad_cap", False, 0, 2),
        ("1", None, True, 1, 2),
        ("1", None, False, 1, 0),
    ):
        pools_created: list[MagicMock] = []

        def _make_pool(max_workers: int = 1, _list=pools_created, **_kw):
            pm = MagicMock()
            pm.max_workers = max_workers
            pm._processes = {0: _mock_proc()}
            pm.submit.return_value = Future()
            _list.append(pm)
            return pm

        relay_m, fused_m = MagicMock(), MagicMock()
        r_inst = SimpleNamespace(
            shm_name="/fake",
            proxy_queues=[SimpleNamespace(address=addr)] * 2,
            send_quit=MagicMock(),
            close=MagicMock(),
            is_child_dead=MagicMock(return_value=None),
            mark_lane_faulted=MagicMock(),
        )
        if fail_init:
            relay_m.side_effect = RuntimeError("no shm")
        else:
            relay_m.return_value = r_inst
        fused_m.return_value = SimpleNamespace(address=addr, put=MagicMock(return_value=None))
        with monkeypatch.context() as mp:
            if on_val is not None:
                mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", on_val)
            else:
                mp.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
            if cap_val is not None:
                mp.setenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", cap_val)
            else:
                mp.delenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", raising=False)
            mp.setattr(wm, "mpi_rank", lambda: 0)
            mp.setattr(wm, "mpi_comm", lambda: comm)
            mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
            mp.setattr(wm, "FusedIpcQueue", fused_m)
            mp.setattr(relay_mod, "ShmPostprocRelay", relay_m)
            mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
            mp.setattr(wm, "ProcessPoolExecutor", _make_pool)
            mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
            with pytest.raises(RuntimeError, match="init fail"):
                wm.worker_main(
                    worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                    log_level="info",
                    postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                    worker_cls=lambda **_: (_ for _ in ()).throw(RuntimeError("init fail")),
                )
        assert relay_m.call_count == exp_r and fused_m.call_count == exp_f
        if on_val == "1" and cap_val is None and not fail_init:
            assert len(pools_created) == 2 and all(p.max_workers == 1 for p in pools_created)
            assert r_inst.close.call_count == 1
            for pm in pools_created:
                pm._processes[0].terminate.assert_called_once()
                pm.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        else:
            # Default-OFF / fallback keeps a single shared pool untouched on init fail.
            assert len(pools_created) == 1 and pools_created[0].max_workers == 2

    # 2. Startup failure on worker_process_identities_signal cleans up relay and per-lane pools.
    pools_id: list[MagicMock] = []

    def _make_pool_id(max_workers: int = 1, **_kw):
        pm = MagicMock()
        pm._processes = {0: _mock_proc()}
        pm.submit.return_value = Future()
        pools_id.append(pm)
        return pm

    r_id = SimpleNamespace(
        shm_name="/fake_id",
        proxy_queues=[SimpleNamespace(address=addr)] * 2,
        send_quit=MagicMock(),
        close=MagicMock(),
        is_child_dead=MagicMock(return_value=None),
        mark_lane_faulted=MagicMock(),
    )
    bad_ipc = SimpleNamespace(address=addr, notify_with_retry=lambda _: False, get=lambda: None)
    with monkeypatch.context() as mp:
        mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", "1")
        mp.setattr(wm, "mpi_rank", lambda: 0)
        mp.setattr(wm, "mpi_comm", lambda: comm)
        mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
        mp.setattr(relay_mod, "ShmPostprocRelay", MagicMock(return_value=r_id))
        mp.setattr(wm, "IpcQueue", lambda *_, **__: bad_ipc)
        mp.setattr(wm, "ProcessPoolExecutor", _make_pool_id)
        mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
        with pytest.raises(RuntimeError, match="worker process identities"):
            wm.worker_main(
                worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                log_level="info",
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                worker_process_identities_signal="IDS",
            )
    assert r_id.close.call_count == 1 and len(pools_id) == 2
    for pm in pools_id:
        pm._processes[0].terminate.assert_called_once()

    # 3. Normal shutdown scenarios:
    # (a) partial quit failure waits for f1 before terminating only lane 0's pool;
    # (b) all quits ok but f1 times out -> terminates + SIGKILLs stubborn lane 1 pool;
    # (c) live publisher skips send_quit and terminates pools;
    # (d) dead relay child skips send_quit and 5s wait and terminates pools;
    # (e) default-OFF uses FusedIpcQueue.put(None) cleanly;
    # (f) sticky worker._fatal_error blocks worker.submit(req).
    class _DummyWorker:
        def __init__(self, *, live_thread=None, fatal_err=None, submitted=None, **_) -> None:
            self.await_response_thread = live_thread
            self._fatal_error = fatal_err
            self._submitted = submitted if submitted is not None else []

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

        def submit(self, req: object) -> None:
            self._submitted.append(req)

    for mode in ("partial_fail", "all_ok_timeout", "live_pub", "dead_relay"):
        pools_n: list[MagicMock] = []
        futs_n = [Future(), Future()]
        if mode == "all_ok_timeout":
            futs_n[0].set_result(None)

        def _mk_pool_n(max_workers: int = 1, _ps=pools_n, _fs=futs_n, _m=mode, **_kw):
            idx = len(_ps)
            pm = MagicMock()
            pm._processes = {0: _mock_proc(alive_after_term=(_m == "all_ok_timeout" and idx == 1))}
            pm.submit.return_value = _fs[idx]
            _ps.append(pm)
            return pm

        quits: list[int] = []
        quit_timeouts: list[int | None] = []
        waited: list[list[Future[object]]] = []

        def _send_quit(
            wid: int, *, timeout_ms: int | None = None, _q=quits, _qt=quit_timeouts, _m=mode
        ) -> None:
            _q.append(wid)
            _qt.append(timeout_ms)
            if _m == "partial_fail" and wid == 0:
                raise RelayLaneFaultError(0)

        r_n = SimpleNamespace(
            shm_name="/fake_n",
            proxy_queues=[SimpleNamespace(address=addr)] * 2,
            send_quit=_send_quit,
            close=MagicMock(),
            is_child_dead=MagicMock(return_value=(-9 if mode == "dead_relay" else None)),
            mark_lane_faulted=MagicMock(),
        )

        def _fake_wait(futs, timeout=None, _ps=pools_n, _fs=futs_n, _m=mode, _w=waited):
            lst = list(futs)
            _w.append(lst)
            assert all(p._processes[0].terminate.call_count == 0 for p in _ps)
            if _m == "partial_fail":
                assert lst == [_fs[1]]
                _fs[1].set_result(None)
                return {_fs[1]}, set()
            assert lst == [_fs[0], _fs[1]]
            return {_fs[0]}, {_fs[1]}

        live_t = (
            SimpleNamespace(
                is_alive=lambda: True, stop=lambda: None, join=lambda timeout=None: None
            )
            if mode == "live_pub"
            else None
        )
        captured_workers: list[_DummyWorker] = []

        def _make_worker(_lt=live_t, _out=captured_workers, **kw):
            w = _DummyWorker(live_thread=_lt, **kw)
            _out.append(w)
            return w

        with monkeypatch.context() as mp:
            mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", "1")
            mp.setattr(wm, "mpi_rank", lambda: 0)
            mp.setattr(wm, "mpi_comm", lambda: comm)
            mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
            mp.setattr(relay_mod, "ShmPostprocRelay", MagicMock(return_value=r_n))
            mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
            mp.setattr(wm, "ProcessPoolExecutor", _mk_pool_n)
            mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
            mp.setattr(wm, "wait_futures", _fake_wait)
            wm.worker_main(
                worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                log_level="info",
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                worker_cls=_make_worker,
            )
        assert r_n.close.call_count == 1
        assert len(captured_workers) == 1
        assert getattr(captured_workers[0], "_publisher_stop_timed_out", False) is (
            mode == "live_pub"
        )
        if mode == "partial_fail":
            assert quits == [0, 1] and len(waited) == 1
            pools_n[0]._processes[0].terminate.assert_called_once()
            pools_n[1]._processes[0].terminate.assert_not_called()
            pools_n[1].shutdown.assert_called_once_with(wait=False, cancel_futures=False)
        elif mode == "all_ok_timeout":
            assert quits == [0, 1] and len(waited) == 1
            pools_n[0]._processes[0].terminate.assert_not_called()
            pools_n[1]._processes[0].terminate.assert_called_once()
            pools_n[1]._processes[0].kill.assert_called_once()
        else:
            # live_pub & dead_relay both skip send_quit and wait_futures.
            assert quits == [] and waited == []
            for pm in pools_n:
                pm._processes[0].terminate.assert_called_once()

    # Shared teardown budget caps cumulative send_quit + wait_futures to _RELAY_QUIT_SHUTDOWN_TIMEOUT_S.
    clock = [100.0]
    budget_quits: list[tuple[int, int | None]] = []
    budget_pools = []
    budget_futs = [Future(), Future(), Future()]
    for _ in range(3):
        pm = MagicMock()
        pm._processes = {0: _mock_proc()}
        pm.submit.return_value = budget_futs[len(budget_pools)]
        budget_pools.append(pm)

    def _slow_send_quit(wid: int, *, timeout_ms: int | None = None) -> None:
        budget_quits.append((wid, timeout_ms))
        clock[0] += 3.0

    r_budget = SimpleNamespace(
        shm_name="/fake_b",
        proxy_queues=[SimpleNamespace(address=addr)] * 3,
        send_quit=_slow_send_quit,
        close=MagicMock(),
        is_child_dead=MagicMock(return_value=None),
        mark_lane_faulted=MagicMock(),
    )
    budget_wait_timeouts: list[float] = []

    def _budget_wait(futs, timeout=None):
        budget_wait_timeouts.append(timeout)
        return set(), set(futs)

    pool_iter = iter(budget_pools)
    with monkeypatch.context() as mp:
        mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", "1")
        mp.setattr(wm, "mpi_rank", lambda: 0)
        mp.setattr(wm, "mpi_comm", lambda: comm)
        mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
        mp.setattr(relay_mod, "ShmPostprocRelay", MagicMock(return_value=r_budget))
        mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
        mp.setattr(wm, "ProcessPoolExecutor", lambda max_workers=1, **_kw: next(pool_iter))
        mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
        mp.setattr(wm, "wait_futures", _budget_wait)
        mp.setattr(wm.time, "monotonic", lambda: clock[0])
        wm.worker_main(
            worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
            log_level="info",
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=3),
            worker_cls=_DummyWorker,
        )
    # Lane 0 gets 5000ms, lane 1 gets 2000ms, lane 2 is skipped once deadline elapses.
    assert budget_quits == [(0, 5000), (1, 2000)]
    assert budget_wait_timeouts == [0.0]
    for pm in budget_pools:
        pm._processes[0].terminate.assert_called_once()

    # Default-OFF normal shutdown calls q.put(None) on FusedIpcQueue without relay.
    fused_off = [SimpleNamespace(address=addr, put=MagicMock(return_value=None)) for _ in range(2)]
    pool_off = MagicMock()
    with monkeypatch.context() as mp:
        mp.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
        mp.setattr(wm, "mpi_rank", lambda: 0)
        mp.setattr(wm, "mpi_comm", lambda: comm)
        mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
        mp.setattr(wm, "FusedIpcQueue", MagicMock(side_effect=fused_off))
        mp.setattr(wm, "IpcQueue", lambda *_, **__: ipc)
        mp.setattr(wm, "ProcessPoolExecutor", MagicMock(return_value=pool_off))
        mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
        wm.worker_main(
            worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
            log_level="info",
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
            worker_cls=_DummyWorker,
        )
    for fq in fused_off:
        fq.put.assert_called_once_with(None)

    # Sticky worker._fatal_error stops GenerationRequest submission in worker_main.
    from tensorrt_llm.executor.request import GenerationRequest

    submitted: list[object] = []
    fake_gen_req = object.__new__(GenerationRequest)
    req_iter = iter([fake_gen_req, None])
    req_ipc = SimpleNamespace(
        address=addr, notify_with_retry=lambda _: True, get=lambda: next(req_iter)
    )
    with monkeypatch.context() as mp:
        mp.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
        mp.setattr(wm, "mpi_rank", lambda: 0)
        mp.setattr(wm, "mpi_comm", lambda: comm)
        mp.setattr(wm, "set_mpi_session_cpp", lambda _: None)
        mp.setattr(
            wm,
            "FusedIpcQueue",
            MagicMock(return_value=SimpleNamespace(address=addr, put=MagicMock())),
        )
        mp.setattr(wm, "IpcQueue", lambda *_, **__: req_ipc)
        mp.setattr(wm, "ProcessPoolExecutor", MagicMock())
        mp.setattr(wm, "get_zmq_wire_mode", lambda: "off")
        with pytest.raises(RuntimeError, match="sticky fatal"):
            wm.worker_main(
                worker_queues=WorkerCommIpcAddrs(addr, addr, addr),
                log_level="info",
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                worker_cls=lambda **kw: _DummyWorker(
                    fatal_err=RuntimeError("sticky fatal"), submitted=submitted, **kw
                ),
            )
    assert submitted == []

    # RPC/Ray worker warns (never crashes) when TRTLLM_SHM_POSTPROC_RELAY is enabled or malformed.
    from tensorrt_llm.executor import rpc_worker_mixin as rpc_m

    for raw_val in ("1", "invalid_rpc_val"):
        warns: list[str] = []
        with monkeypatch.context() as mp:
            mp.setenv("TRTLLM_SHM_POSTPROC_RELAY", raw_val)
            mp.setattr(rpc_m.logger, "warning", warns.append)
            stub = SimpleNamespace(
                postproc_config=PostprocWorkerConfig(num_postprocess_workers=1),
                _postproc_collector_stop=SimpleNamespace(
                    clear=lambda: (_ for _ in ()).throw(StopIteration("stop after warning"))
                ),
            )
            with pytest.raises(StopIteration):
                RpcWorkerMixin.init_postproc_workers(stub)  # type: ignore[arg-type]
        assert any("TRTLLM_SHM_POSTPROC_RELAY" in m for m in warns)

    # GenerationExecutorProxy ignores bad capacity when relay is OFF, validates when ON,
    # and warns when relay is ON with TLLM_ENGINE_PROTO_MODE != 'off'.
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_m

    def _run_proxy_init(env_overrides: dict[str, str], wire_mode: str) -> list[str]:
        proxy_warns: list[str] = []
        llm_args = SimpleNamespace(
            env_overrides=env_overrides,
            max_seq_len=None,
            parallel_config=None,
            enable_iter_perf_stats=False,
            garbage_collection_gen0_threshold=None,
            num_serve_frontends=1,
        )
        with monkeypatch.context() as mp:
            mp.delenv("TRTLLM_SHM_POSTPROC_RELAY", raising=False)
            mp.delenv("TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB", raising=False)
            mp.setattr(proxy_m, "get_zmq_wire_mode", lambda: wire_mode)
            mp.setattr(proxy_m.logger, "warning", proxy_warns.append)
            mp.setattr(
                proxy_m.GenerationExecutorProxy,
                "_setup_queues",
                lambda self: (_ for _ in ()).throw(StopIteration("past relay env check")),
            )
            with pytest.raises(StopIteration):
                proxy_m.GenerationExecutorProxy(
                    worker_kwargs={"llm_args": llm_args},
                    model_world_size=1,
                    mpi_session=SimpleNamespace(submit=MagicMock()),
                    postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
                )
        return proxy_warns

    assert (
        _run_proxy_init(
            {"TRTLLM_SHM_POSTPROC_RELAY": "0", "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB": "bad"},
            "off",
        )
        == []
    )
    with pytest.raises(ValueError, match="TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"):
        _run_proxy_init(
            {"TRTLLM_SHM_POSTPROC_RELAY": "1", "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB": "bad"},
            "off",
        )
    wire_warns = _run_proxy_init(
        {"TRTLLM_SHM_POSTPROC_RELAY": "1"},
        "zmq_serve_engine",
    )
    assert any("TLLM_ENGINE_PROTO_MODE" in m for m in wire_warns)
