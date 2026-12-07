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
import secrets
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq

from tensorrt_llm.executor.base_worker import AwaitResponseHelper
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.executor.shm_postproc_relay import (
    RelayLaneFaultError,
    ShmPostprocRelay,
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
    with pytest.raises(ValueError):
        w.push_frame(0, 1, b"x" * cap, 1, 100)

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
        # Concurrent close() must wake a blocked push_frame immediately without crashing
        out_p: list[object] = []
        th = threading.Thread(
            target=lambda: out_p.append(ew.push_frame(0, 1, b"b" * (600 * 1024), 6, 5000))
        )
        th.start()
        time.sleep(0.05)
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
    """Verify E2E, refcounted close, lagged-ack fault isolation, multi-frontend errors, SIGKILL."""
    r1 = ShmPostprocRelay(2, 4, socket_sndhwm=1, lane_stall_timeout_s=3.0)
    c0, c1 = _open_rx(r1.proxy_queues[0].address, "s0"), _open_rx(r1.proxy_queues[1].address, "s1")
    try:
        assert not (Path("/dev/shm") / r1.shm_name.lstrip("/")).exists() and r1.child_pid
        burst = [f"slow_{i}_" + ("x" * 16384) for i in range(40)]
        for i, item in enumerate(burst):
            r1.proxy_queues[0].put([item])
            if i < 10:
                r1.proxy_queues[1].put([f"fast_{i}"])
        r1.proxy_queues[0].put(None)
        r1.proxy_queues[0].close()
        r1.proxy_queues[1].put(None)
        assert _recv(c1, lambda xs: None in xs) == [f"fast_{i}" for i in range(10)] + [None]
        assert _recv(c0, lambda xs: None in xs) == burst + [None] and not r1.faulted_lanes
    finally:
        for obj in (c0, c1, r1):
            obj.close()

    pulls = [ZeroMqQueue(is_server=True, socket_type=zmq.PULL, name=f"fp_{i}") for i in range(2)]
    for p in pulls:
        p.setup_lazily()
    addrs = [p.address for p in pulls]
    r2 = ShmPostprocRelay(2, 4, proxy_result_addrs=addrs, socket_sndhwm=2, lane_stall_timeout_s=0.2)
    rx1 = _open_rx(r2.proxy_queues[1].address, "healthy_1")
    try:
        cid_f1, z32 = namespace_client_id(1, 8), b"z" * 32768
        aborted: list[int] = []
        res = {
            2: object(),
            1: object(),
            cid_f1: SimpleNamespace(_params_transmitted=True, _streaming=False),
        }
        id_map = {2: 102, 1: 101, cid_f1: 108}
        w = SimpleNamespace(
            enable_postprocess_parallel=True,
            postproc_config=SimpleNamespace(num_postprocess_workers=2),
            postproc_queues=r2.proxy_queues,
            frontend_result_queues=None,
            result_queue=None,
            _refused_client_ids=set(),
            _results=res,
            _client_id_to_request_id=id_map,
            _error_queue=None,
            abort_request=aborted.append,
            _pop_result=lambda c: (res.pop(c, None), id_map.pop(c, None)),
        )
        r2.proxy_queues[0].put(
            [SimpleNamespace(rsp=SimpleNamespace(client_id=6, request_id=106), d=z32)]
        )
        for i in range(25):
            c = 2 if i % 2 == 0 else 4
            r2.proxy_queues[0].put(
                [SimpleNamespace(rsp=SimpleNamespace(client_id=c, request_id=100 + c), d=z32)]
            )
            r2.proxy_queues[1].put([f"ok_{i}"])
        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and 0 not in r2.faulted_lanes:
            time.sleep(0.01)
        assert 0 in r2.faulted_lanes and 1 not in r2.faulted_lanes and r2._res.proc.poll() is None
        AwaitResponseHelper(w).handle_for_ipc_batched([ErrorResponse(cid_f1, "x", 108)])
        e0, e1 = pulls[0].get(timeout=5.0), pulls[1].get(timeout=5.0)
        assert {e.client_id for e in e0} == {2, 4, 6} and {e.client_id for e in e1} == {cid_f1}
        assert all(type(e) is ErrorResponse for e in (*e0, *e1)) and aborted == [2] and 1 in res
        with pytest.raises(RelayLaneFaultError, match="lane 0"):
            r2.send_generic(0, "more")
        r2.proxy_queues[1].put(["after_fault"])
        exp_ok = [f"ok_{i}" for i in range(25)] + ["after_fault"]
        assert _recv(rx1, lambda xs: len(xs) >= 26) == exp_ok
        assert not r2.send_quit(0) and r2.send_quit(1) and r2.child_pid is not None
        os.kill(r2.child_pid, signal.SIGKILL)
        r2._res.proc.wait(timeout=5.0)
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            r2.send_generic(1, "after-kill")
    finally:
        for obj in (rx1, r2, *pulls):
            obj.close()
        assert not (Path("/dev/shm") / r2.shm_name.lstrip("/")).exists()


def test_opt_in_default_off_fallback_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relay is default-OFF, falls back on init error, and cleans up pool/relay on failure."""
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
    ipc = SimpleNamespace(address=addr, notify_with_retry=lambda _: True)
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
