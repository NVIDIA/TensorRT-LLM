# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and concurrency tests for the lock-free direct gRPC ring bridge."""

from __future__ import annotations

import gc
import importlib
import threading
import time
from types import ModuleType

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def ring_mod() -> ModuleType:
    for mod in ("tensorrt_llm.bindings.internal._direct_ring", "direct_ring_standalone"):
        try:
            return importlib.import_module(mod)
        except ImportError:
            pass
    pytest.skip("neither _direct_ring nor direct_ring_standalone imports")
    raise AssertionError("unreachable")


def test_layout_and_invalid_parameters(ring_mod: ModuleType) -> None:
    m = ring_mod
    assert (m.FRAME_ROW_ALIGN, m.FRAME_ROW_SIZE, m.INLINE_TOKEN_CAPACITY) == (64, 64, 8)
    for bad in (0, 1, 3, 1 << 21):
        with pytest.raises(ValueError):
            m.RingBridge(bad)
        for a in ((bad, 4, 256, 512), (4, bad, 256, 512)):
            with pytest.raises(ValueError):
                m.SessionOutbox(*a)
    for a in ((4, 4, 0, 512), (4, 4, 1024, 512)):
        with pytest.raises(ValueError):
            m.SessionOutbox(*a)


def test_ingress_zero_copy_kinds_full_and_close(ring_mod: ModuleType) -> None:
    rb, k, st = ring_mod.RingBridge(4), ring_mod.IngressKind, ring_mod.PushStatus
    raw = b"\x00\xffmeta\x7f"
    assert rb.push_ingress(k.SUBMIT, 10, 0, [11, -22, 33, 44], 128, raw) == st.OK
    assert rb.push_ingress(k.CANCEL, 10, 0, aux=7) == st.OK
    assert rb.push_ingress(k.RELEASE, 10, 0, aux=999) == st.OK
    assert rb.push_ingress(k.SUBMIT, 20, 0, [], 16) == st.OK
    assert rb.push_ingress(k.SUBMIT, 20, 1, [3]) == st.FULL
    subs, cans, rels = rb.drain_ingress(3)
    it, view = subs[0], subs[0].prompt_tokens
    assert (len(subs), len(cans), len(rels), cans[0].aux, rels[0].aux) == (1, 1, 1, 7, 999)
    assert isinstance(view, np.ndarray) and view.dtype == np.int32 and not view.flags.writeable
    assert view.base is not None and view.ctypes.data == it.prompt_tokens.ctypes.data
    assert (it.session_id, it.handle, it.aux, it.payload) == (10, 0, 128, raw)
    rb.close()
    assert rb.is_closed and rb.push_ingress(k.SUBMIT, 30, 0, [9]) == st.CLOSED
    rs, rc, rr = rb.drain_ingress(16)
    assert (len(rs), len(rc), len(rr), rs[0].prompt_tokens.tolist()) == (1, 0, 0, [])
    del it, subs, rs, rb
    gc.collect()
    assert view.tolist() == [11, -22, 33, 44]


@pytest.mark.parametrize("n_tok", [0, 1, 8, 9, 37])
@pytest.mark.parametrize("handoff", [b"", b"\x01\x00\xfe\xff" * 8])
def test_egress_inline_overflow_and_arena(ring_mod: ModuleType, n_tok: int, handoff: bytes) -> None:
    ob, inv = ring_mod.SessionOutbox(8, 8, 4096, 16384), ring_mod.INVALID_ARENA_INDEX
    toks = [i - 10 for i in range(n_tok)]
    assert ob.push_step_rows([(42, toks, 2, handoff)], 5) == (1, ring_mod.PushStatus.OK)
    rows = ob.drain_egress(8, auto_release=False)
    h, gtoks, fin, seq, gho, ov_i, ho_i = rows[0]
    assert len(rows) == 1 and (h, gtoks, fin, seq, gho) == (42, toks, 2, 5, handoff)
    assert (ov_i == inv) == (n_tok <= 8) and (ho_i == inv) == (not handoff)
    exp = (n_tok * 4 if n_tok > 8 else 0) + len(handoff)
    mid = ob.stats()
    assert (mid.pending_count, mid.pending_bytes, mid.arena_bytes) == (0, exp, exp)
    for idx in (ov_i, ho_i):
        if idx != inv:
            assert ob.release_arena_slot(idx) and not ob.release_arena_slot(idx)
    e = ob.stats()
    assert not ob.release_arena_slot(9999) and (e.pending_bytes, e.arena_in_use) == (0, 0)
    assert (e.arena_bytes, e.backpressure) == (0, ring_mod.BackpressureLevel.NORMAL)


def test_watermarks_backpressure_and_isolation(ring_mod: ModuleType) -> None:
    st, bp = ring_mod.PushStatus, ring_mod.BackpressureLevel
    slow, fast = ring_mod.SessionOutbox(4, 2, 192, 320), ring_mod.SessionOutbox(4, 4, 192, 320)
    assert slow.push_step_rows([(1, [1], 0, b"a" * 64)]) == (1, st.OK)
    assert slow.stats().backpressure == bp.NORMAL
    assert slow.push_step_rows([(2, [2], 0, b"b" * 64)]) == (1, st.OK)
    s2 = slow.stats()
    assert (s2.backpressure, s2.slow_consumer_tripped) == (bp.SOFT_OVERLOADED, False)
    assert slow.push_step_rows([(3, [3], 0, b"c" * 64)]) == (0, st.ARENA_FULL)
    assert slow.push_step_rows([(4, [4], 0, b"")]) == (1, st.OK)
    s4 = slow.stats()
    assert (s4.backpressure, s4.slow_consumer_tripped) == (bp.HARD_SLOW_CONSUMER, True)
    assert slow.push_step_rows([(5, [5], 0, b"")]) == (0, st.BACKPRESSURE_HARD)
    assert fast.push_step_rows([(9, [9], 1, b"ok")]) == (1, st.OK)
    assert len(fast.drain_egress(4)) == 1 and fast.stats().pending_bytes == 0
    assert len(slow.drain_egress(8)) == 3 and slow.stats().pending_bytes == 0
    assert slow.push_step_rows([(i, [i], 0, b"") for i in range(5)]) == (4, st.FULL)
    slow.close()
    assert slow.stats().closed and slow.push_step_rows([(99, [1], 0, b"")]) == (0, st.CLOSED)


def test_mpsc_and_spsc_multithreaded_stress(ring_mod: ModuleType) -> None:
    rb, k, st = ring_mod.RingBridge(64), ring_mod.IngressKind, ring_mod.PushStatus
    seen: set[tuple[int, int]] = set()
    recvd: list[int] = []
    other, ob, stop = 0, ring_mod.SessionOutbox(32, 32, 1 << 20, 4 << 20), threading.Event()

    def prod(tid: int) -> None:
        for i in range(300):
            kd, pl = (k.SUBMIT, k.CANCEL, k.RELEASE)[i % 3], f"{tid}:{i}".encode()
            pt = [tid, i] if kd == k.SUBMIT else []
            while not stop.is_set() and rb.push_ingress(kd, tid, i, pt, i, pl) == st.FULL:
                time.sleep(0.0001)

    def cons() -> None:
        while len(recvd) < 1500 and not stop.is_set():
            for h, toks, _fin, seq, ho, _ov, _hi in ob.drain_egress(32, auto_release=True):
                exp = [h + j for j in range(12 if h % 5 == 0 else (h % 8) + 1)]
                assert (toks, seq, ho) == (exp, h, f"h{h}".encode() if h % 4 == 0 else b"")
                recvd.append(h)
            time.sleep(0.0001)

    workers = [threading.Thread(target=prod, args=(t,)) for t in range(4)]
    workers.append(threading.Thread(target=cons))
    for t in workers:
        t.start()
    try:
        for i in range(1500):
            toks = [i + j for j in range(12 if i % 5 == 0 else (i % 8) + 1)]
            row = [(i, toks, int(i == 1499), f"h{i}".encode() if i % 4 == 0 else b"")]
            while ob.push_step_rows(row, i)[1] != st.OK:
                time.sleep(0.0001)
        deadline = time.monotonic() + 15.0
        while len(seen) + other < 1200:
            assert time.monotonic() < deadline
            subs, cans, rels = rb.drain_ingress(64)
            for s in subs:
                assert s.prompt_tokens.tolist() == [s.session_id, s.handle]
                assert s.payload == f"{s.session_id}:{s.handle}".encode()
                seen.add((s.session_id, s.handle))
            other += len(cans) + len(rels)
            if not (subs or cans or rels):
                time.sleep(0.0001)
    finally:
        stop.set()
        for t in workers:
            t.join(timeout=10.0)
    e = ob.stats()
    assert all(not t.is_alive() for t in workers) and recvd == list(range(1500))
    assert (e.pending_bytes, e.arena_bytes, e.arena_in_use) == (0, 0, 0)
