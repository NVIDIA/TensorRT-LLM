# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and concurrency tests for the lock-free direct gRPC ring bridge."""

from __future__ import annotations

import gc
import importlib
import sys
import threading
import time
from collections.abc import Sequence
from types import ModuleType
from typing import overload

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def ring_mod() -> ModuleType:
    absent = (
        "tensorrt_llm",
        "tensorrt_llm.bindings",
        "tensorrt_llm.bindings.internal",
        "tensorrt_llm.bindings.internal._direct_ring",
        "direct_ring_standalone",
    )
    loaded_svc = sys.modules.get("direct_engine_service_standalone")
    if loaded_svc is not None and hasattr(loaded_svc, "RingBridge"):
        return loaded_svc
    for mod in ("tensorrt_llm.bindings.internal._direct_ring", "direct_ring_standalone"):
        try:
            return importlib.import_module(mod)
        except ModuleNotFoundError as exc:
            if exc.name not in absent:
                raise
    try:
        import tensorrt_llm.bindings  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in absent:
            raise
        pytest.skip("neither tensorrt_llm.bindings nor direct_ring_standalone imports")
        raise AssertionError("unreachable")
    pytest.fail("tensorrt_llm.bindings imports but has no internal._direct_ring")
    raise AssertionError("unreachable")


def test_layout_constants_and_invalid_parameters(ring_mod: ModuleType) -> None:
    m = ring_mod
    assert (m.FRAME_ROW_ALIGN, m.FRAME_ROW_SIZE, m.INLINE_TOKEN_CAPACITY) == (64, 64, 8)
    assert (m.NO_REPLACE_FROM, m.NO_STOP_INDEX) == (0xFFFFFFFF, -1)
    assert (
        m.ROW_FLAG_NONE,
        m.ROW_FLAG_FIRST_ROW,
        m.ROW_FLAG_SEQ_FINAL,
        m.ROW_FLAG_REQUEST_DONE,
        m.ROW_FLAG_HAS_EXTRA,
        m.ROW_FLAG_HAS_LOGPROBS,
        m.ROW_FLAG_OMIT_FIRST_LOGPROB,
        m.ROW_FLAG_HAS_CUM_LOGPROB,
    ) == (0, 1, 2, 4, 8, 16, 32, 64)
    for bad in (0, 1, 3, 1 << 21):
        with pytest.raises(ValueError):
            m.RingBridge(bad)
    bad_outbox_args = (
        (0, 64, 128),
        (1, 64, 128),
        (3, 64, 128),
        (1 << 21, 64, 128),
        (4, 0, 128),
        (4, 128, 128),
        (4, 129, 128),
        (4, 32, 64),
        (4, 32, 63),
    )
    for args in bad_outbox_args:
        with pytest.raises(ValueError):
            m.SessionOutbox(*args)
    edge = m.SessionOutbox(4, 64, 65)
    assert edge.push_step_rows([m.StepRow(1, [7])]) == (1, m.PushStatus.OK)
    st = edge.stats()
    assert (st.pending_bytes, st.backpressure, st.slow_consumer_tripped) == (
        64,
        m.BackpressureLevel.SOFT_OVERLOADED,
        False,
    )


def test_ingress_fifo_zero_copy_full_and_close(ring_mod: ModuleType) -> None:
    rb, k, st = ring_mod.RingBridge(4), ring_mod.IngressKind, ring_mod.PushStatus
    raw = b"\x00\xffmeta\x7f"
    assert rb.push_ingress(k.SUBMIT, 10, 0, [11, -22, 33, 44], 128, raw) == st.OK
    assert rb.push_ingress(k.CANCEL, 10, 0, aux=7) == st.OK
    assert rb.push_ingress(k.SUBMIT, 10, 0, [55], 64, b"resubmit") == st.OK
    assert rb.push_ingress(k.RELEASE, 20, 0, aux=999) == st.OK
    assert rb.push_ingress(k.SUBMIT, 20, 1, [3]) == st.FULL

    first_batch = rb.drain_ingress(3)
    assert [it.kind for it in first_batch] == [k.SUBMIT, k.CANCEL, k.SUBMIT]
    it0, it1, it2 = first_batch
    view = it0.prompt_tokens
    assert (it0.session_id, it0.handle, it0.aux, it0.payload) == (10, 0, 128, raw)
    assert (it1.session_id, it1.handle, it1.aux) == (10, 0, 7)
    assert (it2.session_id, it2.handle, it2.aux, it2.payload) == (10, 0, 64, b"resubmit")
    assert it2.prompt_tokens.tolist() == [55]
    assert isinstance(view, np.ndarray) and view.dtype == np.int32 and not view.flags.writeable
    assert view.base is not None and view.ctypes.data == it0.prompt_tokens.ctypes.data

    rb.close()
    assert rb.is_closed and not rb.is_drained
    assert rb.push_ingress(k.SUBMIT, 30, 0, [9]) == st.CLOSED
    tail = rb.drain_ingress(10**9)
    assert len(tail) == 1 and rb.is_drained
    assert (tail[0].kind, tail[0].session_id, tail[0].aux) == (k.RELEASE, 20, 999)
    ep = tail[0].prompt_tokens
    assert ep.tolist() == [] and not ep.flags.writeable

    del it0, it1, it2, first_batch, tail, rb
    gc.collect()
    assert view.tolist() == [11, -22, 33, 44]


@pytest.mark.parametrize("n_tok", [0, 8, 9])
@pytest.mark.parametrize(
    "row_extra", [b"", b"\x01\x00\xfe\xff" * 8], ids=["no_extra", "with_extra"]
)
def test_egress_inline_overflow_and_row_extra(
    ring_mod: ModuleType, n_tok: int, row_extra: bytes
) -> None:
    m = ring_mod
    ob = m.SessionOutbox(8, 4096, 16384)
    toks = [i - 10 for i in range(n_tok)]
    base_flags = m.ROW_FLAG_FIRST_ROW | m.ROW_FLAG_SEQ_FINAL
    spec = m.StepRow(
        handle=42,
        tokens=toks,
        finish_reason=2,
        seq=3,
        row_flags=base_flags,
        row_extra=row_extra,
        replace_from=0,
        stop_index=4,
    )
    assert ob.push_step_rows([spec], step_seq=5) == (1, m.PushStatus.OK)
    exp_bytes = 64 + (n_tok * 4 if n_tok > 8 else 0) + len(row_extra)
    exp_flags = base_flags | (m.ROW_FLAG_HAS_EXTRA if row_extra else 0)

    drained = ob.drain_egress(8)
    assert len(drained) == 1
    row = drained[0]
    assert (
        row.handle,
        row.seq,
        row.step_seq,
        row.tokens,
        row.finish_reason,
        row.row_flags,
        row.replace_from,
        row.stop_index,
        row.row_extra,
        row.accounted_bytes,
    ) == (42, 3, 5, toks, 2, exp_flags, 0, 4, row_extra, exp_bytes)

    mid = ob.stats()
    assert (mid.pending_count, mid.pending_bytes) == (0, exp_bytes)
    assert ob.ack_bytes(0)
    assert not ob.ack_bytes(exp_bytes + 1)
    assert ob.stats().pending_bytes == exp_bytes
    assert ob.ack_bytes(exp_bytes)
    assert not ob.ack_bytes(exp_bytes)
    end = ob.stats()
    assert (end.pending_bytes, end.pending_count, end.backpressure) == (
        0,
        0,
        m.BackpressureLevel.NORMAL,
    )


def test_oversized_row_too_large_and_watermarks_with_ack(ring_mod: ModuleType) -> None:
    m, st, bp = ring_mod, ring_mod.PushStatus, ring_mod.BackpressureLevel
    for oversized in (
        m.StepRow(1, [1], row_extra=b"x" * 64),
        m.StepRow(2, list(range(16))),
        m.StepRow(3, list(range(17))),
    ):
        box = m.SessionOutbox(4, 64, 128)
        assert box.push_step_rows([oversized]) == (0, st.TOO_LARGE)
        s = box.stats()
        assert (s.pending_bytes, s.pending_count, s.slow_consumer_tripped) == (0, 0, False)
    for fits in (m.StepRow(4, [1], row_extra=b"x" * 63), m.StepRow(5, list(range(15)))):
        box = m.SessionOutbox(4, 64, 128)
        assert box.push_step_rows([fits]) == (1, st.OK)
        assert not box.stats().slow_consumer_tripped
    mid_box = m.SessionOutbox(4, 64, 128)
    assert mid_box.push_step_rows([m.StepRow(1, [1]), m.StepRow(2, list(range(16)))]) == (
        1,
        st.TOO_LARGE,
    )
    assert not mid_box.stats().slow_consumer_tripped
    with pytest.raises(ValueError):
        mid_box.push_step_rows([None])

    slow, fast = m.SessionOutbox(4, 192, 320), m.SessionOutbox(4, 192, 320)
    assert slow.push_step_rows([m.StepRow(1, [1], row_extra=b"a" * 64)]) == (1, st.OK)
    assert slow.stats().backpressure == bp.NORMAL
    assert slow.push_step_rows([m.StepRow(2, [2], row_extra=b"b" * 64)]) == (1, st.OK)
    s = slow.stats()
    assert (s.pending_bytes, s.backpressure, s.slow_consumer_tripped) == (
        256,
        bp.SOFT_OVERLOADED,
        False,
    )
    # Draining pops from the ring without releasing pending_bytes until ack_bytes().
    popped1 = slow.drain_egress(1)
    assert len(popped1) == 1 and popped1[0].accounted_bytes == 128
    assert (slow.stats().pending_count, slow.stats().pending_bytes) == (1, 256)
    assert slow.push_step_rows([m.StepRow(3, [3])]) == (1, st.OK)
    s = slow.stats()
    assert (s.pending_bytes, s.backpressure, s.slow_consumer_tripped) == (
        320,
        bp.HARD_SLOW_CONSUMER,
        True,
    )
    assert slow.push_step_rows([m.StepRow(4, [4])]) == (0, st.BACKPRESSURE_HARD)
    assert fast.push_step_rows([m.StepRow(9, [9], finish_reason=1, row_extra=b"ok")]) == (1, st.OK)
    fast_rows = fast.drain_egress(10**9)
    assert len(fast_rows) == 1 and fast.ack_bytes(fast_rows[0].accounted_bytes)
    assert fast.stats().pending_bytes == 0 and not fast.stats().slow_consumer_tripped

    rest = slow.drain_egress(10**9)
    assert len(rest) == 2 and slow.stats().pending_bytes == 320
    assert slow.ack_bytes(popped1[0].accounted_bytes)
    assert (slow.stats().pending_bytes, slow.stats().backpressure) == (192, bp.SOFT_OVERLOADED)
    assert slow.ack_bytes(sum(r.accounted_bytes for r in rest))
    assert (slow.stats().pending_bytes, slow.stats().slow_consumer_tripped) == (0, True)

    assert slow.push_step_rows([m.StepRow(i, [i]) for i in range(5)]) == (4, st.FULL)
    slow.close()
    assert slow.is_closed and not slow.is_drained and slow.stats().closed
    assert slow.push_step_rows([]) == (0, st.CLOSED)
    assert slow.push_step_rows([m.StepRow(99, [1])]) == (0, st.CLOSED)
    closed_rows = slow.drain_egress(10**9)
    assert len(closed_rows) == 4 and slow.is_drained and slow.stats().drained
    assert slow.ack_bytes(sum(r.accounted_bytes for r in closed_rows))
    assert slow.stats().pending_bytes == 0


def test_mpsc_and_spsc_multithreaded_stress(ring_mod: ModuleType) -> None:
    m, k, st = ring_mod, ring_mod.IngressKind, ring_mod.PushStatus
    rb, ob = m.RingBridge(64), m.SessionOutbox(32, 1 << 20, 4 << 20)
    per_prod: list[list[tuple[object, int, int, bytes]]] = [[] for _ in range(4)]
    raw_ingress = 0
    recvd: list[int] = []
    errs: list[BaseException] = []
    stop = threading.Event()
    kinds = (k.SUBMIT, k.CANCEL, k.RELEASE)

    def mk(i: int) -> tuple[list[int], bytes]:
        return [i + j for j in range(12 if i % 5 == 0 else (i % 8) + 1)], (
            f"extra-{i}".encode() if i % 4 == 0 else b""
        )

    def prod(tid: int) -> None:
        try:
            for i in range(300):
                kd, pl = kinds[i % 3], f"{tid}:{i}".encode()
                pt = [tid, i] if kd == k.SUBMIT else []
                while not stop.is_set() and rb.push_ingress(kd, tid, i, pt, i, pl) == st.FULL:
                    time.sleep(0.0001)
        except BaseException as exc:
            errs.append(exc)
            stop.set()

    def cons() -> None:
        try:
            while len(recvd) < 1500 and not stop.is_set():
                batch = ob.drain_egress(32)
                batch_bytes = 0
                for row in batch:
                    h = row.handle
                    exp_toks, exp_extra = mk(h)
                    exp_flags = m.ROW_FLAG_FIRST_ROW | (m.ROW_FLAG_HAS_EXTRA if exp_extra else 0)
                    assert (
                        row.tokens,
                        row.seq,
                        row.step_seq,
                        row.finish_reason,
                        row.row_flags,
                        row.row_extra,
                    ) == (exp_toks, h % 4, h, int(h == 1499), exp_flags, exp_extra)
                    batch_bytes += row.accounted_bytes
                    recvd.append(h)
                if batch_bytes:
                    assert ob.ack_bytes(batch_bytes)
                else:
                    time.sleep(0.0001)
        except BaseException as exc:
            errs.append(exc)
            stop.set()

    workers = [threading.Thread(target=prod, args=(t,), daemon=True) for t in range(4)]
    workers.append(threading.Thread(target=cons, daemon=True))
    for t in workers:
        t.start()
    try:
        deadline = time.monotonic() + 15.0
        for i in range(1500):
            toks, extra = mk(i)
            spec = m.StepRow(
                i,
                toks,
                finish_reason=int(i == 1499),
                seq=i % 4,
                row_flags=m.ROW_FLAG_FIRST_ROW,
                row_extra=extra,
            )
            while ob.push_step_rows([spec], step_seq=i)[1] != st.OK:
                assert time.monotonic() < deadline and not errs
                time.sleep(0.0001)
        while raw_ingress < 1200 or len(recvd) < 1500:
            assert time.monotonic() < deadline and not errs
            batch = rb.drain_ingress(64)
            for item in batch:
                raw_ingress += 1
                if item.kind == k.SUBMIT:
                    assert item.prompt_tokens.tolist() == [item.session_id, item.handle]
                else:
                    assert item.prompt_tokens.tolist() == []
                per_prod[item.session_id].append((item.kind, item.handle, item.aux, item.payload))
            if not batch:
                time.sleep(0.0001)
    finally:
        stop.set()
        for t in workers:
            t.join(timeout=10.0)

    e = ob.stats()
    assert not errs and all(not t.is_alive() for t in workers)
    assert raw_ingress == 1200 and recvd == list(range(1500))
    for tid in range(4):
        expected = [(kinds[i % 3], i, i, f"{tid}:{i}".encode()) for i in range(300)]
        assert per_prod[tid] == expected
    assert (e.pending_bytes, e.pending_count) == (0, 0)


def test_close_fence_multithreaded_no_lost_ok_items(ring_mod: ModuleType) -> None:
    m, k, st = ring_mod, ring_mod.IngressKind, ring_mod.PushStatus
    total_mpsc_ok = 0
    for trial in range(30):
        rb = m.RingBridge(32)
        ok_items: list[list[tuple[int, int]]] = [[] for _ in range(8)]
        errs: list[BaseException] = []
        go = threading.Barrier(9)

        def push_worker(tid: int) -> None:
            try:
                go.wait(timeout=5.0)
                for i in range(200):
                    rc = rb.push_ingress(k.SUBMIT, tid, i, [tid, i], i)
                    if rc == st.OK:
                        ok_items[tid].append((tid, i))
                    elif rc == st.CLOSED:
                        break
                    else:
                        assert rc == st.FULL
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=push_worker, args=(t,), daemon=True) for t in range(8)]
        for t in threads:
            t.start()
        go.wait(timeout=5.0)
        drained: list[tuple[int, int]] = []
        pre_target = trial % 4
        deadline = time.monotonic() + 10.0
        while len(drained) < pre_target:
            assert time.monotonic() < deadline
            batch = rb.drain_ingress(8)
            drained.extend((it.session_id, it.handle) for it in batch)
            if not batch:
                time.sleep(0.0001)
        rb.close()
        while not rb.is_drained:
            assert time.monotonic() < deadline
            batch = rb.drain_ingress(64)
            drained.extend((it.session_id, it.handle) for it in batch)
            if not batch:
                time.sleep(0.0001)
        for t in threads:
            t.join(timeout=5.0)
        assert not errs and all(not t.is_alive() for t in threads)
        expected = [pair for sub in ok_items for pair in sub]
        assert len(drained) == len(expected) and set(drained) == set(expected)
        total_mpsc_ok += len(drained)
    assert total_mpsc_ok > 0

    total_spsc_ok = 0
    for trial in range(30):
        ob = m.SessionOutbox(32, 4096, 16384)
        ok_handles: list[int] = []
        errs_e: list[BaseException] = []
        go_e = threading.Barrier(2)

        def egress_prod() -> None:
            try:
                go_e.wait(timeout=5.0)
                for i in range(400):
                    pushed, rc = ob.push_step_rows([m.StepRow(i, [i], row_extra=b"x" * 16)], i)
                    if rc == st.OK:
                        assert pushed == 1
                        ok_handles.append(i)
                    elif rc == st.CLOSED:
                        assert pushed == 0
                        break
                    else:
                        assert rc in (st.FULL, st.BACKPRESSURE_HARD)
            except BaseException as exc:
                errs_e.append(exc)

        t_prod = threading.Thread(target=egress_prod, daemon=True)
        t_prod.start()
        go_e.wait(timeout=5.0)
        got_handles: list[int] = []
        pre_target_e = trial % 4
        deadline_e = time.monotonic() + 10.0
        while len(got_handles) < pre_target_e:
            assert time.monotonic() < deadline_e
            batch_e = ob.drain_egress(4)
            for row in batch_e:
                got_handles.append(row.handle)
                assert ob.ack_bytes(row.accounted_bytes)
            if not batch_e:
                time.sleep(0.0001)
        ob.close()
        while not ob.is_drained:
            assert time.monotonic() < deadline_e
            batch_e = ob.drain_egress(32)
            for row in batch_e:
                got_handles.append(row.handle)
                assert ob.ack_bytes(row.accounted_bytes)
            if not batch_e:
                time.sleep(0.0001)
        t_prod.join(timeout=5.0)
        assert not errs_e and not t_prod.is_alive()
        assert got_handles == ok_handles
        assert ob.stats().pending_bytes == 0 and ob.stats().pending_count == 0
        total_spsc_ok += len(got_handles)
    assert total_spsc_ok > 0


def test_push_step_rows_retains_python_references(ring_mod: ModuleType) -> None:
    """Verify Sequence inputs and concurrent list.clear() do not cause UAF."""
    m, st = ring_mod, ring_mod.PushStatus

    class _LazyRowSeq(Sequence[object]):
        def __init__(self, count: int) -> None:
            self._count = count

        def __len__(self) -> int:
            return self._count

        @overload
        def __getitem__(self, idx: int) -> object: ...

        @overload
        def __getitem__(self, idx: slice) -> Sequence[object]: ...

        def __getitem__(self, idx: int | slice) -> object | Sequence[object]:
            if isinstance(idx, slice):
                return [self[i] for i in range(*idx.indices(self._count))]
            if idx < 0:
                idx += self._count
            if not (0 <= idx < self._count):
                raise IndexError(idx)
            return m.StepRow(
                idx + 1,
                list(range(idx, idx + 12)),
                row_extra=f"seq-row-{idx:04d}".encode() * 4,
            )

    ob = m.SessionOutbox(64, 1 << 20, 4 << 20)
    with pytest.raises(TypeError):
        ob.push_step_rows("not-a-row-seq")
    with pytest.raises(TypeError):
        ob.push_step_rows(b"bytes-not-rows")
    with pytest.raises(TypeError):
        ob.push_step_rows([123])

    assert ob.push_step_rows(_LazyRowSeq(16), 5) == (16, st.OK)
    drained = ob.drain_egress(64)
    assert len(drained) == 16
    for idx, row in enumerate(drained):
        assert row.handle == idx + 1
        assert row.tokens == list(range(idx, idx + 12))
        assert row.row_extra == f"seq-row-{idx:04d}".encode() * 4
        assert ob.ack_bytes(row.accounted_bytes)

    # Concurrent list mutation after push_step_rows releases the GIL.
    ob_mt = m.SessionOutbox(512, 1 << 22, 1 << 24)
    for round_idx in range(20):
        batch = [
            m.StepRow(
                i + 1,
                list(range(i, i + 12)),
                row_extra=f"r{round_idx:02d}-i{i:03d}".encode() * 4,
            )
            for i in range(128)
        ]
        mutator = threading.Thread(target=batch.clear, daemon=True)
        mutator.start()
        pushed, rc = ob_mt.push_step_rows(batch, round_idx)
        mutator.join(timeout=5.0)
        assert rc == st.OK
        rows = ob_mt.drain_egress(512)
        assert len(rows) == pushed
        for i, row in enumerate(rows):
            assert row.handle == i + 1
            assert row.tokens == list(range(i, i + 12))
            assert row.row_extra == f"r{round_idx:02d}-i{i:03d}".encode() * 4
            assert ob_mt.ack_bytes(row.accounted_bytes)


def test_pr0b_followups_empty_extra_flag_and_row_sidecar(ring_mod: ModuleType) -> None:
    """Regression coverage for PR-0b K2 (HAS_EXTRA cleared on empty) and K5 (RowSidecar)."""
    m, st = ring_mod, ring_mod.PushStatus
    assert (m.FRAME_ROW_SIZE, m.FRAME_ROW_ALIGN) == (64, 64)

    ob = m.SessionOutbox(16, 1 << 16, 1 << 18)
    # K2: passing ROW_FLAG_HAS_EXTRA with empty row_extra must clear the bit.
    row_empty_extra = m.StepRow(
        handle=11,
        tokens=[101, 102],
        finish_reason=0,
        seq=0,
        row_flags=m.ROW_FLAG_FIRST_ROW | m.ROW_FLAG_HAS_EXTRA,
        row_extra=b"",
    )
    # K5: sidecar populates cum_logprob/logprobs/decoding_iter/cached_tokens without growing FrameRow.
    row_sidecar = m.StepRow(
        handle=12,
        tokens=[201, 202],
        finish_reason=1,
        seq=0,
        row_flags=m.ROW_FLAG_SEQ_FINAL | m.ROW_FLAG_REQUEST_DONE,
        cum_logprob=-1.25,
        decoding_iter=7,
        cached_tokens=64,
        avg_decoded_tokens_per_iter=1.5,
        lp_sampled=[-0.5, -0.75],
        lp_rank=[1, 2],
        lp_topk_offsets=[0, 1, 2],
        lp_topk_ids=[201, 202],
        lp_topk_logprobs=[-0.5, -0.75],
    )
    assert ob.push_step_rows([row_empty_extra, row_sidecar], step_seq=9) == (2, st.OK)
    drained = ob.drain_egress(8)
    assert len(drained) == 2

    d0, d1 = drained
    assert (d0.row_flags & m.ROW_FLAG_HAS_EXTRA) == 0
    assert (d0.row_flags & m.ROW_FLAG_FIRST_ROW) != 0
    assert d0.accounted_bytes == m.FRAME_ROW_SIZE

    assert (d1.row_flags & m.ROW_FLAG_HAS_CUM_LOGPROB) != 0
    assert (d1.row_flags & m.ROW_FLAG_HAS_LOGPROBS) != 0
    assert d1.accounted_bytes > m.FRAME_ROW_SIZE
    assert ob.ack_bytes(d0.accounted_bytes + d1.accounted_bytes)
    assert ob.stats().pending_bytes == 0
