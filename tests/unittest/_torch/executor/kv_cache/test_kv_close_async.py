# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous cache release (TRTLLM_KV_CLOSE_ASYNC, default off; "1" exact, "2" order-only sub-knob).

1. _AsyncCloser: FIFO release order on its own thread, join hands the closed items back in order, a failed close is
   re-raised at the owner's next join, wait_idle (other threads) waits without consuming, a stuck close is reported;
2. the instance barrier: every plain method settles first, the release path and the settle machinery do not,
   properties / static / class methods stay untouched, and later class-level patches (NVTX / MC_RANGE probes) still
   apply;
3. the factory: off by default, draft managers skipped, bad values refused, and refused (closes stay synchronous) when
   caches can carry a Python priority callback, with KV pool rebalance, or for linear attention;
4. EXACTNESS on a real KVCacheManagerV2: a scripted agentic workload (prefix reuse, early-freed index slots, frees
   interleaved with admissions) leaves the SAME trace -- matched tokens, IndexMapper slots, page indices, pool
   statistics after every call -- with the knob off and on (also with every close slowed so it is still running at
   the next call); a mock FAIL (a settle that does not wait) changes the trace and the comparison catches it.
"""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm


# ---------------------------------------------------------------------------------------------------------------------
# 1. the closer
# ---------------------------------------------------------------------------------------------------------------------
class _FakeCache:
    def __init__(self, name, log, delay=0.0, fail=False):
        self.name, self.log, self.delay, self.fail = name, log, delay, fail

    def discard_pending_stats(self):
        self.log.append(("discard", self.name, threading.get_ident()))

    def close(self):
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise ValueError(f"boom {self.name}")
        self.log.append(("close", self.name, threading.get_ident()))


def test_closer_fifo_join_returns_items_in_release_order():
    log = []
    closer = kvm._AsyncCloser("t")
    try:
        caches = [_FakeCache(i, log, delay=0.002) for i in range(5)]
        for i, cache in enumerate(caches):
            closer.submit(i, cache, "remove" if i % 2 else "early", discard_stats=(i != 3))
        assert closer.pending()
        done = closer.join("test")
        assert [d[0] for d in done] == [0, 1, 2, 3, 4]
        assert [d[2] for d in done] == ["early", "remove", "early", "remove", "early"]
        ops = [(op, name) for op, name, _ in log]
        expected = []
        for i in range(5):
            if i != 3:
                expected.append(("discard", i))
            expected.append(("close", i))
        assert ops == expected
        assert {tid for _, _, tid in log} == {closer._thread.ident}
        assert not closer.pending()
        assert closer.join("again") == []
        assert closer.stats["submitted"] == closer.stats["closed"] == 5
    finally:
        closer.stop()


def test_closer_failure_is_reraised_at_the_next_join_once():
    log = []
    closer = kvm._AsyncCloser("t")
    try:
        closer.submit(1, _FakeCache(1, log, fail=True), "remove")
        closer.submit(2, _FakeCache(2, log), "remove")
        with pytest.raises(RuntimeError, match="queued KvCache close failed"):
            closer.join("test")
        assert closer.join("after") == []
        assert ("close", 2) in [(op, name) for op, name, _ in log]
    finally:
        closer.stop()


def test_wait_idle_from_another_thread_waits_without_consuming():
    log = []
    closer = kvm._AsyncCloser("t")
    try:
        closer.submit(7, _FakeCache(7, log, delay=0.05), "remove")
        seen = []
        th = threading.Thread(
            target=lambda: (closer.wait_idle("foreign"), seen.append([op for op, _, _ in log]))
        )
        th.start()
        th.join(timeout=5)
        assert seen == [["discard", "close"]]
        assert closer.stats["foreign_waits"] == 1
        assert [d[0] for d in closer.join("owner")] == [7]  # the owner still gets the follow-up
    finally:
        closer.stop()


def test_stuck_close_is_reported(monkeypatch):
    monkeypatch.setattr(kvm, "CLOSE_ASYNC_STUCK_S", 0.05)
    closer = kvm._AsyncCloser("t")
    try:
        closer.submit(1, _FakeCache(1, [], delay=0.4), "remove")
        with pytest.raises(RuntimeError, match="not done after"):
            closer.join("test")
    finally:
        closer.stop()


def test_summary_line_format():
    closer = kvm._AsyncCloser("rank=0 pid=1", start=False)
    closer.submit(1, _FakeCache(1, []), "remove")
    assert closer.run_one() and not closer.run_one()
    line = closer.summary()
    for field in (
        "KV_CLOSE_ASYNC rank=0 pid=1",
        "submitted=1",
        "closed=1",
        "hidden=",
        "waited_by=",
    ):
        assert field in line


# ---------------------------------------------------------------------------------------------------------------------
# 2. the barrier
# ---------------------------------------------------------------------------------------------------------------------
class _Base:
    def base_work(self):
        return "base"


class _Mgr(_Base):
    def __init__(self):
        self.settles = []
        self._close_async = SimpleNamespace(pending=lambda: self.pending)
        self.pending = False

    def work(self, x):
        return x + 1

    def free_resources(self, req):
        return "free"

    def _close_async_settle(self, who="?"):
        self.settles.append(who)
        self.pending = False

    @property
    def prop(self):
        return "prop"

    @staticmethod
    def stat():
        return "stat"

    @classmethod
    def klass(cls):
        return "klass"


def test_barrier_settles_before_every_plain_method_only():
    mgr = _Mgr()
    n = kvm._install_close_barrier(mgr)
    assert (
        n == 2
    )  # work, base_work; dunders, free_resources, _close_async_settle and descriptors are not wrapped
    assert "work" in vars(mgr) and "base_work" in vars(mgr) and "free_resources" not in vars(mgr)
    assert mgr.work(1) == 2 and mgr.settles == []
    mgr.pending = True
    assert mgr.work(1) == 2 and mgr.settles == ["work"]
    mgr.pending = True
    assert mgr.free_resources(None) == "free" and mgr.settles == [
        "work"
    ]  # the release path never settles
    assert mgr.base_work() == "base" and mgr.settles == ["work", "base_work"]
    assert (mgr.prop, mgr.stat(), mgr.klass()) == ("prop", "stat", "klass")


def test_barrier_honors_a_later_class_level_patch():
    mgr = _Mgr()
    kvm._install_close_barrier(mgr)
    original = _Mgr.work
    try:
        _Mgr.work = lambda self, x: (
            "probed",
            original(self, x),
        )  # what the NVTX probe does after construction
        mgr.pending = True
        assert mgr.work(4) == ("probed", 5) and mgr.settles == ["work"]
    finally:
        _Mgr.work = original


def test_barrier_skips_kv_fence_and_keeps_the_close_async_name():
    class _FencedMgr(_Mgr):
        def kv_fence(self, who="step"):
            return "fence"

    mgr = _FencedMgr()
    # work, base_work: kv_fence settles by itself and is not wrapped
    assert kvm._install_kv_barrier(mgr) == 2
    assert "kv_fence" not in vars(mgr) and "free_resources" not in vars(mgr)
    assert kvm._install_close_barrier is kvm._install_kv_barrier


def test_kv_fence_settles_queued_closes_and_is_a_no_op_with_the_knob_off():
    mgr = _Mgr()
    kvm.KVCacheManagerV2.kv_fence(mgr, "step")  # nothing queued: no settle
    assert mgr.settles == []
    mgr.pending = True
    kvm.KVCacheManagerV2.kv_fence(mgr, "step")
    assert mgr.settles == ["kv_fence:step"] and not mgr.pending
    # TRTLLM_KV_CLOSE_ASYNC off: nothing to settle
    kvm.KVCacheManagerV2.kv_fence(SimpleNamespace(_close_async=None), "step")


# ---------------------------------------------------------------------------------------------------------------------
# 3. the factory
# ---------------------------------------------------------------------------------------------------------------------
def _fake_mgr(**kw):
    base = dict(
        is_draft=False,
        _native_swa_priority=None,
        _swa_endpoint_rewind=0,
        enable_block_reuse=True,
        block_reuse_policy=kvm.BlockReusePolicy.ALL_REUSABLE,
        _defer_close_enabled=False,
        is_linear_attention=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    "env, kw, rebalance, expect_mode",
    [
        (None, {}, False, 0),
        ("0", {}, False, 0),
        ("1", {}, False, 1),
        ("2", {}, False, 2),
        ("1", {"is_draft": True}, False, 0),
        ("1", {"_swa_endpoint_rewind": 1024}, False, 0),  # Python priority callbacks: refused
        (
            "1",
            {"_swa_endpoint_rewind": 1024, "_native_swa_priority": object},
            False,
            1,
        ),  # native priority: fine
        ("1", {}, True, 0),  # KV pool rebalance: refused
        ("1", {"is_linear_attention": True}, False, 0),
    ],
)
def test_factory_rules(monkeypatch, env, kw, rebalance, expect_mode):
    if env is None:
        monkeypatch.delenv(kvm.CLOSE_ASYNC_ENV, raising=False)
    else:
        monkeypatch.setenv(kvm.CLOSE_ASYNC_ENV, env)
    closer, mode = kvm._close_async_for(_fake_mgr(**kw), rebalance=rebalance)
    try:
        assert mode == expect_mode and (closer is not None) == (expect_mode > 0)
    finally:
        if closer is not None:
            closer.stop()


def test_factory_rejects_a_bad_value(monkeypatch):
    monkeypatch.setenv(kvm.CLOSE_ASYNC_ENV, "yes")
    with pytest.raises(ValueError, match="must be 0, 1 or 2"):
        kvm._close_async_for(_fake_mgr())


# ---------------------------------------------------------------------------------------------------------------------
# 4. exactness on a real manager
# ---------------------------------------------------------------------------------------------------------------------
TPB = 32


def _real_manager(rewind):
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    windows = [64, 64, 4096, 4096]
    cfg = KvCacheConfig(
        max_gpu_total_bytes=96 << 20,
        host_cache_size=0,
        free_gpu_memory_fraction=0.9,
        enable_block_reuse=True,
        enable_partial_reuse=True,
        tokens_per_block=TPB,
        max_attention_window=windows,
        block_reuse_config={"policy": "all_reusable", "swa_endpoint_rewind_tokens": rewind},
        use_kv_cache_manager_v2=True,
    )
    return kvm.KVCacheManagerV2(
        kv_cache_config=cfg,
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=len(windows),
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=TPB,
        max_seq_len=4096,
        max_batch_size=8,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
    )


def _workload(mgr, steps=24, seed=11):
    """Agentic turns: each conversation's next prompt extends its last one (prefix reuse); half the admitted
    requests release their IndexMapper slot early (context-only); two finished requests are freed per step."""
    import random

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

    rng = random.Random(seed)
    convs = [[rng.randrange(10, 30000) for _ in range(rng.randrange(96, 400))] for _ in range(6)]
    trace, active, rid = [], [], [1000]

    def stats():
        return tuple(
            (int(s.free), int(s.evictable)) for s in mgr._get_storage_statistics(kvm.GPU_LEVEL)
        )

    for step in range(steps):
        for _ in range(2):
            c = rng.randrange(len(convs))
            convs[c] = convs[c] + [rng.randrange(10, 30000) for _ in range(rng.randrange(40, 200))]
            tokens = list(convs[c])
            if len(tokens) > 3000:
                convs[c] = tokens = tokens[-400:]
            req = LlmRequest(
                request_id=rid[0],
                max_new_tokens=1,
                input_tokens=tokens,
                sampling_config=SamplingConfig(1),
                is_streaming=False,
            )
            rid[0] += 1
            ok = mgr.prepare_context(req)
            kv_cache = mgr.kv_cache_map.get(req.py_request_id) if ok else None
            if kv_cache is None:
                trace.append(("noadmit", step))
                continue
            matched = int(kv_cache.num_committed_tokens)
            slot = int(mgr.index_mapper.get_index(req.py_request_id))
            assert kv_cache.resize(len(tokens))
            full = (len(tokens) // TPB) * TPB
            if full > matched:
                kv_cache.commit(tokens[matched:full])
            pages = [list(x) for x in mgr.get_batch_cache_indices([req.py_request_id])]
            if req.py_request_id % 2:
                mgr.release_index_slot(req.py_request_id)
            trace.append(("admit", step, matched, slot, pages, stats()))
            active.append(req)
        while len(active) > 3:
            mgr.free_resources(active.pop(0))
        time.sleep(0.001)  # executor work between the releases and the next KV call
        trace.append(("step", step, stats()))
    for req in active:
        mgr.free_resources(req)
    trace.append(("end", stats()))
    return trace


def _run(monkeypatch, env, rewind=0, slow=0.0, broken=False):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv(kvm.CLOSE_ASYNC_ENV, env)
    if rewind:
        if kvm._native_swa_priority_class() is None:
            pytest.skip("bindings without the native SWA endpoint priority")
        monkeypatch.setenv(kvm.NATIVE_SWA_PRIORITY_ENV, "1")
    if slow:
        original = kvm._AsyncCloser._close_item

        def slowed(self, kv_cache, discard_stats):
            time.sleep(slow)
            original(self, kv_cache, discard_stats)

        monkeypatch.setattr(kvm._AsyncCloser, "_close_item", slowed)
    settle = kvm.KVCacheManagerV2._close_async_settle
    if broken:  # mock FAIL: a settle that neither waits nor runs the follow-up
        monkeypatch.setattr(kvm.KVCacheManagerV2, "_close_async_settle", lambda self, who="?": None)
    mgr = _real_manager(rewind)
    try:
        if env != "0":
            assert mgr._close_async is not None, "the knob did not arm"
        trace = _workload(mgr)
        summary = mgr._close_async.summary() if mgr._close_async is not None else ""
    finally:
        if broken:
            monkeypatch.setattr(kvm.KVCacheManagerV2, "_close_async_settle", settle)
        mgr.shutdown()
    return trace, summary


@pytest.mark.parametrize("rewind", [0, 64])
def test_exact_trace_off_vs_on(monkeypatch, rewind):
    off, _ = _run(monkeypatch, "0", rewind)
    on, summary = _run(monkeypatch, "1", rewind)
    assert on == off
    assert "submitted=" in summary and "submitted=0 " not in summary, summary


def test_exact_trace_with_every_close_still_running(monkeypatch):
    off, _ = _run(monkeypatch, "0")
    on, summary = _run(monkeypatch, "1", slow=0.003)
    assert on == off
    assert "joins_waited=0 " not in summary, summary  # the barrier did wait for in-flight closes


def test_mock_fail_a_settle_that_does_not_wait_changes_the_trace(monkeypatch):
    off, _ = _run(monkeypatch, "0")
    try:
        bad, _ = _run(monkeypatch, "1", slow=0.003, broken=True)
    except Exception:  # noqa: BLE001 - a broken barrier may also break the workload outright: also a catch
        return
    assert bad != off
