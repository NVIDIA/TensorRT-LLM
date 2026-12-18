# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The page gather (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pagegather) and the copy pacer's page jobs: every page byte for byte at its arena
slot, nothing else written, the rate kept, a failed stage replaced by ranges, pages and slots outside the pool or the
arena refused, a stage closed during a copy stopping it before its memory is freed. Without a GPU the native helper
gathers a host-memory pool itself (batching, the two staging blocks and the scatter threads are the real ones); the
kernel's test needs a GPU and skips without one (tests/mover/test_pacer_native.py runs its path on a stand-in)."""
import ctypes
import os
import shutil
import threading
import time

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import pacer as pm
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import pagegather as pg

pytestmark = pytest.mark.skipif(not shutil.which(os.environ.get("CC", "cc")), reason="no C compiler")


@pytest.fixture(scope="module", autouse=True)
def _helper(tmp_path_factory):
    """The native helper built once for this module, into a directory of its own."""
    old_dir, old_lib = os.environ.get("TRTLLM_ATRIUM_NATIVE_DIR"), pm._LIB
    os.environ["TRTLLM_ATRIUM_NATIVE_DIR"] = str(tmp_path_factory.mktemp("native"))
    pm._LIB = None
    pm.build_lib()
    yield
    pm._LIB = old_lib
    if old_dir is None:
        os.environ.pop("TRTLLM_ATRIUM_NATIVE_DIR", None)
    else:
        os.environ["TRTLLM_ATRIUM_NATIVE_DIR"] = old_dir


def _pool_and_arena(rng, steps, pool_pages, slots):
    """The buffers of a pool and the regions of an arena, in host memory: ([pool arrays], [arena arrays])."""
    pool = [rng.integers(0, 256, size=pool_pages * s, dtype=np.uint8) for s in steps]
    arena = [np.full(slots * s, 0xEE, np.uint8) for s in steps]
    return pool, arena


def _stage(pool, arena, steps, batch, threads, **kw):
    host = [np.zeros(batch * sum(steps), np.uint8) for _ in range(2)]
    st = pg.GatherStage([a.ctypes.data for a in pool], steps, [a.ctypes.data for a in arena],
                        [h.ctypes.data for h in host], batch, pool_pages=pool[0].size // steps[0],
                        slots=arena[0].size // steps[0], threads=threads, keep=(pool, arena, host), **kw)
    return st


def _check_arena(pool, arena, steps, pages, pos, slots):
    """Every copied page byte for byte at its slot, every other slot untouched."""
    for src, dst, s in zip(pool, arena, steps):
        want = np.full((slots, s), 0xEE, np.uint8)
        want[pos] = src.reshape(-1, s)[pages]
        assert (dst.reshape(slots, s) == want).all()


@pytest.mark.parametrize("threads", [0, 1, 3])
@pytest.mark.parametrize("batch", [1, 4, 33])
def test_every_page_lands_at_its_slot_byte_for_byte(threads, batch):
    """Pages that are not a run, into slots that are not a run, more pages than a batch, an odd tail."""
    rng = np.random.default_rng(batch * 10 + threads)
    steps, pool_pages, slots, n = [48, 16, 32, 64, 16], 200, 150, 77
    pool, arena = _pool_and_arena(rng, steps, pool_pages, slots)
    pages, pos = rng.permutation(pool_pages)[:n], rng.permutation(slots)[:n]
    st = _stage(pool, arena, steps, batch, threads)
    scatter_ns, wait_ns = st.copy(pages, pos)
    _check_arena(pool, arena, steps, pages, pos, slots)
    assert scatter_ns > 0 and wait_ns >= 0
    st.copy(pages[:5], pos[:5][::-1])  # again, to other slots: a stage is reusable
    for src, dst, s in zip(pool, arena, steps):
        assert (dst.reshape(slots, s)[pos[:5][::-1]] == src.reshape(-1, s)[pages[:5]]).all()
    st.close()
    st.close()  # (twice: nothing)
    with pytest.raises(RuntimeError, match="closed"):
        st.copy(pages[:1], pos[:1])


def test_a_long_copy_is_cut_into_calls_and_keeps_its_rate():
    rng = np.random.default_rng(3)
    steps, slots = [1024, 512], 64
    pool, arena = _pool_and_arena(rng, steps, 64, slots)
    pages, pos = rng.permutation(64)[:50], rng.permutation(slots)[:50]
    st = _stage(pool, arena, steps, 4, 1, max_pages=7)  # 8 native calls
    st.copy(pages, pos)
    _check_arena(pool, arena, steps, pages, pos, slots)
    st.close()
    st = _stage(pool, arena, steps, 4, 1)
    t0 = time.monotonic()
    st.copy(pages[:28], pos[:28], rate=28 * 1536 / 0.2)  # 7 batches in one call: the 6 gaps take 0.17 s
    assert time.monotonic() - t0 >= 0.16
    nxt, t0 = ctypes.c_longlong(0), time.monotonic()  # 4 + 3 batches in two calls on one clock: the same 6 gaps
    st.copy(pages[:16], pos[:16], rate=28 * 1536 / 0.2, next_ns=nxt)
    st.copy(pages[16:28], pos[16:28], rate=28 * 1536 / 0.2, next_ns=nxt)
    assert time.monotonic() - t0 >= 0.16 and nxt.value > 0
    st.close()


def test_a_stage_refuses_what_it_cannot_copy():
    rng = np.random.default_rng(4)
    steps = [64, 32]
    pool, arena = _pool_and_arena(rng, steps, 8, 8)
    st = _stage(pool, arena, steps, 2, 0)
    with pytest.raises(ValueError, match="as many pages"):
        st.copy([0, 1, 2], [0, 1])
    assert np.array_equal(st.table(), np.r_[[a.ctypes.data for a in pool], [0, 64], steps].astype(np.uint64))
    with pytest.raises(ValueError, match="per buffer"):
        _stage(pool, arena[:1], steps, 2, 0)
    with pytest.raises(ValueError, match="batch"):
        _stage(pool, arena, steps, 0, 0)
    with pytest.raises(ValueError, match="16 B"):  # (a kernel copies 16 B words: checked before anything else)
        pg.GatherStage([a.ctypes.data for a in pool], [24, 32], [a.ctypes.data for a in arena], [0, 0], 1,
                       pool_pages=8, slots=8, fn=1, dev_pages=1, dev_stage=1)
    with pytest.raises(ValueError, match="dev_pages"):
        pg.GatherStage([a.ctypes.data for a in pool], steps, [a.ctypes.data for a in arena], [0, 0], 1,
                       pool_pages=8, slots=8, fn=1)
    with pytest.raises(ValueError, match="slots >= 1"):
        pg.GatherStage([a.ctypes.data for a in pool], steps, [a.ctypes.data for a in arena], [0, 0], 1,
                       pool_pages=8, slots=0)
    with pytest.raises(RuntimeError, match="scatter threads"):
        _stage(pool, arena, steps, 2, 17)


@pytest.mark.parametrize("bad", ["page -1", "page past the pool", "slot -1", "slot past the arena"])
def test_a_page_or_slot_outside_the_pool_or_the_arena_is_refused_before_anything_is_written(bad):
    rng = np.random.default_rng(7)
    steps, pool_pages, slots = [64, 32], 20, 10
    pool, arena = _pool_and_arena(rng, steps, pool_pages, slots)
    pages, pos = np.arange(5), np.arange(5)
    k = {"page -1": (pages, -1), "page past the pool": (pages, pool_pages), "slot -1": (pos, -1),
         "slot past the arena": (pos, slots)}[bad]
    k[0][3] = k[1]
    st = _stage(pool, arena, steps, 2, 2)
    with pytest.raises(ValueError, match="outside"):
        st.copy(pages, pos)
    assert all((a == 0xEE).all() for a in arena)
    st.close()


def test_closing_a_stage_stops_its_running_copy_and_waits_for_it():
    """``close`` from another thread while a long, rate-capped copy runs: the copy stops before its next batch and
    raises, close returns once it did (only then are the scatter threads freed), and the stage refuses copies after."""
    rng = np.random.default_rng(8)
    steps, n = [1024], 512
    pool, arena = _pool_and_arena(rng, steps, n, n)
    st = _stage(pool, arena, steps, 8, 2)
    pages, pos = rng.permutation(n), rng.permutation(n)
    out = []

    def run():
        try:
            st.copy(pages, pos, rate=8 * 1024 / 0.02)  # 64 batches, 20 ms apart: 1.3 s
            out.append("done")
        except RuntimeError as exc:
            out.append(str(exc))

    th = threading.Thread(target=run)
    th.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    st.close()
    took = time.monotonic() - t0
    th.join(10)
    assert not th.is_alive() and out and "closed during the copy" in out[0], out
    assert took < 0.6 and st.pool is None and st.closed
    with pytest.raises(RuntimeError, match="closed"):
        st.copy(pages[:1], pos[:1])
    st.close()

def test_a_page_job_runs_on_the_pacer_and_falls_back_to_ranges_when_its_stage_fails(monkeypatch):
    """``submit_pages``: the pacer thread hands the job to the stage (counted with its bytes); a stage that raises
    costs a counter: the same pages go out as ranges, the way without it."""
    from test_pacer import _fake_cuda

    torch, copier, copied = _fake_cuda(monkeypatch)
    rng = np.random.default_rng(5)
    steps, slots = [256, 128], 40
    pool, arena = _pool_and_arena(rng, steps, 40, slots)
    pages, pos = rng.permutation(40)[:30], rng.permutation(slots)[:30]
    st = _stage(pool, arena, steps, 8, 1)
    p = pm.CopyPacer(0, 1 << 20, torch_mod=torch, copier=copier(), native=False)
    j = p.submit_pages(st, pages, pos, lambda: 1 / 0)
    assert j.wait(5) and j.error is None and j.nbytes == 30 * 384
    _check_arena(pool, arena, steps, pages, pos, slots)
    assert p.stats["gather_jobs"] == 1 and p.stats["gather_bytes"] == 30 * 384 and p.stats["gather_scatter_ns"] > 0
    assert not copied and p.stats["calls"] == 0 and p.stats["bytes"] == 30 * 384

    class Broken:
        rec = 384

        def copy(self, *a):
            raise RuntimeError("CUresult 700")

    ranges = (np.asarray([0, 4096]), np.asarray([8192, 16384]), np.asarray([384, 384]))
    j = p.submit_pages(Broken(), pages[:2], pos[:2], lambda: ranges)
    assert j.wait(5) and j.error is None
    assert copied == [768] and p.stats["gather_fallbacks"] == 1 and "700" in p.gather_error
    assert p.stats["gather_jobs"] == 1 and p.stats["bytes"] == 30 * 384 + 768 and p.stats["jobs"] == 2
    j = p.submit_pages(Broken(), pages[:2], pos[:2], lambda: 1 / 0)  # neither way: the job fails
    assert j.wait(5) and "ZeroDivisionError" in j.error and p.stats["failed"] == 1
    p.close()
    st.close()


def test_the_kernel_gathers_device_pages():
    """On a GPU: the NVRTC kernel, the device staging and the copy to pinned host staging (skipped without one)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cuda.bindings")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    if pm.native_loop() is None:
        pytest.skip(f"no native loop: {pm.NATIVE_WHY}")
    dev = torch.cuda.current_device()
    steps, pool_pages, slots, batch = [256, 64, 512], 96, 80, 8
    rng = np.random.default_rng(6)
    with torch.cuda.device(dev):
        pool = [torch.randint(0, 256, (pool_pages * s,), dtype=torch.uint8, device=dev) for s in steps]
        stage = torch.empty(batch * sum(steps), dtype=torch.uint8, device=dev)
        dev_pages = torch.empty(1024, dtype=torch.int64, device=dev)
        fn, mod, _arch = pg.gather_kernel(dev)
    host = [torch.zeros(batch * sum(steps), dtype=torch.uint8).pin_memory() for _ in range(2)]
    arena = [np.full(slots * s, 0xEE, np.uint8) for s in steps]
    st = pg.GatherStage([t.data_ptr() for t in pool], steps, [a.ctypes.data for a in arena],
                        [h.data_ptr() for h in host], batch, pool_pages=pool_pages, slots=slots, threads=2,
                        max_pages=1024, fn=fn, dev_pages=dev_pages.data_ptr(), dev_stage=stage.data_ptr())
    tab = torch.from_numpy(st.table().view(np.int64)).to(dev)
    st.cfg.tab, st.keep = tab.data_ptr(), (mod, pool, stage, dev_pages, tab, host, arena)
    pages, pos = rng.permutation(pool_pages)[:45], rng.permutation(slots)[:45]
    with torch.cuda.device(dev):
        s = torch.cuda.Stream()
        st.copy(pages, pos, s.cuda_stream)
    _check_arena([t.cpu().numpy() for t in pool], arena, steps, pages, pos, slots)
    st.close()
