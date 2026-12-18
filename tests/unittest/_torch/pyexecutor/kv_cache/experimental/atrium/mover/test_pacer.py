# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The copy pacer (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer): its slicing (every byte once, in order, no call over the slice size), its
thread, its rate cap and counters, and the build of its native helper."""
import os
import shutil

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import PacedJob, slices

MIB = 1 << 20


def _bytes(calls):
    """[(dst, src)] of every byte the calls copy, in call order (small sizes only)."""
    out = []
    for d, s, n in calls:
        for di, si, ni in zip(d.tolist(), s.tolist(), n.tolist()):
            out.extend((di + k, si + k) for k in range(ni))
    return out


@pytest.mark.parametrize("slice_bytes", [1, 3, 8, 64, 1000])
def test_every_byte_once_in_order(slice_bytes):
    rng = np.random.default_rng(slice_bytes)
    sizes = rng.integers(1, 40, size=25)
    srcs = np.cumsum(np.r_[0, sizes[:-1]]) + 10_000
    dsts = rng.permutation(25) * 100 + 50_000
    want = [(int(d) + k, int(s) + k) for d, s, n in zip(dsts, srcs, sizes) for k in range(int(n))]
    calls = slices(dsts, srcs, sizes, slice_bytes)
    assert _bytes(calls) == want
    for _, _, n in calls:
        assert n.size >= 1
        assert int(n.sum()) <= slice_bytes
        assert int(n.max()) <= slice_bytes


def test_pages_group_into_calls_of_the_slice():
    n = 4096  # 1 MiB pages, scattered
    rng = np.random.default_rng(0)
    d, s = rng.permutation(2 * n)[:n] * MIB, rng.permutation(2 * n)[:n] * MIB
    calls = slices(d, s, np.full(n, MIB), 64 * MIB)
    assert len(calls) == 64 and all(c[2].size == 64 for c in calls)


def test_one_long_range_is_cut():
    calls = slices([0], [1 << 40], [4096 * MIB], 64 * MIB)
    assert len(calls) == 64
    assert all(c[2].tolist() == [64 * MIB] for c in calls)
    assert [int(c[1][0]) for c in calls] == [(1 << 40) + i * 64 * MIB for i in range(64)]


def test_off_and_empty():
    assert slices([], [], [], 64 * MIB) == []
    calls = slices([0, 10], [100, 200], [5, 7], 0)
    assert len(calls) == 1 and calls[0][2].tolist() == [5, 7]


def test_job_done_and_wait():
    j = PacedJob([], None, 0)
    assert not j.done() and not j.wait(0.01)
    j._ev.set()
    assert j.done() and j.wait(0) and j.error is None


class _FakeStream:
    cuda_stream = 0


class _FakeTorch:
    """torch as far as CopyPacer's constructor goes; its thread then fails to set up (no cuda.bindings here, or the
    raising set_device below)."""

    class cuda:
        Stream = staticmethod(lambda device=None: _FakeStream())

        @staticmethod
        def set_device(d):
            raise RuntimeError("no GPU here")


def test_a_pacer_that_cannot_start_fails_its_jobs_and_refuses_more():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.copier import Copier
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    class NoCopier(Copier):
        def __init__(self):  # (no cuda.bindings import)
            self.batched, self.last = False, {}

    p = CopyPacer(0, 64 * MIB, torch_mod=_FakeTorch, copier=NoCopier(), native=False)
    p._th.join(5)
    assert p.dead
    with pytest.raises(RuntimeError, match="dead"):
        p.submit([0], [0], [MIB])


def test_native_loop_builds_or_says_why(tmp_path, monkeypatch):
    """The native slice loop compiles with the system C compiler; without a GPU driver it declines (Python loop) and
    says why. Either way native_loop() never raises."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer as pm

    monkeypatch.setenv("TRTLLM_ATRIUM_NATIVE_DIR", str(tmp_path))
    monkeypatch.setattr(pm, "_NATIVE", None)
    monkeypatch.setattr(pm, "_LIB", None)
    lib = pm.native_loop()
    assert pm.NATIVE_WHY
    if lib is None:
        assert pm.NATIVE_WHY.startswith(("Python loop", "off"))
    else:
        assert pm.NATIVE_WHY.startswith("native")
    monkeypatch.setattr(pm, "_NATIVE", None)
    monkeypatch.setenv("TRTLLM_ATRIUM_PACER_NATIVE", "0")
    assert pm.native_loop() is None and pm.NATIVE_WHY.startswith("off")


def _fake_cuda(monkeypatch):
    """cuda.bindings and torch as far as the pacer thread goes, without a GPU: (torch, [bytes of each copy call])."""
    import sys
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.copier import Copier

    rt = types.SimpleNamespace(cudaSetDevice=lambda d: 0, cudaStreamWaitEvent=lambda *a: 0,
                               cudaEventDestroy=lambda e: 0, cudaError_t=types.SimpleNamespace(cudaSuccess=0))
    cuda_mod = types.ModuleType("cuda")
    bindings = types.ModuleType("cuda.bindings")
    bindings.runtime = rt
    cuda_mod.bindings = bindings
    monkeypatch.setitem(sys.modules, "cuda", cuda_mod)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", rt)

    class _Ev:
        def __init__(self, blocking=False):
            pass

        def record(self, s=None):
            pass

        def synchronize(self):
            pass

    class _Torch:
        class cuda:
            Stream = staticmethod(lambda device=None: _FakeStream())
            set_device = staticmethod(lambda d: None)
            Event = _Ev

    copied = []

    class _Copier(Copier):
        def __init__(self):
            self.batched, self.last = False, {}

        def copy_ranges(self, d, s, n, stream):
            copied.append(int(sum(n)))

    return _Torch, _Copier, copied


def test_the_end_of_a_job_calls_on_done(monkeypatch):
    """The pool thread sleeps while its moves run; the pacer wakes it when a job ends."""
    import threading

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, copied = _fake_cuda(monkeypatch)
    p = CopyPacer(0, 64 * MIB, torch_mod=torch, copier=copier(), native=False)
    woke = threading.Event()
    p.on_done = woke.set
    j = p.submit([0, 4 * MIB], [8 * MIB, 16 * MIB], [MIB, MIB])
    assert j.wait(5) and j.error is None
    assert woke.wait(5) and sum(copied) == 2 * MIB
    p.close()


def test_a_rate_spaces_the_slices_and_none_copies_at_once(monkeypatch):
    """8 slices of 1 MiB at 100 MiB/s take at least the 7 gaps between them (nothing waits after the last slice);
    without a rate the same job does not wait. The bytes and the calls are the same either way."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, copied = _fake_cuda(monkeypatch)
    took = {}
    for rate in (0, 100 * MIB):
        p = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False, rate=rate)
        j = p.submit(np.arange(8) * MIB, np.arange(8) * MIB + (1 << 30), np.full(8, MIB))
        assert j.wait(30) and j.error is None
        took[rate] = j.t_done - j.t_start
        assert p.stats["calls"] == 8 and p.stats["ranges"] == 8 and p.stats["bytes"] == 8 * MIB
        assert p.stats["jobs"] == 1 and p.stats["issue_ns"] >= 0 and p.stats["wait_ns"] >= 0
        p.close()
    assert copied == [MIB] * 16
    assert took[100 * MIB] >= 0.069 and took[0] < took[100 * MIB]


def test_the_rate_holds_across_jobs(monkeypatch):
    """A rate is the pacer's, not a job's: 8 jobs of one 1 MiB slice at 100 MiB/s take the 7 gaps between their slices,
    as one job of 8 slices does."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, copied = _fake_cuda(monkeypatch)
    p = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False, rate=100 * MIB)
    jobs = [p.submit([k * MIB], [(1 << 30) + k * MIB], [MIB]) for k in range(8)]
    assert all(j.wait(30) and j.error is None for j in jobs)
    assert jobs[-1].t_done - jobs[0].t_start >= 0.069 and copied == [MIB] * 8
    p.close()


@pytest.mark.parametrize("rate", [-1, 0.5, 1e-4, float("nan"), float("inf")])
def test_a_rate_is_none_or_at_least_a_byte_a_second(monkeypatch, rate):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, _ = _fake_cuda(monkeypatch)
    with pytest.raises(ValueError, match="rate"):
        CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False, rate=rate)


def test_the_counters_reach_the_metrics_recorder(monkeypatch):
    """With metrics on, a job's counts go to the process recorder as ``pacer_<name>``; off, nothing is recorded."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    class Rec:
        def __init__(self):
            self.names, self.c = [], {}

        def counter_id(self, name):
            if name not in self.names:
                self.names.append(name)
            return self.names.index(name)

        def count(self, cid, n=1):
            self.c[self.names[cid]] = self.c.get(self.names[cid], 0) + n

    torch, copier, _ = _fake_cuda(monkeypatch)
    rec = Rec()
    monkeypatch.setattr(M, "get", lambda: rec)
    p = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False)
    assert p.submit([0, 2 * MIB], [8 * MIB, 16 * MIB], [MIB, MIB]).wait(5)
    p.close()
    assert rec.c["pacer_jobs"] == 1 and rec.c["pacer_calls"] == 2 and rec.c["pacer_ranges"] == 2
    assert rec.c["pacer_bytes"] == 2 * MIB and "pacer_failed" not in rec.c
    assert all(rec.c[f"pacer_{k}"] == v for k, v in p.stats.items() if v)
    monkeypatch.setattr(M, "get", lambda: None)
    p = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False)
    assert p.submit([0], [8 * MIB], [MIB]).wait(5)
    p.close()
    assert rec.c["pacer_jobs"] == 1 and p.stats["jobs"] == 1


def test_a_metrics_error_never_stops_the_pacer(monkeypatch):
    """A recorder that fails (no room for its names, a count that raises, a start that raises) costs the recording,
    never a job: every job ends, the thread lives, ``mx_error`` says why."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    class Full:
        def counter_id(self, name):
            raise ValueError("too many metrics counters")

    class Breaks:
        def counter_id(self, name):
            return 0

        def count(self, cid, n=1):
            raise RuntimeError("recorder closed")

    def cannot_start():
        raise OSError("metrics directory not writable")

    torch, copier, copied = _fake_cuda(monkeypatch)
    for get in (Full, Breaks, cannot_start):
        monkeypatch.setattr(M, "get", get)
        p = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False)
        jobs = [p.submit([0], [8 * MIB], [MIB]) for _ in range(3)]
        assert all(j.wait(5) and j.error is None for j in jobs)
        assert p._th.is_alive() and p.dead is None and p.stats["jobs"] == 3 and p.mx_error, get
        assert p._mx is None
        p.close()
    assert copied == [MIB] * 9


@pytest.mark.skipif(not shutil.which(os.environ.get("CC", "cc")), reason="no C compiler")
def test_a_cache_directory_that_cannot_be_written_leaves_the_python_loop(tmp_path, monkeypatch):
    """A directory that cannot be made or written and holds no build: no build, the Python loop, and NATIVE_WHY says
    why (as before the helper could load without a GPU). A build already in a read-only directory is used as it is."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer as pm

    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setenv("TRTLLM_ATRIUM_NATIVE_DIR", str(blocked / "sub"))  # cannot be made: under a file
    monkeypatch.delenv("TRTLLM_ATRIUM_PACER_NATIVE", raising=False)
    monkeypatch.setattr(pm, "_LIB", None)
    monkeypatch.setattr(pm, "_NATIVE", None)
    with pytest.raises(OSError):
        pm.build_lib()
    assert pm.native_loop() is None and pm.NATIVE_WHY.startswith("Python loop (NotADirectoryError")
    built = tmp_path / "cache"
    monkeypatch.setenv("TRTLLM_ATRIUM_NATIVE_DIR", str(built))
    monkeypatch.setattr(pm, "_LIB", None)
    so = pm.build_lib().so_path
    assert os.path.dirname(so) == str(built) and os.listdir(built) == [os.path.basename(so)]
    os.chmod(built, 0o555)  # (read-only now; the build in it is still found)
    try:
        monkeypatch.setattr(pm, "_LIB", None)
        assert pm.build_lib().so_path == so
        other = tmp_path / "ro"
        other.mkdir(mode=0o555)
        monkeypatch.setenv("TRTLLM_ATRIUM_NATIVE_DIR", str(other))
        monkeypatch.setattr(pm, "_LIB", None)
        if os.geteuid() != 0:  # (root writes anywhere)
            with pytest.raises(PermissionError):
                pm.build_lib()
            assert not os.listdir(other)
    finally:
        os.chmod(built, 0o755)


@pytest.mark.parametrize("drain", [True, False])
def test_a_failed_job_reports_quiet_only_when_its_stream_drain_succeeds(monkeypatch, drain):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, _ = _fake_cuda(monkeypatch)
    def fail_copy(*args):
        raise RuntimeError("copy rejected")
    def synchronize(event):
        if not drain:
            raise RuntimeError("drain failed")
    monkeypatch.setattr(copier, "copy_ranges", fail_copy)
    monkeypatch.setattr(torch.cuda.Event, "synchronize", synchronize)
    pacer = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False)
    try:
        job = pacer.submit([0], [MIB], [MIB])
        assert job.wait(5) and job.done() and "copy rejected" in job.error
        assert job.quiet is drain
    finally:
        pacer.close()


def test_a_rejected_submit_never_enters_the_pacer_queue(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.pacer import CopyPacer

    torch, copier, _ = _fake_cuda(monkeypatch)
    pacer = CopyPacer(0, MIB, torch_mod=torch, copier=copier(), native=False)
    pacer.close()
    with pytest.raises(RuntimeError, match="closed"):
        pacer.submit([0], [MIB], [MIB])
    assert not pacer._q
