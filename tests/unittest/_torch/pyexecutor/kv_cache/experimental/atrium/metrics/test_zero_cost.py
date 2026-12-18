"""Metrics off (the default): no recorder, no thread, no file, no wrapper; each hook site is one `is not None`."""
import os
import threading
import timeit

import pytest

import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from _mtools import run_turns, small_cfg, small_locs

pytestmark = pytest.mark.usefixtures("metrics_reset")


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert M.level() == 0
    assert M.get() is None
    d = Directory(small_cfg(), small_locs())
    assert d._mx is None
    run_turns(d, 30)
    d.check()
    assert not any(t.name == "atrium-metrics" for t in threading.enumerate())
    assert not os.path.exists(tmp_path / "atrium_metrics")


def test_env_level_zero_and_invalid(monkeypatch):
    for v in ("0", "", "nonsense"):
        monkeypatch.setenv("ATRIUM_METRICS", v)
        M._auto_checked = False
        assert M.get() is None


def test_sim_instrument_is_noop_when_off():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import sim_hooks

    class FakeSim:
        pass

    s = FakeSim()
    assert sim_hooks.instrument(s) is None
    assert not hasattr(s, "_metrics")
    sim_hooks.finish(s, {})  # nothing to do


def test_guard_cost_is_nanoseconds():
    class Holder:
        _mx = None

    h = Holder()
    n = 200000
    best = min(timeit.repeat("if h._mx is not None: h._mx.acquire(1, 2, 3, 4)", globals={"h": h}, number=n, repeat=5))
    assert best / n < 100e-9, best / n  # ~5-10 ns on a current CPU; generous bound for loaded CI machines
