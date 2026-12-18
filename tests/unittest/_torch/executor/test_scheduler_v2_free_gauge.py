"""The V2 scheduler's free pages gauge (TRTLLM_SCHED_FREE_PAGES_GAUGE_S, a readout, off by default): sampled at most
every `every_s`, one log line per GPU pool group every `report_s` with the samples in GiB, a failing readout counted
and never raised."""

import types

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _stats(free, evictable, unavailable, slot_bytes):
    return types.SimpleNamespace(
        free=free, evictable=evictable, unavailable=unavailable, slot_sizes=slot_bytes
    )


class _Mgr:
    """Two GPU pool groups: 0 full attention (1 MiB a page over two pools), 1 a 2048-token window (0.5 MiB)."""

    def __init__(self):
        self.free = [1024, 64]
        self.calls = 0
        self.fail = False

    def _stats_life_cycle_metadata(self):
        return {0: (0, None, "attention"), 1: (1, 2048, "attention")}

    def _get_storage_statistics(self, level):
        self.calls += 1
        if self.fail:
            raise RuntimeError("readout down")
        # 4096 pages in group 0 and 128 in group 1, whatever is free
        return {
            0: _stats(self.free[0], 512, 4096 - 512 - self.free[0], (1 << 19, 1 << 19)),
            1: _stats(self.free[1], 0, 128 - self.free[1], (1 << 19,)),
        }


def test_off_unless_the_env_names_seconds(monkeypatch):
    monkeypatch.delenv(sv2.FREE_PAGES_GAUGE_ENV, raising=False)
    assert sv2._free_pages_gauge_from_env() is None
    monkeypatch.setenv(sv2.FREE_PAGES_GAUGE_ENV, "0")
    assert sv2._free_pages_gauge_from_env() is None
    monkeypatch.setenv(sv2.FREE_PAGES_GAUGE_ENV, "5")
    gauge = sv2._free_pages_gauge_from_env()
    assert gauge is not None and gauge.every_s == 5.0
    monkeypatch.setenv(sv2.FREE_PAGES_GAUGE_ENV, "soon")
    with pytest.raises(ValueError, match=sv2.FREE_PAGES_GAUGE_ENV):
        sv2._free_pages_gauge_from_env()


def test_samples_at_most_every_s_and_logs_each_group_every_report_s(monkeypatch):
    lines = []
    monkeypatch.setattr(sv2.logger, "info", lines.append)
    clock, mgr = _Clock(), _Mgr()
    gauge = sv2._FreePagesGauge(5.0, report_s=60.0, clock=clock)
    for step in range(0, 121):  # a pass every second for two minutes
        clock.t = float(step)
        if step == 30:
            mgr.free[0] = 2048
        gauge.maybe_sample(mgr)
    assert mgr.calls == 25  # t = 0, 5, ..., 120
    assert gauge.lines == 2 and len(lines) == 4  # two groups a line
    first = lines[0]
    assert first.startswith(
        "[V2Scheduler] free pages gauge: group 0 (full) total 4.0 GiB over 60 s"
    )
    # 1024 free pages of 1 MiB = 1.0 GiB until t = 30, then 2.0; free + evictable 1.5 / 2.5
    assert "free GiB [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]" in first
    assert "free+evictable GiB [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5," in first
    assert lines[1].startswith("[V2Scheduler] free pages gauge: group 1 (2048) total 0.1 GiB")
    assert lines[2].startswith("[V2Scheduler] free pages gauge: group 0 (full)")


def test_a_failing_readout_is_counted_and_never_raised(monkeypatch):
    warned = []
    monkeypatch.setattr(sv2.logger, "warning", warned.append)
    clock, mgr = _Clock(), _Mgr()
    mgr.fail = True
    gauge = sv2._FreePagesGauge(1.0, clock=clock)
    for step in range(5):
        clock.t = float(step)
        gauge.maybe_sample(mgr)
    assert gauge.errors == 5 and len(warned) == 1 and gauge.lines == 0
