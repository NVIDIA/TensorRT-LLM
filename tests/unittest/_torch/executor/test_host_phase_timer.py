# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the overlap loop's host phase timer (host_phase_timer.py): phases, critical window, GPU gap probe,
collective timing, environment parsing. No GPU."""

import importlib.util
import os
import sys
import time

import pytest

# The module imports only the standard library (torch and the logger lazily), so it is loaded from its file: the test
# then runs without the package's native bindings.
_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "..",
    "tensorrt_llm",
    "_torch",
    "pyexecutor",
    "host_phase_timer.py",
)
_spec = importlib.util.spec_from_file_location(
    "_host_phase_timer_under_test", os.path.abspath(_PATH)
)
hpt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hpt  # dataclasses resolve the module by name
_spec.loader.exec_module(hpt)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1e3


def _timer(window=4, slow_ms=30.0, probe=None):
    clock = FakeClock()
    lines = []
    timer = hpt.HostPhaseTimer(
        window, slow_ms=slow_ms, rank=3, clock=clock, log=lines.append, gap_probe=probe
    )
    return timer, clock, lines


def _iteration(
    timer,
    clock,
    it,
    head_ms=1.0,
    schedule_ms=2.0,
    forward_ms=4.0,
    wait_ms=20.0,
    tail_ms=3.0,
    ids=(1, 2, 3),
    with_wait=True,
):
    timer.begin(it)
    clock.advance(head_ms)
    timer.mark("head")
    clock.advance(schedule_ms)
    timer.mark("schedule")
    timer.mark("can_queue")
    timer.mark("resources")
    timer.mark("pre_forward")
    timer.note_batch(ids)
    clock.advance(forward_ms)
    timer.mark("forward")
    timer.note_launch()
    if with_wait:
        timer.mark("update")
        clock.advance(wait_ms)
        timer.mark("wait")
        timer.note_wait_done()
    clock.advance(1.0)
    timer.mark("update")
    timer.mark("mid")
    timer.mark("sample")
    timer.mark("process_prev")
    clock.advance(tail_ms)
    timer.mark("tail")
    timer.end()


def test_phases_and_critical_window():
    timer, clock, lines = _timer(window=100)
    _iteration(timer, clock, 0)
    _iteration(timer, clock, 1)
    rec0, rec1 = timer._records[0], timer._records[1]
    idx = hpt.PHASES.index
    assert rec0.phases[idx("head")] == pytest.approx(1e-3)
    assert rec0.phases[idx("schedule")] == pytest.approx(2e-3)
    assert rec0.phases[idx("forward")] == pytest.approx(4e-3)
    assert rec0.phases[idx("wait")] == pytest.approx(20e-3)
    assert rec0.crit is None  # no wait before the first launch
    # crit of iteration 1 = after the wait of 0: update 1 + tail 3, then head 1 + schedule 2 + forward 4 = 11 ms.
    assert rec1.crit == pytest.approx(11e-3)
    assert not lines  # below the slow threshold, window not full


def test_slow_line_and_batch_change():
    timer, clock, lines = _timer(window=100, slow_ms=10.0)
    _iteration(timer, clock, 0, ids=(1, 2, 3))
    _iteration(timer, clock, 1, schedule_ms=40.0, ids=(1, 2, 4, 5))
    assert len(lines) == 1
    line = lines[0]
    assert "host-phase slow it=1 rank=3" in line
    assert "schedule 40.0" in line
    assert "joined 2 left 1" in line and "batch 4" in line


def test_slow_lines_rate_limited_per_window():
    timer, clock, lines = _timer(window=1000, slow_ms=1.0)
    timer.slow_max = 2
    for it in range(6):
        _iteration(timer, clock, it)
    assert sum("slow" in s for s in lines) == 2


def test_summary_counts_dropped_detail_lines():
    timer, clock, lines = _timer(window=4, slow_ms=1.0)
    timer.slow_max = 1
    for it in range(8):
        _iteration(timer, clock, it)
    summaries = [s for s in lines if s.startswith("host-phase rank=3")]
    assert len(summaries) == 2
    # each critical window is 11 ms (the first iteration has none): one detail line a window, the rest held back
    assert "detail lines 1 logged, 2 dropped (dropped crit max 11.0 ms)" in summaries[0]
    assert "detail lines 1 logged, 3 dropped (dropped crit max 11.0 ms)" in summaries[1]
    assert summaries[0].index("detail lines") < summaries[0].index("phase mean/p90/max ms:")
    quiet, qclock, quiet_lines = _timer(window=4)
    for it in range(4):
        _iteration(quiet, qclock, it)
    assert "detail lines 0 logged, 0 dropped;" in quiet_lines[-1]


def test_summary_every_window():
    timer, clock, lines = _timer(window=4)
    for it in range(8):
        _iteration(timer, clock, it, ids=(1, 2) if it % 2 else (1, 3))
    summaries = [s for s in lines if s.startswith("host-phase rank=3")]
    assert len(summaries) == 2
    s = summaries[1]
    assert "it=4..7 n=4" in s and "crit ms p50 11.0" in s
    assert "batch-change iters 4" in s
    assert "phase mean/p90/max ms:" in s and "wait 20.00/20.00/20.0" in s
    assert len(timer._records) <= 16


class FakeEvent:
    """A timing event whose completion time the test sets; elapsed_time in ms like torch."""

    log = []

    def __init__(self):
        self.t = None
        self.done = False

    def record(self):
        FakeEvent.log.append(self)
        self.done = False

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


def test_gpu_gap_probe_pairs_and_lazy_read():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent)
    probe.record_start(0)  # no previous end: no pair
    probe.record_end()
    probe.record_start(1)
    end0, start1 = FakeEvent.log[1], FakeEvent.log[2]
    assert probe.poll() == []  # not completed yet
    end0.t, end0.done = 1.000, True
    start1.t, start1.done = 1.0025, True
    out = probe.poll()
    assert len(out) == 1 and out[0][0] == 1 and out[0][1] == pytest.approx(2.5e-3)
    # events are reused
    probe.record_end()
    assert FakeEvent.log[-1] in (end0, start1)


def test_gpu_gap_probe_skips_capture_and_bounds_pending():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent, depth=2, capturing=lambda: True)
    probe.record_end()
    probe.record_start(0)
    assert FakeEvent.log == []
    probe = hpt.GpuGapProbe(FakeEvent, depth=2)
    for it in range(10):
        probe.record_end()
        probe.record_start(it)
    assert len(probe._pending) == 2


def test_timer_attaches_gaps_and_counts_late():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent)
    timer, clock, lines = _timer(window=3, probe=probe)
    gpu_t = 0.0
    for it in range(3):
        timer.begin(it)
        probe.record_start(it)  # GPU reaches it 4 ms after the previous step ended only at it == 2
        start = FakeEvent.log[-1]
        start.t, start.done = gpu_t + (0.004 if it == 2 else 0.0), True
        timer.mark("forward")
        timer.note_launch()
        gpu_t = start.t + 0.050
        probe.record_end()
        end = FakeEvent.log[-1]
        end.t, end.done = gpu_t, True
        timer.mark("tail")
        timer.end()
    assert timer._records[1].gap == pytest.approx(0.0)
    assert timer._records[2].gap == pytest.approx(4e-3)
    assert "late 1/2" in lines[-1]


class FakeDist:
    def __init__(self, clock):
        self.clock = clock
        self.calls = 0

    def tp_allgather(self, obj):
        self.calls += 1
        self.clock.advance(5.0)
        return [obj, obj]


def test_collective_timer_charges_next_phase_and_uninstalls():
    timer, clock, lines = _timer(window=100)
    dist = FakeDist(clock)
    ct = hpt.CollectiveTimer(dist, timer, clock=clock)
    assert ct.install() == ["tp_allgather"]
    timer.begin(0)
    timer.mark("head")
    assert dist.tp_allgather(7) == [7, 7]  # inside the schedule phase
    timer.mark("schedule")
    rec = timer._cur
    i = hpt.PHASES.index("schedule")
    assert rec.coll_calls[i] == 1 and rec.coll_time[i] == pytest.approx(5e-3)
    assert rec.phases[i] == pytest.approx(5e-3)
    ct.uninstall()
    assert "tp_allgather" not in vars(dist)
    dist.tp_allgather(1)
    assert rec.coll_calls[i] == 1


def test_from_env(monkeypatch):
    assert hpt.from_env(0, environ={}) is None
    assert hpt.from_env(0, environ={hpt.ENV_WINDOW: "0"}) is None
    timer = hpt.from_env(
        5, environ={hpt.ENV_WINDOW: "200", hpt.ENV_SLOW_MS: "45", hpt.ENV_GPU_GAP: "0"}
    )
    assert timer.window == 200 and timer.slow_s == pytest.approx(0.045) and timer.rank == 5
    assert timer.gap_probe is None
    clock = FakeClock()
    dist = FakeDist(clock)
    hpt.from_env(
        0, dist=dist, environ={hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0", hpt.ENV_COLLECTIVES: "1"}
    )
    assert "tp_allgather" in vars(dist)
    with pytest.raises(ValueError):
        hpt.from_env(0, environ={hpt.ENV_WINDOW: "x"})
    import gc

    assert (
        timer.gc_installed
        and timer.gc_callback in gc.callbacks
        and timer.stall_s == pytest.approx(0.15)
    )
    for cb in [
        cb for cb in gc.callbacks if getattr(cb, "__self__", None).__class__ is hpt.HostPhaseTimer
    ]:
        cb.__self__.uninstall_gc()
    off = hpt.from_env(
        0, environ={hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0", hpt.ENV_STALL_MS: "0"}
    )
    assert off.stall_s == 0.0
    off.uninstall_gc()


def test_sub_timers_are_summed_per_window_and_only_inside_an_iteration():
    """``sub(name)``: the executor's hooks inside the phases (the KV connector's, the unified pool's), each one's mean
    and max ms per step and calls per step on the summary line, before the phase part (the readouts parse that one to
    the end of the line); a hook timed outside an iteration (warm-up, between end and begin) counts nowhere."""
    timer, clock, lines = _timer(window=2)
    timer.note_sub("outside", 0.5)
    for it in range(2):
        timer.begin(it)
        with timer.sub("start_batch"):
            clock.advance(3.0 if it == 0 else 1.0)
        with timer.sub("layer_hooks"):
            clock.advance(0.5)
        with timer.sub("layer_hooks"):
            clock.advance(0.5)
        timer.mark("head")
        timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    subs = summary[summary.index("subs ms/step") : summary.index("phase mean/p90/max ms:")]
    assert "layer_hooks 1.00/0.5 (2.0)" in subs and "start_batch 2.00/3.0 (1.0)" in subs
    assert "outside" not in summary
    assert timer._subs == {}  # the next window starts empty


def test_thread_cpu_is_reported_by_kind_of_thread_from_the_second_window(monkeypatch):
    timer, clock, lines = _timer(window=1)
    snaps = iter(
        [
            {
                1: ("kvpool-ctx-save-0", 1.0),
                2: ("MainThread", 5.0),
                4: ("mooncake-store-loader-1", 2.0),
            },
            {
                1: ("kvpool-ctx-save-0", 1.5),
                2: ("MainThread", 5.2),
                3: ("mooncake-store-loader-0", 0.3),
                4: ("mooncake-store-loader-1", 2.1),
            },
        ]
    )
    monkeypatch.setattr(hpt, "_thread_cpu", lambda: next(snaps))
    for it in range(2):
        timer.begin(it)
        clock.advance(1000.0)
        timer.mark("head")
        timer.end()
    first, second = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "threads cpu" not in first  # no window to difference against yet
    cpu = second[second.index("threads cpu ms/s: ") : second.index("; phase mean/p90/max ms:")]
    assert cpu == "threads cpu ms/s: kvpool-ctx-save 500, mooncake-store-loader 400, MainThread 200"


def test_thread_groups_and_the_real_proc_read():
    assert hpt._thread_group("kvpool-ctx-save-3") == "kvpool-ctx-save"
    assert hpt._thread_group("mooncake-store-loader-12") == "mooncake-store-loader"
    assert hpt._thread_group("MainThread") == "MainThread" and hpt._thread_group("1234") == "1234"
    import threading

    snap = hpt._thread_cpu()
    if os.path.isdir("/proc/self/task"):
        name, cpu = snap[threading.get_native_id()]
        assert name == threading.current_thread().name and cpu >= 0.0


# ---- stall lines and GC (TLLM_HOST_PHASE_STALL_MS, gc.callbacks) -----------------------------------------------------


class FakeCpu:
    """The executor thread's and the process's CPU clocks (seconds), advanced by hand."""

    def __init__(self):
        self.own = 0.0
        self.proc = 0.0

    def clocks(self):
        return (lambda: self.own, lambda: self.proc)


def _stall_timer(window=4, stall_ms=150.0):
    clock, cpu, lines = FakeClock(), FakeCpu(), []
    timer = hpt.HostPhaseTimer(
        window, rank=3, clock=clock, log=lines.append, stall_ms=stall_ms, cpu_clocks=cpu.clocks()
    )
    return timer, clock, cpu, lines


def test_a_long_phase_segment_logs_a_stall_line_with_its_cpu_subs_and_gc():
    """A 400 ms resources segment: the executor thread used 10 ms of CPU, the other threads 380 ms, a gen-2 GC of 300 ms
    and a sub-timer ran in it; the line names the phase, and a short segment logs nothing."""
    timer, clock, cpu, lines = _stall_timer()
    timer.begin(7)
    clock.advance(5.0)
    timer.mark("head")
    clock.advance(100.0)
    with timer.sub("start_batch.start_load"):
        clock.advance(20.0)
    timer.gc_callback("start", {"generation": 2})
    clock.advance(300.0)
    timer.gc_callback("stop", {"generation": 2})
    cpu.own += 0.010
    cpu.proc += 0.390
    timer.mark("resources")
    stalls = [s for s in lines if s.startswith("host-phase stall")]
    assert len(stalls) == 1
    line = stalls[0]
    assert "rank=3 it=7 phase=resources: 420.0 ms (> 150)" in line
    assert "executor thread cpu 10.0 ms, other threads cpu 380.0 ms" in line
    assert "gc [gen2 300.0 ms (1)]" in line and "subs [start_batch.start_load 20.0]" in line
    clock.advance(10.0)
    timer.mark(
        "pre_forward"
    )  # short: no line, and the last segment's subs and GC do not carry over
    assert len([s for s in lines if s.startswith("host-phase stall")]) == 1
    assert timer._seg_subs == {} and timer._seg_gc == {}


def test_stall_lines_are_capped_per_window_and_counted_on_the_summary():
    timer, clock, cpu, lines = _stall_timer(window=1)
    timer.begin(0)
    for _ in range(hpt.STALL_MAX_PER_WINDOW + 3):
        clock.advance(200.0)
        timer.mark("head")
    timer.end()
    assert len([s for s in lines if s.startswith("host-phase stall")]) == hpt.STALL_MAX_PER_WINDOW
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert (
        f"stall lines {hpt.STALL_MAX_PER_WINDOW} logged, 3 dropped (dropped max 200.0 ms)"
        in summary
    )
    assert timer._stall_logged == 0 and timer._stall_dropped == 0  # the next window starts over


def test_stall_line_cap_comes_from_the_environment():
    """TLLM_HOST_PHASE_STALL_MAX raises the per-window cap (default 20); negative values are refused."""
    assert (
        hpt.from_env(0, environ={hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0"}).stall_max
        == hpt.STALL_MAX_PER_WINDOW
    )
    timer = hpt.from_env(
        0, environ={hpt.ENV_WINDOW: "1", hpt.ENV_GPU_GAP: "0", hpt.ENV_STALL_MAX: "50"}
    )
    assert timer.stall_max == 50
    clock, cpu, lines = FakeClock(), FakeCpu(), []
    timer = hpt.HostPhaseTimer(
        1,
        rank=3,
        clock=clock,
        log=lines.append,
        stall_ms=150.0,
        cpu_clocks=cpu.clocks(),
        stall_max=50,
    )
    timer.begin(0)
    for _ in range(53):
        clock.advance(200.0)
        timer.mark("head")
    timer.end()
    assert len([s for s in lines if s.startswith("host-phase stall")]) == 50
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "stall lines 50 logged, 3 dropped" in summary
    with pytest.raises(ValueError):
        hpt.from_env(
            0, environ={hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0", hpt.ENV_STALL_MAX: "-1"}
        )


def test_gc_pauses_are_summed_by_generation_and_charged_to_their_phase():
    timer, clock, cpu, lines = _stall_timer(window=2, stall_ms=0.0)
    timer.gc_installed = True
    for it in range(2):
        timer.begin(it)
        timer.gc_callback("start", {"generation": 0})
        clock.advance(1.0)
        timer.gc_callback("stop", {"generation": 0})
        timer.mark("head")
        if it == 1:
            timer.gc_callback("start", {"generation": 2})
            clock.advance(400.0)
            timer.gc_callback("stop", {"generation": 2})
        clock.advance(10.0)
        timer.mark("pre_forward")
        timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "gc n/ms/max: gen0 2/2.0/1.0, gen2 1/400.0/400.0" in summary
    assert "gc gen2 per min" in summary and "pause p99 400.0 ms" in summary
    assert "gc ms/step by phase: head 1.00, pre_forward 200.00" in summary
    # Before the sub-timer and phase parts, which readouts parse to the end of the line.
    assert summary.index("gc n/ms/max") < summary.index("phase mean/p90/max ms:")
    assert "stall lines" not in summary  # stall lines off


def test_gc_pauses_are_summed_by_the_thread_that_ran_them():
    """Each collection is also charged to the thread that ran it (its name, trailing numbers dropped): two loader
    threads' gen-0 pauses group as one kind, the main thread's gen-2 apart; the GC part readouts parse is unchanged
    up to its `gc ms/step by phase` piece."""
    import threading

    timer, clock, cpu, lines = _stall_timer(window=1, stall_ms=0.0)
    timer.gc_installed = True
    timer.begin(0)

    def collect(gen, ms):
        timer.gc_callback("start", {"generation": gen})
        clock.advance(ms)
        timer.gc_callback("stop", {"generation": gen})

    for name in ("kvpool-load-0-1", "kvpool-load-0-2"):
        t = threading.Thread(target=collect, args=(0, 2.0), name=name)
        t.start()
        t.join()
    collect(2, 50.0)
    timer.mark("head")
    timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "gc ms/step by phase: head 54.00; gc by thread n/ms/max: " in summary
    part = summary.split("gc by thread n/ms/max: ", 1)[1]
    assert part.startswith("MainThread gen2 1/50.0/50.0 | kvpool-load gen0 2/4.0/2.0")


def test_the_gc_callback_costs_microseconds_per_collection():
    """The hook's cost per collection (its start and stop: two clock reads, the thread's name, two dict updates),
    measured on this machine; at a pool arm's rate (gen0 66-81 + gen1 6-7 + gen2 0.5-0.7 a minute per process) it is
    printed as a share of a minute -- negligible."""
    timer = hpt.HostPhaseTimer(1, rank=0, log=lambda line: None)
    n = 20000
    t0 = time.perf_counter()
    for _ in range(n):
        timer.gc_callback("start", {"generation": 0})
        timer.gc_callback("stop", {"generation": 0})
    per = (time.perf_counter() - t0) / n
    per_min = 90 * per  # ~90 collections a minute per process (a pool arm, all generations)
    print(
        f"\n[gc hook] {per * 1e6:.2f} us per collection; at 90 a minute {per_min * 1e6:.1f} us a minute "
        f"({per_min / 60 * 100:.6f} % of wall)"
    )
    assert per < 50e-6


def test_without_stall_lines_no_cpu_clock_is_read():
    calls = []
    timer = hpt.HostPhaseTimer(
        2,
        rank=0,
        clock=FakeClock(),
        log=lambda s: None,
        stall_ms=0.0,
        cpu_clocks=(lambda: calls.append(1) or 0.0, lambda: calls.append(2) or 0.0),
    )
    timer.begin(0)
    timer.mark("head")
    timer.end()
    assert calls == []


def test_the_step_split_parsers_still_read_a_summary_with_gc_and_stall_parts():
    import re

    timer, clock, cpu, lines = _stall_timer(window=1)
    timer.gc_installed = True
    timer.begin(0)
    with timer.sub("verdicts.commit"):
        clock.advance(2.0)
    timer.mark("head")
    timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    subs = re.search(
        r"subs ms/step mean/max \(calls/step\): (.*?); (?:threads cpu|phase mean)", summary
    )
    assert subs and subs.group(1) == "verdicts.commit 2.00/2.0 (1.0)"


# ------------------------------------------------------------------ TLLM_HOST_PHASE_GIL: off-CPU time per phase


def _gil_timer(window=2, stall_ms=0.0):
    clock, cpu, lines = FakeClock(), FakeCpu(), []
    timer = hpt.HostPhaseTimer(
        window,
        rank=3,
        clock=clock,
        log=lines.append,
        stall_ms=stall_ms,
        cpu_clocks=cpu.clocks(),
        gil=True,
    )
    return timer, clock, cpu, lines


def test_gil_accounting_charges_every_segment_to_its_phase_and_reports_per_step():
    """A 10 ms forward segment in which the executor ran 4 ms and the other threads 8 ms: 6 ms off its CPU, of which
    6 ms (the smaller of off-CPU and the others' CPU) is the likely lock wait. A 20 ms wait segment with the executor
    off its CPU and no other thread running: off-CPU 20 ms, lock wait 0 (a blocking wait). Two iterations a window."""
    timer, clock, cpu, lines = _gil_timer()
    for it in range(2):
        timer.begin(it)
        clock.advance(10.0)
        cpu.own += 0.004
        cpu.proc += 0.004 + 0.008
        timer.mark("forward")
        clock.advance(20.0)
        timer.mark("wait")
        timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "gil wait est ms/step in the critical window 6.00" in summary
    assert (
        "gil est/off-cpu/other cpu ms/step by phase: forward 6.00/6.00/8.00, wait 0.00/20.00/0.00"
        in summary
    )
    assert summary.index("gil wait est") < summary.index("phase mean/p90/max ms:")
    assert timer._gil_est == [0.0] * len(hpt.PHASES)  # the next window starts over


def test_gil_accounting_is_bounded_by_the_off_cpu_time():
    """The other threads ran 30 ms in a 10 ms segment the executor spent 9 ms on its CPU: only 1 ms can be a wait."""
    timer, clock, cpu, lines = _gil_timer(window=1)
    timer.begin(0)
    clock.advance(10.0)
    cpu.own += 0.009
    cpu.proc += 0.009 + 0.030
    timer.mark("schedule")
    timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "schedule 1.00/1.00/30.00" in summary


def test_gil_off_by_default_reads_no_cpu_clock_and_prints_no_part():
    calls, lines = [], []
    timer = hpt.HostPhaseTimer(
        1,
        rank=0,
        clock=FakeClock(),
        log=lines.append,
        stall_ms=0.0,
        cpu_clocks=(lambda: calls.append(1) or 0.0, lambda: calls.append(2) or 0.0),
    )
    timer.begin(0)
    timer.mark("head")
    timer.end()
    assert calls == [] and not any("gil wait est" in s for s in lines)


def test_gil_and_stall_lines_share_the_clock_reads():
    timer, clock, cpu, lines = _gil_timer(window=1, stall_ms=150.0)
    timer.begin(0)
    clock.advance(200.0)
    cpu.own += 0.050
    cpu.proc += 0.050 + 0.140
    timer.mark("forward")
    timer.end()
    (stall,) = [s for s in lines if s.startswith("host-phase stall")]
    assert "executor thread cpu 50.0 ms, other threads cpu 140.0 ms" in stall
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "forward 140.00/150.00/140.00" in summary


@pytest.mark.parametrize("value,ok", [("0", True), ("1", True), ("yes", False)])
def test_gil_env(monkeypatch, value, ok):
    env = {hpt.ENV_WINDOW: "4", hpt.ENV_GPU_GAP: "0", hpt.ENV_GIL: value}
    if ok:
        timer = hpt.from_env(rank=0, environ=env)
        assert timer.gil is (value == "1")
        timer.uninstall_gc()
    else:
        with pytest.raises(ValueError, match=hpt.ENV_GIL):
            hpt.from_env(rank=0, environ=env)


def _pieces_of(summary):
    subs = summary[summary.index("subs ms/step") : summary.index("phase mean/p90/max ms:")]
    return {
        name: float(mean)
        for name, mean in __import__("re").findall(r"(prep\.[a-z_]+) ([0-9.]+)/", subs)
    }


def test_prepare_pieces_cover_their_stretch_and_are_off_by_default():
    """TLLM_HOST_PHASE_PREPARE_SUBS: ``laps()`` splits a stretch into consecutive ``prep.<piece>`` sub-timers that add
    up to it; off (the default) it is None, and outside an iteration too."""
    timer, clock, lines = _timer(window=1)
    assert timer.prepare_subs is False
    timer.begin(0)
    assert timer.laps() is None
    timer.end()
    timer.prepare_subs = True
    assert timer.laps() is None  # outside an iteration: warm-up forwards count nowhere
    lines.clear()
    timer.begin(1)
    with timer.sub("forward.prepare_inputs"):
        laps = timer.laps()
        laps.next("prep.ctx_requests")
        clock.advance(2.0)
        laps.next("prep.attn_metadata")
        clock.advance(5.0)
        laps.next("prep.spec_metadata")
        clock.advance(1.0)
        laps.end()
        laps.end()  # a second end charges nothing
    timer.mark("forward")
    timer.end()
    (summary,) = [s for s in lines if s.startswith("host-phase rank=3")]
    pieces = _pieces_of(summary)
    assert pieces == {
        "prep.ctx_requests": 2.0,
        "prep.attn_metadata": 5.0,
        "prep.spec_metadata": 1.0,
    }
    assert "forward.prepare_inputs 8.00/8.0 (1.0)" in summary


def test_prepare_pieces_and_sub_timers_are_profiler_ranges_only_while_a_profiler_records():
    torch = pytest.importorskip("torch")
    timer, clock, lines = _timer(window=1)
    timer.prepare_subs = True
    timer.begin(0)
    with timer.sub("forward.model"):
        laps = timer.laps()
        laps.next("prep.ctx_requests")
        laps.end()
    assert timer._subs["prep.ctx_requests"][1] == 1  # timed with no profiler, and no range opened
    assert timer._ranges_on is False
    timer.end()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        with timer.sub("before_begin"):  # the profiler state is read at the iteration's start
            pass
        timer.begin(1)
        with timer.sub("forward.model"):
            laps = timer.laps()
            laps.next("prep.ctx_requests")
            laps.next("prep.attn_metadata")
            laps.end()
        timer.end()
    names = [e.name for e in prof.events()]
    assert "before_begin" not in names
    assert names.count("forward.model") == 1
    assert names.count("prep.ctx_requests") == 1 and names.count("prep.attn_metadata") == 1
    timer.prepare_subs = False  # without the switch, a sub-timer is no range even under a profiler
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        timer.begin(2)
        with timer.sub("forward.model"):
            pass
        timer.end()
    assert "forward.model" not in [e.name for e in prof.events()]


@pytest.mark.parametrize(
    "value,ok", [("0", True), ("1", True), ("", True), ("2", False), ("on", False)]
)
def test_prepare_subs_env(value, ok):
    env = {hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0", hpt.ENV_PREPARE_SUBS: value}
    if not ok:
        with pytest.raises(ValueError, match=hpt.ENV_PREPARE_SUBS):
            hpt.from_env(0, environ=env)
        return
    timer = hpt.from_env(0, environ=env)
    timer.uninstall_gc()
    assert timer.prepare_subs is (value == "1")


def test_the_runner_marks_its_input_preparation_as_consecutive_pieces():
    """The decoder runner's _prepare_tp_inputs: the pieces in source order, each started once, ended before the
    return -- and only after the fast paths' early returns, so a fast-path step times no piece."""
    import re

    path = os.path.join(os.path.dirname(_PATH), "engine", "runners", "decoder", "runner.py")
    src = open(os.path.abspath(path)).read()
    body = src[
        src.index("    def _prepare_tp_inputs(") : src.index('    @nvtx_range("_prepare_inputs")')
    ]
    pieces = re.findall(r'laps\.next\("(prep\.[a-z_]+)"\)', body)
    assert pieces == [
        "prep.ctx_requests",
        "prep.gen_requests",
        "prep.host_tensors",
        "prep.attn_metadata",
        "prep.extra_lora",
        "prep.dp_counts",
        "prep.padding_inputs",
        "prep.spec_metadata",
        "prep.tail",
    ]
    first = body.index('laps.next("prep.ctx_requests")')
    assert (
        body.rindex("return inputs, gather_ids, runtime_draft_len", 0, first) < first
    )  # the fast paths precede it
    end = body.index("laps.end()")
    assert (
        end < body.index("return inputs, gather_ids_device, runtime_draft_len")
        and body.count("laps.end()") == 1
    )
    assert body.index("attn_metadata.prepare()") < body.index('laps.next("prep.extra_lora")')
    assert body.index('laps.next("prep.attn_metadata")') < body.index("attn_metadata.prepare()")
