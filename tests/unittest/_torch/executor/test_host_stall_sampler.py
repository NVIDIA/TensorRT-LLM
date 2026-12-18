# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the executor-thread stall sampler (host_stall_sampler.py) and its hook in the host phase timer."""

import importlib.util
import os
import sys
import threading
import time

import pytest

_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "..", "tensorrt_llm", "_torch", "pyexecutor"
    )
)


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"_{name}_under_test", os.path.join(_DIR, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hss = _load("host_stall_sampler")
hpt = _load("host_phase_timer")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _slow_function_for_sampling(frames_box):
    frames_box.append(sys._getframe())


def test_tick_respects_threshold_and_groups_stacks():
    clock = Clock()
    box = []
    _slow_function_for_sampling(box)
    tid = 12345
    sampler = hss.StallSampler(
        30, interval_ms=2, clock=clock, frames=lambda: {tid: box[0]}, start_thread=False
    )
    assert not sampler.tick()  # not armed
    sampler.arm(thread_id=tid)
    clock.t = 0.020
    assert not sampler.tick()  # below the threshold
    clock.t = 0.031
    assert sampler.tick() and sampler.tick()
    samples, open_s = sampler.disarm()
    assert open_s == pytest.approx(0.031)
    ((stack, n),) = samples.items()
    assert n == 2 and "_slow_function_for_sampling" in stack.split(" < ")[0]
    assert not sampler.tick()  # disarmed
    assert sampler.disarm()[0] == {}


def test_summarize_frame_depth_and_paths():
    box = []
    _slow_function_for_sampling(box)
    text = hss.summarize_frame(box[0], 2)
    assert len(text.split(" < ")) == 2
    assert text.startswith("test_host_stall_sampler.py:")


def test_format_samples():
    from collections import Counter

    line = hss.format_samples(Counter({"a": 5, "b": 2, "c": 1, "d": 1}), 0.05, 0.002, 0.03, top=2)
    assert line.startswith("9 samples (about 10 expected")
    assert "[5x] a" in line and "[2x] b" in line and "c" not in line.split(";", 1)[1]


def test_thread_samples_a_blocked_thread():
    sampler = hss.StallSampler(5, interval_ms=1)
    done = threading.Event()
    armed = threading.Event()

    def busy():
        sampler.arm()
        armed.set()
        t_end = time.monotonic() + 0.08
        while time.monotonic() < t_end:
            sum(range(200))
        done.set()

    worker = threading.Thread(target=busy)
    worker.start()
    worker.join(5)
    samples, open_s = sampler.disarm()
    sampler.close()
    assert done.is_set() and open_s >= 0.08
    assert sum(samples.values()) >= 3
    assert any("busy" in stack for stack in samples)


def test_timer_attaches_samples_to_slow_line():
    lines = []
    clock = Clock()
    timer = hpt.HostPhaseTimer(100, slow_ms=10, rank=1, clock=clock, log=lines.append)
    box = []
    _slow_function_for_sampling(box)
    sclock = Clock()
    sampler = hss.StallSampler(
        5, interval_ms=1, clock=sclock, frames=lambda: {7: box[0]}, start_thread=False
    )
    timer.stall_sampler = sampler
    timer.format_stall = hss.format_samples
    timer.begin(0)
    timer.note_wait_done()
    sampler._tid = 7  # the test's "executor thread"
    sclock.t = 0.006
    sampler.tick()
    clock.t = 0.020
    timer.mark("schedule")
    timer.note_launch()
    timer.end()
    assert (
        len(lines) == 1
        and "stacks: 1 samples" in lines[0]
        and "_slow_function_for_sampling" in lines[0]
    )


def test_from_env():
    assert hss.from_env({}) is None
    assert hss.from_env({hss.ENV_THRESHOLD: "0"}) is None
    s = hss.from_env({hss.ENV_THRESHOLD: "35", hss.ENV_INTERVAL: "3", hss.ENV_DEPTH: "5"})
    assert (
        s.threshold_s == pytest.approx(0.035)
        and s.interval_s == pytest.approx(0.003)
        and s.depth == 5
    )
    s.close()
