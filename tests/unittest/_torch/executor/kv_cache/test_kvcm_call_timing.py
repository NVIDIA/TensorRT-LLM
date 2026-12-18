# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_KVCM_CALL_TIMING: the diagnostic timer of the KV cache manager V2 calls (CPU only)."""

import time

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import kvcm_call_timing as kct


class _FakeCache:
    def __init__(self, blocks):
        self.num_blocks = blocks

    def resize(self, capacity, history=None):
        self.num_blocks = capacity // 32
        return True

    def close(self):
        self.num_blocks = 0


def _timer(slow_ms=5.0, every=1000):
    lines = []
    return kct.KvcmCallTimer(slow_ms, every=every, log=lines.append, rank=3), lines


@pytest.mark.parametrize("raw", ["", "0", "-1", "abc"])
def test_from_env_off(monkeypatch, raw):
    monkeypatch.setenv(kct.ENV, raw)
    assert kct.from_env() is None


def test_from_env_on(monkeypatch):
    monkeypatch.setenv(kct.ENV, "2.5")
    monkeypatch.setenv(kct.ENV_EVERY, "7")
    timer = kct.from_env(rank=1)
    assert timer is not None and timer.slow_ns == 2_500_000 and timer.every == 7


def test_call_passes_args_and_result():
    timer, lines = _timer()
    cache = _FakeCache(4)
    assert timer.call("grow", cache, cache.resize, 320) is True
    assert cache.num_blocks == 10 and lines == []


def test_exception_propagates_and_is_recorded():
    timer, _ = _timer(every=1)
    seen = []
    timer._log = seen.append

    def boom():
        raise ValueError("x")

    with pytest.raises(ValueError):
        timer.call("rewind", _FakeCache(2), boom)
    assert any("summary rank=3 rewind: n 1" in line for line in seen)


def test_waiting_call_is_wall_not_cpu():
    timer, lines = _timer(slow_ms=5.0)
    timer.call("admit", _FakeCache(1), time.sleep, 0.03)
    assert len(lines) == 1 and timer.num_slow == 1
    fields = lines[0].split()
    wall = float(fields[fields.index("wall") + 1])
    cpu = float(fields[fields.index("cpu") + 1])
    assert wall >= 25.0 and cpu < wall / 2
    # time.sleep blocks in the kernel: at least one voluntary context switch.
    assert int(fields[fields.index("vol_csw") + 1]) >= 1


def test_busy_call_is_cpu():
    timer, lines = _timer(slow_ms=5.0)

    def spin():
        end = time.perf_counter() + 0.03
        while time.perf_counter() < end:
            pass

    timer.call("close", _FakeCache(9), spin)
    fields = lines[0].split()
    wall = float(fields[fields.index("wall") + 1])
    cpu = float(fields[fields.index("cpu") + 1])
    assert cpu >= 0.5 * wall


def test_close_counts_blocks_before_the_call_others_after():
    timer, _ = _timer()
    cache = _FakeCache(77)
    timer.call("close", cache, cache.close)
    timer.call("grow", cache, cache.resize, 64)
    assert timer._samples["close"][0][2] == 77
    assert timer._samples["grow"][0][2] == 2


def test_summary_every_n_calls_then_cleared():
    timer, lines = _timer(slow_ms=1000.0, every=3)
    cache = _FakeCache(1)
    for _ in range(2):
        timer.call("grow", cache, cache.resize, 64)
    timer.call("rewind", cache, cache.resize, 64, 10)
    assert len(lines) == 2
    assert lines[0].startswith("kvcm-call summary rank=3 grow: n 2 wall_us mean")
    assert lines[1].startswith("kvcm-call summary rank=3 rewind: n 1 ")
    assert all(not s for s in timer._samples.values())


def test_manager_default_is_off():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    # Instances built without __init__ (as many tests do) see the class default and time nothing.
    assert KVCacheManagerV2._kvcm_timer is None
    assert object.__new__(KVCacheManagerV2)._kvcm_timer is None


def test_thread_snapshot_names_the_busy_thread(monkeypatch):
    import threading

    monkeypatch.setenv(kct.ENV, "5")
    monkeypatch.setenv(kct.ENV_THREADS, "1")
    timer = kct.from_env()
    assert timer is not None and timer.threads
    lines = []
    timer._log = lines.append
    stop = []

    def burn():
        while not stop:
            sum(range(1000))

    hog = threading.Thread(target=burn, name="kvcm-test-hog", daemon=True)
    hog.start()
    try:
        timer.call("admit", _FakeCache(1), time.sleep, 0.08)
    finally:
        stop.append(True)
        hog.join()
    assert len(lines) == 1 and " others kvcm-test-hog/" in lines[0]


def test_thread_ticks_include_this_thread():
    import threading

    ticks = kct.thread_cpu_ticks()
    assert threading.get_native_id() in ticks
    assert kct.busiest_threads(ticks, ticks, threading.get_native_id()) == "none"


def test_create_reads_blocks_from_the_result():
    timer, _ = _timer()
    timer.call("create", None, lambda: _FakeCache(12))
    assert timer._samples["create"][0][2] == 12


def test_priority_callback_is_counted_and_summarized():
    timer, lines = _timer(slow_ms=1000.0, every=1)
    cb = timer.wrap_priority_callback(lambda ordinal, life_cycle: 70 if ordinal < 2 else 0)
    assert [cb(i, None) for i in range(5)] == [70, 70, 0, 0, 0]
    timer.call("ctx_chunk", _FakeCache(3), lambda: True)
    assert any(line.startswith("kvcm-call summary rank=3 prio_cb: n 5 ") for line in lines), lines
    # Flushed: the next summary starts from zero.
    timer.call("ctx_chunk", _FakeCache(3), lambda: True)
    assert sum(line.count("prio_cb") for line in lines) == 1
