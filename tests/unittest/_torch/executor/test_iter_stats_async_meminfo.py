# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the iteration-stats device-memory reading (``_iter_stats_mem_get_info``).

After the first call the calling thread never issues the reading itself: a slow
``mem_get_info`` does not delay it, and the returned value follows the background
thread's refreshes.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import patch

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe

pytestmark = pytest.mark.cpu_only

_MGI = "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.mem_get_info"
_DEV = "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.current_device"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(pe, "_async_meminfo_reader", None)
    yield
    if pe._async_meminfo_reader is not None:
        pe._async_meminfo_reader.stop()


class _FakeMemInfo:
    """mem_get_info stand-in: records calling threads and devices, returns an increasing value."""

    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.threads = []
        self.devices = []
        self.n = 0
        self.lock = threading.Lock()

    def __call__(self, device=None):
        time.sleep(self.delay_s)
        with self.lock:
            self.n += 1
            self.threads.append(threading.current_thread().name)
            self.devices.append(device)
            return (self.n, 1 << 40)


def test_never_reads_on_calling_thread_after_first(monkeypatch):
    monkeypatch.setattr(pe, "_MEMINFO_INTERVAL_S", 0.02)
    fake = _FakeMemInfo()
    with patch(_MGI, side_effect=fake), patch(_DEV, return_value=3):
        first = pe._iter_stats_mem_get_info()
        assert first == (1, 1 << 40)
        deadline = time.monotonic() + 5.0
        while fake.n < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        later = pe._iter_stats_mem_get_info()
    assert fake.n >= 4
    assert later[0] > first[0]
    # Only the up-front reading ran on the calling thread; every reading names the
    # executor's device (a new thread's current device would be device 0).
    assert fake.threads[0] == threading.current_thread().name
    assert all(t == "iter-stats-meminfo" for t in fake.threads[1:])
    assert set(fake.devices) == {3}


def test_slow_reading_does_not_block_caller(monkeypatch):
    monkeypatch.setattr(pe, "_MEMINFO_INTERVAL_S", 0.0)
    fake = _FakeMemInfo()
    with patch(_MGI, side_effect=fake), patch(_DEV, return_value=0):
        pe._iter_stats_mem_get_info()
        fake.delay_s = 0.2  # every background reading now takes 200 ms
        t0 = time.monotonic()
        for _ in range(100):
            pe._iter_stats_mem_get_info()
        elapsed = time.monotonic() - t0
    assert elapsed < 0.05


def test_one_reader_per_process(monkeypatch):
    monkeypatch.setattr(pe, "_MEMINFO_INTERVAL_S", 60.0)
    fake = _FakeMemInfo()
    with patch(_MGI, side_effect=fake), patch(_DEV, return_value=0):
        pe._iter_stats_mem_get_info()
        reader = pe._async_meminfo_reader
        for _ in range(10):
            assert pe._iter_stats_mem_get_info() == (1, 1 << 40)
    assert pe._async_meminfo_reader is reader
    assert fake.n == 1


def test_reader_stops_quietly_when_cuda_goes_away(monkeypatch):
    monkeypatch.setattr(pe, "_MEMINFO_INTERVAL_S", 0.01)
    calls = []

    def mgi(device=None):
        calls.append(device)
        if len(calls) > 1:
            raise RuntimeError("CUDA driver shutting down")
        return (7, 1 << 40)

    with patch(_MGI, side_effect=mgi), patch(_DEV, return_value=0):
        assert pe._iter_stats_mem_get_info() == (7, 1 << 40)
        pe._async_meminfo_reader._thread.join(timeout=5.0)
        assert not pe._async_meminfo_reader._thread.is_alive()
        assert pe._iter_stats_mem_get_info() == (7, 1 << 40)
