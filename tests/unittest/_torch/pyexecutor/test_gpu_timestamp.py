# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GpuTimestamp, built on the native trtllm::globaltimer_stamp op, measures what a timed CUDA event pair does."""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import perf_metrics_manager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_globaltimer_stamp_op_is_registered():
    # Without the op, arm_gpu_timestamps silently falls back to timed events.
    assert perf_metrics_manager._native_stamp_op() is not None


def test_gpu_timestamps_agree_with_a_timed_event_pair(monkeypatch):
    monkeypatch.setattr(perf_metrics_manager, "_STAMP_OP", perf_metrics_manager._native_stamp_op())
    stream = torch.cuda.current_stream()
    start, end = perf_metrics_manager.GpuTimestamp(), perf_metrics_manager.GpuTimestamp()
    timed_start = torch.cuda.Event(enable_timing=True)
    timed_end = torch.cuda.Event(enable_timing=True)

    start.record(stream)
    timed_start.record(stream)
    torch.cuda._sleep(50_000_000)
    timed_end.record(stream)
    end.record(stream)
    torch.cuda.synchronize()

    timed_ms = timed_start.elapsed_time(timed_end)
    stamped_ms = start.elapsed_time(end)
    assert timed_ms > 5.0
    # Same unit (milliseconds) and the same interval, give or take the stamps' launch latency.
    assert abs(stamped_ms - timed_ms) <= 0.1 * timed_ms + 0.5
