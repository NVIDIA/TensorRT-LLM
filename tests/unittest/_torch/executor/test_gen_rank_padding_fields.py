# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-iteration and per-request placement fields (every arm, measurements only):

* the iteration states' cuda_graph_padding_rows: the rows CUDAGraphRunner.pad_batch added to the forward (under
  attention DP every rank pads to the largest rank's graph; the rows count in num_generation_tokens);
* the iteration line's kv_avail_pages (per GPU pool group, available / total: what the gen-init gate and fit-aware
  binding see), kv_split_pages (per GPU pool group running / reuse tree / truly free: requests' pages, evictable, free)
  and, with the unified pool's generation side, pool_held_pages;
* a final response's time_breakdown_metrics["dp_rank"]: the attention-DP rank that ran the request (the
  perf_metrics row's rank), from PerfMetricsManager.dp_rank through PerfTimingInfo.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.llm_request import PerfTimingInfo, time_breakdown_metrics_of
from tensorrt_llm._torch.pyexecutor.perf_metrics_manager import PerfMetricsManager
from tensorrt_llm._torch.pyexecutor.profiling import _d2h_fields, _kv_room_fields, _pool_group_rows

pytestmark = pytest.mark.cpu_only


def test_pad_batch_records_the_rows_it_added_and_takes_them_off_after():
    runner = object.__new__(CUDAGraphRunner)  # no capture: only pad_batch's bookkeeping
    runner._get_padded_batch = (
        lambda batch, _rm, _draft: batch.generation_requests.extend(["pad"] * 3) or 3
    )
    batch = SimpleNamespace(generation_requests=["a", "b"])
    with runner.pad_batch(batch, None, 7) as padded:
        assert runner.last_padding_rows == 3 and padded.generation_requests == [
            "a",
            "b",
            "pad",
            "pad",
            "pad",
        ]
    assert batch.generation_requests == ["a", "b"]
    runner._get_padded_batch = lambda *_: 0
    with runner.pad_batch(batch, None, 7):
        assert runner.last_padding_rows == 0


def test_the_kv_room_fields_list_every_pool_group_and_the_pools_holds():
    """One storage-statistics read gives the rows (kv_cache_util is summed from the same rows: KVCM V2's
    get_kv_cache_stats sums them too), then the fields."""
    stats = [
        SimpleNamespace(available=1200, total=40_000, evictable=1150, free=50),
        SimpleNamespace(available=33, total=900, evictable=0, free=33),
    ]
    reads = []
    manager = SimpleNamespace(_get_storage_statistics=lambda level: reads.append(level) or stats)
    rows = _pool_group_rows(manager)
    assert rows == [(0, 1200, 40_000, 1150, 50), (1, 33, 900, 0, 33)] and len(reads) == 1
    room = ", kv_avail_pages = 0:1200/40000 1:33/900, kv_split_pages = 0:38800/1150/50 1:867/0/33"
    assert _kv_room_fields(rows) == room
    pool = SimpleNamespace(tokens_per_block=32, held_kv_tokens=lambda: 32 * 5000)
    assert _kv_room_fields(rows, pool) == room + ", pool_held_pages = 5000"
    assert _pool_group_rows(SimpleNamespace()) is None  # a manager without pool groups: no rows
    assert _kv_room_fields(None) == "" and _kv_room_fields(None, pool) == ", pool_held_pages = 5000"


def test_the_device_to_host_fields_give_the_rate_since_the_previous_line_and_the_bytes_by_kind():
    """d2h_gibps: what the KV connector queued device to host since this rank's previous line, per second (0 on the
    first line); d2h_bytes: the running totals by kind (kv_pool.D2H_KINDS), every arm."""
    from tensorrt_llm._torch.pyexecutor import kv_pool

    last = [None, 0]
    first = _d2h_fields(last, now=100.0)
    base = kv_pool.d2h_bytes()
    assert first == ", d2h_gibps = 0.000, d2h_bytes = " + " ".join(
        f"{k}:{v}" for k, v in base.items()
    )
    kv_pool.note_d2h("save", 2 << 30)
    kv_pool.note_d2h("readback", 1 << 30)
    second = _d2h_fields(last, now=102.0)
    now = kv_pool.d2h_bytes()
    assert second == ", d2h_gibps = 1.500, d2h_bytes = " + " ".join(
        f"{k}:{v}" for k, v in now.items()
    )
    assert (now["save"] - base["save"], now["readback"] - base["readback"]) == (2 << 30, 1 << 30)
    assert _d2h_fields(last, now=103.0).startswith(", d2h_gibps = 0.000, ")  # nothing queued since


def test_a_request_timed_on_an_attention_dp_rank_names_it_in_its_final_breakdown():
    manager = PerfMetricsManager(enabled=True, dp_rank=11)
    req = SimpleNamespace(py_perf_timing=None)
    manager.save_timing_to_requests([req], None, None, None, 1.0, 2.0, 2.0, 3.0)
    assert req.py_perf_timing.dp_rank == 11
    req.py_perf_timing.step_metrics.append({"iter": 4})
    assert time_breakdown_metrics_of(req.py_perf_timing) == {
        "step_metrics": [{"iter": 4}],
        "dp_rank": 11,
    }
    plain = SimpleNamespace(py_perf_timing=None)
    PerfMetricsManager(enabled=True).save_timing_to_requests(
        [plain], None, None, None, 1.0, 2.0, 2.0, 3.0
    )
    assert plain.py_perf_timing.dp_rank is None  # without attention DP: no field
    assert (
        time_breakdown_metrics_of(plain.py_perf_timing) is None
        and time_breakdown_metrics_of(None) is None
    )
    plain.py_perf_timing.ctx_gpu_forward_time = 5.0
    assert time_breakdown_metrics_of(plain.py_perf_timing) == {"ctx_gpu_forward_time": 5.0}
    assert time_breakdown_metrics_of(PerfTimingInfo(dp_rank=0)) == {"dp_rank": 0}
