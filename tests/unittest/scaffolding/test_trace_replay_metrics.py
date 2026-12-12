# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("tensorrt_llm.scaffolding.trace_replay.execution_trace")

_METRICS_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "scaffolding"
    / "trace_replay"
    / "metrics.py"
)
_SPEC = importlib.util.spec_from_file_location("trace_replay_metrics", _METRICS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_METRICS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_METRICS)

compute_steady_state_pareto = _METRICS.compute_steady_state_pareto
compute_steady_state_window = _METRICS.compute_steady_state_window


def test_steady_state_window_out_of_order_completion_excludes_drain():
    starts = [0.0, 0.0, 1.0, 2.0, 3.0]
    ends = [1.0, 2.0, 3.0, 10.0, 4.0]
    win = compute_steady_state_window(
        session_start_offset_s=starts,
        session_end_offset_s=ends,
        excl_count=2,
    )
    assert win == {
        "valid": True,
        "start_offset_s": 0.0,
        "end_offset_s": 4.0,
        "duration_s": 4.0,
        "excl_count": 2,
    }

    pareto = compute_steady_state_pareto(
        window=win,
        session_end_offset_s=ends,
        session_duration_mean_s=3.4,
        replay_detail=[],
        tensor_parallel_size=1,
    )
    assert pareto["valid"] is True
    assert pareto["window_duration_s"] == 4.0
    assert pareto["jobs_completed_in_window"] == 4
    assert pareto["job_y_jobs_per_h_per_gpu"] == 3600.0


def test_steady_state_window_fifo_completion_unchanged():
    starts = [0.0, 0.0, 1.0, 2.0, 3.0]
    ends = [1.0, 2.0, 3.0, 4.0, 5.0]
    win = compute_steady_state_window(
        session_start_offset_s=starts,
        session_end_offset_s=ends,
        excl_count=2,
    )
    assert win["valid"] is True
    assert win["start_offset_s"] == 0.0
    assert win["end_offset_s"] == 4.0
    assert win["duration_s"] == 4.0


def test_steady_state_window_insufficient_sessions():
    win = compute_steady_state_window(
        session_start_offset_s=[0.0, 0.0, 1.0, 2.0],
        session_end_offset_s=[1.0, 2.0, 3.0, 4.0],
        excl_count=2,
    )
    assert win["valid"] is False
