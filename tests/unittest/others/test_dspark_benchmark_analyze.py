# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

import pytest

_ANALYZER = (
    Path(__file__).resolve().parents[3]
    / "examples/models/core/deepseek_v4/dspark_benchmark/analyze.py"
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("confidence_min_speed", "expected"),
    [(50, [(50, 400, 520, 30.0)]), (51, [])],
    ids=["shared-endpoint", "disjoint-ranges"],
)
def test_equal_speed_range_boundary(
    confidence_min_speed: int, expected: list[tuple[float, float, float, float]]
) -> None:
    iso_gain = runpy.run_path(str(_ANALYZER))["iso_gain"]
    fixed = [{"tps_user": 40, "tps_gpu": 600}, {"tps_user": 50, "tps_gpu": 400}]
    confidence = [
        {"tps_user": confidence_min_speed, "tps_gpu": 520},
        {"tps_user": 60, "tps_gpu": 420},
    ]
    assert iso_gain(fixed, confidence) == expected
