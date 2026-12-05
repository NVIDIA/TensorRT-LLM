# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for cross-rank robust latency aggregation."""

from __future__ import annotations

import pytest
from moduleperf.runner.aggregate import (
    aggregate_per_rank_iterations,
    compute_stats,
    median,
    per_iteration_rank_max,
    percentile,
    rank_keyed_iterations,
    robust_trimmed_mean,
)

pytestmark = pytest.mark.cpu_only


def test_per_iteration_cross_rank_max_uses_iteration_alignment():
    per_rank = {
        "rank0": [1.0, 4.0, 2.0],
        "rank1": [2.0, 3.0, 5.0],
        "rank2": [1.5, 3.5, 4.0],
    }
    assert per_iteration_rank_max(per_rank) == [2.0, 4.0, 5.0]


def test_small_series_falls_back_to_median_transparently():
    score, score_type, outliers = robust_trimmed_mean([1.0, 2.0, 100.0])
    assert score == 2.0
    assert score_type == "slowest_rank_median"
    assert outliers["method"] == "disabled_insufficient_samples"


def test_mad_zero_spread_trims_extreme_high_outlier():
    values = [1.0] * 7 + [10.0]
    score, score_type, outliers = robust_trimmed_mean(values)
    assert score == pytest.approx(1.0)
    assert score_type == "slowest_rank_trimmed_mean"
    assert outliers["count"] == 1
    assert outliers["items"][0]["index"] == 7
    assert outliers["items"][0]["direction"] == "high"


def test_aggregate_block_contains_score_raw_stats_and_per_rank():
    block = aggregate_per_rank_iterations(
        {
            "rank0": [1.0, 2.0, 3.0],
            "rank1": [2.0, 2.5, 2.0],
        }
    )
    assert block["score"] == pytest.approx(2.5)
    assert block["raw_score"] == pytest.approx((2.0 + 2.5 + 3.0) / 3.0)
    assert block["iter_max_stats"]["median"] == pytest.approx(2.5)
    assert "p90" in block["iter_max_stats"]
    assert "p99" in block["iter_max_stats"]
    assert block["per_rank"]["rank0"]["mean"] == pytest.approx(2.0)
    assert block["per_rank"]["rank1"]["max"] == pytest.approx(2.5)


def test_rank_keyed_iterations_round_trip_format():
    assert rank_keyed_iterations([[1.0], [2.0, 3.0]]) == {
        "rank0": [1.0],
        "rank1": [2.0, 3.0],
    }


def test_percentile_uses_linear_interpolation():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.9) == pytest.approx(3.7)
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.99) == pytest.approx(3.97)


def test_compute_stats_empty_is_explicit_zero_block():
    stats = compute_stats([])
    assert stats["mean"] == 0.0
    assert stats["median"] == 0.0
    assert median([]) == 0.0
