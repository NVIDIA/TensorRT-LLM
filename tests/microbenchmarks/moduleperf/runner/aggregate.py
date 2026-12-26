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

"""Cross-rank latency aggregation.

The score is iteration-aligned: for each iteration take the slowest rank, then
robustly summarize that per-iteration max series with a median/MAD outlier
trim.  The implementation is pure Python so it can be tested without CUDA.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

ROBUST_SCORE_MIN_SAMPLES = 8
ROBUST_SCORE_MAD_Z_THRESHOLD = 3.5
ROBUST_SCORE_ZERO_SPREAD_REL_TOL = 0.05


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty or empty float sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Return a linear-interpolation percentile."""
    if not values:
        return 0.0
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def compute_stats(values: Sequence[float]) -> dict[str, float]:
    """Compute the standard summary-stat block used in raw results."""
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "stdev": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p90": 0.0,
            "p99": 0.0,
        }
    vals = [float(v) for v in values]
    mean = sum(vals) / len(vals)
    variance = sum((v - mean) ** 2 for v in vals) / len(vals)
    return {
        "mean": float(mean),
        "median": median(vals),
        "stdev": float(variance**0.5),
        "min": float(min(vals)),
        "max": float(max(vals)),
        "p90": percentile(vals, 0.9),
        "p99": percentile(vals, 0.99),
    }


def normalize_per_rank_iterations(
    per_rank: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> list[list[float]]:
    """Normalize rank-keyed or positional per-rank timings to positional lists."""
    if isinstance(per_rank, Mapping):

        def _rank_key(key: Any) -> int:
            text = str(key)
            if text.startswith("rank"):
                return int(text[len("rank") :])
            return int(text)

        return [[float(v) for v in per_rank[key]] for key in sorted(per_rank, key=_rank_key)]
    return [[float(v) for v in rank_times] for rank_times in per_rank]


def per_iteration_rank_max(
    per_rank: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> list[float]:
    """Return ``max_rank(times[rank][iteration])`` for each common iteration."""
    ranks = normalize_per_rank_iterations(per_rank)
    lengths = [len(times) for times in ranks if times]
    if not lengths:
        return []
    count = min(lengths)
    out: list[float] = []
    for iteration in range(count):
        out.append(max(times[iteration] for times in ranks if iteration < len(times)))
    return out


def robust_trimmed_mean(
    iter_max: Sequence[float],
) -> tuple[float, str, dict[str, Any]]:
    """Compute the median/MAD-trimmed mean of the per-iteration max series."""
    values = [float(v) for v in iter_max]
    if not values:
        return (
            0.0,
            "slowest_rank_trimmed_mean",
            {
                "method": "modified_z_score_mad",
                "count": 0,
                "samples_used": 0,
                "samples_total": 0,
                "items": [],
            },
        )

    if len(values) < ROBUST_SCORE_MIN_SAMPLES:
        return (
            median(values),
            "slowest_rank_median",
            {
                "method": "disabled_insufficient_samples",
                "count": 0,
                "samples_used": len(values),
                "samples_total": len(values),
                "items": [],
            },
        )

    center = median(values)
    deviations = [abs(v - center) for v in values]
    mad = median(deviations)
    keep: list[float] = []
    outliers: list[dict[str, Any]] = []
    for index, value in enumerate(values):
        difference = value - center
        if mad > 0.0:
            z_score = 0.6745 * difference / mad
            is_outlier = abs(z_score) > ROBUST_SCORE_MAD_Z_THRESHOLD
            z_out: float | None = float(z_score)
        else:
            tolerance = max(abs(center) * ROBUST_SCORE_ZERO_SPREAD_REL_TOL, 1.0e-12)
            z_score = None
            is_outlier = abs(difference) > tolerance
            z_out = None
        if is_outlier:
            outliers.append(
                {
                    "index": int(index),
                    "value": float(value),
                    "center": float(center),
                    "modified_z_score": z_out,
                    "absolute_deviation": float(abs(difference)),
                    "direction": "high" if difference > 0 else "low",
                }
            )
        else:
            keep.append(value)

    samples = keep if keep else values
    score = sum(samples) / len(samples)
    return (
        float(score),
        "slowest_rank_trimmed_mean",
        {
            "method": "modified_z_score_mad",
            "threshold": float(ROBUST_SCORE_MAD_Z_THRESHOLD),
            "center": float(center),
            "mad": float(mad),
            "count": len(outliers),
            "samples_used": len(samples),
            "samples_total": len(values),
            "items": outliers,
        },
    )


def aggregate_per_rank_iterations(
    per_rank: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Build the complete ``latency_ms`` block for a successful candidate."""
    ranks = normalize_per_rank_iterations(per_rank)
    iter_max = per_iteration_rank_max(ranks)
    raw_score = sum(iter_max) / len(iter_max) if iter_max else 0.0
    score, score_type, outliers = robust_trimmed_mean(iter_max)
    return {
        "score": float(score),
        "score_type": score_type,
        "raw_score": float(raw_score),
        "raw_score_type": "slowest_rank_mean",
        "iter_max_stats": compute_stats(iter_max),
        "iter_max_outliers": outliers,
        "per_rank": {f"rank{index}": compute_stats(times) for index, times in enumerate(ranks)},
    }


def rank_keyed_iterations(
    per_rank: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> dict[str, list[float]]:
    """Return per-iteration timings in the raw JSON ``rank0`` key format."""
    ranks = normalize_per_rank_iterations(per_rank)
    return {f"rank{index}": list(times) for index, times in enumerate(ranks)}


__all__ = [
    "ROBUST_SCORE_MAD_Z_THRESHOLD",
    "ROBUST_SCORE_MIN_SAMPLES",
    "ROBUST_SCORE_ZERO_SPREAD_REL_TOL",
    "aggregate_per_rank_iterations",
    "compute_stats",
    "median",
    "normalize_per_rank_iterations",
    "per_iteration_rank_max",
    "percentile",
    "rank_keyed_iterations",
    "robust_trimmed_mean",
]
