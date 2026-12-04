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
"""Feature-on vs feature-off output gate for VisualGen component tests.

A component (attention op, transformer forward) runs with a feature enabled and with it
disabled, in the same process, precision and inputs; :func:`assert_feature_parity` compares
the two outputs.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass(frozen=True)
class ParityTolerance:
    """Bounds of :func:`assert_feature_parity`.

    Attributes:
        rel_l2: upper bound of ``||actual - expected|| / ||expected||``; the max-abs
            difference is bounded by ``rel_l2 * max|expected|``.
        cosine: lower bound of the cosine similarity of the flattened outputs.
        rtol_atol: when set, ``torch.testing.assert_close`` with ``rtol = atol = rtol_atol``.
    """

    rel_l2: float
    cosine: float
    rtol_atol: Optional[float] = None


# Features that must not change the computation: CUDA graph replay, CFG parallelism.
STRICT = ParityTolerance(rel_l2=1e-2, cosine=0.9999, rtol_atol=1e-3)
# Features that change kernels or reduction order: attention backends, torch.compile, Ulysses.
RELAXED = ParityTolerance(rel_l2=5e-2, cosine=0.999)


def assert_feature_parity(
    actual: torch.Tensor, expected: torch.Tensor, tol: ParityTolerance, *, msg: str
) -> Dict[str, float]:
    """Assert that ``actual`` (feature on) matches ``expected`` (feature off) within ``tol``.

    The metrics are computed in float64 over the flattened tensors.

    Returns:
        ``{"rel_l2", "cosine", "max_abs"}`` of the comparison.
    """
    assert actual.shape == expected.shape, f"{msg}: shape {actual.shape} vs {expected.shape}"
    a = actual.detach().double().flatten().cpu()
    b = expected.detach().double().flatten().cpu()
    assert torch.isfinite(a).all(), f"{msg}: non-finite values with the feature on"
    assert torch.isfinite(b).all(), f"{msg}: non-finite values with the feature off"
    ref_norm = b.norm().item()
    assert ref_norm > 0, f"{msg}: the feature-off output is all zeros"
    diff = a - b
    metrics = {
        "rel_l2": diff.norm().item() / ref_norm,
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "max_abs": diff.abs().max().item(),
    }
    max_abs_bound = tol.rel_l2 * b.abs().max().item()
    summary = (
        f"{msg}: rel_l2={metrics['rel_l2']:.3e} (<= {tol.rel_l2:.0e}), "
        f"cosine={metrics['cosine']:.6f} (>= {tol.cosine}), "
        f"max_abs={metrics['max_abs']:.3e} (<= {max_abs_bound:.3e})"
    )
    assert metrics["rel_l2"] <= tol.rel_l2, summary
    assert metrics["cosine"] >= tol.cosine, summary
    assert metrics["max_abs"] <= max_abs_bound, summary
    if tol.rtol_atol is not None:
        torch.testing.assert_close(
            a, b, rtol=tol.rtol_atol, atol=tol.rtol_atol, msg=lambda m: f"{summary}\n{m}"
        )
    return metrics
