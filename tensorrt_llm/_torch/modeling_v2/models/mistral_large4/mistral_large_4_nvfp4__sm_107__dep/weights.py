# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and loader: mistral-large-4-nvfp4 / sm_107 / dep.

Extends the shared DEP weight table with SM107-specific performance packing for the
native BF16 DSpark draft MLP (``draft_w13`` concatenating ``w1`` and ``w3`` for a single
GEMM into ``flashinfer_silu_and_mul``).
"""

from __future__ import annotations

from ..weight_table import W, draft_layers, stack
from ..weights_dep import MistralLarge4DepWeights


class MistralLarge4Sm107DepWeights(MistralLarge4DepWeights):
    """SM107 DEP weight table with fused ``draft_w13`` draft MLP packing."""

    DRAFT_WEIGHTS: tuple[W, ...] = tuple(
        entry
        for entry in MistralLarge4DepWeights.DRAFT_WEIGHTS
        if entry.name not in ("draft_w1", "draft_w3")
    ) + (
        W(
            "draft_w13",
            lambda d: (2 * d.dense_inter, d.hidden),
            stack(
                ("{p}.feed_forward.w1.weight", lambda d: (slice(0, d.dense_inter),)),
                (
                    "{p}.feed_forward.w3.weight",
                    lambda d: (slice(d.dense_inter, 2 * d.dense_inter),),
                ),
                prefix="mtp_dspark.backbone.layers",
            ),
            layers=draft_layers,
        ),
    )


MODEL_WEIGHTS = MistralLarge4Sm107DepWeights()

__all__ = ["MODEL_WEIGHTS", "MistralLarge4DepWeights", "MistralLarge4Sm107DepWeights"]
