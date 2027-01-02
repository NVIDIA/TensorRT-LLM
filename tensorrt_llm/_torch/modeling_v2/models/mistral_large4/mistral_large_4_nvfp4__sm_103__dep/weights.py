# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and loader: mistral-large-4-nvfp4 / sm_103 / dep.

Extends the shared DEP weight table with fused ``draft_w13`` packing (concatenating ``w1`` and
``w3`` for a single GEMM into ``flashinfer_silu_and_mul``) for the native BF16 DSpark draft MLP.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch

from ..weight_table import W, _swizzle, draft_layers, stack
from ..weights_dep import MistralLarge4DepWeights

_CUTE_FC1_GROUP_SIZE = 64


def _interleave_w3_w1(t: torch.Tensor, group_size: int = _CUTE_FC1_GROUP_SIZE) -> torch.Tensor:
    """Interleave stacked ``[w3 ; w1]`` rows in ``group_size`` chunks for CuTe DSL SwiGLU."""
    rows, cols = t.shape
    assert rows % (group_size * 2) == 0, (rows, group_size)
    return (
        t.view(2, rows // (group_size * 2), group_size, cols)
        .transpose(0, 1)
        .contiguous()
        .view(rows, cols)
    )


def _cute_fc1_codes(w: torch.Tensor) -> torch.Tensor:
    return _interleave_w3_w1(w)


def _cute_fc1_scales(s: torch.Tensor) -> torch.Tensor:
    interleaved = _interleave_w3_w1(s.view(torch.uint8)).view(s.dtype)
    return _swizzle(interleaved)


def _cute_fc2_scales(s: torch.Tensor) -> torch.Tensor:
    return _swizzle(s)


_CUTE_EXPERT_LAYOUTS = {
    "fc1_w": _cute_fc1_codes,
    "fc1_s": _cute_fc1_scales,
    "fc2_w": None,
    "fc2_s": _cute_fc2_scales,
}


class MistralLarge4Sm103DepWeights(MistralLarge4DepWeights):
    """SM103 DEP weight table with fused ``draft_w13`` draft MLP packing and context-only
    CuTe DSL 2-CTA SM103a Ultra NVFP4 MoE weight layout."""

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

    def dims(self, core) -> SimpleNamespace:
        d = super().dims(core)
        d.use_sm103_ultra_moe = bool(getattr(core, "_use_sm103_ultra_moe", False))
        return d

    def _entries(self, d):
        entries = super()._entries(d)
        if not getattr(d, "use_sm103_ultra_moe", False):
            return entries
        return tuple(
            replace(entry, layout=_CUTE_EXPERT_LAYOUTS[entry.name])
            if entry.name in _CUTE_EXPERT_LAYOUTS
            else entry
            for entry in entries
        )


MODEL_WEIGHTS = MistralLarge4Sm103DepWeights()

__all__ = ["MODEL_WEIGHTS", "MistralLarge4DepWeights", "MistralLarge4Sm103DepWeights"]
