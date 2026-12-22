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
"""GEMM weight layout data structures and typed weight bundle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from .. import transform as wt

__all__ = [
    "GemmAlignments",
    "GemmWeightLayout",
    "GemmWeights",
]

WeightOrder = Literal["row_major", "col_major", "up_gate", "gate_up"]
ScaleKind = Literal[
    "none",
    "per_tensor",
    "per_channel",
    "block_2d",
    "nvfp4_128x4",
    "mxfp8_128x4",
    "mxfp8_linear",
    "deepgemm_ue8m0",
]


@dataclass(frozen=True)
class GemmAlignments:
    """Logical N (out_features) and K (hidden_size) alignments for a GEMM op."""

    n: int = 1
    k: int = 1

    def __post_init__(self) -> None:
        if min(self.n, self.k) < 1:
            raise ValueError("GEMM alignments must be positive")

    def to_dict(self) -> dict[str, int]:
        return {"n": self.n, "k": self.k}


@dataclass(frozen=True)
class GemmWeightLayout:
    """Declarative recipe for one GEMM op's weight, optional weight scale, and optional bias."""

    weight_order: WeightOrder
    alignments: GemmAlignments
    weight: wt.WeightTransform
    weight_scale: wt.WeightTransform | None = None
    bias: wt.WeightTransform | None = None
    scale_kind: ScaleKind = "none"
    group_size: int = 1
    weight_ptr_align: int = 16
    scale_ptr_align: int = 16
    interleave_group: int | None = None

    def _components(self) -> dict[str, wt.WeightTransform | None]:
        return {
            "weight": self.weight,
            "weight_scale": self.weight_scale,
            "bias": self.bias,
        }

    def apply(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        ctx: Mapping[str, float | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Pack GEMM weight, optional weight scale, and optional bias according to this layout."""
        if weight_scale is not None and self.weight_scale is None:
            raise ValueError("weight_scale is not declared by this GEMM layout")
        if bias is not None and self.bias is None:
            raise ValueError("bias is not declared by this GEMM layout")
        packed_weight = self.weight.apply(weight, ctx)
        packed_scale = (
            self.weight_scale.apply(weight_scale, ctx)
            if weight_scale is not None and self.weight_scale is not None
            else None
        )
        packed_bias = (
            self.bias.apply(bias, ctx) if bias is not None and self.bias is not None else None
        )
        return packed_weight, packed_scale, packed_bias

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "weight_order": self.weight_order,
            "alignments": self.alignments.to_dict(),
            "scale_kind": self.scale_kind,
            "group_size": self.group_size,
            "weight_ptr_align": self.weight_ptr_align,
            "scale_ptr_align": self.scale_ptr_align,
            **{
                name: None if tf is None else tf.to_dict()
                for name, tf in self._components().items()
            },
        }
        if self.interleave_group is not None:
            out["interleave_group"] = self.interleave_group
        return out

    def fingerprint(self) -> str:
        return wt.layout_fingerprint(self)

    def diff_summary(self, other: GemmWeightLayout) -> str:
        return wt.layout_diff_summary(self, other)


@dataclass(frozen=True, eq=False, slots=True)
class GemmWeights:
    """Typed weight bundle passed to Modeling V2 ``catalog/gemm/`` ops.

    ``layout`` optionally carries the ``GemmWeightLayout`` contract this bundle was packed
    against so ``OpWrapper.is_valid`` can verify the layout fingerprint without touching the
    hot path.
    """

    weight: torch.Tensor
    hidden_size: int
    out_features: int
    weight_scale: torch.Tensor | None = None
    alpha: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    layout: GemmWeightLayout | None = None
