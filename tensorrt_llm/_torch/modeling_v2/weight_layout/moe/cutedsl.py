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
"""CuTe DSL grouped-GEMM, fused-FC12, and B12x MoE weight layouts (``fused_moe/cutedsl/``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch

from .. import transform as wt
from ..common import (
    ROW_MAJOR_2D,
    SWIZZLE_128X4,
    mxfp8_block_scale_sf_transform,
    nvfp4_block_scale_sf_transform,
    nvfp4_block_scale_weight_transform,
)
from .spec import (
    _BF16,
    _FP8,
    _U8,
    MoEAlignments,
    MoEWeightLayout,
    _interleave,
    _LayoutParams,
    _transform,
)


def _cutedsl_bf16(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("CuTe DSL BF16 requires a gated FC1")
    if params.inter_part % 32:
        raise ValueError("CuTe DSL BF16 inter_part must be a multiple of 32")
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(fc1_n=32),
        _transform(_BF16, wt.interleave_rows(32)),
        _transform(_BF16, ROW_MAJOR_2D),
    )


def _cutedsl_nvfp4_core(params: _LayoutParams, *, plus: bool = False) -> MoEWeightLayout:
    ratio = 2 if params.is_gated else 1
    if params.is_gated and not plus and params.fc1_rows % 128:
        raise ValueError(
            f"Gated NVFP4 FC1 needs 2 * inter_part divisible by 128, got {params.fc1_rows}"
        )
    per_half_alignment = 128 // ratio
    vector_size = 32 if plus else 16
    fc1_interleave: tuple[wt.TransformPrimitive, ...] = ()
    if params.is_gated:
        fc1_interleave = (
            (wt.swap_halves(), wt.interleave_rows(16))
            if params.sm == 107
            else (wt.interleave_rows(64),)
        )
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(1, vector_size * 4, 128, per_half_alignment),
        nvfp4_block_scale_weight_transform(((-2, 128),), row_steps=fc1_interleave),
        nvfp4_block_scale_weight_transform(((-1, per_half_alignment // 2),)),
        nvfp4_block_scale_sf_transform(plus=plus, row_steps=fc1_interleave),
        nvfp4_block_scale_sf_transform(plus=plus),
    )


def _cutedsl_nvfp4(params: _LayoutParams) -> MoEWeightLayout:
    return _cutedsl_nvfp4_core(params)


def _cutedsl_nvfp4_plus(params: _LayoutParams) -> MoEWeightLayout:
    if params.sm not in (None, 107):
        raise ValueError("NVFP4_PLUS CuTe DSL requires SM107")
    if not params.is_gated:
        raise ValueError("NVFP4_PLUS CuTe DSL requires a gated FC1")
    if params.hidden_size % 512:
        raise ValueError("NVFP4_PLUS CuTe DSL hidden_size must be a multiple of 512")
    if params.inter_part % 128:
        raise ValueError("NVFP4_PLUS CuTe DSL inter_part must be a multiple of 128")
    return _cutedsl_nvfp4_core(replace(params, sm=107), plus=True)


@dataclass(frozen=True)
class _B12xExpertScale:
    """Multiply each expert's FP8 block scales by its FP32 weight scale."""

    factor: str
    num_experts: int

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, torch.Tensor | float] | None = None
    ) -> torch.Tensor:
        if ctx is None or self.factor not in ctx:
            raise KeyError(f"Missing B12x scale {self.factor!r}")
        factor = ctx[self.factor]
        if isinstance(factor, torch.Tensor):
            if factor.ndim > 0:
                if factor.shape not in ((self.num_experts,), (self.num_experts, 1, 1)):
                    raise ValueError(f"B12x scale {self.factor!r} needs shape [E] or [E, 1, 1]")
                if x.ndim == 2 and self.num_experts == 1:
                    factor = factor.reshape(())
                elif x.ndim == 3 and x.size(0) == self.num_experts:
                    factor = factor.reshape(self.num_experts, 1, 1)
                else:
                    raise ValueError("B12x per-expert scaling needs scales shaped [E, N, K]")
            factor = factor.float()
        return (x.float() * factor).to(_FP8)

    def to_dict(self) -> dict[str, object]:
        return {"op": "B12xExpertScale", "factor": self.factor, "num_experts": self.num_experts}


def _cutedsl_nvfp4_b12x(params: _LayoutParams, *, force_w4a16: bool = False) -> MoEWeightLayout:
    """Build the B12x decode operands. NVFP4 prefill uses ``cutlass_nvfp4``.

    For NVFP4, the context factor ``w1_weight_scale_2`` is the reconciled FC1
    multiplier for both up and gate (``fc31_alpha * fc31_input_scale``).
    ``w2_weight_scale_2`` is ``fc2_alpha * fc2_input_scale``. W4A16 consumes
    normalized block scales directly.
    """
    ratio = 2 if params.is_gated else 1
    if params.is_gated and params.fc1_rows % 128:
        raise ValueError(
            f"Gated NVFP4 FC1 needs 2 * inter_part divisible by 128, got {params.fc1_rows}"
        )
    per_half_alignment = 128 // ratio
    fc1_rows = wt.round_up(params.fc1_rows, 128)
    fc2_k = fc1_rows // ratio
    w4a16 = force_w4a16 or params.w4a16
    w1_base = nvfp4_block_scale_weight_transform(((-2, 128),))
    w2_base = nvfp4_block_scale_weight_transform(((-1, per_half_alignment // 2),))

    def scale(rows: int, cols: int, factor: str) -> wt.WeightTransform:
        scale_factor = () if w4a16 else (_B12xExpertScale(factor, params.num_experts),)
        return _transform(
            _FP8,
            wt.DtypeView(_U8),
            wt.Pad(aligns=((-2, 128), (-1, 4))),
            SWIZZLE_128X4,
            wt.DtypeView(_FP8),
            *scale_factor,
            wt.StridedView(
                "reshape",
                (
                    params.num_experts,
                    wt.round_up(rows, 128) // 128,
                    wt.round_up(cols, 64) // 64,
                    32,
                    4,
                    4,
                ),
            ),
            wt.StridedView("permute_view", perm=(3, 4, 1, 5, 2, 0)),
        )

    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(1, 64, 128, per_half_alignment),
        _transform(_U8, *w1_base.steps, wt.DtypeView(_U8)),
        _transform(_U8, *w2_base.steps, wt.DtypeView(_U8)),
        scale(fc1_rows, params.hidden_size, "w1_weight_scale_2"),
        scale(params.hidden_size, fc2_k, "w2_weight_scale_2"),
    )


def _cutedsl_mxfp8(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("CuTe DSL MXFP8 requires a gated FC1")
    if params.with_bias:
        raise ValueError("CuTe DSL MXFP8 does not support expert bias")
    if params.inter_part % 128:
        raise ValueError("CuTe DSL MXFP8 inter_part must be a multiple of 128")
    # The fused FC12 kernel gathers 16 UE8M0 scales, each covering 32 K elements.
    fc1_k = 16 * 32
    if params.hidden_size % fc1_k:
        raise ValueError(f"CuTe DSL MXFP8 hidden_size must be a multiple of {fc1_k}")
    interleave = _interleave(params, 64)
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(128, fc1_k, 128, 128),
        _transform(_FP8, *(interleave or (ROW_MAJOR_2D,))),
        _transform(_FP8, ROW_MAJOR_2D),
        mxfp8_block_scale_sf_transform(params.mxfp8_scale_dtype, row_steps=interleave),
        mxfp8_block_scale_sf_transform(params.mxfp8_scale_dtype),
    )
