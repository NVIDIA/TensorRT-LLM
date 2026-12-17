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
"""Triton dense and MXFP4 MoE weight layouts (``fused_moe_triton.py``)."""

from __future__ import annotations

import torch

from .. import transform as wt
from ..common import COL_MAJOR_2D, SWIZZLE_128X4, Fp8FusedShardRequant
from .spec import (
    _BF16,
    _FP8,
    _FP16,
    _FP32,
    _U8,
    MoEAlignments,
    MoEWeightLayout,
    _interleave,
    _LayoutParams,
    _pad_each_half,
    _transform,
)

# The compressed BF16 mantissa/sign placement for eight FP4 values in one
# Hopper MMA v3 word. Each entry is the source bit at that output position;
# the upper 16-bit half mirrors the lower 16-bit half offset by +4 bits.
# fmt: off
HOPPER_MXFP4_BITS = (
    16, 17, 18,  8,  9, 10,  0,  1,  2, 19, 25, 26, 11, 24, 27,  3,
    20, 21, 22, 12, 13, 14,  4,  5,  6, 23, 29, 30, 15, 28, 31,  7,
)
# fmt: on


def _triton_bias_layouts(
    params: _LayoutParams, alignments: MoEAlignments
) -> tuple[wt.WeightTransform | None, wt.WeightTransform | None]:
    if not params.with_bias:
        return None, None
    fc1_pad = _pad_each_half(alignments.fc1_n) if alignments.fc1_n > 1 else ()
    fc2_pad = (wt.Pad(aligns=((-1, alignments.fc2_n),)),) if alignments.fc2_n > 1 else ()
    cast = wt.CastValue(_FP32)
    checkpoint_dtypes = (_BF16, _FP16)
    tp_divide = (wt.AffineScale(float(params.tp_size), op="div"),) if params.tp_size > 1 else ()
    fc1 = _transform(
        _FP32, cast, *fc1_pad, wt.interleave_rows(1, -1), input_dtype_aliases=checkpoint_dtypes
    )
    fc2 = _transform(
        _FP32,
        cast,
        *fc2_pad,
        *tp_divide,
        wt.ReshapePermute(in_factors=((-1,),), perm=(0,)),
        input_dtype_aliases=checkpoint_dtypes,
    )
    return fc1, fc2


def _triton_dense_layout(params: _LayoutParams, dtype: torch.dtype) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("Dense Triton MoE requires a gated FC1")
    quantize = (
        (Fp8FusedShardRequant(params.act_dtype, num_shards=2, tag=params.gate_up),)
        if dtype == _FP8
        else ()
    )
    interleave = _interleave(params, 1, -1)
    alignments = MoEAlignments()
    bias1, bias2 = _triton_bias_layouts(params, alignments)
    return MoEWeightLayout(
        params.gate_up,
        alignments,
        _transform(dtype, *quantize, wt.transpose_2d(), *interleave, COL_MAJOR_2D),
        _transform(dtype, wt.transpose_2d(), COL_MAJOR_2D),
        fc1_bias=bias1,
        fc2_bias=bias2,
    )


def _triton_mxfp4_hopper(
    num_warps: int,
) -> tuple[tuple[wt.TransformPrimitive, ...], tuple[wt.TransformPrimitive, ...]]:
    # Incoming loader shape is [E, K_bytes, N]. Both Hopper layouts work
    # internally with N before K and return the transpose view of the result.
    transpose = wt.transpose_2d()
    transpose_view = wt.StridedView("transpose_2d")
    weight = (
        transpose,
        wt.Pad(aligns=((-2, 256), (-1, 64))),
        wt.ReshapePermute(
            in_factors=((-1, 1, 2, 4, 2, 1), (-1, 4, 2, 4, 1, 1)),
            perm=(0, 3, 6, 10, 4, 9, 7, 1, 8, 2, 5, 11),
            out_groups=((0, 1), (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
        ),
        wt.BitPermute(HOPPER_MXFP4_BITS, word_bits=32),
        transpose_view,
    )
    scale = (
        transpose,
        wt.Pad(aligns=((-2, 32 * num_warps), (-1, 2))),
        wt.ReshapePermute(
            in_factors=((-1, 2, num_warps, 2, 8), (-1, 2)),
            perm=(0, 2, 5, 1, 4, 6, 3),
            out_groups=((0, 1), (2, 3, 4, 5, 6)),
        ),
        transpose_view,
    )
    return weight, scale


def _triton_mxfp4_blackwell(
    experts: int, rows: int, cols: int
) -> tuple[tuple[wt.TransformPrimitive, ...], tuple[wt.TransformPrimitive, ...]]:
    # Native Blackwell leaves the extra value-buffer padding unspecified.
    # The reference has deterministic zero-fill, so compare only the populated
    # value extent when the native contract leaves this tail unwritten.
    weight = (wt.Pad(aligns=((-2, 128),)), COL_MAJOR_2D)
    padded_rows = wt.round_up(rows, 128)
    padded_scale_cols = wt.round_up(cols // 32, 8)
    scale = (
        wt.Pad(aligns=((-2, 8), (-1, 128))),
        wt.transpose_2d(),
        SWIZZLE_128X4,
        wt.StridedView(
            "reshape", (1, experts * (padded_rows // 128), padded_scale_cols // 4, 2, 256)
        ),
    )
    return weight, scale


def _triton_mxfp4(params: _LayoutParams, *, default_sm: int = 100) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("Triton MXFP4 requires a gated FC1")
    alignments = MoEAlignments(128, 128, 256, 128, pad_before_tp=True)
    transpose = wt.transpose_2d()
    fc1_prefix = (transpose, wt.interleave_rows(1, -1))
    fc2_prefix = (transpose,)
    sm = default_sm if params.sm is None else params.sm
    if sm < 90 or not params.triton_swizzle:
        weight1 = weight2 = (COL_MAJOR_2D,)
        scale1 = scale2 = ()
    elif sm < 100:
        weight1, scale1 = _triton_mxfp4_hopper(params.triton_num_warps)
        weight2, scale2 = weight1, scale1
    else:
        weight1, scale1 = _triton_mxfp4_blackwell(
            params.num_experts,
            wt.round_up(params.fc1_rows, 256),
            wt.round_up(params.hidden_size, 128),
        )
        weight2, scale2 = _triton_mxfp4_blackwell(
            params.num_experts,
            wt.round_up(params.hidden_size, 256),
            wt.round_up(params.inter_part, 128),
        )
    bias1, bias2 = _triton_bias_layouts(params, alignments)
    return MoEWeightLayout(
        params.gate_up,
        alignments,
        _transform(_U8, *fc1_prefix, *weight1),
        _transform(_U8, *fc2_prefix, *weight2),
        _transform(_U8, *fc1_prefix, *scale1),
        _transform(_U8, *fc2_prefix, *scale2),
        fc1_bias=bias1,
        fc2_bias=bias2,
    )
