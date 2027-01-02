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
"""CUTLASS grouped-GEMM MoE weight layouts (``fused_moe/cutlass/``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from tensorrt_llm._torch.moe.core.cutlass.unquantized import (
    CutlassUnquantizedMoEWeights,
    validate_cutlass_unquantized_packed_layout,
)
from tensorrt_llm.math_utils import ceil_div

from .. import transform as wt
from ..common import (
    ROW_MAJOR_2D,
    SWIZZLE_128X4,
    Fp8FusedShardRequant,
    cutlass_int8_woq_steps,
    cutlass_wint4_afp8_sm89_steps,
    group_scale_interleave,
    mxfp8_block_scale_sf_transform,
    nvfp4_block_scale_sf_transform,
    nvfp4_block_scale_weight_transform,
)
from .spec import (
    _BF16,
    _FP8,
    _FP16,
    _FP32,
    _I8,
    _I32,
    _I64,
    _U8,
    MoEAlignments,
    MoEWeightLayout,
    _LayoutParams,
    _pad_each_half,
    _transform,
)


def _cutlass_identity_bias(
    params: _LayoutParams, *steps: wt.TransformPrimitive
) -> wt.WeightTransform | None:
    if not params.with_bias:
        return None
    return _transform(params.act_dtype, wt.DtypeView(params.act_dtype), *steps)


def _cutlass_unquantized(params: _LayoutParams) -> MoEWeightLayout:
    weight = _transform(params.act_dtype, ROW_MAJOR_2D)
    bias = _cutlass_identity_bias(params)
    return MoEWeightLayout(
        params.up_gate, MoEAlignments(), weight, weight, fc1_bias=bias, fc2_bias=bias
    )


def build_cutlass_unquantized_launch_layout(
    *,
    act_dtype: torch.dtype = _BF16,
    is_gated: bool = True,
    with_bias: bool = False,
) -> MoEWeightLayout:
    """Build the ``MoEWeightLayout`` contract for CUTLASS unquantized MoE weights."""
    if act_dtype not in (_BF16, _FP16):
        raise TypeError(f"Cutlass unquantized MoE requires bfloat16 or float16, got {act_dtype}")
    weight = _transform(act_dtype, ROW_MAJOR_2D)
    bias = _transform(act_dtype, wt.DtypeView(act_dtype)) if with_bias else None
    return MoEWeightLayout(
        "up_gate" if is_gated else "single",
        MoEAlignments(),
        weight,
        weight,
        fc1_bias=bias,
        fc2_bias=bias,
    )


def assert_cutlass_unquantized_weights_match_layout(
    weights: CutlassUnquantizedMoEWeights, layout: MoEWeightLayout
) -> None:
    """Assert that a ``CutlassUnquantizedMoEWeights`` bundle matches ``layout``'s contract."""
    assert isinstance(layout, MoEWeightLayout), (
        f"layout must be MoEWeightLayout, got {type(layout).__name__}"
    )
    assert (layout.fc1_bias is None) == (layout.fc2_bias is None), (
        "CUTLASS unquantized MoE layout must enable both fc1_bias and fc2_bias or neither"
    )
    is_gated = layout.fc1_half_order != "single"
    validate_cutlass_unquantized_packed_layout(weights, is_gated=is_gated)
    if weights.layout is not None:
        assert isinstance(weights.layout, MoEWeightLayout), (
            f"weights.layout must be MoEWeightLayout, got {type(weights.layout).__name__}"
        )
        if weights.layout.fingerprint() != layout.fingerprint():
            raise AssertionError(
                "CUTLASS unquantized MoE weight layout mismatch:\n"
                f"{weights.layout.diff_summary(layout)}"
            )

    num_experts = weights.local_num_experts
    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    fc1_rows = (2 if is_gated else 1) * inter
    for name, actual, transform, logical_shape in (
        ("fc1_weight", weights.fc1_weight, layout.fc1_weight, (num_experts, fc1_rows, hidden)),
        ("fc2_weight", weights.fc2_weight, layout.fc2_weight, (num_experts, hidden, inter)),
    ):
        probe = transform.apply(
            torch.empty(logical_shape, dtype=transform.input_dtype, device="meta")
        )
        assert actual.dtype == probe.dtype, (
            f"{name} dtype {actual.dtype} does not match expected {probe.dtype}"
        )
        assert actual.shape == probe.shape, (
            f"{name} shape {tuple(actual.shape)} does not match expected {tuple(probe.shape)}"
        )

    for name, bias, transform, rows in (
        ("fc1_bias", weights.fc1_bias, layout.fc1_bias, fc1_rows),
        ("fc2_bias", weights.fc2_bias, layout.fc2_bias, hidden),
    ):
        assert (bias is not None) == (transform is not None), (
            f"{name} presence ({bias is not None}) disagrees with layout ({transform is not None})"
        )
        if bias is not None and transform is not None:
            probe = transform.apply(
                torch.empty((num_experts, rows), dtype=transform.input_dtype, device="meta")
            )
            assert bias.dtype == probe.dtype and tuple(bias.shape) == tuple(probe.shape), (
                f"{name} must be {probe.dtype} with shape {tuple(probe.shape)}, "
                f"got {bias.dtype} {tuple(bias.shape)}"
            )


def _cutlass_fp8_qdq(params: _LayoutParams) -> MoEWeightLayout:
    fc1_pad: tuple[wt.TransformPrimitive, ...] = ()
    fc2_pad: tuple[wt.TransformPrimitive, ...] = ()
    bias_pad: tuple[wt.TransformPrimitive, ...] = ()
    if params.fp8_qdq_cutlass:
        if params.hidden_size % 32:
            raise ValueError("CUTLASS FP8 QDQ requires hidden_size divisible by 32")
        # The kernel takes its gate offset from FC2 K. Keep one padded FC2-width
        # slot per FC1 projection, including its bias.
        rows = wt.Pad(aligns=((-2, 32),))
        if params.is_gated:
            fc1_pad = (
                wt.ReshapePermute(((2, -1), (-1,)), (0, 1, 2), out_groups=((0,), (1,), (2,))),
                rows,
                wt.ReshapePermute(((2,), (-1,), (-1,)), (0, 1, 2), out_groups=((0, 1), (2,))),
            )
            bias_pad = _pad_each_half(32)
        else:
            fc1_pad = (rows,)
            bias_pad = (wt.Pad(aligns=((-1, 32),)),)
        fc2_pad = (wt.Pad(aligns=((-1, 32),)),)
    requant = Fp8FusedShardRequant(
        params.act_dtype,
        num_shards=2 if params.is_gated else 1,
        tag=params.up_gate,
        preserve_odd_tail=not params.is_gated,
    )
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(),
        _transform(_FP8, requant, *fc1_pad, ROW_MAJOR_2D),
        _transform(_FP8, *fc2_pad, ROW_MAJOR_2D),
        fc1_bias=_cutlass_identity_bias(params, *bias_pad),
        fc2_bias=_cutlass_identity_bias(params),
    )


def _scale_input_aliases(act_dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    return tuple(dtype for dtype in (_FP16, _BF16, _FP32) if dtype != act_dtype)


def _cutlass_int8_woq(params: _LayoutParams) -> MoEWeightLayout:
    steps = cutlass_int8_woq_steps()
    padded_inter = wt.round_up(params.inter_part, 64)
    padded_fc1 = padded_inter * (2 if params.is_gated else 1)
    fc1 = _transform(
        _I8, *steps, wt.StridedView("reshape", (params.num_experts, params.hidden_size, padded_fc1))
    )
    fc2 = _transform(
        _I8,
        *steps,
        wt.StridedView("reshape", (params.num_experts, padded_inter, params.hidden_size)),
    )
    # V1 pads each per-channel FC1 scale half to 64 with 1.0 so downstream
    # reciprocals on zero-padded rows stay finite.
    if params.is_gated:
        fc1_scale_steps = _pad_each_half(64, value=1.0)
    else:
        fc1_scale_steps = (
            wt.Pad(aligns=((-1, 64),), value=1.0),
            wt.ReshapePermute(in_factors=((padded_inter,),), perm=(0,)),
        )
    scale_aliases = _scale_input_aliases(params.act_dtype)
    fc1_scale = _transform(
        params.act_dtype,
        wt.CastValue(params.act_dtype),
        *fc1_scale_steps,
        input_dtype_aliases=scale_aliases,
    )
    fc2_scale = _transform(
        params.act_dtype,
        wt.ReshapePermute(in_factors=((params.hidden_size,),), perm=(0,)),
        wt.CastValue(params.act_dtype),
        input_dtype_aliases=scale_aliases,
    )
    return MoEWeightLayout(
        params.up_gate, MoEAlignments(64, 1, 1, 64), fc1, fc2, fc1_scale, fc2_scale
    )


@dataclass(frozen=True)
class _WInt4ScaleNormalization:
    """Normalize checkpoint group scales in FP32 before rounding to kernel storage."""

    factor: str
    divisor_dtype: torch.dtype

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, torch.Tensor | float] | None = None
    ) -> torch.Tensor:
        if ctx is None or self.factor not in ctx:
            raise KeyError(f"Missing WInt4 scale divisor {self.factor!r}")
        divisor = torch.as_tensor(ctx[self.factor], dtype=self.divisor_dtype, device=x.device)
        if divisor.numel() == 1:
            divisor = divisor.reshape(())
        elif x.ndim == 3 and divisor.size(0) == x.size(0) and divisor.numel() == x.size(0):
            divisor = divisor.reshape(-1, 1, 1)
        else:
            raise ValueError(f"{self.factor} must be a scalar or have one value per expert")
        return x.float() / divisor.float()

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "WInt4ScaleNormalization",
            "factor": self.factor,
            "divisor_dtype": str(self.divisor_dtype).removeprefix("torch."),
        }


def _cutlass_wint4_afp8(params: _LayoutParams) -> MoEWeightLayout:
    """ModelOpt inputs pack N and custom inputs pack K on SM89 and SM90.

    ModelOpt bytes may be uint8 or int8; kernel weights remain int8.
    Each expert's unpacked (N, K) matrix is stored as (N // 2, K) for ModelOpt
    and (N, K // 2) for custom checkpoints.
    Vanilla scales require a scalar or per-expert divisor in the transform context.
    Use the max of w3 and w1 weight_scale_2 for fc31_weight_scale_2 and the w2
    divisor for fc2_weight_scale_2. Custom checkpoints store the normalized scale.
    """
    sm = 90 if params.sm is None else params.sm
    if sm not in (89, 90):
        raise ValueError(f"WInt4 AFP8 layout does not support SM{sm}")
    if not params.is_gated:
        raise ValueError("WInt4 AFP8 requires a gated FC1")
    if params.hidden_size % 128 or params.inter_part % 128:
        raise ValueError("WInt4 AFP8 reduction dimensions must be divisible by 128")

    def weight(rows: int, cols: int) -> wt.WeightTransform:
        packed_rows, packed_cols = (rows, cols // 2) if params.wint4_custom else (rows // 2, cols)
        if sm == 89:
            steps = cutlass_wint4_afp8_sm89_steps(
                (params.num_experts, rows, cols),
                packed_axis=-1 if params.wint4_custom else -2,
            )
        elif params.wint4_custom:
            steps = ()
        else:
            steps = (wt.BitUnpack(4, axis=-2), wt.BitPack(4, _I8))
        return _transform(
            _I8,
            wt.ReshapePermute(in_factors=((packed_rows,), (packed_cols,)), perm=(0, 1)),
            *steps,
            input_dtype_aliases=() if params.wint4_custom else (_U8,),
        )

    def scale(cols: int, factor: str) -> wt.WeightTransform:
        tile = 1
        if sm == 90:
            if cols % 512 == 0:
                tile = 4
            elif cols % 256 == 0:
                tile = 2
        normalize = () if params.wint4_custom else (_WInt4ScaleNormalization(factor, _FP32),)
        return _transform(
            params.act_dtype,
            *normalize,
            wt.CastValue(_FP16 if sm == 89 else _BF16),
            group_scale_interleave(tile),
            wt.DtypeView(params.act_dtype),
            input_dtype_aliases=_scale_input_aliases(params.act_dtype),
        )

    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(128, 128, 128, 128),
        weight(params.fc1_rows, params.hidden_size),
        weight(params.hidden_size, params.inter_part),
        scale(params.hidden_size, "fc31_weight_scale_2"),
        scale(params.inter_part, "fc2_weight_scale_2"),
    )


def _cutlass_mxfp4_biases(
    params: _LayoutParams, alignments: MoEAlignments
) -> tuple[wt.WeightTransform | None, wt.WeightTransform | None]:
    if not params.with_bias:
        return None, None

    # The kernel splits FC1 at the padded half width, so pad each half independently.
    fc1 = _transform(params.act_dtype, *_pad_each_half(alignments.fc1_n))
    fc2 = _transform(params.act_dtype, wt.Pad(aligns=((-1, alignments.fc2_n),)))
    return fc1, fc2


def prepare_wfp4_a16_tp_shard(
    tensor: torch.Tensor,
    *,
    projection: Literal["fc1", "fc2"],
    component: Literal["weight", "scale", "bias"],
    hidden_size: int,
    intermediate_size: int,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> torch.Tensor:
    """Prepare one checkpoint operand for the SM90 WFP4A16 layout.

    Supply one FC1 half or the full FC2 tensor, optionally batched over experts.
    Concatenate prepared FC1 halves in layout order before packing. All operands
    use the same interval in intermediate channels, starting on a 32-value
    scale group. FC2 bias is replicated across TP ranks.
    """
    if not 0 <= tp_rank < tp_size or min(hidden_size, intermediate_size // tp_size) <= 0:
        raise ValueError("Expected positive WFP4A16 dimensions and a valid TP rank")
    if component not in ("weight", "scale", "bias") or projection not in ("fc1", "fc2"):
        raise ValueError(f"Invalid WFP4A16 operand {projection} {component}")
    bias = component == "bias"
    if not bias and tensor.dtype != _U8:
        raise TypeError("WFP4A16 weights and group scales must be uint8")
    fc1 = projection == "fc1"
    rows, cols = (intermediate_size, hidden_size) if fc1 else (hidden_size, intermediate_size)
    group = 32 if component == "scale" else 2
    shape = (rows,) if bias else (rows, ceil_div(cols, group))
    if tensor.shape[-len(shape) :] != shape:
        raise ValueError(f"Expected WFP4A16 {projection} {component} trailing shape {shape}")
    padded_hidden = wt.round_up(hidden_size, 128)
    if bias and not fc1:
        return wt.Pad(exact_sizes=((-1, padded_hidden),)).apply(tensor)

    padded_inter = wt.round_up(intermediate_size // tp_size, 128)
    shard_channels = wt.round_up(ceil_div(intermediate_size, tp_size), 32)
    if shard_channels > padded_inter:
        raise ValueError("WFP4A16 intermediate channels do not fit the padded TP slots")

    local_rows, local_cols = (padded_inter, padded_hidden) if fc1 else (padded_hidden, padded_inter)
    target = (local_rows,) if bias else (local_rows, local_cols // group)
    axis = -2 if fc1 and not bias else -1
    width = shard_channels if fc1 else shard_channels // group
    extent = tensor.size(axis)
    start = min(tp_rank * width, extent)
    shard = tensor.narrow(axis, start, min(width, extent - start))
    return wt.Pad(exact_sizes=tuple(enumerate(target, -len(target)))).apply(shard)


def _cutlass_wfp4_a16(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("WFP4A16 requires a gated FC1")
    if params.sm not in (None, 90):
        raise ValueError("WFP4A16 requires SM90")
    weight = _transform(_U8, ROW_MAJOR_2D)
    scale = _transform(_U8, wt.CastValue(_BF16), group_scale_interleave(4), wt.CastValue(_U8))
    alignments = MoEAlignments(128, 128, 128, 128)
    bias1, bias2 = _cutlass_mxfp4_biases(params, alignments)
    return MoEWeightLayout(params.up_gate, alignments, weight, weight, scale, scale, bias1, bias2)


def _cutlass_nvfp4(params: _LayoutParams, *, swizzle: bool = True) -> MoEWeightLayout:
    ratio = 2 if params.is_gated else 1
    if params.is_gated and params.fc1_rows % 128:
        raise ValueError(
            f"Gated NVFP4 FC1 needs 2 * inter_part divisible by 128, got {params.fc1_rows}"
        )
    per_half_alignment = 128 // ratio
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(1, 64, 128 if swizzle else 1, per_half_alignment),
        nvfp4_block_scale_weight_transform(((-2, 128),)),
        nvfp4_block_scale_weight_transform(((-1, per_half_alignment // 2),)),
        nvfp4_block_scale_sf_transform(swizzle=swizzle),
        nvfp4_block_scale_sf_transform(swizzle=swizzle, pad_rows=swizzle),
    )


def _cutlass_mxfp4(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("CUTLASS MXFP4 requires a gated FC1")
    weight = _transform(_U8, wt.DtypeView(_I64), output_dtype=_I64)
    scale = _transform(_U8, SWIZZLE_128X4, wt.DtypeView(_I32), output_dtype=_I32)
    alignments = MoEAlignments(128, 128, 128, 128, pad_before_tp=True)
    bias1, bias2 = _cutlass_mxfp4_biases(params, alignments)
    return MoEWeightLayout(params.up_gate, alignments, weight, weight, scale, scale, bias1, bias2)


def _cutlass_mxfp8(params: _LayoutParams) -> MoEWeightLayout:
    if params.hidden_size % 128 or params.inter_part % 128:
        raise ValueError("CUTLASS MXFP8 hidden_size and inter_part must be multiples of 128")
    weight = _transform(_FP8, ROW_MAJOR_2D)
    scale = mxfp8_block_scale_sf_transform(params.mxfp8_scale_dtype)
    bias = _cutlass_identity_bias(params)
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(128, 128, 128, 128),
        weight,
        weight,
        scale,
        scale,
        bias,
        bias,
    )
