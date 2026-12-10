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
"""TRTLLM-Gen MoE weight layouts and NVFP4 bundle verification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from tensorrt_llm._torch.moe.core.trtllm_gen.mxfp4 import (
    TrtllmGenMxfp4Weights,
    validate_trtllm_gen_mxfp4_packed_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import TrtllmGenNvfp4Weights
from tensorrt_llm._torch.utils import ActivationType, ActType_TrtllmGen

from .. import transform as wt
from ..common import SWIZZLE_128X4 as _SWIZZLE
from ..common import TRTLLM_GEN_BIAS_SHUFFLE as _BIAS_SHUFFLE
from ..common import TRTLLM_GEN_ROW_SHUFFLE as _ROW_SHUFFLE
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
    _transform,
)

__all__ = [
    "assert_trtllm_gen_mxfp4_weights_match_layout",
    "assert_trtllm_gen_nvfp4_weights_match_layout",
    "build_trtllm_gen_mxfp4_launch_layout",
    "build_trtllm_gen_nvfp4_launch_layout",
    "build_trtllm_gen_nvfp4_weight_layout",
    "derive_trtllm_gen_nvfp4_scale_c",
    "prepare_trtllm_gen_nvfp4_tp_shard",
]

_NVFP4_SF_GROUP = 16
_MXFP4_SF_GROUP = 32


@dataclass(frozen=True)
class _PackBf16Experts:
    """V1 keeps an empty EPLB host stack in its creation layout [0, M, K]."""

    steps: tuple[wt.TransformPrimitive, ...]

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        if x.ndim == 3 and x.size(0) == 0:
            return x
        for step in self.steps:
            x = step.apply(x, ctx)
        return x

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "PackBf16Experts",
            "preserve_empty_expert_stack": True,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class _Nvfp4Layout(MoEWeightLayout):
    scale_group_size: int = _NVFP4_SF_GROUP
    launch_shape: tuple[int, int] | None = None  # (packed hidden, intermediate per rank)

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            "scale_group_size": self.scale_group_size,
            **({"launch_shape": list(self.launch_shape)} if self.launch_shape is not None else {}),
        }


@dataclass(frozen=True)
class _Mxfp4Layout(MoEWeightLayout):
    launch_shape: tuple[int, int] | None = None  # (hidden_size, padded intermediate per rank)

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            **({"launch_shape": list(self.launch_shape)} if self.launch_shape is not None else {}),
        }


def _bf16_trtllm_gen(params: _LayoutParams) -> MoEWeightLayout:
    block_major_k = wt.ReshapePermute(
        in_factors=((-1,), (-1, 64)),
        perm=(1, 0, 2),
        out_groups=((0,), (1,), (2,)),
    )
    steps = (_ROW_SHUFFLE, block_major_k)
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(64, 64, 64, 64),
        _transform(_BF16, _PackBf16Experts((*_interleave(params, 1), *steps))),
        _transform(_BF16, _PackBf16Experts(steps)),
    )


def derive_trtllm_gen_nvfp4_scale_c(
    fc2_input_scale: torch.Tensor,
    fc31_up_alpha: torch.Tensor,
    *,
    activation: Literal["relu2", "silu", "situ", "swiglu", "geglu"],
) -> torch.Tensor:
    """Compute one FC1 scaleC per expert from scalar quantScaleC and up dequant."""
    if activation in ("relu2", "silu", "situ"):
        return fc2_input_scale.expand_as(fc31_up_alpha).contiguous()
    if activation in ("swiglu", "geglu"):
        return fc2_input_scale * fc31_up_alpha
    raise ValueError(f"Unknown TRTLLM-Gen NVFP4 activation {activation}")


def _trtllm_gen_nvfp4_padded_alignments(hidden_size: int, inter_part: int) -> MoEAlignments:
    if hidden_size > 1024 and hidden_size % 256:
        weight_align, hidden_align = 256, 256
    elif wt.round_up(inter_part, 32) % 128:
        weight_align, hidden_align = 128, 32
    else:
        weight_align, hidden_align = 32, 32
    return MoEAlignments(weight_align, hidden_align, weight_align, weight_align)


def _trtllm_gen_nvfp4(
    params: _LayoutParams, *, variant: Literal["padded", "base", "w4a8"] = "padded"
) -> MoEWeightLayout:
    if variant != "padded" and not params.is_gated:
        raise ValueError("Unpadded TRTLLM-Gen NVFP4 requires a gated FC1")
    if variant == "w4a8" and params.with_bias:
        raise ValueError("TRTLLM-Gen W4A8 NVFP4 does not consume bias")
    if variant == "padded":
        alignments = _trtllm_gen_nvfp4_padded_alignments(params.hidden_size, params.inter_part)
        fc1_k = wt.round_up(params.hidden_size, alignments.fc1_k)
        fc2_rows = wt.round_up(params.hidden_size, alignments.fc2_n)
        # The 128x4 scale swizzle consumes four group-16 scale columns per tile.
        if fc1_k % (4 * _NVFP4_SF_GROUP) or fc2_rows % 128:
            raise ValueError(
                f"Padded TRTLLM-Gen NVFP4 needs FC1 K ({fc1_k}) divisible by 64 "
                f"and FC2 rows ({fc2_rows}) divisible by 128"
            )
    else:
        # Base methods shuffle the original fixed-width storage. They do not
        # apply the shape-dependent padding implemented by the padded method.
        alignment = 128 if variant == "w4a8" else 64
        if params.hidden_size % 128 or params.inter_part % alignment:
            raise ValueError(
                f"Unpadded TRTLLM-Gen NVFP4 needs hidden_size divisible by 128 and "
                f"inter_part divisible by {alignment}"
            )
        alignments = MoEAlignments(alignment, alignment, 128, alignment)
    bias_dtype = (_FP32 if variant == "padded" else params.act_dtype) if params.with_bias else None
    scale_cols = (
        (
            wt.round_up(params.hidden_size, alignments.fc1_k) // 32,
            wt.round_up(params.inter_part, alignments.fc2_k) // 32,
        )
        if variant == "w4a8"
        else None
    )
    return _trtllm_gen_nvfp4_storage(
        params.up_gate,
        alignments,
        bias_dtype,
        bias_dtype,
        scale_cols=scale_cols,
        padded_params=params if variant == "padded" else None,
    )


def _trtllm_gen_nvfp4_storage(
    half_order: Literal["up_gate", "single"],
    alignments: MoEAlignments,
    fc1_bias_dtype: torch.dtype | None,
    fc2_bias_dtype: torch.dtype | None,
    *,
    scale_cols: tuple[int, int] | None = None,
    padded_params: _LayoutParams | None = None,
    launch_shape: tuple[int, int] | None = None,
) -> MoEWeightLayout:
    interleave = (wt.interleave_rows(1),) if half_order == "up_gate" else ()
    bias1 = bias2 = None
    if fc1_bias_dtype is not None:
        bias_interleave = (wt.interleave_rows(1, -1),) if interleave else ()
        fc1_prepare = ()
        if padded_params is not None:
            # Interleaving first leaves both halves' missing channels together at the tail.
            rows = wt.round_up(padded_params.inter_part, alignments.fc1_n) * (
                2 if interleave else 1
            )
            fc1_prepare = (wt.Pad(exact_sizes=((-1, rows),)), wt.CastValue(_FP32))
        bias1 = _transform(
            fc1_bias_dtype,
            *bias_interleave,
            *fc1_prepare,
            _BIAS_SHUFFLE,
            wt.AffineScale("fc31_alpha", "div", factor_axis=-2),
            input_dtype_aliases=(_BF16, _FP16) if padded_params is not None else (),
        )
    if fc2_bias_dtype is not None:
        prepare = (
            (
                wt.Pad(aligns=((-1, alignments.fc2_n),)),
                wt.AffineScale(padded_params.tp_size, "div"),
                wt.CastValue(_FP32),
            )
            if padded_params is not None
            else ()
        )
        bias2 = _transform(
            fc2_bias_dtype,
            *prepare,
            _BIAS_SHUFFLE,
            wt.AffineScale("fc2_alpha", "div", factor_axis=-2),
            input_dtype_aliases=(_BF16, _FP16) if padded_params is not None else (),
        )
    fc1_scale_guard = (
        (wt.ReshapePermute(in_factors=((-1,), (scale_cols[0],)), perm=(0, 1)),)
        if scale_cols is not None
        else ()
    )
    fc2_scale_guard = (
        (wt.ReshapePermute(in_factors=((-1,), (scale_cols[1],)), perm=(0, 1)),)
        if scale_cols is not None
        else ()
    )
    return _Nvfp4Layout(
        half_order,
        alignments,
        _transform(_U8, *interleave, _ROW_SHUFFLE),
        _transform(_U8, _ROW_SHUFFLE),
        _transform(_FP8, *fc1_scale_guard, *interleave, _ROW_SHUFFLE, _SWIZZLE),
        _transform(_FP8, *fc2_scale_guard, _ROW_SHUFFLE, _SWIZZLE),
        bias1,
        bias2,
        scale_group_size=32 if scale_cols is not None else _NVFP4_SF_GROUP,
        launch_shape=launch_shape,
    )


def _trtllm_gen_mxfp4_layout(params: _LayoutParams, *, fp8_act: bool = False) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("TRTLLM-Gen MXFP4 requires a gated FC1")
    slot_rows = wt.round_up(params.inter_part, 128)
    if (
        params.intermediate_size is not None
        and params.intermediate_size > slot_rows * params.tp_size
    ):
        raise ValueError(
            f"TRTLLM-Gen MXFP4 intermediate_size {params.intermediate_size} exceeds "
            f"the {params.tp_size} FC1 slots of {slot_rows} rows per half"
        )
    interleave = wt.interleave_rows(1)
    bias1 = bias2 = None
    if params.with_bias:
        scale1 = (
            (wt.AffineScale("fc31_input_gate_dequant", "div", factor_axis=-2),) if fp8_act else ()
        )
        scale2 = (wt.AffineScale("fc2_input_dequant", "div", factor_axis=-2),) if fp8_act else ()
        bias1 = _transform(
            _FP32,
            wt.CastValue(_FP32),
            wt.interleave_rows(1, -1),
            wt.Pad(exact_sizes=((-1, 2 * slot_rows),)),
            _BIAS_SHUFFLE,
            *scale1,
            input_dtype_aliases=(_BF16, _FP16),
        )
        bias2 = _transform(
            _FP32,
            wt.CastValue(_FP32),
            wt.Pad(aligns=((-1, 128),)),
            wt.AffineScale(params.tp_size, "div"),
            _BIAS_SHUFFLE,
            *scale2,
            input_dtype_aliases=(_BF16, _FP16),
        )
    return MoEWeightLayout(
        params.up_gate,
        # A shard must contain whole 32-value scale groups. Whole-group
        # shards keep their logical TP offsets and are padded locally.
        MoEAlignments(
            128,
            512,
            128,
            128,
            pad_before_tp=(
                params.inter_part % 32 != 0
                or (
                    params.intermediate_size is not None
                    and params.intermediate_size % params.tp_size != 0
                )
            ),
        ),
        _transform(_U8, interleave, _ROW_SHUFFLE),
        _transform(_U8, _ROW_SHUFFLE),
        _transform(_U8, interleave, _ROW_SHUFFLE, _SWIZZLE),
        _transform(_U8, _ROW_SHUFFLE, _SWIZZLE),
        bias1,
        bias2,
    )


def prepare_trtllm_gen_nvfp4_tp_shard(
    tensor: torch.Tensor,
    *,
    projection: Literal["fc1", "fc2"],
    hidden_size: int,
    intermediate_size: int,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """Prepare a padded V1 NVFP4 checkpoint operand before the packing recipe.

    Pass one unpadded FC1 half (up or gate) or FC2 tensor, with optional leading
    expert dimensions. ``uint8`` carries two FP4 codes per byte; E4M3FN carries
    one scale per 16 K values, including a partial tail group.
    ``intermediate_size`` is the global width.
    Concatenate the two prepared gated FC1 halves in layout order before packing.
    In the V1 FC2 fallback, the loader computes shard boundaries independently
    for weights and scales. For I=720, TP=2, rank 1 starts at weight byte 192
    (channel 384) and scale column 23. This helper reproduces those offsets.
    """
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"Invalid TP rank {tp_rank} for size {tp_size}")
    if min(hidden_size, intermediate_size) <= 0:
        raise ValueError("The NVFP4 checkpoint dimensions must be positive")
    if tensor.dtype not in (_U8, _FP8):
        raise TypeError("Expected uint8 FP4 weight bytes or E4M3FN block scales")
    if projection == "fc1":
        rows, k, axis = intermediate_size, hidden_size, -2
    elif projection == "fc2":
        rows, k, axis = hidden_size, intermediate_size, -1
    else:
        raise ValueError(f"Unknown NVFP4 projection {projection!r}")
    group = _NVFP4_SF_GROUP if tensor.dtype == _FP8 else 2
    expected_cols = (k + group - 1) // group
    if tensor.shape[-2:] != (rows, expected_cols):
        raise ValueError(f"Expected {projection} operand trailing shape {(rows, expected_cols)}")

    logical_inter = intermediate_size // tp_size
    if not logical_inter:
        raise ValueError("The TP size must leave a positive intermediate width on each rank")
    align = _trtllm_gen_nvfp4_padded_alignments(hidden_size, logical_inter)
    local_rows, local_cols = (
        (wt.round_up(logical_inter, align.fc1_n), wt.round_up(hidden_size, align.fc1_k) // group)
        if projection == "fc1"
        else (
            wt.round_up(hidden_size, align.fc2_n),
            wt.round_up(logical_inter, align.fc2_k) // group,
        )
    )
    axis_group = 1 if projection == "fc1" else group
    extent = tensor.size(axis)
    if tp_size == 1:
        width = extent
    elif (
        intermediate_size % tp_size == 0
        and logical_inter % _NVFP4_SF_GROUP == 0
        and logical_inter % align.fc1_n != 0
    ):
        width = logical_inter // axis_group
    else:
        # V1's FC2 scale fallback computes the alignment from scale columns,
        # not from the weight's unpacked channel extent.
        basis = (
            (extent if tensor.dtype == _FP8 else extent * group)
            if projection == "fc2"
            else intermediate_size
        )
        alignment = math.lcm(align.fc1_n, _NVFP4_SF_GROUP, tp_size)
        initial_width = wt.round_up(basis, alignment) // tp_size
        if initial_width % align.fc1_n:
            alignment = wt.round_up(initial_width, align.fc1_n) * tp_size
        padded_extent = wt.round_up(extent, alignment // axis_group)
        width = (padded_extent + tp_size - 1) // tp_size

    if projection == "fc1" and width > local_rows:
        raise ValueError(f"Legacy NVFP4 {projection} TP shard does not fit the padded layout")
    # Only materialize the selected rank's shard, even if its logical end
    # falls in the global zero-padding region. FC2 crops overwide shards
    # to the destination after selecting the legacy rank boundary.
    begin = min(tp_rank * width, extent)
    length = min(width, local_rows if projection == "fc1" else local_cols, extent - begin)
    shard = tensor.narrow(axis, begin, length)
    return wt.Pad(exact_sizes=((-2, local_rows), (-1, local_cols))).apply(shard).contiguous()


def _resolve_trtllm_gen_act(act_type: ActType_TrtllmGen | int) -> ActType_TrtllmGen:
    if isinstance(act_type, (bool, ActivationType)):
        raise TypeError(
            f"Expected ActType_TrtllmGen (0=SwiGlu, 1=Relu2, 2=Silu, 3=SiTu), got {act_type!r}"
        )
    return ActType_TrtllmGen(act_type)


def _uses_padded_trtllm_gen_nvfp4(
    inter_part: int,
    gen_act: ActType_TrtllmGen,
    *,
    has_act_alpha: bool,
    padded: bool | None,
) -> bool:
    if padded is not None:
        return padded
    return (
        inter_part % 64 != 0
        or has_act_alpha
        or gen_act in (ActType_TrtllmGen.SiTu, ActType_TrtllmGen.Relu2, ActType_TrtllmGen.Silu)
    )


def build_trtllm_gen_nvfp4_weight_layout(
    hidden_size: int,
    inter_part: int,
    *,
    act_type: ActType_TrtllmGen | int = ActType_TrtllmGen.SwiGlu,
    with_bias: bool = False,
    has_act_alpha: bool = False,
    padded: bool | None = None,
    act_dtype: torch.dtype = _BF16,
    tp_size: int = 1,
) -> MoEWeightLayout:
    """Build the ``MoEWeightLayout`` for TRTLLM-Gen NVFP4 weights and block scales."""
    if hidden_size <= 0 or inter_part <= 0 or tp_size <= 0:
        raise ValueError("hidden_size, inter_part, and tp_size must be positive")
    gen_act = _resolve_trtllm_gen_act(act_type)
    is_gated = gen_act in (ActType_TrtllmGen.SwiGlu, ActType_TrtllmGen.SiTu)
    use_padded = _uses_padded_trtllm_gen_nvfp4(
        inter_part, gen_act, has_act_alpha=has_act_alpha, padded=padded
    )
    params = _LayoutParams(
        hidden_size=hidden_size,
        inter_part=inter_part,
        sm=100,
        is_gated=is_gated,
        with_bias=with_bias,
        num_experts=1,
        w4a16=False,
        wint4_custom=False,
        fused_gate_up=False,
        fp8_qdq_cutlass=True,
        act_dtype=act_dtype,
        mxfp8_scale_dtype=_U8,
        triton_swizzle=True,
        triton_num_warps=4,
        tp_size=tp_size,
    )
    return _trtllm_gen_nvfp4(params, variant="padded" if use_padded else "base")


def build_trtllm_gen_nvfp4_launch_layout(
    hidden_size: int,
    inter_part: int,
    *,
    act_type: ActType_TrtllmGen | int = ActType_TrtllmGen.SwiGlu,
    with_fc1_bias: bool = False,
    with_fc2_bias: bool = False,
) -> MoEWeightLayout:
    """Describe compact operands for the regular Modeling V2 pre-routed launcher.

    Args:
        hidden_size: Packed hidden width of the operands, a multiple of 256. A
            bundle's logical hidden size may be smaller.
        inter_part: Intermediate size per partition, passed to the launcher as is.
        act_type: ``ActType_TrtllmGen`` value (0=SwiGlu, 1=Relu2, 2=Silu, 3=SiTu).
        with_fc1_bias: Describe the optional FC1 bias, which is always FP32.
        with_fc2_bias: Describe the optional FC2 bias, which is always FP32.

    V1 checkpoint padding is a separate storage contract.
    """
    gen_act = _resolve_trtllm_gen_act(act_type)
    is_gated = gen_act in (ActType_TrtllmGen.SwiGlu, ActType_TrtllmGen.SiTu)
    # FC1's scale swizzle packs 128 rows, so a gated FC1 needs only 64
    # intermediate channels. The pre-routed kernel reads H in groups of 256.
    inter_align = 64 if is_gated else 128
    if hidden_size <= 0 or hidden_size % 256:
        raise ValueError(f"hidden_size must be a positive multiple of 256, got {hidden_size}")
    if inter_part <= 0 or inter_part % inter_align:
        raise ValueError(
            f"intermediate_size_per_partition must be a positive multiple of {inter_align}, "
            f"got {inter_part}"
        )
    return _trtllm_gen_nvfp4_storage(
        "up_gate" if is_gated else "single",
        MoEAlignments(inter_align, 256, 256, inter_align),
        _FP32 if with_fc1_bias else None,
        _FP32 if with_fc2_bias else None,
        launch_shape=(hidden_size, inter_part),
    )


def _trtllm_gen_nvfp4_logical_extents(
    weights: TrtllmGenNvfp4Weights, layout: MoEWeightLayout
) -> tuple[int, int, int, int, int]:
    num_experts = weights.local_num_experts
    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    assert num_experts > 0 and hidden > 0 and inter > 0, (
        f"Expected positive (num_experts, hidden_size, intermediate_size_per_partition), "
        f"got ({num_experts}, {hidden}, {inter})"
    )
    if isinstance(layout, _Nvfp4Layout) and layout.launch_shape is not None:
        packed_hidden, launch_inter = layout.launch_shape
        assert hidden <= packed_hidden, (
            f"Logical hidden size {hidden} exceeds packed width {packed_hidden}"
        )
        assert inter == launch_inter, (
            f"Expected intermediate_size_per_partition {launch_inter}, got {inter}"
        )
        hidden = packed_hidden
    align = layout.alignments
    ratio = 2 if layout.fc1_half_order != "single" else 1
    fc1_rows = ratio * wt.round_up(inter, align.fc1_n)
    fc1_k = wt.round_up(hidden, align.fc1_k)
    fc2_rows = wt.round_up(hidden, align.fc2_n)
    fc2_k = wt.round_up(inter, align.fc2_k)
    return num_experts, fc1_rows, fc1_k, fc2_rows, fc2_k


def assert_trtllm_gen_nvfp4_weights_match_layout(
    weights: TrtllmGenNvfp4Weights, layout: MoEWeightLayout
) -> None:
    """Assert that a ``TrtllmGenNvfp4Weights`` bundle has ``layout``'s dtypes and shapes.

    Contiguity of the packed operands is checked by
    ``validate_trtllm_gen_nvfp4_packed_layout``; biases, which it does not
    cover, are checked here.
    """
    assert isinstance(weights, TrtllmGenNvfp4Weights), (
        f"weights must be TrtllmGenNvfp4Weights, got {type(weights).__name__}"
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None, (
        "TRTLLM-Gen NVFP4 layout requires fc1_scale and fc2_scale transforms"
    )
    num_experts, fc1_rows, fc1_k, fc2_rows, fc2_k = _trtllm_gen_nvfp4_logical_extents(
        weights, layout
    )

    group = layout.scale_group_size if isinstance(layout, _Nvfp4Layout) else _NVFP4_SF_GROUP
    assert fc1_k % group == 0 and fc2_k % group == 0, (
        f"Padded reduction widths ({fc1_k}, {fc2_k}) must be multiples of {group}"
    )
    checks = (
        ("fc1_weight", weights.fc1_weight, layout.fc1_weight, (num_experts, fc1_rows, fc1_k // 2)),
        (
            "fc1_weight_scale",
            weights.fc1_weight_scale,
            layout.fc1_scale,
            (num_experts, fc1_rows, fc1_k // group),
        ),
        ("fc2_weight", weights.fc2_weight, layout.fc2_weight, (num_experts, fc2_rows, fc2_k // 2)),
        (
            "fc2_weight_scale",
            weights.fc2_weight_scale,
            layout.fc2_scale,
            (num_experts, fc2_rows, fc2_k // group),
        ),
    )
    for name, actual, transform, logical_shape in checks:
        probe = transform.apply(
            torch.empty(logical_shape, dtype=transform.input_dtype, device="meta")
        )
        assert actual.dtype == probe.dtype, (
            f"{name} dtype {actual.dtype} does not match expected {probe.dtype}"
        )
        assert actual.shape == probe.shape, (
            f"{name} shape {tuple(actual.shape)} does not match expected {tuple(probe.shape)}"
        )

    if weights.input_quant_scale is not None:
        assert (
            weights.input_quant_scale.dtype == _FP32 and weights.input_quant_scale.numel() == 1
        ), "input_quant_scale must be a single-element float32 tensor"
    for name, scalar in (
        ("fc1_alpha", weights.fc1_alpha),
        ("fc1_scale_c", weights.fc1_scale_c),
        ("fc2_alpha", weights.fc2_alpha),
    ):
        assert scalar.dtype == _FP32 and scalar.shape == (num_experts,), (
            f"{name} must be float32 with shape ({num_experts},), "
            f"got {scalar.dtype} {tuple(scalar.shape)}"
        )

    for name, bias, transform, rows in (
        ("fc1_bias", weights.fc1_bias, layout.fc1_bias, fc1_rows),
        ("fc2_bias", weights.fc2_bias, layout.fc2_bias, fc2_rows),
    ):
        assert (bias is not None) == (transform is not None), (
            f"{name} presence ({bias is not None}) disagrees with layout ({transform is not None})"
        )
        if bias is not None and transform is not None:
            assert bias.is_contiguous(), f"{name} must be contiguous"
            assert bias.dtype == transform.output_dtype and bias.shape == (num_experts, rows), (
                f"{name} must be {transform.output_dtype} with shape ({num_experts}, {rows}), "
                f"got {bias.dtype} {tuple(bias.shape)}"
            )


def build_trtllm_gen_mxfp4_launch_layout(
    hidden_size: int,
    inter_part: int,
    *,
    is_gated: bool = True,
    with_fc1_bias: bool = True,
    with_fc2_bias: bool = True,
) -> MoEWeightLayout:
    """Describe packed MXFP4 operands for the ``trtllm_gen_mxfp4_moe`` catalog launcher.

    Args:
        hidden_size: Logical hidden width of the layer (padded to 512 on FC1 K
            and 128 on FC2 N).
        inter_part: Padded per-partition intermediate width, a multiple of 128.
        is_gated: Whether FC1 fuses ``[up; gate]`` halves.
        with_fc1_bias: Whether the packed bundle includes FP32 FC1 bias.
        with_fc2_bias: Whether the packed bundle includes FP32 FC2 bias.
    """
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    if inter_part <= 0 or inter_part % 128:
        raise ValueError(
            f"intermediate_size_per_partition must be a positive multiple of 128, got {inter_part}"
        )
    interleave = (wt.interleave_rows(1),) if is_gated else ()
    bias_interleave = (wt.interleave_rows(1, -1),) if is_gated else ()
    fc1_rows = (2 if is_gated else 1) * inter_part
    bias1 = (
        _transform(
            _FP32,
            *bias_interleave,
            wt.Pad(exact_sizes=((-1, fc1_rows),)),
            _BIAS_SHUFFLE,
        )
        if with_fc1_bias
        else None
    )
    bias2 = _transform(_FP32, wt.Pad(aligns=((-1, 128),)), _BIAS_SHUFFLE) if with_fc2_bias else None
    return _Mxfp4Layout(
        "up_gate" if is_gated else "single",
        MoEAlignments(128, 512, 128, 128),
        _transform(_U8, *interleave, _ROW_SHUFFLE),
        _transform(_U8, _ROW_SHUFFLE),
        _transform(_U8, *interleave, _ROW_SHUFFLE, _SWIZZLE),
        _transform(_U8, _ROW_SHUFFLE, _SWIZZLE),
        bias1,
        bias2,
        launch_shape=(hidden_size, inter_part),
    )


def assert_trtllm_gen_mxfp4_weights_match_layout(
    weights: TrtllmGenMxfp4Weights, layout: MoEWeightLayout
) -> None:
    """Assert that a ``TrtllmGenMxfp4Weights`` bundle matches ``layout``'s contract."""
    assert isinstance(weights, TrtllmGenMxfp4Weights), (
        f"weights must be TrtllmGenMxfp4Weights, got {type(weights).__name__}"
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None, (
        "TRTLLM-Gen MXFP4 layout requires fc1_scale and fc2_scale transforms"
    )
    validate_trtllm_gen_mxfp4_packed_layout(weights)

    if weights.layout is not None:
        assert isinstance(weights.layout, MoEWeightLayout), (
            f"weights.layout must be MoEWeightLayout, got {type(weights.layout).__name__}"
        )
        if weights.layout.fingerprint() != layout.fingerprint():
            raise AssertionError(
                f"TRTLLM-Gen MXFP4 weight layout mismatch:\n{weights.layout.diff_summary(layout)}"
            )

    num_experts = weights.local_num_experts
    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    if isinstance(layout, _Mxfp4Layout) and layout.launch_shape is not None:
        layout_hidden, layout_inter = layout.launch_shape
        assert hidden == layout_hidden, (
            f"Bundle hidden_size {hidden} does not match layout hidden_size {layout_hidden}"
        )
        assert inter == layout_inter, (
            f"Bundle intermediate_size_per_partition {inter} does not match layout {layout_inter}"
        )

    align = layout.alignments
    ratio = 2 if layout.fc1_half_order != "single" else 1
    fc1_rows = ratio * wt.round_up(inter, align.fc1_n)
    fc1_k = wt.round_up(hidden, align.fc1_k)
    fc2_rows = wt.round_up(hidden, align.fc2_n)
    fc2_k = wt.round_up(inter, align.fc2_k)

    checks = (
        ("fc1_weight", weights.fc1_weight, layout.fc1_weight, (num_experts, fc1_rows, fc1_k // 2)),
        (
            "fc1_weight_scale",
            weights.fc1_weight_scale,
            layout.fc1_scale,
            (num_experts, fc1_rows, fc1_k // _MXFP4_SF_GROUP),
        ),
        ("fc2_weight", weights.fc2_weight, layout.fc2_weight, (num_experts, fc2_rows, fc2_k // 2)),
        (
            "fc2_weight_scale",
            weights.fc2_weight_scale,
            layout.fc2_scale,
            (num_experts, fc2_rows, fc2_k // _MXFP4_SF_GROUP),
        ),
    )
    for name, actual, transform, logical_shape in checks:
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
        ("fc2_bias", weights.fc2_bias, layout.fc2_bias, fc2_rows),
    ):
        assert (bias is not None) == (transform is not None), (
            f"{name} presence ({bias is not None}) disagrees with layout ({transform is not None})"
        )
        if bias is not None and transform is not None:
            assert bias.is_contiguous(), f"{name} must be contiguous"
            assert bias.dtype == transform.output_dtype and bias.shape == (num_experts, rows), (
                f"{name} must be {transform.output_dtype} with shape ({num_experts}, {rows}), "
                f"got {bias.dtype} {tuple(bias.shape)}"
            )
