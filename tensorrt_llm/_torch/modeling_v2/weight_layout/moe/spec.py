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
"""MoE-specific layout data structures, logical FC1/FC2 preparation, and shared constants."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from .. import transform as wt

__all__ = [
    "MoEAlignments",
    "MoEWeightLayout",
    "prepare_logical_fc1",
    "prepare_logical_fc2",
]

_HalfOrder = Literal["up_gate", "gate_up", "single"]


@dataclass(frozen=True)
class MoEAlignments:
    """Logical N and K alignments for each MoE projection."""

    fc1_n: int = 1  # per-half intermediate alignment
    fc1_k: int = 1  # hidden alignment for FC1
    fc2_n: int = 1  # hidden alignment for FC2
    fc2_k: int = 1  # per-half intermediate alignment for FC2
    pad_before_tp: bool = False  # align the global sharded axis before choosing a rank's slice

    def __post_init__(self) -> None:
        if min(self.fc1_n, self.fc1_k, self.fc2_n, self.fc2_k) < 1:
            raise ValueError("MoE alignments must be positive")

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "fc1_n": self.fc1_n,
            "fc1_k": self.fc1_k,
            "fc2_n": self.fc2_n,
            "fc2_k": self.fc2_k,
            **({"pad_before_tp": True} if self.pad_before_tp else {}),
        }


@dataclass(frozen=True)
class MoEWeightLayout:
    """Reference recipes for a kernel's MoE weights, scales, and biases.

    ``fc1_*`` covers the fused ``up`` (``w3`` / legacy ``fc3``) and ``gate``
    (``w1`` / legacy ``fc1``) projection in ``fc1_half_order`` (or the single
    projection when ``fc1_half_order == "single"``); ``fc2_*`` covers ``down``
    (``w2``).
    """

    fc1_half_order: _HalfOrder
    alignments: MoEAlignments
    fc1_weight: wt.WeightTransform
    fc2_weight: wt.WeightTransform
    fc1_scale: wt.WeightTransform | None = None
    fc2_scale: wt.WeightTransform | None = None
    fc1_bias: wt.WeightTransform | None = None
    fc2_bias: wt.WeightTransform | None = None
    joint_transforms: tuple[wt.JointTransform, ...] = ()
    fc1_scale_half_order: _HalfOrder | None = None

    def _components(self) -> dict[str, wt.WeightTransform | None]:
        return {
            "fc1_weight": self.fc1_weight,
            "fc2_weight": self.fc2_weight,
            "fc1_scale": self.fc1_scale,
            "fc2_scale": self.fc2_scale,
            "fc1_bias": self.fc1_bias,
            "fc2_bias": self.fc2_bias,
        }

    def _apply_projection(
        self,
        prefix: Literal["fc1", "fc2"],
        weight_tf: wt.WeightTransform,
        scale_tf: wt.WeightTransform | None,
        bias_tf: wt.WeightTransform | None,
        weight: torch.Tensor,
        scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        ctx: Mapping[str, float | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if scale is not None and scale_tf is None:
            raise ValueError(f"{prefix}_scale is not declared by this layout")
        if bias is not None and bias_tf is None:
            raise ValueError(f"{prefix}_bias is not declared by this layout")
        if self.joint_transforms:
            if scale is None:
                raise ValueError(
                    f"{prefix} joint_transforms requires both weight and scale tensors"
                )
            if prefix == "fc1" and self.fc1_half_order != "single":
                alignment = self.alignments.fc1_n
                if weight.ndim < 2 or weight.size(-2) % (2 * alignment):
                    raise ValueError(
                        f"FC1 joint transform needs two {alignment}-row aligned projections, "
                        f"got weight shape {tuple(weight.shape)}"
                    )
            for joint in self.joint_transforms:
                weight, scale = joint.apply_pair(weight, scale, ctx)
        packed_weight = weight_tf.apply(weight, ctx)
        packed_scale = (
            scale_tf.apply(scale, ctx) if scale is not None and scale_tf is not None else None
        )
        packed_bias = bias_tf.apply(bias, ctx) if bias is not None and bias_tf is not None else None
        return packed_weight, packed_scale, packed_bias

    def apply_fc1(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        ctx: Mapping[str, float | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Pack FC1 weight, optional scale, and optional bias (running joint transforms first)."""
        return self._apply_projection(
            "fc1",
            self.fc1_weight,
            self.fc1_scale,
            self.fc1_bias,
            weight,
            scale,
            bias,
            ctx=ctx,
        )

    def apply_fc2(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        ctx: Mapping[str, float | torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Pack FC2 weight, optional scale, and optional bias (running joint transforms first)."""
        return self._apply_projection(
            "fc2",
            self.fc2_weight,
            self.fc2_scale,
            self.fc2_bias,
            weight,
            scale,
            bias,
            ctx=ctx,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "fc1_half_order": self.fc1_half_order,
            "fc1_scale_half_order": self.fc1_scale_half_order or self.fc1_half_order,
            "alignments": self.alignments.to_dict(),
            **{
                name: None if part is None else part.to_dict()
                for name, part in self._components().items()
            },
            "joint_transforms": [j.to_dict() for j in self.joint_transforms],
        }

    def fingerprint(self) -> str:
        return wt.layout_fingerprint(self)

    def diff_summary(self, other: MoEWeightLayout) -> str:
        return wt.layout_diff_summary(self, other)


def prepare_logical_fc1(
    up: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    half_order: _HalfOrder,
    row_align: int = 1,
    col_align: int = 1,
    tp_size: int = 1,
    tp_rank: int = 0,
    pad_value: int | float = 0,
    pad_before_tp: bool = False,
) -> torch.Tensor:
    """Prepare FC1 from equal ``[..., N, K]`` halves, padding each before concatenation.

    When ``pad_before_tp`` is set, align global N to ``row_align * tp_size``
    before computing shard offsets. Alignments are in stored tensor elements.
    """
    if half_order == "single":
        if gate is not None:
            raise ValueError("Single FC1 layout cannot accept a gate tensor")
        shards: tuple[torch.Tensor, ...] = (up,)
    elif gate is None or half_order not in ("up_gate", "gate_up"):
        raise ValueError("Gated FC1 requires a gate tensor and an explicit half order")
    else:
        if tuple(gate.shape) != tuple(up.shape):
            raise ValueError(f"Expected shape {tuple(up.shape)}, got {tuple(gate.shape)}")
        if gate.dtype != up.dtype:
            raise TypeError(f"Expected gate dtype {up.dtype}, got {gate.dtype}")
        shards = (up, gate) if half_order == "up_gate" else (gate, up)
    return wt.prepare_column_parallel_shards(
        shards,
        row_align=row_align,
        col_align=col_align,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pad_value=pad_value,
        pad_before_tp=pad_before_tp,
    )


def prepare_logical_fc2(
    down: torch.Tensor,
    *,
    row_align: int = 1,
    col_align: int = 1,
    tp_size: int = 1,
    tp_rank: int = 0,
    pad_value: int | float = 0,
    pad_before_tp: bool = False,
) -> torch.Tensor:
    """Prepare a TP-local ``[..., N, K]`` FC2 weight or scale tensor."""
    return wt.prepare_row_parallel_shard(
        down,
        row_align=row_align,
        col_align=col_align,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pad_value=pad_value,
        pad_before_tp=pad_before_tp,
    )


_U8 = torch.uint8
_I8 = torch.int8
_I32 = torch.int32
_I64 = torch.int64
_BF16 = torch.bfloat16
_FP16 = torch.float16
_FP32 = torch.float32
_FP8 = torch.float8_e4m3fn


@dataclass(frozen=True)
class _LayoutParams:
    """Resolved geometry and format options passed to family layout builders."""

    hidden_size: int
    inter_part: int
    sm: int | None
    is_gated: bool
    with_bias: bool
    num_experts: int
    w4a16: bool
    wint4_custom: bool
    fused_gate_up: bool
    fp8_qdq_cutlass: bool
    act_dtype: torch.dtype
    mxfp8_scale_dtype: torch.dtype
    triton_swizzle: bool
    triton_num_warps: int
    tp_size: int = 1
    intermediate_size: int | None = None

    @property
    def up_gate(self) -> Literal["up_gate", "single"]:
        return "up_gate" if self.is_gated else "single"

    @property
    def gate_up(self) -> Literal["gate_up", "single"]:
        return "gate_up" if self.is_gated else "single"

    @property
    def fc1_rows(self) -> int:
        return self.inter_part * (2 if self.is_gated else 1)


def _transform(
    dtype: torch.dtype,
    *steps: wt.TransformPrimitive,
    output_dtype: torch.dtype | None = None,
    input_dtype_aliases: tuple[torch.dtype, ...] = (),
) -> wt.WeightTransform:
    return wt.WeightTransform(
        dtype,
        steps,
        dtype if output_dtype is None else output_dtype,
        input_dtype_aliases=input_dtype_aliases,
    )


def _interleave(
    params: _LayoutParams, tile: int, axis: int = -2
) -> tuple[wt.TransformPrimitive, ...]:
    return (wt.interleave_rows(tile, axis),) if params.is_gated else ()


def _pad_each_half(align: int, *, value: float = 0.0) -> tuple[wt.TransformPrimitive, ...]:
    """Split the trailing axis into the two FC1 halves, pad each half, and merge them back."""
    return (
        wt.ReshapePermute(in_factors=((2, -1),), perm=(0, 1), out_groups=((0,), (1,))),
        wt.Pad(aligns=((-1, align),), value=value),
        wt.ReshapePermute(in_factors=((2,), (-1,)), perm=(0, 1), out_groups=((0, 1),)),
    )
