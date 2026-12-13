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
"""Gated MLP / shared-expert weight layout specs and bundle verification."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.moe.core.gated_mlp import (
    Nvfp4GatedMlpWeights,
    UnquantizedGatedMlpWeights,
    validate_nvfp4_gated_mlp_packed_layout,
    validate_unquantized_gated_mlp_packed_layout,
)

from .. import transform as wt
from ..common import ROW_MAJOR_2D, SWIZZLE_128X4
from .spec import _BF16, _FP8, _FP16, _FP32, _U8, MoEAlignments, MoEWeightLayout, _transform

__all__ = [
    "assert_nvfp4_gated_mlp_weights_match_layout",
    "assert_unquantized_gated_mlp_weights_match_layout",
    "build_nvfp4_gated_mlp_layout",
    "build_unquantized_gated_mlp_layout",
]

_NVFP4_SF_GROUP = 16


def build_nvfp4_gated_mlp_layout(hidden_size: int, inter_part: int) -> MoEWeightLayout:
    """Build the ``MoEWeightLayout`` contract for NVFP4 ``[gate ; up]`` shared/dense MLPs."""
    if hidden_size <= 0 or inter_part <= 0:
        raise ValueError(
            f"Expected positive (hidden_size, inter_part), got ({hidden_size}, {inter_part})"
        )
    if hidden_size % _NVFP4_SF_GROUP or inter_part % _NVFP4_SF_GROUP:
        raise ValueError(
            f"NVFP4 gated MLP dimensions ({hidden_size}, {inter_part}) must divide by {_NVFP4_SF_GROUP}"
        )
    weight = _transform(_U8, ROW_MAJOR_2D)
    scale = _transform(
        _FP8,
        wt.DtypeView(_U8),
        wt.Pad(aligns=((-2, 128), (-1, 4))),
        SWIZZLE_128X4,
        wt.StridedView("reshape", target_shape=(-1,)),
        output_dtype=_U8,
        input_dtype_aliases=(_U8,),
    )
    return MoEWeightLayout(
        "gate_up",
        MoEAlignments(fc1_n=64, fc1_k=_NVFP4_SF_GROUP, fc2_n=128, fc2_k=_NVFP4_SF_GROUP),
        weight,
        weight,
        scale,
        scale,
    )


def assert_nvfp4_gated_mlp_weights_match_layout(
    weights: Nvfp4GatedMlpWeights, layout: MoEWeightLayout
) -> None:
    """Assert that an ``Nvfp4GatedMlpWeights`` bundle matches ``layout``'s contract."""
    validate_nvfp4_gated_mlp_packed_layout(weights)
    assert isinstance(layout, MoEWeightLayout), (
        f"layout must be MoEWeightLayout, got {type(layout).__name__}"
    )
    assert layout.fc1_scale is not None and layout.fc2_scale is not None, (
        "NVFP4 gated MLP layout requires fc1_scale and fc2_scale transforms"
    )
    if weights.layout is not None:
        assert isinstance(weights.layout, MoEWeightLayout), (
            f"weights.layout must be MoEWeightLayout, got {type(weights.layout).__name__}"
        )
        if weights.layout.fingerprint() != layout.fingerprint():
            raise AssertionError(
                f"NVFP4 gated MLP weight layout mismatch:\n{weights.layout.diff_summary(layout)}"
            )

    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    fc1_rows = 2 * inter
    checks = (
        ("fc1_weight", weights.fc1_weight, layout.fc1_weight, (fc1_rows, hidden // 2)),
        (
            "fc1_weight_scale",
            weights.fc1_weight_scale,
            layout.fc1_scale,
            (fc1_rows, hidden // _NVFP4_SF_GROUP),
        ),
        ("fc2_weight", weights.fc2_weight, layout.fc2_weight, (hidden, inter // 2)),
        (
            "fc2_weight_scale",
            weights.fc2_weight_scale,
            layout.fc2_scale,
            (hidden, inter // _NVFP4_SF_GROUP),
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


def build_unquantized_gated_mlp_layout(
    hidden_size: int,
    inter_part: int,
    *,
    act_dtype: torch.dtype = _BF16,
) -> MoEWeightLayout:
    """Build the ``MoEWeightLayout`` contract for unquantized ``[gate ; up]`` shared MLPs."""
    if hidden_size <= 0 or inter_part <= 0:
        raise ValueError(
            f"Expected positive (hidden_size, inter_part), got ({hidden_size}, {inter_part})"
        )
    if act_dtype not in (_BF16, _FP16, _FP32):
        raise TypeError(
            f"Unquantized gated MLP requires bfloat16, float16, or float32, got {act_dtype}"
        )
    weight = _transform(act_dtype, ROW_MAJOR_2D, wt.StridedView("transpose_2d"))
    return MoEWeightLayout("gate_up", MoEAlignments(), weight, weight)


def assert_unquantized_gated_mlp_weights_match_layout(
    weights: UnquantizedGatedMlpWeights, layout: MoEWeightLayout
) -> None:
    """Assert that an ``UnquantizedGatedMlpWeights`` bundle matches ``layout``'s contract."""
    validate_unquantized_gated_mlp_packed_layout(weights)
    assert isinstance(layout, MoEWeightLayout), (
        f"layout must be MoEWeightLayout, got {type(layout).__name__}"
    )
    if weights.layout is not None:
        assert isinstance(weights.layout, MoEWeightLayout), (
            f"weights.layout must be MoEWeightLayout, got {type(weights.layout).__name__}"
        )
        if weights.layout.fingerprint() != layout.fingerprint():
            raise AssertionError(
                "Unquantized gated MLP weight layout mismatch:\n"
                f"{weights.layout.diff_summary(layout)}"
            )

    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    for name, actual, transform, logical_shape in (
        ("fc1_weight", weights.fc1_weight, layout.fc1_weight, (2 * inter, hidden)),
        ("fc2_weight", weights.fc2_weight, layout.fc2_weight, (hidden, inter)),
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
        assert actual.stride() == probe.stride(), (
            f"{name} stride {actual.stride()} does not match expected {probe.stride()}"
        )
