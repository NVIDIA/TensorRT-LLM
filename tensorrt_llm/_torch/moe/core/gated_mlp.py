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
"""Shared gated MLP / shared-expert weight bundles, packing helpers, and checks."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_NVFP4_SF_VEC = 16
_SWIZZLE_ROWS = 128
_SWIZZLE_COLS = 4


def _pad_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _is_dense_col_major_2d(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 2 and tensor.stride(0) == 1 and tensor.stride(1) == tensor.shape[0]


@dataclass(frozen=True, eq=False, slots=True)
class Nvfp4GatedMlpWeights:
    """Packed NVFP4 SwiGLU MLP / shared-expert operands and pre-derived scales.

    ``fc1_weight`` and ``fc1_weight_scale`` pack ``[gate ; up]`` rows (matching
    ``flashinfer_silu_and_mul``) with 128x4 swizzled block scales.
    ``layout`` optionally carries the ``MoEWeightLayout`` contract this bundle
    was packed against so step-contract checks can verify its fingerprint.
    """

    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    fc1_input_quant_scale: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_input_quant_scale: torch.Tensor
    fc2_alpha: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    layout: object | None = None


@dataclass(frozen=True, eq=False, slots=True)
class UnquantizedGatedMlpWeights:
    """Unquantized (BF16/FP16) SwiGLU MLP / shared-expert column-major views.

    ``fc1_weight`` is the ``[hidden, 2 * inter]`` column-major view of
    ``[gate ; up]`` and ``fc2_weight`` is ``[inter, hidden]`` column-major.
    ``layout`` optionally carries the ``MoEWeightLayout`` contract this bundle
    was packed against so step-contract checks can verify its fingerprint.
    """

    fc1_weight: torch.Tensor
    fc2_weight: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    dtype: torch.dtype
    layout: object | None = None


def pack_nvfp4_gated_mlp_fc1_weight(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Concatenate ``[gate ; up]`` packed uint8 NVFP4 weights."""
    if gate.shape != up.shape or gate.ndim != 2:
        raise ValueError(
            f"Expected 2D matching gate and up weights, got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    if gate.dtype != torch.uint8 or up.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 NVFP4 weights, got {gate.dtype} and {up.dtype}")
    return torch.cat((gate, up), dim=0).contiguous()


def pack_nvfp4_gated_mlp_fc1_scale(
    gate_scale: torch.Tensor, up_scale: torch.Tensor
) -> torch.Tensor:
    """Concatenate ``[gate ; up]`` block scales and apply the 128x4 swizzle."""
    if gate_scale.shape != up_scale.shape or gate_scale.ndim != 2:
        raise ValueError(
            "Expected 2D matching gate and up scales, got "
            f"{tuple(gate_scale.shape)} vs {tuple(up_scale.shape)}"
        )
    cat = torch.cat((gate_scale.view(torch.uint8), up_scale.view(torch.uint8)), dim=0).contiguous()
    return torch.ops.trtllm.block_scale_interleave(cat).reshape(-1)


def pack_nvfp4_gated_mlp_fc2_weight(down: torch.Tensor) -> torch.Tensor:
    """Pack uint8 ``down_proj`` weight in row-major order."""
    if down.ndim != 2 or down.dtype != torch.uint8:
        raise ValueError(f"Expected 2D uint8 down weight, got {down.dtype} {tuple(down.shape)}")
    return down.contiguous()


def pack_nvfp4_gated_mlp_fc2_scale(down_scale: torch.Tensor) -> torch.Tensor:
    """Swizzle ``down_proj`` block scales into 1D 128x4-interleaved uint8 storage."""
    if down_scale.ndim != 2:
        raise ValueError(f"Expected 2D down scale, got {tuple(down_scale.shape)}")
    return torch.ops.trtllm.block_scale_interleave(
        down_scale.view(torch.uint8).contiguous()
    ).reshape(-1)


def pack_unquantized_gated_mlp_fc1_weight(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Concatenate ``[gate ; up]`` high-precision weights."""
    if gate.shape != up.shape or gate.ndim != 2:
        raise ValueError(
            f"Expected 2D matching gate and up weights, got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    if gate.dtype != up.dtype:
        raise TypeError(f"Expected matching dtypes, got {gate.dtype} vs {up.dtype}")
    return torch.cat((gate, up), dim=0).contiguous()


def bind_unquantized_gated_mlp_weights(
    *,
    fc1_gate_up: torch.Tensor,
    fc2_down: torch.Tensor,
    hidden_size: int,
    intermediate_size_per_partition: int,
    layout: object | None = None,
) -> UnquantizedGatedMlpWeights:
    """Bind stored row-major ``[gate ; up]`` and ``down`` parameters into column-major views."""
    bundle = UnquantizedGatedMlpWeights(
        fc1_weight=fc1_gate_up.t(),
        fc2_weight=fc2_down.t(),
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        dtype=fc1_gate_up.dtype,
        layout=layout,
    )
    validate_unquantized_gated_mlp_packed_layout(bundle)
    return bundle


def validate_nvfp4_gated_mlp_packed_layout(weights: Nvfp4GatedMlpWeights) -> None:
    """Check NVFP4 gated-MLP bundle contiguity, shapes, dtypes, and scale buffers."""
    assert isinstance(weights, Nvfp4GatedMlpWeights), (
        f"weights must be Nvfp4GatedMlpWeights, got {type(weights).__name__}"
    )
    for name, tensor in (
        ("fc1_weight", weights.fc1_weight),
        ("fc1_weight_scale", weights.fc1_weight_scale),
        ("fc2_weight", weights.fc2_weight),
        ("fc2_weight_scale", weights.fc2_weight_scale),
        ("fc1_input_quant_scale", weights.fc1_input_quant_scale),
        ("fc1_alpha", weights.fc1_alpha),
        ("fc2_input_quant_scale", weights.fc2_input_quant_scale),
        ("fc2_alpha", weights.fc2_alpha),
    ):
        assert tensor.is_contiguous(), f"{name} must be contiguous"

    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    assert hidden > 0 and inter > 0, (
        f"Expected positive (hidden_size, intermediate_size_per_partition), got ({hidden}, {inter})"
    )
    assert hidden % _NVFP4_SF_VEC == 0 and inter % _NVFP4_SF_VEC == 0, (
        f"NVFP4 gated MLP dimensions ({hidden}, {inter}) must be multiples of {_NVFP4_SF_VEC}"
    )

    fc1_sf_len = _pad_up(2 * inter, _SWIZZLE_ROWS) * _pad_up(hidden // _NVFP4_SF_VEC, _SWIZZLE_COLS)
    fc2_sf_len = _pad_up(hidden, _SWIZZLE_ROWS) * _pad_up(inter // _NVFP4_SF_VEC, _SWIZZLE_COLS)

    for name, tensor, expected_shape in (
        ("fc1_weight", weights.fc1_weight, (2 * inter, hidden // 2)),
        ("fc1_weight_scale", weights.fc1_weight_scale, (fc1_sf_len,)),
        ("fc2_weight", weights.fc2_weight, (hidden, inter // 2)),
        ("fc2_weight_scale", weights.fc2_weight_scale, (fc2_sf_len,)),
    ):
        assert tensor.dtype == torch.uint8 and tuple(tensor.shape) == expected_shape, (
            f"{name} must be torch.uint8 with shape {expected_shape}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
        )

    for name, scalar in (
        ("fc1_input_quant_scale", weights.fc1_input_quant_scale),
        ("fc1_alpha", weights.fc1_alpha),
        ("fc2_input_quant_scale", weights.fc2_input_quant_scale),
        ("fc2_alpha", weights.fc2_alpha),
    ):
        assert scalar.dtype == torch.float32 and scalar.numel() == 1, (
            f"{name} must be a single-element torch.float32 tensor, "
            f"got {scalar.dtype} {tuple(scalar.shape)}"
        )


def validate_unquantized_gated_mlp_packed_layout(weights: UnquantizedGatedMlpWeights) -> None:
    """Check unquantized gated-MLP bundle column-major strides, dtypes, and shapes."""
    assert isinstance(weights, UnquantizedGatedMlpWeights), (
        f"weights must be UnquantizedGatedMlpWeights, got {type(weights).__name__}"
    )
    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    assert hidden > 0 and inter > 0, (
        f"Expected positive (hidden_size, intermediate_size_per_partition), got ({hidden}, {inter})"
    )
    assert weights.dtype in (torch.bfloat16, torch.float16, torch.float32), (
        f"Unquantized gated MLP requires bfloat16, float16, or float32, got {weights.dtype}"
    )

    for name, tensor, expected_shape in (
        ("fc1_weight", weights.fc1_weight, (hidden, 2 * inter)),
        ("fc2_weight", weights.fc2_weight, (inter, hidden)),
    ):
        assert tensor.dtype == weights.dtype and tuple(tensor.shape) == expected_shape, (
            f"{name} must be {weights.dtype} with shape {expected_shape}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
        )
        assert _is_dense_col_major_2d(tensor), (
            f"{name} must be dense column-major [K, N] (e.g. weight.t()), "
            f"got shape {tuple(tensor.shape)} stride {tensor.stride()}"
        )


__all__ = [
    "Nvfp4GatedMlpWeights",
    "UnquantizedGatedMlpWeights",
    "bind_unquantized_gated_mlp_weights",
    "pack_nvfp4_gated_mlp_fc1_scale",
    "pack_nvfp4_gated_mlp_fc1_weight",
    "pack_nvfp4_gated_mlp_fc2_scale",
    "pack_nvfp4_gated_mlp_fc2_weight",
    "pack_unquantized_gated_mlp_fc1_weight",
    "validate_nvfp4_gated_mlp_packed_layout",
    "validate_unquantized_gated_mlp_packed_layout",
]
