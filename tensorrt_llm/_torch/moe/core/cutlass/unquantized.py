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
"""CUTLASS unquantized (BF16/FP16) MoE weight bundle, packing, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True, eq=False, slots=True)
class CutlassUnquantizedMoEWeights:
    """References to unquantized MoE expert tensors in local slot order.

    ``fc1_weight`` packs ``[up ; gate]`` along axis ``-2`` (matching
    ``torch.ops.trtllm.fused_moe``) for gated activations, or the single
    projection for non-gated activations. ``fc2_weight`` holds ``down_proj``.

    ``layout`` optionally carries the ``MoEWeightLayout`` contract this bundle
    was packed against so ``OpWrapper.is_valid`` and step-contract checks can
    verify the layout fingerprint without touching the hot path.
    """

    fc1_weight: torch.Tensor
    fc2_weight: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    dtype: torch.dtype
    fc1_bias: torch.Tensor | None = None
    fc2_bias: torch.Tensor | None = None
    layout: object | None = None
    local_num_experts: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_num_experts", int(self.fc1_weight.shape[0]))


def pack_cutlass_unquantized_fc1_weight(up: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Pack one or more experts' ``up`` and ``gate`` matrices in ``[up ; gate]`` order."""
    if up.shape != gate.shape:
        raise ValueError(
            f"Expected up and gate weights to share shape, got {tuple(up.shape)} vs {tuple(gate.shape)}"
        )
    if up.dtype != gate.dtype:
        raise TypeError(f"Expected matching dtypes, got {up.dtype} vs {gate.dtype}")
    return torch.cat((up, gate), dim=-2).contiguous()


def pack_cutlass_unquantized_fc2_weight(down: torch.Tensor) -> torch.Tensor:
    """Pack one or more experts' ``down`` matrix in row-major order."""
    return down.contiguous()


def validate_cutlass_unquantized_packed_layout(
    weights: CutlassUnquantizedMoEWeights, *, is_gated: bool = True
) -> None:
    """Check tensor types, contiguity, dtypes, and shapes for unquantized MoE weights."""
    assert isinstance(weights, CutlassUnquantizedMoEWeights), (
        f"weights must be CutlassUnquantizedMoEWeights, got {type(weights).__name__}"
    )
    for name, tensor in (
        ("fc1_weight", weights.fc1_weight),
        ("fc2_weight", weights.fc2_weight),
        ("fc1_bias", weights.fc1_bias),
        ("fc2_bias", weights.fc2_bias),
    ):
        if tensor is not None:
            assert tensor.is_contiguous(), f"{name} must be contiguous"

    assert weights.fc1_weight.ndim == 3, f"fc1_weight must be 3D, got {weights.fc1_weight.ndim}D"
    assert weights.fc2_weight.ndim == 3, f"fc2_weight must be 3D, got {weights.fc2_weight.ndim}D"
    assert weights.dtype in (torch.bfloat16, torch.float16), (
        f"Cutlass unquantized MoE requires bfloat16 or float16, got {weights.dtype}"
    )

    num_experts = weights.local_num_experts
    hidden = weights.hidden_size
    inter = weights.intermediate_size_per_partition
    assert num_experts > 0 and hidden > 0 and inter > 0, (
        "Expected positive (local_num_experts, hidden_size, intermediate_size_per_partition), "
        f"got ({num_experts}, {hidden}, {inter})"
    )
    assert hidden % 8 == 0 and inter % 8 == 0, (
        "CUTLASS unquantized MoE requires hidden_size and intermediate_size_per_partition "
        f"divisible by 8, got ({hidden}, {inter})"
    )
    assert (weights.fc1_bias is None) == (weights.fc2_bias is None), (
        "fc1_bias and fc2_bias must both be provided or both be None"
    )

    fc1_rows = (2 if is_gated else 1) * inter
    expected_fc1 = (num_experts, fc1_rows, hidden)
    expected_fc2 = (num_experts, hidden, inter)
    assert (
        weights.fc1_weight.dtype == weights.dtype
        and tuple(weights.fc1_weight.shape) == expected_fc1
    ), (
        f"fc1_weight must be {weights.dtype} with shape {expected_fc1}, "
        f"got {weights.fc1_weight.dtype} {tuple(weights.fc1_weight.shape)}"
    )
    assert (
        weights.fc2_weight.dtype == weights.dtype
        and tuple(weights.fc2_weight.shape) == expected_fc2
    ), (
        f"fc2_weight must be {weights.dtype} with shape {expected_fc2}, "
        f"got {weights.fc2_weight.dtype} {tuple(weights.fc2_weight.shape)}"
    )

    for name, bias, rows in (
        ("fc1_bias", weights.fc1_bias, fc1_rows),
        ("fc2_bias", weights.fc2_bias, hidden),
    ):
        if bias is not None:
            assert bias.dtype == weights.dtype and tuple(bias.shape) == (num_experts, rows), (
                f"{name} must be {weights.dtype} with shape {(num_experts, rows)}, "
                f"got {bias.dtype} {tuple(bias.shape)}"
            )


__all__ = [
    "CutlassUnquantizedMoEWeights",
    "pack_cutlass_unquantized_fc1_weight",
    "pack_cutlass_unquantized_fc2_weight",
    "validate_cutlass_unquantized_packed_layout",
]
