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
"""Shared weight views and FC1 row packing for CuTe DSL experts."""

from dataclasses import dataclass

import torch

__all__ = [
    "NvFp4WeightView",
    "interleave_gate_and_linear",
    "interleave_linear_and_gate",
    "nvfp4_fc1_projection",
    "pack_nvfp4_fc1_rows",
]


@dataclass
class NvFp4WeightView:
    """One layer's NVFP4 expert weights and scales, passed to the runner as one object."""

    w3_w1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc1_global_scale: torch.Tensor
    w2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    fc2_global_scale: torch.Tensor
    expert_size_per_partition: int
    slot_start: int
    # Optional producer layout used to validate a bound V2 layer outside its forward.
    layout: object | None = None


def _interleave(x: torch.Tensor, group_size: int, dim: int, *, gate_first: bool) -> torch.Tensor:
    dim %= x.ndim
    assert x.size(dim) % (2 * group_size) == 0
    halves = x.unflatten(dim, (2, -1, group_size))
    if gate_first:
        halves = halves.flip((dim,))
    return halves.transpose(dim, dim + 1).contiguous().view(x.shape)


def interleave_linear_and_gate(
    x: torch.Tensor, group_size: int = 64, dim: int = -1
) -> torch.Tensor:
    """Interleave the up and gate halves along dim, up group first."""
    return _interleave(x, group_size, dim, gate_first=False)


def interleave_gate_and_linear(
    x: torch.Tensor, group_size: int = 16, dim: int = -1
) -> torch.Tensor:
    """Interleave the up and gate halves along dim, gate group first."""
    return _interleave(x, group_size, dim, gate_first=True)


def _nvfp4_fc1_layout(sm: int) -> tuple[int, bool]:
    # Rubin reads [gate16, up16]; Blackwell reads [up64, gate64].
    return (16, True) if sm == 107 else (64, False)


def pack_nvfp4_fc1_rows(x: torch.Tensor, *, sm: int) -> torch.Tensor:
    """Pack one expert's concatenated up/gate rows for grouped GEMM or fused FC12."""
    group, gate_first = _nvfp4_fc1_layout(sm)
    return _interleave(x, group, 0, gate_first=gate_first)


def nvfp4_fc1_projection(x: torch.Tensor, *, sm: int, gate: bool) -> torch.Tensor:
    """Read one logical projection from interleaved weights or unswizzled block scales."""
    group, gate_first = _nvfp4_fc1_layout(sm)
    groups = x.unflatten(0, (-1, 2, group))
    return groups[:, 0 if gate == gate_first else 1].flatten(0, 1)
