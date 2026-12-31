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
"""DeepSeek FP8 block-scale and DeepGEMM MoE weight layouts (``fused_moe_deepgemm.py``)."""

from __future__ import annotations

import torch

from tensorrt_llm._utils import is_sm_100f, is_sm_120f
from tensorrt_llm.math_utils import ceil_div

from ..common import ROW_MAJOR_2D, DeepGemmFP8Resmooth, deepgemm_tma_ue8m0_scale_transform
from .spec import _FP8, _FP32, MoEAlignments, MoEWeightLayout, _LayoutParams, _transform

__all__ = [
    "prepare_deepseek_fused_fc1_scale",
]


def prepare_deepseek_fused_fc1_scale(
    fused_scale: torch.Tensor,
    *,
    intermediate_size: int | None = None,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> torch.Tensor:
    """Shard gate and up block scales on the same channel boundaries as their FC1 weights.

    Args:
        fused_scale: FP32 checkpoint grid shaped ``[..., K_blocks, 2 * N_blocks]``,
            with gate blocks before up blocks.
        intermediate_size: Global channels per projection. Defaults to the width of fully
            occupied 128-row blocks. Supply the actual width for a partial final block.
        tp_size: Number of ranks sharing each projection.
        tp_rank: Index of the rank within the TP group.

    Returns:
        The local per-projection scale grid in ``[up; gate]`` order. A kernel packing the
        projections on one block axis also requires a block-aligned projection boundary.
    """
    block_size = 128
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"Expected 0 <= tp_rank < tp_size, got {tp_rank}, {tp_size}")
    if fused_scale.ndim < 2 or fused_scale.size(-1) == 0 or fused_scale.size(-1) % 2:
        raise ValueError("Fused FC1 scales require equal, nonempty gate and up block counts")
    if fused_scale.dtype != _FP32:
        raise TypeError("Fused DeepSeek FC1 scales must be FP32")

    blocks = fused_scale.size(-1) // 2
    if intermediate_size is None:
        intermediate_size = blocks * block_size
    if intermediate_size <= 0 or ceil_div(intermediate_size, block_size) != blocks:
        raise ValueError("FC1 scale grid must have one block per 128 channels in each projection")
    width = ceil_div(intermediate_size, tp_size)
    start = tp_rank * width
    end = min(start + width, intermediate_size)
    if start >= end:
        raise ValueError("FC1 TP shard contains no channels")

    scales = fused_scale.unflatten(-1, (2, blocks))
    first_block, last_block = start // block_size, (end - 1) // block_size
    # A local block starting mid-checkpoint-block can span two checkpoint scales.
    if start % block_size and first_block != last_block:
        left = scales[..., first_block:last_block]
        right = scales[..., first_block + 1 : last_block + 1]
        if not torch.equal(left, right):
            raise ValueError(
                "A local FC1 scale block overlaps checkpoint blocks with different scales"
            )
    local_blocks = ceil_div(end - start, block_size)
    gate, up = scales[..., first_block : first_block + local_blocks].unbind(-2)
    return torch.cat((up, gate), dim=-1).transpose(-2, -1).contiguous()


def _deepseek_fp8_block_scales(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("DeepSeek FP8 block scales require a gated FC1")
    weight, scale = _transform(_FP8, ROW_MAJOR_2D), _transform(_FP32, ROW_MAJOR_2D)
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(),
        weight,
        weight,
        scale,
        scale,
        fc1_scale_half_order=params.up_gate if params.fused_gate_up else None,
    )


def _deepgemm_fp8_block_scales(params: _LayoutParams) -> MoEWeightLayout:
    layout = _deepseek_fp8_block_scales(params)
    if params.sm is not None and not (is_sm_100f(params.sm) or is_sm_120f(params.sm)):
        return layout
    # Resmoothing groups the merged [up; gate] weights in contiguous 128-row blocks.
    alignments = MoEAlignments(fc1_n=128)
    if params.inter_part % alignments.fc1_n:
        raise ValueError(
            "DeepGEMM FP8 resmoothing requires a 128-row aligned FC1 projection boundary"
        )
    scale = deepgemm_tma_ue8m0_scale_transform()
    return MoEWeightLayout(
        layout.fc1_half_order,
        alignments,
        layout.fc1_weight,
        layout.fc2_weight,
        scale,
        scale,
        joint_transforms=(DeepGemmFP8Resmooth(),),
        fc1_scale_half_order=layout.fc1_scale_half_order,
    )
