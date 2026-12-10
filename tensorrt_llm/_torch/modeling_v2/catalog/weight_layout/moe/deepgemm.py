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
    fused_scale: torch.Tensor, *, tp_size: int = 1, tp_rank: int = 0
) -> torch.Tensor:
    """Prepare the FC1 block scales read by the legacy fused checkpoint loader.

    Args:
        fused_scale: FP32 checkpoint tensor with shape ``[..., K_blocks, 2 * N_blocks]``.
            Gate blocks precede up blocks in its last dimension.
        tp_size: Number of ranks sharing the merged output block axis.
        tp_rank: Index of the rank within that axis.

    Returns:
        The TP-local FP32 scale grid in ``[..., N_local_blocks, K_blocks]`` order.
    """
    if fused_scale.ndim < 2 or fused_scale.size(-1) % 2:
        raise ValueError("Fused DeepSeek FC1 scales require equal gate and up block counts")
    if fused_scale.dtype != _FP32:
        raise TypeError("Fused DeepSeek FC1 scales must be FP32")
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"Expected 0 <= tp_rank < tp_size, got {tp_rank}, {tp_size}")
    # The loader shards the merged axis, while the destination allocates whole
    # blocks for each local projection. A one-row shard broadcasts into both halves.
    merged_blocks = fused_scale.size(-1)
    shard_blocks = ceil_div(merged_blocks, tp_size)
    start = tp_rank * shard_blocks
    shard = fused_scale[..., start : start + shard_blocks].transpose(-2, -1)
    local_blocks = 2 * ceil_div(merged_blocks // 2, tp_size)
    if shard.size(-2) not in (1, local_blocks):
        raise ValueError(f"Cannot copy {shard.size(-2)} merged scale rows into {local_blocks} rows")
    return shard.expand(*shard.shape[:-2], local_blocks, shard.size(-1)).contiguous()


def _deepseek_fp8_block_scales(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("DeepSeek FP8 block scales require a gated FC1")
    weight, scale = _transform(_FP8, ROW_MAJOR_2D), _transform(_FP32, ROW_MAJOR_2D)
    # FUSED_GATE_UP_PROJ leaves the merged block scales gate-first.
    return MoEWeightLayout(
        params.up_gate,
        MoEAlignments(),
        weight,
        weight,
        scale,
        scale,
        fc1_scale_half_order=params.gate_up if params.fused_gate_up else None,
    )


def _deepgemm_fp8_block_scales(params: _LayoutParams) -> MoEWeightLayout:
    layout = _deepseek_fp8_block_scales(params)
    if params.sm is not None and not (is_sm_100f(params.sm) or is_sm_120f(params.sm)):
        return layout
    scale = deepgemm_tma_ue8m0_scale_transform()
    return MoEWeightLayout(
        layout.fc1_half_order,
        layout.alignments,
        layout.fc1_weight,
        layout.fc2_weight,
        scale,
        scale,
        joint_transforms=(DeepGemmFP8Resmooth(),),
        fc1_scale_half_order=layout.fc1_scale_half_order,
    )
