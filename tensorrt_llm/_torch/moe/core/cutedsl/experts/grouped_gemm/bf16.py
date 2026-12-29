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
"""Rubin BF16 grouped experts with SwiGLU and weighted FC2 finalize."""

import torch

from ...output import clear_expert_output, should_overlap_output_clear
from ...routing import MoeSortOutputs


def grouped_gemm_bf16_experts(
    x: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_alpha: torch.Tensor,
    fc2_weight: torch.Tensor,
    tables: MoeSortOutputs,
    token_final_scales: torch.Tensor,
    moe_output: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    tile_size: int,
    ep_size: int,
    num_local_experts: int,
    local_expert_offset: int,
    enable_alltoall: bool = False,
    memset_stream: torch.cuda.Stream | None = None,
    main_event: torch.cuda.Event | None = None,
    memset_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    if not should_overlap_output_clear(moe_output, memset_stream):
        memset_stream = None
    if memset_stream is not None:
        assert main_event is not None and memset_event is not None
        main_event.record()
        moe_output.record_stream(memset_stream)

    fc1_out = torch.ops.trtllm.cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin(
        input=x,
        weight=fc1_weight,
        alpha=fc1_alpha,
        tile_idx_to_group_idx=tables.tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=tables.num_non_exiting_tiles,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=local_expert_offset,
        tile_size=tile_size,
        output_tensor=None,
        partition_id=-1,
    )

    # Submit FC1 before the row clear. The side stream waits only on the
    # routing work preceding FC1, so the two kernels can overlap.
    if memset_stream is not None:
        with torch.cuda.stream(memset_stream):
            main_event.wait()
            clear_expert_output(moe_output, tables, tile_size, top_k, ep_size, enable_alltoall)
            memset_event.record()
        memset_event.wait()
    else:
        clear_expert_output(moe_output, tables, tile_size, top_k, ep_size, enable_alltoall)

    torch.ops.trtllm.cute_dsl_bf16_grouped_gemm_finalize_inplace_rubin(
        input=fc1_out,
        weight=fc2_weight,
        output=moe_output,
        tile_idx_to_group_idx=tables.tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=tables.num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=local_expert_offset,
        tile_size=tile_size,
        output_dtype=moe_output.dtype,
    )
    return moe_output
