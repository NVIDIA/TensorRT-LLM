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

"""DeepGEMM FP8 block-scale weight packing and pre-routed expert computation."""

from typing import NamedTuple, TypedDict

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.quantization.utils import fp8_utils


class DeepGemmFp8BlockScalesWeights(NamedTuple):
    """Local FP8 FC1 [E,2I,H] and FC2 [E,H,I] matrices with packed UE8M0 scales."""

    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor


class DeepGemmScratchWorkspace(TypedDict):
    """Caller-owned flat buffers for one in-flight launch."""

    workspace_0: torch.Tensor  # FP8 activations
    workspace_1: torch.Tensor  # BF16 GEMM outputs
    workspace_sf: torch.Tensor  # packed int32 activation scales


def resmooth_and_transform_fp8_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resmooth weight/scale to FP8 E8M0 and transform scale to required layout for MoE."""
    resmoothed_weight, resmoothed_scale = fp8_utils.resmooth_to_fp8_e8m0(weight, weight_scale)
    transformed_scale = fp8_utils.transform_sf_into_required_layout(
        resmoothed_scale,
        mn=weight.shape[1],
        k=weight.shape[2],
        recipe=(1, 128, 128),
        num_groups=weight.shape[0],
        is_sfa=False,
    )
    return resmoothed_weight, transformed_scale


@triton.jit
def _fused_expand_group_quant_fp8(
    # Source input (original hidden states before expansion)
    source_input_ptr,
    # Permutation mapping: expanded_idx -> unpermuted expanded idx
    perm_to_unperm_ptr,
    # Output pointers
    out_q_ptr,
    out_s_ptr,
    # Expert offset metadata
    start_offsets_ptr,
    row_indices_ptr,
    # Dimensions
    row_size,
    col_size,
    dim_size,
    group_size,
    # Output scale factor size
    aligned_col,
    aligned_dim,
    # Parameters
    num_source_tokens,
    eps,
    fp8_max,
    # Block size
    BLOCK: tl.constexpr,
    NUM_STAGE: tl.constexpr,
):
    """Fused expand + group quantize FP8 kernel.

    Combines expandInputRowsKernel and _masked_index_copy_group_quant_fp8
    into a single pass. Instead of reading from an intermediate expanded
    buffer, this kernel reads directly from the original (compact) input
    using the permutation map to find the source row.

    The permuted_row_to_unpermuted_row mapping encodes the original expanded
    index as: unpermuted_idx = k_rank * num_source_tokens + token_id.
    Therefore: source_row = unpermuted_idx % num_source_tokens.
    """
    group_block = tl.program_id(0)
    token_block = tl.program_id(1)
    token_block_num = tl.num_programs(1)

    # calculate group and element offsets
    num_tokens = tl.load(start_offsets_ptr + row_size)
    elem_offsets = group_block * group_size * 4 + tl.arange(0, BLOCK)
    output_s_offs = out_s_ptr + group_block * aligned_col

    # process tokens
    for token_index in tl.range(token_block, num_tokens, token_block_num, num_stages=NUM_STAGE):
        # load indices for output placement
        row_idx = tl.load(row_indices_ptr + token_index)
        start_offset = tl.load(start_offsets_ptr + row_idx)
        idx = row_idx * col_size + token_index - start_offset
        idx_s = row_idx * aligned_dim * aligned_col + token_index - start_offset

        # Compute source row: unpermuted_idx = k_rank * num_source_tokens + token_id
        unpermuted_idx = tl.load(perm_to_unperm_ptr + token_index)
        # Padded dispatch buffers can span more than 2**31 elements.
        source_row = (unpermuted_idx % num_source_tokens).to(tl.int64)

        output_s_int32 = 0
        for group_index in tl.range(4):
            # load input data directly from original (compact) source
            dim_offset = elem_offsets + group_index * group_size
            valid = dim_offset < dim_size
            input_data = tl.load(
                source_input_ptr + source_row * dim_size + dim_offset, mask=valid, other=0.0
            )
            # quantization (identical to _masked_index_copy_group_quant_fp8)
            _absmax = tl.maximum(tl.max(tl.abs(input_data)), eps)
            output_s = _absmax / fp8_max
            output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
            output_q = tl.clamp(input_data / output_s, -fp8_max, fp8_max).to(
                out_q_ptr.dtype.element_ty
            )
            output_s = output_s.to(tl.int32, bitcast=True) >> 23
            output_s_int32 += output_s << (group_index * 8)

            # store quantized values
            tl.store(out_q_ptr + idx.to(tl.int64) * dim_size + dim_offset, output_q, mask=valid)
        tl.store(output_s_offs + idx_s, output_s_int32)


def fused_expand_group_quant_fp8(
    output: torch.Tensor,
    output_s: torch.Tensor,
    source_input: torch.Tensor,
    perm_to_unperm: torch.Tensor,
    start_offsets: torch.Tensor,
    row_indices: torch.Tensor,
    experts_per_token: int,
    group_size: int,
    eps: float = 1e-10,
):
    """Fused expand + group quantize FP8.

    Instead of reading from the expanded intermediate buffer (permuted_data),
    this reads directly from the original input using the permutation map.
    This eliminates the 3.5MB intermediate buffer read, replacing it with
    indirect reads from the 448KB source (which fits in L2 cache).

    The permutation map encodes: unpermuted_idx = k_rank * num_tokens + token_id.
    To recover the source row: source_row = unpermuted_idx % num_tokens.

    Args:
        output: Pre-allocated FP8 output [num_experts, col_size, dim_size]
        output_s: Pre-allocated scale output
        source_input: Original input hidden states [num_tokens, dim_size]
        perm_to_unperm: Mapping from expanded idx to unpermuted expanded idx
        start_offsets: Expert first token offsets [num_experts + 1]
        row_indices: Token-to-expert map [num_expanded_tokens]
        experts_per_token: Number of experts per token (top_k)
        group_size: Quantization group size (128)
        eps: Epsilon for numerical stability
    """
    assert source_input.shape[-1] % group_size == 0, (
        "the last dimension of `source_input` cannot be divisible by `group_size`"
    )
    assert source_input.is_contiguous(), "`source_input` is not contiguous"
    assert source_input.ndim == 2, "source_input must be a 2D tensor"
    assert output.ndim == 3, "Output must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[0] == output.shape[0] + 1, "Start offsets must be (num_experts + 1)"

    row_size = output.shape[0]
    col_size = output.shape[1]
    dim_size = output.shape[2]

    alignment = 4
    scale_dim = (dim_size + group_size - 1) // group_size
    padded_dim_size = (scale_dim + alignment - 1) // alignment * alignment
    padded_col_size = (col_size + alignment - 1) // alignment * alignment

    # get block/grid/stage/warp - use num_expanded_tokens for workload sizing
    num_expanded_tokens = perm_to_unperm.shape[0]
    num_groups = (dim_size + group_size - 1) // group_size
    BLOCK = group_size
    if num_expanded_tokens <= 1000 or col_size <= 256:  # Small workload
        TOKEN_BLOCK_NUM = 256
        NUM_STAGES = 4
        num_warps = 2
    elif num_expanded_tokens <= 10000 or col_size <= 2048:  # Medium workload
        TOKEN_BLOCK_NUM = 1024
        NUM_STAGES = 2
        num_warps = 1
    else:  # Large workload
        TOKEN_BLOCK_NUM = 2048
        NUM_STAGES = 2
        num_warps = 1
    grid = (
        (num_groups + 3) // 4,
        TOKEN_BLOCK_NUM,
    )

    # FP8 quantization parameters
    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max

    # num_source_tokens is the number of original (compact) input tokens
    # The perm_to_unperm map encodes: value = k_rank * num_source_tokens + token_id
    # So source_row = value % num_source_tokens
    num_source_tokens = source_input.shape[0]

    _fused_expand_group_quant_fp8[grid](
        source_input,
        perm_to_unperm,
        output,
        output_s,
        start_offsets,
        row_indices,
        row_size,
        col_size,
        dim_size,
        group_size,
        padded_col_size,
        padded_dim_size // 4,
        num_source_tokens,
        eps,
        fp8_max,
        BLOCK=BLOCK,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
    )
    output_s = output_s.transpose(1, 2)[:, :col_size, :]
    return output_s


@triton.jit
def fused_gather_finalize_kernel(
    output_ptr,
    h3_ptr,
    scales_ptr,
    unpermuted_row_to_permuted_row_ptr,
    token_to_expert_map_ptr,
    expert_first_token_offset_ptr,
    token_selected_experts_ptr,
    num_rows,
    experts_per_token,
    col_size,
    dim_size,
    unpadded_dim_size,
    num_experts_per_node,
    start_expert_id,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused gather + finalize kernel.

    Replaces masked_index_gather + finalizeMoeRoutingKernel by reading
    directly from expert GEMM output (h3), applying routing weights,
    and accumulating to the final output — eliminating the intermediate
    permuted_data buffer entirely.

    Grid: (num_rows, cdiv(unpadded_dim_size, BLOCK_SIZE))
    """
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    # Hidden dimension offsets for this program
    hidden_start = pid_col * BLOCK_SIZE
    hidden_offsets = hidden_start + tl.arange(0, BLOCK_SIZE)
    valid_hidden = hidden_offsets < unpadded_dim_size

    # Initialize accumulator in fp32 for precision
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over topk experts for this token
    for k in tl.range(0, experts_per_token):
        # Check if expert is on this node
        k_offset = pid_row * experts_per_token + k
        expert_id_global = tl.load(token_selected_experts_ptr + k_offset)
        expert_id_local = expert_id_global - start_expert_id

        if expert_id_local >= 0 and expert_id_local < num_experts_per_node:
            # Get the expanded permuted row index
            expanded_original_row = pid_row + k * num_rows
            expanded_permuted_row = tl.load(
                unpermuted_row_to_permuted_row_ptr + expanded_original_row
            )

            # Reverse the gather mapping: find h3 coordinates
            # token_to_expert_map gives local expert index for this permuted row
            local_expert_idx = tl.load(token_to_expert_map_ptr + expanded_permuted_row)
            expert_start = tl.load(expert_first_token_offset_ptr + local_expert_idx)
            col_idx = expanded_permuted_row - expert_start

            # Read from h3[local_expert_idx, col_idx, hidden_offsets]
            h3_row = (local_expert_idx * col_size + col_idx).to(tl.int64)
            h3_offset = h3_row * dim_size + hidden_offsets
            h3_val = tl.load(h3_ptr + h3_offset, mask=valid_hidden, other=0.0)

            # Load routing weight and apply
            scale = tl.load(scales_ptr + k_offset)
            acc += h3_val.to(tl.float32) * scale

    # The output covers the full dispatch buffer, including inactive rows.
    output_offset = pid_row.to(tl.int64) * unpadded_dim_size + hidden_offsets
    tl.store(output_ptr + output_offset, acc.to(output_ptr.dtype.element_ty), mask=valid_hidden)


@torch.no_grad()
def triton_fused_gather_finalize(
    h3: torch.Tensor,
    token_final_scales: torch.Tensor,
    unpermuted_row_to_permuted_row: torch.Tensor,
    token_to_expert_map: torch.Tensor,
    expert_first_token_offset: torch.Tensor,
    token_selected_experts: torch.Tensor,
    num_rows: int,
    hidden_size: int,
    unpadded_hidden_size: int,
    experts_per_token: int,
    num_experts_per_node: int,
    ep_rank: int,
) -> torch.Tensor:
    """Fused gather + finalize: reads h3 directly, applies routing weights,
    and accumulates to output, eliminating the intermediate permuted_data buffer.

    Args:
        h3: Expert GEMM output [num_experts_local, col_size, hidden_size]
        token_final_scales: Routing weights [num_rows, experts_per_token]
        unpermuted_row_to_permuted_row: Mapping [num_rows * experts_per_token]
        token_to_expert_map: Expanded token → local expert ID
        expert_first_token_offset: Start offsets per expert [num_experts+1]
        token_selected_experts: Global expert IDs [num_rows, experts_per_token]
        num_rows: Number of original tokens
        hidden_size: Padded hidden dimension (h3 stride)
        unpadded_hidden_size: Actual output hidden dimension
        experts_per_token: Top-K value
        num_experts_per_node: Number of experts on this EP rank
        ep_rank: Expert parallelism rank

    Returns:
        output: [num_rows, unpadded_hidden_size]
    """
    col_size = h3.shape[1]
    dim_size = h3.shape[2]
    start_expert_id = num_experts_per_node * ep_rank

    output = torch.empty(
        (num_rows, unpadded_hidden_size),
        dtype=h3.dtype,
        device=h3.device,
    )

    BLOCK_SIZE = 1024
    grid = (num_rows, triton.cdiv(unpadded_hidden_size, BLOCK_SIZE))

    fused_gather_finalize_kernel[grid](
        output,
        h3,
        token_final_scales,
        unpermuted_row_to_permuted_row,
        token_to_expert_map,
        expert_first_token_offset,
        token_selected_experts,
        num_rows,
        experts_per_token,
        col_size,
        dim_size,
        unpadded_hidden_size,
        num_experts_per_node,
        start_expert_id,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


@triton.jit
def _preprocess_after_permute_kernel(
    expert_offsets_ptr,
    masked_m_ptr,
    token_map_ptr,
    total_tokens,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    if pid_y == 0:
        token_offsets = pid_x * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        token_mask = token_offsets < total_tokens
        # get expert_id for each token in the block
        expert_ids = tl.full((BLOCK_SIZE_M,), NUM_EXPERTS - 1, dtype=tl.int32)
        found_mask = tl.zeros((BLOCK_SIZE_M,), dtype=tl.int1)
        for i in tl.static_range(NUM_EXPERTS):
            boundary = tl.load(expert_offsets_ptr + i + 1)
            cond = (token_offsets < boundary) & ~found_mask
            expert_ids = tl.where(cond, i, expert_ids)
            found_mask = found_mask | cond
        tl.store(token_map_ptr + token_offsets, expert_ids.to(tl.int64), mask=token_mask)
    elif pid_y == 1:
        # get num_tokens for each expert
        expert_mask = pid_x < NUM_EXPERTS
        next_offset = tl.load(expert_offsets_ptr + pid_x + 1, mask=expert_mask, other=0)
        current_offset = tl.load(expert_offsets_ptr + pid_x, mask=expert_mask, other=0)
        tokens_per_expert = next_offset - current_offset
        tl.store(masked_m_ptr + pid_x, tokens_per_expert.to(tl.int32), mask=expert_mask)


@nvtx_range("[DG] preprocess_after_permute")
def preprocess_after_permute(expert_first_token_offset_tensor, num_permuted_tokens):
    """
    Python wrapper that launches a single fused kernel to get the token-to-expert map
    and the number of tokens per expert.

    Only the number of permuted (expanded) tokens is needed here, not the
    permuted activations themselves. Callers that run moe_permute_op with
    skip_data_expand=True return an empty permuted_data_tensor, so the count
    must come from a populated tensor (e.g. permuted_row_to_unpermuted_row_tensor.shape[0]).
    """
    total_tokens = num_permuted_tokens
    num_experts = expert_first_token_offset_tensor.shape[0] - 1

    # create output tensors
    masked_m = torch.empty(num_experts, dtype=torch.int32, device="cuda")
    token_to_expert_map = torch.empty(total_tokens, dtype=torch.int64, device="cuda")

    # calculate the grid size
    DEFAULT_BLOCK_SIZE_M = 256
    grid_m_size = triton.cdiv(total_tokens, DEFAULT_BLOCK_SIZE_M)
    if grid_m_size >= num_experts:
        BLOCK_SIZE_M = DEFAULT_BLOCK_SIZE_M
        grid = (grid_m_size, 2)
    else:
        block_size_m = triton.cdiv(total_tokens, num_experts)
        BLOCK_SIZE_M = triton.next_power_of_2(block_size_m)
        grid = (num_experts, 2)

    # launch the kernel
    _preprocess_after_permute_kernel[grid](
        expert_first_token_offset_tensor,
        masked_m,
        token_to_expert_map,
        total_tokens,
        NUM_EXPERTS=num_experts,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
    )
    return masked_m, token_to_expert_map


@nvtx_range("[DG]")
def deepgemm_fp8_group_blockwise_gemm(
    d: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sfa: torch.Tensor,
    sfb: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
) -> None:
    # NOTES: shape must be `[G, M, K] @ [G, N, K].mT`
    assert a.stride(-1) == 1
    assert b.stride(-1) == 1
    assert masked_m.is_contiguous()

    num_groups, m, k = a.shape
    num_groups_, n, k_ = b.shape
    num_groups__, m_, n_ = d.shape
    num_groups___ = masked_m.numel()

    # Type and shape checks
    assert num_groups == num_groups_ == num_groups__ == num_groups___
    assert m == m_ and n == n_ and k == k_
    assert expected_m > 0 and m > 0 and n > 0 and k > 0 and num_groups > 0
    assert a.dtype == torch.float8_e4m3fn
    assert b.dtype == torch.float8_e4m3fn
    assert d.dtype == torch.bfloat16
    assert masked_m.dtype == torch.int32

    # D must be N-major
    assert d.stride(-1) == 1

    # Transform SFA and SFB into compute-required layout

    from tensorrt_llm import deep_gemm

    deep_gemm.m_grouped_fp8_gemm_nt_masked(
        (a, sfa), (b, sfb), d, masked_m, expected_m, disable_ue8m0_cast=True
    )


def set_strides(workspace: torch.Tensor, g: int, m: int, k: int):
    workspace = workspace[0 : g * m * k]
    workspace = workspace.as_strided(
        size=(g, m, k),
        stride=(m * k, k, 1),
    )
    return workspace


def run_deepgemm_fp8_block_scales_moe(
    x: torch.Tensor,
    weights: DeepGemmFp8BlockScalesWeights,
    *,
    topk_slot_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    workspace: DeepGemmScratchWorkspace,
    tp_size: int,
    tp_rank: int,
    ep_size: int,
    ep_rank: int,
    cluster_size: int,
    cluster_rank: int,
    unpadded_hidden_size: int,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Permute [T,H] activations, execute both expert GEMMs, then weight and reduce.

    The int32 global slot IDs and FP32 combine weights both have shape [T,top_k].
    The GEMMs share the caller's scratch and use the per-expert row counts from
    this permutation. The gather returns a BF16 tensor of shape [T,unpadded_hidden_size].
    An empty permutation returns zeros with the shape and dtype of x.
    """
    local_num_experts, hidden_size, intermediate_size = weights.fc2_weight.shape

    # Compute row maps only. The fused expand/quant kernel reads the original x.
    (
        permuted_row_to_unpermuted_row_tensor,
        _,
        _,
        expert_first_token_offset_tensor,
        _,
        unpermuted_row_to_permuted_row_tensor,
    ) = torch.ops.trtllm.moe_permute_op(
        x,
        topk_slot_ids,
        topk_weights,
        None,
        None,
        None,
        input_sf=None,
        num_experts_on_rank=local_num_experts,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        cluster_size=cluster_size,
        cluster_rank=cluster_rank,
        min_latency_mode=False,
        use_fp8_block_scaling=True,
        skip_data_expand=True,
    )

    num_permuted_tokens = permuted_row_to_unpermuted_row_tensor.shape[0]
    if num_permuted_tokens == 0:
        return torch.zeros_like(x)

    # Preprocess after permute
    masked_m, token_to_expert_map = preprocess_after_permute(
        expert_first_token_offset_tensor, num_permuted_tokens
    )

    expected_m = fp8_utils.ceil_div(topk_slot_ids.numel(), local_num_experts)

    # Padding and quantization
    # The dispatch tensor can include unused rows beyond the live-row workspace.
    workspace_rows = workspace["workspace_0"].numel() // (
        local_num_experts * max(hidden_size, intermediate_size)
    )
    m_max = min(fp8_utils.align(x.shape[0], 128), workspace_rows)
    act_input_fp8 = set_strides(workspace["workspace_0"], local_num_experts, m_max, hidden_size)

    m_padded = fp8_utils.align(m_max, 4)
    scale_k = fp8_utils.ceil_div(hidden_size, 128)
    scale_k_padded = fp8_utils.align(scale_k, 4)
    act_input_sf = set_strides(
        workspace["workspace_sf"], local_num_experts, scale_k_padded // 4, m_padded
    )

    act_input_sf = fused_expand_group_quant_fp8(
        act_input_fp8,
        act_input_sf,
        x,
        permuted_row_to_unpermuted_row_tensor,
        expert_first_token_offset_tensor,
        token_to_expert_map,
        experts_per_token=topk_slot_ids.shape[1],
        group_size=128,
    )

    # Grouped gemm 1
    h1 = set_strides(workspace["workspace_1"], local_num_experts, m_max, intermediate_size * 2)

    deepgemm_fp8_group_blockwise_gemm(
        d=h1,
        a=act_input_fp8,
        b=weights.fc1_weight,
        sfa=act_input_sf,
        sfb=weights.fc1_weight_scale,
        masked_m=masked_m,
        expected_m=expected_m,
    )

    # Activation and quantization
    act_input_fp8 = set_strides(
        workspace["workspace_0"], local_num_experts, m_max, intermediate_size
    )

    scale_k = fp8_utils.ceil_div(intermediate_size, 128)
    scale_k_padded = fp8_utils.align(scale_k, 4)
    act_input_sf = set_strides(
        workspace["workspace_sf"], local_num_experts, scale_k_padded // 4, m_padded
    )

    act_input_sf = fp8_utils.silu_and_mul_masked_post_quant_fwd(
        output=act_input_fp8,
        output_scale=act_input_sf,
        input=h1,
        quant_group_size=128,
        masked_m=masked_m,
        scale_ue8m0=True,
        swiglu_limit=swiglu_limit,
    )

    # Grouped gemm 2
    h3 = set_strides(workspace["workspace_1"], local_num_experts, m_max, hidden_size)

    deepgemm_fp8_group_blockwise_gemm(
        d=h3,
        a=act_input_fp8,
        b=weights.fc2_weight,
        sfa=act_input_sf,
        sfb=weights.fc2_weight_scale,
        masked_m=masked_m,
        expected_m=expected_m,
    )

    # Fused gather + finalize: read h3 directly, apply routing weights,
    # accumulate to output. Eliminates intermediate permuted_data buffer.
    return triton_fused_gather_finalize(
        h3=h3,
        token_final_scales=topk_weights,
        unpermuted_row_to_permuted_row=unpermuted_row_to_permuted_row_tensor,
        token_to_expert_map=token_to_expert_map,
        expert_first_token_offset=expert_first_token_offset_tensor,
        token_selected_experts=topk_slot_ids,
        num_rows=x.shape[0],
        hidden_size=x.shape[1],
        unpadded_hidden_size=unpadded_hidden_size,
        experts_per_token=topk_slot_ids.shape[-1],
        num_experts_per_node=local_num_experts,
        ep_rank=ep_rank,
    )
