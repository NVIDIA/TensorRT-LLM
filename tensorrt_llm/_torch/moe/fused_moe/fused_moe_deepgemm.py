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

from typing import Dict, Optional, Union

import torch
import triton
import triton.language as tl

import tensorrt_llm.quantization.utils.fp8_utils as fp8_utils
from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.utils import (ActivationType, AuxStreamType,
                                       Fp4QuantizedTensor)
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantAlgo

from .activation import (DEFAULT_MOE_ACTIVATION, ActivationParamShape,
                         MoEActivation, MoEActivationSupport)
from .impl_base import MoEImplBase, apply_moe_impl_construction_state
from .impl_contract import (MoEDeployment, MoEEligibility, MoEInputRequirement,
                            MoEProblem, MoERejectReason, MoERunContext,
                            MoEStaticCapability)
from .impl_identity import MoEImplDescriptor, MoEImplId, register_moe_impl
from .interface import MoESchedulerKind, _reject
from .quantization import (DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm,
                           MoEWeightLoadingMode, UnquantizedFusedMoEMethod)
from .routing import BaseMoeRoutingMethod

_DEFAULT_DEEPGEMM_MOE_MAX_NUM_TOKENS = 18688


def _configure_deepgemm_moe_max_num_tokens(model_config: ModelConfig) -> None:
    """Cap only the workspace size ModelConfig derived for itself.

    A size the deployment configured is honored as-is; the derived
    ``max_num_tokens * dp_size`` is capped to keep the 8k/1k case OOM-safe.
    Each outcome is logged once, since ConfigurableMoE reads the size only
    after the backend is built and an unexpected one is otherwise invisible.
    """
    default = _DEFAULT_DEEPGEMM_MOE_MAX_NUM_TOKENS
    moe_max_num_tokens = model_config.moe_max_num_tokens
    key = "deepgemm_moe_max_num_tokens"

    if not model_config.is_moe_max_num_tokens_default():
        configured = f"Using the configured moe_max_num_tokens {moe_max_num_tokens}"
        if moe_max_num_tokens > default:
            logger.warning_once(
                f"{configured}, above the DeepGEMM default {default}; this may "
                "increase GPU memory usage.",
                key=key)
        else:
            logger.info_once(f"{configured}.", key=key)
        return

    derived = (f"derived moe_max_num_tokens (max_num_tokens "
               f"{model_config.max_num_tokens} * dp_size "
               f"{model_config.mapping.dp_size})")
    if moe_max_num_tokens <= default:
        logger.info_once(f"Using the {derived}.", key=key)
        return

    logger.info_once(
        f"Clamping the {derived} to the DeepGEMM default {default}; set "
        "moe_config.max_num_tokens to size the workspace explicitly.",
        key=key)
    was_frozen = model_config._frozen
    model_config._frozen = False
    model_config.moe_max_num_tokens = default
    model_config._frozen = was_frozen


@triton.jit
def _masked_index_copy_group_quant_fp8(
    input_ptr,
    out_q_ptr,
    out_s_ptr,
    # mask indices
    start_offsets_ptr,
    row_indices_ptr,
    # dimensions
    row_size,
    col_size,
    dim_size,
    group_size,
    # output scale factor size
    aligned_col,
    aligned_dim,
    # quantization parameters
    eps,
    fp8_max,
    # block size
    BLOCK: tl.constexpr,
    NUM_STAGE: tl.constexpr,
):
    group_block = tl.program_id(0)
    token_block = tl.program_id(1)
    token_block_num = tl.num_programs(1)

    # calculate group and element offsets
    num_tokens = tl.load(start_offsets_ptr + row_size)
    elem_offsets = group_block * group_size * 4 + tl.arange(0, BLOCK)
    output_s_offs = out_s_ptr + group_block * aligned_col

    # process tokens
    for token_index in tl.range(token_block,
                                num_tokens,
                                token_block_num,
                                num_stages=NUM_STAGE):
        # load indices
        row_idx = tl.load(row_indices_ptr + token_index)
        start_offset = tl.load(start_offsets_ptr + row_idx)
        idx = row_idx * col_size + token_index - start_offset
        idx_s = row_idx * aligned_dim * aligned_col + token_index - start_offset

        output_s_int32 = 0
        for group_index in tl.range(4):
            # load input data
            dim_offset = elem_offsets + group_index * group_size
            valid = dim_offset < dim_size
            input_data = tl.load(input_ptr + token_index * dim_size +
                                 dim_offset,
                                 mask=valid,
                                 other=0.0)
            # quantization
            _absmax = tl.maximum(tl.max(tl.abs(input_data)), eps)
            output_s = _absmax / fp8_max
            output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
            output_q = tl.clamp(input_data / output_s, -fp8_max,
                                fp8_max).to(out_q_ptr.dtype.element_ty)
            output_s = output_s.to(tl.int32, bitcast=True) >> 23
            output_s_int32 += output_s << (group_index * 8)

            # store quantized values and scaling factor
            tl.store(out_q_ptr + idx * dim_size + dim_offset,
                     output_q,
                     mask=valid)
        tl.store(output_s_offs + idx_s, output_s_int32)


def masked_index_copy_group_quant_fp8(
    output: torch.Tensor,
    output_s: torch.Tensor,
    input: torch.Tensor,
    start_offsets: torch.Tensor,
    row_indices: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
):
    assert (
        input.shape[-1] % group_size == 0
    ), "the last dimension of `input` cannot be divisible by `group_size`"
    assert input.is_contiguous(), "`input` is not contiguous"
    assert input.ndim == 2, "Input must be a 2D tensor"
    assert output.ndim == 3, "Output must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[
        0] == output.shape[0] + 1, "Start offsets must be (num_experts + 1)"

    num_tokens = input.shape[0]
    row_size = output.shape[0]
    col_size = output.shape[1]
    dim_size = output.shape[2]

    alignment = 4
    scale_dim = (dim_size + group_size - 1) // group_size
    padded_dim_size = (scale_dim + alignment - 1) // alignment * alignment
    padded_col_size = (col_size + alignment - 1) // alignment * alignment

    # get block/grid/stage/warp
    num_groups = (dim_size + group_size - 1) // group_size
    BLOCK = group_size
    if num_tokens <= 1000 or col_size <= 256:  # Small workload
        TOKEN_BLOCK_NUM = 256
        NUM_STAGES = 4
        num_warps = 2
    elif num_tokens <= 10000 or col_size <= 2048:  # Medium workload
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

    _masked_index_copy_group_quant_fp8[grid](
        input,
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
        eps,
        fp8_max,
        BLOCK=BLOCK,
        NUM_STAGE=NUM_STAGES,
        num_warps=num_warps,
    )
    output_s = output_s.transpose(1, 2)[:, :col_size, :]
    return output_s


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
    for token_index in tl.range(token_block,
                                num_tokens,
                                token_block_num,
                                num_stages=NUM_STAGE):
        # load indices for output placement
        row_idx = tl.load(row_indices_ptr + token_index)
        start_offset = tl.load(start_offsets_ptr + row_idx)
        idx = row_idx * col_size + token_index - start_offset
        idx_s = row_idx * aligned_dim * aligned_col + token_index - start_offset

        # Compute source row: unpermuted_idx = k_rank * num_source_tokens + token_id
        unpermuted_idx = tl.load(perm_to_unperm_ptr + token_index)
        source_row = unpermuted_idx % num_source_tokens

        output_s_int32 = 0
        for group_index in tl.range(4):
            # load input data directly from original (compact) source
            dim_offset = elem_offsets + group_index * group_size
            valid = dim_offset < dim_size
            input_data = tl.load(source_input_ptr + source_row * dim_size +
                                 dim_offset,
                                 mask=valid,
                                 other=0.0)
            # quantization (identical to _masked_index_copy_group_quant_fp8)
            _absmax = tl.maximum(tl.max(tl.abs(input_data)), eps)
            output_s = _absmax / fp8_max
            output_s = tl.exp2(tl.ceil(tl.log2(tl.abs(output_s))))
            output_q = tl.clamp(input_data / output_s, -fp8_max,
                                fp8_max).to(out_q_ptr.dtype.element_ty)
            output_s = output_s.to(tl.int32, bitcast=True) >> 23
            output_s_int32 += output_s << (group_index * 8)

            # store quantized values
            tl.store(out_q_ptr + idx * dim_size + dim_offset,
                     output_q,
                     mask=valid)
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
    assert (
        source_input.shape[-1] % group_size == 0
    ), "the last dimension of `source_input` cannot be divisible by `group_size`"
    assert source_input.is_contiguous(), "`source_input` is not contiguous"
    assert source_input.ndim == 2, "source_input must be a 2D tensor"
    assert output.ndim == 3, "Output must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[
        0] == output.shape[0] + 1, "Start offsets must be (num_experts + 1)"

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
def masked_index_gather_kernel(output_ptr, input_ptr, start_offsets_ptr,
                               row_indices_ptr, row_size, col_size, dim_size,
                               BLOCK_SIZE: tl.constexpr):
    # get program id and block offset
    pid = tl.program_id(0)
    num_tokens = tl.load(start_offsets_ptr + row_size)

    token_idx = pid
    valid_token = token_idx < num_tokens
    if not valid_token:
        return

    row_idx = tl.load(row_indices_ptr + token_idx)
    start_offset = tl.load(start_offsets_ptr + row_idx)
    col_idx = token_idx - start_offset

    # Process elements in blocks
    for hidden_start in tl.range(0, dim_size, BLOCK_SIZE):
        hidden_indices = hidden_start + tl.arange(0, BLOCK_SIZE)
        valid_hidden = hidden_indices < dim_size

        input_offset = row_idx * col_size * dim_size + col_idx * dim_size + hidden_indices
        input_val = tl.load(input_ptr + input_offset,
                            mask=valid_hidden,
                            other=0.0)

        output_offset = pid * dim_size + hidden_indices
        tl.store(output_ptr + output_offset, input_val, mask=valid_hidden)


@torch.no_grad()
def triton_masked_index_gather(output, input, start_offsets, row_indices):
    assert output.ndim == 2, "Output must be a 2D tensor"
    assert input.ndim == 3, "Input must be a 3D tensor, [row, col, dim]"
    assert start_offsets.shape[
        0] == input.shape[0] + 1, "Start offsets must be (num_experts + 1)"

    row_size = input.shape[0]
    col_size = input.shape[1]
    dim_size = input.shape[2]
    num_tokens = output.shape[0]

    grid = (num_tokens, )
    # launch kernel
    masked_index_gather_kernel[grid](output,
                                     input,
                                     start_offsets,
                                     row_indices,
                                     row_size,
                                     col_size,
                                     dim_size,
                                     BLOCK_SIZE=1024)
    return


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
    acc = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)

    # Iterate over topk experts for this token
    for k in tl.range(0, experts_per_token):
        # Check if expert is on this node
        k_offset = pid_row * experts_per_token + k
        expert_id_global = tl.load(token_selected_experts_ptr + k_offset)
        expert_id_local = expert_id_global - start_expert_id

        if expert_id_local >= 0 and expert_id_local < num_experts_per_node:
            # Get the expanded permuted row index
            expanded_original_row = pid_row + k * num_rows
            expanded_permuted_row = tl.load(unpermuted_row_to_permuted_row_ptr +
                                            expanded_original_row)

            # Reverse the gather mapping: find h3 coordinates
            # token_to_expert_map gives local expert index for this permuted row
            local_expert_idx = tl.load(token_to_expert_map_ptr +
                                       expanded_permuted_row)
            expert_start = tl.load(expert_first_token_offset_ptr +
                                   local_expert_idx)
            col_idx = expanded_permuted_row - expert_start

            # Read from h3[local_expert_idx, col_idx, hidden_offsets]
            h3_offset = (local_expert_idx * col_size * dim_size +
                         col_idx * dim_size + hidden_offsets)
            h3_val = tl.load(h3_ptr + h3_offset, mask=valid_hidden, other=0.0)

            # Load routing weight and apply
            scale = tl.load(scales_ptr + k_offset)
            acc += h3_val.to(tl.float32) * scale

    # Store result
    output_offset = pid_row * unpadded_dim_size + hidden_offsets
    tl.store(output_ptr + output_offset,
             acc.to(output_ptr.dtype.element_ty),
             mask=valid_hidden)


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
    output_dtype: Optional[torch.dtype] = None,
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
        output_dtype: Result dtype. Defaults to the dtype of the expert outputs.

    Returns:
        output: [num_rows, unpadded_hidden_size]
    """
    col_size = h3.shape[1]
    dim_size = h3.shape[2]
    start_expert_id = num_experts_per_node * ep_rank

    output = torch.empty(
        (num_rows, unpadded_hidden_size),
        dtype=output_dtype or h3.dtype,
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
        expert_ids = tl.full((BLOCK_SIZE_M, ), NUM_EXPERTS - 1, dtype=tl.int32)
        found_mask = tl.zeros((BLOCK_SIZE_M, ), dtype=tl.int1)
        for i in tl.static_range(NUM_EXPERTS):
            boundary = tl.load(expert_offsets_ptr + i + 1)
            cond = (token_offsets < boundary) & ~found_mask
            expert_ids = tl.where(cond, i, expert_ids)
            found_mask = found_mask | cond
        tl.store(token_map_ptr + token_offsets,
                 expert_ids.to(tl.int64),
                 mask=token_mask)
    elif pid_y == 1:
        # get num_tokens for each expert
        expert_mask = pid_x < NUM_EXPERTS
        next_offset = tl.load(expert_offsets_ptr + pid_x + 1,
                              mask=expert_mask,
                              other=0)
        current_offset = tl.load(expert_offsets_ptr + pid_x,
                                 mask=expert_mask,
                                 other=0)
        tokens_per_expert = next_offset - current_offset
        tl.store(masked_m_ptr + pid_x,
                 tokens_per_expert.to(tl.int32),
                 mask=expert_mask)


@nvtx_range("[DG] preprocess_after_permute")
def preprocess_after_permute(expert_first_token_offset_tensor,
                             num_permuted_tokens):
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
    masked_m = torch.empty(num_experts, dtype=torch.int32, device='cuda')
    token_to_expert_map = torch.empty(total_tokens,
                                      dtype=torch.int64,
                                      device='cuda')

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
) -> torch.Tensor:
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

    deep_gemm.m_grouped_fp8_gemm_nt_masked((a, sfa), (b, sfb),
                                           d,
                                           masked_m,
                                           expected_m,
                                           disable_ue8m0_cast=True)
    return


def set_strides(workspace: torch.Tensor, g: int, m: int, k: int):
    workspace = workspace[0:g * m * k]
    workspace = workspace.as_strided(
        size=(g, m, k),
        stride=(m * k, k, 1),
    )
    return workspace


@register_moe_impl
class DeepgemmCudaFp8BlockScalesImpl(MoEImplBase):
    """``deepgemm.cuda.grouped_gemm.fp8_block_scales``.

    DeepGEMM masked grouped GEMM over FP8 block scales, SM100/SM103/SM107.

    Args:
        num_experts (int): Number of experts in the MoE layer.
        top_k (int): Number of top experts to select for each input token.
        hidden_size (int): Size of the hidden state.
        intermediate_size (int): Size of the intermediate state.
        aux_stream_dict (Optional[Dict[AuxStreamType, torch.cuda.Stream]]): Auxiliary CUDA streams for overlapping.
        dtype (Optional[torch.dtype]): Data type for the weights.
        reduce_results (bool): Whether to reduce the results across devices.
        model_config (ModelConfig): Configuration object for the model.
    """

    descriptor = MoEImplDescriptor(
        identity=MoEImplId("deepgemm", "cuda", "grouped_gemm",
                           "fp8_block_scales"),
        scheduler_kind=MoESchedulerKind.EXTERNAL_COMM,
        capabilities=MoEStaticCapability(
            supports_graph_padding_trim=True,
            supports_eplb=True,
            supports_apply_router_weight_on_input=True),
        input_requirement=MoEInputRequirement(
            routing_scales_dtype=torch.float32,
            requires_run_moe_workspace=True,
        ),
        doc=
        "DeepGEMM masked grouped GEMM over FP8 block scales, SM100/SM103/SM107.",
    )

    # Taken off the descriptor, not restated: the scheduler reads these three
    # attributes and the registry publishes the descriptor, so a second literal
    # would let the two drift apart.
    scheduler_kind = descriptor.scheduler_kind
    capabilities = descriptor.capabilities
    input_requirement = descriptor.input_requirement

    # The DeepGEMM Triton activation kernel implements SwiGLU only, and takes
    # the clamp by value -- a per-expert tensor would never be read.
    activation_support = MoEActivationSupport(
        kinds=frozenset({ActivationType.Swiglu}),
        limit=ActivationParamShape.UNIFORM_SCALAR,
    )

    def supports_moe_output_in_alltoall_workspace(self):
        # ``run_moe`` emits into its own workspace buffers and never writes a
        # caller-supplied output tensor, so nothing would fill a workspace-backed
        # buffer that ``combine()`` then reads.
        return False

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """DeepGEMM grouped GEMM: FP8 block scales on SM100/SM103/SM107."""
        sm_version = d.env.sm
        quant_algo = p.quant_algo

        if sm_version not in {100, 103, 107}:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"DeepGemmFusedMoE requires SM100, SM103, or SM107, "
                f"got SM{sm_version}")

        # moe_permute_op only supports float32, bfloat16, float16
        if p.dtype_act not in {torch.float32, torch.bfloat16, torch.float16}:
            return _reject(
                MoERejectReason.DTYPE_UNSUPPORTED,
                f"DeepGemmFusedMoE requires float32, bfloat16, or float16 activation, "
                f"got {p.dtype_act}")

        # DeepGemmFusedMoE does NOT support unquantized mode
        if quant_algo is None:
            return _reject(
                MoERejectReason.QUANT_UNSUPPORTED,
                "DeepGemmFusedMoE does not support unquantized mode")

        # DeepGemmFusedMoE does NOT support swiglu_gptoss_style
        if p.swiglu_gptoss_style:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                "DeepGemmFusedMoE does not support swiglu_gptoss_style (bias/swiglu with custom alpha/beta/limit)"
            )

        # DeepGemmFusedMoE The inter-GEMM activation is a hardcoded silu_and_mul
        if p.activation_type != ActivationType.Swiglu:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                f"DeepGemmFusedMoE only supports SwiGLU (got {p.activation})")

        # Only FP8_BLOCK_SCALES is supported
        if quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
            return MoEEligibility.ok()

        return _reject(
            MoERejectReason.QUANT_UNSUPPORTED,
            f"DeepGemmFusedMoE does not support quant_algo={quant_algo}")

    # To reuse pytorch memory segments allocated during graph capture.
    buffers = get_memory_buffers()

    def __init__(
        self,
        *,
        routing_method: BaseMoeRoutingMethod,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        model_config: ModelConfig = ModelConfig(),
        aux_stream_dict: Optional[Dict[AuxStreamType,
                                       torch.cuda.Stream]] = None,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.
        VANILLA,
        apply_router_weight_on_input: bool = False,
        layer_idx: Optional[int] = None,
        activation: MoEActivation = DEFAULT_MOE_ACTIVATION,
        init_load_balancer: bool = False,
    ):
        # moe_max_num_tokens is set in ModelConfig.__post_init__ if not specified
        # The default value is max_num_tokens * dp_size
        # For DeepGemm, we need to limit moe_max_num_tokens to avoid OOM
        # The default moe_max_num_tokens is calculated from the following formula:
        # max_isl = 8196, max_batch_size = 1024, mtp = 0
        # max_num_tokens = ((mtp+1)*max_batch_size+max_isl+128+63)//64*64 = 9344
        # moe_max_num_tokens = max_num_tokens * 2 = 18688
        # It can avoid OOM for 8k/1k cases.
        # Preserve an explicit deployment value. Only clamp the derived
        # default, which keeps the existing OOM-safe behavior when the user
        # does not size the DeepGEMM workspace deliberately.
        _configure_deepgemm_moe_max_num_tokens(model_config)

        super().__init__(eplb=None)
        apply_moe_impl_construction_state(
            self,
            routing_method=routing_method,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=reduce_results,
            model_config=model_config,
            aux_stream_dict=aux_stream_dict,
            weight_loading_mode=weight_loading_mode,
            layer_idx=layer_idx,
            activation=activation,
            init_load_balancer=init_load_balancer,
        )
        self.apply_router_weight_on_input = apply_router_weight_on_input

        self._weights_created = False
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def _supports_load_balancer(self) -> bool:
        return True

    def _check_configs(self):
        assert self._weights_created
        if self.apply_router_weight_on_input:
            assert self.routing_method.top_k == 1, "Current walkaround only supports top-1 routing"

    def get_workspace(self,
                      m_max: int,
                      group_size: int,
                      *,
                      stream_index: int = 0) -> dict[str, torch.Tensor]:
        # Overlapping chunks need distinct scratch. Reuse each stream's named
        # buffers across layers and forwards, including CUDA graph capture.
        suffix = f"_stream_{stream_index}" if stream_index else ""

        capture_graph = torch.cuda.is_current_stream_capturing()
        hidden_size = self.hidden_size
        intermediate_size = self.intermediate_size_per_partition
        num_experts = self.expert_size_per_partition

        # create workspace
        fp8_dim = max(hidden_size, intermediate_size)
        workspace_0 = type(self).buffers.get_buffer(
            (num_experts * m_max * fp8_dim, ),
            dtype=torch.float8_e4m3fn,
            buffer_name=f"workspace_0{suffix}",
            reserve_buffer=capture_graph)
        workspace_1 = type(self).buffers.get_buffer(
            (num_experts * m_max * max(intermediate_size * 2, hidden_size), ),
            dtype=torch.bfloat16,
            buffer_name=f"workspace_1{suffix}",
            reserve_buffer=capture_graph)

        # create workspace for scaling factors
        m_padded = fp8_utils.align(m_max, 4)
        scale_k = fp8_utils.ceil_div(fp8_dim, group_size)
        scale_k_padded = fp8_utils.align(scale_k, 4)

        workspace_sf = type(self).buffers.get_buffer(
            (num_experts * (scale_k_padded // 4) * m_padded, ),
            dtype=torch.int32,
            buffer_name=f"workspace_sf{suffix}",
            reserve_buffer=capture_graph)

        workspace = {
            "workspace_0": workspace_0,
            "workspace_1": workspace_1,
            "workspace_sf": workspace_sf,
        }
        return workspace

    def get_workspaces(self, chunk_size_list: list[int]) -> list[dict]:
        """
        Get workspaces for multiple chunks.

        Args:
            chunk_size_list: List of chunk sizes

        Returns:
            List of workspace dictionaries, one per chunk
        """
        workspaces = []
        for stream_index, chunk_size in enumerate(chunk_size_list):
            m_max = fp8_utils.align(chunk_size, 128)
            workspace = self.get_workspace(m_max,
                                           128,
                                           stream_index=stream_index)
            workspaces.append(workspace)
        return workspaces

    def _get_quant_method(self):
        if self.quant_config is not None and self.quant_config.layer_quant_mode.has_any_quant(
                exclude_kv_cache=True):
            if self.quant_config.layer_quant_mode.has_fp8_block_scales():
                return DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm()
            else:
                raise ValueError(
                    f"Unsupported quantization mode: {self.quant_config.quant_mode}"
                )
        else:
            return UnquantizedFusedMoEMethod()

    def quantize_input(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        post_quant_comm: bool = True,
    ):
        """Quantize inputs prior to post-communication (alltoall/allgather) or before MoE computation.

        Args:
            x: Input tensor to quantize
            post_quant_comm:
                If True, quantize for post-quant communication path.
                If False, quantize for non-communication path

        Returns: (x, x_sf) where x_sf is None for DeepGemm

        For DeepGemm with has_deepseek_fp8_block_scales:
        - Quantization is deferred to run_moe (after permutation)
        - WAR: FP8 block scales doesn't support permutation of quantized inputs
        """
        x_sf = None
        if self.has_deepseek_fp8_block_scales:
            # FP8 block scales doesn't support permutation of quantized inputs.
            # WAR: The quantization is in run_moe.
            pass
        else:
            raise ValueError(
                f"{self.__class__.__name__} doesn't support quantization mode {self.quant_config.quant_mode}."
            )

        return x, x_sf

    def run_moe(
        self,
        ctx: MoERunContext,
        *,
        workspace: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Run MoE computation with DeepGemm backend.

        This method encapsulates the core MoE computation logic, handling FP8 block scales
        quantization with DeepGemm backend.

        Args:
            ctx: Run context; ``x`` is unquantized and ``x_sf`` must be None.
            workspace: Buffers for intermediate results, allocated once per
                      chunk by the scheduler so the aux stream can reuse them.
                      Required keys: 'workspace_0', 'workspace_1', 'workspace_sf'

        Returns:
            final_hidden_states tensor.
        """
        x = ctx.x
        token_selected_experts = ctx.token_selected_experts
        token_final_scales = ctx.token_final_scales
        x_sf = ctx.x_sf
        assert self.has_deepseek_fp8_block_scales
        assert x_sf is None
        assert workspace is not None, "workspace is required for DeepGemm backend"
        assert token_selected_experts is not None
        assert token_final_scales is not None
        # Multi-rank reduction and combine use BF16 payloads. Locally
        # the gather writes the requested activation dtype directly.
        output_dtype = (ctx.output_dtype or
                        x.dtype) if self.parallel_size == 1 else torch.bfloat16
        if x.shape[0] == 0:
            return x.new_empty((0, self.unpadded_hidden_size),
                               dtype=output_dtype)

        # Permutation. skip_data_expand=True computes the permutation maps but
        # skips the data copy, so the expanded activation and scale returns come
        # back empty. The fused expand+quant kernel re-derives the activations
        # from x via permuted_row_to_unpermuted_row_tensor instead.
        (
            permuted_row_to_unpermuted_row_tensor,
            _,  # permuted_token_selected_experts_tensor (unused)
            _,  # permuted_data_tensor (empty under skip_data_expand)
            expert_first_token_offset_tensor,
            _,  # permuted_token_final_scales_tensor (empty under skip_data_expand)
            unpermuted_row_to_permuted_row_tensor,
        ) = torch.ops.trtllm.moe_permute_op(
            x,
            token_selected_experts,
            token_final_scales,
            None,  # w3_w1_weight.view(weight_dtype),
            None,  # w2_weight.view(weight_dtype),
            None,  # quant_scales,
            input_sf=x_sf,
            num_experts_on_rank=self.expert_size_per_partition,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            cluster_size=self.cluster_size,
            cluster_rank=self.cluster_rank,
            min_latency_mode=False,
            use_fp8_block_scaling=True,
            skip_data_expand=True,
        )

        # permuted_row_to_unpermuted_row_tensor has one entry per permuted
        # (expanded) token, so its length is the expanded token count. Use it
        # instead of the uninitialized permuted_data_tensor.
        num_permuted_tokens = permuted_row_to_unpermuted_row_tensor.shape[0]
        if num_permuted_tokens == 0:
            return x.new_zeros((x.shape[0], self.unpadded_hidden_size),
                               dtype=output_dtype)

        # Preprocess after permute
        masked_m, token_to_expert_map = preprocess_after_permute(
            expert_first_token_offset_tensor, num_permuted_tokens)

        expected_m = (token_selected_experts.numel() +
                      self.expert_size_per_partition -
                      1) // self.expert_size_per_partition

        # Padding and quantization
        m_max = fp8_utils.align(x.shape[0], 128)
        act_input_fp8 = set_strides(workspace["workspace_0"],
                                    self.expert_size_per_partition, m_max,
                                    self.hidden_size)

        m_padded = fp8_utils.align(m_max, 4)
        scale_k = fp8_utils.ceil_div(self.hidden_size, 128)
        scale_k_padded = fp8_utils.align(scale_k, 4)
        act_input_sf = set_strides(workspace["workspace_sf"],
                                   self.expert_size_per_partition,
                                   scale_k_padded // 4, m_padded)

        act_input_sf = fused_expand_group_quant_fp8(
            act_input_fp8,
            act_input_sf,
            x,
            permuted_row_to_unpermuted_row_tensor,
            expert_first_token_offset_tensor,
            token_to_expert_map,
            experts_per_token=token_selected_experts.shape[1],
            group_size=128)

        # Grouped gemm 1
        h1 = set_strides(workspace["workspace_1"],
                         self.expert_size_per_partition, m_max,
                         self.intermediate_size_per_partition * 2)

        deepgemm_fp8_group_blockwise_gemm(
            d=h1,
            a=act_input_fp8,
            b=self.w3_w1_weight,
            sfa=act_input_sf,
            sfb=self.quant_scales[0],
            masked_m=masked_m,
            expected_m=expected_m,
        )

        # Activation and quantization
        act_input_fp8 = set_strides(workspace["workspace_0"],
                                    self.expert_size_per_partition, m_max,
                                    self.intermediate_size_per_partition)

        scale_k = fp8_utils.ceil_div(self.intermediate_size_per_partition, 128)
        scale_k_padded = fp8_utils.align(scale_k, 4)
        act_input_sf = set_strides(workspace["workspace_sf"],
                                   self.expert_size_per_partition,
                                   scale_k_padded // 4, m_padded)

        act_input_sf = fp8_utils.silu_and_mul_masked_post_quant_fwd(
            output=act_input_fp8,
            output_scale=act_input_sf,
            input=h1,
            quant_group_size=128,
            masked_m=masked_m,
            scale_ue8m0=True,
            swiglu_limit=self.act_clamp)

        # Grouped gemm 2
        h3 = set_strides(workspace["workspace_1"],
                         self.expert_size_per_partition, m_max,
                         self.hidden_size)

        deepgemm_fp8_group_blockwise_gemm(
            d=h3,
            a=act_input_fp8,
            b=self.w2_weight,
            sfa=act_input_sf,
            sfb=self.quant_scales[1],
            masked_m=masked_m,
            expected_m=expected_m,
        )

        # Fused gather + finalize: read h3 directly, apply routing weights,
        # accumulate to output. Eliminates intermediate permuted_data buffer.
        topk = self.routing_method.top_k
        if token_selected_experts is not None:
            # For the deepgemmlowlatency, the topk has been viewed into 1
            topk = token_selected_experts.shape[-1]

        final_hidden_states = triton_fused_gather_finalize(
            h3=h3,
            token_final_scales=token_final_scales,
            unpermuted_row_to_permuted_row=unpermuted_row_to_permuted_row_tensor,
            token_to_expert_map=token_to_expert_map,
            expert_first_token_offset=expert_first_token_offset_tensor,
            token_selected_experts=token_selected_experts,
            num_rows=x.shape[0],
            hidden_size=x.shape[1],
            unpadded_hidden_size=self.unpadded_hidden_size,
            experts_per_token=topk,
            num_experts_per_node=self.expert_size_per_partition,
            ep_rank=self.ep_rank,
            output_dtype=output_dtype,
        )

        return final_hidden_states


# An alias, not a base class, so there is no second class to keep in step.
DeepGemmFusedMoE = DeepgemmCudaFp8BlockScalesImpl
