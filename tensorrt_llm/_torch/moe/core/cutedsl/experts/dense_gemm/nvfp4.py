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
"""NVFP4 dense-GEMM experts on Blackwell."""

import torch

from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf
from tensorrt_llm.quantization.utils import fp4_utils


@torch.compile(options={"max-autotune": True})
def gen_fc2_alpha_fused(
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    alpha: torch.Tensor | None,
    alpha_max: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate fc2 alpha values, optionally normalized for FC1 alpha_post fusion.

    Instead of:
        1. zeros() -> scatter_() -> multiply with alpha (operates on large [N, E] tensor)

    We do:
        1. Gather alpha values for selected experts (small [N, top_k] tensor)
        2. Multiply scales with gathered alpha (small tensor operation)
        3. Optionally normalize by alpha_max for FC1 alpha_post fusion
        4. Scatter to output (single write to large tensor)

    This reduces memory bandwidth by avoiding read-modify-write on the large tensor.

    Args:
        token_selected_experts: Expert indices for each token [num_tokens, top_k]
        token_final_scales: Final scaling factors [num_tokens, top_k]
        alpha: Per-expert alpha values [expert_size]
        alpha_max: Max alpha value for normalization (optional)
        output: Pre-allocated output buffer [num_tokens, expert_size] (optional).
                If None, a new tensor will be allocated (not compatible with CUDA graph).
    """
    # Pre-compute scaled values on small tensor [num_tokens, top_k]
    if alpha is not None:
        # Gather alpha for selected experts: alpha[expert_idx] for each selection
        gathered_alpha = alpha[token_selected_experts.long()]  # [num_tokens, top_k]
        scaled_values = token_final_scales * gathered_alpha
    else:
        scaled_values = token_final_scales

    # Normalize by alpha_max for FC1 alpha_post fusion
    if alpha_max is not None:
        scaled_values = scaled_values / alpha_max

    # Use pre-allocated output or create new tensor
    if output is not None:
        output.zero_()
        fc2_alpha = output
    else:
        assert alpha is not None, (
            "alpha must be provided when output buffer is not pre-allocated, "
            "since expert_size cannot be inferred from token_final_scales alone"
        )
        num_tokens = token_selected_experts.shape[0]
        expert_size = alpha.shape[0]
        fc2_alpha = torch.zeros(
            [num_tokens, expert_size],
            dtype=torch.float32,
            device=token_selected_experts.device,
        )

    return fc2_alpha.scatter_(1, token_selected_experts.long(), scaled_values)


def pack_dense_gemm_fc2_weight(weight: torch.Tensor) -> torch.Tensor:
    """Store expert-major FC2 rows in (hidden, expert, packed K) order."""
    return weight.transpose(0, 1).contiguous().reshape_as(weight)


def unpack_dense_gemm_fc2_(weight: torch.Tensor, scales: torch.Tensor) -> None:
    """Restore expert-major rows and swizzled scale tiles before a sparse refit."""
    experts, hidden, _ = weight.shape
    # Each expert spans whole 4-column scale tiles. Within a 128-row tile,
    # all its swizzled bytes stay together when the experts concatenate on K.
    for tensor, rows in ((weight, hidden), (scales, hidden // 128)):
        expert_major = tensor.view(rows, experts, -1).transpose(0, 1)
        tensor.copy_(expert_major.contiguous().view_as(tensor))


def pack_dense_gemm_fc2_scales(
    weight_scale: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    scaling_vector_size: int,
) -> torch.Tensor:
    """Pack FC2 block scales in (hidden, expert) order for the dense GEMM."""
    rows = fp4_utils.pad_up(hidden_size, 128)
    cols = fp4_utils.pad_up(intermediate_size // scaling_vector_size, 4)
    linear = unswizzle_sf(
        weight_scale.view(torch.uint8),
        hidden_size * num_experts,
        intermediate_size,
        scaling_vector_size,
    ).view(num_experts, rows, cols)
    dense = linear.transpose(0, 1).reshape(rows, num_experts * cols)
    packed = swizzle_sf(dense, hidden_size, num_experts * intermediate_size, scaling_vector_size)
    return packed.view(weight_scale.dtype).view_as(weight_scale)


def dense_gemm_nvfp4_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_weight_scale: torch.Tensor,
    fc31_alpha: torch.Tensor,
    fc2_input_scale: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_scale: torch.Tensor,
    fc2_alpha: torch.Tensor,
    fc2_alpha_buffer: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    scaling_vector_size: int,
    fc2_alpha_max: torch.Tensor | None = None,
    alpha_stream: torch.cuda.Stream | None = None,
    main_event: torch.cuda.Event | None = None,
    alpha_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    """Run FC1 and FC2, folding the routing scales into FC1 or FC2 as requested."""
    if x.size(0) == 0:
        return x.new_empty((0, hidden_size), dtype=torch.bfloat16)
    if fc2_alpha_max is None and alpha_stream is not None:
        assert main_event is not None
        main_event.record()
    x_sf = swizzle_sf(x_sf, x.size(0), hidden_size)
    alpha_post = None
    if fc2_alpha_max is not None:
        alpha_post = gen_fc2_alpha_fused(
            token_selected_experts, token_final_scales, fc2_alpha, fc2_alpha_max, fc2_alpha_buffer
        )
    intermediate, intermediate_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_moe_blackwell(
        x,
        fc1_weight.view(torch.uint8),
        x_sf,
        fc1_weight_scale,
        fc31_alpha,
        alpha_post,
        fc2_input_scale,
        expert_count=num_experts,
        weight_per_expert=2 * intermediate_size,
        output_dtype=torch.float4_e2m1fn_x2,
        scaling_vector_size=scaling_vector_size,
    )
    fc2_weight = fc2_weight.view(torch.uint8).reshape(hidden_size, -1)
    if fc2_alpha_max is not None:
        return torch.ops.trtllm.nvfp4_gemm(
            intermediate.view(torch.uint8),
            fc2_weight,
            intermediate_sf.view(torch.uint8).reshape(-1),
            fc2_weight_scale.view(torch.uint8),
            fc2_alpha_max,
            torch.bfloat16,
            allowed_backends="cutlass,cublaslt,cutedsl,cuda_core",
        )

    if alpha_stream is None:
        alpha = gen_fc2_alpha_fused(
            token_selected_experts, token_final_scales, fc2_alpha, output=fc2_alpha_buffer
        )
    else:
        assert main_event is not None and alpha_event is not None
        with torch.cuda.stream(alpha_stream):
            main_event.wait()
            alpha = gen_fc2_alpha_fused(
                token_selected_experts, token_final_scales, fc2_alpha, output=fc2_alpha_buffer
            )
            alpha_event.record()
        alpha_event.wait()
    return torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_fc2_blackwell(
        intermediate,
        fc2_weight,
        intermediate_sf.reshape(-1),
        fc2_weight_scale,
        alpha,
        expert_count=num_experts,
        weight_per_expert=intermediate_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=scaling_vector_size,
    )
