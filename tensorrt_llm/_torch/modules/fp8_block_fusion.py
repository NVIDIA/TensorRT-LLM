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

"""Check the producer and consumer layouts for block-FP8 prefill fusions.

Each producer returns E4M3 rows and column-major, packed UE8M0 scales.
The consumer must accept that pair without doing a second input quantization.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from ...mapping import Mapping
from ..utils import is_torch_compiling
from .linear import Linear

if TYPE_CHECKING:
    from .gated_mlp import GatedMLP
    from .mamba.layernorm_gated import RMSNorm as RMSNormGated
    from .rms_norm import RMSNorm


# These dimensions describe the dense Qwen layers that support the fused producers.
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 17408
OUTPUT_GATE_SHAPE = (24, 256)
GDN_SHAPE = (48, 128)
GDN_MIN_TOKENS = 768
# QKVZ alone or QKVZ followed by 48 b and 48 a values.
GDN_GATE_STRIDES = ((16384, 128, 1), (16480, 128, 1))


def qwen_eager_fusion_disabled() -> bool:
    """Read the current setting for each eager dispatch."""
    return os.environ.get("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "0") != "0"


def single_rank_projection(mapping: Mapping) -> bool:
    return (
        mapping.tp_size == mapping.cp_size == mapping.pp_size == 1
        and not mapping.enable_attention_dp
    )


def can_fuse_fp8_block_input(
    module: Linear, input: torch.Tensor, *, min_tokens: int = 1024
) -> bool:
    """Whether a BF16 producer may supply packed UE8M0 input to this Linear.

    The caller must exclude active LoRA. Keep small-M and alternative backend
    dispatch on their normal BF16 input paths.
    """
    if (
        is_torch_compiling()
        or not input.is_cuda
        or input.dtype != torch.bfloat16
        or input.ndim != 2
        or not input.is_contiguous()
        or input.shape[0] < min_tokens
        or input.shape[1] % 512 != 0
        or torch.is_grad_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    return module.accepts_packed_block_fp8(input)


def can_fuse_residual_norm(
    norm: RMSNorm, mlp: GatedMLP, hidden_states: torch.Tensor, residual: torch.Tensor
) -> bool:
    """Check the in-place residual update and the dense Gate/Up input layout."""
    if (
        not norm.use_gemma
        or norm.use_cuda_tile
        or norm.fp8_per_token_out
        or norm.fp8_scale is not None
        or norm.return_hp_output
        or (norm.is_nvfp4 and norm.nvfp4_scale is not None)
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.shape != (HIDDEN_SIZE,)
        or not norm.weight.is_contiguous()
        or norm.weight.device != hidden_states.device
        or mlp.split_gate_up
        or mlp.swiglu_limit is not None
        or not mlp._can_fuse_swiglu_fp8_quant()
    ):
        return False
    projection = mlp.gate_up_proj
    return (
        projection.lora is None
        and projection.bias is None
        and projection.weight.shape == (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE)
        and can_fuse_fp8_block_input(projection, hidden_states)
        and isinstance(residual, torch.Tensor)
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.device == hidden_states.device
        and residual.is_contiguous()
        and not torch._C._overlaps(hidden_states, residual)
        and not qwen_eager_fusion_disabled()
    )


def can_fuse_output_gate(
    projection: Linear, attention_output: torch.Tensor, gate: torch.Tensor
) -> bool:
    """Check that the output and gate occupy distinct BF16 buffers."""
    heads, head_dim = OUTPUT_GATE_SHAPE
    width = heads * head_dim
    return (
        isinstance(attention_output, torch.Tensor)
        and attention_output.ndim == 2
        and attention_output.shape[1] == width
        and projection.weight.shape == (HIDDEN_SIZE, width)
        and can_fuse_fp8_block_input(projection, attention_output)
        and gate.dtype == torch.bfloat16
        and gate.device == attention_output.device
        and gate.shape == (attention_output.shape[0], *OUTPUT_GATE_SHAPE)
        and gate.stride() == (width, head_dim, 1)
        and not torch._C._overlaps(attention_output, gate)
        and not qwen_eager_fusion_disabled()
    )


def can_fuse_gdn_norm(
    norm: RMSNormGated, projection: Linear, attn_out: torch.Tensor, z: torch.Tensor
) -> bool:
    """Check the gate view in a separate or merged QKVZ projection."""
    if z.ndim != 3:
        return False
    tokens, heads, head_dim = z.shape
    if tokens < GDN_MIN_TOKENS or (heads, head_dim) != GDN_SHAPE:
        return False
    width = heads * head_dim
    return (
        norm.fp8_scale is None
        and projection.lora is None
        and norm.eps == 1e-6
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (head_dim,)
        and norm.weight.is_contiguous()
        and norm.weight.device == attn_out.device
        and z.dtype == torch.bfloat16
        and z.device == attn_out.device
        and z.stride() in GDN_GATE_STRIDES
        and attn_out.shape == (tokens * heads, head_dim)
        and attn_out.is_contiguous()
        and projection.weight.shape == (HIDDEN_SIZE, width)
        and can_fuse_fp8_block_input(
            projection, attn_out.view(-1, width), min_tokens=GDN_MIN_TOKENS
        )
        and not qwen_eager_fusion_disabled()
    )
