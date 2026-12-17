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

from typing import TYPE_CHECKING

import torch

from ..._utils import is_sm_100f
from ..utils import is_torch_compiling
from .linear import FP8BlockScalesLinearMethod, Linear, _fp8_block_scale_small_m_tuned

if TYPE_CHECKING:
    from .gated_mlp import GatedMLP
    from .mamba.layernorm_gated import RMSNorm as RMSNormGated
    from .rms_norm import RMSNorm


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
    if (
        type(module.quant_method) is not FP8BlockScalesLinearMethod
        or module.tp_size != 1
        or module.dtype != torch.bfloat16
        or module.disable_deep_gemm
        or module.use_cute_dsl_blockscaling_mm
        or module._locality_domain_weight_shards is not None
        or not is_sm_100f()
    ):
        return False
    weight, scale = module.weight, module.weight_scale
    if (
        weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
        or weight.shape[1] != input.shape[1]
        or not weight.is_contiguous()
        or weight.device != input.device
        or scale.device != input.device
        or scale.dtype != torch.int32
        or scale.shape != (weight.shape[0], input.shape[1] // 512)
        or scale.stride() != (1, weight.shape[0])
    ):
        return False
    if input.shape[0] <= max(module.fp8_low_m_gemm.max_m, module.fp8_low_m_gemm.kernel_max_m):
        return False
    block_scale = getattr(module, "weight_scale_block128", None)
    return not (
        block_scale is not None
        and _fp8_block_scale_small_m_tuned(input, weight, scale, block_scale)
    )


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
        or norm.weight.shape != (5120,)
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
        and projection.weight.shape == (34816, 5120)
        and can_fuse_fp8_block_input(projection, hidden_states)
        and isinstance(residual, torch.Tensor)
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.device == hidden_states.device
        and residual.is_contiguous()
        and not torch._C._overlaps(hidden_states, residual)
    )


def can_fuse_output_gate(
    projection: Linear, attention_output: torch.Tensor, gate: torch.Tensor
) -> bool:
    """Check that the output and gate occupy distinct BF16 buffers."""
    return (
        isinstance(attention_output, torch.Tensor)
        and can_fuse_fp8_block_input(projection, attention_output)
        and gate.dtype == torch.bfloat16
        and gate.device == attention_output.device
        and gate.shape == (attention_output.shape[0], 24, 256)
        and gate.stride() == (6144, 256, 1)
        and not torch._C._overlaps(attention_output, gate)
    )


def can_fuse_gdn_norm(
    norm: RMSNormGated, projection: Linear, attn_out: torch.Tensor, z: torch.Tensor
) -> bool:
    """Check the strided gate view into packed QKVZ and the 48-head projection."""
    return (
        norm.fp8_scale is None
        and projection.lora is None
        and norm.eps == 1e-6
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (128,)
        and norm.weight.is_contiguous()
        and norm.weight.device == attn_out.device
        and z.dtype == torch.bfloat16
        and z.device == attn_out.device
        and z.ndim == 3
        and z.shape[1:] == (48, 128)
        and z.stride() == (16384, 128, 1)
        and attn_out.shape == (z.shape[0] * 48, 128)
        and attn_out.is_contiguous()
        and projection.weight.shape == (5120, 6144)
        and can_fuse_fp8_block_input(projection, attn_out.view(-1, 6144), min_tokens=768)
    )
