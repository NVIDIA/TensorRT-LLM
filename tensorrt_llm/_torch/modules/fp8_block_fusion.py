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
from typing import TYPE_CHECKING, Literal

import torch

from ...logger import logger
from ...mapping import Mapping
from ...quantization.mode import QuantAlgo
from ..kernels.fused_ops.add_rmsnorm_fp8_quant import add_rmsnorm_fp8_quant_supported
from ..utils import is_torch_compiling
from .linear import FP8BlockScalesLinearMethod, Linear

if TYPE_CHECKING:
    from ...models.modeling_utils import QuantConfig
    from .gated_mlp import GatedMLP
    from .mamba.layernorm_gated import RMSNorm as RMSNormGated
    from .rms_norm import RMSNorm


GDN_MIN_TOKENS = 768
_Fusion = Literal["residual RMSNorm", "attention output gate", "GDN gated norm"]


def qwen_eager_fusion_disabled() -> bool:
    """Read the current setting for each eager dispatch."""
    return os.environ.get("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "0") != "0"


def single_rank_projection(mapping: Mapping) -> bool:
    return (
        mapping.tp_size == mapping.cp_size == mapping.pp_size == 1
        and not mapping.enable_attention_dp
    )


def log_block_fp8_limits(
    path: _Fusion,
    quant: QuantConfig | None,
    mapping: Mapping,
    width: int,
    *,
    head_dim: int | None = None,
) -> None:
    """Report fixed limits at construction. A parallel layer can bypass eager dispatch entirely."""
    if (
        quant is None
        or quant.quant_algo != QuantAlgo.FP8_BLOCK_SCALES
        or qwen_eager_fusion_disabled()
    ):
        return
    if not single_rank_projection(mapping):
        logger.info_once(
            "Block-FP8 %s fusion requires TP=CP=PP=1 and attention DP off. "
            "Got TP=%d, CP=%d, PP=%d, attention DP=%s",
            path,
            mapping.tp_size,
            mapping.cp_size,
            mapping.pp_size,
            mapping.enable_attention_dp,
            key=f"block_fp8_{path}_parallelism",
        )
        # A shard's width does not describe the single-rank projection.
        return
    if path == "GDN gated norm" and head_dim != 128:
        logger.info_once(
            "Block-FP8 %s fusion requires 128 channels per head. Got %s",
            path,
            head_dim,
            key=f"block_fp8_{path}_head_dim",
        )
    if width <= 0 or width % 512:
        logger.info_once(
            "Block-FP8 %s fusion requires a positive width divisible by 512. Got %d",
            path,
            width,
            key=f"block_fp8_{path}_width",
        )
    if path == "residual RMSNorm" and width > 16384:
        logger.info_once(
            "Block-FP8 %s fusion supports at most 16384 channels. Got %d",
            path,
            width,
            key=f"block_fp8_{path}_max_width",
        )


def _debug_fallback(module: Linear, path: str, reason: str, *args: int) -> None:
    if (
        not torch.compiler.is_compiling()
        and logger.is_debug_enabled()
        and isinstance(module.quant_method, FP8BlockScalesLinearMethod)
        and not qwen_eager_fusion_disabled()
    ):
        logger.debug_once("Block-FP8 %s fusion " + reason, path, *args, key=(path, reason))


def can_fuse_fp8_block_input(
    module: Linear, input: torch.Tensor, *, path: str = "projection", min_tokens: int = 1024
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
    ):
        return False
    if input.shape[0] < min_tokens:
        _debug_fallback(
            module, path, "requires at least %d rows. Got %d", min_tokens, input.shape[0]
        )
        return False
    if input.shape[1] == 0 or input.shape[1] % 512 != 0 or torch.is_grad_enabled():
        return False
    if torch.cuda.is_current_stream_capturing():
        _debug_fallback(module, path, "is unavailable during CUDA graph capture")
        return False
    return module.accepts_packed_block_fp8(input)


def can_fuse_residual_norm(
    norm: RMSNorm, mlp: GatedMLP, hidden_states: torch.Tensor, residual: torch.Tensor
) -> bool:
    """Check the in-place residual update and the dense Gate/Up input layout."""
    if mlp.split_gate_up:
        return False
    projection = mlp.gate_up_proj
    if not can_fuse_fp8_block_input(projection, hidden_states, path="residual RMSNorm"):
        return False
    if (
        not norm.use_gemma
        or norm.use_cuda_tile
        or norm.fp8_per_token_out
        or norm.fp8_scale is not None
        or norm.return_hp_output
        or (norm.is_nvfp4 and norm.nvfp4_scale is not None)
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.shape != (mlp.hidden_size,)
        or not norm.weight.is_contiguous()
        or norm.weight.device != hidden_states.device
        or mlp.swiglu_limit is not None
        or not mlp._can_fuse_swiglu_fp8_quant()
    ):
        return False
    return (
        projection.lora is None
        and projection.bias is None
        and projection.weight.shape == (2 * mlp.intermediate_size, mlp.hidden_size)
        and isinstance(residual, torch.Tensor)
        and add_rmsnorm_fp8_quant_supported(hidden_states, residual)
        and residual.device == hidden_states.device
        and not torch._C._overlaps(hidden_states, residual)
        and not qwen_eager_fusion_disabled()
    )


def can_fuse_output_gate(
    projection: Linear, attention_output: torch.Tensor, gate: torch.Tensor
) -> bool:
    """Check that the output and gate occupy distinct BF16 buffers."""
    return (
        isinstance(attention_output, torch.Tensor)
        and gate.ndim == 3
        and attention_output.shape == (gate.shape[0], gate.shape[1] * gate.shape[2])
        and can_fuse_fp8_block_input(projection, attention_output, path="attention output gate")
        and gate.dtype == torch.bfloat16
        and gate.device == attention_output.device
        and gate.is_contiguous()
        and not torch._C._overlaps(attention_output, gate)
        and not qwen_eager_fusion_disabled()
    )


def can_fuse_gdn_norm(
    norm: RMSNormGated, projection: Linear, attn_out: torch.Tensor, z: torch.Tensor
) -> bool:
    """Check that each token has a contiguous gate block, regardless of the projection width."""
    if is_torch_compiling() or z.ndim != 3:
        return False
    tokens, heads, head_dim = z.shape
    # Each scale word covers four 128-channel heads.
    if tokens < GDN_MIN_TOKENS:
        _debug_fallback(
            projection,
            "GDN gated norm",
            "requires at least %d rows. Got %d",
            GDN_MIN_TOKENS,
            tokens,
        )
        return False
    if head_dim != 128 or heads == 0 or heads % 4:
        return False
    width = heads * head_dim
    return (
        norm.fp8_scale is None
        and projection.lora is None
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (head_dim,)
        and norm.weight.is_contiguous()
        and norm.weight.device == attn_out.device
        and z.dtype == torch.bfloat16
        and z.device == attn_out.device
        and z.stride()[1:] == (head_dim, 1)
        and attn_out.shape == (tokens * heads, head_dim)
        and attn_out.is_contiguous()
        and can_fuse_fp8_block_input(
            projection, attn_out.view(-1, width), path="GDN gated norm", min_tokens=GDN_MIN_TOKENS
        )
        and not qwen_eager_fusion_disabled()
    )
