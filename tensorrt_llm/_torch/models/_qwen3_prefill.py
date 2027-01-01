# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 projections for the final Qwen3 layer during packed prefill."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter

from ..distributed import AllReduceParams
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import Linear, UnquantizedLinearMethod
from ..modules.low_m_gemm import _should_apply_low_m_gemm

if TYPE_CHECKING:
    from ..attention.backends import AttentionMetadata
    from .modeling_qwen3 import Qwen3Attention


def _plain_bf16_projection(proj: Linear, x: torch.Tensor, shape: tuple[int, int]) -> bool:
    """Check the physical layout before bypassing a local BF16 projection."""
    if (
        type(proj) is not Linear
        or proj._forward_hooks
        or proj._forward_pre_hooks
        or type(proj.quant_method) is not UnquantizedLinearMethod
        or proj.tp_size != 1
        or proj.bias is not None
        or proj.use_custom_cublas_mm
        or proj.use_cute_dsl_bf16_gemm
        or proj.partition_plan.enabled
        or _should_apply_low_m_gemm(x, proj)
    ):
        return False
    w = proj.weight
    return (
        w.shape == shape
        and w.dtype == torch.bfloat16
        and w.device == x.device
        and w.is_contiguous()
    )


def _use_qwen3_8b_projections(
    attn: Qwen3Attention, x: torch.Tensor, num_tokens: int, active: int
) -> bool:
    """Restrict the specialized projections to large Qwen3-8B prefills."""
    # Smaller prefills can select a different BF16 reduction order.
    if num_tokens < 256 or active > 8:
        return False
    cfg = attn.pretrained_config
    return (
        cfg.num_hidden_layers == 36
        and attn.layer_idx == cfg.num_hidden_layers - 1
        and cfg.intermediate_size == 12288
        and attn.num_heads == 32
        and attn.num_key_value_heads == 8
        and attn.head_dim == 128
        and attn.mapping.world_size == 1
        and not attn.attn_output_gate
        and x.ndim == 2
        and x.shape[1] == 4096
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not nn.modules.module._global_forward_pre_hooks
        and not nn.modules.module._global_forward_hooks
        and (get_sm_version() == 90 or is_blackwell_datacenter())
    )


def _project_kv_prefix(
    x: torch.Tensor, weight: torch.Tensor, prefix: int, query_width: int
) -> torch.Tensor:
    """Keep the fused QKV layout but compute Q only for the decode suffix."""
    qkv = x.new_empty((x.shape[0], weight.shape[0]))
    qkv[:prefix, :query_width].zero_()
    torch.mm(x[:prefix], weight[query_width:].t(), out=qkv[:prefix, query_width:])
    if prefix < x.shape[0]:
        torch.mm(x[prefix:], weight.t(), out=qkv[prefix:])
    return qkv


def _grouped_down_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Split the output features without splitting the reduction dimension."""
    # The 4096 output features form 128 groups of 32. Each group reduces all 12288 inputs.
    groups = 128
    out = x.new_empty((x.shape[0], weight.shape[0]))
    torch.bmm(
        x.expand(groups, -1, -1),
        weight.view(groups, -1, weight.shape[1]).transpose(1, 2),
        out=out.view(x.shape[0], groups, -1).transpose(0, 1),
    )
    return out


def project_qkv(attn: Qwen3Attention, x: torch.Tensor, prefix: int) -> torch.Tensor:
    """Project all K/V rows and only the decode queries when the layout permits it."""
    n = x.shape[0]
    if _use_qwen3_8b_projections(attn, x, n, n - prefix) and _plain_bf16_projection(
        attn.qkv_proj, x, (6144, 4096)
    ):
        return _project_kv_prefix(x, attn.qkv_proj.weight, prefix, attn.q_size)
    return attn.qkv_proj(x)


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    if rows <= x.shape[0]:
        return x
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))


def project_output(attn: Qwen3Attention, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
    # Pad small BF16 projections to reduce rounding differences with dense prefill.
    # Keep the original row count if the entire batch is smaller than the target.
    rows = min(num_tokens, 32 if get_sm_version() == 90 else 16)
    return attn.o_proj(_pad_rows(x, rows))[: x.shape[0]]


def prefill_mlp(
    mlp: GatedMLP, attn: Qwen3Attention, x: torch.Tensor, metadata: AttentionMetadata, **kwargs
) -> torch.Tensor:
    """Run the MLP on retained rows with padding for small BF16 projections."""
    num_tokens = metadata.num_tokens
    active = x.shape[0]
    if (
        _use_qwen3_8b_projections(attn, x, num_tokens, active)
        and type(mlp) is GatedMLP
        and not mlp._forward_hooks
        and not mlp._forward_pre_hooks
        and not mlp.split_gate_up
        and _plain_bf16_projection(mlp.gate_up_proj, x, (24576, 4096))
        and _plain_bf16_projection(mlp.down_proj, x, (4096, 12288))
    ):
        # SM100 uses a different gate reduction for one to eight rows.
        gate_input = _pad_rows(x, 16) if get_sm_version() == 100 else x
        activated = mlp._apply_activation(mlp.gate_up_proj(gate_input)[:active])
        return _grouped_down_projection(activated, mlp.down_proj.weight)

    # Avoid crossing the dense GEMM reduction boundaries for short prefills.
    rows = min(num_tokens, 192) if num_tokens > 128 else active
    if (
        num_tokens > 8
        and attn.pretrained_config.intermediate_size == 12288
        and get_sm_version() in (90, 100)
    ):
        rows = min(num_tokens, 256)
    return mlp(
        _pad_rows(x, rows),
        all_rank_num_tokens=metadata.all_rank_num_tokens,
        final_all_reduce_params=AllReduceParams(enable_allreduce=False),
        cutlass_min_latency_mode=False,
        **kwargs,
    )[:active]
