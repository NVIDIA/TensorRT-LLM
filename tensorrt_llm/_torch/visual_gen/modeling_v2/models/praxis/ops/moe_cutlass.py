# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts on TRT-LLM's CUTLASS fused MoE op, ``torch.ops.trtllm.fused_moe``.

The op runs the routed experts from precomputed top-k ids and float32 weights: it gathers the tokens
of each expert, runs the gate|up grouped GEMM, the SwiGLU and the down grouped GEMM, then sums the
picks of each token weighted by its routing weights. On the SM120 family it runs bf16 experts on its
SM80-style grouped GEMM kernels; its SM120 TMA kernels take only FP4 weights.

Layout: TRT-LLM's ``w3_w1`` and ``w2`` banks of unquantized experts, K-major. ``fc1`` is
``[E, 2H, C]`` with the up rows before the gate rows, ``fc2`` is ``[E, C, H]``.

Rounding differs from the reference: at the Praxis-1 widths the op fuses the SwiGLU into the gate|up
GEMM, and it rounds each down product to bf16 before the weighted float32 sum.
"""

from __future__ import annotations

import torch
from torch import Tensor

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

# The op moves activations and weights in 128-bit vectors: 8 bf16 values.
_VECTOR = 8


def supports(gate_up_weight: Tensor, down_weight: Tensor) -> bool:
    """Whether the op runs these checkpoint banks: bf16 on the GPU, widths of whole vectors.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.
    """
    _, dim, two_hidden = gate_up_weight.shape
    return (
        gate_up_weight.is_cuda
        and down_weight.is_cuda
        and gate_up_weight.dtype == down_weight.dtype == torch.bfloat16
        and dim % _VECTOR == 0
        and (two_hidden // 2) % _VECTOR == 0
    )


@torch.no_grad()
def pack(gate_up_weight: Tensor, down_weight: Tensor) -> tuple[Tensor, Tensor]:
    """The checkpoint banks in the op's layout, as new tensors on their device.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.

    Returns:
        ``fc1`` ``[E, 2H, C]`` (the up rows, then the gate rows) and ``fc2`` ``[E, C, H]``.
    """
    num_experts, dim, two_hidden = gate_up_weight.shape
    hidden = two_hidden // 2
    fc1 = gate_up_weight.new_empty(num_experts, two_hidden, dim)
    fc1[:, :hidden].copy_(gate_up_weight[..., hidden:].transpose(1, 2))
    fc1[:, hidden:].copy_(gate_up_weight[..., :hidden].transpose(1, 2))
    return fc1, down_weight.transpose(1, 2).contiguous()


def routed_experts(
    tokens: Tensor, *, topk_ids: Tensor, topk_weights: Tensor, fc1: Tensor, fc2: Tensor
) -> Tensor:
    """Weighted sum of the picked experts' SwiGLU outputs.

    Args:
        tokens: ``[T, C]`` bf16.
        topk_ids: ``[T, K]`` expert ids.
        topk_weights: ``[T, K]`` float32 weights.
        fc1: ``[E, 2H, C]`` from :func:`pack`.
        fc2: ``[E, C, H]`` from :func:`pack`.

    Returns:
        ``[T, C]`` bf16.
    """
    (out,) = torch.ops.trtllm.fused_moe(
        input=tokens.contiguous(),
        token_selected_experts=topk_ids.to(torch.int32).contiguous(),
        token_final_scales=topk_weights.to(torch.float32).contiguous(),
        fc1_expert_weights=fc1,
        fc1_expert_biases=None,
        fc2_expert_weights=fc2,
        fc2_expert_biases=None,
        output_dtype=tokens.dtype,
        quant_scales=[],
    )
    return out
