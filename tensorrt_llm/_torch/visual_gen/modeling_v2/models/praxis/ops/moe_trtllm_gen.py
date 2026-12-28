# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts on TRT-LLM's trtllm-gen BF16 MoE runner, ``torch.ops.trtllm.bf16_moe_runner``.

The runner takes precomputed top-k ids and weights. With them it only permutes the tokens by expert,
runs the gate|up batched GEMM with the SwiGLU fused, the down batched GEMM, then sums the picks of
each token weighted by its top-k weights. Its cubins run on the SM100 family only.

Layout: what TRT-LLM's BF16 trtllm-gen MoE feeds the runner. Per expert, the ``w3_w1`` bank
``[2H, C]`` (the up rows, then the gate rows) has its rows interleaved for the fused SwiGLU and
shuffled for the epilogue, then splits into 64-wide K blocks: ``gemm1`` is ``[E, C / 64, 2H, 64]``.
The down bank ``[C, H]`` has its rows shuffled the same way: ``gemm2`` is ``[E, H / 64, C, 64]``.

Rounding differs from the reference: the runner reads its top-k weights in bf16, so the scaled
routing weights are rounded to bf16 once more; it fuses the SwiGLU into the gate|up GEMM; and it
rounds each down product to bf16 before the weighted float32 sum.
"""

from __future__ import annotations

import torch
from torch import Tensor

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

# Every BF16 cubin has 128-row tiles and 64- or 128-wide K tiles.
_SHAPE_ALIGNMENT = 128
# BlockMajorK: 128-byte K blocks, 64 bf16 values.
_BLOCK_K = 64
# The row shuffle of the cubins' 128-row epilogue tiles.
_EPILOGUE_TILE_M = 128
# The runner's routing kernels take at most this many experts.
_MAX_EXPERTS = 2048
# They route 1 to this many experts per token, fewer than all of them.
_MAX_TOP_K = 32
# With precomputed top-k the runner only permutes the tokens; the routing method selects its
# permutation kernels and changes no weight.
_ROUTING_METHOD = int(RoutingMethodType.Renormalize)
# Row permutations per device and bank shape, computed once.
_ROW_PERMUTATIONS: dict[torch.device, dict] = {}


def _tiles_fit(gate_up_weight: Tensor) -> bool:
    num_experts, dim, two_hidden = gate_up_weight.shape
    return (
        num_experts <= _MAX_EXPERTS
        and dim % _SHAPE_ALIGNMENT == 0
        and (two_hidden // 2) % _SHAPE_ALIGNMENT == 0
    )


def _routes(num_experts: int, top_k: int) -> bool:
    return 0 < top_k <= _MAX_TOP_K and top_k < num_experts


def supports(gate_up_weight: Tensor, down_weight: Tensor, top_k: int | None = None) -> bool:
    """Whether the runner takes these checkpoint banks and picks: bf16 on the GPU, whole tiles.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.
        top_k: Routed experts per token, 1 to 32 and fewer than ``E``; None checks the banks only.
    """
    return (
        gate_up_weight.is_cuda
        and down_weight.is_cuda
        and gate_up_weight.dtype == down_weight.dtype == torch.bfloat16
        and _tiles_fit(gate_up_weight)
        and (top_k is None or _routes(gate_up_weight.shape[0], top_k))
    )


def _block_major_k(weight: Tensor) -> Tensor:
    """``[M, K]`` contiguous as ``[K / 64, M, 64]`` (a view)."""
    rows, cols = weight.shape
    return weight.view(rows, cols // _BLOCK_K, _BLOCK_K).permute(1, 0, 2)


@torch.no_grad()
def pack(gate_up_weight: Tensor, down_weight: Tensor) -> tuple[Tensor, Tensor]:
    """The checkpoint banks in the runner's layout, as new tensors on their device.

    The banks are laid out one expert at a time, so the scratch is one expert's gate|up bank.

    Args:
        gate_up_weight: ``[E, C, 2H]``, gate then up along the last dim.
        down_weight: ``[E, H, C]``.

    Returns:
        ``gemm1`` ``[E, C / 64, 2H, 64]`` and ``gemm2`` ``[E, H / 64, C, 64]``.
    """
    if not _tiles_fit(gate_up_weight):
        raise ValueError(
            f"the trtllm-gen BF16 MoE takes widths that are multiples of {_SHAPE_ALIGNMENT} and "
            f"at most {_MAX_EXPERTS} experts, got gate_up {tuple(gate_up_weight.shape)}"
        )
    num_experts, dim, two_hidden = gate_up_weight.shape
    hidden = two_hidden // 2
    gemm1 = gate_up_weight.new_empty(num_experts, dim // _BLOCK_K, two_hidden, _BLOCK_K)
    gemm2 = down_weight.new_empty(num_experts, hidden // _BLOCK_K, dim, _BLOCK_K)
    w3_w1 = gate_up_weight.new_empty(two_hidden, dim)
    permutations = _ROW_PERMUTATIONS.setdefault(gate_up_weight.device, {})
    w3_w1_rows = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        w3_w1, permutations, epilogue_tile_m=_EPILOGUE_TILE_M, is_gated_act_gemm=True
    )
    w2_rows = trtllmgen_maybe_get_cached_w2_permute_indices(
        down_weight[0].T, permutations, epilogue_tile_m=_EPILOGUE_TILE_M
    )
    for expert in range(num_experts):
        w3_w1[:hidden].copy_(gate_up_weight[expert, :, hidden:].T)
        w3_w1[hidden:].copy_(gate_up_weight[expert, :, :hidden].T)
        gemm1[expert].copy_(_block_major_k(w3_w1[w3_w1_rows]))
        gemm2[expert].copy_(_block_major_k(down_weight[expert].T[w2_rows]))
    return gemm1, gemm2


def routed_experts(
    tokens: Tensor, *, topk_ids: Tensor, topk_weights: Tensor, gemm1: Tensor, gemm2: Tensor
) -> Tensor:
    """Weighted sum of the picked experts' SwiGLU outputs.

    Args:
        tokens: ``[T, C]`` bf16.
        topk_ids: ``[T, K]`` expert ids.
        topk_weights: ``[T, K]`` weights, rounded to bf16 for the runner.
        gemm1: ``[E, C / 64, 2H, 64]`` from :func:`pack`.
        gemm2: ``[E, H / 64, C, 64]`` from :func:`pack`.

    Returns:
        ``[T, C]`` bf16.
    """
    num_experts = gemm1.shape[0]
    (out,) = torch.ops.trtllm.bf16_moe_runner(
        routing_logits=None,
        routing_bias=None,
        hidden_states=tokens.contiguous(),
        gemm1_weights=gemm1,
        gemm2_weights=gemm2,
        num_experts=num_experts,
        top_k=topk_ids.shape[1],
        n_group=None,
        topk_group=None,
        intermediate_size=gemm2.shape[1] * _BLOCK_K,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=_ROUTING_METHOD,
        do_finalize=True,
        topk_weights=topk_weights.to(torch.bfloat16).contiguous(),
        topk_ids=topk_ids.to(torch.int32).contiguous(),
    )
    return out
