# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_OPERAND: the MoE gate takes its replicated BF16 operand from the post-attention add + RMSNorm instead of
a ``torch.cat``.

``MiniMaxM3Gate`` computes FP32-grade logits from BF16 rows ``x`` as one cuBLAS GEMM of ``cat([x] * terms, -1)`` and
the BF16 terms of its FP32 weight side by side (``split_router_weight_bf16``); the ``cat`` is a copy kernel of its
own. The Targets run each MoE layer's post-attention norm as the op ``ops/norm/m31_dep_norm_router_operand``: up to
MAX_ROWS rows the family ``add_rmsnorm_replicated_mxfp8`` also writes the normalized rows ``terms`` times side by side
into the buffer ``reserve`` holds (and their MXFP8 form for the shared gate_up_proj, ``shared_mxfp8``), and the router
op ``ops/gemm/m31_dep_router_split_gemm`` runs the GEMM on that operand. The norm is bitwise FlashInfer's where
``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds, and the operand holds the bytes the ``cat`` writes in the
same contiguous [rows, terms * H] layout at the start of an allocation, so ``trtllm::cublas_mm`` picks the same
algorithm and the logits are the stock gate's bit for bit. More rows: FlashInfer's norm, and the router op replicates
the rows itself (the stock gate's ``cat``). This module holds the load-time part: which layers qualify
(``site_decline_reason``) and the buffer.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch

from tensorrt_llm._torch.models.modeling_minimaxm3 import ROUTER_BF16_SPLIT_TERMS, MiniMaxM3Gate

from .merge_mxfp8 import MAX_ROWS
from .norm_mxfp8 import flashinfer_norm_decline_reason

#: Copies of the normalized rows in the gate's operand.
TERMS = ROUTER_BF16_SPLIT_TERMS

# Per (device, hidden size): BF16 [MAX_ROWS, TERMS * H], allocated outside graph capture.
_BUFFERS: dict = {}


def reserve(device: torch.device, hidden_size: int) -> int:
    """Allocate the operand buffer of ``hidden_size``-wide rows on ``device`` once, outside any graph capture; returns
    its bytes."""
    key = (device, hidden_size)
    if key not in _BUFFERS:
        _BUFFERS[key] = torch.empty(
            (MAX_ROWS, TERMS * hidden_size), dtype=torch.bfloat16, device=device
        )
    return _BUFFERS[key].numel() * _BUFFERS[key].element_size()


def full_buffer(device: torch.device, hidden_size: int) -> torch.Tensor:
    """The BF16 [MAX_ROWS, TERMS * H] operand buffer ``reserve`` allocated on ``device``: a step's operand is its
    leading rows."""
    return _BUFFERS[(device, hidden_size)]


def site_decline_reason(layer: torch.nn.Module) -> Optional[str]:
    """Why ``layer``'s gate cannot take the operand from its post-attention norm, or None if it can."""
    gate = getattr(getattr(layer, "block_sparse_moe", None), "gate", None)
    if type(gate) is not MiniMaxM3Gate:
        return "no MiniMax-M3 MoE gate"
    split_weight = gate.split_weight
    if (
        split_weight is None
        or split_weight.dtype != torch.bfloat16
        or split_weight.shape[1] != TERMS * gate.hidden_size
    ):
        return f"the gate's weight is not split into {TERMS} BF16 terms"
    if layer.pre_feed_forward_fusion:
        return "the post-attention norm is fused with an AllReduce"
    norm = getattr(layer, "post_attention_layernorm", None)
    reason = flashinfer_norm_decline_reason(norm)
    if reason is not None:
        return reason
    if norm.weight.numel() != gate.hidden_size:
        return "the post-attention norm and the gate disagree on the hidden size"
    return None


def check(layers: Iterable[torch.nn.Module]) -> Optional[str]:
    """None when every MoE layer's gate can take its post-attention norm's operand, else the first layer's reason."""
    for layer in layers:
        if getattr(layer, "block_sparse_moe", None) is None:
            continue
        reason = site_decline_reason(layer)
        if reason is not None:
            return f"layer {layer.layer_idx}: {reason}"
    return None
