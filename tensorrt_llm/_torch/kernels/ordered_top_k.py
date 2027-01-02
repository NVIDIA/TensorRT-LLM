# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-k over wide rows of logits, bitwise equal to ``torch.topk``, order of ties included.

Each function runs the CuTe DSL kernel of ``blackwell/top_k/ordered_top_k.py`` when the input fits
it. It runs ``torch.topk`` otherwise. The result is the same on both paths.
"""

from __future__ import annotations

import torch

from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if IS_CUTLASS_DSL_AVAILABLE:
    from .blackwell.top_k import ordered_top_k as _kernel


def ordered_top_k(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(logits, top_k, dim=-1)`` as ``(values, ids)``."""
    if IS_CUTLASS_DSL_AVAILABLE and _kernel.supports_logits(logits, top_k):
        values, ids = _kernel.ordered_top_k(logits.view(-1, logits.shape[-1]), top_k)
        shape = (*logits.shape[:-1], top_k)
        return values.view(shape), ids.view(shape)
    values, ids = torch.topk(logits, top_k, dim=-1)
    return values, ids


def shard_top_k_pairs(logits: torch.Tensor, top_k: int, id_offset: int) -> torch.Tensor:
    """The top-k of one vocabulary shard, as the operand of an all-gather.

    Args:
        logits: ``[..., shard]`` logits of this rank.
        top_k: How many values to select from each row.
        id_offset: The global id of the first value of the shard.

    Returns:
        ``[..., 2 * top_k]`` FP32: interleaved ``(global id, value)`` pairs in ``torch.topk`` order.
    """
    if IS_CUTLASS_DSL_AVAILABLE and _kernel.supports_logits(logits, top_k):
        rows = logits.view(-1, logits.shape[-1])
        pairs = _kernel.ordered_top_k(rows, top_k, id_offset=id_offset, pairs=True)
        return pairs.view(*logits.shape[:-1], 2 * top_k)
    values, ids = torch.topk(logits, top_k, dim=-1)
    return torch.stack([(ids + id_offset).float(), values.float()], dim=-1).flatten(-2)


def merge_top_k_pairs(gathered: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The global top-k of the all-gathered pairs of :func:`shard_top_k_pairs`.

    Args:
        gathered: ``[..., ranks * 2 * top_k]`` FP32 pairs in rank order.
        top_k: How many values to select from each row.

    Returns:
        ``(values, global ids)``, each ``[..., top_k]``. The values are FP32.
    """
    if IS_CUTLASS_DSL_AVAILABLE and _kernel.supports_pairs(gathered, top_k):
        rows = gathered.view(-1, gathered.shape[-1])
        values, ids = _kernel.merge_ordered_top_k(rows, top_k)
        shape = (*gathered.shape[:-1], top_k)
        return values.view(shape), ids.view(shape)
    values, selected = torch.topk(gathered[..., 1::2], top_k, dim=-1)
    return values, gathered[..., 0::2].gather(-1, selected).long()


__all__ = ["merge_top_k_pairs", "ordered_top_k", "shard_top_k_pairs"]
