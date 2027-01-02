# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The top-32 of the DFlash2 drafter logits: the shared ordered top-k kernel at k = 32."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k.ordered_top_k import (
    merge_ordered_top_k,
    ordered_top_k,
)

TOP_K = 32


def top32(
    logits: torch.Tensor,
    *,
    id_offset: int = 0,
    pairs: bool = False,
    stable: Optional[bool] = None,
    chunk: Optional[int] = None,
    index_order: bool = False,
    lamport: bool = False,
):
    """:func:`ordered_top_k` at k = 32."""
    return ordered_top_k(
        logits,
        TOP_K,
        id_offset=id_offset,
        pairs=pairs,
        stable=stable,
        chunk=chunk,
        index_order=index_order,
        lamport=lamport,
    )


def merge_top32(gathered: torch.Tensor, stable: Optional[bool] = None, lamport: bool = False):
    """:func:`merge_ordered_top_k` at k = 32."""
    return merge_ordered_top_k(gathered, TOP_K, stable=stable, lamport=lamport)


__all__ = ["TOP_K", "merge_top32", "top32"]
