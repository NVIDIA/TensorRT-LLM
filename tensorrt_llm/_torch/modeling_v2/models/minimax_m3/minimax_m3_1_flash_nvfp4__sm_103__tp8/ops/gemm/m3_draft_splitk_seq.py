# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's fused context K / V projection in cuBLAS's split-K summation order, with the split-K reduce in
the GEMM's own launch.

`y[M, N] = x[M, K] @ W[N, K]^T` for M <= 8 bf16 rows, K 6144, N 1280 per rank at TP8. cuBLAS serves it with
`nvjet_sm103_tst_64x8_64x16_4x1_v_bz_splitK_TNT` (3 splits of 2048) + `splitKreduce_kernel`: each split is one fp32
accumulator fed by k16 MMA steps in K order from zero over its K range, and the reduce adds the splits' partials in
split order (p0 + p1 + p2) and rounds once to bf16. This ModelCore's `minimax_m31_tp8_draft_splitk_seq`
(`csrc/draftSplitkSeqSm103.cu`) issues the same steps (`mma.sync` m16n8k16 bf16 -> fp32; inside one step the 16 k
are permuted the same way on both operands, which does not change the bits) and the same additions, so every output is
cuBLAS's bit for bit, in one launch instead of two.

One warp (one CTA) per (16 output columns, split); the S CTAs of a column group form a cluster. A CTA's weight rows
(its split's K range, in two halves on two barriers) are bulk-copied into shared memory before the grid dependency wait;
the activation's rows follow the wait (bulk copies). Each CTA runs its split's chain; the CTAs of splits 1..S-1 write
their fp32 partials into the split-0 CTA's shared memory (distributed shared memory), and after the cluster barrier the
split-0 CTA adds them in split order and stores the bf16 outputs.
"""

from __future__ import annotations

from typing import Optional

import torch

from ... import native_ops

MAX_ROWS = 8  # capacity: fixed: the MMA's token columns (n8)
# capacity: fixed: compiled (K, split) shapes: the drafter's context K / V projection at TP8.
SHAPES = ((6144, 2048),)


def serves(n: int, k: int, m: int, split: int) -> bool:
    """Whether an [m, k] x [n, k]^T call with K split every `split` has a compiled kernel."""
    return 1 <= m <= MAX_ROWS and n % 16 == 0 and (k, split) in SHAPES


def gemm(
    x: torch.Tensor, weight: torch.Tensor, split: int, use_pdl: bool = True
) -> Optional[torch.Tensor]:
    """`x @ weight^T` (bf16 [M <= 8, K] contiguous, bf16 weight [N, K] contiguous) as cuBLAS's split-K GEMM with K
    split every `split` computes it, in one launch; None when the call is not served.
    """
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.data_ptr() % 16 != 0
        or weight.shape[1] != x.shape[1]
        or not serves(weight.shape[0], x.shape[1], x.shape[0], split)
    ):
        return None
    y = torch.empty(x.shape[0], weight.shape[0], dtype=torch.bfloat16, device=x.device)
    native_ops.minimax_m31_tp8_draft_splitk_seq(x, weight, y, int(split), bool(use_pdl))
    return y


__all__ = ["gemm", "serves", "MAX_ROWS", "SHAPES"]
