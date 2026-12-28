# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill router logits without materializing the replicated router input.

The router computes FP32-grade logits as `cat([x] * terms, -1) @ split_weight.t()`, where `split_weight` holds the
BF16 terms of the FP32 router weight side by side along K. For prefill inputs the `cat` costs more than the GEMM.
`router_split_logits` reads `x` once per term instead, walking K in the concatenated order into one FP32
accumulator. Where cuBLAS also uses one K chain (`ROUTER_TRITON_ROWS`), the logits are bitwise equal; elsewhere the
router keeps its cuBLAS GEMM.

Each CTA computes two 128-row blocks (j and j + grid), which halves the CTAs competing for HBM and L2.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl

ROUTER_TRITON_ROWS: Tuple[Tuple[int, int], ...] = ((8625, 16384),)
"""Row counts where the kernel matches the cuBLAS router GEMM bit for bit on SM103 (hidden 6144, 128 experts)."""

# The K step does not change the K order, so the logits do not depend on it.
_BM, _BK, _NUM_WARPS, _NUM_STAGES = 128, 64, 8, 5


@triton.jit
def _router_split_persistent_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    num_rows,
    stride_xm,
    stride_wn,
    stride_om,
    HIDDEN: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TERMS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # K runs in the order of cat([x] * TERMS, -1).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nblk = tl.cdiv(num_rows, BM)
    offs_n = tl.arange(0, NUM_EXPERTS)
    offs_k = tl.arange(0, BK)
    for blk in range(pid, nblk, nprog):
        offs_m = blk * BM + tl.arange(0, BM)
        row_mask = offs_m[:, None] < num_rows
        acc = tl.zeros((BM, NUM_EXPERTS), dtype=tl.float32)
        for t in tl.static_range(TERMS):
            for k0 in range(0, HIDDEN, BK):
                a = tl.load(
                    x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :],
                    mask=row_mask,
                    other=0.0,
                )
                b = tl.load(
                    w_ptr + offs_n[None, :] * stride_wn + (t * HIDDEN + k0 + offs_k)[:, None]
                )
                acc = tl.dot(a, b, acc)
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], acc, mask=row_mask)


def router_split_applies(x: torch.Tensor, split_weight: torch.Tensor, hidden_size: int) -> bool:
    """Whether `router_split_logits` matches the cuBLAS router GEMM for this input and operand layout."""
    if x.dim() != 2:
        return False
    rows = x.shape[0]
    if not any(lo <= rows <= hi for lo, hi in ROUTER_TRITON_ROWS):
        return False
    num_experts = split_weight.shape[0]
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and split_weight.dtype == torch.bfloat16
        and x.shape[1] == hidden_size
        and x.stride(1) == 1
        and split_weight.is_contiguous()
        and split_weight.shape[1] % hidden_size == 0
        and hidden_size % _BK == 0
        and num_experts in (64, 128)
    )


def router_split_logits(
    x: torch.Tensor, split_weight: torch.Tensor, hidden_size: int
) -> torch.Tensor:
    """FP32 `cat([x] * terms, -1) @ split_weight.t()` without the `cat`.

    Args:
        x: [M, H] BF16 with unit column stride; see `router_split_applies`.
        split_weight: [E, terms * H] BF16, contiguous.
        hidden_size: H.

    Returns:
        [M, E] FP32 logits.
    """
    rows = x.shape[0]
    num_experts = split_weight.shape[0]
    out = torch.empty((rows, num_experts), dtype=torch.float32, device=x.device)
    grid = triton.cdiv(triton.cdiv(rows, _BM), 2)
    _router_split_persistent_kernel[(grid,)](
        x,
        split_weight,
        out,
        rows,
        x.stride(0),
        split_weight.stride(0),
        out.stride(0),
        HIDDEN=hidden_size,
        NUM_EXPERTS=num_experts,
        TERMS=split_weight.shape[1] // hidden_size,
        BM=_BM,
        BK=_BK,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return out


__all__ = ["ROUTER_TRITON_ROWS", "router_split_applies", "router_split_logits"]
