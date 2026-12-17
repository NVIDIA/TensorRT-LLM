# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LM head for a few rows as one GEMM that writes FP32 logits equal to `lm_head(x).float()` bit for bit.

The kernel accumulates K in order in FP32, as cuBLAS does, then rounds to BF16 and stores FP32, saving the separate
`.float()` copy. For row counts where cuBLAS uses another K order (`STOCK_ROWS`), the caller runs the stock head.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# One CTA row tile covers all rows.
MAX_ROWS = 128

# Row counts where cuBLAS rounds differently on sm_103 (vocab 200064, hidden 6144).
STOCK_ROWS = frozenset({1})


@triton.jit
def _lm_head_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    M,
    N,
    sxm,
    swn,
    stride_om,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NS: tl.constexpr,
):
    pn = tl.program_id(0)
    om = tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=NS):
        a = tl.load(x_ptr + om[:, None] * sxm + (k0 + ok)[None, :], mask=om[:, None] < M, other=0.0)
        b = tl.load(w_ptr + on[None, :] * swn + (k0 + ok)[:, None], mask=on[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
    out = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(
        o_ptr + om[:, None] * stride_om + on[None, :],
        out,
        mask=(om[:, None] < M) & (on[None, :] < N),
    )


def _cfg(m: int) -> Tuple[int, int, int, int]:
    """(BN, BK, stages, warps) for `m` rows."""
    if m <= 16:
        return 64, 128, 4, 4
    if m <= 64:
        return 128, 128, 4, 4
    return 256, 64, 4, 8


def _run(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    bn, bk, ns, nw = _cfg(m)
    bm = max(16, triton.next_power_of_2(m))
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _lm_head_kernel[(triton.cdiv(n, bn),)](
        x,
        w,
        out,
        m,
        n,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        NS=ns,
        num_warps=nw,
    )
    return out


def _eligible(x: torch.Tensor, lm_head: torch.nn.Module) -> bool:
    w = getattr(lm_head, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and w.stride(1) == 1
        and getattr(lm_head, "bias", None) is None
        and getattr(lm_head, "output_dtype", None) in (None, torch.bfloat16)
        and not getattr(lm_head, "has_any_quant", False)
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "tp_size", 1) == 1
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and 0 < x.shape[0] <= MAX_ROWS
        and x.shape[0] not in STOCK_ROWS
        and x.shape[1] == w.shape[1]
        and x.shape[1] % 128 == 0
    )


def logits(x: torch.Tensor, lm_head: torch.nn.Module) -> Optional[torch.Tensor]:
    """FP32 logits equal to `lm_head(x).float()`, or None when the caller must run the stock head.

    Args:
        x: [M, H] BF16 with unit column stride.
        lm_head: The LM head `Linear`: unquantized BF16 [vocab, H] weight with unit column stride, no bias, BF16
            output, no vocabulary padding and no tensor parallelism.

    Returns:
        [M, vocab] FP32, or None when M is outside 1..MAX_ROWS, M is in `STOCK_ROWS` or an operand breaks the
        contract above.
    """
    if not _eligible(x, lm_head):
        return None
    return _run(x, lm_head.weight)


__all__ = ["MAX_ROWS", "STOCK_ROWS", "logits"]
