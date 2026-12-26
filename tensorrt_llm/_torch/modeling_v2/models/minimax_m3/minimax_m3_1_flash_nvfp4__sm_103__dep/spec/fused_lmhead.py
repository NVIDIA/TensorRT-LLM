# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode LM head as one GEMM that writes fp32 logits, bit for bit `lm_head(x).float()`.

Stock, the logits processor runs the bf16 LM head GEMM (cuBLAS, one K chain per output) and then widens it to fp32 (a
separate copy of [rows, vocab]). This Triton kernel walks K in order with fp32 tensor-core accumulation (the same
single chain, so the fp32 sums equal cuBLAS's), rounds to bf16 and stores fp32. It takes 2 to 128 rows on sm_103,
the row counts at which its output is bitwise cuBLAS's on this ModelCore's head (`test_dep_spec_gpu.py`); one row
keeps the stock path, where cuBLAS sums in another order.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import get_sm_version

_MIN_ROWS = 2
_MAX_ROWS = 128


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


def _cfg(m: int):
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


def _eligible(x: torch.Tensor, lm_head) -> bool:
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
        and _MIN_ROWS <= x.shape[0] <= _MAX_ROWS
        and x.shape[1] == w.shape[1]
        and x.shape[1] % 128 == 0
        and get_sm_version() == 103
    )


def logits(x: torch.Tensor, lm_head) -> Optional[torch.Tensor]:
    """fp32 logits equal to `lm_head(x).float()`, or None when the stock path must run."""
    if not _eligible(x, lm_head):
        return None
    return _run(x, lm_head.weight)
