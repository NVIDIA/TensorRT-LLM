# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode LM head as one GEMM that writes fp32 logits, bit for bit `lm_head(x).float()`.

The stock head runs the bf16 GEMM (cuBLAS, one K chain per output) and then widens the [rows, vocab] result in a
separate copy. This Triton kernel walks K in order with fp32 tensor-core accumulation (the same single chain, so the
fp32 sums equal cuBLAS's), rounds to bf16 and stores fp32. Each row count is checked against the stock path on its
first eager call; a mismatch keeps the stock path for that row count.
"""

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from ..limits import FUSED_LMHEAD_MAX_ROWS

# (rows, weight shape) -> whether the kernel matched the stock head bit for bit at that row count.
_verified: Dict[Tuple[int, Tuple[int, ...]], bool] = {}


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


def run(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 [m, V] = bf16(x @ w.T) widened, one launch."""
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


def eligible(x: torch.Tensor, lm_head) -> bool:
    """Whether the kernel serves this head call: an unquantized, unsharded, unpadded bf16 head without bias on sm_100 /
    sm_103, and at most FUSED_LMHEAD_MAX_ROWS contiguous bf16 rows."""
    w = getattr(lm_head, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and w.stride(1) == 1
        and getattr(lm_head, "bias", None) is None
        and not getattr(lm_head, "has_any_quant", False)
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "tp_size", 1) == 1
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and 0 < x.shape[0] <= FUSED_LMHEAD_MAX_ROWS
        and x.shape[1] == w.shape[1]
        and x.shape[1] % 128 == 0
        and torch.cuda.get_device_capability(w.device) in ((10, 0), (10, 3))
    )


def logits(x: torch.Tensor, lm_head) -> Optional[torch.Tensor]:
    """fp32 logits equal to `lm_head(x).float()`, or None when the stock path must run. The first eager call of a
    row count compares the kernel with the stock head and returns the stock result."""
    if not eligible(x, lm_head):
        return None
    key = (int(x.shape[0]), tuple(lm_head.weight.shape))
    ok = _verified.get(key)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ref = lm_head(x).float()
        ok = bool(torch.equal(run(x, lm_head.weight).view(torch.int32), ref.view(torch.int32)))
        _verified[key] = ok
        logger.info(
            f"[M3.1 sm103 DEP] fused LM head rows={x.shape[0]} vocab={lm_head.weight.shape[0]}: "
            f"{'bitwise equal to the stock GEMM + widening, taken' if ok else 'differs, stock head kept'}"
        )
        return ref
    return run(x, lm_head.weight) if ok else None
