# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M (decode) BF16 linear: BF16 x [M, K] @ BF16 W [N, K]^T -> BF16 [M, N], 0 < M <= MAX_M (16), at the tuned
(N, K) of TUNED_K (the indexer's weights_proj and its wk). Port of the engine's kernels/linear_bf16_smallm.py.

One Triton split-K GEMM (grid (N/BN, SPLIT, cdiv(M, BM)), tl.dot BF16 x BF16 with FP32 accumulation over each CTA's
K slice, FP32 partials [S, M, N]); the split-K reduce sums the S partials in index order and rounds to BF16 once,
folded into the GEMM launch (last split CTA of a tile, on a self-resetting counter row of linear_fp8_smallm's pool
under this module's own tag) or as a second launch where the fold cannot apply. No float atomics.
SPLIT and BK are fixed per (N, K) for every M, so each output row's FP32 chain is the same whatever the bucket.

Numerics: F.linear's math (FP32 accumulation, one BF16 rounding), summed in another order -> class 'reordered'.
TRT-LLM's small_n_gemv (ops/small_n_gemv.py) serves M <= 8; this covers M 9..16 at these shapes (engine jobs
2459 / 2480 / 2481: weights_proj M=12 4.01 vs cuBLAS 33.0 us, M=16 4.31 vs 4.69; wk M=16 3.10 vs 5.38).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import linear_fp8_smallm as _lsm

MAX_M = 16  # BM = 16 tiles only: at 16 < M <= 32 cuBLAS ties or wins
_TAG = "lin_bf16"


@triton.jit
def _lin_bf16_splitk_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    o_ptr,
    c_ptr,
    M,
    N,
    K,
    k_per_split,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ONE: tl.constexpr,
    FOLD: tl.constexpr,
    SPLIT: tl.constexpr,
    RR: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    xp = x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    wp = w_ptr + rn[None, :].to(tl.int64) * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        a = tl.load(xp + k0, mask=mmask[:, None], other=0.0)
        b = tl.load(wp + k0)
        acc = tl.dot(a, b, acc)
    om = mmask[:, None]
    if ONE:
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=om)
    else:
        tl.store(p_ptr + (pid_k * M + rm[:, None]).to(tl.int64) * N + rn[None, :], acc, mask=om)
        if FOLD:
            tl.debug_barrier()
            tile = pid_m * tl.num_programs(0) + pid_n
            old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if old == SPLIT - 1:
                MN = M * N
                r_hi = tl.minimum(M - pid_m * BM, BM)
                for r0 in range(0, r_hi, RR):
                    rr = pid_m * BM + r0 + tl.arange(0, RR)
                    mk = (rr < M)[:, None]
                    pb = p_ptr + rr[:, None].to(tl.int64) * N + rn[None, :]
                    r = tl.load(pb, mask=mk, other=0.0, cache_modifier=".cg")
                    for i in tl.static_range(1, SPLIT):
                        r += tl.load(pb + i * MN, mask=mk, other=0.0, cache_modifier=".cg")
                    tl.store(o_ptr + rr[:, None] * N + rn[None, :], r.to(tl.bfloat16), mask=mk)
                tl.store(c_ptr + tile, 0)


@triton.jit
def _reduce_kernel(p_ptr, o_ptr, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    """out = bf16(sum_{s=0..S-1} p[s]) in index order (fixed, scheduling-independent)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < MN
    acc = tl.load(p_ptr + offs, mask=m, other=0.0)
    for i in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + i * MN + offs, mask=m, other=0.0)
    tl.store(o_ptr + offs, acc.to(tl.bfloat16), mask=m)


# (N, K) -> (BK, SPLIT) fixed for every M; (N, K, BM) -> (BN, warps, stages, fold). Only these shapes are served.
# Engine sweep experiments/czeo/lin_bf16_sweep.py (graph replay of 8 real layers, L2 flushed, job 2459).
TUNED_K: dict[tuple, tuple] = {
    (32, 5120): (256, 20),  # indexer weights_proj (all 32 index heads)
    (128, 512): (256, 1),  # indexer wk: one K slice, no reduce
}
TUNED_T: dict[tuple, tuple] = {
    (32, 5120, 16): (16, 4, 3, 1),
    (128, 512, 16): (16, 4, 3, 0),
}
_RED_BLOCK = 512
_CFG: dict[tuple, tuple] = {}
FOLD = True


def _bm(m: int) -> int:
    return 16 if m <= 16 else 32


def served(m: int, n: int, k: int) -> bool:
    return 0 < m <= MAX_M and (n, k) in TUNED_K and (n, k, _bm(m)) in TUNED_T


def pick(m: int, n: int, k: int, override=None) -> tuple:
    """override: (BN, BK, SPLIT, warps, stages, fold) -> (bm, bn, bk, split, kps, warps, stages, fold, grid, red)."""
    bm = _bm(m)
    if override is not None:
        bn, bk, split, warps, stages, fold = override
    else:
        bk, split = TUNED_K[(n, k)]
        bn, warps, stages, fold = TUNED_T[(n, k, bm)]
    assert n % bn == 0 and k % bk == 0, (n, k, bn, bk)
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)
    grid = (n // bn, split, triton.cdiv(m, bm))
    red = (triton.cdiv(m * n, _RED_BLOCK),)
    return bm, bn, bk, split, kps, warps, stages, bool(fold), grid, red


def linear_bf16_smallm(x2: torch.Tensor, w: torch.Tensor, override=None) -> torch.Tensor:
    """x2 [M, K] BF16 contiguous, w [N, K] BF16 contiguous, served(M, N, K) -> [M, N] BF16."""
    m, k = x2.shape
    n = w.shape[0]
    key = (m, n, k, override)
    c = _CFG.get(key)
    if c is None:
        c = _CFG[key] = pick(m, n, k, override)
    bm, bn, bk, split, kps, warps, stages, fold, grid, red = c
    out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    part = torch.empty((split, m, n), device=x2.device, dtype=torch.float32) if split > 1 else out
    cnt = None
    if split > 1 and fold and FOLD and grid[0] * grid[2] <= _lsm._CNT_TILES:
        cnt = _lsm._counters(x2.device, grid[0] * grid[2], tag=_TAG)
    folded = cnt is not None
    _lin_bf16_splitk_kernel[grid](
        x2,
        w,
        part,
        out,
        cnt if folded else out,
        m,
        n,
        k,
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=split == 1,
        FOLD=folded,
        SPLIT=split if folded else 1,
        RR=min(16, bm),
        num_warps=warps,
        num_stages=stages,
    )
    if split > 1 and not folded:
        _reduce_kernel[red](part, out, m * n, SPLIT=split, BLOCK=_RED_BLOCK, num_warps=4)
    return out


def warm(device) -> None:
    """Compile every served (N, K) at each int-specialization class of M (Triton keys ints on == 1 and % 16 == 0),
    both the folded and the two-launch path, before capture. Zero inputs, outputs discarded."""
    global FOLD
    for n, k in TUNED_K:
        w = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
        for m in (1, 2, 16):
            if served(m, n, k):
                x = torch.zeros(m, k, dtype=torch.bfloat16, device=device)
                linear_bf16_smallm(x, w)
                old, FOLD = FOLD, False
                try:
                    linear_bf16_smallm(x, w)
                finally:
                    FOLD = old
    torch.cuda.synchronize(device)
