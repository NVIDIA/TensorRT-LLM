# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4-split shared expert at decode sizes (0 < M <= 128): each rank computes 1/4 of the intermediate columns and
emits an FP32 partial of the full [M, H] output, summed by the MoE all-reduce.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/shared_tp.py (_w2_part_kernel, w2_partial,
swiglu_slice, W13_CFG / W2_CFG). The w1 / w3 GEMMs are the engine's linear_fp8_smallm / linear_epi chain, i.e.
this target's port of it (ops/linear: linear_fp8_smallm, linear_epi.fold_swiglu / reduce_swiglu), called exactly
as the engine's swiglu_slice calls it.

S(x) = linear(swiglu(linear(x, w1), linear(x, w3)), w2) is column-separable in its intermediate dim I (2304): with
gate / up rows and down K columns [c0, c0 + q), q = I / 4 = 576 (18 UE8M0 32-blocks, scale-aligned),
  S(x) = sum_r qdq(h_r) @ w2[:, c0_r : c0_r + 576]^T,   h_r = swiglu(x @ w1_r^T, x @ w3_r^T)   (exact per column;
the activation qdq of h is per 1x32 block along K, so each 32-block sits in one slice).

  * swiglu_slice: h_r [M, q] BF16 on the contiguous row views (M <= 16: one dual-weight folded launch; else two
    split-K launches + reduce_swiglu; same bits).
  * w2_partial: FP32 h_r @ w2_r^T on the STRIDED column views w2[:, c0:c0+q] / s2[:, c0/32:...] (no copy), one
    Triton launch on the native block-scaled MMA (x quantized in the prologue: codes / scales bitwise quant_act);
    y given: y += partial in place (the routed FP32 partial), else a new FP32 [M, H]. (SPLIT > 1 partials are
    summed in index order by the tile's last CTA on a self-resetting counter; the served configs are unsplit.)

TensorRT-LLM layout: GatedMLP keeps a 1152-column shard per rank pair (shared_tp_size 2); the ranks of a shard
split it in two 576-column parts (part index = r // 2), so over the 4 ranks every column is computed once, with no
0.5 output scale. Scales: weights.SharedTPWeights (raw 32x32 bytes describing the live 128x128-requantized weights).

Numerics: class "precision" vs the reference (y = AR(routed); y += bf16(S(x))): S's w2 K-sum is split 4 ways and
summed in FP32 by the all-reduce, and S is not rounded to BF16 before the add (engine checks
shared_tp_check.py / check_ops: h_r bitwise the full h's columns at the TUNED config, rank partials summed vs the
unsplit FP32 output, error vs the reference at most one BF16 rounding). Against TensorRT-LLM's shared GatedMLP
(1x128 activation quant, BF16 output * 0.5 on two ranks): precision.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from ..common import counters as _cnt
from ..linear import linear_epi as _epi
from ..linear import linear_fp8_smallm as _lsm
from ..linear.mx_kstep import _mx_kstep, _mx_quant_tile
from .weights import SharedTPWeights

MAX_M = 128         # engine eligible(): 0 < T <= 128
W2_BK = 64          # 576 = 9 x 64
# (BN, SPLIT, warps, stages) for the w2 slice [5120, 576] per BM (engine W2_CFG, job 2376, graph replay, weights
# streamed from DRAM: unsplit wins at every M, 3.25 | 4.55 | 9.26 us at M = 8 | 32 | 128).
W2_CFG = {16: (32, 1, 4, 3), 32: (64, 1, 4, 3), 64: (32, 1, 4, 3)}
# linear_fp8_smallm configs (BN, BK, SPLIT, warps, stages, MX) for the w1 / w3 row slices [576, 5120] per BM (engine
# W13_CFG, job 2376: M=8 10.73 us for w1 + w3 + reduce_swiglu vs the full weight's TUNED 11.06; M=32 12.42).
W13_CFG = {16: (32, 128, 8, 4, 3, 1), 32: (32, 64, 8, 4, 4, 1), 64: (32, 128, 8, 4, 3, 1)}
_TAG = "shared_tp_w2"


def _bm(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


@triton.jit
def _w2_part_kernel(x_ptr, w_ptr, ws_ptr, p_ptr, y_ptr, c_ptr, M, N, K, WSTR, WSK, k_per_split,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
                    ACC: tl.constexpr, PROMOTE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    KB: tl.constexpr = BK // 32
    rb = tl.arange(0, KB)
    rk = tl.arange(0, BK)
    rnw = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    xrow = x_ptr + rm[:, None].to(tl.int64) * K
    wrow = w_ptr + rnw[:, None].to(tl.int64) * WSTR
    srow = ws_ptr + (rnw // 32)[:, None].to(tl.int64) * WSK
    for k0 in range(k_lo, k_hi, BK):
        x = tl.load(xrow + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
        q8, e = _mx_quant_tile(x)
        wt = tl.load(wrow + (k0 + rk)[None, :])
        sw = tl.load(srow + (k0 // 32 + rb)[None, :])
        acc = _mx_kstep(acc, q8, e, wt, sw, PROMOTE)
    om = mmask[:, None]
    yp = y_ptr + rm[:, None].to(tl.int64) * N + rnw[None, :]
    if SPLIT == 1:
        if ACC:
            acc = tl.load(yp, mask=om, other=0.0) + acc
        tl.store(yp, acc, mask=om)
    else:
        MN = M * N
        pp = p_ptr + rm[:, None].to(tl.int64) * N + rnw[None, :]
        tl.store(pp + pid_k * MN, acc, mask=om)
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT - 1:
            r = tl.load(pp, mask=om, other=0.0, cache_modifier=".cg")
            for i in tl.static_range(1, SPLIT):
                r += tl.load(pp + i * MN, mask=om, other=0.0, cache_modifier=".cg")
            if ACC:
                r = tl.load(yp, mask=om, other=0.0) + r
            tl.store(yp, r, mask=om)
            tl.store(c_ptr + tile, 0)


def supported(x: torch.Tensor, sw: SharedTPWeights, y: Optional[torch.Tensor] = None) -> bool:
    """Host-side gate (no sync): BF16 contiguous x [M, H], 0 < M <= MAX_M, SM12x, y None or FP32 [M, H]
    contiguous, slice widths the configs tile exactly (engine eligible())."""
    if (x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
            or not 0 < x.shape[0] <= MAX_M or x.shape[1] != sw.w_gu.shape[1]):
        return False
    if y is not None and (y.dtype != torch.float32 or tuple(y.shape) != tuple(x.shape) or not y.is_contiguous()):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 12:
        return False
    h = x.shape[1]
    bm = _bm(x.shape[0])
    bn13, bk13 = W13_CFG[bm][:2]
    return (sw.q % 64 == 0 and sw.c0 % 32 == 0 and sw.q % bn13 == 0 and h % bk13 == 0 and sw.q % W2_BK == 0
            and h % W2_CFG[bm][0] == 0)


def w2_partial(h: torch.Tensor, w: torch.Tensor, s: torch.Tensor, y: Optional[torch.Tensor] = None,
               cfg: Optional[tuple] = None) -> torch.Tensor:
    """h [M, K] BF16 contiguous, w [N, K] E4M3 (row stride >= K, unit column stride), s [N/32, K/32] UE8M0 (unit
    column stride) -> FP32 h @ w^T [M, N]; y given (FP32 [M, N] contiguous): added into y in place, y returned."""
    m, k = h.shape
    n = w.shape[0]
    bm = _bm(m)
    bn, split, warps, stages = cfg or W2_CFG[bm]
    nk = k // W2_BK
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * W2_BK
    split = triton.cdiv(k, kps)
    grid = (n // bn, split, triton.cdiv(m, bm))
    out = y if y is not None else torch.empty((m, n), device=h.device, dtype=torch.float32)
    if m == 0:
        return out
    cnt = None
    if split > 1:
        cnt = _cnt.counters(h.device, grid[0] * grid[2], _TAG)
        if cnt is None:      # no counter pool (first call while capturing) / pool full: unsplit
            split, kps = 1, k
            grid = (n // bn, 1, triton.cdiv(m, bm))
    part = torch.empty((split, m, n), device=h.device, dtype=torch.float32) if split > 1 else out
    _w2_part_kernel[grid](h, w, s.view(torch.uint8), part, out, cnt if cnt is not None else out,
                          m, n, k, w.stride(0), s.stride(0), kps,
                          BM=bm, BN=bn, BK=W2_BK, SPLIT=split, ACC=y is not None, PROMOTE=False,
                          num_warps=warps, num_stages=stages)
    return out


def swiglu_slice(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor,
                 limit: float, override: Optional[tuple] = None) -> torch.Tensor:
    """h_r = swiglu(x @ w1_r^T, x @ w3_r^T) [M, q] BF16 on contiguous row slices (engine swiglu_slice)."""
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    m = x2.shape[0]
    cfg = override or W13_CFG.get(_bm(m))
    h = (_epi.fold_swiglu(x2, w1, s1, w3, s3, limit, override=cfg)
         if _lsm.fold_bm_ok(_bm(m), w1.shape[0], x2.shape[1]) else None)
    if h is not None:      # M <= 32 here (stage B, czie 439): one dual launch on the row views (bitwise the 3 below)
        return h
    r1 = _lsm.linear_fp8_smallm(x2, w1, s1, override=cfg, partials=True)
    r3 = _lsm.linear_fp8_smallm(x2, w3, s3, override=cfg, partials=True)
    return _epi.reduce_swiglu(r1, r3, limit)


def shared_tp_partial(x: torch.Tensor, sw: SharedTPWeights,
                      y: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """This rank's FP32 shared-expert partial [M, H] (y given: added into y in place, y returned), or None when
    supported() fails (the caller runs its own shared expert). 2 launches at M <= 16, else 4."""
    if not supported(x, sw, y):
        return None
    w1, s1, w3, s3, w2, s2 = sw.slices()
    h = swiglu_slice(x, w1, s1, w3, s3, sw.limit)
    return w2_partial(h, w2, s2, y)
