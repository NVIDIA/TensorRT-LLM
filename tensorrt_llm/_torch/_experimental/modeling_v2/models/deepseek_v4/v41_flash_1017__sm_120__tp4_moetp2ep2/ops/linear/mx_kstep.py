# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native block-scaled MMA k-step helpers (sm_120 mma.sync kind::mxf8f6f4.block_scale, E4M3 x E4M3, UE8M0 per
1x32 block) for the decode split-K FP8 GEMMs, via tl.dot_scaled (port of the engine's kernels/mx_kstep.py).

  _mx_quant_tile(x) -> (q8, e)
      x FP32 [BM, BK] (BK a multiple of 32, masked rows loaded as 0) -> E4M3 codes [BM, BK] and int32 biased UE8M0
      exponents [BM, BK // 32], quant.quant_act's expressions exactly (bitwise its codes / scales).
  _mx_w_tile(w_ptr, ws_ptr, rn, k0, K, WSK, BK, NMASK) -> (wt, sw)
      w E4M3 [N, K] row-major; ws uint8 UE8M0 [N / 32, WSK] RAW 32x32 block scales; rn int [BN] weight rows.
      wt = w[rn, k0:k0+BK] (raw codes), sw = ws[rn // 32, k0/32 + arange(BK/32)] (the 32x32 scale broadcast to each
      of its rows: the 1x32 layout dot_scaled takes). NMASK > 0 masks rows rn >= NMASK (code 0 / scale 127).
  _mx_kstep(acc, q8, e8, wt, sw, PROMOTE) -> acc
      acc = tl.dot_scaled(q8, e8, "e4m3", wt^T, sw, "e4m3", acc). Every product is exact
      (code_x * code_w * 2^(ex + ew)); the tensor core's internal summation order: output class 'reordered'.
      PROMOTE: the dot runs on a zero accumulator and is added to acc in FP32.
"""

from __future__ import annotations

import triton
import triton.language as tl

from .quant import _INV_FP8_MAX, _pow2_ceil_exp


@triton.jit
def _mx_quant_tile(x):
    BM: tl.constexpr = x.shape[0]
    BK: tl.constexpr = x.shape[1]
    KB: tl.constexpr = BK // 32
    x3 = tl.reshape(x, [BM, KB, 32])
    amax = tl.maximum(tl.max(tl.abs(x3), axis=2), 1e-4)  # [BM, KB]
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 1/s, exact
    q = x3 * inv[:, :, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q8 = tl.reshape(q.to(tl.float8e4nv), [BM, BK])
    return q8, e


@triton.jit
def _mx_w_tile(w_ptr, ws_ptr, rn, k0, K, WSK, BK: tl.constexpr, NMASK: tl.constexpr = 0):
    KB: tl.constexpr = BK // 32
    rk = tl.arange(0, BK)
    rb = tl.arange(0, KB)
    wp = w_ptr + rn[:, None].to(tl.int64) * K + (k0 + rk)[None, :]
    sp = ws_ptr + (rn // 32)[:, None].to(tl.int64) * WSK + (k0 // 32 + rb)[None, :]
    if NMASK > 0:
        nm = (rn < NMASK)[:, None]
        wt = tl.load(wp, mask=nm, other=0.0)
        sw = tl.load(sp, mask=nm, other=127)
    else:
        wt = tl.load(wp)
        sw = tl.load(sp)
    return wt, sw


@triton.jit
def _mx_kstep(acc, q8, e8, wt, sw, PROMOTE: tl.constexpr = False):
    if PROMOTE:
        z = tl.zeros(acc.shape, dtype=tl.float32)
        acc += tl.dot_scaled(q8, e8.to(tl.uint8), "e4m3", tl.trans(wt), sw, "e4m3", acc=z)
    else:
        acc = tl.dot_scaled(q8, e8.to(tl.uint8), "e4m3", tl.trans(wt), sw, "e4m3", acc=acc)
    return acc
