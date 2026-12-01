# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 activation quantization with DeepSeek's act_quant semantics (port of the engine's quant_kernels.py).

  quant_act(x)            [M, K] BF16 -> (E4M3 [M, K], UE8M0 bytes [M, K/32])
  quant_act(x, swizzle)   same codes, scales written straight in the padded 128x4 interleaved layout of
                          block_scale_interleave / mm_mxfp8 (flat uint8 [round_up(M,128) * round_up(K/32,4)], padding 0)

Numerics (per 1x32 block along K, the DeepSeek reference act_quant):
  * amax = max|x| in FP32, clamped to >= 1e-4;
  * scale s = 2**ceil(log2(amax * fp32(1/448))) from the exponent bits (biased exponent + (mantissa != 0));
  * x / s by IEEE division (div_rn), clamp +-448, E4M3 round-to-nearest-even.
Against ``torch.ops.trtllm.mxfp8_quantize`` the codes / scales agree for every block whose amax >= 1e-4 (both use the
UE8M0 ceiling scale); blocks with amax < 1e-4 get the clamped (larger) scale here, as in the checkpoint's reference.
No host syncs; allocations from shapes only (CUDA-graph safe).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BB = 64  # 32-wide blocks per program
_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)  # fp32(1/448) once materialized next to FP32


@triton.jit
def _pow2_ceil_exp(v):
    """Biased exponent of 2**ceil(log2(v)) for positive normal FP32 v (int32)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def qdq_fp8_block(x):
    """FP32 [N, 32] tile -> its FP8 1x32 UE8M0 quant-dequant in FP32 (_fp8_quant_kernel's expressions)."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q8 = q.to(tl.float8e4nv)
    return q8.to(tl.float32) * s[:, None]


@triton.jit
def _fp8_quant_kernel(
    x_ptr,
    q_ptr,
    e_ptr,
    M,
    K,
    KB,
    KBP,
    n_entries,
    BB: tl.constexpr,
    SWIZZLE: tl.constexpr,
):
    """Programs walk the (padded) scale matrix [MP, KBP] row-major, BB entries each; entry (r, kb) is the 1x32
    block x[r, 32kb:32kb+32]. Entries outside [M, KB] write a zero scale."""
    idx = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB)
    inb = idx < n_entries
    r = idx // KBP
    kb = idx - r * KBP
    valid = inb & (r < M) & (kb < KB)
    c = tl.arange(0, 32)
    offs = r[:, None] * K + kb[:, None] * 32 + c[None, :]
    m = valid[:, None]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q8 = q.to(tl.float8e4nv)
    tl.store(q_ptr + offs, q8, mask=m)
    if SWIZZLE:
        so = (r // 128) * (KBP * 128) + (kb // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + kb % 4
    else:
        so = idx
    tl.store(e_ptr + so, tl.where(valid, e, 0).to(tl.uint8), mask=inb)


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


def quant_act_buffers(x: torch.Tensor, swizzle: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The (q, e) buffers quant_act(x, swizzle) allocates, allocated here on the current stream."""
    m, k = x.shape
    kb = k // 32
    q = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=x.device)
    if swizzle:
        e = torch.empty(_round_up(m, 128) * _round_up(kb, 4), dtype=torch.uint8, device=x.device)
    else:
        e = torch.empty(m, kb, dtype=torch.uint8, device=x.device)
    return q, e


def quant_act(
    x: torch.Tensor,
    swizzle: bool = False,
    q: torch.Tensor | None = None,
    e: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] (K % 32 == 0) -> (E4M3 [M, K], UE8M0 bytes [M, K/32] or, with swizzle, the flat padded 128x4
    interleaved layout). q / e: quant_act_buffers(x, swizzle)'s (the launch writes there)."""
    x = x.contiguous()
    m, k = x.shape
    kb = k // 32
    if q is None or e is None:
        q, e = quant_act_buffers(x, swizzle)
    if swizzle:
        mp, kbp = _round_up(m, 128), _round_up(kb, 4)
    else:
        mp, kbp = m, kb
    n = mp * kbp
    if n:
        _fp8_quant_kernel[(triton.cdiv(n, _BB),)](x, q, e, m, k, kb, kbp, n, BB=_BB, SWIZZLE=swizzle)
    return q, e
