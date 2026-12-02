# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton helpers shared by the routed-MoE, router and shared-expert kernels of this package.

Adapted from cz-inference-engine 04989526: recipes/deepseek_v41/quant_kernels.py (_pow2_ceil_exp,
_INV_FP8_MAX), kernels/ffn.py (_swiglu_math, _add_rn, _pick), kernels/moe_fp4_mx.py (_e2m1x2_to_e4m3,
_swiglu_q_tile). Expressions and constants are the engine's, byte for
byte; the only additions are ``sf_off`` / ``sf_blk`` / ``sf_kstep``, the scale-byte address of a weight block in
either the raw ``[E, rows, K/32]`` layout (tests) or TensorRT-LLM's per-expert 128x4 swizzle (cpp/tensorrt_llm/
kernels/quantization.cuh get_sf_out_offset_128x4), so the kernels read the routed experts' scales in place.
"""

from __future__ import annotations

import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice

# fp32(1/448), materialized next to FP32 operands (engine quant_kernels._INV_FP8_MAX).
_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)


@triton.jit
def _pow2_ceil_exp(v):
    """Biased exponent of 2**ceil(log2(v)) for positive normal FP32 v (int32)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def _swiglu_math(g, u, limit, CLAMP: tl.constexpr):
    """Clamped SwiGLU in FP32: u clamped to [-limit, limit], g from above; silu(g) = g / (1 + exp(-g))
    with libdevice exp and an IEEE division (torch's CUDA op order)."""
    if CLAMP:
        u = tl.minimum(tl.maximum(u, -limit), limit)
        g = tl.minimum(g, limit)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    return silu * u


@triton.jit
def _add_rn(a, b):
    """FP32 a + b as a separate IEEE add (the compiler cannot fold it into an MMA accumulation chain)."""
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)


@triton.jit
def _pick(v, kk, j: tl.constexpr):
    return tl.sum(tl.where(kk == j, v, 0.0), axis=0)


@triton.jit
def _e2m1x2_to_e4m3(b):
    """Packed E2M1 bytes (low nibble first) -> (lo, hi) E4M3 bytes worth E2M1 * 2^-6, per byte lane of
    32-bit registers: lo = (b<<4 & 0x80) | (b<<2 & 0x1C), hi = (b & 0x80) | (b>>2 & 0x1C). Exact for all 16
    codes (normal: 2^(e-7)(1+m/2); e = 0: the E4M3 subnormal m/2 * 2^-6), so the weight's UE8M0 byte is
    passed plus 6 (valid for scale bytes <= 248)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 t;
        shl.b32 t, $2, 4;
        and.b32 $0, t, 0x80808080;
        shl.b32 t, $2, 2;
        and.b32 t, t, 0x1C1C1C1C;
        or.b32 $0, $0, t;
        and.b32 $1, $2, 0x80808080;
        shr.b32 t, $2, 2;
        and.b32 t, t, 0x1C1C1C1C;
        or.b32 $1, $1, t;
        }""",
        constraints="=r,=r,r", args=[b], dtype=(tl.uint8, tl.uint8), is_pure=True, pack=4)


@triton.jit
def _swiglu_q_tile(g, u, wt, limit, CLAMP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """swiglu(g, u) * wt (route weight per row), BF16 round, then the 1x32 UE8M0 / E4M3 quant along n:
    -> (E4M3 codes [BM, BN], exponent bytes [BM, BN/32]); codes * 2^(e-127) is qdq_fp8 of the BF16 value."""
    h = _swiglu_math(g, u, limit, CLAMP)
    h = wt[:, None] * h
    h = h.to(tl.bfloat16).to(tl.float32)                            # swiglu's BF16 output
    hb = tl.reshape(h, [BM, BN // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(hb), axis=2), 1e-4)              # clamp_min(1e-4)
    v = amax * 0.002232142857142857                                   # * fp32(1/448)
    bits = v.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    s = (e << 23).to(tl.float32, bitcast=True)                        # pow2_ceil
    q = tl.div_rn(hb, s[:, :, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    return tl.reshape(q.to(tl.float8e4nv), [BM, BN]), e.to(tl.uint8)


@triton.jit
def sf_off(e, r, c, EROWS, NCOLS, SWZ: tl.constexpr):
    """int64 offset of the UE8M0 scale byte of expert e, stored row r (0 <= r < EROWS), scale column c
    (0 <= c < NCOLS = K/32) in a stacked per-expert scale tensor.
    SWZ False: raw row-major [E, EROWS, NCOLS] (the checkpoint's layout).
    SWZ True: TensorRT-LLM's batched 128x4 swizzle (block_scale_interleave of [E, EROWS, NCOLS]): per expert
    [ceil(EROWS/128), ceil(NCOLS/4), 32, 4, 4] = (row tile, col tile, r % 32, (r % 128) // 32, c % 4)
    (cpp/tensorrt_llm/kernels/quantization.cuh get_sf_out_offset_128x4; weights.py module note)."""
    e = e.to(tl.int64)
    if SWZ:
        ncp = (NCOLS + 3) // 4 * 4
        erp = (EROWS + 127) // 128 * 128
        return e * erp * ncp + sf_blk(r, c, NCOLS, True)
    return e * EROWS * NCOLS + sf_blk(r, c, NCOLS, False)


@triton.jit
def sf_blk(r, c, NCOLS, SWZ: tl.constexpr):
    """int64 offset of scale (r, c) inside ONE expert's scale block (r counted from the block's first row, which
    for a swizzled block must be a row-tile boundary; the caller adds the expert's base offset). SWZ False: raw
    r * NCOLS + c. SWZ True: TensorRT-LLM's 128x4 swizzle with NCOLS padded to 4 (weights.swizzled_offset)."""
    r = r.to(tl.int64)
    c = c.to(tl.int64)
    if SWZ:
        ncp = (NCOLS + 3) // 4 * 4
        return (r // 128) * (ncp * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    return r * NCOLS + c


@triton.jit
def sf_kstep(k0, SWZ: tl.constexpr):
    """What a K step at k0 adds to a weight tile's scale offsets built at k = 0 (columns kq = arange(BK / 32)): k0 is
    a multiple of BK, a power of two >= 32. Raw: k0 / 32. Swizzled: (k0 / 128) * 512 + (k0 / 32) % 4, exact because
    BK either divides 128 (the tile's columns stay inside one 4-column group) or is a multiple of 128 (k0 / 32 is a
    multiple of 4). Lets the kernels keep the address math out of their K loops."""
    if SWZ:
        return (k0 // 128) * 512 + (k0 // 32) % 4
    return k0 // 32
