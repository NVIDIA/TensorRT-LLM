# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton helpers that decode NVFP4 paged KV bytes and E4M3 block scales into FP16 halves."""

from __future__ import annotations

import triton
import triton.language as tl

_P_SCALE = tl.constexpr(32768.0)
_P_INV_SCALE = tl.constexpr(1.0 / 32768.0)


@triton.jit
def _e2m1_to_f32(code):
    """Convert an e2m1 code (0..15, bit 3 as sign) to its exact FP32 value."""
    code = code.to(tl.int32)
    magnitude_code = code & 7
    exponent = magnitude_code >> 1
    mantissa = (magnitude_code & 1).to(tl.float32)
    magnitude = tl.where(
        exponent == 0,
        0.5 * mantissa,
        (2.0 + mantissa) * (1 << exponent).to(tl.float32) * 0.25,
    )
    return tl.where((code & 8) != 0, -magnitude, magnitude)


@triton.jit
def _nvfp4_halves(packed, scales, HAS_FP4_CVT: tl.constexpr = True):
    """Decode ``[N, D/2]`` packed e2m1 bytes and e4m3 scales into even and odd FP16 halves.

    The low nibble holds the even element and the high nibble holds the odd element.
    On SM100+, uses ``cvt.rn.f16x2.e2m1x2`` and ``cvt.rn.f16x2.e4m3x2``; on SM90, uses
    software e2m1 decoding with the same exact FP16 product.
    """
    if HAS_FP4_CVT:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b8 b0, b1, b2, b3, s0, s1, s2, s3;
            .reg .b16 t0, t1, t2, t3;
            .reg .b32 h0, h1, h2, h3, c0, c1, c2, c3;
            mov.b32 {b0, b1, b2, b3}, $4;
            mov.b32 {s0, s1, s2, s3}, $5;
            mov.b16 t0, {s0, s0};
            mov.b16 t1, {s1, s1};
            mov.b16 t2, {s2, s2};
            mov.b16 t3, {s3, s3};
            cvt.rn.f16x2.e4m3x2 c0, t0;
            cvt.rn.f16x2.e4m3x2 c1, t1;
            cvt.rn.f16x2.e4m3x2 c2, t2;
            cvt.rn.f16x2.e4m3x2 c3, t3;
            cvt.rn.f16x2.e2m1x2 h0, b0;
            cvt.rn.f16x2.e2m1x2 h1, b1;
            cvt.rn.f16x2.e2m1x2 h2, b2;
            cvt.rn.f16x2.e2m1x2 h3, b3;
            mul.rn.f16x2 h0, h0, c0;
            mul.rn.f16x2 h1, h1, c1;
            mul.rn.f16x2 h2, h2, c2;
            mul.rn.f16x2 h3, h3, c3;
            prmt.b32 $0, h0, h1, 0x5410;
            prmt.b32 $1, h2, h3, 0x5410;
            prmt.b32 $2, h0, h1, 0x7632;
            prmt.b32 $3, h2, h3, 0x7632;
            }
            """,
            constraints="=r,=r,=r,=r,r,r",
            args=[packed, scales],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=4,
        )
    scale_f16 = scales.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    packed_i32 = packed.to(tl.int32)
    even_f16 = _e2m1_to_f32(packed_i32 & 0xF).to(tl.float16) * scale_f16
    odd_f16 = _e2m1_to_f32((packed_i32 >> 4) & 0xF).to(tl.float16) * scale_f16
    return even_f16, odd_f16


@triton.jit
def _load_halves(
    cache,
    scale_rows,
    pages,
    kv_head,
    tokens,
    valid,
    stride_page,
    stride_head,
    stride_token,
    SCALE_STEP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_FP4_CVT: tl.constexpr = True,
):
    """Load and decode one tile of NVFP4 KV bytes into even and odd FP16 halves.

    ``scale_rows`` points at each token's first scale. The ``D/16`` scales lie
    ``SCALE_STEP`` bytes apart (1 for K token-major rows, 4 for V four-token groups).
    """
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16
    packed = tl.load(
        cache
        + pages[:, None] * stride_page
        + kv_head * stride_head
        + tokens[:, None] * stride_token
        + tl.arange(0, HALF)[None, :],
        mask=valid[:, None],
        other=0,
    )
    scales = tl.load(
        scale_rows[:, None] + tl.arange(0, GROUPS)[None, :] * SCALE_STEP,
        mask=valid[:, None],
        other=0,
    )
    scales = tl.reshape(tl.broadcast_to(scales[:, :, None], [BLOCK_N, GROUPS, 8]), [BLOCK_N, HALF])
    return _nvfp4_halves(packed, scales, HAS_FP4_CVT)
