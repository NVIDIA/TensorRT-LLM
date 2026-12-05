# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared Triton MXFP8 K128 R128c4 quantization helpers for SM107 DEP fused GEMM prologues.

Used by ``layer_norm_fp8_block_scale_linear`` and ``mla_v_up_fp8_block_scale_linear`` so both
share the exact bf16 rounding, reciprocal approximation, UE8M0 K128 quantization, and R128c4
scale-word addressing logic without duplication.
"""

from __future__ import annotations

import triton
import triton.language as tl

#: Rows of one R128c4 scale tile: the scale buffer covers the rows rounded up to it.
SF_TILE_ROWS = 128


@triton.jit
def round_bf16(x):
    """fp32 rounded to bf16 (to nearest, ties to even) and widened back.

    An inline ``cvt.rn.bf16.f32`` prevents the compiler from folding a bare
    ``.to(bf16).to(fp32)`` pair away.
    """
    r = tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )
    return r.to(tl.float32)


@triton.jit
def rcp_approx(x):
    """``rcp.approx.ftz.f32``, the reciprocal the MXFP8 quantizer scales amax by."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def r128c4_scale_word_index(row, block_idx, num_blocks):
    """Int32 word offset in an R128c4 scale buffer for ``(row, block_idx)``.

    R128c4 is ``[ceil(rows / 128), num_blocks, 32, 4, 4]`` bytes: a row's K128 exponent fills
    its four K32 slots as one packed int32 word at ``(row % 32, (row % 128) // 32)``.
    """
    return (row // 128) * num_blocks * 128 + block_idx * 128 + (row % 32) * 4 + (row % 128) // 32


@triton.jit
def quantize_k128_ue8m0(y, NUM_ROWS: tl.constexpr):
    """Quantize a ``[NUM_ROWS, 128]`` fp32 block into e4m3 codes and packed R128c4 UE8M0 words.

    Matches ``fp8_quantize_1x128_packed_ue8m0``: amax floored at ``1e-10``, multiplied by
    ``rcp.approx(448.0)``, exponent rounded up to a power-of-two UE8M0 byte (clamped at 254),
    and ``y`` scaled by the exact inverse power of two before e4m3 conversion.
    """
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    raw = (amax * rcp_approx(tl.full([NUM_ROWS], 448.0, tl.float32))).to(tl.int32, bitcast=True)
    exponent = tl.minimum((raw >> 23) + ((raw & 0x7FFFFF) != 0).to(tl.int32), 254)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    codes = (y * inverse[:, None]).to(tl.float8e4nv)
    scale_word = exponent * 0x01010101
    return codes, scale_word
