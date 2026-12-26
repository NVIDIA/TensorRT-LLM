# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for NVFP4 paged index-key quantization and storage."""

from __future__ import annotations

import triton
import triton.language as tl

_E4M3_MAX = tl.constexpr(448.0)


@triton.jit
def _rcp_approx(x):
    """Compute approximate float32 reciprocal with flush-to-zero."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _e2m1x2(lo, hi):
    """Pack two float32 values into one E2M1x2 byte with ``lo`` in the low nibble."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t; .reg .b16 s; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; "
        "mov.b16 s, {t, t}; cvt.u32.u16 $0, s; }",
        "=r,f,f",
        [lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["keys_stride", "cache_slot_stride", "offsets_stride", "slot_scale"])
def _index_key_store_nvfp4_kernel(
    keys,
    keys_stride,
    cache,
    cache_slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_pos,
    slot_scale,
    TPB: tl.constexpr,
    D: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    GROUPS: tl.constexpr = D // 16
    r = tl.program_id(0)
    b = tl.load(row_req + r)
    pos = tl.load(row_pos + r)
    page_offset = tl.load(offsets + b.to(tl.int64) * offsets_stride + pos // TPB)
    slot = (page_offset // slot_scale).to(tl.int64)
    pairs = tl.arange(0, HALF)
    base_k = keys + r.to(tl.int64) * keys_stride
    lo = tl.load(base_k + 2 * pairs).to(tl.float32)
    hi = tl.load(base_k + 2 * pairs + 1).to(tl.float32)
    pair_max = tl.maximum(tl.abs(lo), tl.abs(hi))
    block_max = tl.max(tl.reshape(pair_max, [GROUPS, 8]), axis=1)
    sf_value = tl.minimum(block_max * _rcp_approx(tl.full([GROUPS], 6.0, tl.float32)), _E4M3_MAX)
    sf_code = sf_value.to(tl.float8e4nv)
    sf_rounded = sf_code.to(tl.float32)
    out_scale = tl.where(sf_rounded > 0.0, _rcp_approx(sf_rounded), 0.0)
    lo_scaled = tl.reshape(tl.reshape(lo, [GROUPS, 8]) * out_scale[:, None], [HALF])
    hi_scaled = tl.reshape(tl.reshape(hi, [GROUPS, 8]) * out_scale[:, None], [HALF])
    packed = (_e2m1x2(lo_scaled, hi_scaled) & 0xFF).to(tl.uint8)
    sf_u8 = sf_code.to(tl.uint8, bitcast=True)
    tok = pos % TPB
    page_base = cache + slot * cache_slot_stride
    tl.store(page_base + tok * HALF + pairs, packed)
    tl.store(page_base + TPB * HALF + tok * GROUPS + tl.arange(0, GROUPS), sf_u8)
