# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for NVFP4 paged index-key quantization store and fallback scoring."""

from __future__ import annotations

import triton
import triton.language as tl

from ...ops.attention.qsa_paged_kv_store_nvfp4 import _e2m1x2, _rcp_approx
from ...ops.attention.qsa_paged_sparse_gqa_nvfp4 import _nvfp4_halves

_E4M3_MAX = tl.constexpr(448.0)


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


@triton.jit(
    do_not_specialize=[
        "q_stride",
        "cache_slot_stride",
        "offsets_stride",
        "logits_stride",
        "slot_scale",
        "num_splits",
    ]
)
def _index_scores_nvfp4_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    TPB: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    GROUPS: tl.constexpr = D // 16
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    half_d = tl.arange(0, HALF)
    grp = tl.arange(0, GROUPS)
    q_base = q + rows[:, None].to(tl.int64) * q_stride
    q_even = tl.load(q_base + (2 * half_d)[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
    q_odd = tl.load(q_base + (2 * half_d + 1)[None, :], mask=row_ok[:, None], other=0.0).to(
        tl.float16
    )
    n_local = tl.arange(0, BN)
    for kt in tl.range(split, tl.cdiv(extent, BN), num_splits, num_stages=3):
        n0 = kt * BN
        page_off = tl.load(offsets + b * offsets_stride + n0 // TPB)
        slot = (page_off // slot_scale).to(tl.int64)
        page_base = cache + slot * cache_slot_stride
        within = (n0 % TPB) + n_local
        pos = n0 + n_local
        valid = pos < extent
        packed = tl.load(
            page_base + within[:, None] * HALF + half_d[None, :],
            mask=valid[:, None],
            other=0,
        )
        sf_raw = tl.load(
            page_base + TPB * HALF + within[:, None] * GROUPS + grp[None, :],
            mask=valid[:, None],
            other=0,
        )
        sf = tl.reshape(tl.broadcast_to(sf_raw[:, :, None], [BN, GROUPS, 8]), [BN, HALF])
        k_even, k_odd = _nvfp4_halves(packed, sf)
        s = tl.dot(q_even, tl.trans(k_even))
        s = tl.dot(q_odd, tl.trans(k_odd), acc=s)
        tl.store(
            logits + rows[:, None].to(tl.int64) * logits_stride + pos[None, :],
            s,
            mask=row_ok[:, None] & (pos[None, :] < lens[:, None]),
        )
