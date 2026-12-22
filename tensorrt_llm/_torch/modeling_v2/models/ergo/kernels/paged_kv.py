# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append BF16 K/V to an E4M3 cache and gather pages into BF16 context scratch."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["nctx", "ctx_tokens", "gen_q"])
def _append_kernel(
    x,
    xs,
    pool,
    table,
    ts,
    vs,
    seq,
    cu,
    qctx,
    kvctx,
    nctx,
    ctx_tokens,
    gen_q,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    r, tile = tl.program_id(0), tl.program_id(1)
    if r < nctx:
        start = tl.load(cu + r)
        q = tl.load(qctx + r)
        length = tl.load(kvctx + r)
    else:
        start = ctx_tokens + (r - nctx) * gen_q
        q = gen_q
        length = tl.load(seq + r)
    j = tile * TILE + tl.arange(0, TILE)
    # Physical rows in a padded generation step can have no new keys.
    valid = (j < q) & (length >= q)
    pos = length - q + j
    row = table + r.to(tl.int64) * ts
    kb = tl.load(row + pos // PAGE, mask=valid, other=0).to(tl.int64)
    vb = tl.load(row + vs + pos // PAGE, mask=valid, other=0).to(tl.int64)
    dim = tl.arange(0, D)
    src = x + (start + j).to(tl.int64)[:, None] * xs + HQ * D + dim[None, :]
    for h in tl.static_range(HKV):
        key = tl.load(src + h * D, mask=valid[:, None], other=0).to(tl.float32)
        val = tl.load(src + (HKV + h) * D, mask=valid[:, None], other=0).to(tl.float32)
        off = ((h * PAGE + pos % PAGE).to(tl.int64) * D)[:, None] + dim[None, :]
        tl.store(
            pool + (kb * (HKV * PAGE * D))[:, None] + off,
            tl.clamp(key, -448.0, 448.0).to(tl.float8e4nv),
            mask=valid[:, None],
        )
        tl.store(
            pool + (vb * (HKV * PAGE * D))[:, None] + off,
            tl.clamp(val, -448.0, 448.0).to(tl.float8e4nv),
            mask=valid[:, None],
        )
    tail = length % PAGE
    if (r < nctx) & (tile == 0) & (q > 0) & (length >= q) & (tail != 0):
        last = tl.load(row + vs + (length - 1) // PAGE).to(tl.int64)
        slot = tl.arange(0, PAGE)
        # Masked probability times a stale NaN is still NaN in paged context attention.
        for h in tl.static_range(HKV):
            tail_off = (h * PAGE + slot[:, None]) * D + dim[None, :]
            tl.store(pool + last * (HKV * PAGE * D) + tail_off, 0.0, mask=slot[:, None] >= tail)


@triton.jit(do_not_specialize=["ts", "vs"])
def _dequant_kernel(
    pool,
    table,
    ts,
    vs,
    requests,
    pages,
    first,
    spans,
    lengths,
    keys,
    values,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    COMPACT: tl.constexpr,
):
    g, base = tl.program_id(0), tl.program_id(1) * GROUP
    row = table + tl.load(requests + g).to(tl.int64) * ts
    n = tl.load(pages + g)
    if COMPACT:
        tl.static_assert(HKV == 1)
        start = tl.load(spans + g).to(tl.int64)
        length = tl.load(lengths + g)
    else:
        start = tl.load(first + g).to(tl.int64) * PAGE * HKV
    i = tl.arange(0, HKV * PAGE * D)
    for k in range(GROUP):
        p = base + k
        if p < n:
            kb = tl.load(row + p).to(tl.int64)
            vb = tl.load(row + vs + p).to(tl.int64)
            off = (start + p * (HKV * PAGE)) * D + i
            mask = (
                p * PAGE + i // D < length if COMPACT else tl.full((HKV * PAGE * D,), True, tl.int1)
            )
            tl.store(
                keys + off,
                tl.load(pool + kb * (HKV * PAGE * D) + i).to(tl.float32).to(tl.bfloat16),
                mask=mask,
            )
            tl.store(
                values + off,
                tl.load(pool + vb * (HKV * PAGE * D) + i).to(tl.float32).to(tl.bfloat16),
                mask=mask,
            )


def append_kv(qkv, pool, tab, seq, cu, ctx_len, ctx_kv, nc, ct, genq, n, maxq, hq, hkv, dim):
    _append_kernel[(n, triton.cdiv(maxq, 16))](
        qkv,
        qkv.stride(0),
        pool,
        tab,
        tab.stride(0),
        tab.stride(1),
        seq,
        cu,
        ctx_len,
        ctx_kv,
        nc,
        ct,
        genq,
        hq,
        hkv,
        dim,
        32,
        16,
        num_warps=4,
    )


def stage_kv(pool, tab, req, npg, fst, k, v, groups, max_pages, hkv, dim, compact):
    starts, lengths = compact if compact is not None else (fst, npg)
    _dequant_kernel[(groups, triton.cdiv(max_pages, 8))](
        pool,
        tab,
        tab.stride(0),
        tab.stride(1),
        req,
        npg,
        fst,
        starts,
        lengths,
        k,
        v,
        hkv,
        dim,
        32,
        8,
        compact is not None,
        num_warps=4,
    )
