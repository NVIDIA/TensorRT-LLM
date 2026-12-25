# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append BF16 K/V to an E4M3 cache and gather pages into BF16 context scratch."""

import torch
import triton
import triton.language as tl

from ..ops.residual.ergo_gated_residual import _start_row


@triton.jit(do_not_specialize=["nctx", "ctx_tokens"])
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
    descriptors,
    nctx,
    ctx_tokens,
    GEN_Q: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    _start_row(USE_PDL)
    r, tile = tl.program_id(0), tl.program_id(1)
    if cu is None and descriptors is None:
        start = r * GEN_Q
        q = GEN_Q
        length = tl.load(seq + r)
    elif r < nctx:
        if descriptors is not None:
            desc = descriptors + r.to(tl.int64) * 3
            start = tl.load(desc)
            q = tl.load(desc + 1)
            length = tl.load(desc + 2)
        else:
            start = tl.load(cu + r)
            q = tl.load(qctx + r)
            length = tl.load(kvctx + r)
    else:
        start = ctx_tokens + (r - nctx) * GEN_Q
        q = GEN_Q
        length = tl.load(seq + r)
    j = tile * TILE + tl.arange(0, TILE)
    pos = length - q + j
    # Padding has no writable page.
    valid = (j < q) & (length >= q)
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
            tl.clamp(key, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
                tl.float8e4nv, fp_downcast_rounding="rtne"
            ),
            mask=valid[:, None],
        )
        tl.store(
            pool + (vb * (HKV * PAGE * D))[:, None] + off,
            tl.clamp(val, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
                tl.float8e4nv, fp_downcast_rounding="rtne"
            ),
            mask=valid[:, None],
        )
    if cu is None and descriptors is None:
        return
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
        start = tl.load(spans + g).to(tl.int64)
        length = tl.load(lengths + g)
    else:
        start = tl.load(first + g).to(tl.int64) * PAGE * HKV
    i = tl.arange(0, HKV * PAGE * D)
    token = (i // D) % PAGE
    for k in range(GROUP):
        p = base + k
        if p < n:
            kb = tl.load(row + p).to(tl.int64)
            vb = tl.load(row + vs + p).to(tl.int64)
            if COMPACT:
                # Token-major rows: all KV heads of a token are adjacent, histories back to back.
                off = ((start + p * PAGE + token) * HKV + i // (PAGE * D)) * D + i % D
                mask = p * PAGE + token < length
            else:
                off = (start + p * (HKV * PAGE)) * D + i
                mask = tl.full((HKV * PAGE * D,), True, tl.int1)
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


def append_kv(
    qkv: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    gen_q: int,
    nctx: int = 0,
    context_rows: int = 0,
    tiles: int = 1,
    cu_q: torch.Tensor | None = None,
    ctx_q: torch.Tensor | None = None,
    ctx_kv: torch.Tensor | None = None,
    descriptors: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> None:
    """Append BF16 projections to independent E4M3 K and V pages.

    Context metadata is either three int32 vectors or a packed [nctx, 3] tensor
    of start, count and KV length. Generation reads live lengths.
    """
    kv_heads, page_size, dim = pool.shape[1:]
    tile = 16 if nctx else triton.next_power_of_2(gen_q)
    if not nctx:
        cu_q = ctx_q = ctx_kv = descriptors = None
    _append_kernel[(lengths.numel(), tiles)](
        qkv,
        qkv.stride(0),
        pool,
        table,
        table.stride(0),
        table.stride(1),
        lengths,
        cu_q,
        ctx_q,
        ctx_kv,
        descriptors,
        nctx,
        context_rows,
        gen_q,
        qkv.size(1) // dim - 2 * kv_heads,
        kv_heads,
        dim,
        page_size,
        tile,
        USE_PDL=enable_pdl,
        launch_pdl=enable_pdl,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["ts", "vs", "hs"])
def _stage_heads_kernel(pool, table, ts, vs, requests, pages, first, keys, values, hs):
    """Copy whole E4M3 pages into contiguous runs for each peer head."""
    page, head, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if page < tl.load(pages + group):
        row = table + tl.load(requests + group).to(tl.int64) * ts
        kb = tl.load(row + page).to(tl.int64)
        vb = tl.load(row + vs + page).to(tl.int64)
        lane = tl.arange(0, 4096)
        src = head * 4096 + lane
        dst = head.to(tl.int64) * hs + (tl.load(first + group).to(tl.int64) + page) * 4096 + lane
        tl.store(keys + dst, tl.load(pool + kb * (8 * 4096) + src))
        tl.store(values + dst, tl.load(pool + vb * (8 * 4096) + src))


def stage_kv(
    pool: torch.Tensor,
    tab: torch.Tensor,
    req: torch.Tensor,
    npg: torch.Tensor,
    fst: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    groups: int,
    max_pages: int,
    hkv: int,
    dim: int,
    compact: tuple[torch.Tensor, torch.Tensor] | None,
) -> None:
    if k.dtype == torch.float8_e4m3fn:
        # One program per page and sent head; a pool view may start at a later head.
        _stage_heads_kernel[(max_pages, k.size(1), groups)](
            pool.view(torch.uint8),
            tab,
            tab.stride(0),
            tab.stride(1),
            req,
            npg,
            fst,
            k.view(torch.uint8),
            v.view(torch.uint8),
            k.stride(1),
            num_warps=4,
        )
        return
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
