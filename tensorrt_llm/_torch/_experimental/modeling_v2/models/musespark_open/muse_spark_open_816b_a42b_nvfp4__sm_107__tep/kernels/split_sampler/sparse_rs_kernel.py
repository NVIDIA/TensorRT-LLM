# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-launch form of ``sparse_rs``'s verify: ``target_support`` + ``uniforms`` + ``chain_verify``.

``_support_kernel`` (one program per verify row) reads the all-gathered candidate packs in place (``[ranks * rows,
k_local, 2]`` int32: FP32 value bits, token id), builds the kept set and its probabilities with the statements of
``sparse_rs.target_support`` (min-p, top-k with ties kept, top-p against the surviving mass) into a ``[rows, m]``
scratch, and the probability of the row's draft token. ``_chain_kernel`` (one program per request) runs the chain
test against the compact draft records, then draws from ``relu(p - q)`` of the first rejected row (or the bonus row)
scanned in token-id order. The uniforms are ``sparse_rs.uniforms``' counter hash.

Outputs: the tokens ``[requests, K + 1]`` int32 and the accepted counts ``[requests]`` int32 as ``chain_verify``;
``counts[1]`` / ``counts[2]`` gain the rows that may miss unsent ties / lie outside the contract (``counts[0]``, the
step count, is the caller's).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_NEG = tl.constexpr(-3.0e38)
_POS = tl.constexpr(3.0e38)


@triton.jit
def _mix32(x):
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


@triton.jit
def _uniform(seed, offset, lane, U_BITS: tl.constexpr):
    h = _mix32((seed & 0xFFFFFFFF) ^ 0x9E3779B9)
    h = _mix32(h ^ ((seed >> 32) & 0xFFFFFFFF))
    h = _mix32(h ^ (offset & 0xFFFFFFFF))
    h = _mix32(h ^ ((offset >> 32) & 0xFFFFFFFF))
    h = _mix32(h ^ ((lane * 0x632BE5AB) & 0xFFFFFFFF))
    top = (h >> (32 - U_BITS)).to(tl.float32)
    return (top + 1.0) * (1.0 / (1 << U_BITS))


@triton.jit
def _row_support(
    packs_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    min_ps_ptr,
    row,
    rows,
    k_cap,
    HAS_TOPP: tl.constexpr,
    HAS_MINP: tl.constexpr,
    RANKS: tl.constexpr,
    KL: tl.constexpr,
    M_PAD: tl.constexpr,
):
    """One verify row's (probs, ids, overflow, outside) over its RANKS * KL candidates (padded to M_PAD)."""
    c = tl.arange(0, M_PAD)
    valid = c < RANKS * KL
    rank = c // KL
    i = c % KL
    base = ((rank * rows + row) * KL + i) * 2
    bits = tl.load(packs_ptr + base, mask=valid, other=0)
    ids = tl.load(packs_ptr + base + 1, mask=valid, other=0)
    v = bits.to(tl.float32, bitcast=True)
    v = tl.where(v != v, _NEG, v)
    v = tl.minimum(tl.maximum(v, _NEG), _POS)
    v = tl.where(valid, v, _NEG)

    k = tl.load(top_ks_ptr + row).to(tl.int64)
    inside = (k >= 1) & (k <= k_cap)
    k = tl.where(inside, k, k_cap)
    k = tl.minimum(tl.maximum(k, 1), RANKS * KL)
    ordered = tl.sort(v, descending=True)
    thr = tl.sum(tl.where(c == k - 1, ordered, 0.0), axis=0)
    keep = valid & (v >= thr)
    overflow = tl.sum((valid & (i == KL - 1) & (v >= thr)).to(tl.int32), axis=0) > 0

    tinv = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
    scaled = v * tinv
    top = tl.max(tl.where(valid, scaled, _NEG), axis=0)
    w_all = tl.exp(scaled - top)
    if HAS_MINP:
        mp = tl.minimum(tl.maximum(tl.load(min_ps_ptr + row).to(tl.float32), 0.0), 1.0)
        keep = keep & (w_all >= mp)
    w = tl.where(keep, w_all, 0.0)
    if HAS_TOPP:
        tp = tl.load(top_ps_ptr + row).to(tl.float32)
        w_desc = tl.sort(w, descending=True)
        run = tl.cumsum(w_desc, axis=0)
        fired = run > tp * tl.sum(w, axis=0)
        any_fired = tl.sum(fired.to(tl.int32), axis=0) > 0
        first = tl.argmax(fired.to(tl.int32), axis=0)
        cut = tl.sum(tl.where(c == first, w_desc, 0.0), axis=0)
        cut = tl.where(any_fired & (tp < 1.0), cut, 0.0)
        w = tl.where(w >= cut, w, 0.0)
    probs = w / tl.sum(w, axis=0)
    return probs, ids, overflow, ~inside


@triton.jit
def _support_kernel(
    packs_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    min_ps_ptr,
    drafts_ptr,
    probs_ptr,
    ids_ptr,
    p_d_ptr,
    counts_ptr,
    rows,
    k_cap,
    HAS_TOPP: tl.constexpr,
    HAS_MINP: tl.constexpr,
    RANKS: tl.constexpr,
    KL: tl.constexpr,
    M_PAD: tl.constexpr,
    K: tl.constexpr,
    INC_STEP: tl.constexpr = False,
):
    row = tl.program_id(0)
    if INC_STEP and row == 0:
        tl.atomic_add(counts_ptr, 1)
    c = tl.arange(0, M_PAD)
    probs, ids, over, out = _row_support(
        packs_ptr,
        temps_ptr,
        top_ks_ptr,
        top_ps_ptr,
        min_ps_ptr,
        row,
        rows,
        k_cap,
        HAS_TOPP,
        HAS_MINP,
        RANKS,
        KL,
        M_PAD,
    )
    tl.store(probs_ptr + row * M_PAD + c, probs)
    tl.store(ids_ptr + row * M_PAD + c, ids)
    req = row // (K + 1)
    j = row % (K + 1)
    d = tl.load(drafts_ptr + req * K + tl.minimum(j, K - 1)).to(tl.int32)
    p_d = tl.sum(tl.where(ids == d, probs, 0.0), axis=0)
    tl.store(p_d_ptr + row, tl.where(j < K, p_d, 0.0))
    if over:
        tl.atomic_add(counts_ptr + 1, 1)
    if out:
        tl.atomic_add(counts_ptr + 2, 1)


@triton.jit
def _chain_kernel(
    probs_ptr,
    ids_ptr,
    p_d_ptr,
    drafts_ptr,
    rec_ids_ptr,
    rec_vals_ptr,
    slots_ptr,
    seeds_ptr,
    offsets_ptr,
    tokens_ptr,
    num_ptr,
    rec_stride_slot,
    rec_stride_row,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    K: tl.constexpr,
    LANES: tl.constexpr,
    U_BITS: tl.constexpr,
):
    req = tl.program_id(0)
    c = tl.arange(0, M_PAD)
    lane = tl.arange(0, LANES)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    seed = tl.load(seeds_ptr + req).to(tl.int64)
    offset = tl.load(offsets_ptr + req).to(tl.int64)
    rec_base = slot * rec_stride_slot

    first = K
    done = 0
    for j in tl.static_range(K):
        d = tl.load(drafts_ptr + req * K + j).to(tl.int32)
        p_d = tl.load(p_d_ptr + req * (K + 1) + j)
        rid = tl.load(rec_ids_ptr + rec_base + j * rec_stride_row + lane).to(tl.int32)
        rval = tl.load(rec_vals_ptr + rec_base + j * rec_stride_row + lane)
        q_d = tl.max(tl.where(rid == d, rval, 0.0), axis=0)
        u = _uniform(seed, offset, j, U_BITS)
        reject = (u * q_d < p_d) == 0
        take = (done == 0) & reject
        first = tl.where(take, j, first)
        done = tl.where(take, 1, done)

    # The row of the first rejection (or the bonus row): relu(p - q) scanned in token-id order.
    row = req * (K + 1) + first
    probs = tl.load(probs_ptr + row * M_PAD + c)
    ids = tl.load(ids_ptr + row * M_PAD + c)
    q = tl.zeros([M_PAD], dtype=tl.float32)
    has_q = first < K
    qrow = tl.minimum(first, K - 1)
    for li in tl.static_range(LANES):
        rid_l = tl.load(rec_ids_ptr + rec_base + qrow * rec_stride_row + li).to(tl.int32)
        rval_l = tl.load(rec_vals_ptr + rec_base + qrow * rec_stride_row + li)
        q = tl.where(ids == rid_l, tl.maximum(q, rval_l), q)
    q = tl.where(has_q, q, 0.0)
    valid = c < M
    diff = probs - q
    residual = tl.where(valid & (diff > 0.0), diff, 0.0)
    # Sort by (id, residual bits): ids are distinct, the residual is +0 or positive so its bits order like its value.
    key = (ids.to(tl.int64) << 32) | (residual.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF)
    key = tl.where(valid, key, 0x7FFFFFFFFFFFFFFF)
    key = tl.sort(key)
    res_o = (key & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    res_o = tl.where(c < M, res_o, 0.0)
    id_o = (key >> 32).to(tl.int32)
    u_r = _uniform(seed, offset, K, U_BITS)
    target = u_r * tl.sum(res_o, axis=0)
    positive = res_o > 0
    crossed = (tl.cumsum(res_o, axis=0) > target) & positive
    any_crossed = tl.sum(crossed.to(tl.int32), axis=0) > 0
    first_cross = tl.argmax(crossed.to(tl.int32), axis=0)
    last_valid = tl.max(tl.where(positive, c, -1), axis=0)
    pick = tl.where(any_crossed, first_cross, tl.maximum(last_valid, 0))
    sampled = tl.sum(tl.where(c == pick, id_o, 0), axis=0)

    for j in tl.static_range(K + 1):
        if j < K:
            d = tl.load(drafts_ptr + req * K + j).to(tl.int32)
        else:
            d = -1
        tok = tl.where(j < first, d, tl.where(j == first, sampled, -1))
        tl.store(tokens_ptr + req * (K + 1) + j, tok)
    tl.store(num_ptr + req, (first + 1).to(tl.int32))


def fused_verify(
    packs: torch.Tensor,
    ranks: int,
    rows: int,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    min_ps: Optional[torch.Tensor],
    k_cap: int,
    draft_tokens: torch.Tensor,
    rec_ids: torch.Tensor,
    rec_vals: torch.Tensor,
    slots: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    u_bits: int,
    *,
    inc_step_count: bool = False,
    num_warps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(tokens int32 ``[requests, K + 1]``, accepted counts int32 ``[requests]``) of ``sparse_rs.chain_verify`` on
    ``sparse_rs.target_support`` of the packs, in two launches.

    ``packs``: the all-gathered ``[ranks * rows, k_local, 2]`` int32; ``rec_ids`` / ``rec_vals``: the whole compact
    record tables ``[slots, max_draft_len, lanes]`` (each request reads its slot); ``counts``: int64 ``[3]``
    (``counts[1]`` / ``counts[2]`` gain the overflow / out-of-contract rows).
    """
    n, kk = draft_tokens.shape
    kl = packs.shape[1]
    lanes = rec_ids.shape[-1]
    assert packs.is_contiguous() and rec_ids.stride(-1) == 1 and rec_vals.stride(-1) == 1
    assert rec_ids.stride() == rec_vals.stride()
    assert lanes & (lanes - 1) == 0 and rows == n * (kk + 1)
    dev = packs.device
    m = ranks * kl
    m_pad = triton.next_power_of_2(m)
    drafts = draft_tokens.contiguous()
    probs = torch.empty((rows, m_pad), dtype=torch.float32, device=dev)
    ids = torch.empty((rows, m_pad), dtype=torch.int32, device=dev)
    p_d = torch.empty((rows,), dtype=torch.float32, device=dev)
    _support_kernel[(rows,)](
        packs,
        temperatures,
        top_ks,
        top_ps if top_ps is not None else temperatures,
        min_ps if min_ps is not None else temperatures,
        drafts,
        probs,
        ids,
        p_d,
        counts,
        rows,
        k_cap,
        HAS_TOPP=top_ps is not None,
        HAS_MINP=min_ps is not None,
        RANKS=ranks,
        KL=kl,
        M_PAD=m_pad,
        K=kk,
        INC_STEP=inc_step_count,
        num_warps=num_warps,
    )
    tokens = torch.empty((n, kk + 1), dtype=torch.int32, device=dev)
    num = torch.empty((n,), dtype=torch.int32, device=dev)
    _chain_kernel[(n,)](
        probs,
        ids,
        p_d,
        drafts,
        rec_ids,
        rec_vals,
        slots.contiguous(),
        seeds.contiguous(),
        offsets.contiguous(),
        tokens,
        num,
        rec_ids.stride(0),
        rec_ids.stride(1),
        M=m,
        M_PAD=m_pad,
        K=kk,
        LANES=lanes,
        U_BITS=u_bits,
        num_warps=num_warps,
    )
    return tokens, num
