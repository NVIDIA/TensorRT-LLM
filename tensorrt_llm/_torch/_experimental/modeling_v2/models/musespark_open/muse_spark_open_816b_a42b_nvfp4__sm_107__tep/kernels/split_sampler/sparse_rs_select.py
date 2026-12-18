# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-launch form of ``sparse_rs.local_candidates`` + ``sparse_rs.pack``.

The rank's ``K`` largest logits of each row of its ``[rows, shard]`` BF16 LM-head shard, soft-capped and packed for
the all-gather (``[rows, K, 2]`` int32: FP32 value bits, global token id):

* ``_segment_kernel`` (one program per ``SEG``-wide segment of a row) loads its segment once, finds the segment's
  ``K`` largest by a two-level radix select on the 16-bit order key of the BF16 words (elements equal to the K-th key
  taken lowest index first) and writes them as sort words ``(0xFFFF - key) << 15 | index`` (padding ``0x7FFFFFFF``);
* ``_merge_kernel`` (one program per row) sorts the row's segment winners; the first ``K`` are the row's ``K``
  largest (the order is total, so the row's winners are among its segments' winners); it re-sorts them by value
  (``-0`` with ``+0``) then index, applies the soft cap and writes the pack.

The words are meant to be the ones of ``pack(*local_candidates(...))`` on CUDA for ``K > 32``: the selected set is
``torch.topk``'s (the radix key ``torch.topk`` selects on: NaN above every number, ``-0`` below ``+0``; threshold
ties lowest index first), the order is ``torch.topk(sorted=True)``'s stable one (value descending, equal values by
index ascending), the values are ``soft_capped_logits``' statements on the same BF16 inputs (three separately
rounded FP32 products and libdevice ``tanh``, subnormals passed through). For ``K <= 32`` ``torch.topk`` orders tied
values with an unstable sort, so only the set and the values agree there.

Contract: ``K <= shard < 2 ** 15`` (the sort word packs the index into 15 bits), ``K <= SEG``, CUDA BF16 rows with
unit column stride; the caller keeps the torch statements otherwise.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

#: Shard widths below this fit the sort word (15 index bits).
MAX_SHARD = 1 << 15
_FLT_MIN = tl.constexpr(1.1754943508222875e-38)
_PAD = tl.constexpr(0x7FFFFFFF)
SEG = 4096


@triton.jit
def _order_key(bits):
    """The 16-bit radix key of BF16 words (int32 holding 0..0xFFFF): larger key, larger value; NaN largest."""
    neg = (bits & 0x8000) != 0
    key = tl.where(neg, (~bits) & 0xFFFF, bits | 0x8000)
    is_nan = (bits & 0x7FFF) > 0x7F80
    return tl.where(is_nan, 0xFFFF, key)


@triton.jit
def _segment_kernel(
    logits_ptr,
    cand_ptr,
    row_stride,
    N_COLS: tl.constexpr,
    N_SEG: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    SEG_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    seg = tl.program_id(1)
    offs = seg * SEG_W + tl.arange(0, SEG_W)
    m = offs < N_COLS
    bits = tl.load(logits_ptr + row * row_stride + offs, mask=m, other=0).to(tl.int32) & 0xFFFF
    key = _order_key(bits)
    want = tl.minimum(tl.sum(m.to(tl.int32), axis=0), K)

    bins = tl.arange(0, 512)
    real = bins < 256
    # Level 1: the key's high byte (bin 256 collects the masked tail).
    h1 = tl.where(real, tl.histogram(tl.where(m, key >> 8, 256), 512), 0)
    s1 = tl.sum(h1, axis=0) - tl.cumsum(h1, axis=0) + h1  # keys whose high byte >= bin
    hb = tl.max(tl.where(real & (s1 >= want), bins, -1), axis=0)
    above = tl.sum(tl.where(real & (bins > hb), h1, 0), axis=0)
    # Level 2: the low byte among the keys whose high byte is hb.
    h2 = tl.where(real, tl.histogram(tl.where(m & ((key >> 8) == hb), key & 0xFF, 256), 512), 0)
    s2 = tl.sum(h2, axis=0) - tl.cumsum(h2, axis=0) + h2
    lb = tl.max(tl.where(real & (s2 >= want - above), bins, -1), axis=0)
    greater = above + tl.sum(tl.where(real & (bins > lb), h2, 0), axis=0)
    thr = hb * 256 + lb

    eq = (m & (key == thr)).to(tl.int32)
    sel = (m & (key > thr)) | ((eq != 0) & (tl.cumsum(eq, axis=0) - eq < want - greater))
    sel_i = sel.to(tl.int32)
    pos = tl.cumsum(sel_i, axis=0) - sel_i
    base = cand_ptr + (row * N_SEG + seg) * K_PAD
    tl.store(base + pos, ((0xFFFF - key) << 15) | offs, mask=sel)
    j = tl.arange(0, K_PAD)
    tl.store(base + j, tl.full([K_PAD], _PAD, tl.int32), mask=j >= want)


@triton.jit
def _merge_kernel(
    logits_ptr,
    cand_ptr,
    out_ptr,
    row_stride,
    id_base,
    multiplier,
    inv_soft_cap,
    soft_cap,
    N_SEG: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    LIBDEVICE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, M_PAD)
    words = tl.load(cand_ptr + row * (N_SEG * K_PAD) + c, mask=c < N_SEG * K_PAD, other=_PAD)
    words = tl.sort(words)
    keep = c < K
    idx = words & 0x7FFF
    src = logits_ptr + row * row_stride
    bits = tl.load(src + idx, mask=keep, other=0).to(tl.int32) & 0xFFFF
    vkey = tl.where(bits == 0x8000, 0x8000, _order_key(bits))
    words = tl.sort(tl.where(keep, ((0xFFFF - vkey) << 15) | idx, _PAD))
    idx = words & 0x7FFF
    bits = tl.load(src + idx, mask=keep, other=0).to(tl.int32) & 0xFFFF
    x = (bits << 16).to(tl.float32, bitcast=True)
    t = (x * multiplier) * inv_soft_cap
    if LIBDEVICE:
        t = tl.where(tl.abs(t) < _FLT_MIN, t, libdevice.tanh(t))
    else:
        # The CPU interpreter has no libdevice: tanh from exp (tests compare within 1e-5 there).
        e = tl.exp(-2.0 * tl.abs(t))
        th = (1.0 - e) / (1.0 + e)
        t = tl.where(tl.abs(t) < _FLT_MIN, t, tl.where(t < 0, -th, th))
    v = soft_cap * t
    dst = out_ptr + (row * K + c) * 2
    tl.store(dst, v.to(tl.int32, bitcast=True), mask=keep)
    tl.store(dst + 1, idx + id_base, mask=keep)


def _cap_constants(multiplier: float, soft_cap: float):
    """The FP32 scalars of ``logit_soft_cap.soft_cap_constants`` (``x * m``, ``x * (1 / cap)``, ``cap * t``)."""
    m = torch.tensor(multiplier, dtype=torch.float32)
    cap = torch.tensor(soft_cap, dtype=torch.float32)
    inv = torch.tensor(1.0, dtype=torch.float32) / cap
    return m.item(), inv.item(), cap.item()


def supported(local: torch.Tensor, k_local: int) -> bool:
    """Whether ``fused_local_pack`` takes this shard.

    It needs a CUDA BF16 2-D shard with unit column stride and ``k_local <= shard < 2**15``.
    """
    return (
        local.is_cuda
        and local.dtype == torch.bfloat16
        and local.dim() == 2
        and local.stride(-1) == 1
        and 1 <= k_local <= min(local.shape[-1], SEG)
        and local.shape[-1] < MAX_SHARD
    )


@triton.jit
def _segment_kernel_fast(
    logits_ptr,
    cand_ptr,
    row_stride,
    N_COLS: tl.constexpr,
    N_SEG: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    SEG_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    seg = tl.program_id(1)
    offs = seg * SEG_W + tl.arange(0, SEG_W)
    m = offs < N_COLS
    bits = tl.load(logits_ptr + row * row_stride + offs, mask=m, other=0).to(tl.int32) & 0xFFFF
    key = _order_key(bits)
    n_valid = tl.sum(m.to(tl.int32), axis=0)
    want = tl.minimum(n_valid, K)
    n_masked = SEG_W - n_valid

    bins = tl.arange(0, 256)
    h1 = tl.histogram(tl.where(m, key >> 8, 0), 256)
    h1 = tl.where(bins == 0, h1 - n_masked, h1)
    s1 = tl.sum(h1, axis=0) - tl.cumsum(h1, axis=0) + h1
    hb = tl.max(tl.where(s1 >= want, bins, -1), axis=0)
    above = tl.sum(tl.where(bins > hb, h1, 0), axis=0)

    in_hb = m & ((key >> 8) == hb)
    n_not_hb = SEG_W - tl.sum(in_hb.to(tl.int32), axis=0)
    h2 = tl.histogram(tl.where(in_hb, key & 0xFF, 0), 256)
    h2 = tl.where(bins == 0, h2 - n_not_hb, h2)
    s2 = tl.sum(h2, axis=0) - tl.cumsum(h2, axis=0) + h2
    lb = tl.max(tl.where(s2 >= want - above, bins, -1), axis=0)
    greater = above + tl.sum(tl.where(bins > lb, h2, 0), axis=0)
    thr = hb * 256 + lb

    eq = (m & (key == thr)).to(tl.int32)
    sel = (m & (key > thr)) | ((eq != 0) & (tl.cumsum(eq, axis=0) - eq < want - greater))
    sel_i = sel.to(tl.int32)
    pos = tl.cumsum(sel_i, axis=0) - sel_i
    base = cand_ptr + (row * N_SEG + seg) * K_PAD
    tl.store(base + pos, ((0xFFFF - key) << 15) | offs, mask=sel)
    j = tl.arange(0, K_PAD)
    tl.store(base + j, tl.full([K_PAD], _PAD, tl.int32), mask=j >= want)


@triton.jit
def _merge_kernel_fast(
    logits_ptr,
    cand_ptr,
    out_ptr,
    row_stride,
    id_base,
    multiplier,
    inv_soft_cap,
    soft_cap,
    N_SEG: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    LIBDEVICE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, M_PAD)
    words = tl.load(cand_ptr + row * (N_SEG * K_PAD) + c, mask=c < N_SEG * K_PAD, other=_PAD)
    words = tl.sort(words)
    keep = c < K
    key = 0xFFFF - (words >> 15)
    # Re-sort only when -0.0 (key 0x7FFF) appears among the top-K candidates so -0.0 ties with +0.0.
    has_neg_zero = tl.sum((keep & (key == 0x7FFF)).to(tl.int32), axis=0) > 0
    if has_neg_zero:
        idx0 = words & 0x7FFF
        vkey = tl.where(key == 0x7FFF, 0x8000, key)
        words = tl.sort(tl.where(keep, ((0xFFFF - vkey) << 15) | idx0, _PAD))
    idx = words & 0x7FFF
    src = logits_ptr + row * row_stride
    bits = tl.load(src + idx, mask=keep, other=0).to(tl.int32) & 0xFFFF
    x = (bits << 16).to(tl.float32, bitcast=True)
    t = (x * multiplier) * inv_soft_cap
    if LIBDEVICE:
        t = tl.where(tl.abs(t) < _FLT_MIN, t, libdevice.tanh(t))
    else:
        e = tl.exp(-2.0 * tl.abs(t))
        th = (1.0 - e) / (1.0 + e)
        t = tl.where(tl.abs(t) < _FLT_MIN, t, tl.where(t < 0, -th, th))
    v = soft_cap * t
    dst = out_ptr + (row * K + c) * 2
    tl.store(dst, v.to(tl.int32, bitcast=True), mask=keep)
    tl.store(dst + 1, idx + id_base, mask=keep)


def fused_local_pack(
    local: torch.Tensor,
    k_local: int,
    rank: int,
    multiplier: float,
    soft_cap: float,
    *,
    fast: bool = False,
) -> torch.Tensor:
    """``sparse_rs.pack(*sparse_rs.local_candidates(local, k_local, rank, multiplier, soft_cap))`` in two launches.

    Returns the ``[rows, k_local, 2]`` int32 pack (FP32 value bits, global token id), value descending.
    """
    rows, shard = local.shape
    out = torch.empty((rows, k_local, 2), dtype=torch.int32, device=local.device)
    if rows == 0:
        return out
    n_seg = triton.cdiv(shard, SEG)
    k_pad = triton.next_power_of_2(k_local)
    cand = torch.empty((rows, n_seg, k_pad), dtype=torch.int32, device=local.device)
    words = local.view(torch.int16)
    m, inv, cap = _cap_constants(float(multiplier), float(soft_cap))
    if fast:
        seg_warps = 8 if rows <= 64 else 4
        _segment_kernel_fast[(rows, n_seg)](
            words,
            cand,
            local.stride(0),
            N_COLS=shard,
            N_SEG=n_seg,
            K=k_local,
            K_PAD=k_pad,
            SEG_W=SEG,
            num_warps=seg_warps,
        )
        _merge_kernel_fast[(rows,)](
            words,
            cand,
            out,
            local.stride(0),
            int(rank) * int(shard),
            m,
            inv,
            cap,
            N_SEG=n_seg,
            K=k_local,
            K_PAD=k_pad,
            M_PAD=triton.next_power_of_2(n_seg * k_pad),
            LIBDEVICE=os.environ.get("TRITON_INTERPRET") != "1",
            num_warps=8,
        )
        return out
    _segment_kernel[(rows, n_seg)](
        words,
        cand,
        local.stride(0),
        N_COLS=shard,
        N_SEG=n_seg,
        K=k_local,
        K_PAD=k_pad,
        SEG_W=SEG,
        num_warps=4,
    )
    _merge_kernel[(rows,)](
        words,
        cand,
        out,
        local.stride(0),
        int(rank) * int(shard),
        m,
        inv,
        cap,
        N_SEG=n_seg,
        K=k_local,
        K_PAD=k_pad,
        M_PAD=triton.next_power_of_2(n_seg * k_pad),
        LIBDEVICE=os.environ.get("TRITON_INTERPRET") != "1",
        num_warps=4,
    )
    return out
