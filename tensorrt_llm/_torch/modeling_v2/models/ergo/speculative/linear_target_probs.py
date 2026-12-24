# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compute nine full-vocabulary target distributions for linear block verification.

Sixteen cooperating CTAs process each row. The filter narrows the top-p boundary
from exponent groups to one bin and resolves that bin with integer masses.
The final FP32 reduction follows the native sampler's float4 traversal.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD

from .linear_block_verify import VERIFICATION_FP_OPTIONS

__all__ = ["target_probs"]


@triton.jit
def _fence_acq_rel():
    tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; // dummy $0",
        "=r,~{memory}",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _row_barrier(ctr_ptr, target):
    """Publish each CTA's stores before the other CTAs consume its partials."""
    _fence_acq_rel()
    tl.debug_barrier()
    tl.atomic_add(ctr_ptr, 1, sem="release", scope="gpu")
    seen = tl.load(ctr_ptr, volatile=True)
    while seen < target:
        seen = tl.load(ctr_ptr, volatile=True)
    _fence_acq_rel()
    tl.debug_barrier()


@triton.jit
def _weight_group(s, row_max, phi, valid, NG: tl.constexpr):
    """Each of the first 15 groups spans four binary exponents. The last holds the tail."""
    w = libdevice.fast_expf(s - row_max)
    live = valid & (w > 0) & (w >= phi)
    bits = w.to(tl.int32, bitcast=True)
    octave = tl.maximum(127 - (bits >> 23), 0)
    group = tl.minimum(octave >> 2, NG - 1)
    return w, live, group


@triton.jit
def _pick(vec, ids, i):
    """Select one element of a register vector."""
    return tl.sum(tl.where(ids == i, vec, tl.zeros_like(vec)), 0)


@triton.jit
def _fixed_of(w, e_lo):
    """Express each group member in units of the smallest exponent in that group."""
    bits = w.to(tl.int32, bitcast=True)
    mant = ((bits & 0x7FFFFF) | 0x800000).to(tl.int64)
    return mant << (((bits >> 23) - e_lo) & 3).to(tl.int64)


@triton.jit
def _unit_of(e_lo):
    """Compute the exact power of two for one integer unit."""
    return ((e_lo - 150 + 1023).to(tl.int64) << 52).to(tl.float64, bitcast=True)


@triton.jit
def _solve_radix(
    cand_row,
    n,
    lo_key,
    width,
    by_count,
    base_m,
    tgt_m,
    tgt_c,
    floor_key,
    LT: tl.constexpr,
):
    """Refine a range of float keys by four bits per pass, using either count or mass."""
    dd = tl.arange(0, 16)
    ge = dd[None, :] >= dd[:, None]
    gt = dd[None, :] > dd[:, None]
    cur_lo = lo_key.to(tl.int64)
    floor64 = floor_key.to(tl.int64)
    w = width.to(tl.int32)
    n_cur = n.to(tl.int32)
    done = tl.full([], 0, tl.int32)
    theta = cur_lo
    k_mass = base_m * 0.0
    base_c = tl.full([], 0, tl.int32)
    while (w > 0) & (done == 0):
        sh = tl.maximum(w - 4, 0)
        nb = w - sh
        dmask = (tl.full([], 1, tl.int64) << nb.to(tl.int64)) - 1
        span_hi = cur_lo + (tl.full([], 1, tl.int64) << w.to(tl.int64))
        cnt = tl.zeros([16], tl.int32)
        mass = tl.zeros([16], tl.float32)
        k_min = span_hi
        k_max = cur_lo - 1
        for t0 in range(0, n_cur, LT):
            idx = t0 + tl.arange(0, LT)
            m = idx < n_cur
            v = tl.load(cand_row + idx, mask=m, other=0.0, volatile=True)
            key = v.to(tl.int32, bitcast=True).to(tl.int64)
            inr = m & (key >= cur_lo) & (key < span_hi) & (key >= floor64)
            d = ((key - cur_lo) >> sh.to(tl.int64)) & dmask
            onehot = inr[:, None] & (d[:, None] == dd[None, :].to(tl.int64))
            cnt += tl.sum(onehot.to(tl.int32), 0)
            mass += tl.sum(tl.where(onehot, v[:, None], 0.0), 0)
            k_min = tl.minimum(k_min, tl.min(tl.where(inr, key, span_hi), 0))
            k_max = tl.maximum(k_max, tl.max(tl.where(inr, key, cur_lo - 1), 0))
        suf_m = tl.sum(tl.where(ge, mass[None, :], 0.0), 1)
        suf_c = tl.sum(tl.where(ge, cnt[None, :], 0), 1)
        abv_m = tl.sum(tl.where(gt, mass[None, :], 0.0), 1)
        abv_c = tl.sum(tl.where(gt, cnt[None, :], 0), 1)
        fire = tl.where(by_count != 0, (base_c + suf_c) >= tgt_c, (base_m + suf_m) > tgt_m)
        dstar = tl.max(tl.where(fire, dd, -1), 0)
        if dstar < 0:
            theta = cur_lo
            k_mass = base_m + _pick(suf_m, dd, 0)
            done = tl.full([], 1, tl.int32)
        else:
            base_m = base_m + _pick(abv_m, dd, dstar)
            base_c = base_c + _pick(abv_c, dd, dstar)
            cur_lo = cur_lo + (dstar.to(tl.int64) << sh.to(tl.int64))
            new_n = _pick(cnt, dd, dstar)
            w = sh
            # Skip common prefix bits when every candidate selected the same digit.
            if new_n == tl.sum(cnt, 0):
                diff = (k_min - cur_lo) ^ (k_max - cur_lo)
                nbits = w * 0
                while (diff >> nbits.to(tl.int64)) > 0:
                    nbits += 1
                if nbits < w:
                    nb64 = nbits.to(tl.int64)
                    cur_lo = cur_lo + (((k_min - cur_lo) >> nb64) << nb64)
                    w = nbits
            if w == 0:
                theta = cur_lo
                k_mass = base_m + _pick(mass, dd, dstar)
                done = tl.full([], 1, tl.int32)
            if (by_count == 0) & (done == 0) & (new_n < n_cur):
                new_hi = cur_lo + (tl.full([], 1, tl.int64) << w.to(tl.int64))
                out = n_cur * 0
                for t0 in range(0, n_cur, LT):
                    idx = t0 + tl.arange(0, LT)
                    m = idx < n_cur
                    v = tl.load(cand_row + idx, mask=m, other=0.0, volatile=True)
                    key = v.to(tl.int32, bitcast=True).to(tl.int64)
                    keep = m & (key >= cur_lo) & (key < new_hi) & (key >= floor64)
                    pos = out + tl.cumsum(keep.to(tl.int32), 0) - 1
                    # The scan orders all reads of the current tile. Earlier
                    # or current destinations cannot overwrite a future tile.
                    tl.store(cand_row + pos, v, mask=keep)
                    out += tl.sum(keep.to(tl.int32), 0)
                tl.debug_barrier()
                n_cur = out
    return theta, k_mass


@triton.jit
def _solve_fixed(cand_row, n, lo_key, width, e_lo, base64, tgt64, LT: tl.constexpr):
    """Refine the top-p boundary with integer sums independent of the candidate append order."""
    dd = tl.arange(0, 16)
    ge = dd[None, :] >= dd[:, None]
    gt = dd[None, :] > dd[:, None]
    unit = _unit_of(e_lo)
    cur_lo = lo_key.to(tl.int64)
    w = width.to(tl.int32)
    n_cur = n.to(tl.int32)
    done = tl.full([], 0, tl.int32)
    theta = cur_lo
    above = tl.full([], 0, tl.int64)

    while (w > 0) & (done == 0):
        sh = tl.maximum(w - 4, 0)
        nb = w - sh
        dmask = (tl.full([], 1, tl.int64) << nb.to(tl.int64)) - 1
        span_hi = cur_lo + (tl.full([], 1, tl.int64) << w.to(tl.int64))
        cnt = tl.zeros([16], tl.int32)
        fix = tl.zeros([16], tl.int64)
        k_min = span_hi
        k_max = cur_lo - 1
        for t0 in range(0, n_cur, LT):
            idx = t0 + tl.arange(0, LT)
            m = idx < n_cur
            v = tl.load(cand_row + idx, mask=m, other=0.0, volatile=True)
            key = v.to(tl.int32, bitcast=True).to(tl.int64)
            inr = m & (key >= cur_lo) & (key < span_hi)
            d = ((key - cur_lo) >> sh.to(tl.int64)) & dmask
            onehot = inr[:, None] & (d[:, None] == dd[None, :].to(tl.int64))
            cnt += tl.sum(onehot.to(tl.int32), 0)
            fix += tl.sum(tl.where(onehot, _fixed_of(v, e_lo)[:, None], 0), 0)
            k_min = tl.minimum(k_min, tl.min(tl.where(inr, key, span_hi), 0))
            k_max = tl.maximum(k_max, tl.max(tl.where(inr, key, cur_lo - 1), 0))
        suf = tl.sum(tl.where(ge, fix[None, :], 0), 1)
        abv = tl.sum(tl.where(gt, fix[None, :], 0), 1)
        fire = (base64 + (above + suf).to(tl.float64) * unit) > tgt64
        dstar = tl.max(tl.where(fire, dd, -1), 0)
        if dstar < 0:
            theta = cur_lo

            done = tl.full([], 1, tl.int32)
        else:
            above = above + _pick(abv, dd, dstar)
            cur_lo = cur_lo + (dstar.to(tl.int64) << sh.to(tl.int64))
            w = sh
            if _pick(cnt, dd, dstar) == tl.sum(cnt, 0):
                diff = (k_min - cur_lo) ^ (k_max - cur_lo)
                nbits = w * 0
                while (diff >> nbits.to(tl.int64)) > 0:
                    nbits += 1
                if nbits < w:
                    nb64 = nbits.to(tl.int64)
                    cur_lo = cur_lo + (((k_min - cur_lo) >> nb64) << nb64)
                    w = nbits
            if w == 0:
                theta = cur_lo
                done = tl.full([], 1, tl.int32)
    return theta


@triton.jit
def _hist_chunk(
    src_row,
    t_inv,
    row_max,
    phi,
    lower,
    cnt_ptr,
    mass_ptr,
    row,
    chunk,
    n_cols,
    n_chunks,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    NG: tl.constexpr,
):
    """Store counts and cumulative masses for each exponent group of a chunk."""
    gid = tl.arange(0, NG)
    cnt = tl.zeros([NG], tl.int32)
    cum = tl.zeros([NG], tl.float32)
    for it in tl.static_range(CHUNK // SUB):
        cols = chunk * CHUNK + it * SUB + tl.arange(0, SUB)
        m = cols < n_cols
        s = tl.load(src_row + cols) * t_inv
        w, live, group = _weight_group(s, row_max, phi, m, NG)
        cnt += tl.histogram(group, NG, mask=live)
        wl = tl.where(live, w, 0.0)
        cum += tl.sum(tl.where(w[:, None] >= lower[None, :], wl[:, None], 0.0), 0)
    part = (row * n_chunks + chunk) * NG + gid
    tl.store(cnt_ptr + part, cnt)
    tl.store(mass_ptr + part, cum)


@triton.jit
def _hist_final(
    cnt_ptr,
    mass_ptr,
    top_k,
    top_p,
    row,
    n_cols,
    n_chunks,
    NG: tl.constexpr,
    CP2: tl.constexpr,
):
    """Choose the range for a top-k cut, a top-p cut or no further filter."""
    gid = tl.arange(0, NG)
    cc = tl.arange(0, CP2)
    cmask = cc < n_chunks
    tiles = (row * n_chunks + cc[:, None]) * NG + gid[None, :]
    tmask = cmask[:, None] & (gid[None, :] < NG)
    tot_c = tl.sum(tl.load(cnt_ptr + tiles, mask=tmask, other=0, volatile=True), 0)
    cum_m = tl.sum(tl.load(mass_ptr + tiles, mask=tmask, other=0.0, volatile=True), 0)
    z = _pick(cum_m, gid, NG - 1)
    n_live = tl.sum(tot_c, 0)
    need_k = (top_k > 0) & (top_k < n_cols) & (n_live >= top_k)
    need_p = top_p < 1.0
    target = top_p * z
    cum_c = tl.cumsum(tot_c, 0)
    # Mode 0 keeps the min-p filter. Modes 1, 2 and 4 refine a fine bin, top-k or the tail.
    mode = tl.full([], 0, tl.int32)
    lo_g = tl.full([], 0, tl.int32)
    hi_g = tl.full([], 0, tl.int32)
    base_m = tl.full([], 0.0, tl.float32)
    if need_k:
        g_k = tl.min(tl.where(cum_c >= top_k, gid, NG), 0)
        mode = tl.full([], 2, tl.int32)
        hi_g = g_k
    elif need_p:
        g_0 = tl.min(tl.where(cum_m > target, gid, NG), 0)
        if g_0 < NG:
            mode = tl.where(g_0 < NG - 1, 1, 4).to(tl.int32)
            lo_g = g_0
            hi_g = g_0
            base_m = tl.where(g_0 > 0, _pick(cum_m, gid, g_0 - 1), 0.0)
    n_cand = tl.sum(tl.where((gid >= lo_g) & (gid <= hi_g), tot_c, 0), 0)
    return z, target, base_m, mode, lo_g, hi_g, n_cand


@triton.jit
def _fine_chunk(
    src_row,
    t_inv,
    row_max,
    phi,
    g0,
    fine_row,
    chunk,
    n_cols,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    NG: tl.constexpr,
    NF: tl.constexpr,
    FSH: tl.constexpr,
):
    """Each of at most 2^18 entries contributes an integer below 2^27, so all additions are exact."""
    e_lo = 124 - 4 * g0
    lo_bits = e_lo << 23
    ff = tl.arange(0, 16)
    for it in tl.static_range(CHUNK // SUB):
        cols = chunk * CHUNK + it * SUB + tl.arange(0, SUB)
        m = cols < n_cols
        s = tl.load(src_row + cols) * t_inv
        w, live, group = _weight_group(s, row_max, phi, m, NG)
        mem = live & (group == g0)
        n_mem = tl.sum(mem.to(tl.int32), 0)
        if n_mem > 0:
            fbin = (w.to(tl.int32, bitcast=True) - lo_bits) >> FSH
            packed = _fixed_of(w, e_lo)
            b_lo = tl.min(tl.where(mem, fbin, NF), 0)
            b_hi = tl.max(tl.where(mem, fbin, -1), 0)
            if b_hi - b_lo < 16:
                oh = mem[:, None] & ((fbin - b_lo)[:, None] == ff[None, :])
                agg = tl.sum(tl.where(oh, packed[:, None], 0), 0)
                tl.atomic_add(
                    fine_row + b_lo + ff,
                    agg.to(tl.uint64),
                    mask=(agg != 0) & (b_lo + ff < NF),
                    sem="relaxed",
                )
            else:
                tl.atomic_add(fine_row + fbin, packed.to(tl.uint64), mask=mem, sem="relaxed")


@triton.jit
def _fine_final(fine_row, g0, base_m, target, NF: tl.constexpr):
    """Locate the highest bin for which the cumulative mass strictly exceeds the target."""
    e_lo = 124 - 4 * g0
    fb = tl.arange(0, NF)
    fix = tl.load(fine_row + fb, volatile=True).to(tl.int64)
    total = tl.sum(fix, 0)
    ge_f = total - tl.cumsum(fix, 0) + fix
    unit = _unit_of(e_lo)
    base64 = base_m.to(tl.float64)
    tgt64 = target.to(tl.float64)
    fire = (base64 + ge_f.to(tl.float64) * unit) > tgt64
    f0 = tl.max(tl.where(fire, fb, -1), 0)
    above = _pick(ge_f, fb, f0) - _pick(fix, fb, f0)
    base_f = base64 + above.to(tl.float64) * unit
    return f0, base_f


@triton.jit
def _select_chunk(
    src_row,
    t_inv,
    row_max,
    phi,
    mode,
    lo_g,
    hi_g,
    f0,
    cand_row,
    app_ptr,
    cnt_ptr,
    row,
    chunk,
    n_cols,
    n_chunks,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    NG: tl.constexpr,
    CP2: tl.constexpr,
    FSH: tl.constexpr,
):
    """Collect the boundary bin, or all candidate groups for top-k and the tail."""
    if mode == 1:
        e_lo = 124 - 4 * lo_g
        lo_bits = e_lo << 23
        for it in tl.static_range(CHUNK // SUB):
            cols = chunk * CHUNK + it * SUB + tl.arange(0, SUB)
            m = cols < n_cols
            s = tl.load(src_row + cols) * t_inv
            w, live, group = _weight_group(s, row_max, phi, m, NG)
            fbin = (w.to(tl.int32, bitcast=True) - lo_bits) >> FSH
            # The final threshold is at least phi. A tie at phi needs no further refinement.
            mem = live & (w > phi) & (group == lo_g) & (fbin == f0)
            n_mem = tl.sum(mem.to(tl.int32), 0)
            if n_mem > 0:
                slot = tl.atomic_add(app_ptr, n_mem, sem="relaxed", scope="gpu")
                pos = slot + tl.cumsum(mem.to(tl.int32), 0) - 1
                tl.store(cand_row + pos, w, mask=mem)
    elif (mode == 2) | (mode == 4):
        gid = tl.arange(0, NG)
        cc = tl.arange(0, CP2)
        tiles = (row * n_chunks + cc[:, None]) * NG + gid[None, :]
        before = (cc[:, None] < chunk) & (gid[None, :] >= lo_g) & (gid[None, :] <= hi_g)
        start = tl.sum(tl.sum(tl.load(cnt_ptr + tiles, mask=before, other=0, volatile=True), 1), 0)
        for it in tl.static_range(CHUNK // SUB):
            cols = chunk * CHUNK + it * SUB + tl.arange(0, SUB)
            m = cols < n_cols
            s = tl.load(src_row + cols) * t_inv
            w, live, group = _weight_group(s, row_max, phi, m, NG)
            member = live & (group >= lo_g) & (group <= hi_g)
            pos = start + tl.cumsum(member.to(tl.int32), 0) - 1
            tl.store(cand_row + pos, w, mask=member)
            start += tl.sum(member.to(tl.int32), 0)


@triton.jit
def _parallel_kth(
    x, t_inv, row_max, k, hist, counter, cta, V: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    """Count four bytes of the positive FP32 keys in descending order across the resident CTAs."""
    tl.static_assert(V % (G * BLOCK) == 0 and V >= G * 256)
    buckets = tl.arange(0, 256)
    prefix = tl.full([], 0, tl.int32)
    remaining = k
    for stage in range(4):
        shift = 24 - 8 * stage
        totals = tl.zeros((256,), tl.int32)
        for first in range(0, V, G * BLOCK):
            cols = first + cta * BLOCK + tl.arange(0, BLOCK)
            values = libdevice.fast_expf(tl.load(x + cols) * t_inv - row_max)
            digit = (values.to(tl.int32, bitcast=True) >> shift) - (prefix >> shift)
            live = (digit >= 0) & (digit < 256)
            totals += tl.histogram(digit & 255, 256, mask=live)
        tl.store(hist + cta * 256 + buckets, totals)
        _row_barrier(counter, (2 * stage + 1) * G)
        index = tl.arange(0, G)[:, None] * 256 + buckets[None, :]
        freq = tl.sum(tl.load(hist + index, volatile=True), 0)
        suffix = tl.cumsum(freq, 0, reverse=True)
        digit_k = tl.max(tl.where(suffix >= remaining, buckets, 0), 0)
        remaining -= tl.sum(tl.where(buckets > digit_k, freq, 0), 0)
        prefix = prefix | (digit_k << shift)
        _row_barrier(counter, (2 * stage + 2) * G)
    return prefix.to(tl.float32, bitcast=True)


@triton.jit
def _solve_range(
    candidates, n, mode, lo_g, hi_g, phi, top_k, top_p, base_m, target, LT: tl.constexpr
):
    """Apply top-k before top-p. Tied weights remain together at either threshold."""
    low = tl.where(hi_g >= 15, 0, (124 - 4 * hi_g) << 23)
    high = tl.where(lo_g == 0, 128 << 23, (128 - 4 * lo_g) << 23)
    span = (high - low).to(tl.int64)
    width = tl.full([], 0, tl.int32)
    while (tl.full([], 1, tl.int64) << width.to(tl.int64)) < span:
        width += 1
    zero = tl.full([], 0, tl.int32)
    if mode == 4:
        key, kept = _solve_radix(candidates, n, low, width, zero, base_m, target, zero, zero, LT)
    else:
        key, kept = _solve_radix(
            candidates, n, low, width, zero + 1, base_m * 0.0, base_m * 0.0, top_k, zero, LT
        )
        if top_p < 1.0:
            floor_key = key.to(tl.int32)
            p_key, kept = _solve_radix(
                candidates, n, low, width, zero, base_m * 0.0, top_p * kept, zero, floor_key, LT
            )
            key = tl.maximum(key, p_key)
    return tl.maximum(key.to(tl.int32).to(tl.float32, bitcast=True), phi), kept


@triton.jit
def _split4(x, TT: tl.constexpr):
    """Extract four contiguous elements per logical thread."""
    a, b = tl.split(tl.reshape(x, [TT, 2, 2]))
    x0, x2 = tl.split(a)
    x1, x3 = tl.split(b)
    return x0, x1, x2, x3


@triton.jit
def _kept_partials(
    src_row,
    part_ptr,
    row,
    c,
    t_inv,
    row_max,
    theta,
    n_vec,
    BLOCK_T: tl.constexpr,
    TT: tl.constexpr,
    MV: tl.constexpr,
    MB: tl.constexpr,
):
    """Add surviving elements in the native order within each logical thread."""
    tt = c * TT + tl.arange(0, TT)
    jj = tl.arange(0, 4)
    acc = tl.zeros([TT], tl.float32)
    for m0 in range(0, MV, MB):
        for mi in tl.static_range(MB):
            vec = tt + BLOCK_T * (m0 + mi)
            ok = (vec < n_vec) & (m0 + mi < MV)
            elem = vec[:, None] * 4 + jj[None, :]
            x = tl.load(src_row + elem, mask=ok[:, None] & (jj[None, :] < 4), other=float("-inf"))
            w = libdevice.fast_expf(x * t_inv - row_max)
            kw = tl.where(w >= theta, w, 0.0)
            k0, k1, k2, k3 = _split4(kw, TT)
            acc = acc + k0
            acc = acc + k1
            acc = acc + k2
            acc = acc + k3
    tl.store(part_ptr + row * BLOCK_T + tt, acc)


@triton.jit
def _cub_sum(part_ptr, scr_ptr, row, BLOCK_T: tl.constexpr, W: tl.constexpr):
    """Reduce adjacent pairs inside each warp. Accumulate the warp totals in warp order."""
    p = tl.load(part_ptr + row * BLOCK_T + tl.arange(0, BLOCK_T), volatile=True)
    a, b = tl.split(tl.reshape(p, [W, 16, 2]))
    x = a + b
    a, b = tl.split(tl.reshape(x, [W, 8, 2]))
    x = a + b
    a, b = tl.split(tl.reshape(x, [W, 4, 2]))
    x = a + b
    a, b = tl.split(tl.reshape(x, [W, 2, 2]))
    x = a + b
    a, b = tl.split(x)
    wagg = a + b
    tl.store(scr_ptr + tl.arange(0, W), wagg)
    tl.debug_barrier()
    total = tl.load(scr_ptr, volatile=True)
    for k in tl.static_range(1, W):
        total = total + tl.load(scr_ptr + k, volatile=True)
    return total


@triton.jit
def _write_chunk(
    src_row,
    out_row,
    t_inv,
    row_max,
    theta,
    inv_k,
    chunk,
    n_cols,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normalize the retained probabilities and zero every other entry."""
    for it in tl.static_range(CHUNK // BLOCK):
        cols = chunk * CHUNK + it * BLOCK + tl.arange(0, BLOCK)
        m = cols < n_cols
        x = tl.load(src_row + cols, mask=m, other=0.0)
        w = libdevice.fast_expf(x * t_inv - row_max)
        tl.store(out_row + cols, tl.where(w >= theta, w * inv_k, 0.0), mask=m)


@triton.jit
def _chunk_max(
    x,
    t_inv,
    stat,
    arg,
    mass,
    row,
    chunk,
    fast,
    greedy,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    NG: tl.constexpr,
    NC: tl.constexpr,
):
    """Find the scaled maximum, or the lowest raw argmax for a greedy row."""
    best = tl.full([], float("-inf"), tl.float32)
    first = tl.full([], 2147483647, tl.int32)
    malformed = tl.full([], 0, tl.int32)
    for it in tl.static_range(CHUNK // BLOCK):
        cols = chunk * CHUNK + it * BLOCK + tl.arange(0, BLOCK)
        scaled = tl.load(x + cols) * t_inv
        mx = tl.max(scaled, 0)
        if greedy:
            ix = tl.min(tl.where(scaled == mx, cols, 2147483647), 0)
            first = tl.where(mx > best, ix, first)
        else:
            # A single +inf leaves a unit online mass. Multiple +inf
            # values or any NaN make the native online mass unordered.
            malformed += tl.sum(
                tl.where(scaled != scaled, 2, (scaled == float("inf")).to(tl.int32)), 0
            )
        best = tl.maximum(best, mx)
    index = row * NC + chunk
    tl.store(stat + index, best)
    tl.store(arg + index, tl.where(greedy, first, malformed))
    if fast:
        # An entirely masked chunk contributes no mass to a valid row.
        center = tl.where(best == float("-inf"), 0.0, best)
        z = tl.full([], 0.0, tl.float32)
        for it in tl.static_range(CHUNK // BLOCK):
            cols = chunk * CHUNK + it * BLOCK + tl.arange(0, BLOCK)
            w = libdevice.fast_expf(tl.load(x + cols) * t_inv - center)
            z += tl.sum(w, 0)
        tl.store(mass + index * NG, z)


@triton.jit
def _target_probs_kernel(
    logits,
    output,
    temps,
    topk,
    topp,
    minp,
    stat,
    arg,
    counts,
    mass,
    fine,
    ctr,
    parts,
    scratch,
    info,
    GREEDY: tl.constexpr,
    V: tl.constexpr,
    G: tl.constexpr,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    NG: tl.constexpr,
    NF: tl.constexpr,
    FSH: tl.constexpr,
    LT: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.program_id(1)
    NC: tl.constexpr = V // CHUNK
    CPC: tl.constexpr = NC // G
    BLOCK: tl.constexpr = 1024
    x = logits + row * V
    out = output + row * V
    fine_row = fine + row * (NF + 2)
    bar = ctr + row * (2 * NF + 4)
    app = bar + 1
    temp = tl.load(temps + row)
    greedy = temp <= GREEDY
    one = tl.full([], 1.0, tl.float32)
    t_inv = tl.where(temp > 0.0, libdevice.div_rn(one, tl.where(temp > 0.0, temp, one)), 1.0e6)
    t_inv = tl.where(greedy, one, t_inv)
    top_k = tl.load(topk + row)
    top_p = tl.load(topp + row)
    phi = tl.minimum(tl.maximum(tl.load(minp + row), 0.0), 1.0)
    fast = ((top_k <= 0) | (top_k >= V)) & (top_p >= 1.0) & (phi <= 0.0) & (temp > GREEDY)
    for i in range(CPC):
        _chunk_max(x, t_inv, stat, arg, mass, row, c * CPC + i, fast, greedy, CHUNK, BLOCK, NG, NC)
    _row_barrier(bar, G)
    chunks = tl.arange(0, NC)
    maxima = tl.load(stat + row * NC + chunks, volatile=True)
    row_max = tl.maximum(tl.max(maxima, 0), -3.4028234663852886e38)
    details = tl.load(arg + row * NC + chunks, volatile=True)
    malformed = tl.sum(tl.where(greedy, 0, details), 0)
    last = tl.load(x + V - 1)
    if greedy:
        winner = tl.min(tl.where(maxima == row_max, details, 2147483647), 0)
        # A row with no valid maximum still needs a bounded index.
        winner = tl.where(last != last, V - 1, tl.where(winner < V, winner, 0))
        for i in range(CPC):
            for j in tl.static_range(CHUNK // BLOCK):
                cols = (c * CPC + i) * CHUNK + j * BLOCK + tl.arange(0, BLOCK)
                tl.store(out + cols, (cols == winner).to(tl.float32))
    elif fast:
        zc = tl.load(mass + (row * NC + chunks) * NG, volatile=True)
        z = tl.sum(zc * libdevice.fast_expf(maxima - row_max), 0)
        inv_z = libdevice.div_rn(one, tl.where(malformed == 1, 1.0, z))
        for i in range(CPC):
            for j in tl.static_range(CHUNK // BLOCK):
                cols = (c * CPC + i) * CHUNK + j * BLOCK + tl.arange(0, BLOCK)
                w = libdevice.fast_expf(tl.load(x + cols) * t_inv - row_max)
                tl.store(out + cols, w * inv_z)
    else:
        # An unordered total cannot satisfy a strict top-p mass comparison.
        pure_nucleus = ((top_k <= 0) | (top_k >= V)) & (phi == 0.0)
        top_p = tl.where(pure_nucleus & (malformed >= 2), 1.0, top_p)
        row_max = tl.where(last != last, last, row_max)
        gid = tl.arange(0, NG)
        lower = tl.where(gid < NG - 1, ((124 - 4 * gid) << 23).to(tl.float32, bitcast=True), 0.0)
        for i in range(CPC):
            _hist_chunk(
                x, t_inv, row_max, phi, lower, counts, mass, row, c * CPC + i, V, NC, CHUNK, SUB, NG
            )
        _row_barrier(bar, 2 * G)
        z, target, base_m, mode, lo_g, hi_g, n_cand = _hist_final(
            counts, mass, top_k, top_p, row, V, NC, NG, NC
        )
        if (mode == 2) & (n_cand > 4096) & (malformed == 0):
            # At least k weights pass min-p. The kth weight in the whole row is therefore
            # the joint inclusive cutoff. Use the as-yet unwritten output for integer bins.
            phi = _parallel_kth(
                x, t_inv, row_max, top_k, out.to(tl.pointer_type(tl.int32)), bar + 3, c, V, G, BLOCK
            )
            mode = tl.full([], 0, tl.int32)
            if (top_p < 1.0) & (phi < 1.0):
                # Apply top-p to the retained mass, including every tie at the cutoff.
                for i in range(CPC):
                    _hist_chunk(
                        x,
                        t_inv,
                        row_max,
                        phi,
                        lower,
                        counts,
                        mass,
                        row,
                        c * CPC + i,
                        V,
                        NC,
                        CHUNK,
                        SUB,
                        NG,
                    )
                _row_barrier(bar + 3, 9 * G)
                z, target, base_m, mode, lo_g, hi_g, n_cand = _hist_final(
                    counts, mass, 0, top_p, row, V, NC, NG, NC
                )
        theta = phi
        inv_k = libdevice.div_rn(one, z)
        if mode == 1:
            for i in range(CPC):
                _fine_chunk(
                    x, t_inv, row_max, phi, lo_g, fine_row, c * CPC + i, V, CHUNK, SUB, NG, NF, FSH
                )
        _row_barrier(bar, 3 * G)
        f0 = tl.full([], -1, tl.int32)
        base_f = base_m.to(tl.float64)
        if mode == 1:
            f0, base_f = _fine_final(fine_row, lo_g, base_m, target, NF)
            if f0 < 0:
                # The fine-bin mass rounded below the coarse cutoff. Keep the full group.
                mode = mode * 0 + 3
                theta = tl.maximum(((124 - 4 * lo_g) << 23).to(tl.float32, bitcast=True), phi)
        # The output row holds candidates until all CTAs have solved the cutoff.
        for i in range(CPC):
            _select_chunk(
                x,
                t_inv,
                row_max,
                phi,
                mode,
                lo_g,
                hi_g,
                f0,
                out,
                app,
                counts,
                row,
                c * CPC + i,
                V,
                NC,
                CHUNK,
                SUB,
                NG,
                NC,
                FSH,
            )
        _row_barrier(bar, 4 * G)
        if (mode == 2) | (mode == 4):
            # These ranges use FP32 sums and an ordered in-place compaction.
            if c == 0:
                theta, kept = _solve_range(
                    out, n_cand, mode, lo_g, hi_g, phi, top_k, top_p, base_m, target, LT
                )
                tl.store(info + row * 2, theta)
                tl.store(info + row * 2 + 1, kept)
            _row_barrier(bar + 2, G)
            theta = tl.load(info + row * 2, volatile=True)
            kept = tl.load(info + row * 2 + 1, volatile=True)
            inv_k = libdevice.div_rn(one, kept)
        elif mode == 1:
            e_lo = 124 - 4 * lo_g
            low = (e_lo << 23) + (f0 << FSH)
            size = tl.load(app, volatile=True)
            key = _solve_fixed(
                out, size, low, tl.full([], FSH, tl.int32), e_lo, base_f, target.to(tl.float64), LT
            )
            theta = tl.maximum(key.to(tl.int32).to(tl.float32, bitcast=True), phi)
        if theta > 0.0:
            _kept_partials(
                x,
                parts,
                row,
                c,
                t_inv,
                row_max,
                theta,
                V // 4,
                BLOCK,
                BLOCK // G,
                V // (4 * BLOCK),
                16,
            )
        _row_barrier(bar, 5 * G)
        if theta > 0.0:
            normalizer = _cub_sum(parts, scratch + (row * G + c) * 32, row, BLOCK, BLOCK // 32)
            if normalizer > 0.0:
                inv_k = libdevice.div_rn(one, normalizer)
            else:
                theta = tl.full([], 0.0, tl.float32)
                inv_k = libdevice.div_rn(one, z)
        inv_k = tl.where((malformed == 1) & (phi == 0.0), 1.0, inv_k)
        for i in range(CPC):
            _write_chunk(x, out, t_inv, row_max, theta, inv_k, c * CPC + i, V, CHUNK, BLOCK)


def target_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor | None:
    """Compute FP32 target probabilities for a linear eight-draft block on SM103.

    Args:
        logits: Contiguous FP32 target logits of shape [9, 262144].
        temperatures: Contiguous FP32 temperatures with at least nine elements.
        top_ks: Contiguous int32 top-k limits with at least nine elements.
        top_ps: Contiguous FP32 top-p limits with at least nine elements.
        min_ps: Contiguous FP32 minimum probabilities with at least nine elements.

    Returns:
        The target distribution with the same layout as logits, or None for unsupported inputs.
    """
    if (
        not logits.is_cuda
        or logits.shape != (9, 262144)
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or logits.data_ptr() % 16
    ):
        return None
    rows, vocab = logits.shape
    for value, dtype in (
        (temperatures, torch.float32),
        (top_ks, torch.int32),
        (top_ps, torch.float32),
        (min_ps, torch.float32),
    ):
        if (
            value is None
            or value.device != logits.device
            or value.ndim != 1
            or value.numel() < rows
            or value.dtype != dtype
            or not value.is_contiguous()
        ):
            return None
    # A cooperative launch keeps all 16 CTAs of every row resident at its barriers.
    group = 16
    props = torch.cuda.get_device_properties(logits.device)
    if (props.major, props.minor) != (10, 3) or props.multi_processor_count < rows * group:
        return None
    chunks, exponents, fine_bins = vocab // 4096, 16, 2048
    out = torch.empty_like(logits)
    stat = logits.new_empty((rows, chunks))
    arg = torch.empty_like(stat, dtype=torch.int32)
    mass = logits.new_empty((rows, chunks, exponents))
    counts = torch.empty_like(mass, dtype=torch.int32)
    parts = logits.new_empty((rows, 1024))
    scratch = logits.new_empty((rows, group, 32))
    info = logits.new_empty((rows, 2))
    # A single memset clears the per-row histogram, arrival and append counters.
    storage = logits.new_zeros((rows, fine_bins + 2), dtype=torch.int64)
    fine = storage[:, :fine_bins].view(torch.uint64)
    ctr = storage[:, fine_bins:].view(torch.int32)
    _target_probs_kernel[(rows, group)](
        logits,
        out,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        stat,
        arg,
        counts,
        mass,
        fine,
        ctr,
        parts,
        scratch,
        info,
        GREEDY=GREEDY_TEMPERATURE_THRESHOLD,
        V=vocab,
        G=group,
        CHUNK=4096,
        SUB=512,
        NG=exponents,
        NF=fine_bins,
        FSH=14,
        LT=512,
        num_warps=8,
        launch_cooperative_grid=True,
        **VERIFICATION_FP_OPTIONS,
    )
    return out
