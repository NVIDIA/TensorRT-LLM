# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the multi-CTA top-p sampler (`ops/sampling/fast_topp_sm90.py`).

A call runs eleven launches (ten without tokens). Each of the first ten covers every row with
one program per 2048-logit chunk, so a single row spreads over 129 CTAs at vocabulary 262272:

1. `fast_topp_stats_kernel`: the chunk maximum and its lowest index of the scaled logits;
   it also clears the row's histograms and writes the row's initial selection state.
2. `fast_topp_hist_kernel`, passes 1-8: one 8-bit digit of an MSB-first radix descent over
   the selection key of each token (see below). Passes 1-4 are the first criterion of a row
   (top-k by count when the row has one, else top-p by mass), passes 5-8 its top-p over the
   top-k survivors when it has both. A row with neither filter only sums its mass in pass 1.
   A program first finishes the selection of the previous pass from that pass's histogram
   (the same integers in every program, so every program reaches the same state) and one
   program per row records it for the next launch.
3. `fast_topp_final_kernel`: the last selection, the probabilities and each chunk's kept mass.
4. `fast_topp_sample_kernel` (tokens only): one program per row picks the chunk, then the
   token within it, from one Philox draw.

A token's exponent is ``e = (x / T - max) * log2(e)``, each step rounded to FP32, and its
weight is ``w = 2**e``, the exponential `tl.exp` and the fused op's `__expf` compute. Its key is
``0x7F800000`` minus the bit pattern of ``|e|``: the keys order the tokens as their exponents
do, so the selection depends on the exponents alone and two tokens of one exponent tie.
Every mass is a fixed-point integer, ``round(w * 2**s)`` with ``s = 62 - ceil(log2(vocab))``
so a whole row cannot overflow int64, and is summed with integer atomics or integer
reductions. Integer sums do not depend on the order in which they are added, so the result is
the same for any CTA schedule, stream or rank holding the same logits. The count and mass
targets are compared exactly in these integers, the kept set is ``{key >= threshold}`` with
every tie at the threshold, and the probabilities are ``w_fixed / kept_fixed``, the same
integers the draw walks. Launch the kernels with ``enable_fp_fusion=False`` so ``x / T``,
``x / T - max`` and the exponent are each rounded to FP32 and the maximum gets weight exactly
1.
"""

from __future__ import annotations

import triton
import triton.language as tl

# Row phases of the selection state.
_A_ACTIVE = tl.constexpr(0)  # first criterion running (passes 1-4)
_A_DONE = tl.constexpr(1)  # first criterion resolved; waiting for pass 5
_B_ACTIVE = tl.constexpr(2)  # top-p over the top-k survivors running (passes 5-8)
_DONE = tl.constexpr(3)  # threshold and kept mass final
_GREEDY = tl.constexpr(4)  # temperature at or below the greedy threshold: one-hot argmax

# What the running criterion counts.
_COUNT = tl.constexpr(0)  # top-k: fires once the count reaches k
_MASS = tl.constexpr(1)  # top-p: fires once the mass exceeds top_p * survivor mass
_NONE = tl.constexpr(2)  # no top-k and no top-p: keep every survivor of min-p

#: log2(e); the FP32 multiply rounds it to 0x3FB8AA3B, the factor of `tl.exp` and `__expf`.
_LOG2E = tl.constexpr(1.4426950408889634)
#: The key of exponent 0, the maximum: the bit pattern of +inf. Exponent -inf has key 0.
_KEY_TOP = tl.constexpr(0x7F800000)

# Fourth Philox counter word of every draw. The stock fused kernels' curand streams put the
# high word of their subsequence there (0 or 1 << 31 | offset >> 32), so the same (seed,
# offset) never reproduces their bits.
_RNG_DOMAIN = tl.constexpr(0x2545F491)


@triton.jit
def _inv_temperature(temp):
    """1 / T of a sampled row, the IEEE quotient as the fused op and PyTorch compute it (`/`
    compiles to an approximate division). A non-positive temperature above the greedy threshold
    scales by 1 / 1e-6, as the fused op does."""
    return tl.math.div_rn(1.0, tl.where(temp > 0.0, temp, 1e-6))


@triton.jit
def _key(e):
    """The selection key of an exponent ``e <= 0``: 0x7F800000 minus the bit pattern of ``|e|``,
    which grows with ``e``, from 0 at -inf to 0x7F800000 at 0."""
    return _KEY_TOP - (e.to(tl.int32, bitcast=True) & 0x7FFFFFFF)


@triton.jit
def _tile(logits_ptr, stride_l, row, chunk, vocab, inv_t, row_max, BLOCK: tl.constexpr):
    """Indices, validity, weights ``2**e`` and keys of one chunk, ``e = (x / T - max) *
    log2(e)``. A weight is in [0, 1] and exactly 1 at the maximum; past the vocabulary and for
    -inf or NaN logits the weight and the key are 0."""
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = offs < vocab
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_l + offs, mask=valid, other=float("-inf")
    ).to(tl.float32)
    z = x * inv_t
    z = tl.where(z == z, z, float("-inf"))
    e = (z - row_max) * _LOG2E
    # A row of -inf logits only has a NaN exponent: no weight.
    live = valid & (e == e)
    w = tl.where(live, tl.math.exp2(e), 0.0)
    return offs, valid, tl.minimum(w, 1.0), tl.where(live, _key(e), 0)


@triton.jit
def _fixed(w, FP_SCALE: tl.constexpr):
    """The fixed-point mass of a weight: round(w * 2**s). Exact in FP64 before the rounding."""
    return (w.to(tl.float64) * FP_SCALE + 0.5).to(tl.int64)


@triton.jit
def _load_state(st32_ptr, st64_ptr, row, slot, N_SLOTS: tl.constexpr):
    p32 = st32_ptr + (row * N_SLOTS + slot) * 8
    p64 = st64_ptr + (row * N_SLOTS + slot) * 8
    return (
        tl.load(p32 + 0),  # phase
        tl.load(p32 + 1),  # kind
        tl.load(p32 + 2),  # count above the current bucket
        tl.load(p32 + 3),  # floor: the key of the min-p (or top-k) floor
        tl.load(p32 + 4),  # threshold key, final once the phase is _DONE
        tl.load(p32 + 5),  # whether top-p follows the top-k descent
        tl.load(p64 + 0),  # prefix: the digits fixed so far
        tl.load(p64 + 1),  # mask of the fixed digits
        tl.load(p64 + 2),  # mass above the current bucket
        tl.load(p64 + 3),  # count or mass target of the running criterion
        tl.load(p64 + 4),  # kept mass, final once the phase is _DONE
    )


@triton.jit
def _store_state(
    st32_ptr,
    st64_ptr,
    row,
    slot,
    phase,
    kind,
    cnt_hi,
    floor_bits,
    thr_bits,
    need_b,
    prefix,
    mask,
    mass_hi,
    target,
    kept,
    N_SLOTS: tl.constexpr,
):
    p32 = st32_ptr + (row * N_SLOTS + slot) * 8
    p64 = st64_ptr + (row * N_SLOTS + slot) * 8
    tl.store(p32 + 0, phase)
    tl.store(p32 + 1, kind)
    tl.store(p32 + 2, cnt_hi)
    tl.store(p32 + 3, floor_bits)
    tl.store(p32 + 4, thr_bits)
    tl.store(p32 + 5, need_b)
    tl.store(p64 + 0, prefix)
    tl.store(p64 + 1, mask)
    tl.store(p64 + 2, mass_hi)
    tl.store(p64 + 3, target)
    tl.store(p64 + 4, kept)


@triton.jit
def _resolve(
    st32_ptr,
    st64_ptr,
    hist_mass_ptr,
    hist_cnt_ptr,
    top_ps_ptr,
    row,
    PASS: tl.constexpr,
    N_SLOTS: tl.constexpr,
    N_PASSES: tl.constexpr,
    N_STRIPES: tl.constexpr,
    N_BINS: tl.constexpr,
):
    """The selection state after pass ``PASS``: the state after pass ``PASS - 1`` advanced by
    the histogram of pass ``PASS``."""
    (phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept) = (
        _load_state(st32_ptr, st64_ptr, row, PASS - 1, N_SLOTS)
    )
    Q: tl.constexpr = (PASS - 1) % 4
    SHIFT: tl.constexpr = 24 - 8 * Q
    if PASS <= 4:
        active = phase == _A_ACTIVE
    else:
        active = phase == _B_ACTIVE

    # Bucket totals in descending digit order: index i holds digit N_BINS - 1 - i.
    i = tl.arange(0, N_BINS)
    rev = (N_BINS - 1) - i
    base = (row * N_PASSES + (PASS - 1)) * (N_STRIPES * N_BINS)
    hm = tl.zeros([N_BINS], dtype=tl.int64)
    hc = tl.zeros([N_BINS], dtype=tl.int32)
    for s in tl.static_range(N_STRIPES):
        hm += tl.load(hist_mass_ptr + base + s * N_BINS + rev)
        hc += tl.load(hist_cnt_ptr + base + s * N_BINS + rev)
    total = tl.sum(hm, axis=0)
    n_target = target
    if Q == 0:
        # top_p of the mass that survived the earlier filters, as the fused op's target.
        top_p = tl.load(top_ps_ptr + row).to(tl.float64)
        p_target = tl.maximum((top_p * total.to(tl.float64)).to(tl.int64), 0)
        n_target = tl.where(kind == _MASS, p_target, target)

    # The criterion fires at the largest digit whose bucket and everything above reach the
    # target: the suffix count reaches k, or the suffix mass exceeds the mass target.
    by_count = (cnt_hi + tl.cumsum(hc, axis=0)).to(tl.int64) >= n_target
    by_mass = (mass_hi + tl.cumsum(hm, axis=0)) > n_target
    fired = tl.where(kind == _COUNT, by_count, by_mass) & (kind != _NONE)
    first = tl.min(tl.where(fired, i, N_BINS), axis=0)
    hit = tl.minimum(first, N_BINS - 1)
    above = i < hit
    n_mass_hi = mass_hi + tl.sum(tl.where(above, hm, 0), axis=0)
    n_cnt_hi = cnt_hi + tl.sum(tl.where(above, hc, 0), axis=0)
    m_at = tl.sum(tl.where(i == hit, hm, 0), axis=0)
    digit = ((N_BINS - 1) - hit).to(tl.int64)
    n_prefix = prefix | (digit << SHIFT)
    n_mask = mask | (0xFF << SHIFT)
    if Q == 3:
        # All 32 bits fixed: the threshold is a key of the row; the kept mass is everything
        # above it plus every tie at it.
        complete = first <= N_BINS
        n_thr_bits = n_prefix.to(tl.int32)
        n_kept = n_mass_hi + m_at
    else:
        complete = first > N_BINS
        n_thr_bits = thr_bits
        n_kept = kept
    if Q == 0:
        # Only a first pass can stay silent: the filter keeps every survivor.
        missed = first >= N_BINS
        complete = complete | missed
        n_thr_bits = tl.where(missed, floor_bits, n_thr_bits)
        n_kept = tl.where(missed, total, n_kept)
    if PASS <= 4:
        n_phase = tl.where(complete, _A_DONE, phase)
    else:
        n_phase = tl.where(complete, _DONE, phase)

    phase = tl.where(active, n_phase, phase)
    target = tl.where(active, n_target, target)
    prefix = tl.where(active, n_prefix, prefix)
    mask = tl.where(active, n_mask, mask)
    mass_hi = tl.where(active, n_mass_hi, mass_hi)
    cnt_hi = tl.where(active, n_cnt_hi, cnt_hi)
    thr_bits = tl.where(active, n_thr_bits, thr_bits)
    kept = tl.where(active, n_kept, kept)
    if PASS == 4:
        # The top-k survivors (every tie at the k-th key) are the floor of the top-p descent.
        to_b = (phase == _A_DONE) & (need_b != 0)
        floor_bits = tl.where(to_b, thr_bits, floor_bits)
        kind = tl.where(to_b, _MASS, kind)
        target = tl.where(to_b, -1, target)
        prefix = tl.where(to_b, 0, prefix)
        mask = tl.where(to_b, 0, mask)
        mass_hi = tl.where(to_b, 0, mass_hi)
        cnt_hi = tl.where(to_b, 0, cnt_hi)
        phase = tl.where(to_b, _B_ACTIVE, tl.where(phase == _A_DONE, _DONE, phase))
    return phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept


@triton.jit
def fast_topp_stats_kernel(
    logits_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    min_ps_ptr,
    chunk_max_ptr,
    chunk_arg_ptr,
    hist_mass_ptr,
    hist_cnt_ptr,
    st32_ptr,
    st64_ptr,
    stride_l,
    vocab,
    n_chunks,
    greedy_threshold,
    BLOCK: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    N_SLOTS: tl.constexpr,
    HIST: tl.constexpr,
    ZERO: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    temp = tl.load(temps_ptr + row)
    greedy = temp <= greedy_threshold
    # A greedy row compares the raw logits: scaling could merge two close maxima.
    inv_t = tl.where(greedy, 1.0, _inv_temperature(temp))
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = offs < vocab
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_l + offs, mask=valid, other=float("-inf")
    ).to(tl.float32)
    z = x * inv_t
    z = tl.where(valid & (z == z), z, float("-inf"))
    z_max = tl.max(z, axis=0)
    # The lowest index among equal maxima, the tie rule of torch.argmax.
    arg = tl.min(tl.where(valid & (z == z_max), offs, vocab), axis=0)
    tl.store(chunk_max_ptr + row * MAX_CHUNKS + chunk, z_max)
    tl.store(chunk_arg_ptr + row * MAX_CHUNKS + chunk, arg)

    # The previous call's launches have finished on this stream: clear this row's histograms.
    zero_offs = tl.arange(0, ZERO)
    start = chunk * ZERO
    while start < HIST:
        tl.store(hist_mass_ptr + row * HIST + start + zero_offs, tl.zeros([ZERO], dtype=tl.int64))
        tl.store(hist_cnt_ptr + row * HIST + start + zero_offs, tl.zeros([ZERO], dtype=tl.int32))
        start += n_chunks * ZERO

    if chunk == 0:
        top_k = tl.load(top_ks_ptr + row)
        min_p = tl.load(min_ps_ptr + row)
        min_p = tl.where(min_p == min_p, min_p, 0.0)
        # A fraction of the maximum weight: above 1 would keep nothing.
        min_p = tl.minimum(tl.maximum(min_p, 0.0), 1.0)
        top_p = tl.load(top_ps_ptr + row)
        # The fused op's disable spellings: top_k outside (0, vocab), top_p >= 1, min_p <= 0.
        need_k = (top_k > 0) & (top_k < vocab)
        need_p = top_p < 1.0
        # min-p keeps the exponents of at least log2(min_p), rounded to FP32 from FP64. A zero
        # min-p has exponent -inf, key 0: it keeps every token.
        floor_bits = _key(tl.math.log2(min_p.to(tl.float64)).to(tl.float32))
        kind = tl.where(need_k, _COUNT, tl.where(need_p, _MASS, _NONE))
        phase = tl.where(greedy, _GREEDY, _A_ACTIVE)
        target = tl.where(need_k, top_k.to(tl.int64), -1)
        need_b = (need_k & need_p).to(tl.int32)
        zero64 = tl.full((), 0, dtype=tl.int64)
        zero32 = tl.full((), 0, dtype=tl.int32)
        _store_state(
            st32_ptr,
            st64_ptr,
            row,
            0,
            phase,
            kind,
            zero32,
            floor_bits,
            floor_bits,
            need_b,
            zero64,
            zero64,
            zero64,
            target,
            zero64,
            N_SLOTS,
        )


@triton.jit
def fast_topp_hist_kernel(
    logits_ptr,
    temps_ptr,
    top_ps_ptr,
    chunk_max_ptr,
    chunk_arg_ptr,
    row_max_ptr,
    row_arg_ptr,
    hist_mass_ptr,
    hist_cnt_ptr,
    st32_ptr,
    st64_ptr,
    stride_l,
    vocab,
    n_chunks,
    PASS: tl.constexpr,
    FP_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    N_SLOTS: tl.constexpr,
    N_PASSES: tl.constexpr,
    N_STRIPES: tl.constexpr,
    N_BINS: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    if PASS == 1:
        (phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept) = (
            _load_state(st32_ptr, st64_ptr, row, 0, N_SLOTS)
        )
        ci = tl.arange(0, MAX_CHUNKS)
        c_max = tl.load(
            chunk_max_ptr + row * MAX_CHUNKS + ci, mask=ci < n_chunks, other=float("-inf")
        )
        c_arg = tl.load(chunk_arg_ptr + row * MAX_CHUNKS + ci, mask=ci < n_chunks, other=vocab)
        row_max = tl.max(c_max, axis=0)
        if chunk == 0:
            tl.store(row_max_ptr + row, row_max)
            tl.store(row_arg_ptr + row, tl.min(tl.where(c_max == row_max, c_arg, vocab), axis=0))
    else:
        (phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept) = (
            _resolve(
                st32_ptr,
                st64_ptr,
                hist_mass_ptr,
                hist_cnt_ptr,
                top_ps_ptr,
                row,
                PASS - 1,
                N_SLOTS,
                N_PASSES,
                N_STRIPES,
                N_BINS,
            )
        )
        if chunk == 0:
            _store_state(
                st32_ptr,
                st64_ptr,
                row,
                PASS - 1,
                phase,
                kind,
                cnt_hi,
                floor_bits,
                thr_bits,
                need_b,
                prefix,
                mask,
                mass_hi,
                target,
                kept,
                N_SLOTS,
            )
        row_max = tl.load(row_max_ptr + row)

    if PASS <= 4:
        active = phase == _A_ACTIVE
    else:
        active = phase == _B_ACTIVE
    if active:
        SHIFT: tl.constexpr = 24 - 8 * ((PASS - 1) % 4)
        temp = tl.load(temps_ptr + row)
        inv_t = _inv_temperature(temp)
        offs, valid, w, key = _tile(logits_ptr, stride_l, row, chunk, vocab, inv_t, row_max, BLOCK)
        bits = key.to(tl.int64)
        sel = valid & (key >= floor_bits) & ((bits & mask) == prefix)
        digit = ((bits >> SHIFT) & 0xFF).to(tl.int32)
        w_fixed = _fixed(w, FP_SCALE)
        h = (row * N_PASSES + (PASS - 1)) * (N_STRIPES * N_BINS) + (chunk % N_STRIPES) * N_BINS
        # Relaxed: integer adds commute, and the next launch reads the totals.
        tl.atomic_add(hist_mass_ptr + h + digit, w_fixed, mask=sel & (w_fixed > 0), sem="relaxed")
        if kind == _COUNT:
            ones = tl.full([BLOCK], 1, dtype=tl.int32)
            tl.atomic_add(hist_cnt_ptr + h + digit, ones, mask=sel, sem="relaxed")


@triton.jit
def fast_topp_final_kernel(
    logits_ptr,
    temps_ptr,
    top_ps_ptr,
    row_max_ptr,
    row_arg_ptr,
    hist_mass_ptr,
    hist_cnt_ptr,
    st32_ptr,
    st64_ptr,
    probs_ptr,
    chunk_kept_ptr,
    stride_l,
    stride_p,
    vocab,
    FP_SCALE: tl.constexpr,
    NEED_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    N_SLOTS: tl.constexpr,
    N_PASSES: tl.constexpr,
    N_STRIPES: tl.constexpr,
    N_BINS: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    (phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept) = (
        _resolve(
            st32_ptr,
            st64_ptr,
            hist_mass_ptr,
            hist_cnt_ptr,
            top_ps_ptr,
            row,
            N_PASSES,
            N_SLOTS,
            N_PASSES,
            N_STRIPES,
            N_BINS,
        )
    )
    if chunk == 0:
        _store_state(
            st32_ptr,
            st64_ptr,
            row,
            N_PASSES,
            phase,
            kind,
            cnt_hi,
            floor_bits,
            thr_bits,
            need_b,
            prefix,
            mask,
            mass_hi,
            target,
            kept,
            N_SLOTS,
        )
    p_row = probs_ptr + row.to(tl.int64) * stride_p
    if (phase == _GREEDY) | (kept <= 0):
        # A greedy row, or one whose kept mass vanished (no finite logit): the argmax one-hot.
        offs = chunk * BLOCK + tl.arange(0, BLOCK)
        row_arg = tl.load(row_arg_ptr + row)
        tl.store(p_row + offs, tl.where(offs == row_arg, 1.0, 0.0), mask=offs < vocab)
        if NEED_TOKENS:
            tl.store(chunk_kept_ptr + row * MAX_CHUNKS + chunk, tl.full((), 0, dtype=tl.int64))
    else:
        temp = tl.load(temps_ptr + row)
        inv_t = _inv_temperature(temp)
        row_max = tl.load(row_max_ptr + row)
        offs, valid, w, key = _tile(logits_ptr, stride_l, row, chunk, vocab, inv_t, row_max, BLOCK)
        w_fixed = _fixed(w, FP_SCALE)
        keep = valid & (key >= thr_bits) & (w_fixed > 0)
        inv_kept = 1.0 / kept.to(tl.float64)
        p = tl.where(keep, (w_fixed.to(tl.float64) * inv_kept).to(tl.float32), 0.0)
        tl.store(p_row + offs, p, mask=valid)
        if NEED_TOKENS:
            tl.store(
                chunk_kept_ptr + row * MAX_CHUNKS + chunk,
                tl.sum(tl.where(keep, w_fixed, 0), axis=0),
            )


@triton.jit
def _uniform(seed_ptr, offset_ptr, row, PER_ROW: tl.constexpr):
    """One uniform in (0, 1) on the 2**-52 grid from the row's Philox stream: a function of the
    row's own (seed, offset) when they are per row, of the shared pair and the row otherwise."""
    if PER_ROW:
        seed = tl.load(seed_ptr + row)
        offset = tl.load(offset_ptr + row)
        c0 = tl.full((), 0, dtype=tl.uint32)
    else:
        seed = tl.load(seed_ptr)
        offset = tl.load(offset_ptr)
        c0 = row.to(tl.uint32)
    off = offset.to(tl.uint64)
    c1 = (off & 0xFFFFFFFF).to(tl.uint32)
    c2 = (off >> 32).to(tl.uint32)
    c3 = tl.full((), _RNG_DOMAIN, dtype=tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed.to(tl.uint64), c0, c1, c2, c3)
    lo = r0.to(tl.uint32, bitcast=True).to(tl.uint64)
    hi = (r1.to(tl.uint32, bitcast=True) & 0xFFFFF).to(tl.uint64)
    return (((hi << 32) | lo).to(tl.float64) + 0.5) * (1.0 / 4503599627370496.0)


@triton.jit
def fast_topp_sample_kernel(
    logits_ptr,
    temps_ptr,
    row_max_ptr,
    row_arg_ptr,
    st32_ptr,
    st64_ptr,
    chunk_kept_ptr,
    seed_ptr,
    offset_ptr,
    tokens_ptr,
    stride_l,
    vocab,
    n_chunks,
    PER_ROW_RNG: tl.constexpr,
    FP_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    N_SLOTS: tl.constexpr,
    N_PASSES: tl.constexpr,
):
    row = tl.program_id(0)
    (phase, kind, cnt_hi, floor_bits, thr_bits, need_b, prefix, mask, mass_hi, target, kept) = (
        _load_state(st32_ptr, st64_ptr, row, N_PASSES, N_SLOTS)
    )
    token = tl.load(row_arg_ptr + row)
    if (phase != _GREEDY) & (kept > 0):
        u = _uniform(seed_ptr, offset_ptr, row, PER_ROW_RNG)
        # A point of [0, kept): the token whose fixed-point interval holds it.
        point = tl.minimum((u * kept.to(tl.float64)).to(tl.int64), kept - 1)
        ci = tl.arange(0, MAX_CHUNKS)
        c_kept = tl.load(chunk_kept_ptr + row * MAX_CHUNKS + ci, mask=ci < n_chunks, other=0)
        win = tl.min(tl.where(tl.cumsum(c_kept, axis=0) > point, ci, MAX_CHUNKS - 1), axis=0)
        rest = point - tl.sum(tl.where(ci < win, c_kept, 0), axis=0)
        temp = tl.load(temps_ptr + row)
        inv_t = _inv_temperature(temp)
        row_max = tl.load(row_max_ptr + row)
        offs, valid, w, key = _tile(logits_ptr, stride_l, row, win, vocab, inv_t, row_max, BLOCK)
        w_fixed = _fixed(w, FP_SCALE)
        keep = valid & (key >= thr_bits) & (w_fixed > 0)
        walk = tl.cumsum(tl.where(keep, w_fixed, 0), axis=0)
        pick = tl.min(tl.where(keep & (walk > rest), offs, vocab), axis=0)
        token = tl.where(pick < vocab, pick, token)
    tl.store(tokens_ptr + row, token)
