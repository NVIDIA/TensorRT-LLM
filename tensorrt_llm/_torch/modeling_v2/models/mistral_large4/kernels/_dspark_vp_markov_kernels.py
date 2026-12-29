# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for soft-capped vocab-parallel token selection and RNN-Markov block drafting."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._torch.speculative.vocab_parallel import (
    _INT32_MAX,
    _PAIR_LAYOUT_ARGS,
    _global_index,
    _gumbel,
    _store_pair,
    argmax_combine,
)


@triton.jit
def _mul_rn_f32(a, b):
    """fp32 product rounded to nearest with subnormals kept, matching torch CUDA kernels."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _tanh_softcap_f32(x, inv_cap, cap):
    """Bit-identical to ``torch.tanh(x / cap) * cap`` on fp32 CUDA tensors.

    Triton links libdevice ``tanhf`` with flush-to-zero, so subnormal quotients
    (where ``tanhf`` is the identity) bypass ``libdevice.tanh``.
    """
    y = _mul_rn_f32(x, inv_cap)
    t = tl.where(tl.abs(y) < 1.1754943508222875e-38, y, libdevice.tanh(y))
    return _mul_rn_f32(t, cap)


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def local_argmax_softcap_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAP:
            vals = tl.where(mask, _tanh_softcap_f32(vals, inv_cap, cap), float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def local_sample_softcap_kernel(
    x_ptr,
    stride_x,
    n_cols,
    col_base,
    chunk,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    greedy_threshold,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    GROUPS: tl.constexpr = BLOCK_V // 4
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 4)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    temperature = tl.load(temp_ptr + row).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)
    seed = tl.load(seed_ptr + row).to(tl.int64)
    offset = tl.load(offset_ptr + row).to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)
    best_val = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 4 + offs_l[None, :]
        mask = cols < hi
        vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAP:
            vals = tl.where(mask, _tanh_softcap_f32(vals, inv_cap, cap), float("-inf"))
        if not is_greedy:
            counter = ((col_base + start) // 4 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            noise = tl.join(
                tl.join(_gumbel(r0), _gumbel(r2)), tl.join(_gumbel(r1), _gumbel(r3))
            ).reshape([GROUPS, 4])
            vals = vals * inv_t + noise
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit(do_not_specialize=["stride_pairs", "n_slots", "hid_s_row"])
def rnn_markov_reduce_input_kernel(
    pairs_ptr,
    stride_pairs,
    n_slots,
    anchor_ptr,
    emb_ptr,
    vocab,
    state_ptr,
    hid_ptr,
    hid_s_row,
    out_ptr,
    tokens_ptr,
    stride_tokens,
    step,
    RANK: tl.constexpr,
    HIDDEN: tl.constexpr,
    HID_BLOCK: tl.constexpr,
    FROM_ANCHOR: tl.constexpr,
    HAS_STATE: tl.constexpr,
    BUILD_INPUT: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused pair reduction + RNN Markov joint input ``[state | emb(prev) | hidden]``."""
    req = tl.program_id(0).to(tl.int64)
    if FROM_ANCHOR:
        prev = tl.load(anchor_ptr + req).to(tl.int64)
    else:
        slots = tl.arange(0, BLOCK_SLOTS)
        smask = slots < n_slots
        ptrs = pairs_ptr + req * stride_pairs + slots * 2
        vals = tl.load(ptrs, mask=smask, other=float("-inf"))
        gidx = tl.load(ptrs + 1, mask=smask, other=0.0).to(tl.int32)
        gidx = tl.where(smask, gidx, _INT32_MAX)
        _, best = tl.reduce((vals, gidx), 0, argmax_combine)
        prev = best.to(tl.int64)
        tl.store(tokens_ptr + req * stride_tokens + step - 1, prev.to(tl.int32))
    if BUILD_INPUT:
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < RANK
        valid = (prev >= 0) & (prev < vocab)
        idx = tl.where(valid, prev, 0)
        emb = tl.load(emb_ptr + idx * RANK + offs_r, mask=mask_r, other=0.0)
        emb = tl.where(valid, emb, tl.zeros_like(emb))
        out = out_ptr + req * (2 * RANK + HIDDEN)
        if HAS_STATE:
            state = tl.load(state_ptr + req * RANK + offs_r, mask=mask_r, other=0.0)
        else:
            state = tl.zeros_like(emb)
        tl.store(out + offs_r, state, mask=mask_r)
        tl.store(out + RANK + offs_r, emb, mask=mask_r)
        for c in tl.static_range(0, HIDDEN, HID_BLOCK):
            hd = c + tl.arange(0, HID_BLOCK)
            hmask = hd < HIDDEN
            tl.store(
                out + 2 * RANK + hd,
                tl.load(hid_ptr + req * hid_s_row + hd, mask=hmask, other=0.0),
                mask=hmask,
            )


@triton.jit(do_not_specialize=_PAIR_LAYOUT_ARGS)
def rnn_markov_add_local_argmax_kernel(
    base_ptr,
    stride_base,
    n_cols,
    col_base,
    chunk,
    bias_ptr,
    stride_bias,
    biased_ptr,
    stride_biased,
    inv_cap,
    cap,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    HAS_SOFTCAP: tl.constexpr,
    STORE_BIASED: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused optional soft-cap + Markov bias add + local argmax reduction."""
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    base_row = base_ptr + req.to(tl.int64) * stride_base
    bias_row = bias_ptr + req.to(tl.int64) * stride_bias
    biased_row = biased_ptr + req.to(tl.int64) * stride_biased
    best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
    best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        base = tl.load(base_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            base = _tanh_softcap_f32(base, inv_cap, cap)
        bias = tl.load(bias_row + cols, mask=mask, other=0.0).to(tl.float32)
        summed = base + bias
        if STORE_BIASED:
            tl.store(biased_row + cols, summed, mask=mask)
        vals = tl.where(mask, summed, float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, vals, idx)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    _store_pair(
        out_ptr,
        req,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base),
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )
