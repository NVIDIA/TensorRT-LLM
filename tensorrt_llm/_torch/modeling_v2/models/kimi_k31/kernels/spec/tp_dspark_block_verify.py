# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-sharded block verification kernels for DSpark on SM103 TEP.

Implements Algorithm 2 of Sun et al. (2024) (``tensorrt_llm._torch.speculative.block_verification``)
directly over per-TP-rank vocabulary shards ``[col_base, col_base + shard)`` without gathering
either full-vocabulary target logits or full-vocabulary draft probabilities:

1. **Pass 1 (Target normalization + draft-token probabilities):** each rank scans its
   ``[B, K + 1, shard]`` target logits shard for local ``(row_max, row_sum)`` (or
   ``(max_val, global_argmax)`` on greedy rows) and reads the local ``s_j(d_j)`` / ``q_j(d_j)``
   entries when ``d_j`` lands in its shard. One tiny ``[B * (K + 1), 4]`` FP32 all-gather across TP
   yields the global target normalizers ``norm[B, K + 1, 2]`` and capped running joint ratios
   ``w[B, K]``.
2. **Pass 2 (Residual mass + acceptance thresholds):** because ``w[B, K]`` is known for every
   position after Pass 1, all ``K`` residual masses ``r_k = sum_v max(w_{k-1} p_k(v) - q_k(v), 0)``
   and ``_is_distribution(q_k)`` validity flags are independent and computed in one parallel pass
   over ``[B, K, shard]``. One tiny ``[B, pad4(2 * K)]`` FP32 all-gather across TP yields the exact
   acceptance thresholds ``h[B, K]``, deterministic ``counter_uniforms`` draws, accepted length
   ``L in [0, K]``, and emitted-row residual flag.
3. **Pass 3 (Emitted / bonus token draw):** each rank scans only the single chosen row ``L`` per
   request (``1 / (K + 1)`` of the verify rows) and computes the 64-bit Philox Gumbel-max winner
   over ``log(residual_shard)`` (or ``s_L - row_max`` for bonus / fallback rows, deterministic
   ``global_argmax`` for greedy rows). One tiny ``[B, 4]`` FP32 all-gather across TP yields the
   exact emitted token and fills ``accepted_tokens [B, K + 1]`` and ``num_accepted_tokens [B]``.

Every launch shape depends only on static tensor shapes and nothing synchronizes with the host, so
the entire verification pipeline is CUDA-graph capturable.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _EMPTY_INDEX,
    _INT32_MAX,
    _LOCAL_BLOCK_V,
    _MAX_VOCAB,
    _TARGET_PROGRAMS,
    _gumbel_fine,
    argmax_combine,
)

#: Maximum local vocab-shard splits reduced inside one CTA before the TP collective.
_MAX_LOCAL_SPLITS = 64
#: Exact float64 reciprocal 2**-32 used by ``block_verification.counter_uniforms``.
_INV_2_POW_32 = tl.constexpr(2.3283064365386963e-10)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad4(n: int) -> int:
    return ((n + 3) // 4) * 4


def tp_block_verify_splits(
    num_rows: int,
    shard_width: int,
    max_local_splits: int = _MAX_LOCAL_SPLITS,
) -> tuple[int, int]:
    """Choose local ``(splits, chunk)`` for scanning one rank's vocab shard.

    ``chunk`` is a multiple of ``_LOCAL_BLOCK_V`` (always even so 2-column Philox groups never
    straddle a split), and ``1 <= splits <= max_local_splits``.
    """
    max_splits = max(1, _cdiv(shard_width, _LOCAL_BLOCK_V))
    splits = max(1, min(max_splits, _cdiv(_TARGET_PROGRAMS, max(num_rows, 1)), max_local_splits))
    chunk = _cdiv(_cdiv(shard_width, splits), _LOCAL_BLOCK_V) * _LOCAL_BLOCK_V
    splits = max(1, _cdiv(shard_width, chunk))
    return splits, chunk


@triton.jit
def _exchange_pack4(mc, local, epochs, row, rank, a, b, c, d):
    # Per-row double buffering permits one rank to advance while a peer reads its prior result.
    # Synchronize all warps in the CTA between reading the row epoch and advancing it so no
    # trailing warp can observe the incremented counter and poll the opposite parity buffer.
    epoch = tl.load(epochs + row).to(tl.uint32) + 1
    tl.debug_barrier()
    tl.store(epochs + row, epoch)
    idx = tl.arange(0, 64)
    slot = ((epoch & 1).to(tl.int64) * 16 + row) * 64 + idx
    writer = (idx // 4) == rank
    lane = idx % 4
    bits = (
        tl.where(lane == 0, a, tl.where(lane == 1, b, tl.where(lane == 2, c, d)))
        .to(tl.float32)
        .to(tl.uint32, bitcast=True)
    )
    bits = tl.where(bits == 0x80000000, 0, bits)
    tx = (epoch.to(tl.uint64) << 32) | bits.to(tl.uint64)
    # System-scope release + proxy alias fence orders the multicast publish against subsequent
    # unicast-alias acquire loads across all NVLink peers.
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p,$3,0;"
        " @p fence.proxy.alias;"
        " @p multimem.st.release.sys.global.b64 [$1],$2;"
        " @p fence.proxy.alias;"
        " mov.u32 $0,0; }",
        "=r,l,l,r,~{memory}",
        [mc + 8 * slot, tx, writer.to(tl.int32)],
        tl.int32,
        is_pure=False,
        pack=1,
    )
    addr = local + 8 * slot
    received = tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b64 $0,[$1];",
        "=l,l,~{memory}",
        [addr],
        tl.uint64,
        is_pure=False,
        pack=1,
    )
    while tl.sum(((received >> 32).to(tl.uint32) != epoch).to(tl.int32), 0) != 0:
        received = tl.inline_asm_elementwise(
            "ld.acquire.sys.global.b64 $0,[$1];",
            "=l,l,~{memory}",
            [addr],
            tl.uint64,
            is_pure=False,
            pack=1,
        )
    return received.to(tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def _mul_u32_i64(values, constant: tl.constexpr):
    # Exact (values * constant) mod 2**32 for int64 values in [0, 2**32 - 1].
    low = values * (constant & 0xFFFF)
    high = ((values * (constant >> 16)) & 0xFFFF) << 16
    return (low + high) & 0xFFFFFFFF


@triton.jit
def _mix_u32_i64(values):
    # Exact mirror of block_verification._mix_u32 (lowbias32).
    values = values ^ (values >> 16)
    values = _mul_u32_i64(values, 0x7FEB352D)
    values = values ^ (values >> 15)
    values = _mul_u32_i64(values, 0x846CA68B)
    return values ^ (values >> 16)


@triton.jit
def _counter_uniform_key(seed, offset):
    # Exact mirror of block_verification.counter_uniforms key derivation on int64 (seed, offset).
    key = _mix_u32_i64((seed & 0xFFFFFFFF) ^ 0x5BD1E995)
    key = _mix_u32_i64(key ^ ((seed >> 32) & 0xFFFFFFFF))
    key = _mix_u32_i64(key ^ (offset & 0xFFFFFFFF))
    key = _mix_u32_i64(key ^ ((offset >> 32) & 0xFFFFFFFF))
    return key


@triton.jit
def _counter_uniform_draw(key, draw_i64):
    # Exact mirror of block_verification.counter_uniforms draw in (0, 1) as float64.
    bits = _mix_u32_i64(_mix_u32_i64(key ^ draw_i64))
    return (bits.to(tl.float64) + 0.5) * _INV_2_POW_32


@triton.jit(
    do_not_specialize=[
        "stride_logits_req",
        "stride_logits_step",
        "stride_draft_req",
        "stride_q_slot",
        "stride_q_step",
        "stride_out_row",
        "n_cols",
        "vocab",
        "col_base",
        "chunk",
        "num_drafts",
    ]
)
def _tp_block_verify_target_local_kernel(
    logits_ptr,
    stride_logits_req,
    stride_logits_step,
    draft_ptr,
    stride_draft_req,
    q_ptr,
    stride_q_slot,
    stride_q_step,
    slots_ptr,
    temp_ptr,
    greedy_threshold,
    out_ptr,
    stride_out_row,
    n_cols,
    vocab,
    col_base,
    chunk,
    num_drafts,
    HAS_SLOTS: tl.constexpr,
    DIRECT_PACK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Pass 1a: scan [lo, hi) of target logits for row = req * (K + 1) + step.
    # Non-greedy rows publish (split_max, split_sum) for s = L / T; greedy rows publish
    # (max_val, global_argmax_idx). When DIRECT_PACK is True (splits == 1), also extracts
    # local s_j(d_j) and q_j(d_j) directly into the 4-float TP all-gather buffer.
    row = tl.program_id(0)
    split = tl.program_id(1)
    num_steps = num_drafts + 1
    req = row // num_steps
    step = row % num_steps
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)
    logits_row = (
        logits_ptr + req.to(tl.int64) * stride_logits_req + step.to(tl.int64) * stride_logits_step
    )
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)

    if is_greedy:
        best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
        best_idx = tl.full([BLOCK_V], _INT32_MAX, tl.int32)
        for start in range(lo, hi, BLOCK_V):
            cols = start + offs
            mask = cols < hi
            x = tl.load(logits_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
            idx = tl.where(mask, cols, _INT32_MAX)
            best_val, best_idx = argmax_combine(best_val, best_idx, x, idx)
        stat0, best_local = tl.reduce((best_val, best_idx), 0, argmax_combine)
        stat1 = tl.where(best_local == _INT32_MAX, _EMPTY_INDEX, col_base + best_local).to(
            tl.float32
        )
    else:
        run_max = tl.full([BLOCK_V], float("-inf"), tl.float32)
        run_sum = tl.zeros([BLOCK_V], tl.float32)
        for start in range(lo, hi, BLOCK_V):
            cols = start + offs
            mask = cols < hi
            x = tl.load(logits_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
            s = tl.where(mask, x * inv_t, float("-inf"))
            new_max = tl.maximum(run_max, s)
            shift = tl.where(new_max == float("-inf"), 0.0, run_max - new_max)
            run_sum = run_sum * tl.exp(shift) + tl.where(
                s > float("-inf"), tl.exp(s - new_max), 0.0
            )
            run_max = new_max
        stat0 = tl.max(run_max, 0)
        scale = tl.exp(tl.where(run_max == float("-inf"), float("-inf"), run_max - stat0))
        stat1 = tl.sum(run_sum * scale, 0)

    if DIRECT_PACK:
        s_at_d = tl.full([], 0.0, tl.float32)
        q_at_d = tl.full([], 0.0, tl.float32)
        if step < num_drafts:
            d_raw = tl.load(draft_ptr + req.to(tl.int64) * stride_draft_req + step).to(tl.int32)
            d = tl.minimum(tl.maximum(d_raw, 0), vocab - 1)
            local_col = d - col_base
            in_shard = (local_col >= 0) & (local_col < n_cols)
            safe_col = tl.where(in_shard, local_col, 0).to(tl.int64)
            x_d = tl.load(logits_row + safe_col, mask=in_shard, other=0.0).to(tl.float32)
            s_at_d = tl.where(in_shard, x_d * inv_t, 0.0)
            if HAS_SLOTS:
                slot = tl.load(slots_ptr + req).to(tl.int64)
            else:
                slot = req.to(tl.int64)
            q_row = q_ptr + slot * stride_q_slot + step.to(tl.int64) * stride_q_step
            q_at_d = tl.load(q_row + safe_col, mask=in_shard, other=0.0).to(tl.float32)
        dst = out_ptr + row.to(tl.int64) * stride_out_row
        tl.store(dst, stat0)
        tl.store(dst + 1, stat1)
        tl.store(dst + 2, s_at_d)
        tl.store(dst + 3, q_at_d)
    else:
        dst = out_ptr + row.to(tl.int64) * stride_out_row + 2 * split
        tl.store(dst, stat0)
        tl.store(dst + 1, stat1)


@triton.jit(
    do_not_specialize=[
        "stride_split_row",
        "stride_logits_req",
        "stride_logits_step",
        "stride_draft_req",
        "stride_q_slot",
        "stride_q_step",
        "stride_out_row",
        "n_splits",
        "n_cols",
        "vocab",
        "col_base",
        "num_drafts",
    ]
)
def _tp_block_verify_target_pack_kernel(
    split_ptr,
    stride_split_row,
    logits_ptr,
    stride_logits_req,
    stride_logits_step,
    draft_ptr,
    stride_draft_req,
    q_ptr,
    stride_q_slot,
    stride_q_step,
    slots_ptr,
    temp_ptr,
    greedy_threshold,
    out_ptr,
    stride_out_row,
    n_splits,
    n_cols,
    vocab,
    col_base,
    num_drafts,
    HAS_SLOTS: tl.constexpr,
    mc,
    local,
    epochs,
    rank,
    EXCHANGE: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    # Pass 1b (when splits > 1): merge local splits into one 4-float summary per (req, step)
    # and attach local s_j(d_j) and q_j(d_j) before the TP all-gather.
    row = tl.program_id(0)
    num_steps = num_drafts + 1
    req = row // num_steps
    step = row % num_steps
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)

    sp = tl.arange(0, BLOCK_SPLITS)
    smask = sp < n_splits
    src = split_ptr + row.to(tl.int64) * stride_split_row + 2 * sp
    s0 = tl.load(src, mask=smask, other=float("-inf"))
    s1 = tl.load(src + 1, mask=smask, other=0.0)
    if is_greedy:
        gidx = tl.where(smask, s1.to(tl.int32), _INT32_MAX)
        stat0, best_gidx = tl.reduce((s0, gidx), 0, argmax_combine)
        stat1 = best_gidx.to(tl.float32)
    else:
        stat0 = tl.max(s0, 0)
        scale = tl.exp(tl.where(s0 == float("-inf"), float("-inf"), s0 - stat0))
        stat1 = tl.sum(s1 * scale, 0)

    s_at_d = tl.full([], 0.0, tl.float32)
    q_at_d = tl.full([], 0.0, tl.float32)
    if step < num_drafts:
        d_raw = tl.load(draft_ptr + req.to(tl.int64) * stride_draft_req + step).to(tl.int32)
        d = tl.minimum(tl.maximum(d_raw, 0), vocab - 1)
        local_col = d - col_base
        in_shard = (local_col >= 0) & (local_col < n_cols)
        safe_col = tl.where(in_shard, local_col, 0).to(tl.int64)
        logits_row = (
            logits_ptr
            + req.to(tl.int64) * stride_logits_req
            + step.to(tl.int64) * stride_logits_step
        )
        x_d = tl.load(logits_row + safe_col, mask=in_shard, other=0.0).to(tl.float32)
        s_at_d = tl.where(in_shard, x_d * inv_t, 0.0)
        if HAS_SLOTS:
            slot = tl.load(slots_ptr + req).to(tl.int64)
        else:
            slot = req.to(tl.int64)
        q_row = q_ptr + slot * stride_q_slot + step.to(tl.int64) * stride_q_step
        q_at_d = tl.load(q_row + safe_col, mask=in_shard, other=0.0).to(tl.float32)

    if EXCHANGE:
        received = _exchange_pack4(mc, local, epochs, row, rank, stat0, stat1, s_at_d, q_at_d)
        idx = tl.arange(0, 64)
        tl.store(out_ptr + row * 64 + idx, received)
    else:
        dst = out_ptr + row.to(tl.int64) * stride_out_row
        tl.store(dst, stat0)
        tl.store(dst + 1, stat1)
        tl.store(dst + 2, s_at_d)
        tl.store(dst + 3, q_at_d)


@triton.jit(
    do_not_specialize=[
        "stride_all_stats",
        "stride_draft_req",
        "stride_w_req",
        "n_cols",
        "vocab",
        "tp_size",
        "num_drafts",
    ]
)
def _tp_block_verify_target_reduce_kernel(
    all_stats_ptr,
    stride_all_stats,
    draft_ptr,
    stride_draft_req,
    temp_ptr,
    greedy_threshold,
    norm_ptr,
    w_ptr,
    stride_w_req,
    n_cols,
    vocab,
    tp_size,
    num_drafts,
    BLOCK_W: tl.constexpr,
):
    # Pass 1c: merge all tp_size rank summaries for request `req` across positions 0..K,
    # store global target normalizers `norm[req, 0..K, 2]`, and compute the capped running
    # joint ratios `w[req, 0..K-1]`.
    req = tl.program_id(0)
    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    ranks = tl.arange(0, BLOCK_W)
    rmask = ranks < tp_size
    num_steps = num_drafts + 1
    running_w = tl.full([], 1.0, tl.float64)

    for step in range(num_steps):
        row = req.to(tl.int64) * num_steps + step
        base = all_stats_ptr + row * stride_all_stats
        s0 = tl.load(base + ranks * 4, mask=rmask, other=float("-inf"))
        s1 = tl.load(base + ranks * 4 + 1, mask=rmask, other=0.0)
        if is_greedy:
            gidx = tl.where(rmask, s1.to(tl.int32), _INT32_MAX)
            stat0, best_gidx = tl.reduce((s0, gidx), 0, argmax_combine)
            stat1 = best_gidx.to(tl.float32)
        else:
            stat0 = tl.max(s0, 0)
            scale = tl.exp(tl.where(s0 == float("-inf"), float("-inf"), s0 - stat0))
            stat1 = tl.sum(s1.to(tl.float64) * scale.to(tl.float64), 0).to(tl.float32)

        norm_dst = norm_ptr + row * 2
        tl.store(norm_dst, stat0)
        tl.store(norm_dst + 1, stat1)

        if step < num_drafts:
            d_raw = tl.load(draft_ptr + req.to(tl.int64) * stride_draft_req + step).to(tl.int32)
            d = tl.minimum(tl.maximum(d_raw, 0), vocab - 1)
            owner = (d // n_cols).to(tl.int64)
            q_x = tl.load(base + owner * 4 + 3).to(tl.float32)
            if is_greedy:
                p_x = tl.where(d == stat1.to(tl.int32), 1.0, 0.0)
            else:
                s_x = tl.load(base + owner * 4 + 2).to(tl.float32)
                p_x = tl.where(
                    (s_x > float("-inf")) & (stat1 > 0.0),
                    tl.exp(s_x - stat0) / stat1,
                    0.0,
                )
            valid_pq = (q_x > 0.0) & (p_x > 0.0) & (q_x == q_x) & (p_x == p_x)
            safe_p = tl.where(valid_pq, p_x, 0.0).to(tl.float64)
            safe_q = tl.where(valid_pq, q_x, 1.0).to(tl.float64)
            next_w = tl.minimum((running_w * safe_p) / safe_q, 1.0)
            running_w = tl.where(valid_pq & (next_w == next_w), next_w, 0.0)
            tl.store(w_ptr + req.to(tl.int64) * stride_w_req + step, running_w.to(tl.float32))


@triton.jit(
    do_not_specialize=[
        "stride_logits_req",
        "stride_logits_step",
        "stride_q_slot",
        "stride_q_step",
        "stride_w_req",
        "stride_out_row",
        "n_cols",
        "col_base",
        "chunk",
        "num_drafts",
        "padded_width",
    ]
)
def _tp_block_verify_residual_local_kernel(
    logits_ptr,
    stride_logits_req,
    stride_logits_step,
    q_ptr,
    stride_q_slot,
    stride_q_step,
    slots_ptr,
    temp_ptr,
    greedy_threshold,
    norm_ptr,
    w_ptr,
    stride_w_req,
    out_ptr,
    stride_out_row,
    n_cols,
    col_base,
    chunk,
    num_drafts,
    padded_width,
    HAS_SLOTS: tl.constexpr,
    DIRECT_PACK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Pass 2a: compute local residual mass sum_{v in [lo, hi)} max(w_{step-1} * p_step(v) - q_step(v), 0)
    # and local distribution validity flag (any q not in [0, 1] or NaN) for all K positions in parallel.
    row = tl.program_id(0)
    split = tl.program_id(1)
    req = row // num_drafts
    step = row % num_drafts
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs = tl.arange(0, BLOCK_V)

    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)

    has_prev = step > 0
    prev_step = tl.where(has_prev, step - 1, 0)
    w_prev = tl.load(
        w_ptr + req.to(tl.int64) * stride_w_req + prev_step, mask=has_prev, other=1.0
    ).to(tl.float32)

    norm_row = norm_ptr + (req.to(tl.int64) * (num_drafts + 1) + step.to(tl.int64)) * 2
    stat0 = tl.load(norm_row)
    stat1 = tl.load(norm_row + 1)
    global_argmax = stat1.to(tl.int32)
    inv_sum = tl.where(stat1 > 0.0, 1.0 / stat1, 0.0)

    logits_row = (
        logits_ptr + req.to(tl.int64) * stride_logits_req + step.to(tl.int64) * stride_logits_step
    )
    if HAS_SLOTS:
        slot = tl.load(slots_ptr + req).to(tl.int64)
    else:
        slot = req.to(tl.int64)
    q_row = q_ptr + slot * stride_q_slot + step.to(tl.int64) * stride_q_step

    acc = tl.zeros([BLOCK_V], tl.float32)
    bad = tl.zeros([BLOCK_V], tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs
        mask = cols < hi
        q = tl.load(q_row + cols, mask=mask, other=0.0).to(tl.float32)
        q_ok = (q >= 0.0) & (q <= 1.0)
        bad = bad | tl.where(mask & (~q_ok), 1, 0)
        if is_greedy:
            p = tl.where(mask & ((col_base + cols) == global_argmax), 1.0, 0.0)
        else:
            x = tl.load(logits_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
            s = tl.where(mask, x * inv_t, float("-inf"))
            p = tl.where(s > float("-inf"), tl.exp(s - stat0) * inv_sum, 0.0)
        diff = w_prev * p - q
        acc = acc + tl.where(mask & (diff > 0.0), diff, 0.0)

    mass_local = tl.sum(acc, 0)
    bad_local = tl.where(tl.sum(bad, 0) > 0, 1.0, 0.0)

    if DIRECT_PACK:
        dst = out_ptr + req.to(tl.int64) * stride_out_row
        tl.store(dst + 2 * step, mass_local)
        tl.store(dst + 2 * step + 1, bad_local)
        if step == num_drafts - 1:
            if 2 * num_drafts < padded_width:
                zero_f32 = tl.full([], 0.0, tl.float32)
                tl.store(dst + 2 * num_drafts, zero_f32)
                tl.store(dst + 2 * num_drafts + 1, zero_f32)
    else:
        dst = out_ptr + row.to(tl.int64) * stride_out_row + 2 * split
        tl.store(dst, mass_local)
        tl.store(dst + 1, bad_local)


@triton.jit(
    do_not_specialize=[
        "stride_split_row",
        "stride_out_row",
        "n_splits",
        "num_drafts",
        "padded_width",
    ]
)
def _tp_block_verify_residual_pack_kernel(
    split_ptr,
    stride_split_row,
    out_ptr,
    stride_out_row,
    n_splits,
    num_drafts,
    padded_width,
    mc,
    local,
    epochs,
    rank,
    EXCHANGE: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    # Pass 2b (when splits > 1): sum local split residual masses and OR bad flags into
    # res_stats[req, 2 * step : 2 * step + 2].
    row = tl.program_id(0)
    req = row // num_drafts
    step = row % num_drafts
    sp = tl.arange(0, BLOCK_SPLITS)
    smask = sp < n_splits
    src = split_ptr + row.to(tl.int64) * stride_split_row + 2 * sp
    masses = tl.load(src, mask=smask, other=0.0)
    bads = tl.load(src + 1, mask=smask, other=0.0)
    mass_local = tl.sum(masses, 0)
    bad_local = tl.where(tl.sum(bads, 0) > 0.0, 1.0, 0.0)

    if EXCHANGE:
        received = _exchange_pack4(
            mc, local, epochs, 8 + step, rank, mass_local, bad_local, 0.0, 0.0
        )
        idx = tl.arange(0, 64)
        tl.store(out_ptr + (idx // 4) * 16 + 2 * step + idx % 4, received, idx % 4 < 2)
        if step == 6:
            tl.store(out_ptr + (idx // 4) * 16 + 14 + idx % 4, 0.0, idx % 4 < 2)
    else:
        dst = out_ptr + req.to(tl.int64) * stride_out_row
        tl.store(dst + 2 * step, mass_local)
        tl.store(dst + 2 * step + 1, bad_local)
        if step == num_drafts - 1:
            if 2 * num_drafts < padded_width:
                zero_f32 = tl.full([], 0.0, tl.float32)
                tl.store(dst + 2 * num_drafts, zero_f32)
                tl.store(dst + 2 * num_drafts + 1, zero_f32)


@triton.jit(
    do_not_specialize=[
        "stride_all_res",
        "stride_w_req",
        "tp_size",
        "num_drafts",
        "padded_width",
    ]
)
def _tp_block_verify_accept_kernel(
    all_res_ptr,
    stride_all_res,
    w_ptr,
    stride_w_req,
    seed_ptr,
    offset_ptr,
    accepted_len_ptr,
    emit_scale_ptr,
    emit_sub_q_ptr,
    tp_size,
    num_drafts,
    padded_width,
    BLOCK_W: tl.constexpr,
):
    # Pass 2c: reduce per-rank residual masses and validity flags, compute exact block
    # acceptance thresholds h_0..h_{K-1}, evaluate deterministic counter_uniforms, and
    # publish accepted_len L in [0, K] plus the emitted-row residual parameters.
    req = tl.program_id(0)
    ranks = tl.arange(0, BLOCK_W)
    rmask = ranks < tp_size
    base = all_res_ptr + req.to(tl.int64) * stride_all_res
    w_row = w_ptr + req.to(tl.int64) * stride_w_req

    seed = tl.load(seed_ptr + req).to(tl.int64)
    offset = tl.load(offset_ptr + req).to(tl.int64)
    key = _counter_uniform_key(seed, offset)

    m0_r = tl.load(base + ranks * padded_width, mask=rmask, other=0.0)
    b0_r = tl.load(base + ranks * padded_width + 1, mask=rmask, other=0.0)
    chosen_mass = tl.sum(m0_r.to(tl.float64), 0)
    chosen_valid = tl.sum(b0_r, 0) == 0.0
    acc_len = tl.full([], 0, tl.int32)

    for k in range(1, num_drafts):
        j = k - 1
        mk_r = tl.load(base + ranks * padded_width + 2 * k, mask=rmask, other=0.0)
        bk_r = tl.load(base + ranks * padded_width + 2 * k + 1, mask=rmask, other=0.0)
        mass_k = tl.sum(mk_r.to(tl.float64), 0)
        valid_k = tl.sum(bk_r, 0) == 0.0
        w_j = tl.load(w_row + j).to(tl.float64)
        denom = mass_k + (1.0 - w_j)
        h_j = tl.where(
            valid_k & (denom > 0.0),
            mass_k / denom,
            tl.where(valid_k & (denom == 0.0), 1.0, 0.0),
        )
        u_j = _counter_uniform_draw(key, tl.full([], 0, tl.int64) + j)
        passed = u_j <= h_j
        acc_len = tl.where(passed, k, acc_len)
        chosen_mass = tl.where(passed, mass_k, chosen_mass)
        chosen_valid = tl.where(passed, valid_k, chosen_valid)

    w_last = tl.load(w_row + (num_drafts - 1)).to(tl.float64)
    u_last = _counter_uniform_draw(key, tl.full([], 0, tl.int64) + (num_drafts - 1))
    passed_last = u_last <= w_last
    acc_len = tl.where(passed_last, num_drafts, acc_len)

    is_bonus = acc_len == num_drafts
    usable = (~is_bonus) & chosen_valid & (chosen_mass > 0.0)
    has_prev = usable & (acc_len > 0)
    prev_idx = tl.where(has_prev, acc_len - 1, 0)
    w_prev = tl.load(w_row + prev_idx, mask=has_prev, other=1.0).to(tl.float32)
    emit_scale = tl.where(usable, w_prev, 1.0)
    emit_sub_q = tl.where(usable, 1, 0)

    tl.store(accepted_len_ptr + req, acc_len)
    tl.store(emit_scale_ptr + req, emit_scale)
    tl.store(emit_sub_q_ptr + req, emit_sub_q)


@triton.jit(
    do_not_specialize=[
        "stride_stats",
        "draft_stride",
        "w_stride",
        "width",
        "vocab",
        "tp_size",
        "num_drafts",
    ]
)
def _tp_block_verify_target_eight_positions(
    stats,
    stride_stats,
    drafts,
    draft_stride,
    temperatures,
    threshold,
    norm,
    weights,
    w_stride,
    width,
    vocab,
    tp_size,
    num_drafts,
    BLOCK_W: tl.constexpr,
):
    req = tl.program_id(0)
    # Reduce ranks across independent positions, then preserve the ordered FP64 prefix.
    positions = tl.arange(0, 8)
    ranks = tl.arange(0, BLOCK_W)
    addr = stats + (req.to(tl.int64) * 8 + positions[:, None]) * stride_stats + 4 * ranks[None, :]
    s0 = tl.load(addr)
    s1 = tl.load(addr + 1)
    greedy = tl.load(temperatures + req).to(tl.float32) <= threshold
    if greedy:
        max_logit, arg = tl.reduce((s0, s1.to(tl.int32)), 1, argmax_combine)
        normalizer = arg.to(tl.float32)
    else:
        max_logit = tl.max(s0, 1)
        scale = tl.exp(tl.where(s0 == -float("inf"), -float("inf"), s0 - max_logit[:, None]))
        normalizer = tl.sum(s1.to(tl.float64) * scale.to(tl.float64), 1).to(tl.float32)
    row = req.to(tl.int64) * 8 + positions
    tl.store(norm + row * 2, max_logit)
    tl.store(norm + row * 2 + 1, normalizer)
    d = tl.load(drafts + req.to(tl.int64) * draft_stride + positions, positions < 7, other=0).to(
        tl.int32
    )
    d = tl.minimum(tl.maximum(d, 0), vocab - 1)
    owner = d // width
    chosen = stats + row * stride_stats + owner.to(tl.int64) * 4
    q = tl.load(chosen + 3)
    if greedy:
        probability = tl.where(d == normalizer.to(tl.int32), 1.0, 0.0)
    else:
        scaled = tl.load(chosen + 2)
        probability = tl.where(
            (scaled > -float("inf")) & (normalizer > 0.0),
            tl.exp(scaled - max_logit) / normalizer,
            0.0,
        )
    valid = (q > 0.0) & (probability > 0.0) & (q == q) & (probability == probability)
    safe_p = tl.where(valid, probability, 0.0).to(tl.float64)
    safe_q = tl.where(valid, q, 1.0).to(tl.float64)
    cumulative = tl.full((), 1.0, tl.float64)
    for i in tl.static_range(7):
        p_i = tl.sum(tl.where(positions == i, safe_p, 0.0), 0)
        q_i = tl.sum(tl.where(positions == i, safe_q, 0.0), 0)
        value = tl.minimum((cumulative * p_i) / q_i, 1.0)
        cumulative = tl.where(value == value, value, 0.0)
        tl.store(weights + req.to(tl.int64) * w_stride + i, cumulative.to(tl.float32))


@triton.jit(
    do_not_specialize=[
        "stride_stats",
        "w_stride",
        "tp_size",
        "num_drafts",
        "padded",
    ]
)
def _tp_block_verify_accept_eight_positions(
    stats,
    stride_stats,
    w,
    w_stride,
    seeds,
    offsets,
    length,
    scales,
    subtract,
    tp_size,
    num_drafts,
    padded,
    BLOCK_W: tl.constexpr,
):
    req = tl.program_id(0)
    k = tl.arange(0, 8)
    ranks = tl.arange(0, BLOCK_W)
    base = stats + req.to(tl.int64) * stride_stats + ranks[None, :] * padded + 2 * k[:, None]
    masses = tl.sum(tl.load(base, mask=k[:, None] < 7, other=0.0).to(tl.float64), 1)
    ok = tl.sum(tl.load(base + 1, mask=k[:, None] < 7, other=0.0), 1) == 0.0
    key = _counter_uniform_key(
        tl.load(seeds + req).to(tl.int64), tl.load(offsets + req).to(tl.int64)
    )
    j = tl.maximum(k - 1, 0)
    prev = tl.load(w + req.to(tl.int64) * w_stride + j).to(tl.float64)
    denom = masses + (1.0 - prev)
    threshold = tl.where(
        ok & (denom > 0.0), masses / denom, tl.where(ok & (denom == 0.0), 1.0, 0.0)
    )
    u = _counter_uniform_draw(key, j.to(tl.int64))
    passed = (k > 0) & (u <= tl.where(k == 7, prev, threshold))
    # The serial verifier keeps the largest position whose deterministic draw passed.
    chosen = tl.max(tl.where(passed, k, 0), 0)
    mass = tl.sum(tl.where(k == chosen, masses, 0.0), 0)
    valid = tl.max(tl.where(k == chosen, ok.to(tl.int32), 0), 0) != 0
    usable = (chosen != 7) & valid & (mass > 0.0)
    has_prev = usable & (chosen > 0)
    scale = tl.load(
        w + req.to(tl.int64) * w_stride + tl.maximum(chosen - 1, 0), mask=has_prev, other=1.0
    )
    tl.store(length + req, chosen)
    tl.store(scales + req, tl.where(usable, scale, 1.0))
    tl.store(subtract + req, usable.to(tl.int32))


@triton.jit(
    do_not_specialize=[
        "stride_logits_req",
        "stride_logits_step",
        "stride_q_slot",
        "stride_q_step",
        "stride_out_row",
        "n_cols",
        "col_base",
        "chunk",
        "num_drafts",
    ]
)
def _tp_block_verify_emit_local_kernel(
    logits_ptr,
    stride_logits_req,
    stride_logits_step,
    q_ptr,
    stride_q_slot,
    stride_q_step,
    slots_ptr,
    temp_ptr,
    greedy_threshold,
    norm_ptr,
    seed_ptr,
    offset_ptr,
    accepted_len_ptr,
    emit_scale_ptr,
    emit_sub_q_ptr,
    out_ptr,
    stride_out_row,
    n_cols,
    col_base,
    chunk,
    num_drafts,
    HAS_SLOTS: tl.constexpr,
    DIRECT_PACK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Pass 3a: draw the emitted / bonus token from row L = accepted_len[req] via 64-bit Philox
    # Gumbel-max over log(weight_shard), where weight = max(w_{L-1} p_L - q_L, 0) when emit_sub_q
    # is set and weight = p_L otherwise. Greedy rows take deterministic global_argmax.
    GROUPS: tl.constexpr = BLOCK_V // 2
    req = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 2)

    acc_len = tl.load(accepted_len_ptr + req).to(tl.int32)
    emit_scale = tl.load(emit_scale_ptr + req).to(tl.float32)
    emit_sub_q = tl.load(emit_sub_q_ptr + req).to(tl.int32) != 0

    temperature = tl.load(temp_ptr + req).to(tl.float32)
    is_greedy = temperature <= greedy_threshold
    inv_t = 1.0 / tl.where(is_greedy, 1.0, temperature)

    seed = tl.load(seed_ptr + req).to(tl.int64)
    offset = tl.load(offset_ptr + req).to(tl.int64)
    c1 = tl.full([GROUPS], 0, tl.uint32) + (offset & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full([GROUPS], 0, tl.uint32) + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c3 = tl.full([GROUPS], 0, tl.uint32)

    norm_row = norm_ptr + (req.to(tl.int64) * (num_drafts + 1) + acc_len.to(tl.int64)) * 2
    stat0 = tl.load(norm_row)
    stat1 = tl.load(norm_row + 1)
    global_argmax = stat1.to(tl.int32)
    inv_sum = tl.where(stat1 > 0.0, 1.0 / stat1, 0.0)

    logits_row = (
        logits_ptr
        + req.to(tl.int64) * stride_logits_req
        + acc_len.to(tl.int64) * stride_logits_step
    )
    q_step = tl.minimum(acc_len, num_drafts - 1)
    if HAS_SLOTS:
        slot = tl.load(slots_ptr + req).to(tl.int64)
    else:
        slot = req.to(tl.int64)
    q_row = q_ptr + slot * stride_q_slot + q_step.to(tl.int64) * stride_q_step

    best_val = tl.full([GROUPS, 2], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 2], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 2 + offs_l[None, :]
        mask = cols < hi
        if is_greedy:
            is_arg = (col_base + cols) == global_argmax
            scores = tl.where(mask & is_arg, 0.0, float("-inf"))
        else:
            x = tl.load(logits_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
            s = tl.where(mask, x * inv_t, float("-inf"))
            if emit_sub_q:
                p = tl.where(s > float("-inf"), tl.exp(s - stat0) * inv_sum, 0.0)
                q = tl.load(q_row + cols, mask=mask, other=0.0).to(tl.float32)
                w_tok = tl.maximum(emit_scale * p - q, 0.0)
                log_w_tok = tl.where(mask & (w_tok > 0.0), tl.log(w_tok), float("-inf"))
            else:
                log_w_tok = tl.where(s > float("-inf"), s - stat0, float("-inf"))
            counter = ((col_base + start) // 2 + offs_g).to(tl.uint32)
            r0, r1, r2, r3 = tl.philox(seed, counter, c1, c2, c3)
            noise = tl.join(_gumbel_fine(r0, r1), _gumbel_fine(r2, r3))
            scores = tl.where(log_w_tok > float("-inf"), log_w_tok + noise, float("-inf"))
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = argmax_combine(best_val, best_idx, scores, idx)

    best_val, best_idx = tl.reduce((best_val, best_idx), 1, argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, argmax_combine)
    gidx = tl.where(idx == _INT32_MAX, _EMPTY_INDEX, col_base + idx).to(tl.float32)

    if DIRECT_PACK:
        zero_f32 = tl.full([], 0.0, tl.float32)
        dst = out_ptr + req.to(tl.int64) * stride_out_row
        tl.store(dst, val)
        tl.store(dst + 1, gidx)
        tl.store(dst + 2, zero_f32)
        tl.store(dst + 3, zero_f32)
    else:
        dst = out_ptr + req.to(tl.int64) * stride_out_row + 2 * split
        tl.store(dst, val)
        tl.store(dst + 1, gidx)


@triton.jit(do_not_specialize=["stride_split_row", "stride_out_row", "n_splits"])
def _tp_block_verify_emit_pack_kernel(
    split_ptr,
    stride_split_row,
    out_ptr,
    stride_out_row,
    n_splits,
    BLOCK_SPLITS: tl.constexpr,
    mc,
    local,
    epochs,
    rank,
    EXCHANGE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # Pass 3b (when splits > 1): merge local splits into one 4-float TP all-gather row.
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    req = tl.program_id(0)
    sp = tl.arange(0, BLOCK_SPLITS)
    smask = sp < n_splits
    src = split_ptr + req.to(tl.int64) * stride_split_row + 2 * sp
    vals = tl.load(src, mask=smask, other=float("-inf"))
    gidx = tl.load(src + 1, mask=smask, other=0.0).to(tl.int32)
    gidx = tl.where(smask, gidx, _INT32_MAX)
    best_val, best_gidx = tl.reduce((vals, gidx), 0, argmax_combine)
    zero_f32 = tl.full([], 0.0, tl.float32)
    if EXCHANGE:
        received = _exchange_pack4(
            mc, local, epochs, 15, rank, best_val, best_gidx.to(tl.float32), zero_f32, zero_f32
        )
        idx = tl.arange(0, 64)
        tl.store(out_ptr + idx, received)
    else:
        dst = out_ptr + req.to(tl.int64) * stride_out_row
        tl.store(dst, best_val)
        tl.store(dst + 1, best_gidx.to(tl.float32))
        tl.store(dst + 2, zero_f32)
        tl.store(dst + 3, zero_f32)


@triton.jit(
    do_not_specialize=[
        "stride_all_emit",
        "stride_draft_req",
        "stride_acc_req",
        "tp_size",
        "num_drafts",
        "vocab",
    ]
)
def _tp_block_verify_emit_reduce_kernel(
    all_emit_ptr,
    stride_all_emit,
    draft_ptr,
    stride_draft_req,
    accepted_len_ptr,
    accepted_tokens_ptr,
    stride_acc_req,
    num_accepted_ptr,
    tp_size,
    num_drafts,
    vocab,
    BLOCK_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # Pass 3c: reduce global Gumbel-max winner across tp_size ranks and populate
    # accepted_tokens [B, K + 1] and num_accepted_tokens [B].
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    req = tl.program_id(0)
    ranks = tl.arange(0, BLOCK_W)
    rmask = ranks < tp_size
    base = all_emit_ptr + req.to(tl.int64) * stride_all_emit
    vals = tl.load(base + ranks * 4, mask=rmask, other=float("-inf"))
    gidx = tl.load(base + ranks * 4 + 1, mask=rmask, other=0.0).to(tl.int32)
    gidx = tl.where(rmask, gidx, _INT32_MAX)
    _, emitted = tl.reduce((vals, gidx), 0, argmax_combine)
    emitted = tl.where((emitted >= 0) & (emitted < vocab), emitted, 0)

    acc_len = tl.load(accepted_len_ptr + req).to(tl.int32)
    out_row = accepted_tokens_ptr + req.to(tl.int64) * stride_acc_req
    draft_row = draft_ptr + req.to(tl.int64) * stride_draft_req

    for pos in range(num_drafts + 1):
        is_draft = pos < acc_len
        is_emit = pos == acc_len
        draft_idx = tl.where(pos < num_drafts, pos, 0)
        d_tok = tl.load(draft_row + draft_idx, mask=pos < num_drafts, other=-1).to(tl.int32)
        tok = tl.where(is_draft, d_tok, tl.where(is_emit, emitted, -1))
        tl.store(out_row + pos, tok)

    tl.store(num_accepted_ptr + req, acc_len + 1)


def tp_dspark_block_verify(
    local_target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    local_draft_probs: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    slots: Optional[torch.Tensor] = None,
    *,
    tp_size: int,
    tp_rank: int,
    allgather_stats_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    parallel_positions: bool = False,
    exchange: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vocab-sharded block verification (Sun et al., 2024 Algorithm 2) over plain TP shards.

    Args:
        local_target_logits: ``[B, K + 1, shard]`` this rank's target logits shard
            (BF16 or FP32, unit vocab stride).
        draft_tokens: ``[B, K]`` int32 global draft token ids.
        local_draft_probs: ``[num_slots, >= K, >= shard]`` (when ``slots`` is given) or
            ``[B, >= K, >= shard]`` (when ``slots`` is None) FP32 draft proposal shard with unit
            vocab stride.
        temperatures: ``[B]`` float32 per-request temperatures.
        seeds: ``[B]`` int64 acceptance-slot Philox seeds.
        offsets: ``[B]`` int64 acceptance-slot Philox offsets.
        slots: optional ``[B]`` slot indices into ``local_draft_probs``.
        tp_size: TP group size (>= 1).
        tp_rank: this rank's index in ``[0, tp_size)``.
        allgather_stats_fn: gathers ``[rows, width]`` FP32 (``width % 4 == 0``) along dim -1 into
            ``[rows, tp_size * width]`` FP32 (required when ``tp_size > 1``).
        greedy_threshold: temperatures at or below this value use exact one-hot argmax target
            distributions.

    Returns:
        ``(accepted_tokens [B, K + 1] int32, num_accepted_tokens [B] int32)``, identical on every
        rank and matching ``block_verification.block_verify``.
    """
    num_reqs, num_steps, shard_width = local_target_logits.shape
    num_drafts = num_steps - 1
    vocab = shard_width * tp_size
    col_base = tp_rank * shard_width
    device = local_target_logits.device

    use_exchange = exchange is not None
    mc, local, epochs = exchange if use_exchange else (0, 0, slots if slots is not None else seeds)
    accepted_tokens = torch.empty((num_reqs, num_steps), dtype=torch.int32, device=device)
    num_accepted_tokens = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    if num_reqs == 0:
        return accepted_tokens, num_accepted_tokens

    assert num_drafts >= 1, "block verification requires at least one draft position"
    assert draft_tokens.shape == (num_reqs, num_drafts)
    assert vocab < _MAX_VOCAB and local_target_logits.stride(-1) == 1
    assert shard_width % 2 == 0 and col_base % 2 == 0
    assert local_draft_probs.dtype == torch.float32 and local_draft_probs.stride(-1) == 1
    assert local_draft_probs.shape[1] >= num_drafts and local_draft_probs.shape[2] >= shard_width
    if tp_size > 1:
        assert allgather_stats_fn is not None

    if draft_tokens.dtype != torch.int32 or draft_tokens.stride(-1) != 1:
        draft_tokens = draft_tokens.to(torch.int32).contiguous()

    has_slots = slots is not None
    slots_arg = slots if has_slots else draft_tokens
    block_w = max(2, triton.next_power_of_2(tp_size))

    # --- Pass 1: target softmax normalizers + s_j(d_j) / q_j(d_j) + capped running ratios w ---
    total_target_rows = num_reqs * num_steps
    splits_p1, chunk_p1 = tp_block_verify_splits(total_target_rows, shard_width)
    rank_target_stats = torch.empty((total_target_rows, 4), dtype=torch.float32, device=device)
    exchange_target = use_exchange and splits_p1 > 1
    if exchange_target:
        gathered_target = torch.empty((8, 64), device=device, dtype=torch.float32)
    if splits_p1 == 1:
        _tp_block_verify_target_local_kernel[(total_target_rows, 1)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            rank_target_stats,
            rank_target_stats.stride(0),
            shard_width,
            vocab,
            col_base,
            chunk_p1,
            num_drafts,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=True,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
    else:
        split_target_stats = torch.empty(
            (total_target_rows, 2 * splits_p1), dtype=torch.float32, device=device
        )
        _tp_block_verify_target_local_kernel[(total_target_rows, splits_p1)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            split_target_stats,
            split_target_stats.stride(0),
            shard_width,
            vocab,
            col_base,
            chunk_p1,
            num_drafts,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=False,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
        _tp_block_verify_target_pack_kernel[(total_target_rows,)](
            split_target_stats,
            split_target_stats.stride(0),
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            gathered_target if exchange_target else rank_target_stats,
            rank_target_stats.stride(0),
            splits_p1,
            shard_width,
            vocab,
            col_base,
            num_drafts,
            HAS_SLOTS=has_slots,
            mc=mc,
            local=local,
            epochs=epochs,
            rank=tp_rank,
            EXCHANGE=exchange_target,
            BLOCK_SPLITS=max(2, triton.next_power_of_2(splits_p1)),
            num_warps=4,
        )

    all_target_stats = (
        gathered_target
        if exchange_target
        else rank_target_stats
        if tp_size == 1
        else allgather_stats_fn(rank_target_stats)
    )
    if all_target_stats.stride(-1) != 1:
        all_target_stats = all_target_stats.contiguous()

    norm = torch.empty((total_target_rows, 2), dtype=torch.float32, device=device)
    w = torch.empty((num_reqs, num_drafts), dtype=torch.float32, device=device)
    use_parallel_positions = (
        parallel_positions and num_reqs == 1 and num_drafts == 7 and tp_size == 16
    )
    target_reduce = (
        _tp_block_verify_target_eight_positions
        if use_parallel_positions
        else _tp_block_verify_target_reduce_kernel
    )
    target_reduce[(num_reqs,)](
        all_target_stats,
        all_target_stats.stride(0),
        draft_tokens,
        draft_tokens.stride(0),
        temperatures,
        float(greedy_threshold),
        norm,
        w,
        w.stride(0),
        shard_width,
        vocab,
        tp_size,
        num_drafts,
        BLOCK_W=block_w,
        num_warps=4,
    )

    if (
        use_parallel_positions
        and use_exchange
        and epochs.numel() >= 24
        and slots is not None
        and slots.dtype in (torch.int32, torch.int64)
        and shard_width == 10240
        and local_target_logits.dtype in (torch.float32, torch.bfloat16)
        and temperatures.dtype == torch.float32
        and seeds.dtype == offsets.dtype == torch.int64
        and get_env_enable_pdl()
    ):
        from .block_verify_draw import finish_block_verify

        finish_block_verify(
            local_target_logits,
            draft_tokens,
            local_draft_probs,
            temperatures,
            seeds,
            offsets,
            slots,
            norm,
            w,
            tp_rank,
            greedy_threshold,
            mc,
            local,
            epochs,
            accepted_tokens,
            num_accepted_tokens,
        )
        return accepted_tokens, num_accepted_tokens

    # --- Pass 2: parallel residual masses across all K positions + acceptance decision ---
    total_draft_rows = num_reqs * num_drafts
    padded_res_width = _pad4(2 * num_drafts)
    splits_p2, chunk_p2 = tp_block_verify_splits(total_draft_rows, shard_width)
    rank_res_stats = torch.empty((num_reqs, padded_res_width), dtype=torch.float32, device=device)
    exchange_residual = use_exchange and splits_p2 > 1
    if exchange_residual:
        gathered_residual = torch.empty((1, 256), device=device, dtype=torch.float32)
    if splits_p2 == 1:
        _tp_block_verify_residual_local_kernel[(total_draft_rows, 1)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            norm,
            w,
            w.stride(0),
            rank_res_stats,
            rank_res_stats.stride(0),
            shard_width,
            col_base,
            chunk_p2,
            num_drafts,
            padded_res_width,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=True,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
    else:
        split_res_stats = torch.empty(
            (total_draft_rows, 2 * splits_p2), dtype=torch.float32, device=device
        )
        _tp_block_verify_residual_local_kernel[(total_draft_rows, splits_p2)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            norm,
            w,
            w.stride(0),
            split_res_stats,
            split_res_stats.stride(0),
            shard_width,
            col_base,
            chunk_p2,
            num_drafts,
            padded_res_width,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=False,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
        )
        _tp_block_verify_residual_pack_kernel[(total_draft_rows,)](
            split_res_stats,
            split_res_stats.stride(0),
            gathered_residual if exchange_residual else rank_res_stats,
            rank_res_stats.stride(0),
            splits_p2,
            num_drafts,
            padded_res_width,
            mc=mc,
            local=local,
            epochs=epochs,
            rank=tp_rank,
            EXCHANGE=exchange_residual,
            BLOCK_SPLITS=max(2, triton.next_power_of_2(splits_p2)),
            num_warps=4,
        )

    all_res_stats = (
        gathered_residual
        if exchange_residual
        else rank_res_stats
        if tp_size == 1
        else allgather_stats_fn(rank_res_stats)
    )
    if all_res_stats.stride(-1) != 1:
        all_res_stats = all_res_stats.contiguous()

    accepted_len = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    emit_scale = torch.empty((num_reqs,), dtype=torch.float32, device=device)
    emit_sub_q = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    accept = (
        _tp_block_verify_accept_eight_positions
        if use_parallel_positions
        else _tp_block_verify_accept_kernel
    )
    accept[(num_reqs,)](
        all_res_stats,
        all_res_stats.stride(0),
        w,
        w.stride(0),
        seeds,
        offsets,
        accepted_len,
        emit_scale,
        emit_sub_q,
        tp_size,
        num_drafts,
        padded_res_width,
        BLOCK_W=block_w,
        num_warps=4,
    )

    # --- Pass 3: emitted / bonus token draw on row L via 64-bit Philox Gumbel-max ---
    splits_p3, chunk_p3 = tp_block_verify_splits(num_reqs, shard_width)
    # The reductions on either side of the final all-gather can release their successor
    # before they read the preceding grid's summary.
    emit_pdl = (
        tp_size == 8
        and shard_width == 20_480
        and num_drafts == 5
        and num_reqs <= 9
        and get_env_enable_pdl()
        and torch.cuda.get_device_capability(device) == (10, 3)
    )
    rank_emit_stats = torch.empty((num_reqs, 4), dtype=torch.float32, device=device)
    exchange_emit = use_exchange and splits_p3 > 1
    if exchange_emit:
        gathered_emit = torch.empty((1, 64), device=device, dtype=torch.float32)
    if splits_p3 == 1:
        _tp_block_verify_emit_local_kernel[(num_reqs, 1)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            norm,
            seeds,
            offsets,
            accepted_len,
            emit_scale,
            emit_sub_q,
            rank_emit_stats,
            rank_emit_stats.stride(0),
            shard_width,
            col_base,
            chunk_p3,
            num_drafts,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=True,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            maxnreg=80,
        )
    else:
        split_emit_stats = torch.empty(
            (num_reqs, 2 * splits_p3), dtype=torch.float32, device=device
        )
        _tp_block_verify_emit_local_kernel[(num_reqs, splits_p3)](
            local_target_logits,
            local_target_logits.stride(0),
            local_target_logits.stride(1),
            local_draft_probs,
            local_draft_probs.stride(0),
            local_draft_probs.stride(1),
            slots_arg,
            temperatures,
            float(greedy_threshold),
            norm,
            seeds,
            offsets,
            accepted_len,
            emit_scale,
            emit_sub_q,
            split_emit_stats,
            split_emit_stats.stride(0),
            shard_width,
            col_base,
            chunk_p3,
            num_drafts,
            HAS_SLOTS=has_slots,
            DIRECT_PACK=False,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            maxnreg=80,
        )
        _tp_block_verify_emit_pack_kernel[(num_reqs,)](
            split_emit_stats,
            split_emit_stats.stride(0),
            gathered_emit if exchange_emit else rank_emit_stats,
            rank_emit_stats.stride(0),
            splits_p3,
            mc=mc,
            local=local,
            epochs=epochs,
            rank=tp_rank,
            EXCHANGE=exchange_emit,
            BLOCK_SPLITS=max(2, triton.next_power_of_2(splits_p3)),
            USE_PDL=emit_pdl,
            launch_pdl=emit_pdl,
            num_warps=4,
        )

    all_emit_stats = (
        gathered_emit
        if exchange_emit
        else rank_emit_stats
        if tp_size == 1
        else allgather_stats_fn(rank_emit_stats)
    )
    if all_emit_stats.stride(-1) != 1:
        all_emit_stats = all_emit_stats.contiguous()

    _tp_block_verify_emit_reduce_kernel[(num_reqs,)](
        all_emit_stats,
        all_emit_stats.stride(0),
        draft_tokens,
        draft_tokens.stride(0),
        accepted_len,
        accepted_tokens,
        accepted_tokens.stride(0),
        num_accepted_tokens,
        tp_size,
        num_drafts,
        vocab,
        BLOCK_W=block_w,
        USE_PDL=emit_pdl,
        launch_pdl=emit_pdl,
        num_warps=4,
    )

    return accepted_tokens, num_accepted_tokens
