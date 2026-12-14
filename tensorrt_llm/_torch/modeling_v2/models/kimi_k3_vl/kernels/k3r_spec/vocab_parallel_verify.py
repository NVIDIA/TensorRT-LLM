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
"""Vocab-parallel block verification of shared-noise DSpark drafts.

Block verification (Sun et al., 2024, https://arxiv.org/abs/2403.10444, Algorithm 2; the dense
reference is ``tensorrt_llm/_torch/speculative/block_verification.py``) over a vocab-sharded target
head and a vocab-sharded Markov draft head. No logits row is gathered: every rank reduces its own
shard, two small exchanges carry the partial results, and every rank takes the same decisions from
the same exchanged numbers.

Drafts
------
With shared-noise drafting the Markov chain takes ``d_j = argmax(s_j / T + g_j)`` at block
position ``j``: a Gumbel-max draw, i.e. an exact sample of ``q_j = softmax(s_j / T)``, where ``s_j``
are the chain's FP32 scores (the BF16 bias of the previous token added to the block logits) and
``g_j`` is Gumbel noise from Philox slot ``j`` of the verifying step's window. The chain stores the
scores of every request it drafts (:class:`BlockVerifier` ``scores``), with the drafts and a tag: the
Philox window and seed the verifying step will sample with (:meth:`BlockVerifier.record`). A step
verifies a request with block verification when its window and seed match a tag, the stored drafts
equal the drafts it verifies and its temperature is above the greedy threshold; otherwise with the
plain match (accept while the target's sample equals the draft). Both rules are exact, and which one
applies depends only on state fixed before the step draws any random number.

Random streams (slots of the request's window, ``slot_span`` offsets apart; the target sampler keys
its noise on (seed, offset) alone, see ``_local_sample_kernel``):

* slot ``j < K``: target row ``j``'s Gumbel-max draw; the drafts used the same noise;
* slot ``K``: target row ``K``'s draw, the bonus token;
* slot ``K + 1 + j``: the Gumbel noise of the residual draw at position ``j``;
* slot ``2 K + 1``: the acceptance uniforms ``u_j`` (Philox counter ``j``).

These are ``SpecMetadata``'s target slots, ``rng_draft_slot(j)`` and ``rng_accept_slot`` of a
``2 K + 2``-slot window. The verification draws (slots ``K .. 2 K + 1``) never share a slot with the
drafts (slots ``0 .. K - 1``), so the drafts are independent of every verification draw.

Block verification of one request, positions ``j = 0 .. K - 1`` (``p_j`` target rows, ``p_K`` the
bonus row, ``q_j`` the draft distributions):

* ``w_j = min(1, w_{j-1} p_j(d_j) / q_j(d_j))``, ``w_{-1} = 1`` (a draft with ``q_j(d_j) = 0`` or a
  non-finite ratio gives 0);
* residual ``res_j = max(w_{j-1} p_j - q_j, 0)``, mass ``M_j``;
* ``h_j = M_{j+1} / (M_{j+1} + 1 - w_j)`` (1 if the denominator is 0; 0 if ``q_{j+1}`` is not a
  distribution) for ``j < K - 1``, ``h_{K-1} = w_{K-1}``;
* ``L`` = the largest ``j + 1`` with ``u_j <= h_j``, else 0;
* emitted token: the bonus draw of row ``K`` if ``L = K``, else a draw from ``res_L / M_L`` (from
  ``p_L`` when ``M_L = 0`` or ``q_L`` is not a distribution, a probability-zero event in exact
  arithmetic).

Pipeline (all launches have shapes fixed by the batch, nothing synchronizes with the host):

1. :func:`_bv_local_kernel` per (target row, column split): the target row's Gumbel-max pair (the
   plain sampler's arithmetic), the max / sum-exp of ``logits / T`` and of ``s / T``, and both at the
   draft token when this split owns it. Exchange 1.
2. :func:`_bv_residual_kernel` per (draft position, column split): from exchange 1 the normalizers and
   ``w_{j-1}``; the split's residual mass, the Gumbel-max of ``log res_j`` and of ``logits / T`` (the
   fallback) with the residual slot's noise. The first split also stores ``(lse_p, lse_q, log w_j)``
   and the request's verdict (stored entry or plain match) for the acceptance kernel. Exchange 2.
3. :func:`_bv_accept_kernel` (one program): the target tokens, ``h``, ``u``, ``L``, the emitted
   tokens and the per-step bookkeeping of the fused select / accept kernel (KDA replay record, KV
   rewind), and the tags are cleared (a stored entry serves one verification).

Reductions over the exchanged slots run in fixed order inside one kernel, so every rank computes the
same bits.
"""

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

# The switch is this tree's (one name, one parser): ``TLLM_SPEC_BLOCK_VERIFY=1`` turns block
# verification on here exactly where it turns it on for this tree's own samplers.
from tensorrt_llm._torch.speculative.fast_block_verification import (
    BLOCK_VERIFY_ENV_VAR as ENV_BLOCK_VERIFY,
)
from tensorrt_llm._torch.speculative.fast_block_verification import block_verify_enabled

from .vocab_parallel import (
    _INT32_MAX,
    _LOCAL_BLOCK_V,
    _TARGET_PROGRAMS,
    _argmax_combine,
    _argmax_pairs,
    _global_index,
    _gumbel_group_noise,
)

#: Floats per (row, slot) of both exchanges.
PAYLOAD = 8
#: Column splits per rank at most: keeps each exchange row at 8 x tp x 2 floats.
MAX_SPLITS = 2
#: Floats per (request, position) of the statistics the residual kernel hands the accept kernel.
STATS = 4


def rng_slots(draft_len: int) -> tuple[int, int, int]:
    """``(first residual slot, acceptance slot, slots per window)`` for ``draft_len`` drafts."""
    return draft_len + 1, 2 * draft_len + 1, 2 * draft_len + 2


# ---------------------------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------------------------


@triton.jit
def _scaled_exp(x, m):
    # exp(x - m); 0 where x is -inf (also when m is -inf, then x is too).
    return tl.where(x == float("-inf"), 0.0, tl.exp(x - m))


@triton.jit
def _lse_update(m, s, z):
    # Elementwise running max / sum-exp: s * exp(m - m') + exp(z - m').
    m_new = tl.maximum(m, z)
    s_new = s * _scaled_exp(m, m_new) + _scaled_exp(z, m_new)
    return m_new, s_new


@triton.jit
def _lse_finish(m, s):
    # One (max, sum-exp) of an elementwise [GROUPS, 4] accumulator.
    m_all = tl.max(tl.max(m, 1), 0)
    s_all = tl.sum(tl.sum(s * _scaled_exp(m, m_all), 1), 0)
    return m_all, s_all


@triton.jit
def _request_state(
    r,
    d_ptr,
    stride_d,
    sd_ptr,
    tag_off_ptr,
    tag_seed_ptr,
    req_temp_ptr,
    req_seed_ptr,
    req_off_ptr,
    vocab,
    greedy_threshold,
    K: tl.constexpr,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # (stored row, block-verified) of request r: the stored entry whose tag is the request's
    # (window, seed), when its drafts are the verified ones and the request samples.
    window = tl.load(req_off_ptr + r).to(tl.int64)
    seed = tl.load(req_seed_ptr + r).to(tl.int64)
    temperature = tl.load(req_temp_ptr + r).to(tl.float32)
    gi = tl.arange(0, BLOCK_G)
    gm = gi < G
    t_off = tl.load(tag_off_ptr + gi, mask=gm, other=-1)
    t_seed = tl.load(tag_seed_ptr + gi, mask=gm, other=-1)
    hit = gm & (t_off == window) & (t_seed == seed) & (window >= 0)
    g = tl.min(tl.where(hit, gi, BLOCK_G), axis=0)
    found = g < G
    g = tl.where(found, g, 0)
    ks = tl.arange(0, BLOCK_K)
    km = ks < K
    dv = tl.load(d_ptr + r.to(tl.int64) * stride_d + ks, mask=km, other=0).to(tl.int32)
    sv = tl.load(sd_ptr + g * K + ks, mask=km, other=0)
    bad = km & ((dv != sv) | (dv < 0) | (dv >= vocab))
    same = tl.sum(bad.to(tl.int32), axis=0) == 0
    return g, found & same & (temperature > greedy_threshold)


@triton.jit
def _row_stats(x1_ptr, stride_x1, row, d, n_slots, splits, shard, chunk, BLOCK_SLOTS: tl.constexpr):
    # (lse_p, lse_q, zp(d), zq(d)) of a target row from exchange 1; d is the row's draft token.
    slots = tl.arange(0, BLOCK_SLOTS)
    sm = slots < n_slots
    base = x1_ptr + row.to(tl.int64) * stride_x1 + slots * 8
    m_p = tl.load(base + 2, mask=sm, other=float("-inf"))
    s_p = tl.load(base + 3, mask=sm, other=0.0)
    m_q = tl.load(base + 5, mask=sm, other=float("-inf"))
    s_q = tl.load(base + 6, mask=sm, other=0.0)
    mp = tl.max(m_p, 0)
    mq = tl.max(m_q, 0)
    lse_p = mp + tl.log(tl.sum(s_p * _scaled_exp(m_p, mp), 0))
    lse_q = mq + tl.log(tl.sum(s_q * _scaled_exp(m_q, mq), 0))
    d = tl.minimum(tl.maximum(d, 0), shard * (n_slots // splits) - 1)
    owner = (d // shard) * splits + (d % shard) // chunk
    obase = x1_ptr + row.to(tl.int64) * stride_x1 + owner * 8
    zp_d = tl.load(obase + 4)
    zq_d = tl.load(obase + 7)
    return lse_p, lse_q, zp_d, zq_d


@triton.jit
def _log_ratio(lse_p, lse_q, zp_d, zq_d):
    # log p(d) - log q(d); -inf for a draft its proposal gives no mass to or a non-finite ratio.
    log_q = zq_d - lse_q
    lr = (zp_d - lse_p) - log_q
    lr = tl.where(log_q > float("-inf"), lr, float("-inf"))
    return tl.where(lr == lr, lr, float("-inf"))


@triton.jit
def _is_finite(x):
    return (x == x) & (tl.abs(x) < float("inf"))


@triton.jit
def _store_payload(
    out_ptr,
    row,
    stride_out,
    slot,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    zero_lo,
    zero_hi,
    fill,
    ZERO_WIDTH: tl.constexpr,
):
    # Eight floats at [8 slot, 8 slot + 8) of the row (+ 0.0 turns -0.0 into +0.0, the all-reduce's
    # empty marker); the program flagged `fill` zeroes the other ranks' columns (all-reduce sum ==
    # all-gather).
    base = out_ptr + row.to(tl.int64) * stride_out + slot * 8
    tl.store(base + 0, v0 + 0.0)
    tl.store(base + 1, v1 + 0.0)
    tl.store(base + 2, v2 + 0.0)
    tl.store(base + 3, v3 + 0.0)
    tl.store(base + 4, v4 + 0.0)
    tl.store(base + 5, v5 + 0.0)
    tl.store(base + 6, v6 + 0.0)
    tl.store(base + 7, v7 + 0.0)
    if ZERO_WIDTH > 0:
        if fill:
            offs = tl.arange(0, ZERO_WIDTH)
            row_base = out_ptr + row.to(tl.int64) * stride_out
            tl.store(
                row_base + offs,
                tl.zeros([ZERO_WIDTH], tl.float32),
                mask=(offs < zero_lo) | (offs >= zero_hi),
            )


# ---------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------


@triton.jit
def _bv_record_kernel(
    tokens_ptr,
    stride_tok,
    sd_ptr,
    tag_off_ptr,
    tag_seed_ptr,
    req_temp_ptr,
    req_seed_ptr,
    req_off_ptr,
    num_reqs,
    window_stride,
    greedy_threshold,
    K: tl.constexpr,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # After the chain drafted rows [0, num_reqs): their drafts and tags (next window, seed); every
    # other entry (and a greedy request's) is cleared.
    gi = tl.arange(0, BLOCK_G)
    ks = tl.arange(0, BLOCK_K)
    live = gi < num_reqs
    temperature = tl.load(req_temp_ptr + gi, mask=live, other=0.0).to(tl.float32)
    seed = tl.load(req_seed_ptr + gi, mask=live, other=-1).to(tl.int64)
    window = tl.load(req_off_ptr + gi, mask=live, other=-1).to(tl.int64)
    sampled = live & (temperature > greedy_threshold)
    tm = sampled[:, None] & (ks[None, :] < K)
    tok = tl.load(
        tokens_ptr + gi[:, None].to(tl.int64) * stride_tok + ks[None, :], mask=tm, other=0
    )
    gm = gi < G
    tl.store(
        sd_ptr + gi[:, None] * K + ks[None, :],
        tok.to(tl.int32),
        mask=gm[:, None] & (ks[None, :] < K),
    )
    tl.store(tag_off_ptr + gi, tl.where(sampled, window + window_stride, -1), mask=gm)
    tl.store(tag_seed_ptr + gi, tl.where(sampled, seed, -1), mask=gm)


@triton.jit
def _bv_local_kernel(
    x_ptr,
    stride_x,
    s_ptr,
    stride_sg,
    stride_sk,
    d_ptr,
    stride_d,
    sd_ptr,
    tag_off_ptr,
    tag_seed_ptr,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    req_temp_ptr,
    req_seed_ptr,
    req_off_ptr,
    n_cols,
    col_base,
    chunk,
    vocab,
    greedy_threshold,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    K: tl.constexpr,
    G: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One (target row, column split): the Gumbel-max pair of _local_sample_kernel (row not keyed),
    # (max, sum-exp) of logits / T and, for a block-verified request's draft rows, of s / T, and
    # both at the draft token when this split owns it.
    GROUPS: tl.constexpr = BLOCK_V // 4
    row = tl.program_id(0)
    split = tl.program_id(1)
    r = row // (K + 1)
    j = row % (K + 1)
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
    c1 = tl.full([GROUPS], 0, tl.uint32)
    c2 = c1 + (offset & 0xFFFFFFFF).to(tl.uint32)
    c3 = c1 + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    g, verified = _request_state(
        r,
        d_ptr,
        stride_d,
        sd_ptr,
        tag_off_ptr,
        tag_seed_ptr,
        req_temp_ptr,
        req_seed_ptr,
        req_off_ptr,
        vocab,
        greedy_threshold,
        K,
        G,
        BLOCK_G,
        BLOCK_K,
    )
    has_q = verified & (j < K)
    jq = tl.minimum(j, K - 1)
    s_row = s_ptr + g.to(tl.int64) * stride_sg + jq.to(tl.int64) * stride_sk
    best_val = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    best_idx = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    m_p = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    s_p = tl.zeros([GROUPS, 4], tl.float32)
    m_q = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    s_q = tl.zeros([GROUPS, 4], tl.float32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 4 + offs_l[None, :]
        mask = cols < hi
        logit = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = logit
        if not is_greedy:
            counter = ((col_base + start) // 4 + offs_g).to(tl.uint32)
            noise = _gumbel_group_noise(seed, counter, c1, c2, c3)
            vals = vals * inv_t + noise
        idx = tl.where(mask, cols, _INT32_MAX)
        best_val, best_idx = _argmax_combine(best_val, best_idx, vals, idx)
        m_p, s_p = _lse_update(m_p, s_p, logit * inv_t)
        score = tl.load(s_row + cols, mask=mask & has_q, other=float("-inf"))
        m_q, s_q = _lse_update(m_q, s_q, score * inv_t)
    best_val, best_idx = tl.reduce((best_val, best_idx), 1, _argmax_combine)
    val, idx = tl.reduce((best_val, best_idx), 0, _argmax_combine)
    mp, sp = _lse_finish(m_p, s_p)
    mq, sq = _lse_finish(m_q, s_q)
    dj = tl.load(d_ptr + r.to(tl.int64) * stride_d + jq).to(tl.int32)
    own = (j < K) & (dj >= col_base + lo) & (dj < col_base + hi)
    zp_d = tl.load(x_row + (dj - col_base), mask=own, other=0.0).to(tl.float32) * inv_t
    zq_d = tl.load(s_row + (dj - col_base), mask=own & has_q, other=0.0) * inv_t
    _store_payload(
        out_ptr,
        row,
        stride_out,
        slot0 + split,
        val,
        _global_index(idx, col_base).to(tl.float32),
        mp,
        sp,
        zp_d,
        mq,
        sq,
        zq_d,
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit
def _bv_residual_kernel(
    x_ptr,
    stride_x,
    s_ptr,
    stride_sg,
    stride_sk,
    d_ptr,
    stride_d,
    sd_ptr,
    tag_off_ptr,
    tag_seed_ptr,
    temp_ptr,
    req_temp_ptr,
    req_seed_ptr,
    req_off_ptr,
    x1_ptr,
    stride_x1,
    n_slots,
    stats_ptr,
    vslot_ptr,
    n_cols,
    col_base,
    chunk,
    splits,
    vocab,
    greedy_threshold,
    out_ptr,
    stride_out,
    slot0,
    zero_lo,
    zero_hi,
    K: tl.constexpr,
    G: tl.constexpr,
    SLOT_SPAN: tl.constexpr,
    RES_SLOT0: tl.constexpr,
    ZERO_WIDTH: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    # One (draft position j of request r, column split): w_{j-1} and the row-j normalizers from
    # exchange 1, then over the split res = max(w_{j-1} p_j - q_j, 0): its mass, the Gumbel-max of
    # log res and of logits / T (the fallback) with the residual slot's noise. A request that is
    # not block-verified reads nothing from the store and publishes an empty payload.
    GROUPS: tl.constexpr = BLOCK_V // 4
    pid = tl.program_id(0)
    split = tl.program_id(1)
    r = pid // K
    j = pid % K
    row = r * (K + 1) + j
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_cols)
    offs_g = tl.arange(0, GROUPS)
    offs_l = tl.arange(0, 4)
    g, verified = _request_state(
        r,
        d_ptr,
        stride_d,
        sd_ptr,
        tag_off_ptr,
        tag_seed_ptr,
        req_temp_ptr,
        req_seed_ptr,
        req_off_ptr,
        vocab,
        greedy_threshold,
        K,
        G,
        BLOCK_G,
        BLOCK_K,
    )
    if (j == 0) & (split == 0):
        # The verdict the accept kernel uses (the stored entry, or -1: the plain match).
        tl.store(vslot_ptr + r, tl.where(verified, g, -1))
    d_row = d_ptr + r.to(tl.int64) * stride_d
    shard = n_cols
    # w_{j-1} from positions 0 .. j-1, then w_j: the same sequence of operations in every program.
    log_w_prev = 0.0
    for i in range(0, j):
        lp_i, lq_i, zp_i, zq_i = _row_stats(
            x1_ptr,
            stride_x1,
            r * (K + 1) + i,
            tl.load(d_row + i).to(tl.int32),
            n_slots,
            splits,
            shard,
            chunk,
            BLOCK_SLOTS,
        )
        log_w_prev = tl.minimum(log_w_prev + _log_ratio(lp_i, lq_i, zp_i, zq_i), 0.0)
    lse_p, lse_q, zp_d, zq_d = _row_stats(
        x1_ptr,
        stride_x1,
        row,
        tl.load(d_row + j).to(tl.int32),
        n_slots,
        splits,
        shard,
        chunk,
        BLOCK_SLOTS,
    )
    log_w = tl.minimum(log_w_prev + _log_ratio(lse_p, lse_q, zp_d, zq_d), 0.0)
    if split == 0:
        sbase = stats_ptr + (r * K + j).to(tl.int64) * 4
        tl.store(sbase + 0, lse_p, mask=verified)
        tl.store(sbase + 1, lse_q, mask=verified)
        tl.store(sbase + 2, log_w, mask=verified)
        tl.store(sbase + 3, log_w_prev, mask=verified)
    w_prev = tl.exp(log_w_prev)
    use = verified & _is_finite(lse_q) & _is_finite(lse_p)
    temperature = tl.load(temp_ptr + row).to(tl.float32)
    inv_t = 1.0 / tl.where(temperature <= greedy_threshold, 1.0, temperature)
    seed = tl.load(req_seed_ptr + r).to(tl.int64)
    offset = tl.load(req_off_ptr + r).to(tl.int64) + (RES_SLOT0 + j) * SLOT_SPAN
    c1 = tl.full([GROUPS], 0, tl.uint32)
    c2 = c1 + (offset & 0xFFFFFFFF).to(tl.uint32)
    c3 = c1 + ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    s_row = s_ptr + g.to(tl.int64) * stride_sg + j.to(tl.int64) * stride_sk
    acc = tl.zeros([GROUPS, 4], tl.float32)
    cv = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    ci = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    fv = tl.full([GROUPS, 4], float("-inf"), tl.float32)
    fi = tl.full([GROUPS, 4], _INT32_MAX, tl.int32)
    for start in range(lo, hi, BLOCK_V):
        cols = start + offs_g[:, None] * 4 + offs_l[None, :]
        mask = (cols < hi) & use
        zp = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32) * inv_t
        zq = tl.load(s_row + cols, mask=mask, other=float("-inf")) * inv_t
        res = w_prev * _scaled_exp(zp, lse_p) - _scaled_exp(zq, lse_q)
        pos = mask & (res > 0.0)
        res = tl.where(pos, res, 0.0)
        acc += res
        counter = ((col_base + start) // 4 + offs_g).to(tl.uint32)
        noise = _gumbel_group_noise(seed, counter, c1, c2, c3)
        idx = tl.where(mask, cols, _INT32_MAX)
        key = tl.where(pos, tl.log(res) + noise, float("-inf"))
        cv, ci = _argmax_combine(cv, ci, key, tl.where(pos, cols, _INT32_MAX))
        fv, fi = _argmax_combine(fv, fi, tl.where(mask, zp + noise, float("-inf")), idx)
    mass = tl.sum(tl.sum(acc, 1), 0)
    cv, ci = tl.reduce((cv, ci), 1, _argmax_combine)
    c_val, c_idx = tl.reduce((cv, ci), 0, _argmax_combine)
    fv, fi = tl.reduce((fv, fi), 1, _argmax_combine)
    f_val, f_idx = tl.reduce((fv, fi), 0, _argmax_combine)
    _store_payload(
        out_ptr,
        pid,
        stride_out,
        slot0 + split,
        mass,
        c_val,
        _global_index(c_idx, col_base).to(tl.float32),
        f_val,
        _global_index(f_idx, col_base).to(tl.float32),
        0.0,
        0.0,
        0.0,
        zero_lo,
        zero_hi,
        split == 0,
        ZERO_WIDTH,
    )


@triton.jit
def _uniform(r):
    # (0, 1) from 23 random bits: (k + 0.5) / 2^23 is exact in float32 (as _gumbel's uniform).
    return ((r >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)


@triton.jit
def _target_token(x1_ptr, stride_x1, rows, jj, width: tl.constexpr, slots, m2):
    # Row jj's target token of every request: the reduced Gumbel-max pair (the plain sampler's).
    xrow = rows * width + jj
    base = x1_ptr + xrow[:, None].to(tl.int64) * stride_x1 + slots[None, :] * 8
    tv = tl.load(base + 0, mask=m2, other=float("-inf"))
    ti = tl.load(base + 1, mask=m2, other=0.0).to(tl.int32)
    _v, tok = _argmax_pairs(tv, tl.where(m2, ti, _INT32_MAX), 1)
    return tok


@triton.jit
def _bv_accept_kernel(
    x1_ptr,
    stride_x1,
    n_slots,
    x2_ptr,
    stride_x2,
    stats_ptr,
    vslot_ptr,
    d_ptr,
    stride_d,
    tag_off_ptr,
    req_seed_ptr,
    req_off_ptr,
    accepted_ptr,
    num_accepted_ptr,
    verified_ptr,
    num_gen,
    vocab,
    prev_ptr,
    stride_prev,
    state_idx_ptr,
    dummy_ptr,
    kv_lens_ptr,
    rewind_ptr,
    K: tl.constexpr,
    G: tl.constexpr,
    SLOT_SPAN: tl.constexpr,
    ACCEPT_SLOT: tl.constexpr,
    KDA_REPLAY: tl.constexpr,
    KV_REWIND: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    # All generation requests in one program: target tokens, block verification or the plain match,
    # the emitted tokens and the bookkeeping of _select_accept_kernel; then the stored entries are
    # retired.
    width: tl.constexpr = K + 1
    rows = tl.arange(0, BLOCK_B)
    gen_mask = rows < num_gen
    slots = tl.arange(0, BLOCK_SLOTS)
    sm = slots < n_slots
    m2 = gen_mask[:, None] & sm[None, :]

    if KDA_REPLAY:
        slot = tl.load(state_idx_ptr + rows, mask=gen_mask, other=0).to(tl.int64)
        dummy = tl.load(dummy_ptr + rows, mask=gen_mask, other=0) != 0
        current = tl.load(prev_ptr + slot * stride_prev, mask=gen_mask, other=0)
    if KV_REWIND:
        kv = tl.load(kv_lens_ptr + rows, mask=gen_mask)

    # Which requests are block-verified: the residual kernel's verdict.
    window = tl.load(req_off_ptr + rows, mask=gen_mask, other=-1).to(tl.int64)
    seed = tl.load(req_seed_ptr + rows, mask=gen_mask, other=0).to(tl.int64)
    verified = gen_mask & (tl.load(vslot_ptr + rows, mask=gen_mask, other=-1) >= 0)
    gi = tl.arange(0, BLOCK_G)
    gm = gi < G

    # The accept slot's Philox stream of each request: u_j is output 0 of counter j.
    acc_off = window + ACCEPT_SLOT * SLOT_SPAN
    a_c2 = (acc_off & 0xFFFFFFFF).to(tl.uint32)
    a_c3 = ((acc_off >> 32) & 0xFFFFFFFF).to(tl.uint32)
    zero_u = tl.full([BLOCK_B], 0, tl.uint32)

    # Per position: the plain match length; w_j, h_j and u_j of block verification.
    first_mismatch = tl.full([BLOCK_B], K, tl.int32)
    block_len = tl.zeros([BLOCK_B], tl.int32)
    for jj in tl.static_range(K):
        t_j = _target_token(x1_ptr, stride_x1, rows, jj, width, slots, m2)
        d_j = tl.load(d_ptr + rows.to(tl.int64) * stride_d + jj, mask=gen_mask, other=0)
        d_j = d_j.to(tl.int32)
        first_mismatch = tl.where((first_mismatch == K) & (d_j != t_j), jj, first_mismatch)
        sbase = stats_ptr + (rows * K + jj).to(tl.int64) * 4
        log_w = tl.load(sbase + 2, mask=verified, other=float("-inf"))
        w = tl.exp(log_w)
        if jj < K - 1:
            nbase = stats_ptr + (rows * K + jj + 1).to(tl.int64) * 4
            lse_p_n = tl.load(nbase + 0, mask=verified, other=0.0)
            lse_q_n = tl.load(nbase + 1, mask=verified, other=0.0)
            q_next_ok = _is_finite(lse_q_n) & _is_finite(lse_p_n)
            mrow = rows * K + jj + 1
            mass_n = tl.sum(
                tl.load(
                    x2_ptr + mrow[:, None].to(tl.int64) * stride_x2 + slots[None, :] * 8,
                    mask=m2,
                    other=0.0,
                ),
                axis=1,
            )
            denom = mass_n + 1.0 - w
            h = tl.where(denom > 0.0, mass_n / denom, 1.0)
            h = tl.where(q_next_ok, h, 0.0)
        else:
            h = w
        r0, _r1, _r2, _r3 = tl.philox(seed, zero_u + jj, zero_u, a_c2, a_c3)
        u = _uniform(r0)
        block_len = tl.where(u <= h, jj + 1, block_len)

    # Emitted token of a block-verified request: the bonus draw (L = K) or the residual draw at L.
    lrow = rows * K + tl.minimum(block_len, K - 1)
    xb = x2_ptr + lrow[:, None].to(tl.int64) * stride_x2 + slots[None, :] * 8
    mass_l = tl.sum(tl.load(xb + 0, mask=m2, other=0.0), axis=1)
    cv = tl.load(xb + 1, mask=m2, other=float("-inf"))
    ci = tl.load(xb + 2, mask=m2, other=0.0).to(tl.int32)
    fv = tl.load(xb + 3, mask=m2, other=float("-inf"))
    fi = tl.load(xb + 4, mask=m2, other=0.0).to(tl.int32)
    _cv, c_tok = _argmax_pairs(cv, tl.where(m2, ci, _INT32_MAX), 1)
    _fv, f_tok = _argmax_pairs(fv, tl.where(m2, fi, _INT32_MAX), 1)
    lb = stats_ptr + lrow.to(tl.int64) * 4
    lse_p_l = tl.load(lb + 0, mask=verified, other=0.0)
    lse_q_l = tl.load(lb + 1, mask=verified, other=0.0)
    res_ok = (mass_l > 0.0) & _is_finite(lse_q_l) & _is_finite(lse_p_l) & (c_tok < vocab)
    bonus = _target_token(x1_ptr, stride_x1, rows, K, width, slots, m2)
    y = tl.where(block_len == K, bonus, tl.where(res_ok, c_tok, f_tok))

    n = tl.where(verified, block_len + 1, first_mismatch + 1).to(tl.int32)
    for jj in tl.static_range(K + 1):
        t_j = _target_token(x1_ptr, stride_x1, rows, jj, width, slots, m2)
        if jj < K:
            d_j = tl.load(d_ptr + rows.to(tl.int64) * stride_d + jj, mask=gen_mask, other=0)
            bv_tok = tl.where(jj < block_len, d_j.to(tl.int32), tl.where(jj == block_len, y, t_j))
        else:
            bv_tok = tl.where(jj == block_len, y, t_j)
        tl.store(accepted_ptr + rows * width + jj, tl.where(verified, bv_tok, t_j), mask=gen_mask)
    tl.store(num_accepted_ptr + rows, n, mask=gen_mask)
    tl.store(verified_ptr + rows, verified.to(tl.int32), mask=gen_mask)

    if KDA_REPLAY:
        # KDAReplayState.record_acceptance, as _select_accept_kernel.
        accepted_drafts = tl.maximum(n - 1, 0).to(current.dtype)
        tl.debug_barrier()
        tl.store(
            prev_ptr + slot * stride_prev, tl.where(dummy, current, accepted_drafts), mask=gen_mask
        )
    if KV_REWIND:
        # K3DFlashWorker._prepare_kv_for_draft_forward, as _select_accept_kernel.
        tl.store(rewind_ptr + rows, 1 - n, mask=gen_mask)
        tl.store(kv_lens_ptr + rows, kv + 1, mask=gen_mask)

    # A stored entry serves one verification.
    tl.debug_barrier()
    tl.store(tag_off_ptr + gi, tl.full([BLOCK_G], -1, tl.int64), mask=gm)


# ---------------------------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------------------------


class BvLayout(NamedTuple):
    """Where this rank's local kernel writes one exchange's payload."""

    buffer: torch.Tensor
    stride_out: int
    slot0: int  # first slot of this rank
    zero_lo: int  # columns [zero_lo, zero_hi) are this rank's; the rest is zero-filled
    zero_hi: int
    zero_width: int  # 0: no zero fill (single rank)
    splits: int  # column splits per rank
    chunk: int  # columns per split
    n_slots: int  # slots of the exchanged row (ranks x splits)


def bv_layout(
    rows: int,
    n_cols: int,
    tp_size: int,
    tp_rank: int,
    device,
    max_splits: int = MAX_SPLITS,
    block_v: int = _LOCAL_BLOCK_V,
) -> BvLayout:
    """The payload layout of one exchange of ``rows`` rows over ``tp_size`` ranks: each rank's
    ``n_cols`` columns in at most ``max_splits`` splits of whole ``block_v`` blocks."""
    splits = max(
        1,
        min(triton.cdiv(n_cols, block_v), max_splits, triton.cdiv(_TARGET_PROGRAMS, max(rows, 1))),
    )
    chunk = triton.cdiv(triton.cdiv(n_cols, splits), block_v) * block_v
    splits = max(1, triton.cdiv(n_cols, chunk))
    if tp_size == 1:
        width = PAYLOAD * splits
        buf = torch.empty((rows, width), dtype=torch.float32, device=device)
        return BvLayout(buf, width, 0, 0, 0, 0, splits, chunk, splits)
    width = triton.next_power_of_2(PAYLOAD * tp_size * splits)
    buf = torch.empty((rows, width), dtype=torch.float32, device=device)
    lo = PAYLOAD * tp_rank * splits
    return BvLayout(
        buf,
        width,
        tp_rank * splits,
        lo,
        lo + PAYLOAD * splits,
        width,
        splits,
        chunk,
        tp_size * splits,
    )


class BvRequests(NamedTuple):
    """Per-request and per-row sampling state of a generation-only batch (``n`` requests)."""

    temperatures: torch.Tensor  # [n * (K + 1)] float32, per target row
    seeds: torch.Tensor  # [n * (K + 1)] int64, per target row
    offsets: torch.Tensor  # [n * (K + 1)] int64, per target row (window + row * slot_span)
    req_temperatures: torch.Tensor  # [n]
    req_seeds: torch.Tensor  # [n] int64
    req_offsets: torch.Tensor  # [n] int64 (the window base)


class BlockVerifier:
    """Block verification of shared-noise drafts for one vocab-sharded head pair (see the module
    docstring).

    Args:
        shard: this rank's vocab columns; ``col_base``: its first global column; ``vocab``: the
            full vocabulary.
        draft_len: K; ``max_reqs``: requests a step verifies at most (the stored entries).
        slot_span: Philox offsets between two slots of a window.
        greedy_threshold: temperatures at or below it are greedy (never block-verified).
    """

    def __init__(
        self,
        shard: int,
        col_base: int,
        vocab: int,
        draft_len: int,
        max_reqs: int,
        slot_span: int,
        greedy_threshold: float,
        device,
        max_splits: int = MAX_SPLITS,
        block_v: int = _LOCAL_BLOCK_V,
    ):
        assert col_base % 4 == 0 and draft_len >= 1 and block_v % 4 == 0
        self.max_splits = int(max_splits)
        self.block_v = int(block_v)
        self.shard = int(shard)
        self.col_base = int(col_base)
        self.vocab = int(vocab)
        self.K = int(draft_len)
        self.G = int(max_reqs)
        self.slot_span = int(slot_span)
        self.greedy_threshold = float(greedy_threshold)
        self.res_slot0, self.accept_slot, self.window_slots = rng_slots(self.K)
        self.scores = torch.zeros((self.G, self.K, self.shard), dtype=torch.float32, device=device)
        self.drafts = torch.zeros((self.G, self.K), dtype=torch.int32, device=device)
        self.tag_offset = torch.full((self.G,), -1, dtype=torch.int64, device=device)
        self.tag_seed = torch.full((self.G,), -1, dtype=torch.int64, device=device)
        self.stats = torch.zeros((self.G, self.K, STATS), dtype=torch.float32, device=device)
        # Per generation row of the step: its stored entry, or -1 (plain match); written by the
        # residual kernel, read by the accept kernel.
        self.vslot = torch.full((self.G,), -1, dtype=torch.int32, device=device)
        # Requests block-verified by the last verify (int32 per generation row), for statistics.
        self.verified = torch.zeros((self.G,), dtype=torch.int32, device=device)

    def layout(self, rows: int, tp_size: int, tp_rank: int, device, splits: Optional[int] = None):
        """One exchange's layout; ``splits`` pins the column splits (the second exchange uses the
        first one's, so a residual program covers exactly the columns of a local program)."""
        return bv_layout(
            rows,
            self.shard,
            tp_size,
            tp_rank,
            device,
            max_splits=self.max_splits if splits is None else splits,
            block_v=self.block_v,
        )

    def check_window(self, window_stride: int) -> None:
        """The batch's Philox windows must hold the verification slots."""
        if window_stride < self.window_slots * self.slot_span:
            raise ValueError(
                f"block verification needs {self.window_slots} RNG slots per window "
                f"(stride {window_stride} < {self.window_slots * self.slot_span})"
            )

    def record(
        self,
        tokens: torch.Tensor,
        num_reqs: int,
        req_temperatures: torch.Tensor,
        req_seeds: torch.Tensor,
        req_offsets: torch.Tensor,
        window_stride: int,
    ) -> None:
        """After the chain drafted ``tokens`` (``[num_reqs, K]``) with the next window's noise and
        stored their scores in :attr:`scores`: tag the entries with the next window and seed."""
        assert 0 <= num_reqs <= self.G and (num_reqs == 0 or tokens.shape[1] == self.K)
        self.check_window(window_stride)
        _bv_record_kernel[(1,)](
            tokens,
            tokens.stride(0) if num_reqs > 0 else self.K,
            self.drafts,
            self.tag_offset,
            self.tag_seed,
            req_temperatures,
            req_seeds,
            req_offsets,
            num_reqs,
            int(window_stride),
            self.greedy_threshold,
            K=self.K,
            G=self.G,
            BLOCK_G=triton.next_power_of_2(self.G),
            BLOCK_K=triton.next_power_of_2(self.K),
            num_warps=1,
        )

    def clear(self) -> None:
        """Retire every stored entry (no request is block-verified until the chain stores again)."""
        self.tag_offset.fill_(-1)

    # The three stages, each for one rank; ``exchange`` all-gathers a zero-padded payload buffer.
    def local(self, local_logits, draft_tokens, req: BvRequests, layout: BvLayout, col_base=None):
        rows = local_logits.shape[0]
        n_cols = local_logits.shape[1]
        col_base = self.col_base if col_base is None else col_base
        _bv_local_kernel[(rows, layout.splits)](
            local_logits,
            local_logits.stride(0),
            self.scores,
            self.scores.stride(0),
            self.scores.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            self.drafts,
            self.tag_offset,
            self.tag_seed,
            req.temperatures,
            req.seeds,
            req.offsets,
            req.req_temperatures,
            req.req_seeds,
            req.req_offsets,
            n_cols,
            col_base,
            layout.chunk,
            self.vocab,
            self.greedy_threshold,
            layout.buffer,
            layout.stride_out,
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            K=self.K,
            G=self.G,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=self.block_v,
            BLOCK_G=triton.next_power_of_2(self.G),
            BLOCK_K=triton.next_power_of_2(self.K),
            num_warps=8,
        )

    def residual(
        self,
        local_logits,
        draft_tokens,
        req: BvRequests,
        x1,
        n_slots: int,
        layout: BvLayout,
        col_base=None,
    ):
        n_cols = local_logits.shape[1]
        num_gens = local_logits.shape[0] // (self.K + 1)
        col_base = self.col_base if col_base is None else col_base
        _bv_residual_kernel[(num_gens * self.K, layout.splits)](
            local_logits,
            local_logits.stride(0),
            self.scores,
            self.scores.stride(0),
            self.scores.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            self.drafts,
            self.tag_offset,
            self.tag_seed,
            req.temperatures,
            req.req_temperatures,
            req.req_seeds,
            req.req_offsets,
            x1,
            x1.stride(0),
            n_slots,
            self.stats,
            self.vslot,
            n_cols,
            col_base,
            layout.chunk,
            layout.splits,
            self.vocab,
            self.greedy_threshold,
            layout.buffer,
            layout.stride_out,
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            K=self.K,
            G=self.G,
            SLOT_SPAN=self.slot_span,
            RES_SLOT0=self.res_slot0,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=self.block_v,
            BLOCK_G=triton.next_power_of_2(self.G),
            BLOCK_K=triton.next_power_of_2(self.K),
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=8,
        )

    def accept(
        self,
        x1,
        x2,
        n_slots: int,
        draft_tokens,
        req: BvRequests,
        num_gens: int,
        kda_replay: Optional[tuple] = None,
        kv_lens: Optional[torch.Tensor] = None,
    ):
        device = x1.device
        accepted = torch.empty((num_gens, self.K + 1), dtype=torch.int32, device=device)
        num_accepted = torch.empty((num_gens,), dtype=torch.int32, device=device)
        rewind = (
            torch.empty((num_gens,), dtype=torch.int32, device=device)
            if kv_lens is not None
            else None
        )
        prev, state_idx, dummy = kda_replay if kda_replay is not None else (accepted,) * 3
        if kda_replay is not None:
            assert prev.dim() == 1 and prev.dtype == torch.int32
            assert state_idx.stride(-1) == 1 and dummy.stride(-1) == 1
        _bv_accept_kernel[(1,)](
            x1,
            x1.stride(0),
            n_slots,
            x2,
            x2.stride(0),
            self.stats,
            self.vslot,
            draft_tokens,
            draft_tokens.stride(0),
            self.tag_offset,
            req.req_seeds,
            req.req_offsets,
            accepted,
            num_accepted,
            self.verified,
            num_gens,
            self.vocab,
            prev,
            prev.stride(0),
            state_idx,
            dummy,
            kv_lens if kv_lens is not None else accepted,
            rewind if rewind is not None else accepted,
            K=self.K,
            G=self.G,
            SLOT_SPAN=self.slot_span,
            ACCEPT_SLOT=self.accept_slot,
            KDA_REPLAY=kda_replay is not None,
            KV_REWIND=kv_lens is not None,
            BLOCK_B=max(triton.next_power_of_2(num_gens), 2),
            BLOCK_G=triton.next_power_of_2(self.G),
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=4,
        )
        return accepted, num_accepted, rewind

    def verify(
        self,
        local_logits,
        draft_tokens,
        req: BvRequests,
        exchange,
        tp_size: int,
        tp_rank: int,
        kda_replay=None,
        kv_lens=None,
    ):
        """Verify a generation-only batch (``local_logits``: this rank's ``[n (K + 1), shard]``
        target logits; ``draft_tokens``: ``[n, K]``); ``exchange(buf)`` returns every rank's
        payload of a zero-padded buffer (identity for one rank). Returns ``(accepted [n, K + 1],
        num_accepted [n], rewind [n] or None)`` as :func:`fused_select_accept`."""
        rows = local_logits.shape[0]
        num_gens = rows // (self.K + 1)
        assert rows == num_gens * (self.K + 1) and 0 < num_gens <= self.G
        assert local_logits.stride(-1) == 1 and draft_tokens.stride(-1) == 1
        device = local_logits.device
        lay1 = self.layout(rows, tp_size, tp_rank, device)
        self.local(local_logits, draft_tokens, req, lay1)
        x1 = exchange(lay1.buffer)
        lay2 = self.layout(num_gens * self.K, tp_size, tp_rank, device, splits=lay1.splits)
        assert lay2.splits == lay1.splits and lay2.chunk == lay1.chunk
        self.residual(local_logits, draft_tokens, req, x1, lay1.n_slots, lay2)
        x2 = exchange(lay2.buffer)
        return self.accept(x1, x2, lay1.n_slots, draft_tokens, req, num_gens, kda_replay, kv_lens)


__all__ = [
    "ENV_BLOCK_VERIFY",
    "MAX_SPLITS",
    "PAYLOAD",
    "BlockVerifier",
    "BvLayout",
    "BvRequests",
    "block_verify_enabled",
    "bv_layout",
    "rng_slots",
]
