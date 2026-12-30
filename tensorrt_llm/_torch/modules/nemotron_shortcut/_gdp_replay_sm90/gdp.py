# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay GDP recurrence for SM90 in Triton: the kernel behind the separate conv (``conv.py``).

The contract is that of ``gdp_conv_replay_kernels/gdp.py`` with an FP32 checkpoint and banked rings.
For request r, head h, P = hist_len[r] history tokens in bank b = hist_bank[r] and n = valid_len[r]
new tokens (draft rows ``r = 3 t + u`` for token t and Householder update u):

  inputs   q      [B, T, H, 128]      FP16, L2-normalized and scaled by the conv
           v      [B, T, H, 3, 64]    FP16
           log_alpha [B, T, H], beta [B, T, H, 3]   FP32 gates
           state  [pool, H, 64, 128]  FP32 checkpoint (V x K), folded in place on flush steps
           k_ring [pool, H, 2, S, 3, 128] FP16 normalized K. The conv has already written this step's n
                  tokens at the append slots below; the kernel reads them and never writes K.
           u_ring [pool, H, 2, S, 3, 64] FP16, g_ring [pool, H, 2, S] FP32 cumulative log decay
           state_indices / hist_len / hist_bank / valid_len int32 [B]
  outputs  out [B, T, H, 64]: the query readouts, or their gated RMSNorm with ``gated_norm`` (+0 for
           tokens >= n and for padding rows with zero_inactive_out); the U-ring and g-ring entries of
           the n tokens; the checkpoint on flush steps. Rows with n = 0 or a padding slot are not read
           or written (apart from their +0 out rows).

A step flushes iff P >= flush_min. History entry i of a request is slot S b + i; the step's token t
goes to slot S (1 - b) + t on a flush and to S b + P + t otherwise. The trackers are the caller's
(``gdp_replay_kernels.advance``).

Math (g_i: cumulative log decay of history entry i from the checkpoint; p_t: of new token t from the
state of token P - 1; on a flush the folded checkpoint is that state and the history term drops):

  S_{P-1}  = exp(g_{P-1}) S_ckpt + sum_i exp(g_{P-1} - g_i) sum_u u_{iu} k_{iu}^T
  u_r      = beta_r (v_r - exp(p_t) S_{P-1} k_r - sum_{r' < r} exp(p_t - p_t') (k_r' . k_r) u_r')
  out_t    = exp(p_t) S_{P-1} q_t + sum_{t' <= t} exp(p_t - p_t') (k_r' . q_t) u_r'

Rounding points, as on SM100/103: the checkpoint is read for the S_{P-1} products as FP16 (round to
nearest from FP32), the history Gram and the decay-weighted history U are FP16 operands, the fold
keeps the weighted U as an FP16 hi/lo pair and accumulates in FP32, the U ring stores FP16 and the
g ring FP32. Unlike SM100's FP16-operand blocked solve, the triangular solve and the new-token output
term run in FP32: ``solve="forward"`` substitutes row by row over the 3T rows, ``solve="inverse"``
inverts I + A by recursive 2 x 2 block inversion (diagonal blocks of 1, 2, 4, ... rows) with FP32
products and applies the inverse in one product.

One program per ((request, head) item, V tile of ``block_v`` values), the item on grid axis 0; every
program of an item recomputes the item's Grams and gates, and writes only its own V columns of out,
the U ring and the checkpoint. With ``gated_norm`` the program holds the whole head (block_v 64) and
normalizes in its epilogue.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

DK = 128
DV = 64
NU = 3
MAX_TOKENS = 8
MAX_BANK_SLOTS = 16
BLOCK_V_CHOICES = (16, 32, 64)
SOLVES = ("forward", "inverse")


@triton.jit
def rn_bf16(x):
    """FP32 -> BF16 to nearest, ties to even, by integer arithmetic on the bits: on the GPU the same
    bits as ``x.to(tl.bfloat16)``, and also under the Triton interpreter, whose cast truncates."""
    bits = x.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True)).to(tl.bfloat16)


@triton.jit
def _store_out(p_out, values, mask, OUT_BF16: tl.constexpr):
    if OUT_BF16:
        tl.store(p_out, rn_bf16(values), mask=mask)
    else:
        tl.store(p_out, values.to(p_out.dtype.element_ty), mask=mask)


@triton.jit
def _gdp_replay_kernel(
    q,
    v,
    log_alpha,
    beta,
    state,
    k_ring,
    u_ring,
    g_ring,
    state_indices,
    hist_len,
    hist_bank,
    valid_len,
    out,
    z,
    norm_w,
    sq_b,
    sq_t,
    sq_h,
    sv_b,
    sv_t,
    sv_h,
    sv_u,
    sa_b,
    sa_t,
    sa_h,
    sb_b,
    sb_t,
    sb_h,
    sb_u,
    ss_slot,
    ss_h,
    ss_v,
    sk_slot,
    sk_h,
    sk_e,
    sk_u,
    su_slot,
    su_h,
    su_e,
    su_u,
    sg_slot,
    sg_h,
    sg_e,
    so_b,
    so_t,
    so_h,
    sz_row,
    eps,
    T: tl.constexpr,
    H: tl.constexpr,
    BANK: tl.constexpr,
    FLUSH_MIN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    ZERO_INACTIVE: tl.constexpr,
    OUT_BF16: tl.constexpr,
    NORM: tl.constexpr,
    INVERSE: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    BR: tl.constexpr,
    LOG2_BR: tl.constexpr,
    BT: tl.constexpr,
    BE: tl.constexpr,
):
    # The B * H items take grid axis 0: CUDA caps a grid's y and z at 65,535 blocks (x at 2^31 - 1),
    # and B * H passes that, e.g. at warmup with B = max_batch_size.
    item = tl.program_id(0)
    i_v = tl.program_id(1)
    i_b = item // H
    i_h = item % H
    b64 = i_b.to(tl.int64)

    o_k = tl.arange(0, DK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    # Draft rows r = 3 t + u and history rows e = 3 i + u (token-major, update-minor).
    o_r = tl.arange(0, BR)
    t_r = o_r // 3
    u_r = o_r % 3
    o_e = tl.arange(0, BE)
    i_e = o_e // 3
    u_e = o_e % 3

    p_out = out + b64 * so_b + i_h * so_h + o_t[:, None] * so_t + o_v[None, :]
    slot = tl.load(state_indices + i_b)
    n = tl.load(valid_len + i_b)
    if (slot > NULL_BLOCK_ID) & (n > 0):
        slot64 = slot.to(tl.int64)
        p_hist = tl.load(hist_len + i_b)
        bank = tl.load(hist_bank + i_b)
        flush = p_hist >= FLUSH_MIN
        origin = bank * BANK
        append0 = tl.where(flush, (1 - bank) * BANK, origin + p_hist)

        t_live = o_t < n
        r_live = (o_r < 3 * T) & (t_r < n)
        e_live = i_e < p_hist

        k_base = k_ring + slot64 * sk_slot + i_h * sk_h
        u_base = u_ring + slot64 * su_slot + i_h * su_h
        g_base = g_ring + slot64 * sg_slot + i_h * sg_h

        # This step's K rows (the conv wrote them at the append slots) and the history.
        k_new = tl.load(
            k_base + (append0 + t_r)[:, None] * sk_e + u_r[:, None] * sk_u + o_k[None, :],
            mask=r_live[:, None],
            other=0.0,
        )
        k_hist = tl.load(
            k_base + (origin + i_e)[:, None] * sk_e + u_e[:, None] * sk_u + o_k[None, :],
            mask=e_live[:, None],
            other=0.0,
        )
        u_hist = tl.load(
            u_base + (origin + i_e)[:, None] * su_e + u_e[:, None] * su_u + o_v[None, :],
            mask=e_live[:, None],
            other=0.0,
        )
        g_hist = tl.load(g_base + (origin + i_e) * sg_e, mask=e_live, other=0.0)
        g_last = tl.load(g_base + (origin + p_hist - 1) * sg_e, mask=p_hist > 0, other=0.0)

        q_rows = tl.load(
            q + b64 * sq_b + o_t[:, None] * sq_t + i_h * sq_h + o_k[None, :],
            mask=t_live[:, None],
            other=0.0,
        )
        v_rows = tl.load(
            v + b64 * sv_b + t_r[:, None] * sv_t + i_h * sv_h + u_r[:, None] * sv_u + o_v[None, :],
            mask=r_live[:, None],
            other=0.0,
        )
        la = tl.load(log_alpha + b64 * sa_b + o_t * sa_t + i_h * sa_h, mask=t_live, other=0.0)
        beta_r = tl.load(
            beta + b64 * sb_b + t_r * sb_t + i_h * sb_h + u_r * sb_u, mask=r_live, other=0.0
        )

        p_state = state + slot64 * ss_slot + i_h * ss_h + o_v[:, None] * ss_v + o_k[None, :]
        s0 = tl.load(p_state)

        # Gates: p_tok[t] is the log decay from the state of token P - 1 to token t; the rows take
        # their token's value exactly (one-hot pick).
        p_tok = tl.cumsum(la, axis=0)
        p_row = tl.sum(tl.where(t_r[:, None] == o_t[None, :], p_tok[None, :], 0.0), axis=1)
        w_hist = tl.where(e_live, tl.exp(g_last - g_hist), 0.0)
        d_hist = w_hist[:, None] * u_hist.to(tl.float32)
        d_hi = d_hist.to(tl.float16)
        decay_last = tl.exp(g_last)
        g_start = tl.where(flush, 0.0, g_last)

        if flush:
            # The fold: the state of token P - 1 becomes the checkpoint, the history drops.
            d_lo = (d_hist - d_hi.to(tl.float32)).to(tl.float16)
            folded = (
                decay_last * s0 + tl.dot(tl.trans(d_hi), k_hist) + tl.dot(tl.trans(d_lo), k_hist)
            )
            tl.store(p_state, folded)
            s_hi = folded.to(tl.float16)
            proj_k = tl.dot(k_new, tl.trans(s_hi))
            proj_q = tl.dot(q_rows, tl.trans(s_hi))
        else:
            s_hi = s0.to(tl.float16)
            gram_k = tl.dot(k_new, tl.trans(k_hist)).to(tl.float16)
            gram_q = tl.dot(q_rows, tl.trans(k_hist)).to(tl.float16)
            proj_k = decay_last * tl.dot(k_new, tl.trans(s_hi)) + tl.dot(gram_k, d_hi)
            proj_q = decay_last * tl.dot(q_rows, tl.trans(s_hi)) + tl.dot(gram_q, d_hi)

        # The draft rows' U: (I + A) U = rhs, A strictly lower in r with the token-pair decays.
        gate_row = tl.exp(p_row)
        rhs = beta_r[:, None] * (v_rows.to(tl.float32) - gate_row[:, None] * proj_k)
        kk = tl.dot(k_new, tl.trans(k_new))
        pair_decay = tl.exp(tl.minimum(p_row[:, None] - p_row[None, :], 0.0))
        a = tl.where(o_r[None, :] < o_r[:, None], beta_r[:, None] * kk * pair_decay, 0.0)
        if INVERSE:
            # Recursive block inversion of I + A: with the diagonal blocks of size s inverted, the
            # blocks of size 2s are [[L1, 0], [C, L2]]^-1 = [[L1^-1, 0], [-L2^-1 C L1^-1, L2^-1]].
            rows, cols = o_r[:, None], o_r[None, :]
            inverse = tl.where(rows == cols, 1.0, 0.0)
            for level in tl.static_range(LOG2_BR):
                size = 1 << level
                corner = (
                    (rows // (2 * size) == cols // (2 * size))
                    & ((rows // size) % 2 == 1)
                    & ((cols // size) % 2 == 0)
                )
                below = tl.dot(tl.where(corner, a, 0.0), inverse, input_precision="ieee")
                inverse = inverse - tl.dot(inverse, below, input_precision="ieee")
            u = tl.dot(inverse, rhs, input_precision="ieee")
        else:
            u = tl.zeros([BR, BV], dtype=tl.float32)
            for row in tl.static_range(3 * T):
                pick = o_r == row
                a_row = tl.sum(tl.where(pick[:, None], a, 0.0), axis=0)
                rhs_row = tl.sum(tl.where(pick[:, None], rhs, 0.0), axis=0)
                u_row = rhs_row - tl.sum(a_row[:, None] * u, axis=0)
                u = tl.where(pick[:, None], u_row[None, :], u)

        # Query readouts: the S_{P-1} term plus the causal new-token term.
        qk = tl.dot(q_rows, tl.trans(k_new))
        query_decay = tl.exp(tl.minimum(p_tok[:, None] - p_row[None, :], 0.0))
        coef = tl.where(t_r[None, :] <= o_t[:, None], qk * query_decay, 0.0)
        o = tl.exp(p_tok)[:, None] * proj_q + tl.dot(coef, u, input_precision="ieee")
        if NORM:
            # y = silu(z) o, out = y / sqrt(mean(y^2) + eps) w over the head's 64 values (BV = 64).
            gate = tl.load(
                z + (b64 * T + o_t)[:, None] * sz_row + i_h * BV + o_v[None, :],
                mask=t_live[:, None],
                other=0.0,
            ).to(tl.float32)
            y = o * (gate / (1.0 + tl.exp(-gate)))
            inv = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) / BV + eps)
            o = y * inv[:, None] * tl.load(norm_w + i_h * BV + o_v).to(tl.float32)[None, :]
        if ZERO_INACTIVE:
            _store_out(p_out, tl.where(t_live[:, None], o, 0.0), (o_t < T)[:, None], OUT_BF16)
        else:
            _store_out(p_out, o, t_live[:, None], OUT_BF16)

        tl.store(
            u_base + (append0 + t_r)[:, None] * su_e + u_r[:, None] * su_u + o_v[None, :],
            u.to(tl.float16),
            mask=r_live[:, None],
        )
        if i_v == 0:
            tl.store(g_base + (append0 + o_t) * sg_e, g_start + p_tok, mask=t_live)
    else:
        if ZERO_INACTIVE:
            _store_out(p_out, tl.zeros([BT, BV], dtype=tl.float32), (o_t < T)[:, None], OUT_BF16)


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def gdp_replay(
    q: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    k_ring: torch.Tensor,
    u_ring: torch.Tensor,
    g_ring: torch.Tensor,
    state_indices: torch.Tensor,
    hist_len: torch.Tensor,
    hist_bank: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    flush_min: int = 9,
    out: torch.Tensor | None = None,
    null_block_id: int = -1,
    zero_inactive_out: bool = True,
    gated_norm: tuple | None = None,
    block_v: int | None = None,
    solve: str = "forward",
    num_warps: int | None = None,
    num_stages: int = 1,
) -> torch.Tensor:
    """One replay GDP step (module docstring); returns ``out``.

    gated_norm: (z, weight, eps) with z BF16 [B * T, 64 * H] (unit column stride) and weight BF16
    [64 * H]; it takes block_v 64 (the default then), else block_v defaults to 32. Shapes and dtypes
    are checked here; the device-resident metadata is not (values out of range, or live rows that
    share a slot, are undefined behaviour, as in ``gdp_conv_replay``). Compiles on first use per
    (T, H, S, flush_min, null_block_id, zero_inactive_out, norm, solve, block_v), so warm up before
    CUDA graph capture. Launches on the current stream and does not synchronize.
    """
    _check(q.dim() == 4 and q.dtype == torch.float16 and q.shape[3] == DK, "q: FP16 [B, T, H, 128]")
    batch, tokens, heads, _ = q.shape
    _check(1 <= tokens <= MAX_TOKENS, f"T = {tokens} must be 1..{MAX_TOKENS}")
    _check(
        v.dtype == torch.float16 and tuple(v.shape) == (batch, tokens, heads, NU, DV),
        "v: FP16 [B, T, H, 3, 64]",
    )
    _check(
        log_alpha.dtype == torch.float32 and tuple(log_alpha.shape) == (batch, tokens, heads),
        "log_alpha: FP32 [B, T, H]",
    )
    _check(
        beta.dtype == torch.float32 and tuple(beta.shape) == (batch, tokens, heads, NU),
        "beta: FP32 [B, T, H, 3]",
    )
    _check(
        state.dtype == torch.float32
        and state.dim() == 4
        and tuple(state.shape[1:]) == (heads, DV, DK)
        and state.stride(3) == 1
        and state.stride(2) == DK,
        "state: an FP32 [pool, H, 64, 128] checkpoint with dense (V, K) rows",
    )
    pool = state.shape[0]
    _check(
        k_ring.dim() == 6 and k_ring.dtype == torch.float16, "k_ring: FP16 [pool, H, 2, S, 3, 128]"
    )
    bank_slots = k_ring.shape[3]
    _check(
        tokens + 8 <= bank_slots <= MAX_BANK_SLOTS and 1 <= flush_min <= 9,
        f"S = {bank_slots} slots per bank must be in [T + 8, {MAX_BANK_SLOTS}], flush_min in 1..9",
    )
    for name, ring, dtype, tail in (
        ("k_ring", k_ring, torch.float16, (NU, DK)),
        ("u_ring", u_ring, torch.float16, (NU, DV)),
        ("g_ring", g_ring, torch.float32, ()),
    ):
        _check(
            ring.dtype == dtype
            and tuple(ring.shape) == (pool, heads, 2, bank_slots, *tail)
            and ring.stride(2) == bank_slots * ring.stride(3),
            f"{name}: {dtype} [pool, H, 2, S{''.join(f', {x}' for x in tail)}] with adjacent banks",
        )
        if tail:
            _check(ring.stride(-1) == 1, f"{name}: unit stride over its last dimension")
    for name, words in (
        ("state_indices", state_indices),
        ("hist_len", hist_len),
        ("hist_bank", hist_bank),
        ("valid_len", valid_len),
    ):
        _check(
            words.dtype == torch.int32 and tuple(words.shape) == (batch,) and words.is_contiguous(),
            f"{name}: contiguous int32 [B]",
        )
    if block_v is None:
        block_v = DV if gated_norm is not None else 32
    _check(block_v in BLOCK_V_CHOICES, f"block_v must be one of {BLOCK_V_CHOICES}")
    _check(solve in SOLVES, f"solve must be one of {SOLVES}")
    _check(
        isinstance(null_block_id, int)
        and not isinstance(null_block_id, bool)
        and null_block_id >= -1,
        "null_block_id: an int >= -1",
    )
    for name, tensor in (("q", q), ("v", v), ("log_alpha", log_alpha), ("beta", beta)):
        _check(tensor.stride(-1) == 1, f"{name}: unit stride over its last dimension")
    if out is None:
        out = torch.empty((batch, tokens, heads, DV), dtype=torch.bfloat16, device=q.device)
    _check(
        tuple(out.shape) == (batch, tokens, heads, DV)
        and out.stride(3) == 1
        and out.dtype in (torch.bfloat16, torch.float32),
        "out: BF16 or FP32 [B, T, H, 64] with unit stride over the values",
    )
    z = norm_w = out
    sz_row, eps = 0, 0.0
    if gated_norm is not None:
        z, norm_w, eps = gated_norm
        _check(block_v == DV, "gated_norm normalizes whole heads: block_v must be 64")
        _check(
            z.dtype == torch.bfloat16
            and tuple(z.shape) == (batch * tokens, DV * heads)
            and z.stride(1) == 1
            and norm_w.dtype == torch.bfloat16
            and tuple(norm_w.shape) == (DV * heads,)
            and norm_w.is_contiguous(),
            "gated_norm: (z BF16 [B * T, 64 * H] with unit column stride, contiguous BF16 [64 * H], eps)",
        )
        _check(
            not isinstance(eps, bool)
            and isinstance(eps, (int, float))
            and math.isfinite(eps)
            and eps >= 0.0,
            "gated_norm eps must be a finite float >= 0",
        )
        sz_row = z.stride(0)
    rows = triton.next_power_of_2(max(16, NU * tokens))
    entries = triton.next_power_of_2(max(16, NU * bank_slots))
    if num_warps is None:
        num_warps = 8 if block_v == 64 else 4
    _gdp_replay_kernel[(batch * heads, DV // block_v)](
        q,
        v,
        log_alpha,
        beta,
        state,
        k_ring,
        u_ring,
        g_ring,
        state_indices,
        hist_len,
        hist_bank,
        valid_len,
        out,
        z,
        norm_w,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        log_alpha.stride(0),
        log_alpha.stride(1),
        log_alpha.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        beta.stride(3),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        k_ring.stride(0),
        k_ring.stride(1),
        k_ring.stride(3),
        k_ring.stride(4),
        u_ring.stride(0),
        u_ring.stride(1),
        u_ring.stride(3),
        u_ring.stride(4),
        g_ring.stride(0),
        g_ring.stride(1),
        g_ring.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        sz_row,
        float(eps),
        T=tokens,
        H=heads,
        BANK=bank_slots,
        FLUSH_MIN=int(flush_min),
        NULL_BLOCK_ID=int(null_block_id),
        ZERO_INACTIVE=bool(zero_inactive_out),
        OUT_BF16=out.dtype == torch.bfloat16,
        NORM=gated_norm is not None,
        INVERSE=solve == "inverse",
        DK=DK,
        BV=block_v,
        BR=rows,
        LOG2_BR=int(math.log2(rows)),
        BT=16,
        BE=entries,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
