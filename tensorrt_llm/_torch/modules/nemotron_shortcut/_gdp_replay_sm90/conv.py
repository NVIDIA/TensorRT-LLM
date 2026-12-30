# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ring-aware conv for SM90 in Triton: the kernel in front of the replay GDP (``gdp.py``).

The contract is that of ``gdp_conv_replay_kernels/conv.py`` with banked rings. For every live
(request r, head h) item (state_indices[r] > null_block_id and valid_len[r] = n > 0):

  * the causal conv of width 4, no bias, SiLU on every conv channel of the head (V 3 x 64, K 3 x 128,
    Q 128): z_t = sum_j w[c, j] seq[t + j][c] over seq = [3 conv-state taps, x_0 .. x_{T-1}], y_t =
    SiLU(z_t), in FP32;
  * K: y / sqrt(sum(y^2) + 1e-6) in FP32, rounded to FP16 into the K ring's append slot of token t:
    S (1 - bank) + t on a flush step (hist_len >= flush_min), S bank + hist_len + t otherwise;
  * Q: scale y / sqrt(sum(y^2) + 1e-6) -> FP16 q_buf; V: y -> FP16 v_buf;
  * the gates from the raw in_proj logits, in FP32: beta = sigmoid(b), log_alpha =
    -exp(A_log) softplus(a + dt_bias) with a log1p-accurate softplus, then max(., lower_bound);
  * the conv-state update: row (ring_start + hist_len + 3 + t) mod R_c <- x_t (raw BF16), t < n.

Tokens t >= n are computed but never stored; padding rows are not touched. Every program reads its
head's taps before it stores the same channels' new rows, so R_c = T + 2 is enough (the last token's
row is the tap-0 row, read first), as in the SM100 kernel. The threads of a program load and store
different tokens' rows, so a barrier separates each channel group's tap loads from its row stores.

In x, the conv weight and the conv-state rows the channels are householder-major: V (u H + h) 64 + d,
K 192 H + (u H + h) 128 + d, Q 576 H + h 128 + d. The gate logits are ab[:, u H + h] (b) and
ab[:, 3 H + h] (a).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

DK = 128
DV = 64
NU = 3
C_HEAD = NU * DV + NU * DK + DK


@triton.jit
def _softplus(z):
    # z if z > 20 else log1p(exp(z)); log1p as log(s) e / (s - 1), and e itself once 1 + e rounds to 1.
    e = tl.exp(tl.minimum(z, 20.0))
    s = 1.0 + e
    d = s - 1.0
    lg = tl.log(s) * (e / tl.where(d == 0.0, 1.0, d))
    return tl.where(z > 20.0, z, tl.where(d == 0.0, e, lg))


@triton.jit
def _silu(z):
    return z / (1.0 + tl.exp(-z))


@triton.jit
def _conv_group(
    x_req,
    sx_row,
    line_ptr,
    scs_row,
    conv_weight,
    scw_c,
    scw_j,
    base,
    channel,
    o_t,
    t_in,
    ROWS: tl.constexpr,
):
    """SiLU(conv) of one channel group for every token of the tile (FP32), and its raw x rows."""
    acc = tl.zeros([o_t.shape[0], channel.shape[0]], dtype=tl.float32)
    raw = tl.zeros([o_t.shape[0], channel.shape[0]], dtype=tl.bfloat16)
    for j in tl.static_range(4):
        w = tl.load(conv_weight + channel * scw_c + j * scw_j).to(tl.float32)
        src = o_t + j
        is_tap = src < 3
        tap = tl.load(
            line_ptr + ((base + src) % ROWS)[:, None] * scs_row + channel[None, :],
            mask=(is_tap & t_in)[:, None],
            other=0.0,
        )
        xv = tl.load(
            x_req + (src - 3)[:, None] * sx_row + channel[None, :],
            mask=((~is_tap) & t_in)[:, None],
            other=0.0,
        )
        if j == 3:
            raw = xv
        acc += w[None, :] * tl.where(is_tap[:, None], tap, xv).to(tl.float32)
    return _silu(acc), raw


@triton.jit
def _conv_kernel(
    x,
    ab,
    conv_weight,
    conv_state,
    conv_state_indices,
    gate_params,
    k_ring,
    q_buf,
    v_buf,
    log_alpha,
    beta,
    state_indices,
    ring_start,
    hist_len,
    hist_bank,
    valid_len,
    sx_row,
    sab_row,
    scw_c,
    scw_j,
    scs_line,
    scs_row,
    sk_slot,
    sk_h,
    sk_e,
    sk_u,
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
    scale,
    lower_bound,
    T: tl.constexpr,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    BANK: tl.constexpr,
    FLUSH_MIN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    BT: tl.constexpr,
    NU: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
):
    item = tl.program_id(0)
    i_b = item // H
    i_h = item % H
    b64 = i_b.to(tl.int64)
    slot = tl.load(state_indices + i_b)
    n = tl.load(valid_len + i_b)
    if (slot > NULL_BLOCK_ID) & (n > 0):
        slot64 = slot.to(tl.int64)
        line_ptr = conv_state + tl.load(conv_state_indices + i_b).to(tl.int64) * scs_line
        p_hist = tl.load(hist_len + i_b)
        bank = tl.load(hist_bank + i_b)
        base = tl.load(ring_start + i_b) + p_hist
        append0 = tl.where(p_hist >= FLUSH_MIN, (1 - bank) * BANK, bank * BANK + p_hist)
        o_t = tl.arange(0, BT)
        t_in = o_t < T
        t_live = o_t < n
        x_req = x + b64 * T * sx_row
        new_rows = (base + 3 + o_t) % ROWS

        # Gates of the head's tokens.
        ab_rows = ab + (b64 * T + o_t) * sab_row
        a = tl.load(ab_rows + NU * H + i_h, mask=t_in, other=0.0).to(tl.float32)
        la = -tl.exp(tl.load(gate_params + i_h)) * _softplus(a + tl.load(gate_params + H + i_h))
        if HAS_LOWER_BOUND:
            la = tl.maximum(la, lower_bound)
        tl.store(log_alpha + b64 * sa_b + o_t * sa_t + i_h * sa_h, la, mask=t_live)
        for u in tl.static_range(NU):
            logit = tl.load(ab_rows + u * H + i_h, mask=t_in, other=0.0).to(tl.float32)
            tl.store(
                beta + b64 * sb_b + o_t * sb_t + i_h * sb_h + u * sb_u,
                1.0 / (1.0 + tl.exp(-logit)),
                mask=t_live,
            )

        # V: three groups of 64 channels.
        o_dv = tl.arange(0, DV)
        for u in tl.static_range(NU):
            channel = (u * H + i_h) * DV + o_dv
            y, raw = _conv_group(
                x_req,
                sx_row,
                line_ptr,
                scs_row,
                conv_weight,
                scw_c,
                scw_j,
                base,
                channel,
                o_t,
                t_in,
                ROWS,
            )
            tl.store(
                v_buf + b64 * sv_b + o_t[:, None] * sv_t + i_h * sv_h + u * sv_u + o_dv[None, :],
                y.to(tl.float16),
                mask=t_live[:, None],
            )
            # Other threads may still read this group's taps: with R_c = T + 2 the last token's row is
            # the tap-0 row.
            tl.debug_barrier()
            tl.store(
                line_ptr + new_rows[:, None] * scs_row + channel[None, :], raw, mask=t_live[:, None]
            )

        # K: three groups of 128 channels, L2-normalized per token, into the K ring.
        o_dk = tl.arange(0, DK)
        k_base = k_ring + slot64 * sk_slot + i_h * sk_h
        for u in tl.static_range(NU):
            channel = NU * H * DV + (u * H + i_h) * DK + o_dk
            y, raw = _conv_group(
                x_req,
                sx_row,
                line_ptr,
                scs_row,
                conv_weight,
                scw_c,
                scw_j,
                base,
                channel,
                o_t,
                t_in,
                ROWS,
            )
            inv = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) + 1e-6)
            tl.store(
                k_base + (append0 + o_t)[:, None] * sk_e + u * sk_u + o_dk[None, :],
                (y * inv[:, None]).to(tl.float16),
                mask=t_live[:, None],
            )
            # Other threads may still read this group's taps: with R_c = T + 2 the last token's row is
            # the tap-0 row.
            tl.debug_barrier()
            tl.store(
                line_ptr + new_rows[:, None] * scs_row + channel[None, :], raw, mask=t_live[:, None]
            )

        # Q: one group of 128 channels, L2-normalized and scaled.
        channel = NU * H * (DV + DK) + i_h * DK + o_dk
        y, raw = _conv_group(
            x_req,
            sx_row,
            line_ptr,
            scs_row,
            conv_weight,
            scw_c,
            scw_j,
            base,
            channel,
            o_t,
            t_in,
            ROWS,
        )
        inv = scale / tl.sqrt(tl.sum(y * y, axis=1) + 1e-6)
        tl.store(
            q_buf + b64 * sq_b + o_t[:, None] * sq_t + i_h * sq_h + o_dk[None, :],
            (y * inv[:, None]).to(tl.float16),
            mask=t_live[:, None],
        )
        tl.debug_barrier()
        tl.store(
            line_ptr + new_rows[:, None] * scs_row + channel[None, :], raw, mask=t_live[:, None]
        )


def run_conv(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    k_ring: torch.Tensor,
    q_buf: torch.Tensor,
    v_buf: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state_indices: torch.Tensor,
    ring_start: torch.Tensor,
    hist_len: torch.Tensor,
    hist_bank: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    tokens: int,
    heads: int,
    scale: float,
    flush_min: int,
    lower_bound: float | None,
    null_block_id: int,
) -> None:
    """Launch the conv; shapes are the caller's (``op.gdp_conv_replay`` checks them).

    q_buf [B, T, H, 128] and v_buf [B, T, H, 3, 64] may be strided views; k_ring is the banked
    [pool, H, 2, S, 3, 128] ring with adjacent banks (merged with its slot stride).
    """
    batch = state_indices.shape[0]
    _conv_kernel[(batch * heads,)](
        x,
        ab,
        conv_weight,
        conv_state,
        conv_state_indices,
        gate_params,
        k_ring,
        q_buf,
        v_buf,
        log_alpha,
        beta,
        state_indices,
        ring_start,
        hist_len,
        hist_bank,
        valid_len,
        x.stride(0),
        ab.stride(0),
        conv_weight.stride(0),
        conv_weight.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        k_ring.stride(0),
        k_ring.stride(1),
        k_ring.stride(3),
        k_ring.stride(4),
        q_buf.stride(0),
        q_buf.stride(1),
        q_buf.stride(2),
        v_buf.stride(0),
        v_buf.stride(1),
        v_buf.stride(2),
        v_buf.stride(3),
        log_alpha.stride(0),
        log_alpha.stride(1),
        log_alpha.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        beta.stride(3),
        float(scale),
        0.0 if lower_bound is None else float(lower_bound),
        T=tokens,
        H=heads,
        ROWS=conv_state.shape[1],
        BANK=k_ring.shape[3],
        FLUSH_MIN=int(flush_min),
        NULL_BLOCK_ID=int(null_block_id),
        HAS_LOWER_BOUND=lower_bound is not None,
        BT=16,
        NU=NU,
        DV=DV,
        DK=DK,
        num_warps=4,
    )
