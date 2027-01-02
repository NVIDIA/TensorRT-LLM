# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 references for the SM90 replay decode: the whole op, its conv stage, its replay GDP step.

``replay_step`` computes one replay step by the sequential delta rule in FP64: it replays the stored
history (FP16 K and U, FP32 g) onto the FP64 checkpoint token by token, then runs the step's tokens
update by update. It shares no algebra with the kernel (no closed form, no triangular solve), and it
rounds nothing except where the replay stores a tensor: the caller rounds its U, g and fold results
to the ring and checkpoint dtypes (``commit``). ``recurrence_step`` is the same delta rule on an FP64
state carried between steps, with no ring at all: the exact trajectory the replay approximates.

``conv_stage`` is the conv, SiLU, K / Q norms and gates of ``conv.run_conv`` in FP64, and
``conv_replay_step`` the whole ``op.gdp_conv_replay`` step: the conv stage, the step's K rounded to
FP16 (the K ring's dtype, which the replay reads back), ``replay_step`` with FP64 Q, V and gates, and
the gated RMSNorm in FP64.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

F64 = torch.float64


@dataclass
class ReplayStepResult:
    """One step's FP64 results; rows of padding requests, of valid_len 0 and of tokens >= valid_len
    are zero."""

    out: torch.Tensor  # [B, T, H, 64]
    u: torch.Tensor  # [B, T, H, 3, 64] the step's U rows
    g: torch.Tensor  # [B, T, H] the step's g-ring values
    fold: torch.Tensor  # [B, H, 64, 128] the folded checkpoint of flush rows (zero otherwise)
    flush: list[bool]
    append_bank: list[int]
    append_slot: list[int]  # first slot within append_bank
    states: torch.Tensor | None  # [B, T, H, 64, 128] the state after each token, with keep_states


def rebuild(
    checkpoint: torch.Tensor,
    k_hist: torch.Tensor,
    u_hist: torch.Tensor,
    g_hist: torch.Tensor,
    entries: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The state of token ``entries - 1`` in FP64 from one item's checkpoint and history.

    checkpoint [H, 64, 128]; k_hist [H, S, 3, 128], u_hist [H, S, 3, 64], g_hist [H, S] of one bank.
    Returns (state [H, 64, 128], g of the last entry [H], 0 without history).
    """
    state = checkpoint.to(F64)
    g_prev = torch.zeros(state.shape[0], dtype=F64, device=state.device)
    for i in range(entries):
        g_i = g_hist[:, i].to(F64)
        state = torch.exp(g_i - g_prev)[:, None, None] * state + torch.einsum(
            "huv,huk->hvk", u_hist[:, i].to(F64), k_hist[:, i].to(F64)
        )
        g_prev = g_i
    return state, g_prev


def _run_tokens(state, q, k, v, log_alpha, beta, keep_states):
    """Delta rule over n tokens from ``state`` [H, 64, 128]; per-token rows [n, H, ...]."""
    tokens = q.shape[0]
    out = torch.zeros(tokens, *v.shape[1:2], v.shape[-1], dtype=F64, device=state.device)
    u_rows = torch.zeros(v.shape, dtype=F64, device=state.device)
    states = [] if keep_states else None
    for t in range(tokens):
        state = torch.exp(log_alpha[t].to(F64))[:, None, None] * state
        for update in range(k.shape[2]):
            key = k[t, :, update].to(F64)
            delta = v[t, :, update].to(F64) - torch.einsum("hvk,hk->hv", state, key)
            delta = beta[t, :, update].to(F64)[:, None] * delta
            state = state + delta[:, :, None] * key[:, None, :]
            u_rows[t, :, update] = delta
        out[t] = torch.einsum("hvk,hk->hv", state, q[t].to(F64))
        if keep_states:
            states.append(state.clone())
    return state, out, u_rows, states


def replay_step(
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
    null_block_id: int = -1,
    keep_states: bool = False,
) -> ReplayStepResult:
    """The replay step of ``gdp.gdp_replay`` in FP64, on the same arguments; reads, never writes.

    The step's K rows are read from the ring's append slots, as the kernel reads them.
    """
    batch, tokens, heads, _ = q.shape
    dv, dk = v.shape[-1], q.shape[-1]
    device = q.device
    out = torch.zeros(batch, tokens, heads, dv, dtype=F64, device=device)
    u_new = torch.zeros(batch, tokens, heads, v.shape[3], dv, dtype=F64, device=device)
    g_new = torch.zeros(batch, tokens, heads, dtype=F64, device=device)
    fold = torch.zeros(batch, heads, dv, dk, dtype=F64, device=device)
    states = (
        torch.zeros(batch, tokens, heads, dv, dk, dtype=F64, device=device) if keep_states else None
    )
    flushes, banks, slots0 = [], [], []
    for r in range(batch):
        slot = int(state_indices[r])
        entries, bank, n = int(hist_len[r]), int(hist_bank[r]), int(valid_len[r])
        flush = entries >= flush_min
        append_bank, append_slot = (1 - bank, 0) if flush else (bank, entries)
        flushes.append(flush)
        banks.append(append_bank)
        slots0.append(append_slot)
        if slot <= null_block_id or n <= 0:
            continue
        prev, g_last = rebuild(
            state[slot],
            k_ring[slot, :, bank],
            u_ring[slot, :, bank],
            g_ring[slot, :, bank],
            entries,
        )
        if flush:
            fold[r] = prev
            g_last = torch.zeros_like(g_last)
        k_rows = k_ring[slot, :, append_bank, append_slot : append_slot + n].transpose(0, 1)
        _, out_r, u_r, states_r = _run_tokens(
            prev, q[r, :n], k_rows, v[r, :n], log_alpha[r, :n], beta[r, :n], keep_states
        )
        out[r, :n] = out_r
        u_new[r, :n] = u_r
        g_new[r, :n] = g_last[None, :] + torch.cumsum(log_alpha[r, :n].to(F64), dim=0)
        if keep_states:
            for t in range(n):
                states[r, t] = states_r[t]
    return ReplayStepResult(out, u_new, g_new, fold, flushes, banks, slots0, states)


def commit(
    result: ReplayStepResult,
    state: torch.Tensor,
    k_ring: torch.Tensor,
    u_ring: torch.Tensor,
    g_ring: torch.Tensor,
    state_indices: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    null_block_id: int = -1,
) -> None:
    """Store a reference step's results the way the replay stores them, in place.

    U goes to the U ring rounded to FP16, g to the g ring in FP32 and a fold to the FP32 checkpoint
    (round to nearest from FP64). The step's K rows are already in the K ring.
    """
    for r in range(state_indices.shape[0]):
        slot, n = int(state_indices[r]), int(valid_len[r])
        if slot <= null_block_id or n <= 0:
            continue
        bank, first = result.append_bank[r], result.append_slot[r]
        u_ring[slot, :, bank, first : first + n] = result.u[r, :n].transpose(0, 1).to(u_ring.dtype)
        g_ring[slot, :, bank, first : first + n] = result.g[r, :n].transpose(0, 1).to(g_ring.dtype)
        if result.flush[r]:
            state[slot] = result.fold[r].to(state.dtype)


def recurrence_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The delta rule on one request's FP64 state [H, 64, 128] over n tokens.

    q [n, H, 128], k [n, H, 3, 128], v [n, H, 3, 64], log_alpha [n, H], beta [n, H, 3], in any float
    dtype (computed in FP64). Returns (out [n, H, 64], the state after each token [n, H, 64, 128]).
    """
    _, out, _, states = _run_tokens(state.to(F64), q, k, v, log_alpha, beta, True)
    return out, torch.stack(states)


NU, DV, DK = 3, 64, 128
C_HEAD = NU * DV + NU * DK + DK


@dataclass
class ConvStageResult:
    """The conv stage of one step in FP64; tokens >= valid_len and padding rows are zero."""

    k: torch.Tensor  # [B, T, H, 3, 128] L2-normalized
    q: torch.Tensor  # [B, T, H, 128] L2-normalized and scaled
    v: torch.Tensor  # [B, T, H, 3, 64]
    log_alpha: torch.Tensor  # [B, T, H]
    beta: torch.Tensor  # [B, T, H, 3]
    rows: list  # per live request: (conv-state line, the ring rows written, the x rows written)


def conv_stage(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    state_indices: torch.Tensor,
    ring_start: torch.Tensor,
    hist_len: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    scale: float,
    lower_bound: float | None = None,
    null_block_id: int = -1,
) -> ConvStageResult:
    """The conv stage of ``op.gdp_conv_replay`` in FP64 (``conv.py`` docstring); reads, never writes."""
    batch = state_indices.shape[0]
    tokens = x.shape[0] // batch
    heads = gate_params.shape[1]
    channels = C_HEAD * heads
    device = x.device
    k = torch.zeros(batch, tokens, heads, NU, DK, dtype=F64, device=device)
    q = torch.zeros(batch, tokens, heads, DK, dtype=F64, device=device)
    v = torch.zeros(batch, tokens, heads, NU, DV, dtype=F64, device=device)
    log_alpha = torch.zeros(batch, tokens, heads, dtype=F64, device=device)
    beta = torch.zeros(batch, tokens, heads, NU, dtype=F64, device=device)
    weight = conv_weight.to(F64)
    a_log, dt_bias = gate_params[0].to(F64), gate_params[1].to(F64)
    rows = []
    ring_rows = conv_state.shape[1]
    for r in range(batch):
        n = int(valid_len[r])
        if int(state_indices[r]) <= null_block_id or n <= 0:
            rows.append(None)
            continue
        line = int(conv_state_indices[r])
        base = int(ring_start[r]) + int(hist_len[r])
        taps = torch.stack([conv_state[line, (base + j) % ring_rows].to(F64) for j in range(3)])
        x_rows = x[r * tokens : (r + 1) * tokens, :channels]
        seq = torch.cat((taps, x_rows.to(F64)))
        z = sum(weight[:, j][None, :] * seq[j : j + tokens] for j in range(4))
        y = (z * torch.sigmoid(z))[:n]
        v_r = y[:, : NU * heads * DV].reshape(n, NU, heads, DV).transpose(1, 2)
        k_r = (
            y[:, NU * heads * DV : NU * heads * (DV + DK)].reshape(n, NU, heads, DK).transpose(1, 2)
        )
        q_r = y[:, NU * heads * (DV + DK) :].reshape(n, heads, DK)
        k[r, :n] = k_r / torch.sqrt(k_r.square().sum(-1, keepdim=True) + 1e-6)
        q[r, :n] = scale * q_r / torch.sqrt(q_r.square().sum(-1, keepdim=True) + 1e-6)
        v[r, :n] = v_r
        logits = ab[r * tokens : r * tokens + n].to(F64)
        beta[r, :n] = torch.sigmoid(logits[:, : NU * heads].reshape(n, NU, heads)).transpose(1, 2)
        gate = -torch.exp(a_log) * torch.nn.functional.softplus(logits[:, NU * heads :] + dt_bias)
        log_alpha[r, :n] = gate if lower_bound is None else gate.clamp_min(lower_bound)
        rows.append((line, [(base + 3 + t) % ring_rows for t in range(n)], x_rows[:n]))
    return ConvStageResult(k, q, v, log_alpha, beta, rows)


@dataclass
class ConvReplayResult:
    out: torch.Tensor  # [B, T, H, 64] FP64: the readouts, or their gated RMSNorm
    conv: ConvStageResult
    step: ReplayStepResult
    k_ring: torch.Tensor  # the K ring with the step's FP16 K at the append slots


def conv_replay_step(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    state: torch.Tensor,
    k_hist: torch.Tensor,
    u_hist: torch.Tensor,
    g_hist: torch.Tensor,
    state_indices: torch.Tensor,
    ring_start: torch.Tensor,
    hist_len: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    scale: float,
    hist_bank: torch.Tensor,
    flush_min: int = 9,
    null_block_id: int = -1,
    gated_norm: tuple | None = None,
    lower_bound: float | None = None,
) -> ConvReplayResult:
    """The whole ``op.gdp_conv_replay`` step in FP64 on the op's arguments; reads, never writes."""
    conv = conv_stage(
        x,
        ab,
        conv_weight,
        conv_state,
        conv_state_indices,
        gate_params,
        state_indices,
        ring_start,
        hist_len,
        valid_len,
        scale=scale,
        lower_bound=lower_bound,
        null_block_id=null_block_id,
    )
    k_ring = k_hist.clone()
    for r in range(state_indices.shape[0]):
        if conv.rows[r] is None:
            continue
        slot, entries, bank, n = (
            int(state_indices[r]),
            int(hist_len[r]),
            int(hist_bank[r]),
            int(valid_len[r]),
        )
        bank, first = (1 - bank, 0) if entries >= flush_min else (bank, entries)
        k_ring[slot, :, bank, first : first + n] = conv.k[r, :n].transpose(0, 1).to(k_ring.dtype)
    step = replay_step(
        conv.q,
        conv.v,
        conv.log_alpha,
        conv.beta,
        state,
        k_ring,
        u_hist,
        g_hist,
        state_indices,
        hist_len,
        hist_bank,
        valid_len,
        flush_min=flush_min,
        null_block_id=null_block_id,
    )
    out = step.out
    if gated_norm is not None:
        z, weight, eps = gated_norm
        batch, tokens, heads, _ = out.shape
        gate = z.to(F64).reshape(batch, tokens, heads, DV)
        y = out * gate * torch.sigmoid(gate)
        out = (
            y
            * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
            * weight.to(F64).view(heads, DV)
        )
        live = torch.zeros(batch, tokens, dtype=torch.bool, device=out.device)
        for r in range(batch):
            if conv.rows[r] is not None:
                live[r, : int(valid_len[r])] = True
        out = torch.where(live[:, :, None, None], out, torch.zeros_like(out))
    return ConvReplayResult(out, conv, step, k_ring)
