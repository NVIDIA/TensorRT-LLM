# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton ordered Householder recurrent kernel for GDP prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import exp

from .gdp_chunked import scatter_fp32_to_state

_VALUE_TILE = 2
_KEY_DIM = 128


@triton.jit
def _ordered_recurrence(
    Q,
    K,
    V,
    G,
    BETA,
    STATE,
    BOUNDS,
    OUT,
    Q_ROW: tl.constexpr,
    K_ROW: tl.constexpr,
    V_ROW: tl.constexpr,
    G_ROW: tl.constexpr,
    B_ROW: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    M: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
):
    sequence_head, tile = tl.program_id(0), tl.program_id(1)
    sequence, head = sequence_head // H, sequence_head % H
    first = tl.load(BOUNDS + sequence).to(tl.int64)
    stop = tl.load(BOUNDS + sequence + 1).to(tl.int64)
    key_axis = tl.arange(0, DK)
    value_axis = tile * BV + tl.arange(0, BV)
    state_ptr = (
        STATE + sequence_head.to(tl.int64) * DV * DK + key_axis[:, None] + value_axis[None, :] * DK
    )
    state = tl.full((DK, BV), 0, tl.float32) + tl.load(state_ptr)
    for token in range(first, stop):
        for substep in tl.static_range(M):
            key = tl.load(K + token * K_ROW + (substep * H + head) * DK + key_axis).to(tl.float32)
            value = tl.load(V + token * V_ROW + (substep * H + head) * DV + value_axis).to(
                tl.float32
            )
            key = key / tl.sqrt(tl.sum(key * key) + 1e-6)
            if substep == 0:
                state *= exp(tl.load(G + token * G_ROW + head).to(tl.float32))
            value -= tl.sum(state * key[:, None], 0)
            value *= tl.load(BETA + token * B_ROW + substep * H + head).to(tl.float32)
            state += key[:, None] * value[None, :]
        query = tl.load(Q + token * Q_ROW + head * DK + key_axis).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query) + 1e-6)
        query *= SCALE
        result = tl.sum(state * query[:, None], 0)
        tl.store(OUT + (token * H + head) * DV + value_axis, result)
    tl.store(state_ptr, state)


def supports_ordered_prefill(q, k, v, log_decay, beta, pool) -> bool:
    if not (q.is_cuda and q.ndim == 3 and k.ndim == 4 and v.ndim == 4):
        return False
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    return (
        q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        and log_decay.dtype == pool.dtype == torch.float32
        and key_dim == _KEY_DIM
        and value_dim % _VALUE_TILE == 0
        and k.shape == (tokens, steps, heads, key_dim)
        and v.shape == (tokens, steps, heads, value_dim)
        and beta.shape == (tokens, steps, heads)
        and log_decay.shape == (tokens, heads)
        and q.stride()[1:] == (key_dim, 1)
        and k.stride()[1:] == (heads * key_dim, key_dim, 1)
        and v.stride()[1:] == (heads * value_dim, value_dim, 1)
        and all(t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0 for t in (q, k, v))
        and beta.stride()[1:] == (heads, 1)
        and log_decay.stride(1) == 1
        and pool.ndim == 4
        and pool.shape[1:] == (heads, value_dim, key_dim)
        and pool.stride()[1:] == (value_dim * key_dim, key_dim, 1)
    )


def ordered_prefill(
    q,
    k,
    v,
    log_decay,
    beta,
    pool,
    slots,
    resumed,
    bounds,
    *,
    prepared_state: bool = False,
) -> torch.Tensor:
    """Ordered Householder GDP prefill updating ``pool[slots]`` (or ``pool`` in place)."""
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    if not bounds.is_contiguous():
        bounds = bounds.contiguous()
    if prepared_state:
        # Caller already gathered resumed states and zeroed fresh rows into contiguous FP32 ``pool``.
        initial = pool if pool.is_contiguous() else pool.contiguous()
    else:
        safe_slots = slots.clamp(min=0).long()
        valid = (slots >= 0) & resumed.bool()
        initial = torch.where(valid[:, None, None, None], pool[safe_slots], 0.0)
    out = q.new_empty((tokens, heads, value_dim))
    if slots.numel() > 0:
        _ordered_recurrence[(slots.numel() * heads, value_dim // _VALUE_TILE)](
            q,
            k,
            v,
            log_decay,
            beta,
            initial,
            bounds,
            out,
            Q_ROW=q.stride(0),
            K_ROW=k.stride(0),
            V_ROW=v.stride(0),
            G_ROW=log_decay.stride(0),
            B_ROW=beta.stride(0),
            H=heads,
            DK=key_dim,
            DV=value_dim,
            M=steps,
            BV=_VALUE_TILE,
            SCALE=key_dim**-0.5,
            num_warps=1,
            num_stages=3,
        )
        if prepared_state:
            if initial.data_ptr() != pool.data_ptr():
                pool.copy_(initial)
        else:
            scatter_fp32_to_state(initial, pool, slots)
    return out
