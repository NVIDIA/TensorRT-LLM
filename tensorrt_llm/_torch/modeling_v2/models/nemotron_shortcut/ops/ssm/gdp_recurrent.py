# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ordered Householder recurrent GDP prefill."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_recurrent import ordered_prefill, supports_ordered_prefill


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    val = x.float()
    return val * torch.rsqrt(val.square().sum(-1, keepdim=True) + 1e-6)


def gdp_prefill_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    """Compute the pure PyTorch GDP prefill recurrence and write non-negative slots to ``pool``."""
    tokens, heads, key_dim = q.shape
    steps, value_dim = v.shape[1], v.shape[-1]
    scale = key_dim**-0.5
    out = torch.empty((tokens, heads, value_dim), dtype=q.dtype, device=q.device)
    starts = bounds.tolist()
    for start, end, slot, is_resumed in zip(starts, starts[1:], slots.tolist(), resumed.tolist()):
        state = (
            pool[slot].float().clone()
            if (slot >= 0 and is_resumed)
            else torch.zeros((heads, value_dim, key_dim), dtype=torch.float32, device=q.device)
        )
        for tok in range(start, end):
            state = state * log_decay[tok].float().exp()[:, None, None]
            for sub in range(steps):
                key = _l2_normalize(k[tok, sub])
                val = v[tok, sub].float() - (state * key[:, None]).sum(-1)
                val = val * beta[tok, sub].float()[:, None]
                state = state + val[:, :, None] * key[:, None]
            query = _l2_normalize(q[tok]) * scale
            out[tok] = (state * query[:, None]).sum(-1).to(out.dtype)
        if slot >= 0:
            pool[slot].copy_(state.to(pool.dtype))
    return out


class GdpOrderedPrefill(OpWrapper):
    """Ordered Householder recurrent GDP prefill with per-slot FP32 state updates."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="mixed fresh and resumed sequences",
            spec=dict(lengths=(2, 5), heads=4, m=3, slots=(0, 1), resumed=(True, False)),
        ),
        Cell(
            why="single-token resumed chunk with inactive slot",
            spec=dict(lengths=(1, 3), heads=8, m=3, slots=(0, -1), resumed=(True, False)),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        bounds: torch.Tensor,
        *,
        prepared_state: bool = False,
    ) -> torch.Tensor:
        return ordered_prefill(
            q, k, v, log_decay, beta, pool, slots, resumed, bounds, prepared_state=prepared_state
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        bounds: torch.Tensor,
        *,
        prepared_state: bool = False,
    ) -> torch.Tensor:
        if prepared_state:
            seq_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
            all_resumed = torch.ones(slots.numel(), device=resumed.device, dtype=torch.bool)
            return gdp_prefill_reference(
                q, k, v, log_decay, beta, pool, seq_slots, all_resumed, bounds
            )
        return gdp_prefill_reference(q, k, v, log_decay, beta, pool, slots, resumed, bounds)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        bounds: torch.Tensor,
        *,
        prepared_state: bool = False,
    ) -> None:
        assert supports_ordered_prefill(q, k, v, log_decay, beta, pool)
        assert slots.ndim == 1 and resumed.ndim == 1
        assert bounds.ndim == 1 and bounds.is_contiguous()
        assert bounds.numel() == slots.numel() + 1 and resumed.numel() == slots.numel()
        if prepared_state:
            assert pool.is_contiguous() and pool.shape[0] == slots.numel()


gdp_ordered_prefill = GdpOrderedPrefill()

__all__ = [
    "GdpOrderedPrefill",
    "gdp_ordered_prefill",
    "gdp_prefill_reference",
    "ordered_prefill",
    "supports_ordered_prefill",
]
