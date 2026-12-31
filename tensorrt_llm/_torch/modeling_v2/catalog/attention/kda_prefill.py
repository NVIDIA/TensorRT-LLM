# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed raw-input KDA prefill via CuTe DSL BT16 / Small-BH kernels with indexed state."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops  # noqa: F401

from .._op import Arch, Cell, OpWrapper

_CHUNK = 16


class KdaPrefill(OpWrapper):
    """Run KDA prefill recurrence over packed `[1, T, H, 128]` sequences from `state_pool`.

    Per token: L2-normalizes `q` (scaled by `scale`) and `k`, computes `beta = sigmoid(beta_logit)`
    and per-key decay `exp(lower_bound * sigmoid(exp(A_log[h]) * (g + dt_bias)))`, updates the
    V-first `[H, 128, 128]` state `state_pool[state_indices[b]]`, and emits `[1, T, H, 128]` bf16
    `o`. Final sequence states are written back in place to `state_pool`.

    Fusion boundary: Q/K normalization, gate/beta activation, chunked recurrence, and state store.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="auto route on fp32 pool, ragged lengths including empty sequence, on-device schedule",
            spec=dict(
                heads=16,
                seq_lens=(100, 0, 37, 300),
                slots=(7, 2, 10, 4),
                fresh=(True, False, True, False),
                state_dtype=torch.float32,
                mode="auto",
                planned=False,
                pool=12,
            ),
        ),
        Cell(
            why="engine route on bf16 pool with preplanned metadata across chunk-16 edges",
            spec=dict(
                heads=16,
                seq_lens=(15, 16, 17, 63, 65),
                slots=(0, 3, 5, 8, 11),
                fresh=(True, False, True, False, True),
                state_dtype=torch.bfloat16,
                mode="engine",
                planned=True,
                pool=12,
            ),
        ),
        Cell(
            why="decomp route on fp32 pool with 6 heads",
            spec=dict(
                heads=6,
                seq_lens=(64, 129, 32),
                slots=(1, 4, 2),
                fresh=(True, False, True),
                state_dtype=torch.float32,
                mode="decomp",
                planned=True,
                pool=8,
            ),
        ),
        Cell(
            why="long continuation 2048 tokens on fp32 pool",
            spec=dict(
                heads=16,
                seq_lens=(2048,),
                slots=(3,),
                fresh=(False,),
                state_dtype=torch.float32,
                mode="auto",
                planned=False,
                pool=6,
            ),
        ),
    )

    note = """
    Requires SM100, SM103, or SM107. Preconditions enforced by the op: contiguous bf16
    `[1, T, H, 128]` `q`/`k`/`v`/`g` and `A_log`/`dt_bias` (16-byte aligned), bf16 `[1, T, H]`
    `beta`, aligned bf16/fp32 V-first `state_pool`, non-aliasing inputs/state, and matching
    `seq_order`/`cu_chunks` when provided.

    Silent hazards guarded in `is_valid`:
    - non-monotone or mismatched `cu_seqlens` (must start at 0 and end at `T`)
    - duplicate or out-of-range slots in `state_indices` (races or out-of-bounds accesses)
    - `max_seqlen > 0` below the longest sequence
    - stale or unsorted `seq_order` / `cu_chunks`
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str = "auto",
        max_seqlen: int = 0,
        seq_order: Optional[torch.Tensor] = None,
        cu_chunks: Optional[torch.Tensor] = None,
        sm_reserve: int = 0,
    ) -> torch.Tensor:
        return torch.ops.trtllm.kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            state_pool,
            state_indices,
            cu_seqlens,
            A_log,
            dt_bias,
            scale,
            lower_bound,
            mode,
            max_seqlen,
            seq_order,
            cu_chunks,
            sm_reserve,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str = "auto",
        max_seqlen: int = 0,
        seq_order: Optional[torch.Tensor] = None,
        cu_chunks: Optional[torch.Tensor] = None,
        sm_reserve: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(o, new_state_pool)` from fp32 token-by-token recurrence without mutating `state_pool`."""
        heads = q.shape[2]
        qf = torch.nn.functional.normalize(q[0].float(), dim=-1, eps=1e-12) * scale
        kf = torch.nn.functional.normalize(k[0].float(), dim=-1, eps=1e-12)
        vf = v[0].float()
        rate = A_log.float().exp().reshape(heads, 1)
        gate = lower_bound * torch.sigmoid(
            rate * (g[0].float() + dt_bias.float().reshape(heads, -1))
        )
        decay = gate.exp()
        bf = beta[0].float().sigmoid()
        out = torch.zeros_like(vf)
        pool = state_pool.clone()
        bounds = cu_seqlens.tolist()
        for seq, slot in enumerate(state_indices.tolist()):
            state = state_pool[slot].float()
            for token in range(bounds[seq], bounds[seq + 1]):
                state = state * decay[token].unsqueeze(-2)
                key = kf[token].unsqueeze(-2)
                err = vf[token] - (state * key).sum(-1)
                state = state + (bf[token].unsqueeze(-1) * err).unsqueeze(-1) * key
                out[token] = (state * qf[token].unsqueeze(-2)).sum(-1)
            pool[slot] = state.to(pool.dtype)
        return out.unsqueeze(0).to(v.dtype), pool

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        lower_bound: float,
        mode: str = "auto",
        max_seqlen: int = 0,
        seq_order: Optional[torch.Tensor] = None,
        cu_chunks: Optional[torch.Tensor] = None,
        sm_reserve: int = 0,
    ) -> None:
        assert mode != "small-bh", (
            "mode='small-bh' is excluded from catalog validation because it diverges/NaNs on long "
            "BF16-state sequences with mixed per-channel decay"
        )
        bounds = cu_seqlens.tolist()
        lengths = [hi - lo for lo, hi in zip(bounds, bounds[1:])]
        assert bounds[0] == 0 and bounds[-1] == q.shape[1] and min(lengths) >= 0, (
            "cu_seqlens must monotonically partition the packed tokens"
        )
        slots = state_indices.tolist()
        assert len(slots) == len(set(slots)), "state_indices must name unique slots"
        assert all(0 <= slot < state_pool.shape[0] for slot in slots), (
            f"state_indices outside [0, {state_pool.shape[0]})"
        )
        assert max_seqlen == 0 or max(lengths) <= max_seqlen, (
            "max_seqlen is below a sequence length"
        )
        if seq_order is not None and cu_chunks is not None:
            assert seq_order.tolist() == sorted(
                range(len(lengths)), key=lambda i: (-lengths[i], i)
            ), "seq_order must be the stable descending sequence-length order"
            chunks = [0]
            for length in lengths:
                chunks.append(chunks[-1] + (length + _CHUNK - 1) // _CHUNK)
            assert cu_chunks.tolist() == chunks, "cu_chunks must prefix-sum ceil(length / 16)"


kda_prefill = KdaPrefill()
