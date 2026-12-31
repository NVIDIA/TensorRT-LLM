# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch Lamport peer-memory subgroup all-to-all + LSE attention merge."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.distributed.ll_exchange import TPGroupExchange

from .._op import Arch, Cell, OpWrapper


def build_tp_group_exchange(
    mapping,
    group_size: int,
    max_bytes: int,
    max_merge_rows: int,
    num_channels: int = 4,
) -> Optional[TPGroupExchange]:
    """Collectively create ``TPGroupExchange`` for TP subgroups of ``group_size``."""
    return TPGroupExchange.create(
        mapping,
        group_size=group_size,
        max_bytes=max_bytes,
        max_merge_rows=max_merge_rows,
        num_channels=num_channels,
    )


class TpGroupAlltoallMerge(OpWrapper):
    """Subgroup peer-memory all-to-all of partial attention ``(o, lse)`` followed by LSE merge.

    Exchanges partial outputs ``o [G, P, T, Hh, D]`` and log-sum-exp ``lse [G, P, T, Hh]``
    across ``G`` subgroup members, writing merged head-parallel ``[T, Hh, D]`` BF16 (or FP8).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP2 subgroup P=1 KV-replica split attention merge, 4 heads x 128",
            spec=dict(world=2, group_size=2, p=1, t=8, hh=4, d=128),
        ),
        Cell(
            why="TP4 subgroup (G=2) P=2 split attention merge, 8 heads x 256",
            spec=dict(world=4, group_size=2, p=2, t=6, hh=8, d=256),
        ),
        Cell(
            why="TP4 full-group (G=4) P=1 decode merge, 4 heads x 128",
            spec=dict(world=4, group_size=4, p=1, t=12, hh=4, d=128),
        ),
    )

    note = """
    Wraps ``TPGroupExchange.alltoall_merge`` (``distributed/ll_exchange.py``). Requires BF16
    ``o [G, P, T, Hh, D]`` (``D/2`` power of two >= 16, dense Hh/D, even outer strides), FP32
    ``lse [G, P, T, Hh]``, and ``rows * P`` within the channel capacity.
    """

    def __call__(
        self,
        exchange: TPGroupExchange,
        o: torch.Tensor,
        lse: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        channel: int = 0,
        gate: Optional[torch.Tensor] = None,
        extra_o: Optional[torch.Tensor] = None,
        extra_lse: Optional[torch.Tensor] = None,
        out_fp8: Optional[torch.Tensor] = None,
        out_scale: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        pushed: bool = False,
        early_trigger: bool = True,
    ) -> torch.Tensor:
        return exchange.alltoall_merge(
            o,
            lse,
            out=out,
            channel=channel,
            gate=gate,
            extra_o=extra_o,
            extra_lse=extra_lse,
            out_fp8=out_fp8,
            out_scale=out_scale,
            valid=valid,
            pushed=pushed,
            early_trigger=early_trigger,
        )

    def reference(
        self,
        all_member_o: Sequence[torch.Tensor],
        all_member_lse: Sequence[torch.Tensor],
        member_idx: int,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Collective exception: exact FP32 LSE-weighted merge for ``member_idx``."""
        g_size = len(all_member_o)
        o_stack = torch.stack([t.float() for t in all_member_o], dim=0)[:, member_idx]
        lse_stack = torch.stack([t.float() for t in all_member_lse], dim=0)[:, member_idx]
        if o_stack.dim() == 4:
            o_stack = o_stack.unsqueeze(1)
        if lse_stack.dim() == 3:
            lse_stack = lse_stack.unsqueeze(1)
        # o_stack: [G, P, T, Hh, D], lse_stack: [G, P, T, Hh] -> flatten (G, P)
        _, _, t_len, hh, d_len = o_stack.shape
        o_gp = o_stack.reshape(g_size * o_stack.shape[1], t_len, hh, d_len)
        lse_gp = lse_stack.reshape(g_size * lse_stack.shape[1], t_len, hh)
        m_val = lse_gp.amax(dim=0, keepdim=True)
        w = torch.where(
            lse_gp > -float("inf"),
            torch.exp2(lse_gp - torch.where(torch.isfinite(m_val), m_val, 0.0)),
            torch.zeros_like(lse_gp),
        )
        den = w.sum(dim=0)
        num = (torch.where(w > 0, w, torch.zeros_like(w)).unsqueeze(-1) * o_gp).sum(dim=0)
        res = torch.where(den.unsqueeze(-1) > 0, num / den.clamp_min(1e-30).unsqueeze(-1), 0.0)
        if gate is not None:
            res = res * torch.sigmoid(gate.float())
        return res.bfloat16()

    def is_valid(
        self,
        exchange: TPGroupExchange,
        o: torch.Tensor,
        lse: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        channel: int = 0,
        gate: Optional[torch.Tensor] = None,
        extra_o: Optional[torch.Tensor] = None,
        extra_lse: Optional[torch.Tensor] = None,
        out_fp8: Optional[torch.Tensor] = None,
        out_scale: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        pushed: bool = False,
        early_trigger: bool = True,
    ) -> None:
        del gate, extra_o, extra_lse, out_scale, valid, early_trigger
        assert 0 <= channel < exchange.num_channels, f"channel {channel} out of range"
        if o.dim() == 4:
            o = o.unsqueeze(1)
        if lse.dim() == 3:
            lse = lse.unsqueeze(1)
        g_size = exchange.group_size
        assert o.dim() == 5 and o.shape[0] == g_size and o.dtype == torch.bfloat16
        _, p_cnt, t_len, hh, d_len = o.shape
        assert p_cnt in (1, 2), f"expected 1 or 2 partials, got {p_cnt}"
        assert not (pushed and p_cnt != 1), "pushed=True requires P=1"
        assert o.stride(4) == 1 and o.stride(3) == d_len
        assert d_len >= 32 and d_len % 2 == 0 and ((d_len // 2) & (d_len // 2 - 1)) == 0
        assert tuple(lse.shape) == (g_size, p_cnt, t_len, hh) and lse.dtype == torch.float32
        assert out is not None or out_fp8 is not None
        rows = t_len * hh
        lse_base = exchange.max_words - exchange.max_merge_rows
        assert rows * p_cnt <= exchange.max_merge_rows and rows * p_cnt * (d_len // 2) <= lse_base


tp_group_alltoall_merge = TpGroupAlltoallMerge()
