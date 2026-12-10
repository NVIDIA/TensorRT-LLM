# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog contract for a head-group Ulysses copy-engine exchange."""

from collections.abc import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransport
from tensorrt_llm._torch.visual_gen.parallel.ulysses_ce_exchange import (
    ulysses_ce_exchange as _exchange_head_groups,
)

__all__ = ["ulysses_ce_exchange"]


class UlyssesCeExchange(OpWrapper):
    """Exchange rank-local rows for head groups, run attention, and restore rows.

    The caller owns eligibility, graph warmup, and transport reservation. The
    operation runs only after those checks succeed.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Two-rank BF16 exchange with two attention head groups",
            spec=dict(rows=3, local_heads=2, dim=16, groups=(1, 1)),
        ),
        Cell(
            why="Two-rank BF16 exchange with uneven attention head groups",
            spec=dict(rows=3, local_heads=3, dim=16, groups=(1, 2)),
        ),
    )

    def __call__(
        self,
        transport: CeTransport,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        groups: tuple[int, ...],
        forward_head_group: Callable[..., torch.Tensor],
        *,
        heads_first: bool,
        **kwargs,
    ) -> torch.Tensor:
        return _exchange_head_groups(
            transport,
            q,
            k,
            v,
            groups,
            forward_head_group,
            heads_first=heads_first,
            **kwargs,
        )

    def reference(
        self,
        per_rank_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
        groups: tuple[int, ...],
        forward_head_group: Callable[..., torch.Tensor],
        *,
        heads_first: bool,
        **kwargs,
    ) -> torch.Tensor:
        """Compute every head owner's group from all ranks' rows, then select this rank's rows."""
        size = len(per_rank_qkv)
        batch, rows, heads, _ = per_rank_qkv[rank][0].shape
        local_heads = heads // size
        call_kwargs = dict(kwargs, batch_size=batch, seq_len=size * rows, seq_len_kv=size * rows)
        output = []
        for owner in range(size):
            offset = 0
            for width in groups:
                qkv = [
                    torch.cat(
                        [
                            shard[part].narrow(2, owner * local_heads + offset, width)
                            for shard in per_rank_qkv
                        ],
                        dim=1,
                    )
                    for part in range(3)
                ]
                if heads_first:
                    qkv = [tensor.transpose(1, 2) for tensor in qkv]
                out = forward_head_group(q=qkv[0], k=qkv[1], v=qkv[2], **call_kwargs)
                if heads_first:
                    out = out.transpose(1, 2)
                output.append(out.narrow(1, rank * rows, rows))
                offset += width
        return torch.cat(output, dim=2)

    def is_valid(
        self,
        transport: CeTransport,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        groups: tuple[int, ...],
        forward_head_group: Callable[..., torch.Tensor],
        *,
        heads_first: bool,
        **kwargs,
    ) -> None:
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.device == k.device == v.device
        assert q.shape[2] % transport.pool.world_size == 0
        assert groups and all(width > 0 for width in groups)
        assert sum(groups) == q.shape[2] // transport.pool.world_size


ulysses_ce_exchange = UlyssesCeExchange()
