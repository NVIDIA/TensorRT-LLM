# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exchange BF16 row blocks and sum the contributions on their owning ranks."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter


class ErgoReduceScatter(OpWrapper):
    """Reduce the row block for this rank in the sorted group.

    With `defer_sum`, return the two BF16 contributions in rank order for the FFN join.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="paired shared expert", spec=dict(world=2, rows=54)),
        Cell(why="shared rows for the FFN join", spec=dict(world=2, rows=72, defer_sum=True)),
        Cell(why="tray-local draft MLP", spec=dict(world=4, rows=64)),
        Cell(why="uneven context with an idle rank", spec=dict(world=8, rows=None)),
        Cell(why="gathered generation experts", spec=dict(world=16, rows=9)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        sizes: list[int] | None,
        group: list[int],
        rank: int,
        process_group: object | None = None,
        *,
        defer_sum: bool = False,
    ) -> torch.Tensor:
        if process_group is not None:
            # The token exchange requires an MPI session. Widen before c10d's same-dtype sum.
            return reducescatter(x.float(), sizes, group, process_group).to(x.dtype)
        counts = sizes if sizes is not None else [x.shape[0] // len(group)] * len(group)
        # Each peer sends just the rows for this rank. NCCL transports bytes, not partial sums.
        parts = torch.ops.trtllm.alltoallv_tokens(x, counts, group, rank)
        return parts if defer_sum else parts.sum(dim=0, dtype=torch.float32).to(x.dtype)

    def reference(
        self, contributions_to_this_slice: Sequence[torch.Tensor], *, defer_sum: bool = False
    ) -> torch.Tensor:
        if defer_sum:
            return torch.stack(tuple(contributions_to_this_slice))
        return reducescatter.reference(contributions_to_this_slice)

    def is_valid(
        self,
        x: torch.Tensor,
        sizes: list[int] | None,
        group: list[int],
        rank: int,
        process_group: object | None = None,
        *,
        defer_sum: bool = False,
    ) -> None:
        if defer_sum:
            assert len(group) == 2 and sizes is None and process_group is None
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert 0 <= rank < len(group) and group == sorted(set(group))
        assert sizes is None or all(n >= 0 for n in sizes)
        reducescatter.is_valid(x, sizes, group, process_group)


ergo_reduce_scatter = ErgoReduceScatter()
