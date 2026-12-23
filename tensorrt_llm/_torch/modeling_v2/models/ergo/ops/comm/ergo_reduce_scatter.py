# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exchange BF16 row blocks and sum the contributions on their owning ranks."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter


class ErgoReduceScatter(OpWrapper):
    """Rank is the index in the sorted group. Each output row is rounded only after summation."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="paired shared expert", spec=dict(world=2, rows=54)),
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
    ) -> torch.Tensor:
        if process_group is not None:
            # The token exchange requires an MPI session. Widen before c10d's same-dtype sum.
            return reducescatter(x.float(), sizes, group, process_group).to(x.dtype)
        counts = sizes if sizes is not None else [x.shape[0] // len(group)] * len(group)
        # Each peer sends just the rows for this rank. NCCL transports bytes, not partial sums.
        parts = torch.ops.trtllm.alltoallv_tokens(x, counts, group, rank)
        return parts.sum(dim=0, dtype=torch.float32).to(x.dtype)

    def reference(self, contributions_to_this_slice: Sequence[torch.Tensor]) -> torch.Tensor:
        return reducescatter.reference(contributions_to_this_slice)

    def is_valid(
        self,
        x: torch.Tensor,
        sizes: list[int] | None,
        group: list[int],
        rank: int,
        process_group: object | None = None,
    ) -> None:
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert 0 <= rank < len(group) and group == sorted(set(group))
        assert sizes is None or all(n >= 0 for n in sizes)
        reducescatter.is_valid(x, sizes, group, process_group)


ergo_reduce_scatter = ErgoReduceScatter()
