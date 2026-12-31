# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for the engine's NCCL all-to-all of token rows."""

from __future__ import annotations

from typing import Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class AlltoallvTokens(OpWrapper):
    """`(x, counts, group, rank)` -> `[len(group), counts[rank], width]`.

    Calls `trtllm::alltoallv_tokens`. Every member of `group` (global ranks, ascending) holds
    `x [sum(counts), width]`: rows of the tokens of all members in member order, member `j`
    owning `counts[j]` of them. Member `rank` (its index in `group`) receives from each member,
    in member order, that member's rows of its own tokens. It is meant for the redistribution
    of attention-DP outputs, which gives each rank the output features of all ranks for its
    rows. NCCL send and receive of bytes: exact.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="8-rank attention-DP output head: 40 rows per rank, a 32784-row vocabulary shard",
            spec=dict(counts=(40,) * 8, width=32784, dtype=torch.bfloat16),
        ),
        Cell(
            why="ragged GDP input projection decode with an idle rank, 3860 features per rank",
            spec=dict(counts=(40, 40, 0, 40, 8, 40, 40, 40), width=3860, dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill-sized GDP input projection: 2048 rows per rank",
            spec=dict(counts=(2048,) * 8, width=3860, dtype=torch.bfloat16),
        ),
        Cell(
            why="4-rank output head of the FP8 head target: a 65568-row vocabulary shard",
            spec=dict(counts=(40, 5, 40, 0), width=65568, dtype=torch.bfloat16),
        ),
    )
    note = (
        "A collective over `group`: the reference needs the inputs of all members, which the "
        "caller attaches to `x` as `x.reference_inputs`. The op raises on a wrong shape, rank or "
        "group order. Members that pass different `counts` wait in NCCL, which one rank cannot "
        "detect; the callers pass the per-rank row counts the engine publishes on every rank. "
        "The collective moves bytes, so every member also passes a contiguous CUDA `x` of the "
        "same width and dtype, the same `counts` and the same ordered `group`: another width "
        "mismatches the transfers, and another dtype of the same element size reinterprets "
        "them. These are preconditions of the caller; one rank cannot check them without a "
        "synchronization. The op needs the MPI session of the engine. The op takes `counts`, "
        "`group` and `rank` as host integers, so a CUDA graph replay repeats the transfers of "
        "its capture, and the engine's communicator for `group` must exist before a capture, "
        "from an earlier call."
    )

    def __call__(
        self, x: torch.Tensor, counts: Sequence[int], group: Sequence[int], rank: int
    ) -> torch.Tensor:
        return torch.ops.trtllm.alltoallv_tokens(
            x, [int(c) for c in counts], [int(g) for g in group], int(rank)
        )

    def reference(
        self, x: torch.Tensor, counts: Sequence[int], group: Sequence[int], rank: int
    ) -> torch.Tensor:
        """Member `rank`'s rows of every member's input, stacked in member order.

        One member does not hold the inputs of the others. The caller attaches them to `x` as
        `x.reference_inputs`, one input for each member of `group`, in member order.
        """
        parts = getattr(x, "reference_inputs", None)
        if parts is None or len(parts) != len(group):
            raise ValueError("x.reference_inputs must hold the input of each member of group")
        start = sum(int(c) for c in counts[:rank])
        return torch.stack([p[start : start + int(counts[rank])] for p in parts])


alltoallv_tokens = AlltoallvTokens()
