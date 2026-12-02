# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather every rank's rows into one tensor via the trtllm allgather op.

Target copy of ``catalog/comm/allgather.py`` with cells at this checkpoint's width.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Allgather(OpWrapper):
    """Gather `input` from every rank in `group`, concatenated along dim 0.

    `sizes` gives each rank's `input.shape[0]` in ascending rank order, or is `None`
    when every rank holds the same number of rows. The result is a fresh tensor.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one row per rank, trailing 3072",
            spec=dict(rows=1, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="64-row end: a padded batch, trailing 3072",
            spec=dict(rows=64, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="prefill chunk: 5120 rows, trailing 3072",
            spec=dict(rows=5120, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="eager attention-DP step, uneven rows per rank: [1, 5, 9, 13]",
            spec=dict(rows=None, trailing=(3072,), dtype=torch.bfloat16, sizes=(1, 5, 9, 13)),
        ),
        Cell(
            why="eager attention-DP step with a rank that holds no rows: [0, 3, 5, 7]",
            spec=dict(rows=None, trailing=(3072,), dtype=torch.bfloat16, sizes=(0, 3, 5, 7)),
        ),
        Cell(
            why="one rank's 2048-row prefill chunk beside decode rows: [2048, 1, 389, 777]",
            spec=dict(rows=None, trailing=(3072,), dtype=torch.bfloat16, sizes=(2048, 1, 389, 777)),
        ),
    )

    note = """
    `sizes=None` is the even split of an equalized decode step; `rows` is then every rank's row
    count. A ragged cell names each of four ranks' rows in `sizes`, as an eager attention-DP step
    passes them.
    """

    def __call__(
        self,
        input: torch.Tensor,
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        """`process_group` None runs the MPI symbol; a boxed c10d ProcessGroup runs `allgather_pg`."""
        if process_group is None:
            return torch.ops.trtllm.allgather(input, sizes, group)
        return torch.ops.trtllm.allgather_pg(input, sizes, group, process_group)

    def reference(
        self,
        per_rank_inputs: Sequence[torch.Tensor],
        sizes: Optional[List[int]] = None,
        group: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """The concatenation, from the group's inputs in ascending rank order."""
        return torch.cat(list(per_rank_inputs), dim=0)

    def is_valid(
        self,
        input: torch.Tensor,
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        assert input.dim() >= 1, "a 0-d input segfaults inside AllgatherOp::run_list"
        assert input.is_contiguous(), "input must be contiguous; a strided view is gathered wrong"
        assert sizes is None or len(sizes) == len(group), (
            f"len(sizes)={len(sizes) if sizes is not None else None} must equal "
            f"len(group)={len(group)}; the op sizes its output from `sizes` alone"
        )


allgather = Allgather()
