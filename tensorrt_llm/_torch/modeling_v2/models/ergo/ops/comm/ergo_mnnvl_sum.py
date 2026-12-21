# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sum across the TP group over multi-node NVLink, and nothing else.

Ergo's collectives are plain sums: the norm that follows reads the completed sum and its output
enters the residual stream through a gate, so the residual-add + norm fusion of
`catalog/comm/mnnvl_allreduce` does not apply. This is the same op without the fusion, the way
the built-in `MNNVLAllReduce` runs `AllReduceFusionOp.NONE`. The workspace is the catalog
entry's: build it with `mnnvl_workspace_args` for the largest row count a call will carry.
"""

from __future__ import annotations

from typing import Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes
from tensorrt_llm.functional import AllReduceFusionOp

_SUM = int(AllReduceFusionOp.NONE)


class ErgoMnnvlSum(OpWrapper):
    """`input` `[rows, H]` summed over every rank of the TP group; a fresh tensor of the
    input's dtype, `input` untouched."""

    ARCHS = frozenset({Arch.SM_103})

    _ERGO = dict(hidden=8192, dtype=torch.bfloat16, world=8)

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token: the one-shot kernel", spec=dict(rows=1, **_ERGO)),
        Cell(
            why="one decode token of a MoE layer: routed and shared partial sums in one message",
            spec=dict(rows=2, **_ERGO),
        ),
        Cell(why="a decode batch: the two-shot kernel", spec=dict(rows=64, **_ERGO)),
        Cell(why="a prefill chunk", spec=dict(rows=2048, **_ERGO)),
        Cell(
            why="a prefill chunk of a MoE layer: twice the token count",
            spec=dict(rows=4096, **_ERGO),
        ),
    )

    note = """
    The cells are world 8 over two GB300 trays. No CI stage launches one process per rank
    across trays, so `ops/comm/_ergo_mnnvl_sum_op_matrix.py` is run by hand under srun; in CI
    this path runs only inside the two-tray GSM8K case.

    The kernel indexes the workspace by the call's size and does not check it against the
    buffer it was given; `is_valid` does. Building the workspace is a collective over the TP
    group: every rank calls `mnnvl_workspace_args`, in the same order.
    """

    def __call__(
        self,
        input: torch.Tensor,
        comm_buffer: torch.Tensor,
        buffer_flags: torch.Tensor,
        world: int,
    ) -> torch.Tensor:
        """`world` is not passed to the op, which reads it from the workspace; it is here so
        `is_valid` can size the call against the buffer."""
        return torch.ops.trtllm.mnnvl_fusion_allreduce(
            input,
            None,
            None,
            None,
            comm_buffer,
            buffer_flags,
            False,
            None,
            _SUM,
        )[0]

    def reference(self, inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """The fp32 sum of every rank's input, rounded once to the input dtype.

        The documented collective exception to mirroring `__call__`: it takes every rank's
        `input`, in rank order.
        """
        total = torch.zeros_like(inputs_in_rank_order[0], dtype=torch.float32)
        for x in inputs_in_rank_order:
            total = total + x.float()
        return total.to(inputs_in_rank_order[0].dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        comm_buffer: torch.Tensor,
        buffer_flags: torch.Tensor,
        world: int,
    ) -> None:
        assert input.dim() == 2 and input.is_contiguous(), "input is a contiguous [rows, H]"
        hidden = input.shape[-1]
        need = workspace_bytes(input.shape[0], hidden, world, input.dtype)
        have = comm_buffer.shape[-1] * comm_buffer.element_size()
        assert need <= have, (
            f"{input.shape[0]} rows need {need} bytes of workspace, the buffer holds {have}; "
            "build it with mnnvl_workspace_args and a larger max_rows"
        )


ergo_mnnvl_sum = ErgoMnnvlSum()
