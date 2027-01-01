# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 low-latency head's non-finite flag of a step's verify rows (`kernels/verify_row_flag.py`): the speculative
worker's verify-row check of the step's one request, computed beside the head's projection."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.verify_row_flag import verify_row_flag_


class VerifyRowFlagOp(OpWrapper):
    """`(rows [R, H] BF16, out int32 [1])` -> `out`: 1 where any value of `rows` is NaN or +-inf, else 0. That is the
    OR over the rows of the speculative worker's row flags (`speculative.interface._flag_nonfinite_rows`)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="TP16 low-latency decode: one request's six verify rows of 5120",
            spec=dict(rows=6, hidden=5120),
        ),
    )

    def __call__(self, rows: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return verify_row_flag_(rows, out)

    def reference(self, rows: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """The worker's row test (`(rows * 0).sum(-1).isnan()`) OR-ed over the rows."""
        return out[:1].copy_((rows * 0).sum(dim=-1).isnan().any().view(1))

    def is_valid(self, rows: torch.Tensor, out: torch.Tensor) -> None:
        assert rows.dtype == torch.bfloat16 and rows.is_cuda and rows.is_contiguous(), (
            "the kernel reads contiguous BF16 rows"
        )
        assert out.dtype == torch.int32 and out.numel() >= 1 and out.device == rows.device, (
            "one int32 on the rows' device"
        )


verify_row_flag = VerifyRowFlagOp()
