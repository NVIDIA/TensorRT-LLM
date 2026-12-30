# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's clamped relu2 of every BF16 code, as a table that the fused kernels look up.

``relu2_table`` evaluates ``moe.clamped_relu2`` on all 65536 BF16 codes on a device. The fused
kernels of ``mlp.py`` and ``experts_bf16.py`` read the activation from that table, so their
activation has the family's bits. ``clamped_relu2_table`` is the same lookup as a standalone op:
the path of those fused ops for the shapes that their kernels do not take.
"""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..moe import clamped_relu2, soft_clamped_relu2
from .kernels.relu2 import _bf16_table_kernel

__all__ = [
    "CODES",
    "ClampedRelu2TableSm90",
    "bf16_codes",
    "check_table",
    "clamped_relu2_table",
    "relu2_table",
]

#: Number of BF16 codes, the length of the table.
CODES = 1 << 16
_ELEMENTWISE_BLOCK = 1024


def bf16_codes(device: torch.device | str) -> torch.Tensor:
    """All 65536 BF16 values, entry ``i`` holding the code ``i``."""
    codes = torch.arange(CODES, dtype=torch.int32, device=device)
    return (
        torch.where(codes >= CODES // 2, codes - CODES, codes).to(torch.int16).view(torch.bfloat16)
    )


def relu2_table(device: torch.device | str, clamp: float) -> torch.Tensor:
    """[65536] BF16 ``moe.clamped_relu2(x, clamp)`` of every BF16 code, on ``device``.

    The family function computes each element from that element alone, so a lookup in the table
    has its bits.
    """
    return clamped_relu2(bf16_codes(device), clamp)


def check_table(table: torch.Tensor, clamp: float) -> None:
    """Assert that ``table`` is ``relu2_table`` of ``clamp``, stored as the kernels read it.

    The lookup kernels read the activation of code ``i`` at offset ``i`` of the table. A table
    of another clamp, or of other values, gives plausible activations of the wrong function.
    """
    assert table.dtype == torch.bfloat16 and table.shape == (CODES,), (
        "the table maps every BF16 code to its BF16 activation"
    )
    assert table.is_contiguous(), "the kernels read the entry of code i at offset i"
    expected = relu2_table(table.device, clamp)
    assert torch.equal(table.view(torch.int16), expected.view(torch.int16)), (
        "the table holds clamped_relu2 of every BF16 code under this clamp"
    )


class ClampedRelu2TableSm90(OpWrapper):
    """``moe.clamped_relu2(x, clamp)``: one launch that looks up ``relu2_table`` for BF16 ``x``.

    A BF16 input that is not contiguous is copied first. An input of another dtype runs the family
    function. The output has the shape and dtype of ``x``. The reference is the plain PyTorch
    ``moe.soft_clamped_relu2`` and ignores ``table``.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="every BF16 code once, the activation clamp of the checkpoint",
            spec=dict(codes=True, clamp=16.0),
        ),
        Cell(
            why="shared-expert up projection at TP4 for seven candidates, a masked last program",
            spec=dict(rows=7, cols=1792, clamp=16.0),
        ),
        Cell(
            why="every BF16 code under a clamp that is not a power of two, so the division "
            "by the clamp is a product with its rounded reciprocal",
            spec=dict(codes=True, clamp=7.0),
        ),
        Cell(
            why="a transposed BF16 projection output, which the op copies before the lookup",
            spec=dict(rows=7, cols=1792, clamp=16.0, transposed=True),
        ),
        Cell(
            why="FP32 rows, which run the family function",
            spec=dict(rows=7, cols=1792, clamp=16.0, dtype="float32"),
        ),
    )

    def __call__(self, x: torch.Tensor, clamp: float, table: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            return clamped_relu2(x, clamp)
        x = x.contiguous()
        y = torch.empty_like(x)
        numel = x.numel()
        if numel:
            _bf16_table_kernel[(triton.cdiv(numel, _ELEMENTWISE_BLOCK),)](
                x, table, y, numel, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4, enable_fp_fusion=False
            )
        return y

    def reference(self, x: torch.Tensor, clamp: float, table: torch.Tensor) -> torch.Tensor:
        return soft_clamped_relu2(x, clamp)

    def is_valid(self, x: torch.Tensor, clamp: float, table: torch.Tensor) -> None:
        check_table(table, clamp)


clamped_relu2_table = ClampedRelu2TableSm90()
