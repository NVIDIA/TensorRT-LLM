# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE router GEMM on the BF16-split FP32 weight: FP32-grade logits from one BF16 tensor-core GEMM
(``MiniMaxM3Gate.forward``'s BF16 path; DEP_ROUTER_OPERAND supplies its replicated operand)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

__all__ = ["m31_dep_router_split_gemm"]


class M31DepRouterSplitGemm(OpWrapper):
    """FP32 router logits ``x @ W.t()`` for BF16 rows ``x`` [M, H] and the FP32 router weight carried as its BF16
    split ``split_weight`` [E, terms * H] (``split_router_weight_bf16``: W ~= the sum of the terms): one
    ``trtllm::cublas_mm`` of the replicated rows ``cat([x] * terms, -1)`` and ``split_weight.t()`` with FP32 output.

    ``operand`` is that replicated operand when the post-attention norm already wrote it (DEP_ROUTER_OPERAND, up to
    448 rows; bitwise the ``cat``, in the same contiguous layout at the start of an allocation, so cuBLAS picks the
    same algorithm and the logits are the ``cat`` path's bit for bit); None replicates here first (``torch.cat``, the
    companion copy of the stock gate).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one row on the norm's operand: a one-request DEP decode step",
            spec=dict(rows=1, hidden=6144, experts=128, terms=3, operand=True),
        ),
        Cell(
            why="64 rows on the norm's operand: eight DSpark verifies of 8 rows",
            spec=dict(rows=64, hidden=6144, experts=128, terms=3, operand=True),
        ),
        Cell(
            why="448 rows on the norm's operand: the operand buffer's widest step",
            spec=dict(rows=448, hidden=6144, experts=128, terms=3, operand=True),
        ),
        Cell(
            why="449 rows replicated here: one past the norm's operand buffer",
            spec=dict(rows=449, hidden=6144, experts=128, terms=3, operand=False),
        ),
        Cell(
            why="4096 rows replicated here: a prefill chunk (the norm wrote no operand)",
            spec=dict(rows=4096, hidden=6144, experts=128, terms=3, operand=False),
        ),
    )

    note = """
    BF16 x BF16 products are exact in FP32; the GEMM accumulates them in FP32 in its own order, `reference` sums the
    split terms in fp32 and multiplies in true fp32, so the two differ by accumulation order only.
    """

    def __call__(
        self, x: torch.Tensor, operand: Optional[torch.Tensor], split_weight: torch.Tensor
    ) -> torch.Tensor:
        if operand is None:
            operand = torch.cat([x] * (split_weight.shape[1] // x.shape[1]), dim=-1)
        return torch.ops.trtllm.cublas_mm(
            operand, split_weight.t(), bias=None, out_dtype=torch.float32
        )

    def reference(
        self, x: torch.Tensor, operand: Optional[torch.Tensor], split_weight: torch.Tensor
    ) -> torch.Tensor:
        """``x @ W.t()`` in true fp32 with W the fp32 sum of the split terms; ``operand`` (a copy of ``x``) is not
        read."""
        terms = split_weight.shape[1] // x.shape[1]
        w = split_weight.float().view(split_weight.shape[0], terms, x.shape[1]).sum(dim=1)
        with true_fp32_matmul():
            return x.float() @ w.t()

    def is_valid(
        self, x: torch.Tensor, operand: Optional[torch.Tensor], split_weight: torch.Tensor
    ) -> None:
        # An operand that is not whole copies of these rows, or a weight that is not whole terms of the width, gives
        # logits of the wrong rows or a misaligned reduction without an error from cuBLAS.
        assert x.dtype == torch.bfloat16 and x.dim() == 2, (
            f"x must be BF16 [rows, H]; got {x.dtype} {tuple(x.shape)}"
        )
        assert split_weight.dtype == torch.bfloat16 and split_weight.shape[1] % x.shape[1] == 0, (
            f"split_weight must be BF16 [E, terms * {x.shape[1]}]; got {split_weight.dtype} "
            f"{tuple(split_weight.shape)}"
        )
        if operand is not None:
            assert tuple(operand.shape) == (x.shape[0], split_weight.shape[1]), (
                f"operand must be [{x.shape[0]}, {split_weight.shape[1]}]; got {tuple(operand.shape)}"
            )
            assert operand.dtype == torch.bfloat16 and operand.is_contiguous(), (
                "operand must be contiguous BF16"
            )


m31_dep_router_split_gemm = M31DepRouterSplitGemm()
