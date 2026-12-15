# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE latent up projection with the shared-expert add (``kernels/moe/latent.py``)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.moe import latent as _latent

LATENT = _latent.LATENT
HIDDEN = _latent.HIDDEN
#: Rows up to which the split-K CuTe DSL GEMM runs; cuBLAS and the ATen add above.
SPLITK_ROWS = _latent._SPLITK_ROWS


def _cell(rows: int, fused_tail: bool, why: str) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, fused_tail=fused_tail))


class K3MoeLatentUp(OpWrapper):
    """``out = bf16(x @ weight^T) + addend`` (the add after the BF16 rounding, then rounded again) for BF16 ``x [M,
    3584]`` (the normed routed latent), ``weight [7168, 3584]`` and ``addend [M, 7168]`` (the shared-expert output);
    written into ``out`` and returned. Up to 32 rows the split-K CuTe DSL GEMM with the add in its epilogue (a
    deterministic cluster reduction), above it cuBLAS and the ATen add.

    ``fused_tail`` (M <= 32): the build that follows the fused combine + latent RMSNorm: it loads its weight stages at
    launch and then waits on the grid dependency; up to 8 rows it splits K over 3-CTA clusters and prefetches the
    weight tiles beyond its stage ring into L2."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _cell(1, True, "one decode token after the fused combine: 3-CTA K split, L2 prefetch"),
        _cell(8, True, "last count of the 3-CTA K split"),
        _cell(9, True, "tactic (64, 16, 1, 10) after the fused combine"),
        _cell(32, True, "TAIL_FGS_MAX_ROWS: the last count of the split-K GEMM"),
        _cell(16, False, "the plain build (no grid-dependency wait before the activation)"),
        _cell(33, False, "first count on cuBLAS and the ATen add"),
        _cell(128, False, "MAX_TOKENS_PER_RANK on cuBLAS"),
    )
    note = """
    The split-K GEMM sums K in another order than cuBLAS (and the 3-CTA split in another order than the default
    tactic), so `out` can differ from the FP32 reference in the last BF16 bit of the GEMM before the add. Launched
    with PDL.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor],
        fused_tail: bool = False,
    ) -> torch.Tensor:
        return _latent.up_proj(x, weight, out, addend, fused_tail=fused_tail)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor],
        fused_tail: bool = False,
    ) -> torch.Tensor:
        """The FP32 product (TF32 off) rounded to BF16, plus ``addend`` in FP32, rounded again (``out`` and
        ``fused_tail`` are not read)."""
        with true_fp32_matmul():
            y = (x.float() @ weight.float().t()).to(torch.bfloat16)
        if addend is None:
            return y
        return (y.float() + addend.float()).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor],
        fused_tail: bool = False,
    ) -> None:
        """The fused-tail build exists for the split-K rows only."""
        assert not fused_tail or x.shape[0] <= SPLITK_ROWS, "fused_tail serves at most 32 rows"


k3_moe_latent_up = K3MoeLatentUp()
