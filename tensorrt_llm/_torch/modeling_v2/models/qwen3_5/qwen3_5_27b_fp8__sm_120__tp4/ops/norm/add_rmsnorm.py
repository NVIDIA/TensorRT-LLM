# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Residual add + RMS normalization of the DFlash drafter (Triton, fp32, plain ``w``).

Call signature::

    add_rmsnorm(x, residual, weight, eps) -> (normed, new_residual)

``x`` and ``residual`` ``[rows, hidden]`` bf16 contiguous, ``weight`` ``[hidden]``. The sum ``x +
residual`` is formed in
fp32; ``new_residual`` is that sum rounded once to bf16 and ``normed`` is the fp32 sum normalized and scaled by ``w``
(not ``1 + w``), rounded once. Both outputs are new tensors; the inputs are not written.
"""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.add_rmsnorm import add_rmsnorm_kernel


class AddRmsnorm(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode block of one request (8 rows)", spec=dict(rows=8, hidden=5120)),
        Cell(why="decode blocks of eight requests (64 rows)", spec=dict(rows=64, hidden=5120)),
        Cell(why="one row", spec=dict(rows=1, hidden=5120)),
        Cell(why="non-power-of-two width", spec=dict(rows=3, hidden=1000)),
    )

    note = """
    Metadata consumed: none. One program per row. Preconditions (is_valid): bf16 contiguous 2-D x and residual of one
    shape, weight [hidden].
    Numerics: fp32 sum, one bf16 rounding of each output; within the default bf16 band of the fp32 reference (the
    row sum of squares reassociates against torch's).
    """

    def __call__(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        rows, n = x.shape
        normed = torch.empty_like(x)
        new_residual = torch.empty_like(x)
        add_rmsnorm_kernel[(rows,)](
            x,
            residual,
            weight,
            normed,
            new_residual,
            n,
            eps,
            BLOCK=triton.next_power_of_2(n),
            num_warps=8,
        )
        return normed, new_residual

    def reference(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        h = x.float() + residual.float()
        y = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (y * weight.float()).to(x.dtype), h.to(x.dtype)

    def is_valid(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> None:
        assert x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
        assert weight.shape == (x.shape[1],)


add_rmsnorm = AddRmsnorm()
