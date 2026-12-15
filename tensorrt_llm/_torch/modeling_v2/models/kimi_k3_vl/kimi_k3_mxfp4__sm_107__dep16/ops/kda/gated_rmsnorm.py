# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA prefill output gate: sigmoid-gated RMSNorm of the core over 128-wide (token, head) rows (CuTe DSL)."""

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.kda.gated_rmsnorm import kda_gated_rmsnorm as _kda_gated_rmsnorm
from ...kernels.kda.gated_rmsnorm import supports

HEADS, HEAD_DIM = 96, 128


class KdaGatedRmsNorm(OpWrapper):
    """Return ``[T * H, 128]``: ``x * rsqrt(mean(x^2) + eps) * weight * sigmoid(z)``, rounded once to BF16.

    ``x`` is the core ``[T * H, 128]``; ``z`` the output gate ``[T, H, 128]`` (row r reads token r // H, head r % H).
    The result goes to ``out`` when given (any ``[T * H, 128]`` view with 16-byte aligned rows), else to a new tensor.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"{tokens} prefill tokens at 96 heads, gate as the qkvg column slice, {wdtype} weight",
                spec=dict(tokens=tokens, gate="qkvg_slice", weight_dtype=wdtype, out=False),
            )
            for tokens in (1, 3, 64, 1000, 8192)
            for wdtype in ("bfloat16",)
        ),
        Cell(
            why="FP32 norm weight and a contiguous gate",
            spec=dict(tokens=64, gate="contiguous", weight_dtype="float32", out=False),
        ),
        Cell(
            why="into a caller's core buffer",
            spec=dict(tokens=300, gate="qkvg_slice", weight_dtype="bfloat16", out=True),
        ),
    )
    note = """
    x and out are BF16 with rows 16-byte aligned (row stride a multiple of 8
    elements); z is BF16 with a contiguous (H, 128) block per token and any
    token stride that is a multiple of 8 elements (the [q | k | v | g] GEMM's
    gate columns). FP32 sum of squares over the row and FP32 products,
    one rounding to BF16; the sigmoid uses a fast exp. Sixteen lanes own one
    row; the grid covers every SM, deeper rows per thread on long prompts.
    The launch uses PDL when its grid is smaller than the SM count.
    """

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _kda_gated_rmsnorm(x, z, weight, eps, out=out)

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xf = x.float()
        gate = torch.sigmoid(z.float()).reshape(x.shape)
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float() * gate
        if out is None:
            return y.to(torch.bfloat16)
        out.copy_(y)
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert supports(x, z, weight, out), "unsupported x, z, weight or out layout"


gated_rmsnorm = KdaGatedRmsNorm()
