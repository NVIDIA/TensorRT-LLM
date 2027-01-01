# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 BF16 projections with a transposed weight view."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.step5_lowm_mm import step5_bf16_mm as project


class Bf16Projection(OpWrapper):
    """Compute X @ W.T, optionally writing directly into the caller's output."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(
            f"352-way router with {rows} rows and {dtype} output",
            dict(rows=rows, n=352, k=4096, dtype=dtype),
        )
        for rows in (1, 8, 64, 160)
        for dtype in (torch.bfloat16, torch.float32)
    ) + (
        Cell("TP4 shared down projection", dict(rows=8, n=4096, k=384, dtype=torch.bfloat16)),
        Cell(
            "prefill with caller-owned output", dict(rows=257, n=4096, k=384, dtype=torch.bfloat16)
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w_t: torch.Tensor,
        out_dtype: torch.dtype | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return project(x, w_t, out_dtype, out=out)

    def reference(
        self,
        x: torch.Tensor,
        w_t: torch.Tensor,
        out_dtype: torch.dtype | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = (x.float() @ w_t.float()).to(out_dtype or x.dtype)
        return result if out is None else out.copy_(result)


step5_bf16_mm = Bf16Projection()
