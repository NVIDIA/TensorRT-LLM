# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LM-head projections to FP32 logits on persistent CTA pairs (`kernels/head_projection.py`).

Each logit is one FP32 sum over the whole K in ascending order: cuBLAS's bits on the DEP16 head shapes.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class HeadProjection:
    """The head kernel compiled at load for one (rows, k, n) on all SMs of `device`."""

    def __init__(self, device: torch.device, rows: int, k: int, n: int, enable_pdl: bool) -> None:
        from ...kernels.head_projection import ErgoPairHeadKernel, compile_head

        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare head projections on SM103 before capture")
            ctas = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2
            self.kernel = ErgoPairHeadKernel(rows, k, n, ctas, enable_pdl)
            self.launch = compile_head(self.kernel)
        self.rows, self.k, self.n = rows, k, n


class ErgoHeadProjection(OpWrapper):
    """`x` `[rows, K]` BF16 times `weight` `[N, K]` BF16 transposed, as FP32 `[rows, N]`. The head
    kernel runs where `plans` holds `(rows, N)` and both operands are dense; cuBLAS runs otherwise."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="DEP16 tray target head of twelve verification blocks",
            spec=dict(rows=432, k=8192, n=65536),
        ),
        Cell(why="DEP16 tray draft head of ten blocks", spec=dict(rows=320, k=8192, n=65536)),
        Cell(
            why="five blocks: one instruction per unit, token halves in the last round",
            spec=dict(rows=180, k=8192, n=65536),
        ),
        Cell(
            why="four blocks without a plan run cuBLAS",
            spec=dict(rows=144, k=8192, n=65536, plan=False),
        ),
    )

    def __call__(
        self,
        plans: Mapping[tuple[int, int], HeadProjection],
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Int64

        plan = plans.get((x.shape[0], weight.shape[0]))
        if plan is None or not (x.is_contiguous() and weight.is_contiguous()):
            return torch.mm(x, weight.t(), out_dtype=torch.float32)
        out = torch.empty((plan.rows, plan.n), dtype=torch.float32, device=x.device)
        plan.launch(
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(out.data_ptr()),
            cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return out

    def reference(
        self,
        plans: Mapping[tuple[int, int], HeadProjection],
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """FP32 product of the BF16 operands; `plans` is ignored."""
        return x.float() @ weight.float().t()

    def is_valid(
        self,
        plans: Mapping[tuple[int, int], HeadProjection],
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        assert x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
        assert x.dtype == weight.dtype == torch.bfloat16 and x.device == weight.device
        plan = plans.get((x.shape[0], weight.shape[0]))
        if plan is not None:
            assert plan.k == x.shape[1], "the plan was compiled for this K"
            assert x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0


ergo_head_projection = ErgoHeadProjection()
