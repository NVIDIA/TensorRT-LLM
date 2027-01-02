# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Projection kernels and weight prefetch for verification blocks on SM103."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import QUERY_ROWS
from .ergo_mm import SMALL_ROWS, ergo_mm

if TYPE_CHECKING:
    from ...kernels.small_projection import SharedProjectionPlan


class DecodeProjectionPlan:
    """Prepare the fixed projection shapes before the decoder captures its CUDA graph.

    Args:
        device: CUDA device that owns the projection weights.
        enable_pdl: Enable programmatic dependent launch for both GEMMs.
    """

    def __init__(self, device: torch.device, enable_pdl: bool) -> None:
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )

        from ...kernels.small_projection import SmallProjectionPlan

        self.output = SmallProjectionPlan(device, enable_pdl)
        self._up_tactic = SplitKTactic(64, 8, 4, 12)
        self._split_k = run_splitk_dense
        self._enable_pdl = enable_pdl
        self._prefetch_stream = torch.cuda.Stream(device=device)
        self._pending = False

    def shared_up(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project BF16 activations [9, 8192] onto this rank's 512 shared units."""
        out = x.new_empty((x.shape[0], weight.shape[1]))
        return self._split_k(x, weight, None, out, self._enable_pdl, self._up_tactic)

    def prefetch(self, rows: int, *weights: torch.Tensor) -> None:
        """Overlap reads of the next BF16 matrices with the following reduction."""
        if rows != QUERY_ROWS:
            return
        stream = self._prefetch_stream
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            ergo_prefetch_weights(weights)
        self._pending = True

    def finish(self) -> None:
        """Rejoin the prefetch stream once at the end of the decoder step."""
        if self._pending:
            stream = self._prefetch_stream
            torch.cuda.current_stream(stream.device).wait_stream(stream)
            self._pending = False


class ErgoPrefetchWeights(OpWrapper):
    """Bring dense BF16 matrices into L2.

    The router uses row-major storage. Other projections use column-major views.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (Cell(why="a full cache hint and a partial last hint", spec=dict(k=512, n=5)),)

    def __call__(self, weights: tuple[torch.Tensor, ...]) -> None:
        from ...kernels.projection_prefetch import prefetch_weights

        prefetch_weights(weights)

    def reference(self, weights: tuple[torch.Tensor, ...]) -> None:
        """The cache hints leave every weight unchanged."""
        return None

    def is_valid(self, weights: tuple[torch.Tensor, ...]) -> None:
        for weight in weights:
            assert weight.is_cuda and weight.dtype == torch.bfloat16
            assert weight.ndim == 2 and (weight.is_contiguous() or weight.t().is_contiguous())


class ErgoDecodeProjection(OpWrapper):
    """Compute a BF16 projection with FP32 accumulation.

    The activation is row-major [T, K]. The weight is a column-major view [K, N].
    The attention output and shared expert down projections use the same kernel.
    A TEP8 plan serves QKV on its QKV steps and the attention output on its output steps.
    QKV uses the joint kernel's BF16 mode.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="attention output and shared expert down projection",
            spec=dict(projection="o", k=512, n=8192),
        ),
        Cell(
            why="shared expert up projection with four K partitions",
            spec=dict(projection="shared_up", k=8192, n=512),
        ),
        Cell(
            why="TEP8 attention output for two verification blocks",
            spec=dict(projection="o", k=1024, n=8192, tokens=18, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for five verification blocks",
            spec=dict(projection="o", k=1024, n=8192, tokens=45, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for seven verification blocks: 64-token tiles",
            spec=dict(projection="o", k=1024, n=8192, tokens=63, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for eight verification blocks: 80-token tiles",
            spec=dict(projection="o", k=1024, n=8192, tokens=72, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for ten verification blocks",
            spec=dict(projection="o", k=1024, n=8192, tokens=90, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for twelve verification blocks: 112-token tiles",
            spec=dict(projection="o", k=1024, n=8192, tokens=108, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for fourteen verification blocks: 128-token tiles",
            spec=dict(projection="o", k=1024, n=8192, tokens=126, tep8=True),
        ),
        Cell(
            why="TEP8 attention output for sixteen verification blocks: 144-token tiles",
            spec=dict(projection="o", k=1024, n=8192, tokens=144, tep8=True),
        ),
        Cell(
            why="TEP8 QKV with eleven K partitions for two verification blocks",
            spec=dict(projection="qkv", k=8192, n=1280, tokens=18, tep8=True),
        ),
        Cell(
            why="TEP8 QKV with eleven K partitions for four verification blocks",
            spec=dict(projection="qkv", k=8192, n=1280, tokens=36, tep8=True),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plan: DecodeProjectionPlan | SharedProjectionPlan | None,
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        if isinstance(plan, DecodeProjectionPlan):
            if not captured or x.shape[0] != QUERY_ROWS:
                return ergo_mm(x, weight, SMALL_ROWS, captured, enable_pdl)
            if projection in ("o", "shared_down") and plan.output.supports(x, weight):
                return plan.output(x, weight)
            if (
                projection == "shared_up"
                and x.shape == (QUERY_ROWS, 8192)
                and weight.shape == (8192, 512)
                and x.dtype == weight.dtype == torch.bfloat16
                and x.device == weight.device
                and x.is_contiguous()
                and weight.stride() == (1, 8192)
                and x.data_ptr() % 128 == 0
                and weight.data_ptr() % 128 == 0
            ):
                return plan.shared_up(x, weight)
        elif plan is not None and captured and enable_pdl:
            rows = x.shape[0]
            out = None
            if projection == "o" and rows in plan.output_rows:
                out = plan.down(x, weight)
            elif projection == "qkv" and rows in plan.qkv_rows:
                out = plan.qkv(x, weight)
            if out is not None:
                return out
        return ergo_mm(x, weight, SMALL_ROWS, captured, enable_pdl)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plan: DecodeProjectionPlan | SharedProjectionPlan | None,
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Compute the same product in FP32 for either kernel and round once to BF16."""
        return ergo_mm.reference(x, weight, SMALL_ROWS, captured, enable_pdl)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plan: DecodeProjectionPlan | SharedProjectionPlan | None,
        captured: bool,
        enable_pdl: bool,
    ) -> None:
        ergo_mm.is_valid(x, weight, SMALL_ROWS, captured, enable_pdl)


ergo_decode_projection = ErgoDecodeProjection()
ergo_prefetch_weights = ErgoPrefetchWeights()
