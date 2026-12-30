# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verification-step projections with one band of output channels per SM (`kernels/band_projection.py`).

Each output is one FP32 sum over the whole K, rounded once to BF16.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .ergo_mm import SMALL_ROWS, ergo_mm


class BandProjection:
    """The compiled 2-CTA band kernel of one (rows, k, n) on all SMs of `device`."""

    def __init__(self, device: torch.device, rows: int, k: int, n: int, enable_pdl: bool) -> None:
        from ...kernels.band_projection import ErgoPairBandProjectionKernel, compile_projection

        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare band projections on SM103 before capture")
            self.kernel = ErgoPairBandProjectionKernel(rows, k, n, self._ctas(device), enable_pdl)
            self.launch = compile_projection(self.kernel)
        self.rows, self.k, self.n = rows, k, n

    @staticmethod
    def _ctas(device: torch.device) -> int:
        """One CTA per SM of `device`, in whole pairs."""
        return torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2

    @classmethod
    def fits(cls, device: torch.device, n: int) -> bool:
        """Whether the bands of `n` output channels fit the SMs of `device`."""
        from ...kernels.band_projection import fits_bands

        return fits_bands(n, cls._ctas(device))


class ErgoBandProjection(OpWrapper):
    """`x` `[rows, K]` BF16 row-major, `weight` the column-major `[K, N]` view of a stored `[N, K]` weight ->
    `x @ weight` `[rows, N]` BF16. A captured step runs its band kernel from `plans`, other steps `ergo_mm`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="DEP16 QKV of ten verification blocks",
            spec=dict(projection="qkv", rows=90, k=8192, n=10240),
        ),
        Cell(
            why="DEP16 attention output of twelve verification blocks",
            spec=dict(projection="o", rows=108, k=8192, n=8192),
        ),
        Cell(
            why="nine blocks: the second CTA's row tile ends past the rows",
            spec=dict(projection="qkv", rows=81, k=8192, n=10240),
        ),
        Cell(
            why="fourteen blocks fill all 128 accumulator columns",
            spec=dict(projection="o", rows=126, k=8192, n=8192),
        ),
        Cell(
            why="an eager step runs ergo_mm beside a band kernel of its shape",
            spec=dict(projection="qkv", rows=90, k=8192, n=10240, captured=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plans: Mapping[tuple[int, str], BandProjection],
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        plan = plans.get((x.shape[0], projection)) if captured else None
        if plan is None:
            return ergo_mm(x, weight, SMALL_ROWS, captured, enable_pdl)
        import cuda.bindings.driver as cuda
        from cutlass import Int64

        out = x.new_empty((plan.rows, plan.n))
        plan.launch(
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(out.data_ptr()),
            cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plans: Mapping[tuple[int, str], BandProjection],
        captured: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """FP32-accumulated product rounded once to BF16; the other arguments do not change it."""
        return ergo_mm.reference(x, weight, SMALL_ROWS, captured, enable_pdl)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        projection: str,
        plans: Mapping[tuple[int, str], BandProjection],
        captured: bool,
        enable_pdl: bool,
    ) -> None:
        plan = plans.get((x.shape[0], projection)) if captured else None
        if plan is None:
            ergo_mm.is_valid(x, weight, SMALL_ROWS, captured, enable_pdl)
            return
        assert x.shape == (plan.rows, plan.k) and weight.shape == (plan.k, plan.n)
        assert x.dtype == weight.dtype == torch.bfloat16 and x.device == weight.device
        assert x.is_contiguous() and weight.t().is_contiguous()
        assert x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0


ergo_band_projection = ErgoBandProjection()
