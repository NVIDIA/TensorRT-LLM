# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused dual-read wide residual update producing NVFP4 for read 0 and FP8 for read 1."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.dense.act_quant import FP8, NVFP4
from ...kernels.dense.wide_residual import launch_wide_residual_reads, supports_wide_residual_reads
from .wide_residual_reads import _wide_residual_ref


class WideResidualReadsNvfp4Fp8(OpWrapper):
    """Apply an optional pending stream write and fuse two reads: NVFP4 read 0 and FP8 read 1.

    ``nvfp4_scale`` is the NVFP4 global encoding scale (multiplies each block ``amax / 6``).
    ``fp8_scale`` is the static FP8 dequantization scale (divides read 1 before E4M3 rounding).
    When ``pending is not None``, ``keep=True``, and ``streams`` is not broadcast, the kernel
    overwrites ``streams`` in place.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with NVFP4 routed read and FP8 attention read",
            spec=dict(tokens=24, streams=3, hidden=512),
        ),
        Cell(
            why="multi-tile prefill batch with NVFP4 read 0 and FP8 read 1",
            spec=dict(tokens=135, streams=3, hidden=1024),
        ),
    )

    def __call__(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        eps: float,
        nvfp4_scale: torch.Tensor,
        fp8_scale: torch.Tensor,
        keep: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        res = launch_wide_residual_reads(
            streams,
            pending,
            reads,
            eps,
            keep=keep,
            q_kinds=(NVFP4, FP8),
            q_scales=(nvfp4_scale, fp8_scale),
        )
        if res is not None:
            out_streams, outs, q_datas, q_sfs = res
            return out_streams, (outs[0], outs[1]), (q_datas[0], q_sfs[0]), q_datas[1]
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q0, sf0 = fp4_quantize(outs[0], nvfp4_scale, 16)
        q1, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(outs[1], fp8_scale)
        return out_streams, (outs[0], outs[1]), (q0, sf0), q1

    def reference(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        eps: float,
        nvfp4_scale: torch.Tensor,
        fp8_scale: torch.Tensor,
        keep: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """Compute reference dual wide-residual reads with NVFP4 read 0 and FP8 read 1."""
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q0, sf0 = fp4_quantize(outs[0], nvfp4_scale, 16)
        q1, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(outs[1], fp8_scale)
        return out_streams, (outs[0], outs[1]), (q0, sf0), q1

    def is_valid(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        eps: float,
        nvfp4_scale: torch.Tensor,
        fp8_scale: torch.Tensor,
        keep: bool = True,
    ) -> None:
        assert len(reads) == 2, "wide_residual_reads_nvfp4_fp8 requires exactly two reads"
        assert supports_wide_residual_reads(
            streams,
            pending,
            reads,
            q_kinds=(NVFP4, FP8),
            q_scales=(nvfp4_scale, fp8_scale),
            keep=keep,
        ), "unsupported wide_residual_reads_nvfp4_fp8 inputs"
        assert eps >= 0.0, "eps must be non-negative"


wide_residual_reads_nvfp4_fp8 = WideResidualReadsNvfp4Fp8()
