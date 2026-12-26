# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused wide residual stream update and RMSNorm reads with explicit NVFP4 output."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.dense.act_quant import NONE, NVFP4
from ...kernels.dense.wide_residual import launch_wide_residual_reads, supports_wide_residual_reads
from .wide_residual_reads import _wide_residual_ref


def _nvfp4_kinds(nvfp4_scales: tuple[Optional[torch.Tensor], ...]) -> tuple[int, int]:
    k0 = NVFP4 if len(nvfp4_scales) > 0 and nvfp4_scales[0] is not None else NONE
    k1 = NVFP4 if len(nvfp4_scales) > 1 and nvfp4_scales[1] is not None else NONE
    return k0, k1


class WideResidualReadsNvfp4(OpWrapper):
    """Apply an optional pending stream write and return BF16 + optional NVFP4 reads.

    Each non-None entry in ``nvfp4_scales`` is an NVFP4 global encoding scale: each 16-element
    block scale multiplies its block maximum by ``nvfp4_scale / 6``. When
    ``pending is not None``, ``keep=True``, and ``streams`` is not broadcast, the kernel
    overwrites ``streams`` in place.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with padding rows in 128-row scale tile and single NVFP4 read",
            spec=dict(tokens=24, streams=3, hidden=512, num_reads=1, q_mask=(True,)),
        ),
        Cell(
            why="multi-tile prefill batch with two NVFP4-quantized reads",
            spec=dict(tokens=135, streams=3, hidden=1024, num_reads=2, q_mask=(True, True)),
        ),
    )

    def __call__(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        nvfp4_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        list[torch.Tensor],
        list[Optional[torch.Tensor]],
        list[Optional[torch.Tensor]],
    ]:
        kinds = _nvfp4_kinds(nvfp4_scales)
        res = launch_wide_residual_reads(
            streams, pending, reads, eps, keep=keep, q_kinds=kinds, q_scales=nvfp4_scales
        )
        if res is not None:
            return res
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q_datas: list[Optional[torch.Tensor]] = []
        q_sfs: list[Optional[torch.Tensor]] = []
        for r, out in enumerate(outs):
            scale = nvfp4_scales[r] if r < len(nvfp4_scales) else None
            if scale is not None:
                qd, qs = fp4_quantize(out, scale, 16)
                q_datas.append(qd)
                q_sfs.append(qs)
            else:
                q_datas.append(None)
                q_sfs.append(None)
        return out_streams, outs, q_datas, q_sfs

    def reference(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        nvfp4_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        list[torch.Tensor],
        list[Optional[torch.Tensor]],
        list[Optional[torch.Tensor]],
    ]:
        """Compute reference wide-residual reads and NVFP4 quantization."""
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q_datas: list[Optional[torch.Tensor]] = []
        q_sfs: list[Optional[torch.Tensor]] = []
        for r, out in enumerate(outs):
            scale = nvfp4_scales[r] if r < len(nvfp4_scales) else None
            if scale is not None:
                qd, qs = fp4_quantize(out, scale, 16)
                q_datas.append(qd)
                q_sfs.append(qs)
            else:
                q_datas.append(None)
                q_sfs.append(None)
        return out_streams, outs, q_datas, q_sfs

    def is_valid(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        nvfp4_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> None:
        kinds = _nvfp4_kinds(nvfp4_scales)
        assert supports_wide_residual_reads(
            streams, pending, reads, q_kinds=kinds, q_scales=nvfp4_scales, keep=keep
        ), "unsupported wide_residual_reads_nvfp4 inputs"
        assert any(k == NVFP4 for k in kinds[: len(reads)]), (
            "wide_residual_reads_nvfp4 requires at least one NVFP4 scale"
        )
        assert eps >= 0.0, "eps must be non-negative"


wide_residual_reads_nvfp4 = WideResidualReadsNvfp4()
