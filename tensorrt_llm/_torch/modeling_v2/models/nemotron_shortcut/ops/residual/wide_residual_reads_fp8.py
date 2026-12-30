# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused wide residual stream update and RMSNorm reads with explicit static FP8 output."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import FP8, NONE
from ...kernels.dense.wide_residual import launch_wide_residual_reads, supports_wide_residual_reads
from .wide_residual_reads import _wide_residual_ref


def _fp8_kinds(fp8_scales: tuple[Optional[torch.Tensor], ...]) -> tuple[int, int]:
    k0 = FP8 if len(fp8_scales) > 0 and fp8_scales[0] is not None else NONE
    k1 = FP8 if len(fp8_scales) > 1 and fp8_scales[1] is not None else NONE
    return k0, k1


class WideResidualReadsFp8(OpWrapper):
    """Apply an optional pending stream write and return BF16 + optional static FP8 reads.

    Each non-None entry in ``fp8_scales`` is a static FP8 dequantization scale: outputs are
    divided by the scale before E4M3 rounding (``code = e4m3(y / fp8_scale)``). When
    ``pending is not None``, ``keep=True``, and ``streams`` is not broadcast, the kernel
    overwrites ``streams`` in place.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch with single FP8-quantized read",
            spec=dict(tokens=16, streams=3, hidden=512, num_reads=1, q_mask=(True,)),
        ),
        Cell(
            why="short batch with two FP8-quantized reads and distinct scales",
            spec=dict(tokens=8, streams=3, hidden=512, num_reads=2, q_mask=(True, True)),
        ),
        Cell(
            why="prefill batch with two reads, second read quantized to FP8",
            spec=dict(tokens=96, streams=3, hidden=1024, num_reads=2, q_mask=(False, True)),
        ),
    )

    def __call__(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        fp8_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> tuple[Optional[torch.Tensor], list[torch.Tensor], list[Optional[torch.Tensor]]]:
        kinds = _fp8_kinds(fp8_scales)
        res = launch_wide_residual_reads(
            streams, pending, reads, eps, keep=keep, q_kinds=kinds, q_scales=fp8_scales
        )
        if res is not None:
            return res[0], res[1], res[2]
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q_datas: list[Optional[torch.Tensor]] = []
        for r, out in enumerate(outs):
            scale = fp8_scales[r] if r < len(fp8_scales) else None
            if scale is not None:
                packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(out, scale)
                q_datas.append(packed)
            else:
                q_datas.append(None)
        return out_streams, outs, q_datas

    def reference(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        fp8_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> tuple[Optional[torch.Tensor], list[torch.Tensor], list[Optional[torch.Tensor]]]:
        """Compute reference wide-residual reads and static FP8 E4M3 quantization."""
        out_streams, outs = _wide_residual_ref(streams, pending, reads, eps, keep=keep)
        q_datas: list[Optional[torch.Tensor]] = []
        for r, out in enumerate(outs):
            scale = fp8_scales[r] if r < len(fp8_scales) else None
            if scale is not None:
                packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(out, scale)
                q_datas.append(packed)
            else:
                q_datas.append(None)
        return out_streams, outs, q_datas

    def is_valid(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        fp8_scales: tuple[Optional[torch.Tensor], ...],
        keep: bool = True,
    ) -> None:
        kinds = _fp8_kinds(fp8_scales)
        assert supports_wide_residual_reads(
            streams, pending, reads, q_kinds=kinds, q_scales=fp8_scales, keep=keep
        ), "unsupported wide_residual_reads_fp8 inputs"
        assert any(k == FP8 for k in kinds[: len(reads)]), (
            "wide_residual_reads_fp8 requires at least one FP8 scale"
        )
        assert eps >= 0.0, "eps must be non-negative"


wide_residual_reads_fp8 = WideResidualReadsFp8()
