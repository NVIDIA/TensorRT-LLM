# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused wide residual stream update and BF16 RMSNorm reads."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.act_quant import NONE
from ...kernels.dense.rms_norm import rms_norm_expr
from ...kernels.dense.wide_residual import launch_wide_residual_reads, supports_wide_residual_reads


def _wide_residual_ref(
    streams: torch.Tensor,
    pending: Optional[tuple],
    reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    eps: float,
    keep: bool = True,
) -> tuple[Optional[torch.Tensor], list[torch.Tensor]]:
    cur = streams
    if pending is not None:
        update, write, retain = pending
        if isinstance(update, (tuple, list)):
            update = update[0] if len(update) == 1 else update[0] + update[1]
        cur = torch.addcmul(cur * retain[:, None], update.float()[:, None], write[:, None])
    outs = []
    for factors, weight in reads:
        mixed = torch.matmul(factors, cur).to(weight.dtype)
        outs.append(rms_norm_expr(mixed, weight, eps))
    out_streams = cur if (pending is None or keep) else None
    return out_streams, outs


class WideResidualReads(OpWrapper):
    """Apply an optional pending stream write and compute one or two BF16 RMSNorm reads.

    Note: when ``pending is not None``, ``keep=True``, and ``streams`` is not broadcast
    (``streams.stride(1) != 0``), the kernel overwrites ``streams`` in place.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single decode token with broadcast streams, no pending write, single read",
            spec=dict(
                tokens=1,
                streams=3,
                hidden=512,
                broadcast=True,
                write_parts=0,
                num_reads=1,
                keep=True,
            ),
        ),
        Cell(
            why="short broadcast batch with pending write allocates fresh streams",
            spec=dict(
                tokens=4,
                streams=3,
                hidden=512,
                broadcast=True,
                write_parts=1,
                num_reads=2,
                keep=True,
            ),
        ),
        Cell(
            why="decode batch (split=4) with one-part write and two reads",
            spec=dict(
                tokens=8,
                streams=3,
                hidden=1024,
                broadcast=False,
                write_parts=1,
                num_reads=2,
                keep=True,
            ),
        ),
        Cell(
            why="medium batch (split=2) with two-part write and drop streams (keep=False)",
            spec=dict(
                tokens=48,
                streams=3,
                hidden=1024,
                broadcast=False,
                write_parts=2,
                num_reads=1,
                keep=False,
            ),
        ),
        Cell(
            why="prefill batch (split=1) with two-part write and two reads",
            spec=dict(
                tokens=96,
                streams=3,
                hidden=2048,
                broadcast=False,
                write_parts=2,
                num_reads=2,
                keep=True,
            ),
        ),
    )

    def __call__(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        keep: bool = True,
    ) -> tuple[Optional[torch.Tensor], list[torch.Tensor]]:
        res = launch_wide_residual_reads(
            streams, pending, reads, eps, keep=keep, q_kinds=(NONE, NONE), q_scales=(None, None)
        )
        if res is not None:
            return res[0], res[1]
        return _wide_residual_ref(streams, pending, reads, eps, keep=keep)

    def reference(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        keep: bool = True,
    ) -> tuple[Optional[torch.Tensor], list[torch.Tensor]]:
        """Compute reference wide-residual stream update and BF16 RMSNorm reads without mutating inputs."""
        return _wide_residual_ref(streams, pending, reads, eps, keep=keep)

    def is_valid(
        self,
        streams: torch.Tensor,
        pending: Optional[tuple],
        reads: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        eps: float,
        keep: bool = True,
    ) -> None:
        assert supports_wide_residual_reads(streams, pending, reads, keep=keep), (
            f"unsupported wide_residual_reads inputs: streams={tuple(streams.shape)} "
            f"{streams.dtype}, num_reads={len(reads)}"
        )
        assert eps >= 0.0, "eps must be non-negative"


wide_residual_reads = WideResidualReads()
