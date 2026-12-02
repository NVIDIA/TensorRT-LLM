# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: m3_verify_head (sm_107 tp2) computes the same logits shard with the same fallback (the head's own
# GEMM), but its fast path is the die-placed split GEMM of a placed copy; this one's is the sm_103 coded-head kernel
# over a 12-bit coded copy. Each needs its own load-time copy of the head and runs on its own architecture.
"""This rank's BF16 logits shard of the MiniMax-M3 target lm_head over a fused Eagle3 verify's rows (sm_103 tp4 and
tp8): the coded-head kernel up to ``MAX_CODED_ROWS`` rows when the ModelCore built a coded copy of the shard, else
the head's own GEMM."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels import m3_target_head as _coded_head
from .m3_target_head import HIDDEN, MAX_ROWS, TARGET_SHARD

__all__ = ["m3_target_logits", "MAX_CODED_ROWS"]

#: The most verify rows the coded-head kernel takes (one n8 MMA tile: one or two requests at draft length 3).
MAX_CODED_ROWS = MAX_ROWS
#: The target lm_head's TP8 shard of the 200064-id vocabulary.
TARGET_SHARD_TP8 = 25008


class M3TargetLogits(OpWrapper):
    """``[M, n]`` BF16 = ``x`` [M, K] (BF16) @ W^T for this rank's head shard W [n, K] (``lm_head.weight``).

    * ``M <= MAX_CODED_ROWS`` with ``coded`` (``kernels.m3_target_head.prepare_head`` of this head, built at load
      and kept only when it decodes to W bit for bit): the coded-head kernel (``ops.gemm.m3_target_head``), which
      streams 75% of the bytes;
    * more rows, or ``coded`` None (no coded copy: the coding failed its round trip, or the ModelCore builds none):
      the head's own GEMM (``LMHead.apply_linear``), the GEMM the in-tree path's logits run.

    Both are fp32 sums of the exact BF16 products rounded once to BF16; they differ only in the summation order.
    The row boundary is the kernel's (``MAX_ROWS``); whether a coded copy exists is fixed at load.
    """

    ARCHS = frozenset({Arch.SM_103})

    # The fused verify of sm_103: 1 + 3 drafts per request, up to 12 requests (48 rows). tp4 streams the coded copy at
    # one or two requests (4 / 8 rows) and runs the GEMM above; tp8 builds no coded copy and runs the GEMM at every
    # row count. One tp4 cell without a coded copy: a shard whose coding failed its round trip.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 coded copy, one verify row (the kernel's narrowest)",
            spec=dict(m=1, n=TARGET_SHARD, k=HIDDEN, coded=True),
        ),
        Cell(
            why="tp4 coded copy, one request (4 rows)",
            spec=dict(m=4, n=TARGET_SHARD, k=HIDDEN, coded=True),
        ),
        Cell(
            why="tp4 coded copy, two requests (8 rows, the kernel's widest)",
            spec=dict(m=8, n=TARGET_SHARD, k=HIDDEN, coded=True),
        ),
        Cell(
            why="tp4 head GEMM past the coded rows: three requests (12 rows)",
            spec=dict(m=12, n=TARGET_SHARD, k=HIDDEN, coded=True),
        ),
        Cell(
            why="tp4 head GEMM, twelve requests (48 rows, the fused verify's widest)",
            spec=dict(m=48, n=TARGET_SHARD, k=HIDDEN, coded=True),
        ),
        Cell(
            why="tp4 head GEMM without a coded copy, one request (4 rows)",
            spec=dict(m=4, n=TARGET_SHARD, k=HIDDEN, coded=False),
        ),
        Cell(
            why="tp8 head GEMM, one request (4 rows)",
            spec=dict(m=4, n=TARGET_SHARD_TP8, k=HIDDEN, coded=False),
        ),
        Cell(
            why="tp8 head GEMM, two requests (8 rows)",
            spec=dict(m=8, n=TARGET_SHARD_TP8, k=HIDDEN, coded=False),
        ),
        Cell(
            why="tp8 head GEMM, twelve requests (48 rows)",
            spec=dict(m=48, n=TARGET_SHARD_TP8, k=HIDDEN, coded=False),
        ),
    )

    note = """
    The coded copy is the checkpoint's BF16 weight bit for bit (round_trip_ok at load), so both paths compute one BF16
    rounding of an fp32 sum of the same exact products: they differ from the reference (fp32 products, another
    summation order) by at most one BF16 ulp per logit, and the argmax is the reference's.
    """

    def __call__(
        self,
        x: torch.Tensor,
        lm_head: torch.nn.Module,
        coded: Optional[_coded_head.TargetHead],
    ) -> torch.Tensor:
        if coded is not None and x.shape[0] <= MAX_CODED_ROWS:
            return _coded_head.logits(coded, x)
        return lm_head.apply_linear(x, None)

    def reference(
        self,
        x: torch.Tensor,
        lm_head: torch.nn.Module,
        coded: Optional[_coded_head.TargetHead],
    ) -> torch.Tensor:
        """The fp32 product of the rows and the head's BF16 weight, rounded once to BF16; ``coded`` is the same
        weight (``is_valid``) and does not change the result."""
        with true_fp32_matmul():
            logits = x.float() @ lm_head.weight.float().t()
        return logits.to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        lm_head: torch.nn.Module,
        coded: Optional[_coded_head.TargetHead],
    ) -> None:
        assert x.dim() == 2 and x.dtype == torch.bfloat16, (x.dim(), x.dtype)
        assert x.shape[0] >= 1 and x.shape[1] == lm_head.weight.shape[1], (
            x.shape,
            lm_head.weight.shape,
        )
        assert getattr(lm_head, "bias", None) is None, "the logits shard is bias-free"
        if coded is not None:
            # A copy of another weight, or one whose decode differs from the weight, streams other logits silently.
            assert coded.coded, "a coded copy that failed its round trip is not kept"
            assert coded.weight is lm_head.weight, "the coded copy must be of this head's weight"


m3_target_logits = M3TargetLogits()
