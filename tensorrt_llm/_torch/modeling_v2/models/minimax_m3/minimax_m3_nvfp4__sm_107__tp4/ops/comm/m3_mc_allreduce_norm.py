# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multicast all-reduce + residual + RMSNorm (+ MXFP8 copy) of the decode layer boundary, 4 ranks."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper as OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

from ....ops.comm.reference import _E4M3_MAX as _E4M3_MAX
from ....ops.comm.reference import McAllreduceNormReference
from ....ops.comm.reference import boundary as boundary
from ....ops.comm.reference import mxfp8_rows as mxfp8_rows
from ....ops.comm.reference import sf_written as sf_written
from ....ops.comm.reference import swizzle_sf as swizzle_sf

# (rows' kind, rows, bucket, opts, residual scale, quant) of the capture-epilogue cells, on every kernel a boundary
# runs: the 8-CTA cluster kernel in the stock oneshot order (options 39 / 47: plain calls up to 8 rows, x and x + x2,
# prepushed 2) and the row kernel (options 7 / 15 and the carveout instance 71 / 79 on the 8-token bucket, 12 rows on
# the 16-token bucket, 32 rows on the 48-token bucket, prepushed 2). Kind "x2" adds the second addend, "prepushed" is
# prepushed 2.
_CAPTURE_CASES = (
    ("x", 1, 8, 39, 1.0, False),
    ("x", 1, 8, 47, 1.0, True),
    ("x2", 4, 8, 39, 1e3, False),
    ("x2", 4, 8, 47, 1e3, True),
    ("x", 8, 8, 39, 1e-3, False),
    ("x", 8, 8, 47, 1e-3, True),
    ("prepushed", 4, 8, 39, 1.0, False),
    ("x", 1, 8, 7, 1.0, False),
    ("x2", 4, 8, 15, 1e3, True),
    ("x", 8, 8, 7 | 64, 1e-3, False),
    ("x2", 3, 8, 15 | 64, 1.0, False),
    ("prepushed", 8, 8, 7, 1e-3, False),
    ("x", 12, 16, 15, 1.0, True),
    ("x2", 12, 16, 15 | 64, 1e3, False),
    ("x", 32, 48, 15, 1e-3, False),
)


def capture_norm(updated: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The Eagle3 capture the boundary writes into ``cap_out``: the drafter's fc_norm of the updated residual, the RMS
    statistic and the normalization in float64 and rounded to BF16 once."""
    u = updated.double()
    return (u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + eps) * weight.double()).to(
        torch.bfloat16
    )


class M3McAllreduceNorm(McAllreduceNormReference):
    """One TP group's boundary: ``updated = bf16(residual + sum_r bf16(x_r + x2_r))``, ``normed = RMSNorm(updated)``.

    Every rank pushes its partial through the multicast mapping ``ws_mc_ptr`` into every rank's exchange, then polls
    its own view ``ws_uc`` (re-arming the words it read) and rotates the per-CTA call parities in ``flags``; the
    workspace is the ``McAllReduceWorkspace`` bucket of ``maxt`` tokens. All ranks must make the same calls in the
    same stream order. ``prepushed`` 2 means a producer already pushed ``x`` (and launched this grid after its
    pushes); 3 that two producers pushed ``x`` into exchange set A and ``x2`` into set B. Returns
    ``[normed, updated]`` or, with ``quant``, also the MXFP8 copy of ``normed`` (E4M3 rows, swizzled UE8M0).
    """

    ARCHS = frozenset({Arch.SM_107})

    # The tp4 decode boundaries (hidden 6144, 4 ranks, eps 1e-6). Buckets 8 / 16 / 48 are separate workspaces; the
    # 8-token bucket runs epilogue option 7 at 1, 2, 7, 8 tokens and 15 at 3..6, the others 15.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode token at the attention boundary, x only, bucket 8 option 7",
            spec=dict(m=1, maxt=8, opts=7, x2=False, quant=False, prepushed=0),
        ),
        Cell(
            why="MoE boundary at 4 tokens: shared + routed summed in-kernel, MXFP8 copy for the next QKV, option 15",
            spec=dict(m=4, maxt=8, opts=15, x2=True, quant=True, prepushed=0),
        ),
        Cell(
            why="a full 8-token bucket with the second addend",
            spec=dict(m=8, maxt=8, opts=7, x2=True, quant=False, prepushed=0),
        ),
        Cell(
            why="attention boundary whose rows the o_proj GEMV already pushed (prepushed 2)",
            spec=dict(m=8, maxt=8, opts=7, x2=False, quant=False, prepushed=2),
        ),
        Cell(
            why="routed engine pushed set A, shared down projection set B (prepushed 3), with the MXFP8 copy",
            spec=dict(m=6, maxt=8, opts=15, x2=True, quant=True, prepushed=3),
        ),
        Cell(
            why="12 tokens pushed by the o_proj GEMV into the 16-token bucket",
            spec=dict(m=12, maxt=16, opts=15, x2=False, quant=False, prepushed=2),
        ),
        Cell(
            why="the 9..13-token MoE kernel's sum into the 16-token bucket, MXFP8 copy",
            spec=dict(m=16, maxt=16, opts=15, x2=False, quant=True, prepushed=0),
        ),
        Cell(
            why="the 48-token bucket at a partial fill",
            spec=dict(m=30, maxt=48, opts=15, x2=False, quant=False, prepushed=0),
        ),
        Cell(
            why="the 48-token bucket full, second addend and MXFP8 copy",
            spec=dict(m=48, maxt=48, opts=15, x2=True, quant=True, prepushed=0),
        ),
        # Every other row count of the decode boundaries (modeling.MC_ALLREDUCE): the bucket and epilogue options the
        # target picks for it (ops/m3_mc_allreduce), the second addend and the MXFP8 copy alternating.
        *(
            Cell(
                why=f"{m} tokens: a boundary row count between the ones above",
                spec=dict(
                    m=m,
                    maxt=8 if m <= 8 else 16 if m <= 16 else 48,
                    opts=(7, 7, 15, 15, 15, 15, 7, 7)[m - 1] if m <= 8 else 15,
                    x2=m % 2 == 0,
                    quant=m % 3 == 0,
                    prepushed=0,
                ),
            )
            for m in range(1, 49)
            if m not in (1, 4, 8, 16, 30, 48)
        ),
        # Every other row count pushed by the o_proj (1..16) or the 1..8-token MoE engine (with the MXFP8 copy):
        # modeling.ATTN_PUSH / modeling.MOE_PUSH.
        *(
            Cell(
                why=f"{m} tokens prepushed: a pushed row count between the ones above",
                spec=dict(
                    m=m,
                    maxt=8 if m <= 8 else 16,
                    opts=(7, 7, 15, 15, 15, 15, 7, 7)[m - 1] if m <= 8 else 15,
                    x2=False,
                    quant=m <= 8,
                    prepushed=2,
                ),
            )
            for m in range(1, 17)
            if m not in (8, 12)
        ),
        # The Eagle3 drafter boundaries (modeling.DRAFT_MC_AR): option 16 (the row kernel's drafter form) on 23 / 31
        # at every draft-pass row count 1..8 (pass 0: 4 x requests, later passes: requests), x only.
        *(
            Cell(
                why=f"Eagle3 drafter boundary at {m} rows (opts {23 if m in (1, 2, 7, 8) else 31})",
                spec=dict(
                    m=m,
                    maxt=8,
                    opts=23 if m in (1, 2, 7, 8) else 31,
                    x2=False,
                    quant=False,
                    prepushed=0,
                    drafter=True,
                ),
            )
            for m in range(1, 9)
        ),
        # The same boundaries on the kernel's 8-CTA cluster drafter form (opts bit 128, without the carveout: 23 | 128),
        # alone and fed by the drafter projection's push (prepushed 2). The target does not launch this form (its
        # drafter boundary runs the row kernel); the cells keep the kernel's option certified.
        *(
            Cell(
                why=f"Eagle3 drafter boundary on the cluster kernel at {m} rows, prepushed {pre}",
                spec=dict(
                    m=m,
                    maxt=8,
                    opts=23 | 128,
                    x2=False,
                    quant=False,
                    prepushed=pre,
                    drafter=True,
                ),
            )
            for pre in (0, 2)
            for m in range(1, 9)
        ),
        # The Eagle3 capture epilogue (``cap_out``: ``capture_norm`` of the updated residual, written into a strided
        # [M, H] block of a [rows, 3H] capture buffer) at every case of ``_CAPTURE_CASES``, the fc_norm eps 1e-6 and
        # 1e-5 alternating; each case also without ``cap_out``.
        *(
            Cell(
                why=f"capture epilogue {'on' if cap else 'off'}, opts {opts}, {m} rows ({kind}) in bucket {maxt}, "
                f"scale {scale:g}",
                spec=dict(
                    m=m,
                    maxt=maxt,
                    opts=opts,
                    x2=kind == "x2",
                    quant=quant,
                    prepushed=2 if kind == "prepushed" else 0,
                    scale=scale,
                    cap=cap,
                    cap_eps=(1e-6, 1e-5)[i % 2],
                ),
            )
            for i, (kind, m, maxt, opts, scale, quant) in enumerate(_CAPTURE_CASES)
            for cap in (False, True)
        ),
    )

    note = """
    The epilogue option bits (1 early residual / weight load, 2 st.async cluster exchange, 4 early parity rotation,
    8 max carveout) are bit-identical by construction; only the four (bucket, option) pairs the target selects are
    built. `prepushed` 1 (pushed, grid wait kept) is accepted by the op but no caller passes it. `pdl` changes only
    launch overlap and is driven off in the cells.

    `normed` is gated to one BF16 rounding step: the kernel's RMS statistic is a warp / cluster tree of FP32 sums
    and its `rsqrtf` is approximate, so a row whose scaled value lands next to a BF16 midpoint can round either
    way. `updated` and the MXFP8 copy of the op's own `normed` are bit-exact.

    The capture written into `cap_out` is gated to two BF16 steps of `capture_norm` of the op's own `updated`: the
    same FP32 RMS tree and approximate `rsqrtf`, and the normalized row may be rounded to BF16 before the weight.
    """

    def reference(
        self,
        per_rank_x: Sequence[torch.Tensor],
        per_rank_x2: Optional[Sequence[torch.Tensor]],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        quant: bool,
        drafter: bool = False,
        cap_w: Optional[torch.Tensor] = None,
        cap_eps: float = 0.0,
    ) -> tuple[torch.Tensor, ...]:
        """The family boundary (``McAllreduceNormReference.reference``); with ``cap_w`` (a call with ``cap_out``) the
        outputs end with the capture the op writes into ``cap_out``, ``capture_norm`` of the updated residual."""
        outs = super().reference(per_rank_x, per_rank_x2, residual, norm_w, eps, quant, drafter)
        if cap_w is None:
            return outs
        return (*outs, capture_norm(outs[1], cap_w, cap_eps))

    def __call__(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        ws_uc: torch.Tensor,
        ws_mc_ptr: int,
        flags: torch.Tensor,
        rank: int,
        world: int,
        cluster: int,
        pdl: bool,
        maxt: int,
        quant: bool,
        prepushed: int,
        opts: int,
        cap_out: Optional[torch.Tensor] = None,
        cap_w: Optional[torch.Tensor] = None,
        cap_eps: float = 0.0,
    ) -> list[torch.Tensor]:
        return family_ops().minimax_m3_sm107_tp4_mc_allreduce_norm(
            x,
            x2,
            residual,
            norm_w,
            eps,
            ws_uc,
            ws_mc_ptr,
            flags,
            rank,
            world,
            cluster,
            pdl,
            None,
            None,
            maxt,
            quant,
            prepushed,
            opts,
            cap_out,
            cap_w,
            cap_eps,
        )

    def is_valid(
        self,
        x: torch.Tensor,
        x2: Optional[torch.Tensor],
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        ws_uc: torch.Tensor,
        ws_mc_ptr: int,
        flags: torch.Tensor,
        rank: int,
        world: int,
        cluster: int,
        pdl: bool,
        maxt: int,
        quant: bool,
        prepushed: int,
        opts: int,
        cap_out: Optional[torch.Tensor] = None,
        cap_w: Optional[torch.Tensor] = None,
        cap_eps: float = 0.0,
    ) -> None:
        h = residual.shape[-1]
        # The op checks norm_w's element count, not its layout: a strided view is read as packed memory.
        assert norm_w.is_contiguous(), (
            "norm_w must be contiguous; the kernel reads it as packed memory"
        )
        # The workspace is addressed as [set][parity][maxt][world][H / 2] words and never bounds-checked: a smaller
        # buffer (another bucket's, or one built for fewer ranks) is polled and re-armed out of range.
        need = 4 * maxt * world * (h // 2)
        assert ws_uc.is_contiguous() and ws_uc.numel() >= need, (
            f"ws_uc holds {ws_uc.numel()} words, the {maxt}-token bucket of {world} ranks needs {need}"
        )
        # Flags are per (token, cluster CTA) of the bucket; the op checks the count, not that they belong to the
        # workspace. Flags of another bucket hold another call history, and the parity they select is not the one the
        # peers push into: the poll then waits on the other half forever or reads last call's rows.
        assert flags.numel() == maxt * cluster, (
            f"flags has {flags.numel()} counters; the {maxt}-token bucket's are exactly {maxt * cluster}"
        )


m3_mc_allreduce_norm = M3McAllreduceNorm()
