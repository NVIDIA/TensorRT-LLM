# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tensor-parallel all-reduce of a decode step's partial rows fused with the mHC boundary after it.

One launch runs TensorRT-LLM's Lamport one-shot all-reduce on the TP group's all-reduce workspace, so
its calls interleave with the library's one-shot all-reduce on that workspace, and then the boundary
between two mHC-wrapped blocks: the previous block's post-mapping into the residual streams and the
next block's pre-mapping (mixer, Sinkhorn-normalized stream combination, RMS-normalized layer input).
It takes decode steps of up to 128 rows (``max_rows``) in place of the library all-reduce and
``mHC.fused_hc``. The grid is one cluster of 16 CTAs per 4, 8, 12, 16 or 20 rows; each CTA owns 256
columns and loads its slice of the mixer weights before the grid-dependency wait. Each row's
partial sums go to one CTA of the cluster, which adds them in a fixed order and sends every CTA
the row's coefficients, over distributed shared memory. Between two calls the Sinkhorn
normalization of the stream combination can move into the second call (``comb_logits_out`` /
``comb_logits_in``), where it runs while the all-reduce is in flight. After the decode MoE engine
the partial can be the experts' FP32 partials, which the kernel adds (the engine's combine) before its
push, so the engine ends without its own grid-wide combine. The kernel is in ``csrc/mhcArBoundary.cu``.
"""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops
from ..mhc.mhc_big_fuse import sinkhorn
from ..mhc.mhc_fused_hc import DETERMINISTIC_TACTIC, MIX, fused_hc_scratch, mhc_fused_hc
from ..mhc.mhc_gemm_sqrsum import mhc_gemm_sqrsum

WORLD = 4
MAX_ROWS = 128
MULT = 4
HIDDEN = 4096
#: From this many rows on the mixer reads the BF16-rounded streams; below, the FP32 streams.
ROUNDED_ROWS = 32
#: A partial given before its last sum: FP32 ``[rows, SLOTS, 4096]``, the decode MoE engine's experts.
SLOTS = 9


def sum_slots(partial: torch.Tensor) -> torch.Tensor:
    """The BF16 partial of a partial given as FP32 slots (unchanged if it is BF16 already): slot 8, then slots 0 to 7
    added in that order in FP32, rounded once to BF16 (the decode MoE engine's combine: the shared expert, then the
    picks)."""
    if partial.dtype != torch.float32:
        return partial
    acc = partial[:, SLOTS - 1].clone()
    for s in range(SLOTS - 1):
        acc = acc + partial[:, s]
    return acc.to(torch.bfloat16)


def comb_logits(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """``[M, 4, 4]`` FP32: the next block's stream-combination logits from the new BF16 ``streams``, the
    Sinkhorn input of ``mhc_big_fuse.reference``."""
    rows = streams.shape[0]
    mixes, sqrsum = mhc_gemm_sqrsum.reference(streams.reshape(rows, -1), fn, 0)
    rstd = torch.rsqrt(sqrsum.float().reshape(rows, 1) / (MULT * HIDDEN) + norm_eps)
    scaled = mixes.float().reshape(rows, MIX) * rstd
    s, b = scale.float().reshape(-1), base.float().reshape(-1)
    return (scaled[:, 2 * MULT :] * s[2] + b[2 * MULT : MIX]).reshape(rows, MULT, MULT)


class MhcArBoundary(OpWrapper):
    """The mHC boundary after a block whose output each of the 4 ranks holds a partial of.

    ``partial`` is this rank's ``[M, 4096]`` BF16 share of the block output; their sum over the group,
    rounded to BF16 like the library's one-shot all-reduce, is the block output ``x``. A share may also be
    given before its last sum, as the FP32 ``[M, 9, 4096]`` partials of the decode MoE engine's experts
    (``decode_moe_engine(..., combine=False)``), which the kernel first adds as the engine's combine does
    (``sum_slots``), bit for bit. ``residual`` ``[M, 4, 4096]`` BF16 holds the streams, ``post``
    ``[M, 4]`` and ``comb`` ``[M, 4, 4]`` FP32 the previous block's coefficients; ``fn``, ``scale``
    and ``base`` are the next block's mixer and ``norm_weight`` its input RMSNorm. ``workspace`` is
    the group's all-reduce workspace and ``rank`` this rank in it.

    Returns ``(residual_out, post_out, comb_out, layer_input)``: the streams ``post * x + comb^T
    streams`` (BF16), the next block's ``post`` and Sinkhorn-normalized ``comb`` (FP32, ``[M, 4]`` and
    ``[M, 4, 4]``) and its RMS-normalized layer input (BF16) -- what the library all-reduce followed by
    ``mHC.fused_hc(..., norm_weight=...)`` returns, ``post`` without its trailing unit dimension.

    With ``comb_logits_out`` the returned ``comb`` is the Sinkhorn normalization's input (the logits),
    and with ``comb_logits_in`` the given ``comb`` is: the next call normalizes it, bit for bit as this
    one would have, so a chain of calls passes the logits between them.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # GLM-5.3-Flash at tp4: hc_mult 4, hidden 4096, 20 Sinkhorn iterations.
    _GLM = dict(world=WORLD, mult=MULT, hidden=HIDDEN, sinkhorn_iters=20)
    CELLS: tuple[Cell, ...] = (
        Cell(why="decode of one request without MTP", spec=dict(rows=1, **_GLM)),
        Cell(why="MTP-3 verify of one request", spec=dict(rows=4, **_GLM)),
        Cell(why="MTP-3 verify of two requests in full clusters", spec=dict(rows=8, **_GLM)),
        Cell(why="MTP-3 verify of four requests across clusters", spec=dict(rows=16, **_GLM)),
        Cell(
            why="MTP-3 verify of seven requests, the largest verify step with FP32 streams",
            spec=dict(rows=28, **_GLM),
        ),
        Cell(
            why="First FP32-stream step that needs 8-row groups on GB300, with a partial last group",
            spec=dict(rows=29, **_GLM),
        ),
        Cell(
            why="MTP-3 verify of eight requests: the first BF16-stream mixer",
            spec=dict(rows=32, **_GLM),
        ),
        Cell(why="MTP-3 verify of 14 requests: seven 8-row clusters", spec=dict(rows=56, **_GLM)),
        Cell(why="MTP-3 verify of 16 requests: 12-row clusters", spec=dict(rows=64, **_GLM)),
        Cell(why="MTP-3 verify of 28 requests: seven 16-row clusters", spec=dict(rows=112, **_GLM)),
        Cell(
            why="MTP-3 verify of 32 requests: the kernel's 128-row bound, 20-row clusters",
            spec=dict(rows=128, **_GLM),
        ),
    )

    note = """
    The kernel is compiled for 4 ranks, hc_mult 4 and hidden 4096 and holds at most 128 rows. Every
    cluster of its grid must be resident at once. The launch takes the smallest group of rows whose
    clusters the device holds. GB300 holds seven clusters of 16 CTAs. Groups have 4 rows up to 28
    rows, 8 up to 56, 12 up to 84, 16 up to 112, then 20. ``max_rows`` gives the limit on the
    current device. The kernel shares the workspace's Lamport state (receive buffers, flag, counter,
    clear size) with the library one-shot all-reduce. Order their calls on one stream.

    Against the unfused boundary (the library all-reduce, then ``mHC.fused_hc``) at the tactic a
    decode step's autotuner picks: the all-reduced rows and the new streams are the same bits (the
    same FP32 sums in the same order, rounded once). The mixer runs on BF16 tensor cores and sums in
    its own order: from 32 rows on it multiplies the BF16 streams, like the TF32 tactics; below 32
    rows also their BF16 rounding remainders, so the FP32 streams before their rounding, like the
    CUDA-core FMA tactics. The weights enter as a BF16 high part plus, where some weight is not a
    BF16 value, a BF16 remainder (the checkpoint's BF16 values exactly, any FP32 weight to 16
    significant bits). The coefficients repeat BigFuse's fast-math arithmetic; the mixer's sum of
    squares is the trace of the 4 x 4 Gram matrix of the BF16 streams, and the RMSNorm scale of the
    collapsed row (rounded to BF16 before it, as BigFuse does) comes from the same Gram matrix
    instead of a second reduction over the rounded row. Every rank computes the same bits.
    """

    def __call__(
        self,
        partial: torch.Tensor,
        workspace: torch.Tensor,
        rank: int,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: torch.Tensor,
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        comb_logits_in: bool,
        comb_logits_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = partial.shape[0]
        residual_out = torch.empty_like(residual)
        post_out = torch.empty((rows, MULT), dtype=torch.float32, device=partial.device)
        comb_out = torch.empty((rows, MULT, MULT), dtype=torch.float32, device=partial.device)
        layer_input = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=partial.device)
        native_ops.mhc_ar_boundary(
            partial,
            workspace,
            rank,
            residual,
            post,
            comb,
            fn,
            scale,
            base,
            norm_weight,
            sinkhorn_iters,
            norm_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            layer_input_eps,
            residual_out,
            post_out,
            comb_out,
            layer_input,
            comb_logits_in,
            comb_logits_out,
            get_env_enable_pdl(),
        )
        return residual_out, post_out, comb_out, layer_input

    def reference(
        self,
        partial: Sequence[torch.Tensor],
        workspace: torch.Tensor,
        rank: int,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: torch.Tensor,
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        comb_logits_in: bool,
        comb_logits_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The unfused boundary in FP32 torch. A collective: ``partial`` is the group's partials in rank
        order, not this rank's one; ``workspace`` and ``rank`` are ignored.

        The group's FP32 sum rounded to BF16 (the library all-reduce), then ``mhc_fused_hc.reference``:
        the BF16 new streams, a true-FP32 mixer over them, and the collapsed layer input rounded to BF16
        before its RMSNorm. ``comb`` is first normalized with ``comb_logits_in``, and with
        ``comb_logits_out`` the returned ``comb`` is its logits (``comb_logits``).
        """
        x = torch.stack([sum_slots(p).float() for p in partial]).sum(0).to(torch.bfloat16)
        rows = x.shape[0]
        if comb_logits_in:
            comb = sinkhorn(comb.float().reshape(rows, MULT, MULT), sinkhorn_iters, sinkhorn_eps)
        y_ws, r_ws, done_ws = fused_hc_scratch(rows, DETERMINISTIC_TACTIC, x.device)
        new, post_out, comb_out, layer_input = mhc_fused_hc.reference(
            x,
            residual,
            post,
            comb,
            fn,
            scale,
            base,
            norm_weight,
            sinkhorn_iters,
            norm_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            layer_input_eps,
            DETERMINISTIC_TACTIC,
            y_ws,
            r_ws,
            done_ws,
        )
        if comb_logits_out:
            comb_out = comb_logits(new, fn, scale, base, norm_eps)
        return new.reshape(residual.shape), post_out.reshape(rows, MULT), comb_out, layer_input

    def is_valid(
        self,
        partial: torch.Tensor,
        workspace: torch.Tensor,
        rank: int,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: torch.Tensor,
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        comb_logits_in: bool,
        comb_logits_out: bool,
    ) -> None:
        rows, hidden = partial.shape[0], partial.shape[-1]
        assert 1 <= rows <= MAX_ROWS, f"{rows} rows; at most {MAX_ROWS}"
        if partial.dtype == torch.float32:
            assert partial.shape == (rows, SLOTS, HIDDEN) and partial.is_contiguous(), (
                "a partial given as FP32 slots is [rows, 9, 4096]"
            )
            assert partial.data_ptr() % 16 == 0
        assert hidden == HIDDEN and residual.shape == (rows, MULT, HIDDEN), (
            "the kernel is compiled for hc_mult 4 and hidden 4096"
        )
        assert workspace.numel() == 3 * WORLD + 2 and 0 <= rank < WORLD, (
            f"the kernel is compiled for {WORLD} ranks (a workspace of {3 * WORLD + 2} pointers)"
        )
        for t in (
            (residual, norm_weight)
            if partial.dtype == torch.float32
            else (partial, residual, norm_weight)
        ):
            assert t.dtype == torch.bfloat16 and t.is_contiguous()
        for t in (post, comb, fn, scale, base):
            assert t.dtype == torch.float32 and t.is_contiguous()
        assert post.numel() == rows * MULT and comb.numel() == rows * MULT * MULT
        assert fn.shape == ((2 + MULT) * MULT, MULT * HIDDEN)


mhc_ar_boundary = MhcArBoundary()


def max_rows(device: torch.device | int) -> int:
    """The most rows R such that ``mhc_ar_boundary`` takes every row count from 1 to R on ``device``
    (a CUDA device; one without an index is the current device): ``MAX_ROWS`` where the device holds
    the kernel's clusters (7 on GB300), fewer where it holds fewer."""
    device = torch.device(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    return int(native_ops.mhc_ar_boundary_max_rows(index))
