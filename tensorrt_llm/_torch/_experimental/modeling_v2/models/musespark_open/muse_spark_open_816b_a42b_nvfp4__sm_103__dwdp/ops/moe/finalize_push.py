# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's post-expert finalize of a stack round, pushed straight into each source's combine-in buffer.

``as_kernels.cuh``'s ``fin2_kernel``: one CTA of 128 threads per dispatched row ``s * rmax + c``; each of its top-8
slots whose expert ran on this rank (``index`` in ``[0, gemm2 rows)``) contributes ``w * rmsnorm((1 + gain) *
gemm2_row)``; the FP32 sum is rounded once to BF16. The arithmetic is the sparse finalize's
(``ops/moe/finalize_bf16``'s ``sparse`` / ``hoisted`` kernels) as Triton 3.8 lowers it -- per thread 32 elements
of the 4,096 (the blocked layout: 8 per thread, 4 repetitions), the sum of squares as packed ``f32x2`` FMAs in
the lowering's order, the warp butterfly 16..1, the cross-warp ``(w0 + w2) + (w1 + w3)``, ``div.full.f32`` by
4,096, ``rsqrt.approx.ftz``, the slots accumulated in order by ``fma(normed, w, acc)`` from +0 -- so every stored
value is that kernel's. ``push`` stores a row that has a local slot into its source's ``CIN[parity][me][c]`` (64-bit
stores; a word equal to the combine's sentinel, only possible from a NaN quad, as ``0x7FFF`` x 4) and then resets the
row's dispatch chunks in this rank's LX copy to the sentinel; without ``push`` every row is written to ``out``.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HIDDEN = 4096
TOP_K = 8


class FinalizePush(OpWrapper):
    """``row[t] = round(sum_k [local k] w[t,k] * rmsnorm((1 + gain) * gemm2[index[t,k]]))`` for every dispatched row
    of a round of ``ep_size x runtime_max_tokens_per_rank`` rows, pushed to its source (``push``) or written to
    ``out``.

    Fusion boundary: the expert runner producing ``gemm2`` is before; the stack's combine reading the combine-in
    buffers is after (``push``); with ``push`` the kernel is also the reset owner of the round's LX chunks.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the smallest stack round at EP8 (160 dispatched rows: the sparse band's first)",
            spec=dict(rows=160),
        ),
        Cell(
            why="a decode step of 32 requests per rank (256 dispatched rows)", spec=dict(rows=256)
        ),
        Cell(why="1,024 rows (128 tokens per rank)", spec=dict(rows=1024)),
        Cell(
            why="the envelope's edge (2,048 rows: a DFlash verify step of 32 requests x 8 rows per rank)",
            spec=dict(rows=2048),
        ),
        Cell(
            why="sanitized pad rows (every slot -1) among real rows: zeros, not pushed",
            spec=dict(rows=256, pad_rows=True),
        ),
        Cell(
            why="wide dynamic range, underflowing and NaN / inf rows (the tree, the div and the rsqrt edges)",
            spec=dict(rows=256, values="edge"),
        ),
    )

    note = """
    Bitwise ``finalize_bf16``'s sparse and hoisted kernels (the served band of 160 and more dispatched rows) on
    every row, which the test checks against those kernels and the diag (criteria: 106,496 rows incl.
    wide range, tiny, overflow, NaN / inf). Not the tile kernel's (below 160 rows the built-in sums the slots in
    another order): the stack does not take those rounds. The tree is Triton 3.8's lowering of the sparse kernel;
    a Triton upgrade or a change of that kernel needs the diag again.

    PDL: the gain (a constant parameter) is loaded before ``griddepcontrol.wait``; with ``push`` the trigger follows
    the pushes (a CTA barrier), before the resets; without ``push`` the trigger is at exit (as the Triton kernel's)
    unless ``early_trigger`` (right after the wait).
    """

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
    ) -> Optional[torch.Tensor]:
        """``gemm2_output`` rows of 4,096 BF16 at unit stride, ``expanded_idx_to_permuted_idx`` / ``routing_weights``
        dense ``[ep * rmax, 8]``; ``lx`` / ``hop`` the symmetric regions (``push``) or None; ``out`` the
        ``[ep * rmax, 4096]`` BF16 output without ``push``. Returns ``out``."""
        from ..comm._a2a import library

        lib = library.a2a_stack()
        f = lib.FinalizeArgs()
        f.g2, f.g2_rs = gemm2_output.data_ptr(), gemm2_output.stride(0)
        f.e2p, f.w, f.nw = (
            expanded_idx_to_permuted_idx.data_ptr(),
            routing_weights.data_ptr(),
            norm_weight.data_ptr(),
        )
        f.out = out.data_ptr() if out is not None else 0
        f.lx0, f.lx_stride = (lx.data_ptr(), lx.stride(0)) if lx is not None else (0, 0)
        f.sy0, f.sy_stride = (hop.data_ptr(), hop.stride(0)) if hop is not None else (0, 0)
        f.eps, f.g2_rows = float(eps), int(gemm2_rows)
        f.me, f.ep, f.rmax, f.par = (
            int(ep_rank),
            int(ep_size),
            int(runtime_max_tokens_per_rank),
            int(parity),
        )
        f.flags, f.meta = 0, 1
        f.trig_mode = 0 if (push or early_trigger) else 1
        rc = lib.lib.dep8_a2a_stack_finalize(
            lib.ctypes.byref(f),
            1 if push else 0,
            1 if pdl else 0,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(
                f"finalize_push: launch failed (rc={rc}; < 0: outside the kernel's envelope)"
            )
        return out

    def reference(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
    ) -> torch.Tensor:
        """FP64: each local slot's row scaled by ``1 + gain``, RMS-normalized, weighted, summed; rounded once to
        BF16 (the rows the kernel writes or pushes; the regions, parity and launch flags are ignored)."""
        rows = routing_weights.reshape(-1, TOP_K).shape[0]
        index = expanded_idx_to_permuted_idx.reshape(rows, TOP_K).long()
        local = (index >= 0) & (index < int(gemm2_rows))
        g = gemm2_output[index.clamp(min=0)][..., :HIDDEN].double() * (norm_weight.double() + 1.0)
        normed = g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)
        w = routing_weights.reshape(rows, TOP_K).double() * local
        return (normed * w[..., None]).sum(dim=1).to(torch.bfloat16)

    def is_valid(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
    ) -> None:
        """The kernel reads one row stride, dense ``[rows, 8]`` index / weight buffers, 4,096 BF16 gain values, and
        writes dense BF16 rows; it bounds the index by ``gemm2_rows`` only."""
        rows = int(ep_size) * int(runtime_max_tokens_per_rank)
        if (
            gemm2_output.dtype != torch.bfloat16
            or gemm2_output.stride(-1) != 1
            or gemm2_output.shape[-1] < HIDDEN
        ):
            raise ValueError(
                "finalize_push reads BF16 gemm2 rows of >= 4096 elements with unit stride"
            )
        if int(gemm2_rows) > gemm2_output.shape[0]:
            raise ValueError(
                "gemm2_rows bounds the index: it must not exceed the rows gemm2_output holds"
            )
        if (
            expanded_idx_to_permuted_idx.numel() != rows * TOP_K
            or not expanded_idx_to_permuted_idx.is_contiguous()
        ):
            raise ValueError(f"finalize_push reads a dense [{rows}, {TOP_K}] index")
        if routing_weights.numel() != rows * TOP_K or routing_weights.dtype != torch.bfloat16:
            raise ValueError(f"finalize_push reads dense [{rows}, {TOP_K}] BF16 weights")
        if norm_weight.numel() != HIDDEN or norm_weight.dtype != torch.bfloat16:
            raise ValueError("finalize_push reads a BF16 [4096] gain")
        if not push and (
            out is None
            or out.dtype != torch.bfloat16
            or tuple(out.shape) != (rows, HIDDEN)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"finalize_push without push writes a dense BF16 [{rows}, {HIDDEN}] output"
            )
        if push and (lx is None or hop is None):
            raise ValueError(
                "finalize_push with push stores into the hop region and resets the LX region"
            )


finalize_push = FinalizePush()
