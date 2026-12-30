# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_sparse_decode` on the SM107 lineage of the fused kernel, from the family library (`csrc/csa2SparseDecodeSc`):
the engine kernel's operands and math with SM107 instances, picked per call by row count and operand formats."""

from __future__ import annotations

import functools
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2._native import load_family_ops
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .csa2_sparse_decode import HEADS, csa2_sparse_decode, csa2_sparse_decode_operands

native_ops = load_family_ops(__name__)

#: Rows from which an E4M3-query MXFP8-output call with compressed selections takes the DQ_BIJ instances (the same
#: bytes, faster from here on; a grid of one whole token per CTA takes the mid-row instance instead).
DQ_BIJ_MIN_ROWS = 192
#: The split-KV combine lets the next kernel (the grouped O-A projection) launch at its start, as an attention grid
#: without split tokens does; the next kernel still waits for the whole grid before it reads.
COMBINE_EARLY = True
#: Rows (fewer than the SMs) that run one CTA per row without the split-KV combine, for E4M3-query MXFP8-output calls
#: with compressed selections: the cost model's 3-5-way split is slower there (one online softmax, no FP32 merge).
NOSPLIT_ROWS = (36, 70)
#: Rows from which E4M3-query MXFP8-output calls with compressed selections prefetch the top-k rows into L2.
IDXPF_MIN_ROWS = 768
#: Rows from which such a call's DQ_BIJ instances free O before the MXFP8 epilogue math (the same bytes).
FASTFREE_MIN_ROWS = 768


@functools.cache  # the GPU's answer does not change
def csa2_sparse_decode_sc_supported(heads: int, device) -> bool:
    """True when the lineage serves this layer: 64 query heads on SM107 with the family library built for it."""
    if heads != HEADS or torch.cuda.get_device_capability(device) != (10, 7):
        return False
    with torch.cuda.device(device):
        return bool(native_ops.csa2_sparse_decode_sc_supported())


def csa2_sparse_decode_sc_workspace(device) -> torch.Tensor:
    """Scratch the kernel needs (any contents); the target allocates it once per device, eagerly, and passes it in."""
    with torch.cuda.device(device):
        size = int(native_ops.csa2_sparse_decode_sc_workspace_size())
    return torch.empty(size, dtype=torch.uint8, device=device)


class Csa2SparseDecodeSc(OpWrapper):
    """`csa2_sparse_decode` on SM107's lineage of the fused kernel, with its arguments, result and reference; the
    instance is picked per call by row count, formats and selections against the row constants above."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep MID band: 51 requests x 5 rows (255), E4M3 query, MXFP8 output, ratio 1: split, DQ_BIJ",
            spec=dict(reqs=51, per=5, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep MID band: 43 x 5 rows (215), ratio 2: the band's low end, above the DQ_BIJ boundary",
            spec=dict(reqs=43, per=5, ratio=2, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep MID band: 55 x 5 rows (275), ratio 1: the band's top",
            spec=dict(reqs=55, per=5, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep HI band: 192 x 4 rows (768), ratio 2: whole tokens only, DQ_BIJ no-split",
            spec=dict(reqs=192, per=4, ratio=2, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep HI band: 220 x 4 rows (880), ratio 1: a remainder cut in five, generic combine",
            spec=dict(reqs=220, per=4, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep HI band: 230 x 4 rows (920), ratio 2: a remainder cut in two, two-part combine",
            spec=dict(reqs=230, per=4, ratio=2, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep HI band: 252 x 4 rows (1008), ratio 1",
            spec=dict(reqs=252, per=4, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep gap rows: 6 x 6 rows (36), ratio 1: the no-split band (its bf16-output call splits five ways)",
            spec=dict(reqs=6, per=6, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="dep gap rows: 11 x 6 rows (66), ratio 2: the no-split band (its bf16-output call splits three ways)",
            spec=dict(reqs=11, per=6, ratio=2, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="one whole token per CTA: 40 x 5 rows (200), ratio 1: the mid-row instance",
            spec=dict(reqs=40, per=5, ratio=1, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="one row (a near-idle rank), ratio 2: split over five CTAs, generic combine",
            spec=dict(reqs=1, per=1, ratio=2, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="window-only layer: 51 x 5 rows (255), no compression: the window instance",
            spec=dict(reqs=51, per=5, ratio=0, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="window-only layer: 252 x 4 rows (1008), no compression",
            spec=dict(reqs=252, per=4, ratio=0, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="window-only layer at 32-212 rows: 40 x 5 rows (200), no compression: the mid-row instance",
            spec=dict(reqs=40, per=5, ratio=0, fp8_q=True, mxfp8=True),
        ),
        Cell(
            why="bf16 query, MXFP8 output (eager and 17-31-row graph steps): 6 x 4 rows (24), ratio 2: split",
            spec=dict(reqs=6, per=4, ratio=2, fp8_q=False, mxfp8=True),
        ),
        Cell(
            why="bf16 query, MXFP8 output (an eager step): 40 x 5 rows (200), ratio 1: one token per CTA",
            spec=dict(reqs=40, per=5, ratio=1, fp8_q=False, mxfp8=True),
        ),
        Cell(
            why="bf16 query, MXFP8 output (an eager MID step): 51 x 5 rows (255), ratio 1: 3-buffer instance, split",
            spec=dict(reqs=51, per=5, ratio=1, fp8_q=False, mxfp8=True),
        ),
        Cell(
            why="E4M3 query, bf16 output: 51 x 5 rows (255), ratio 1: the 4-buffer instance's bf16 epilogue",
            spec=dict(reqs=51, per=5, ratio=1, fp8_q=True, mxfp8=False),
        ),
        Cell(
            why="bf16 query and output (eager steps below the FP8-query rows): 6 x 4 rows (24), ratio 2",
            spec=dict(reqs=6, per=4, ratio=2, fp8_q=False, mxfp8=False),
        ),
        Cell(
            why="bf16 query and output: 51 x 5 rows (255), ratio 1: the 3-buffer instance on SM107",
            spec=dict(reqs=51, per=5, ratio=1, fp8_q=False, mxfp8=False),
        ),
        Cell(
            why="context chunks of two requests (bf16), ratio 1: the context form",
            spec=dict(ctx=[(5000, 300), (130, 40)], ratio=1),
        ),
        # the dep2 context servers' decoder half (140 rows per finishing request, long histories): bf16 query, the
        # grouped O-A input as the output (`mxfp8_out`)
        Cell(
            why="dep2 decoder half: 10 requests x 140 rows (1400), bf16 query, MXFP8 output, ratio 1",
            spec=dict(ctx=[(900 + 517 * i, 140) for i in range(10)], ratio=1, mxfp8=True),
        ),
        Cell(
            why="dep2 decoder half: 18 x 140 rows (2520), bf16 query, MXFP8 output, ratio 2",
            spec=dict(ctx=[(700 + 311 * i, 140) for i in range(18)], ratio=2, mxfp8=True),
        ),
        Cell(
            why="dep2 held decoder half: 30 x 140 rows (4200), bf16 query, MXFP8 output, window only",
            spec=dict(ctx=[(600 + 173 * i, 140) for i in range(30)], ratio=0, mxfp8=True),
        ),
        Cell(
            why="dep2 held decoder half: 58 x 140 rows (8120), bf16 query, MXFP8 output, ratio 1",
            spec=dict(ctx=[(800 + 89 * i, 140) for i in range(58)], ratio=1, mxfp8=True),
        ),
    )
    note = """
    Against the plain-torch reference the agreement is bf16-level (probabilities rounded to bf16 in the kernel), with
    the band of `csa2_sparse_decode`'s test; the MXFP8 output is the engine's inverse_rope_mxfp8 of the bf16 output.
    """

    def __call__(
        self,
        workspace: torch.Tensor,
        q: torch.Tensor,
        sink: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_table: torch.Tensor,
        window: int,
        scale: float,
        main_pool: Optional[torch.Tensor] = None,
        main_table: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        ratio: int = 0,
        step_rows: Optional[torch.Tensor] = None,
        cs: Optional[torch.Tensor] = None,
        swa_rows: Optional[torch.Tensor] = None,
        visible: Optional[torch.Tensor] = None,
        floor: Optional[torch.Tensor] = None,
        req_cs: Optional[torch.Tensor] = None,
        mxfp8_out: Optional[tuple] = None,
    ) -> "torch.Tensor | tuple":
        """As `csa2_sparse_decode`; `workspace` is the scratch of `csa2_sparse_decode_sc_workspace`."""
        operands, result = csa2_sparse_decode_operands(
            workspace, q, sink, pos, rid, swa_pool, swa_table, window, scale, main_pool, main_table,
            topk_idx, ratio, step_rows, cs, swa_rows, visible, floor, req_cs, mxfp8_out,
        )  # fmt: skip
        native_ops.csa2_sparse_decode_sc(
            *operands,
            DQ_BIJ_MIN_ROWS,
            COMBINE_EARLY,
            *NOSPLIT_ROWS,
            IDXPF_MIN_ROWS,
            FASTFREE_MIN_ROWS,
        )
        return result

    def reference(
        self,
        workspace: torch.Tensor,
        q: torch.Tensor,
        sink: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_table: torch.Tensor,
        window: int,
        scale: float,
        main_pool: Optional[torch.Tensor] = None,
        main_table: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        ratio: int = 0,
        step_rows: Optional[torch.Tensor] = None,
        cs: Optional[torch.Tensor] = None,
        swa_rows: Optional[torch.Tensor] = None,
        visible: Optional[torch.Tensor] = None,
        floor: Optional[torch.Tensor] = None,
        req_cs: Optional[torch.Tensor] = None,
        mxfp8_out: Optional[tuple] = None,
    ) -> torch.Tensor:
        """`csa2_sparse_decode.reference`: the same computation."""
        return csa2_sparse_decode.reference(
            workspace, q, sink, pos, rid, swa_pool, swa_table, window, scale, main_pool, main_table,
            topk_idx, ratio, step_rows, cs, swa_rows, visible, floor, req_cs, mxfp8_out,
        )  # fmt: skip

    def is_valid(
        self,
        workspace: torch.Tensor,
        q: torch.Tensor,
        sink: torch.Tensor,
        pos: torch.Tensor,
        rid: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_table: torch.Tensor,
        window: int,
        scale: float,
        main_pool: Optional[torch.Tensor] = None,
        main_table: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        ratio: int = 0,
        step_rows: Optional[torch.Tensor] = None,
        cs: Optional[torch.Tensor] = None,
        swa_rows: Optional[torch.Tensor] = None,
        visible: Optional[torch.Tensor] = None,
        floor: Optional[torch.Tensor] = None,
        req_cs: Optional[torch.Tensor] = None,
        mxfp8_out: Optional[tuple] = None,
    ) -> None:
        """`csa2_sparse_decode.is_valid`: the same operand contract."""
        csa2_sparse_decode.is_valid(
            workspace, q, sink, pos, rid, swa_pool, swa_table, window, scale, main_pool, main_table,
            topk_idx, ratio, step_rows, cs, swa_rows, visible, floor, req_cs, mxfp8_out,
        )  # fmt: skip


csa2_sparse_decode_sc = Csa2SparseDecodeSc()
