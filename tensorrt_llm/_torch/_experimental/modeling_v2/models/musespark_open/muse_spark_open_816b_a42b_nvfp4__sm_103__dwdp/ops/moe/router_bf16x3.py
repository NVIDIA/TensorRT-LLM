# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE router at 3..32 rows: BF16x3 tensor-core split-K, then a fixed-order PDL reduce.

The router is an FP32 ``[256, 8192]`` weight times BF16 rows. At a decode step's row counts
the built-in TF32x3 tensor-core router is bound by its 192 chained ``mma.sync`` per warp, not
by memory. Here every CTA holds all rows of the step, so the 8.39 MB weight is read exactly
once, and its dependent MMA chain is short: the grid is ``(256 / BLOCK_N) x (8192 / 64)``,
each CTA one 64-wide slice of the hidden dimension. The weight tile is split exactly into three
BF16 terms (``w == w0 + w1 + w2`` for a normal FP32 value, the CuTe BF16x3 router's
decomposition); ``x`` is BF16, so every BF16 x BF16 product is exact in FP32. The leading term
and the two residual terms accumulate separately in FP32 and are added once per CTA. A second
kernel sums the 128 FP32 partials in a fixed order and applies the metap multiplier (the
built-in reduce's form). The weight is a constant parameter: it is loaded and split before
``griddepcontrol.wait``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

EXPERTS = 256
HIDDEN = 8192
#: The band: fewer rows run the built-in projection kernel (one weight pass per row, the
#: fastest measured at 1..2 rows), more rows the built-in tensor-core router (33..128).
MIN_ROWS = 3
MAX_ROWS = 32
#: Hidden-dimension slice per CTA, and so the number of partials the reduce sums.
BLOCK_K = 64
SPLITS = HIDDEN // BLOCK_K


def tiles(rows: int):
    """``(BLOCK_M, BLOCK_N)`` per CTA (the VR sweep): 32 experts per CTA up to 16 rows, 64 above."""
    return (16, 32) if rows <= 16 else (32, 64)


@triton.jit
def _router_bf16x3_kernel(
    hidden_states,
    weight,
    partials,
    tokens_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    experts = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    k = split * BLOCK_K + tl.arange(0, BLOCK_K)
    w = tl.load(weight + experts[None, :] * 8192 + k[:, None])
    w0 = w.to(tl.bfloat16)
    r1 = w - w0.to(tl.float32)
    w1 = r1.to(tl.bfloat16)
    w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    tokens = tl.arange(0, BLOCK_M)
    mask = tokens[:, None] < tokens_n
    x = tl.load(hidden_states + tokens[:, None] * 8192 + k[None, :], mask, other=0.0)
    acc = tl.dot(x, w0)
    res = tl.dot(x, w1)
    res = tl.dot(x, w2, res)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        partials + split * tokens_n * 256 + tokens[:, None] * 256 + experts[None, :],
        acc + res,
        mask,
    )


@triton.jit
def _router_bf16x3_reduce_kernel(
    partials, output, scale, size, SPLITS: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr
):
    # Fixed-order split-K sum, then the metap scale (the built-in reduce's form).
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    values = tl.load(
        partials + splits[:, None] * size + offsets[None, :],
        offsets[None, :] < size,
        other=0.0,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(output + offsets, tl.sum(values, axis=0) * scale, offsets < size)


class RouterBf16x3(OpWrapper):
    """``logits = (x @ w.T) * scale`` for 3..32 BF16 rows ``x [T, 8192]`` and the FP32 router
    weight ``w [256, 8192]``; FP32 ``[T, 256]`` out.

    Fusion boundary: the pre-FFN norm producing ``x`` is before; the top-8 routing consuming
    the logits is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the band's first row count (fewer rows keep the built-in projection kernel)",
            spec=dict(rows=3),
        ),
        Cell(why="a decode step of 8 requests (16-row tile)", spec=dict(rows=8)),
        Cell(why="the first row count on the 32-row tile", spec=dict(rows=17)),
        Cell(
            why="a decode step of 32 requests (the workload) and the band's top", spec=dict(rows=32)
        ),
    )

    note = """
    The target's MoE chain calls this op at 3..32 rows. Not bitwise the built-in TF32x3 /
    projection routers it replaces (another split of the weight and another summation order);
    accuracy-gated (GSM8K at the served gate). Batch variance:
    one row's logits do not depend on the other rows of the step (each CTA's MMA treats the
    rows independently and the reduce sums per element), so a row is bitwise the same at every
    row count of the band; across bands (the built-in kernels below 3 and from 33 rows, the
    CuTe BF16x3 router above 128) it differs at FP32 rounding.

    PDL: the weight loads and their split are issued before ``griddepcontrol.wait`` (a
    constant parameter); both kernels trigger their dependents before their final store, and
    each consumer the target launches after them waits before reading what they store (the
    reduce reads the partials after its wait; the top-8 after the reduce reads the logits
    after its wait or is launched without PDL).
    """

    def __call__(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float, pdl: bool
    ) -> torch.Tensor:
        rows = hidden_states.shape[0]
        block_m, block_n = tiles(rows)
        partials = torch.empty(
            (SPLITS, rows, EXPERTS), device=hidden_states.device, dtype=torch.float32
        )
        output = torch.empty((rows, EXPERTS), device=hidden_states.device, dtype=torch.float32)
        _router_bf16x3_kernel[(EXPERTS // block_n, SPLITS)](
            hidden_states,
            weight,
            partials,
            rows,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=BLOCK_K,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
        block = 4096 // SPLITS
        _router_bf16x3_reduce_kernel[(triton.cdiv(rows * EXPERTS, block),)](
            partials,
            output,
            scale,
            rows * EXPERTS,
            SPLITS=SPLITS,
            BLOCK=block,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
        return output

    def reference(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float, pdl: bool
    ) -> torch.Tensor:
        """FP64 product of the BF16 rows and the FP32 weight, times ``scale``, rounded to FP32
        once (more accurate than the op; ``pdl`` is ignored)."""
        return ((hidden_states.double() @ weight.double().t()) * scale).float()

    def is_valid(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float, pdl: bool
    ) -> None:
        """Rows outside 3..32 are another band's (the kernel holds at most 32 rows per CTA and
        reads no row past ``rows``); the kernel indexes both operands as dense row-major with
        the checkpoint's widths."""
        rows = hidden_states.shape[0]
        if not MIN_ROWS <= rows <= MAX_ROWS:
            raise ValueError(
                f"router_bf16x3 is the band of {MIN_ROWS}..{MAX_ROWS} rows, got {rows}"
            )
        if hidden_states.dtype != torch.bfloat16 or tuple(hidden_states.shape[1:]) != (HIDDEN,):
            raise ValueError(f"router_bf16x3 takes BF16 [T, {HIDDEN}] rows")
        if weight.dtype != torch.float32 or tuple(weight.shape) != (EXPERTS, HIDDEN):
            raise ValueError(f"router_bf16x3 takes the FP32 [{EXPERTS}, {HIDDEN}] router weight")
        if not (hidden_states.is_contiguous() and weight.is_contiguous()):
            raise ValueError("router_bf16x3 reads both operands as dense row-major")


router_bf16x3 = RouterBf16x3()
