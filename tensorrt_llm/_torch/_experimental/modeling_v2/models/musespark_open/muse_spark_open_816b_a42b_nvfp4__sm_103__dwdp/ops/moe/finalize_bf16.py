# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's post-expert finalize stored once as BF16, into a caller-chosen buffer.

Per dispatched row: each of its top-8 slots whose expert ran on this rank (``index`` in
``[0, gemm2 rows)``) contributes ``w * rmsnorm((1 + gain) * gemm2_row)``, the others nothing;
the FP32 sum is rounded once to the output dtype (RNE) and stored. The built-in model computes
the same FP32 sum (``post_expert_norm_combine``: a tile kernel, or above 160 rows with
``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` a sparse-slot kernel) and the MoE scheduler then casts
it to BF16 in a second kernel and copies it into the one-sided combine's workspace. Here the
store is the cast, and ``out`` may be that workspace region, so the copy disappears too.

Three kernels, one per band of the built-in's (the caller names the kernel, from the call's
dispatched rows -- an agreed fact -- and the built-in module's switches):

* ``tile``: the built-in tile kernel (the whole ``[8, H]`` slot tile per program, both reductions
  over the tile), ``num_warps`` as the built-in chooses;
* ``sparse``: the built-in sparse-slot kernel (slots one after another, local rows only);
* ``hoisted``: the sparse-slot kernel with its loads hoisted -- the gain before
  ``griddepcontrol.wait``, all 8 indices and weights at once, then all local rows -- and the
  slots accumulated in the same order with the same FP32 operations on the same layout, so every
  stored value is the sparse kernel's. Served at 160..512 dispatched rows (220 registers, 2 CTAs
  per SM: faster than the sparse kernel up to 512 rows, slower from 768).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

TOP_K = 8
HIDDEN = 4096
#: The built-in tile kernel's width (its ``_FINALIZE_NUM_WARPS``) and the sparse kernels' (its
#: ``_SPARSE_FINALIZE_NUM_WARPS``).
TILE_WARPS = 8
SPARSE_WARPS = 4
#: The built-in's sparse band starts here (its ``_SPARSE_FINALIZE_MIN_TOKENS``).
SPARSE_MIN_ROWS = 160
#: The hoisted kernel's band ends here.
HOISTED_MAX_ROWS = 512
KERNELS = ("tile", "sparse", "hoisted")


@triton.jit
def _finalize_bf16_tile_kernel(
    out_ptr,
    gemm2_ptr,
    index_ptr,
    weights_ptr,
    norm_weight_ptr,
    gemm2_row_stride,
    gemm2_num_rows,
    eps,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    koff = tl.arange(0, BLOCK_K)
    in_slot = koff < TOP_K
    hoff = tl.arange(0, BLOCK_H)
    in_row = hoff < HIDDEN
    gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
    index = tl.load(index_ptr + token * TOP_K + koff, mask=in_slot, other=-1)
    local = in_slot & (index >= 0) & (index < gemm2_num_rows)
    safe = tl.where(local, index, 0).to(tl.int64)
    rows = tl.load(
        gemm2_ptr + safe[:, None] * gemm2_row_stride + hoff[None, :],
        mask=local[:, None] & in_row[None, :],
        other=0.0,
    ).to(tl.float32)
    scaled = rows * gain[None, :]
    variance = tl.sum(scaled * scaled, axis=1) / HIDDEN
    normed = scaled * tl.rsqrt(variance + eps)[:, None]
    weights = tl.load(weights_ptr + token * TOP_K + koff, mask=in_slot, other=0.0).to(tl.float32)
    acc = tl.sum(tl.where(local[:, None], normed * weights[:, None], 0.0), axis=0)
    tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)


@triton.jit
def _finalize_bf16_sparse_kernel(
    out_ptr,
    gemm2_ptr,
    index_ptr,
    weights_ptr,
    norm_weight_ptr,
    gemm2_row_stride,
    gemm2_num_rows,
    eps,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    hoff = tl.arange(0, BLOCK_H)
    in_row = hoff < HIDDEN
    gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        index = tl.load(index_ptr + token * TOP_K + slot)
        if (index >= 0) & (index < gemm2_num_rows):
            row = tl.load(
                gemm2_ptr + index.to(tl.int64) * gemm2_row_stride + hoff,
                mask=in_row,
                other=0.0,
            ).to(tl.float32)
            scaled = row * gain
            variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
            normed = scaled * tl.rsqrt(variance + eps)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            acc += normed * weight
    tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)


@triton.jit
def _finalize_load(gemm2_ptr, index, hoff, in_row, gemm2_row_stride, gemm2_num_rows):
    # The slot's gemm2 row, or nothing (masked, no memory access) for a non-local/padding slot.
    local = (index >= 0) & (index < gemm2_num_rows)
    safe = tl.where(local, index, 0)
    return tl.load(
        gemm2_ptr + safe.to(tl.int64) * gemm2_row_stride + hoff,
        mask=in_row & local,
        other=0.0,
    )


@triton.jit
def _finalize_slot(acc, index, row, weight, gain, gemm2_num_rows, eps, HIDDEN: tl.constexpr):
    # One slot of the sparse kernel, operation for operation, on the row loaded above (same
    # values: the load is unmasked wherever the sparse kernel loads).
    if (index >= 0) & (index < gemm2_num_rows):
        scaled = row.to(tl.float32) * gain
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = scaled * tl.rsqrt(variance + eps)
        acc += normed * weight.to(tl.float32)
    return acc


@triton.jit
def _finalize_bf16_hoisted_kernel(
    out_ptr,
    gemm2_ptr,
    index_ptr,
    weights_ptr,
    norm_weight_ptr,
    gemm2_row_stride,
    gemm2_num_rows,
    eps,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tl.static_assert(TOP_K == 8)
    token = tl.program_id(0)
    hoff = tl.arange(0, BLOCK_H)
    in_row = hoff < HIDDEN
    gain = tl.load(norm_weight_ptr + hoff, mask=in_row, other=0.0).to(tl.float32) + 1.0
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    base = token * TOP_K
    i0 = tl.load(index_ptr + base + 0)
    i1 = tl.load(index_ptr + base + 1)
    i2 = tl.load(index_ptr + base + 2)
    i3 = tl.load(index_ptr + base + 3)
    i4 = tl.load(index_ptr + base + 4)
    i5 = tl.load(index_ptr + base + 5)
    i6 = tl.load(index_ptr + base + 6)
    i7 = tl.load(index_ptr + base + 7)
    w0 = tl.load(weights_ptr + base + 0)
    w1 = tl.load(weights_ptr + base + 1)
    w2 = tl.load(weights_ptr + base + 2)
    w3 = tl.load(weights_ptr + base + 3)
    w4 = tl.load(weights_ptr + base + 4)
    w5 = tl.load(weights_ptr + base + 5)
    w6 = tl.load(weights_ptr + base + 6)
    w7 = tl.load(weights_ptr + base + 7)
    rs, nr = gemm2_row_stride, gemm2_num_rows
    r0 = _finalize_load(gemm2_ptr, i0, hoff, in_row, rs, nr)
    r1 = _finalize_load(gemm2_ptr, i1, hoff, in_row, rs, nr)
    r2 = _finalize_load(gemm2_ptr, i2, hoff, in_row, rs, nr)
    r3 = _finalize_load(gemm2_ptr, i3, hoff, in_row, rs, nr)
    r4 = _finalize_load(gemm2_ptr, i4, hoff, in_row, rs, nr)
    r5 = _finalize_load(gemm2_ptr, i5, hoff, in_row, rs, nr)
    r6 = _finalize_load(gemm2_ptr, i6, hoff, in_row, rs, nr)
    r7 = _finalize_load(gemm2_ptr, i7, hoff, in_row, rs, nr)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = _finalize_slot(acc, i0, r0, w0, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i1, r1, w1, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i2, r2, w2, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i3, r3, w3, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i4, r4, w4, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i5, r5, w5, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i6, r6, w6, gain, nr, eps, HIDDEN)
    acc = _finalize_slot(acc, i7, r7, w7, gain, nr, eps, HIDDEN)
    tl.store(out_ptr + token * HIDDEN + hoff, acc.to(out_ptr.dtype.element_ty), mask=in_row)


def kernel_for(rows: int, large_sparse: bool, large_4warps: bool):
    """``(kernel, num_warps)`` for ``rows`` dispatched rows: the built-in model's choice (its
    ``finalize``), the sparse band hoisted at 160..512 rows."""
    if large_sparse and rows >= SPARSE_MIN_ROWS:
        return ("hoisted" if rows <= HOISTED_MAX_ROWS else "sparse"), SPARSE_WARPS
    return "tile", (4 if large_4warps and rows >= 8192 else TILE_WARPS)


class FinalizeBf16(OpWrapper):
    """``out[t] = round(sum_k [local k] w[t,k] * rmsnorm((1 + gain) * gemm2[index[t,k]]))`` for
    every dispatched row ``t`` of ``index [rows, 8]`` (int32, -1 or out of range: not local) and
    ``weights [rows, 8]``; ``gemm2 [>= 0, >= 4096]`` with unit last stride, ``gain`` the BF16
    ``[4096]`` norm weight (an offset from 1). ``out`` is a 16-bit ``[rows, 4096]`` buffer (the
    combine workspace) or None (a fresh BF16 tensor); it is returned.

    Fusion boundary: the expert runner producing ``gemm2`` and ``index`` is before; the MoE
    combine reading ``out`` is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one row per rank (8 dispatched rows), tile kernel", spec=dict(rows=8)),
        Cell(why="the last row count of the tile kernel's band (159)", spec=dict(rows=159)),
        Cell(why="the hoisted band's first row count (160)", spec=dict(rows=160)),
        Cell(
            why="a decode step of 32 requests (256 dispatched rows), hoisted", spec=dict(rows=256)
        ),
        Cell(why="the hoisted band's last row count (512)", spec=dict(rows=512)),
        Cell(why="the sparse kernel's first row count (513)", spec=dict(rows=513)),
        Cell(
            why="the eager 8,000-token context step's 64,000 rows rounded up (65,536), sparse",
            spec=dict(rows=65536),
        ),
        Cell(
            why="sanitized pad rows (every slot -1) among real rows, written as zeros",
            spec=dict(rows=256, pad_rows=True),
        ),
        Cell(
            why="the tile kernel above 160 rows (LARGE_FINALIZE_SPARSE off)",
            spec=dict(rows=256, sparse=False),
        ),
    )

    note = """
    Bitwise the built-in path at every row count: the built-in finalize
    (``post_expert_norm_combine`` with the built-in's kernel choice) followed by the scheduler's
    cast to BF16; the test compares them bit for bit, and the hoisted kernel bit for bit with the
    sparse one. The tile and the sparse kernels sum the slots in different orders, so a row
    computed in the tile band and in the sparse band can differ at FP32 rounding before the BF16
    store (the built-in's own band variance).

    PDL (hoisted only): the gain, a constant parameter, is loaded before ``griddepcontrol.wait``;
    no early trigger.
    """

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        kernel: str,
        num_warps: int,
        pdl: bool,
    ) -> torch.Tensor:
        rows = routing_weights.shape[0]
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=gemm2_output.device)
        if rows == 0:
            return out
        args = (
            out,
            gemm2_output,
            expanded_idx_to_permuted_idx.reshape(-1),
            routing_weights.reshape(-1),
            norm_weight,
            gemm2_output.stride(0),
            gemm2_output.shape[0],
            eps,
        )
        block_h = triton.next_power_of_2(HIDDEN)
        if kernel == "hoisted":
            _finalize_bf16_hoisted_kernel[(rows,)](
                *args,
                TOP_K=TOP_K,
                HIDDEN=HIDDEN,
                BLOCK_H=block_h,
                USE_PDL=pdl,
                num_warps=num_warps,
                launch_pdl=pdl,
            )
        elif kernel == "sparse":
            _finalize_bf16_sparse_kernel[(rows,)](
                *args, TOP_K=TOP_K, HIDDEN=HIDDEN, BLOCK_H=block_h, num_warps=num_warps
            )
        else:
            _finalize_bf16_tile_kernel[(rows,)](
                *args,
                TOP_K=TOP_K,
                HIDDEN=HIDDEN,
                BLOCK_K=triton.next_power_of_2(TOP_K),
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return out

    def reference(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        kernel: str,
        num_warps: int,
        pdl: bool,
    ) -> torch.Tensor:
        """FP64: each local slot's row scaled by ``1 + gain``, RMS-normalized, weighted, summed;
        rounded once to BF16 (``out``, ``kernel``, ``num_warps`` and ``pdl`` are ignored)."""
        rows = routing_weights.shape[0]
        index = expanded_idx_to_permuted_idx.reshape(rows, TOP_K).long()
        local = (index >= 0) & (index < gemm2_output.shape[0])
        g = gemm2_output[index.clamp(min=0)][..., :HIDDEN].double() * (norm_weight.double() + 1.0)
        normed = g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)
        w = routing_weights.reshape(rows, TOP_K).double() * local
        return (normed * w[..., None]).sum(dim=1).to(torch.bfloat16)

    def is_valid(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        kernel: str,
        num_warps: int,
        pdl: bool,
    ) -> None:
        """The kernels read one row stride and dense ``[rows, 8]`` index / weight buffers and write
        a dense 16-bit ``[rows, 4096]`` output; the hoisted kernel unrolls exactly 8 slots."""
        rows = routing_weights.shape[0]
        if kernel not in KERNELS:
            raise ValueError(f"finalize_bf16 kernel {kernel!r} is not one of {KERNELS}")
        if gemm2_output.stride(-1) != 1 or gemm2_output.shape[-1] < HIDDEN:
            raise ValueError("finalize_bf16 reads gemm2 rows of >= 4096 elements with unit stride")
        if (
            tuple(routing_weights.shape) != (rows, TOP_K)
            or expanded_idx_to_permuted_idx.numel() != rows * TOP_K
        ):
            raise ValueError(f"finalize_bf16 takes [rows, {TOP_K}] weights and indices")
        if not (routing_weights.is_contiguous() and expanded_idx_to_permuted_idx.is_contiguous()):
            raise ValueError("finalize_bf16 reads dense indices and weights")
        if out is not None and (
            out.dtype not in (torch.bfloat16, torch.float16)
            or tuple(out.shape) != (rows, HIDDEN)
            or out.stride() != (HIDDEN, 1)
        ):
            raise ValueError(f"finalize_bf16 writes a dense 16-bit [{rows}, {HIDDEN}] output")


finalize_bf16 = FinalizeBf16()
