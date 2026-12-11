# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma fused residual add + RMS normalization (weight applied as ``1 + w``), in place: the
BF16 add+norm at every layer boundary, the post-attention norm where it does not quantize,
and the final norm.

One computation over three kernels that write bitwise the same bytes, picked by the row
count and by whether the consumer waits on ``griddepcontrol.wait`` before it reads:

* the stock kernel, flashinfer's CuTe-DSL ``FusedAddRMSNormKernel`` behind
  ``trtllm::flashinfer_gemma_fused_add_rmsnorm`` (64 threads a row, 2 rows a CTA);
* ``_gemma_add_rmsnorm_1row``: that kernel subclassed with one row a CTA of 320 threads,
  replaying the stock 64-thread row sum from shared memory (16..128 rows, where the stock
  grid leaves the GPU mostly idle);
* ``_gemma_add_rmsnorm_early_trigger``: the stock kernel with
  ``griddepcontrol.launch_dependents`` moved from after the stores to right after the
  loads, so the next layer's first GEMM launches and prefetches its weights while the
  norm computes (up to 32 rows, and only for a consumer that waits before reading).
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.kernels._gemma_add_rmsnorm_1row import (  # noqa: E501
    gemma_fused_add_rmsnorm_1row,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.kernels._gemma_add_rmsnorm_early_trigger import (  # noqa: E501
    gemma_fused_add_rmsnorm_early_trigger,
)

#: Up to this many rows a norm whose consumer waits before reading triggers it early.
EARLY_TRIGGER_MAX_ROWS = 32
#: The one-row-per-CTA geometry at these rows (inclusive); the stock geometry elsewhere.
ONE_ROW_MIN_ROWS, ONE_ROW_MAX_ROWS = 16, 128

#: The checkpoint's residual stream: hidden 5120, bf16, `rms_norm_eps` 1e-6.
_CKPT = dict(hidden=5120, dtype=torch.bfloat16, eps=1e-6)


def _cell(why: str, rows: int, consumer_waits: bool) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, consumer_waits=consumer_waits, **_CKPT))


class GemmaAddRmsnorm(OpWrapper):
    """`residual = x + residual; x = residual / sqrt(mean(residual^2) + eps) * (1 + w)`, in
    place; returns `(x, residual)` -- the same two tensors, written and handed back so the
    call site shows what it touched.

    The residual is the fp32 sum of the two bf16 inputs rounded once; the normalization
    reads that fp32 sum, not the rounded value, and `(1 + w)` is formed in fp32. Only the
    two stores round. The three kernels write bitwise the same `x` and residual: the
    1-row kernel accumulates the row's sum of squares in the stock order (64 partials,
    each sequential over its 80 columns, then the butterfly warp reduce and warp 0 + warp
    1), and the early-trigger kernel is the stock instruction sequence with the PDL
    trigger moved.

    `consumer_waits`: the kernel that reads `x` and `residual` next is launched with PDL
    and reaches `griddepcontrol.wait` before it reads them (the next layer's input
    projections). Only then may the norm release its dependents before its stores.

    `pdl`: launch with PDL (the engine's `TRTLLM_ENABLE_PDL`, read once at load). The
    stock kernel's shared op reads that switch itself.

    Fusion boundary: add, normalization and the biased weight. No quantization (the
    NVFP4-epilogue form is `gemma_add_rmsnorm_nvfp4`).
    """

    ARCHS = frozenset({Arch.SM_120})

    # The target's three BF16 add+norm sites: the next layer's input norm (consumer_waits),
    # the post-attention norm outside its NVFP4-epilogue rows and the final norm (neither).
    CELLS: tuple[Cell, ...] = (
        _cell("decode 1 row, consumer waits (c1 layer boundary): early trigger", 1, True),
        _cell("decode 8 rows, consumer waits: early trigger, 4 CTAs of 2 rows", 8, True),
        _cell("decode 32 rows, consumer waits: the early-trigger band's last row", 32, True),
        _cell("decode 1 row: post-attention and final norm at c1, stock geometry", 1, False),
        _cell("decode 15 rows: the stock decode band's top, an odd row count", 15, False),
        _cell("16 rows: the lowest row count on the 1-row kernel", 16, False),
        _cell("decode 32 rows (c32): the post-attention norm on the 1-row kernel", 32, False),
        _cell("33 rows, consumer waits: the input norm just above the early trigger", 33, True),
        _cell("113 rows: the post-attention norm between its two NVFP4 bands", 113, False),
        _cell("decode 128 rows (c128): the top of the 1-row band", 128, True),
        _cell("129 rows: the input and final norm just above the 1-row band", 129, True),
        _cell("prefill 8192 rows (max_num_tokens): the layer boundary of a chunk", 8192, True),
    )

    note = """
    Metadata consumed: none.

    Kernels: the stock kernel runs at hidden 5120 bf16 on sm_120 with 64 threads a row, 2
    rows a CTA, 16-byte vectors, cluster 1. The 1-row kernel: grid `M` CTAs of 320
    threads, the fp32 row staged in shared memory (~41 KB a CTA); it needs a hidden size
    whose 8-wide vector count divides by 320 and by 64 (5120: 640 vectors). The
    early-trigger kernel has the stock geometry and its own compile cache. Both target
    kernels compile once per (dtype, hidden, PDL, SM) on first use.

    The early trigger is safe only for dependents that wait before reading: a kernel
    launched with the PDL attribute must reach `griddepcontrol.wait` before it reads `x`
    or `residual`. With `consumer_waits=False` the early-trigger kernel never runs.

    Preconditions, enforced loudly: contiguous 2-D `x` and `residual` of one shape,
    contiguous `weight` `[hidden]`, at most 2^31 - 1 elements (the compact layout).

    Numerics: residual bitwise (one rounding of an exact fp32 sum); `x` inside torch's
    default bf16 band of the fp32 reference (rsqrt.approx, warp-tree row sum); all three
    kernels bitwise one another.

    Certified: hidden 5120 bf16 at the cells' rows. Not certified: fp16 / fp32, other
    widths, strided rows, the CUDA-JIT norm (`FLASHINFER_USE_CUDA_NORM=1`).
    """

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        consumer_waits: bool,
        pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes `x` (the normalized output) and `residual` (the sum) in place and
        returns both, in that order."""
        rows = x.shape[0]
        if consumer_waits and rows <= EARLY_TRIGGER_MAX_ROWS:
            gemma_fused_add_rmsnorm_early_trigger(x, residual, weight, eps, pdl)
        elif ONE_ROW_MIN_ROWS <= rows <= ONE_ROW_MAX_ROWS:
            gemma_fused_add_rmsnorm_1row(x, residual, weight, eps, pdl)
        else:
            torch.ops.trtllm.flashinfer_gemma_fused_add_rmsnorm(x, residual, weight, eps)
        return x, residual

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        consumer_waits: bool,
        pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x_out, residual_out)`: fp32 throughout, `(1 + w)` in fp32, each rounded once.
        `consumer_waits` and `pdl` change scheduling only and are ignored.

        Returns rather than mutates, so a cell can drive both sides from the same inputs.
        """
        h = x.float() + residual.float()
        normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * (1.0 + weight.float())).to(x.dtype), h.to(residual.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        consumer_waits: bool,
        pdl: bool = True,
    ) -> None:
        # The op writes both tensors: one buffer passed twice ends up holding the
        # normalized output, and the returned residual is not the sum.
        assert x.data_ptr() != residual.data_ptr(), (
            "x and residual must be distinct buffers; the op writes both"
        )


gemma_add_rmsnorm = GemmaAddRmsnorm()
