# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MoE finalize of the Kimi K3 decode expert path as a CuTe DSL kernel.

``out[r] = bf16(sum_{k = 0..15, p = e2p[r * 16 + k] >= 0} f32(topk_w[r, k]) * f32(y[p]))`` for every received row r,
zero for rows without a local pair. The sum runs in k order in fp32 with one rounding, as the TRTLLM-Gen
``finalizeKernelVecLoad``: a bf16 x bf16 product is exact in fp32, so the result does not depend on FMA contraction
and matches both that kernel and the fixed-order torch oracle bit for bit.

One CTA per (row, column chunk); each thread owns one 16 B vector of the row. Rows of ``y`` that no (row, k) maps to
(padding, other ranks' rows) are never read.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32

from ....ops.common.sm107_launch import USE_PDL

HIDDEN = 3584
TOP_K = 16

_VEC = 8


def default_chunks(rows: int) -> int:
    """Column chunks per row (CTAs per row); threads per CTA = HIDDEN / 8 / chunks."""
    return 2


class K3MoeFinalizeKernel:
    """``skip_single``: rows with exactly one local pair are left alone (FC2 wrote them, ``fc2.run_v2``)."""

    def __init__(
        self,
        hidden: int,
        chunks: int,
        enable_pdl: bool,
        skip_single: bool = False,
    ):
        vecs = hidden // _VEC
        assert hidden % _VEC == 0 and vecs % chunks == 0, (hidden, chunks)
        self.threads = vecs // chunks
        assert self.threads % 32 == 0 and self.threads <= 1024, self.threads
        self.chunks = chunks
        self.enable_pdl = enable_pdl
        self.skip_single = skip_single

    @cute.jit
    def __call__(
        self,
        mY: cute.Tensor,
        mW: cute.Tensor,
        mE: cute.Tensor,
        mO: cute.Tensor,
        rows: Int32,
        stream,
    ):
        self.kernel(
            cute.zipped_divide(mY, (1, _VEC)),
            cute.zipped_divide(mW, (1, TOP_K)),
            cute.zipped_divide(mE, (1, TOP_K)),
            cute.zipped_divide(mO, (1, _VEC)),
        ).launch(
            grid=[rows, self.chunks, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        gY: cute.Tensor,
        gW: cute.Tensor,
        gE: cute.Tensor,
        gO: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, chunk, _ = cute.arch.block_idx()
        col = chunk * self.threads + tidx
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        e = cute.make_rmem_tensor(gE[(None, (row, 0))].shape, Int32)
        e.store(gE[(None, (row, 0))].load())
        todo = Int32(1)
        if cutlass.const_expr(self.skip_single):
            pairs = Int32(0)
            for k in cutlass.range_constexpr(TOP_K):
                pairs = pairs + cutlass.select_(e[k] >= 0, Int32(1), Int32(0))
            todo = cutlass.select_(pairs == 1, Int32(0), Int32(1))
        if todo == 1:
            w = cute.make_rmem_tensor(gW[(None, (row, 0))].shape, BFloat16)
            w.store(gW[(None, (row, 0))].load())
            acc = cute.make_rmem_tensor(gO[(None, (row, col))].shape, Float32)
            acc.fill(0.0)
            for k in cutlass.range_constexpr(TOP_K):
                p = e[k]
                if p >= 0:
                    acc.store(acc.load() + gY[(None, (p, col))].load().to(Float32) * Float32(w[k]))
            gO[(None, (row, col))].store(acc.load().to(BFloat16))


K3MoeFinalizeKernel.kernel.set_name_prefix(
    K3MoeFinalizeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def _compiled(
    hidden: int,
    chunks: int,
    enable_pdl: bool,
    skip_single: bool = False,
):
    kernel = K3MoeFinalizeKernel(
        hidden,
        chunks,
        enable_pdl,
        skip_single,
    )

    def fake(dtype, cols):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int(), cols), stride_order=(1, 0), assumed_align=16
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel,
        fake(BFloat16, hidden),
        fake(BFloat16, TOP_K),
        fake(Int32, TOP_K),
        fake(BFloat16, hidden),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def run(
    y: torch.Tensor,
    topk_w: torch.Tensor,
    plan,
    out: torch.Tensor,
    chunks: int = 0,
    *,
    skip_single: bool = False,
) -> None:
    """The expert-path finalize: y bf16 [P, 3584] (permuted rows), topk_w bf16 [R, 16], out bf16 [R, 3584].
    ``skip_single``: see ``K3MoeFinalizeKernel``."""
    rows = out.shape[0]
    if rows == 0:
        return
    e2p = plan.expanded_idx_to_permuted_idx[: rows * TOP_K].view(rows, TOP_K)
    for t in (y, topk_w, e2p, out):
        if not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("finalize: operands must be contiguous and 16-byte aligned")
    if y.shape[1] != HIDDEN or out.shape[1] != HIDDEN or topk_w.shape != (rows, TOP_K):
        raise ValueError(f"finalize: bad shapes y {tuple(y.shape)} topk_w {tuple(topk_w.shape)}")
    chunks = chunks or default_chunks(rows)
    fn = _compiled(HIDDEN, chunks, USE_PDL, skip_single)
    fn(y, topk_w, e2p, out, rows)
