# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra ADP4 BF16 expert join and residual RMSNorm on SM100."""

import functools
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm.logger import logger

HIDDEN = 8192


class _MoeAddRmsnormKernel:
    def __init__(self):
        from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel

        # Match the installed FlashInfer fused-add reduction order, including the
        # distribution of vector elements and rows across warps.
        ref = FusedAddRMSNormKernel(cutlass.BFloat16, HIDDEN)
        if ref.cluster_n != 1 or ref.cols_per_tile != HIDDEN:
            raise ValueError("Ultra expert join requires one complete row per CTA reduction")
        self.threads_per_row = ref.threads_per_row
        self.rows_per_block = ref.rows_per_block
        self.warps_per_row = ref.warps_per_row
        self.num_threads = ref.num_threads
        self.vec_size = ref.vec_size
        self.num_vec_blocks = ref.num_vec_blocks
        self.copy_bits = ref.copy_bits

    @cute.jit
    def __call__(self, routed, shared, residual, weight, out, rows: Int64, eps: Float32, stream):
        shape, stride = RMSNormKernel._make_tv_layout(
            self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks
        )
        tv = cute.make_layout(shape, stride=stride)
        self.kernel(routed, shared, residual, weight, out, rows, eps, tv).launch(
            grid=[cute.ceil_div(rows, self.rows_per_block), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self.rows_per_block * self.warps_per_row * 4,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, routed, shared, residual, weight, out, rows: Int64, eps: Float32, tv):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tile = (self.rows_per_block, HIDDEN)
        copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=self.copy_bits
        )
        thread = cute.make_tiled_copy(copy, tv, tile).get_slice(tid)
        main_tile = thread.partition_S(cute.local_tile(routed, tile, (bid, 0)))
        shared_tile = thread.partition_S(cute.local_tile(shared, tile, (bid, 0)))
        residual_tile = cute.local_tile(residual, tile, (bid, 0))
        old_tile = thread.partition_S(residual_tile)
        result_tile = thread.partition_D(cute.local_tile(out, tile, (bid, 0)))
        residual_dst = thread.partition_D(residual_tile)
        w_layout = cute.prepend(
            weight.layout, cute.make_layout((self.rows_per_block,), stride=(0,))
        )
        w_2d = cute.make_tensor(weight.iterator, w_layout)
        w_tile = thread.partition_S(cute.local_tile(w_2d, tile, (0, 0)))
        main_frag = cute.make_fragment_like(main_tile)
        shared_frag = cute.make_fragment_like(shared_tile)
        old_frag = cute.make_fragment_like(old_tile)
        w_frag = cute.make_fragment_like(w_tile)
        output_frag = cute.make_fragment_like(result_tile)
        coordinate = thread.partition_S(
            cute.local_tile(cute.make_identity_tensor(routed.shape), tile, (bid, 0))
        )
        in_bounds = coordinate[(0, 0), 0, 0][0] < rows
        main_frag.store(cute.zeros_like(main_frag, dtype=cutlass.BFloat16))
        shared_frag.store(cute.zeros_like(shared_frag, dtype=cutlass.BFloat16))
        old_frag.store(cute.zeros_like(old_frag, dtype=cutlass.BFloat16))
        if in_bounds:
            cute.copy(copy, main_tile, main_frag)
            cute.copy(copy, shared_tile, shared_frag)
            cute.copy(copy, old_tile, old_frag)
        cute.copy(copy, w_tile, w_frag)

        # torch.add materializes the expert sum in BF16 before the existing
        # fused-add RMSNorm reads it. The *next* sum stays FP32 for reduction.
        joined = (main_frag.load().to(Float32) + shared_frag.load().to(Float32)).to(
            cutlass.BFloat16
        )
        total = joined.to(Float32) + old_frag.load().to(Float32)
        output_frag.store(total.to(cutlass.BFloat16))
        if in_bounds:
            cute.copy(copy, output_frag, residual_dst)
        smem = cutlass.utils.SmemAllocator()
        reduction = smem.allocate_tensor(
            Float32, cute.make_layout((self.rows_per_block, self.warps_per_row)), byte_alignment=4
        )
        sum_sq = row_reduce_sum_multirow(total * total, self.threads_per_row, reduction, None, 1)
        inv = cute.math.rsqrt(sum_sq / Float32(HIDDEN) + eps, fastmath=True)
        cute.arch.barrier()
        scaled = total * inv * (w_frag.load().to(Float32) + Float32(0))
        output_frag.store(scaled.to(cutlass.BFloat16))
        if in_bounds:
            cute.copy(copy, output_frag, result_tile)


@functools.cache
def _compiled_kernel():
    rows = cute.sym_int(64)
    matrix = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (rows, HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    weight = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (HIDDEN,), assumed_align=16)
    kernel = _MoeAddRmsnormKernel()
    kernel.kernel.set_name_prefix(
        _MoeAddRmsnormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    return cute.compile(
        kernel,
        matrix,
        matrix,
        matrix,
        weight,
        matrix,
        Int64(1),
        Float32(1e-5),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def can_fuse_moe_add_rmsnorm(routed, shared, residual, norm_weight, eps):
    """Metadata-only eligibility check. The residual must have exclusive storage over its range."""
    if (
        routed.ndim != 2
        or routed.shape[1] != HIDDEN
        or not 0 < routed.shape[0] < 2**31
        or shared.shape != routed.shape
        or residual.shape != routed.shape
        or norm_weight.shape != (HIDDEN,)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        return False
    for tensor in (routed, shared, residual, norm_weight):
        if (
            tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or tensor.device != routed.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            return False
    start = residual.data_ptr()
    end = start + residual.numel() * residual.element_size()
    return all(
        t.data_ptr() >= end or t.data_ptr() + t.numel() * t.element_size() <= start
        for t in (routed, shared, norm_weight)
    )


class MoeAddRmsnorm(OpWrapper):
    """Returns fresh normalized rows and updates the existing BF16 residual in place.

    Routed/shared inputs and norm weights retain their values. Each participating
    matrix has contiguous BF16 rows of width 8192 on one SM100 device.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="single-row decode", spec=dict(rows=1)),
        Cell(why="uneven verify batch", spec=dict(rows=59)),
        Cell(why="full prefill graph bucket", spec=dict(rows=4096)),
    )
    note = "Same local reduction geometry as FlashInfer fused-add RMSNorm at width 8192."

    def __call__(self, routed, shared, residual, norm_weight, eps):
        out = torch.empty_like(routed)
        _compiled_kernel()(routed, shared, residual, norm_weight, out, routed.shape[0], eps)
        return out, residual

    def reference(self, routed, shared, residual, norm_weight, eps):
        joined = (routed.float() + shared.float()).to(torch.bfloat16)
        total = joined.float() + residual.float()
        normed = total * torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
        return (normed * norm_weight.float()).to(torch.bfloat16), total.to(torch.bfloat16)

    def is_valid(self, routed, shared, residual, norm_weight, eps):
        assert can_fuse_moe_add_rmsnorm(routed, shared, residual, norm_weight, eps), (
            "Mismatched device, shape, dtype, alignment, residual overlap or epsilon"
        )


moe_add_rmsnorm = MoeAddRmsnorm()


def separate_moe_output_norm(routed, shared, residual, weight, eps, phase):
    """Preserve BF16 intermediate rounding on the general path."""
    return flashinfer_fused_add_rmsnorm(routed + shared, residual, weight, eps)


def fused_moe_output_norm(routed, shared, residual, weight, eps, phase):
    """Dispatch only eligible layouts to the fixed-width SM100 op."""
    if not can_fuse_moe_add_rmsnorm(routed, shared, residual, weight, eps):
        return separate_moe_output_norm(routed, shared, residual, weight, eps, phase)
    result = moe_add_rmsnorm(routed, shared, residual, weight, eps)
    logger.info_once(
        f"Ultra Modeling V2 MoE output fusion executed ({phase})",
        key=f"ultra_moe_output_fusion_{phase}",
    )
    return result
