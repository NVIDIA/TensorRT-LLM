# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two FlashInfer-layout BF16 RMSNorms stored into one concatenated operand.

Adapted from GLM's draft-glue CuTe kernel: each thread group processes one
(row, half), using FlashInfer's RMSNorm geometry, reduction and arithmetic.
Both sources are already materialized; there is no embedding lookup, token-ID
handling, TP column window or per-request state in this kernel.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import make_tv_layout, predicate_k, row_reduce_sum_multirow

HIDDEN = 8192
MAX_ROWS = 8192
EPS = 1e-5


class _DualRmsnormConcatKernel:
    def __init__(self) -> None:
        reference = RMSNormKernel(cutlass.BFloat16, HIDDEN, weight_bias=0.0)
        if reference.cluster_n != 1:
            raise ValueError("dual RMSNorm requires a single-CTA FlashInfer row")
        self.weight_bias = reference.weight_bias
        self.copy_bits = reference.copy_bits
        self.vec_size = reference.vec_size
        self.threads_per_row = reference.threads_per_row
        self.num_threads = reference.num_threads
        self.rows_per_block = reference.rows_per_block
        self.warps_per_row = reference.warps_per_row
        self.num_vec_blocks = reference.num_vec_blocks
        self.cols_per_tile = reference.cols_per_tile
        self.use_async_copy = reference.use_async_copy

    def _smem_size_in_bytes(self) -> int:
        tile_bytes = 0
        if self.use_async_copy:
            tile_bytes = self.rows_per_block * self.cols_per_tile * (cutlass.BFloat16.width // 8)
        return tile_bytes + self.rows_per_block * self.warps_per_row * 4

    @cute.jit
    def __call__(
        self,
        embedding: cute.Tensor,
        hidden: cute.Tensor,
        embedding_weight: cute.Tensor,
        hidden_weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int64,
        eps: Float32,
        stream,
    ):
        shape, stride = make_tv_layout(self.threads_per_row, self.vec_size, self.num_vec_blocks)
        tv_layout = cute.make_layout(shape, stride=stride)
        self.kernel(
            embedding, hidden, embedding_weight, hidden_weight, output, rows, eps, tv_layout
        ).launch(
            grid=[cute.ceil_div(rows * 2, self.rows_per_block), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        embedding: cute.Tensor,
        hidden: cute.Tensor,
        embedding_weight: cute.Tensor,
        hidden_weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int64,
        eps: Float32,
        tv_layout: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        threads_per_row = self.threads_per_row
        lane_in_row = tidx % threads_per_row
        row_in_block = tidx // threads_per_row
        slot = bidx * self.rows_per_block + row_in_block
        row = slot // 2
        is_embedding = slot % 2 == 0
        row_in_bounds = row < rows
        tiler = (1, self.cols_per_tile)

        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            shared = smem.allocate_tensor(
                hidden.element_type,
                cute.make_ordered_layout((self.rows_per_block, self.cols_per_tile), order=(1, 0)),
                byte_alignment=16,
            )
        reduction_buffer = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.rows_per_block, self.warps_per_row)),
            byte_alignment=4,
        )

        source0 = cute.local_tile(embedding, tiler, (row, 0))
        source1 = cute.local_tile(hidden, tiler, (row, 0))
        output_layout = cute.make_layout((rows, HIDDEN), stride=(2 * HIDDEN, 1))
        out0 = cute.make_tensor(output.iterator, output_layout)
        out1 = cute.make_tensor(output.iterator + HIDDEN, output_layout)
        out_row0 = cute.local_tile(out0, tiler, (row, 0))
        out_row1 = cute.local_tile(out1, tiler, (row, 0))
        weight0 = cute.prepend_ones(embedding_weight, up_to_rank=2)
        weight1 = cute.prepend_ones(hidden_weight, up_to_rank=2)

        copy_sync = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), hidden.element_type, num_bits_per_copy=self.copy_bits
        )
        if cutlass.const_expr(self.use_async_copy):
            copy_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                hidden.element_type,
                num_bits_per_copy=self.copy_bits,
            )
            tiled_load = cute.make_tiled_copy(copy_async, tv_layout, tiler)
        else:
            tiled_load = cute.make_tiled_copy(copy_sync, tv_layout, tiler)
        tiled_weight = cute.make_tiled_copy(copy_sync, tv_layout, tiler)
        tiled_store = cute.make_tiled_copy(copy_sync, tv_layout, tiler)
        load_thread = tiled_load.get_slice(lane_in_row)
        weight_thread = tiled_weight.get_slice(lane_in_row)
        store_thread = tiled_store.get_slice(lane_in_row)

        source_tile0 = load_thread.partition_S(source0)
        source_tile1 = load_thread.partition_S(source1)
        values_fragment = cute.make_fragment_like(source_tile1)
        if cutlass.const_expr(self.use_async_copy):
            shared_row = cute.local_tile(shared, tiler, (row_in_block, 0))
            shared_tile = load_thread.partition_D(shared_row)
        weight_tile0 = weight_thread.partition_S(weight0)
        weight_tile1 = weight_thread.partition_S(weight1)
        weight_fragment = cute.make_fragment_like(weight_tile0)
        values_weight = load_thread.retile(weight_fragment)
        output_tile0 = store_thread.partition_D(out_row0)
        output_tile1 = store_thread.partition_D(out_row1)
        output_fragment = cute.make_fragment_like(output_tile0)
        identity = cute.make_identity_tensor(tiler)
        source_mask = predicate_k(load_thread.partition_S(identity), limit=HIDDEN)
        weight_mask = predicate_k(weight_thread.partition_S(identity), limit=HIDDEN)

        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                if is_embedding:
                    cute.copy(copy_async, source_tile0, shared_tile, pred=source_mask)
                else:
                    cute.copy(copy_async, source_tile1, shared_tile, pred=source_mask)
            cute.arch.cp_async_commit_group()
            if is_embedding:
                cute.copy(copy_sync, weight_tile0, weight_fragment, pred=weight_mask)
            else:
                cute.copy(copy_sync, weight_tile1, weight_fragment, pred=weight_mask)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(shared_tile, values_fragment)
        else:
            values_fragment.store(cute.zeros_like(values_fragment, dtype=hidden.element_type))
            if is_embedding:
                if row_in_bounds:
                    cute.copy(copy_sync, source_tile0, values_fragment, pred=source_mask)
                cute.copy(copy_sync, weight_tile0, weight_fragment, pred=weight_mask)
            else:
                if row_in_bounds:
                    cute.copy(copy_sync, source_tile1, values_fragment, pred=source_mask)
                cute.copy(copy_sync, weight_tile1, weight_fragment, pred=weight_mask)

        values = values_fragment.load().to(Float32)
        squared = values * values
        sum_sq = row_reduce_sum_multirow(squared, threads_per_row, reduction_buffer, None, 1)
        mean_sq = sum_sq / Float32(HIDDEN)
        rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            cute.autovec_copy(shared_tile, values_fragment)
            values = values_fragment.load().to(Float32)
        weight = values_weight.load().to(Float32)
        normalized = values * rstd * (weight + Float32(self.weight_bias))
        output_fragment.store(normalized.to(output.element_type))
        if row_in_bounds:
            if is_embedding:
                cute.copy(copy_sync, output_fragment, output_tile0, pred=source_mask)
            else:
                cute.copy(copy_sync, output_fragment, output_tile1, pred=source_mask)


@functools.cache
def _compiled_kernel():
    kernel = _DualRmsnormConcatKernel()
    rows = cute.sym_int(64)

    def matrix(width: int):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (rows, width), stride_order=(1, 0), assumed_align=16
        )

    def weight():
        return cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (HIDDEN,), assumed_align=16)

    return cute.compile(
        kernel,
        matrix(HIDDEN),
        matrix(HIDDEN),
        weight(),
        weight(),
        matrix(2 * HIDDEN),
        Int64(1),
        Float32(EPS),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def can_fuse_dual_rmsnorm_concat(
    embedding: torch.Tensor,
    hidden_states: torch.Tensor,
    embedding_weight: torch.Tensor,
    hidden_weight: torch.Tensor,
    eps: float,
) -> bool:
    """Metadata-only dispatch predicate; unsupported calls use the target's existing path."""
    if (
        embedding.ndim != 2
        or embedding.shape[1] != HIDDEN
        or not 1 <= embedding.shape[0] <= MAX_ROWS
        or hidden_states.shape != embedding.shape
        or eps != EPS
    ):
        return False
    tensors = (embedding, hidden_states, embedding_weight, hidden_weight)
    if any(
        tensor.dtype != torch.bfloat16
        or not tensor.is_cuda
        or tensor.device != embedding.device
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16 != 0
        for tensor in tensors
    ):
        return False
    return embedding_weight.shape == hidden_weight.shape == (HIDDEN,)


def launch_dual_rmsnorm_concat(
    embedding: torch.Tensor,
    hidden_states: torch.Tensor,
    embedding_weight: torch.Tensor,
    hidden_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Launch exactly one kernel; reject metadata outside the fixed Ultra contract."""
    if not can_fuse_dual_rmsnorm_concat(
        embedding, hidden_states, embedding_weight, hidden_weight, eps
    ):
        raise ValueError(
            "dual RMSNorm requires aligned contiguous CUDA BF16 [M, 8192] inputs, "
            "1 <= M <= 8192, BF16 [8192] weights, and eps=1e-5"
        )
    output = embedding.new_empty((embedding.shape[0], 2 * HIDDEN))
    _compiled_kernel()(
        embedding, hidden_states, embedding_weight, hidden_weight, output, embedding.shape[0], eps
    )
    return output
