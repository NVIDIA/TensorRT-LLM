# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unsplit BF16 KDA Q/K/V/gate projection for a four-rank SM103 generation group."""

import functools
from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import make_ptr

from tensorrt_llm._torch.kernels.blackwell.dense_gemm_persistent import PersistentDenseGemmKernel

_HIDDEN = 7168
_SHARD_COLUMNS = 12288


class _WeightFirstProjection(PersistentDenseGemmKernel):
    @cute.jit
    def project(
        self,
        rows: cutlass.Int32,
        x_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        x = cute.make_tensor(x_ptr, cute.make_ordered_layout((rows, _HIDDEN, 1), order=(1, 0, 2)))
        weight = cute.make_tensor(
            weight_ptr, cute.make_ordered_layout((_SHARD_COLUMNS, _HIDDEN, 1), order=(1, 0, 2))
        )
        # Put output columns on MMA M. The column-major store is the row-major [rows, columns]
        # tensor that the following Lamport exchange reads, with no transpose or extra weight copy.
        out = cute.make_tensor(
            out_ptr,
            cute.make_layout(
                (_SHARD_COLUMNS, rows, 1), stride=(1, _SHARD_COLUMNS, rows * _SHARD_COLUMNS)
            ),
        )
        self(weight, x, out, active_clusters, stream)


def _ptr(address: int):
    return make_ptr(cutlass.BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)


@functools.cache
def prepare_weight_first_projection(
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compile once at weight finalization so the first captured projection can launch directly."""
    with torch.cuda.device(device):
        kernel = _WeightFirstProjection(
            cutlass.Float32,
            use_2cta_instrs=True,
            mma_tiler_mn=(256, 160),
            cluster_shape_mn=(4, 1),
            swizzle_size=1,
            raster_along="n",
        )
        active = cutlass.utils.HardwareInfo(device.index).get_max_active_clusters(4)
        dummy = _ptr(1 << 20)
        compiled = cute.compile(
            kernel.project,
            480,
            dummy,
            dummy,
            dummy,
            active,
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
            options="--opt-level 2",
        )

    def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = x.new_empty((x.shape[0], _SHARD_COLUMNS))
        compiled(
            x.shape[0],
            _ptr(x.data_ptr()),
            _ptr(weight.data_ptr()),
            _ptr(out.data_ptr()),
            stream=cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return out

    return project
