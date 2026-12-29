# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream aligned BF16 latent projection weights into L2 with one TMA request per CTA."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from ....kernels.gemm.rubin_l2_prefetch import _bulk_prefetch_l2

_CHUNK = 128 << 10


class LatentUpPrefetchKernel:
    @cute.jit
    def __call__(self, ptr: cutlass.Int64, blocks: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(ptr).launch(grid=(blocks, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptr: cutlass.Int64):
        block, _, _ = cute.arch.block_idx()
        with cute.arch.elect_one():
            _bulk_prefetch_l2(ptr + cutlass.Int64(block) * _CHUNK, cutlass.Int32(_CHUNK))


LatentUpPrefetchKernel.kernel.set_name_prefix(
    LatentUpPrefetchKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def compile_latent_up_prefetch(device_index: int):
    with torch.cuda.device(device_index):
        return cute.compile(
            LatentUpPrefetchKernel(),
            cutlass.Int64(0),
            cutlass.Int32(1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def prefetch_latent_up(weight: torch.Tensor) -> None:
    # Only issue complete chunks within the current weight storage.
    blocks = weight.nbytes // _CHUNK
    if weight.is_cuda and blocks and weight.is_contiguous() and weight.data_ptr() % 16 == 0:
        compile_latent_up_prefetch(weight.get_device())(
            cutlass.Int64(weight.data_ptr()),
            cutlass.Int32(blocks),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
