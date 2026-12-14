# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sort each prefill row's 2,048 local key IDs and map them to the current MLA pool."""

import functools
import hashlib
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch

from tensorrt_llm.logger import logger

PrefillRemap = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int], torch.Tensor
]

_CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>

#include <cstdint>

namespace {

constexpr int kThreads = 128;
constexpr int kPerThread = 16;
constexpr int kTopK = kThreads * kPerThread;
constexpr unsigned kNarrowSentinel = (1U << 18) - 1;
using Sort = cub::BlockRadixSort<unsigned, kThreads, kPerThread, cub::NullType, 6>;

__global__ void KimiPrefillRadixRemap(
    int32_t const* __restrict__ tokens, int32_t const* __restrict__ requests,
    int32_t const* __restrict__ table, int32_t* __restrict__ output,
    int64_t tokenStride, int64_t tableStride, int tableWidth, int64_t factor, int64_t layerTerm) {
    extern __shared__ __align__(16) unsigned char scratch[];
    auto& storage = *reinterpret_cast<Sort::TempStorage*>(scratch);
    int const lane = threadIdx.x;
    int const row = blockIdx.x;
    auto const* input = tokens + row * tokenStride;
    auto* dest = output + static_cast<int64_t>(row) * kTopK;
    unsigned keys[kPerThread];
    bool wide = false;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    auto const* pages = table + requests[row] * tableStride;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        int32_t const token = input[lane + i * kThreads];
        wide |= token >= static_cast<int32_t>(kNarrowSentinel);
        keys[i] = token < 0 ? UINT32_MAX : static_cast<unsigned>(token);
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int const endBit = __syncthreads_or(wide) ? 32 : 18;
    Sort(storage).SortBlockedToStriped(keys, 0, endBit);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        unsigned const token = keys[i];
        unsigned const logicalPage = token >> 6;
        int32_t physicalPage = -1;
        if (token <= INT32_MAX && logicalPage < static_cast<unsigned>(tableWidth)) {
            physicalPage = pages[logicalPage];
        }
        dest[lane + i * kThreads] = physicalPage >= 0
            ? static_cast<int32_t>(physicalPage * factor + layerTerm + (token & 63U))
            : -1;
    }
}

void remap(tvm::ffi::TensorView tokens, tvm::ffi::TensorView requests,
           tvm::ffi::TensorView table, tvm::ffi::TensorView out, int64_t factor, int64_t layerTerm) {
    auto const device = tokens.device();
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(tokens.size(0));
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = sizeof(Sort::TempStorage);
    static_assert(sizeof(Sort::TempStorage) <= 48 * 1024);
    config.stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
    config.attrs = &attribute;
    config.numAttrs = 1;
    auto const status = cudaLaunchKernelEx(
        &config, KimiPrefillRadixRemap, static_cast<int32_t const*>(tokens.data_ptr()),
        static_cast<int32_t const*>(requests.data_ptr()), static_cast<int32_t const*>(table.data_ptr()),
        static_cast<int32_t*>(out.data_ptr()), tokens.stride(0), table.stride(0),
        static_cast<int>(table.size(1)), factor, layerTerm);
    TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(remap, remap);
"""


@functools.cache
def prewarm_prefill_radix_remap(device: torch.device) -> PrefillRemap | None:
    """Compile and load the SM103 radix kernel on this worker before accepting prefill batches."""
    cache_root = os.getenv("CUTE_DSL_CACHE_DIR") or os.getenv("TRTLLM_CACHE_DIR")
    name = "k31_prefill_radix_remap_" + hashlib.sha256(_CUDA_SOURCE.encode()).hexdigest()[:16]
    build_dir = Path(cache_root or tempfile.gettempdir()) / name
    with torch.cuda.device(device):
        try:
            import tvm_ffi.cpp

            build_dir.mkdir(parents=True, exist_ok=True)
            launch = tvm_ffi.cpp.load_inline(
                name, cuda_sources=_CUDA_SOURCE, backend="cuda", build_directory=str(build_dir)
            ).remap
        except (ImportError, OSError, RuntimeError) as error:
            logger.warning_once(
                f"Kimi prefill radix remap build unavailable ({error}). Using the existing remap.",
                key="k31_prefill_radix_remap_build",
            )
            return None

        tokens = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
        zero = tokens.new_zeros(1)
        launch(tokens, zero, zero.view(1, 1), torch.empty_like(tokens), 64, 0)

    def remap(request_ids, block_table, token_indices, block_size, top_k, stride_factor, layer_id):
        output = token_indices.new_empty((token_indices.shape[0], top_k))
        with torch.cuda.device(token_indices.device):
            launch(
                token_indices,
                request_ids,
                block_table,
                output,
                stride_factor,
                layer_id * block_size,
            )
        return output

    return remap
