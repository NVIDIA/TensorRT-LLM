/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Programmatic dependent launch (PDL) on both sides of a region boundary.
//
// The contract every region keeps: a kernel reads a predecessor's output only after gridDepWait()
// in every CTA; before it, it reads only weights, frozen parameters, the step metadata and its
// own shared memory, and it stores nothing to global memory. launchDependents() is a
// performance choice only (it lets the next kernel's CTAs start their pre-wait prologue);
// correctness never depends on where it is issued. A launch without the PDL attribute is still
// correct, only serialized.

#pragma once

#include <cuda_runtime.h>

namespace dep_mk
{

__device__ __forceinline__ void gridDepWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void launchDependents()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Launch `kernel` on `stream` with the programmatic-stream-serialization attribute when `pdl`.
template <typename... KArgs, typename... Args>
inline cudaError_t launchPdl(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args&&... args)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

} // namespace dep_mk
