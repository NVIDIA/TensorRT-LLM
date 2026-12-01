/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The one cross-GPU flag protocol of the target's CUDA-IPC collectives (ipcCommF32.cu, ipcCommBf16.cu).
//
// A flag is a uint32 epoch in a peer-visible slab. The sender publishes its pushes with a system fence and a
// st.release.sys of the epoch; the receiver polls with ld.acquire.sys until the flag has REACHED the epoch:
// (int32)(flag - epoch) >= 0, so a 2^32 wraparound is harmless as long as two ranks never drift by 2^31 calls.
// Flags are never reset; data alternates between two parity regions by epoch & 1. Each block keeps its call
// counter (epoch) in device memory (cnt[b], read at entry, written at exit), so a replayed CUDA graph advances
// it like an eager launch and nothing is reset between replays. The spin is BOUNDED: past timeoutNs of
// %globaltimer it prints who waited on whom and traps (an error the host sees) instead of hanging the job.
//
// PDL: every kernel calls pdlEntry() first (before reading cnt, x or any flag). griddepcontrol.wait is a no-op
// unless the kernel was launched with the programmatic-serialization attribute; then it returns once the
// predecessor grid has completed and its memory is visible, and the kernel runs the plain protocol from there.
// With triggerEarly the dependents are released right after that wait; a dependent that is another IPC call
// waits in its own pdlEntry() for this grid's completion (cnt written), so epochs never race.
#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::ipc_proto
{

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t globaltimer_ns()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Wraparound-safe "flag f has reached epoch e".
__device__ __forceinline__ bool reached(uint32_t f, uint32_t e)
{
    return static_cast<int32_t>(f - e) >= 0;
}

// Parity region of an epoch (0 or 1).
__device__ __forceinline__ uint32_t parity(uint32_t epoch)
{
    return epoch & 1u;
}

// Publish this thread's (and, after a preceding __syncthreads, its block's) prior writes, then the flag.
__device__ __forceinline__ void signal(uint32_t* flag, uint32_t epoch)
{
    __threadfence_system();
    st_release_sys(flag, epoch);
}

// Bounded spin until *flag reaches epoch: a fast first check, then polls in groups of 256 between %globaltimer
// reads. (kid, rank, peer, slot) tag the diagnostic.
__device__ __forceinline__ void wait(
    uint32_t const* flag, uint32_t epoch, uint64_t timeoutNs, int kid, int rank, int peer, int slot)
{
    if (reached(ld_acquire_sys(flag), epoch))
        return;
    uint64_t const t0 = globaltimer_ns();
    while (true)
    {
#pragma unroll 1
        for (int k = 0; k < 256; ++k)
            if (reached(ld_acquire_sys(flag), epoch))
                return;
        if (globaltimer_ns() - t0 > timeoutNs)
        {
            printf(
                "ipc_proto TIMEOUT: kernel %d rank %d: no flag from rank %d slot %d (have %u, want %u) after %llu ns; "
                "trap\n",
                kid, rank, peer, slot, ld_acquire_sys(flag), epoch, static_cast<unsigned long long>(timeoutNs));
            __trap();
        }
    }
}

// First statement of every IPC kernel (see the file comment).
__device__ __forceinline__ void pdlEntry(bool triggerEarly)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (triggerEarly)
        asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Host: launch `kernel` on `stream`, with the programmatic-serialization attribute when `pdl`.
template <typename... KernelArgs, typename... Args>
inline cudaError_t launch(
    void (*kernel)(KernelArgs...), dim3 grid, dim3 block, cudaStream_t stream, bool pdl, Args&&... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<KernelArgs>(args)...);
}

} // namespace kernels::ipc_proto

TRTLLM_MV2_NAMESPACE_END
