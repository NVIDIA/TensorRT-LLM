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

#include "minimax_m3/csrc/m31/specBookkeepSm107.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdlib>
#include <type_traits>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace
{

__device__ __forceinline__ void pdlWait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdlLaunchDependents()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void forceVecKernel(float const* __restrict__ pool, int64_t* __restrict__ counter, int32_t* __restrict__ out,
    int32_t batch, int32_t baseTotal, int32_t maxTotal, float frac, int64_t counterStride, int64_t slotStride,
    int64_t poolMask)
{
    pdlWait();
    __shared__ int64_t sCounter;
    if (threadIdx.x == 0)
    {
        sCounter = counter[0] + 1;
    }
    __syncthreads();
    // Wrapping int64 arithmetic, as the in-tree torch int64 tensors (and the Triton i64 ops) compute it.
    uint64_t const c = static_cast<uint64_t>(sCounter);
    if (threadIdx.x == 0)
    {
        counter[0] = sCounter;
    }
    for (int32_t b = threadIdx.x; b < batch; b += blockDim.x)
    {
        uint64_t const idx
            = (c * static_cast<uint64_t>(counterStride) + static_cast<uint64_t>(b) * static_cast<uint64_t>(slotStride))
            & static_cast<uint64_t>(poolMask);
        float const r = pool[idx];
        int32_t const v = baseTotal + (r < frac ? 1 : 0);
        out[b] = v < maxTotal ? v : maxTotal;
    }
    pdlLaunchDependents();
}

// CTXLEN_PAR stages each request's slot in shared memory (8 B a request, <= 48 KB without an opt-in).
constexpr int32_t kCtxLenMaxGens = 6144;

template <typename TSlot>
__device__ __forceinline__ int64_t ctxLenSlot(TSlot const* __restrict__ slots, int32_t g, int64_t numSlots)
{
    // torch indexing: a negative slot counts from the end (s + numSlots); one outside [-S, S) is skipped
    // (torch would raise a device-side assert there instead of writing).
    int64_t s = static_cast<int64_t>(slots[g]);
    s = s < 0 ? s + numSlots : s;
    return (s < 0 || s >= numSlots) ? int64_t{-1} : s;
}

template <typename TSlot, typename TPos>
__global__ void ctxLenRefreshKernel(int64_t* __restrict__ ctxLen, bool const* __restrict__ stored,
    TSlot const* __restrict__ slots, TPos const* __restrict__ positionIds, int32_t numGens, int64_t numCtxTokens,
    int64_t tokensPerReq, int64_t maxCtx, int64_t numSlots)
{
    // One thread per request (CTXLEN_PAR). The in-tree gather -> where -> index_put, as a loop over the requests in
    // order, leaves each slot with the LAST request naming it; so a request stores only when no later request names its
    // slot. The stored values (and which store survives) are the one-thread loop's for any slot list, duplicates
    // included; each request's loads now overlap the others' instead of running one after another.
    extern __shared__ int64_t sSlot[];
    pdlWait();
    for (int32_t g = threadIdx.x; g < numGens; g += blockDim.x)
    {
        sSlot[g] = ctxLenSlot<TSlot>(slots, g, numSlots);
    }
    __syncthreads();
    for (int32_t g = threadIdx.x; g < numGens; g += blockDim.x)
    {
        int64_t const s = sSlot[g];
        if (s < 0)
        {
            continue;
        }
        bool last = true;
        for (int32_t h = g + 1; h < numGens && last; ++h)
        {
            last = sSlot[h] != s;
        }
        if (last && stored[s])
        {
            int64_t const p = static_cast<int64_t>(positionIds[numCtxTokens + tokensPerReq * g]);
            ctxLen[s] = p < maxCtx ? p : maxCtx;
        }
    }
    pdlLaunchDependents();
}

template <typename TK, typename TA>
__global__ void kvRewindApplyKernel(TK* __restrict__ kvLens, TA const* __restrict__ amount, int32_t n)
{
    pdlWait();
    for (int32_t i = threadIdx.x; i < n; i += blockDim.x)
    {
        // torch: the in-place integer sub stores (kv - amount) in kv's type (two's-complement wrap), then
        // clamp_(min=0).
        using U = typename std::conditional<sizeof(TK) == 8, uint64_t, uint32_t>::type;
        TK const d = static_cast<TK>(static_cast<U>(static_cast<uint64_t>(static_cast<int64_t>(kvLens[i]))
            - static_cast<uint64_t>(static_cast<int64_t>(amount[i]))));
        kvLens[i] = d < 0 ? TK(0) : d;
    }
    pdlLaunchDependents();
}

cudaLaunchConfig_t oneBlock(int threads, bool usePdl, cudaStream_t stream, cudaLaunchAttribute* attr)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = usePdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

} // namespace

cudaError_t invokeForceVec(float const* pool, int64_t* counter, int32_t* out, int32_t batch, int32_t baseTotal,
    int32_t maxTotal, float frac, int64_t counterStride, int64_t slotStride, int64_t poolMask, bool usePdl,
    cudaStream_t stream)
{
    if (batch < 1 || batch > 1024)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    int const threads = ((batch + 31) / 32) * 32;
    cudaLaunchConfig_t cfg = oneBlock(threads, usePdl, stream, attr);
    return cudaLaunchKernelEx(&cfg, forceVecKernel, pool, counter, out, batch, baseTotal, maxTotal, frac, counterStride,
        slotStride, poolMask);
}

cudaError_t invokeCtxLenRefresh(int64_t* ctxLen, bool const* stored, int64_t numSlots, void const* slots, bool slots64,
    void const* positionIds, bool pos64, int32_t numGens, int64_t numCtxTokens, int64_t tokensPerReq, int64_t maxCtx,
    bool usePdl, cudaStream_t stream)
{
    if (numGens < 1)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    if (numGens > kCtxLenMaxGens)
    {
        return cudaErrorInvalidValue;
    }
    int const threads = numGens >= 1024 ? 1024 : ((numGens + 31) / 32) * 32;
    cudaLaunchConfig_t cfg = oneBlock(threads, usePdl, stream, attr);
    cfg.dynamicSmemBytes = static_cast<size_t>(numGens) * sizeof(int64_t);
    if (slots64 && pos64)
    {
        return cudaLaunchKernelEx(&cfg, ctxLenRefreshKernel<int64_t, int64_t>, ctxLen, stored,
            static_cast<int64_t const*>(slots), static_cast<int64_t const*>(positionIds), numGens, numCtxTokens,
            tokensPerReq, maxCtx, numSlots);
    }
    if (slots64)
    {
        return cudaLaunchKernelEx(&cfg, ctxLenRefreshKernel<int64_t, int32_t>, ctxLen, stored,
            static_cast<int64_t const*>(slots), static_cast<int32_t const*>(positionIds), numGens, numCtxTokens,
            tokensPerReq, maxCtx, numSlots);
    }
    if (pos64)
    {
        return cudaLaunchKernelEx(&cfg, ctxLenRefreshKernel<int32_t, int64_t>, ctxLen, stored,
            static_cast<int32_t const*>(slots), static_cast<int64_t const*>(positionIds), numGens, numCtxTokens,
            tokensPerReq, maxCtx, numSlots);
    }
    return cudaLaunchKernelEx(&cfg, ctxLenRefreshKernel<int32_t, int32_t>, ctxLen, stored,
        static_cast<int32_t const*>(slots), static_cast<int32_t const*>(positionIds), numGens, numCtxTokens,
        tokensPerReq, maxCtx, numSlots);
}

cudaError_t invokeKvRewindApply(
    void* kvLens, bool kv64, void const* amount, bool amount64, int32_t n, bool usePdl, cudaStream_t stream)
{
    if (n < 1 || n > 1024)
    {
        return cudaErrorInvalidValue;
    }
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = oneBlock(((n + 31) / 32) * 32, usePdl, stream, attr);
    if (kv64 && amount64)
    {
        return cudaLaunchKernelEx(&cfg, kvRewindApplyKernel<int64_t, int64_t>, static_cast<int64_t*>(kvLens),
            static_cast<int64_t const*>(amount), n);
    }
    if (kv64)
    {
        return cudaLaunchKernelEx(&cfg, kvRewindApplyKernel<int64_t, int32_t>, static_cast<int64_t*>(kvLens),
            static_cast<int32_t const*>(amount), n);
    }
    if (amount64)
    {
        return cudaLaunchKernelEx(&cfg, kvRewindApplyKernel<int32_t, int64_t>, static_cast<int32_t*>(kvLens),
            static_cast<int64_t const*>(amount), n);
    }
    return cudaLaunchKernelEx(&cfg, kvRewindApplyKernel<int32_t, int32_t>, static_cast<int32_t*>(kvLens),
        static_cast<int32_t const*>(amount), n);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
