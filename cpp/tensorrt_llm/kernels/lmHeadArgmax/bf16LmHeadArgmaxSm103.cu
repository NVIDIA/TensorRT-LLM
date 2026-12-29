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

#include "bf16LmHeadArgmaxSm103.h"

#include <algorithm>
#include <cstdint>
#include <cuda.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::lm_head_argmax
{
#if !defined(PLACEHOLDER_KERNELS)
namespace
{

constexpr int kTileVocab = 128;
constexpr int kTileK = 64;
constexpr int kStages = 4;
constexpr int kKTiles = kSm103HeadHidden / kTileK;
constexpr int kThreads = 224; // Four epilogue warps, one MMA warp, and one TMA warp per operand.
constexpr int kTmemCols = 32;
constexpr int kSwizzleBytes = 128;

//! Each vocabulary tile returns the producer barriers to their initial phase.
static_assert(kKTiles % (2 * kStages) == 0);

__device__ uint32_t sharedAddress(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ void initBarrier(uint64_t* bar)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(sharedAddress(bar)) : "memory");
}

__device__ void waitBarrier(uint64_t* bar, uint32_t phase)
{
    // Only this CTA's TMA and MMA warps signal these barriers. Fail closed if a
    // broken pipeline exhausts the retry budget, before consuming stale tiles.
    asm volatile(
        "{ .reg .pred ready; .reg .u32 remaining; mov.u32 remaining, 1048576; wait_%=: "
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1, 1000000; "
        "@ready bra done_%=; sub.u32 remaining, remaining, 1; "
        "setp.ne.u32 ready, remaining, 0; @ready bra wait_%=; trap; done_%=: }"
        :
        : "r"(sharedAddress(bar)), "r"(phase)
        : "memory");
}

template <bool IsWeight>
__device__ void loadTile(void* dest, CUtensorMap const* map, uint64_t* bar, int k, int row, int bytes, uint64_t policy)
{
    uint32_t const barrier = sharedAddress(bar);
    uint32_t const address = sharedAddress(dest);
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(barrier), "r"(bytes)
                 : "memory");
    if constexpr (IsWeight)
    {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%3, %4}], [%2], %5;"
            :
            : "r"(address), "l"(map), "r"(barrier), "r"(k), "r"(row), "l"(policy)
            : "memory");
    }
    else
    {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {%3, %4}], [%2];"
            :
            : "r"(address), "l"(map), "r"(barrier), "r"(k), "r"(row)
            : "memory");
    }
}

__device__ uint64_t mmaDescriptor(void const* ptr)
{
    // The SW128 layout is eight 128-byte rows per swizzle atom. MMA strides are in 16-byte units.
    uint64_t const start = (sharedAddress(ptr) >> 4) | (1U << 16);
    uint64_t const layout = (1024U >> 4) | (1U << 14) | (2U << 29);
    return start | (layout << 32);
}

template <int TileRows>
__device__ void issueMma(uint32_t tmem, void const* weight, void const* x, bool first)
{
    uint64_t const a = mmaDescriptor(weight);
    uint64_t const b = mmaDescriptor(x);
    // D=FP32, A/B=BF16, K-major, [vocabulary tile, activation tile].
    constexpr uint32_t kDescriptor
        = (1U << 4) | (1U << 7) | (1U << 10) | ((TileRows / 8) << 17) | ((kTileVocab / 16) << 24);
#pragma unroll
    for (int kk = 0; kk < kTileK / 16; ++kk)
    {
        asm volatile(
            "{ .reg .pred accumulate; setp.ne.u32 accumulate, %4, 0; "
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate; }"
            :
            : "r"(tmem), "l"(a + 2 * kk), "l"(b + 2 * kk), "r"(kDescriptor),
            "r"(static_cast<uint32_t>(!first || kk != 0))
            : "memory");
    }
}

__device__ void commitMma(uint64_t* bar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" : : "r"(sharedAddress(bar)) : "memory");
}

__device__ void loadAccumulator(uint32_t tmem, float (&values)[8])
{
    uint32_t bits[8];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8]; "
        "tcgen05.wait::ld.sync.aligned;"
        : "=r"(bits[0]), "=r"(bits[1]), "=r"(bits[2]), "=r"(bits[3]), "=r"(bits[4]), "=r"(bits[5]), "=r"(bits[6]),
        "=r"(bits[7])
        : "r"(tmem)
        : "memory");
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        values[i] = __uint_as_float(bits[i]);
    }
}

__device__ unsigned long long argmaxKey(__nv_bfloat16 logit, int token)
{
    uint32_t const bits = __float_as_uint(__bfloat162float(logit));
    uint32_t const magnitude = bits & 0x7FFFFFFFU;
    // Same order as the CuTe epilogue: NaNs first, signed zeros equal, lower token wins a tie.
    uint32_t const order = magnitude > 0x7F800000U ? 0xFFFFFFFFU
        : magnitude == 0                           ? 0x80000000U
        : bits >> 31                               ? ~bits
                                                   : bits | 0x80000000U;
    return (static_cast<unsigned long long>(order) << 32) | (0xFFFFFFFFU - token);
}

template <int TileRows>
struct alignas(1024) Shared
{
    alignas(1024) char weight[kStages][kTileVocab * kSwizzleBytes];
    alignas(1024) char x[kStages][TileRows * kSwizzleBytes];
    uint64_t weightFull[kStages], xFull[kStages], empty[kStages], accFull;
    uint32_t tmem;
    unsigned long long warpKeys[4][TileRows];
};

template <int TileRows>
__global__ void bf16Head(__grid_constant__ CUtensorMap const weightMap, __grid_constant__ CUtensorMap const xMap,
    unsigned long long* keys, int rows, int vocab, int offset, bool pdl)
{
    extern __shared__ __align__(1024) char storage[];
    auto& smem = *reinterpret_cast<Shared<TileRows>*>(storage);
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    constexpr int kMmaWarp = 4;
    constexpr int kWeightWarp = 5;
    constexpr int kXWarp = 6;
    if (threadIdx.x == 0)
    {
        for (int stage = 0; stage < kStages; ++stage)
        {
            initBarrier(&smem.weightFull[stage]);
            initBarrier(&smem.xFull[stage]);
            initBarrier(&smem.empty[stage]);
        }
        initBarrier(&smem.accFull);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == kMmaWarp)
    {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; "
            "tcgen05.fence::before_thread_sync;"
            :
            : "r"(sharedAddress(&smem.tmem)), "r"(kTmemCols)
            : "memory");
    }
    if (lane == 0 && warp == kWeightWarp)
    {
        asm volatile("prefetch.tensormap [%0];" : : "l"(&weightMap));
    }
    if (pdl)
    {
        // Wait for earlier launches to write the operands and clear the keys.
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t const tmem = smem.tmem;
    uint32_t accPhase = 0;

    // Keep each CTA's TMEM allocation and producer warps across vocabulary tiles.
    int const firstTile = blockIdx.x * kTileVocab;
    for (int tile = firstTile; tile < vocab; tile += gridDim.x * kTileVocab)
    {
        if (lane == 0 && (warp == kWeightWarp || warp == kXWarp))
        {
            uint64_t evictFirst;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(evictFirst));
            for (int kt = 0; kt < kKTiles; ++kt)
            {
                int const stage = kt % kStages;
                // Only the first fill of a CTA can skip the empty barrier.
                // Each subsequent vocabulary tile inherits phase 1 from the last K group.
                if (tile != firstTile || kt >= kStages)
                {
                    waitBarrier(&smem.empty[stage], (kt / kStages + 1) & 1);
                }
                if (warp == kWeightWarp)
                {
                    loadTile<true>(smem.weight[stage], &weightMap, &smem.weightFull[stage], kt * kTileK, tile,
                        sizeof(smem.weight[stage]), evictFirst);
                }
                else
                {
                    loadTile<false>(smem.x[stage], &xMap, &smem.xFull[stage], kt * kTileK, 0, sizeof(smem.x[stage]), 0);
                }
            }
        }
        if (warp == kMmaWarp && lane == 0)
        {
            for (int kt = 0; kt < kKTiles; ++kt)
            {
                int const stage = kt % kStages;
                uint32_t const phase = (kt / kStages) & 1;
                waitBarrier(&smem.weightFull[stage], phase);
                waitBarrier(&smem.xFull[stage], phase);
                asm volatile("fence.proxy.async.shared::cta; tcgen05.fence::after_thread_sync;" ::: "memory");
                issueMma<TileRows>(tmem, smem.weight[stage], smem.x[stage], kt == 0);
                commitMma(&smem.empty[stage]);
            }
            commitMma(&smem.accFull);
        }
        if (warp < 4)
        {
            waitBarrier(&smem.accFull, accPhase);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            int const col = tile + threadIdx.x;
            for (int start = 0; start < rows; start += 8)
            {
                float acc[8];
                loadAccumulator(tmem + (warp * 32 << 16) + start, acc);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    int const row = start + j;
                    if (row < rows)
                    {
                        __nv_bfloat16 const logit = __float2bfloat16_rn(acc[j]);
                        auto const key = col < vocab ? argmaxKey(logit, offset + col) : 0ULL;
                        auto const score = static_cast<uint32_t>(key >> 32);
                        auto const bestScore = __reduce_max_sync(0xFFFFFFFFU, score);
                        auto const bestColumn
                            = __reduce_max_sync(0xFFFFFFFFU, score == bestScore ? static_cast<uint32_t>(key) : 0U);
                        if (lane == 0)
                        {
                            smem.warpKeys[warp][row] = (static_cast<unsigned long long>(bestScore) << 32) | bestColumn;
                        }
                    }
                }
            }
            // Order all TMEM reads before the MMA warp reuses these columns.
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
        accPhase ^= 1;
        __syncthreads();
        if (threadIdx.x < rows)
        {
            int const row = threadIdx.x;
            auto const a = max(smem.warpKeys[0][row], smem.warpKeys[1][row]);
            auto const b = max(smem.warpKeys[2][row], smem.warpKeys[3][row]);
            atomicMax(keys + row, max(a, b));
        }
        __syncthreads();
    }
    if (warp == kMmaWarp)
    {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" : : "r"(tmem), "r"(kTmemCols) : "memory");
    }
    if (pdl)
    {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

CUresult encodeMap(CUtensorMap& map, __nv_bfloat16 const* ptr, int rows, uint32_t tileRows)
{
    uint64_t const shape[] = {kSm103HeadHidden, static_cast<uint64_t>(rows)};
    uint64_t const stride[] = {kSm103HeadHidden * sizeof(__nv_bfloat16)};
    uint32_t const tile[] = {kTileK, tileRows};
    uint32_t const step[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<__nv_bfloat16*>(ptr), shape,
        stride, tile, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int TileRows>
cudaError_t launch(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, unsigned long long* keys, int rows,
    int weightRows, int validVocab, int vocabOffset, int smCount, bool pdl, cudaStream_t stream)
{
    CUtensorMap weightMap{}, xMap{};
    auto mapStatus = encodeMap(weightMap, weight, weightRows, kTileVocab);
    if (mapStatus == CUDA_SUCCESS)
    {
        mapStatus = encodeMap(xMap, x, rows, TileRows);
    }
    if (mapStatus != CUDA_SUCCESS)
    {
        return mapStatus == CUDA_ERROR_INVALID_VALUE || mapStatus == CUDA_ERROR_NOT_SUPPORTED ? cudaErrorNotSupported
                                                                                              : cudaErrorUnknown;
    }
    cudaLaunchConfig_t config{};
    // Four TMA stages leave room for two independent CTAs on each SM.
    config.gridDim = std::min((validVocab + kTileVocab - 1) / kTileVocab, smCount * 2);
    config.blockDim = kThreads;
    config.dynamicSmemBytes = sizeof(Shared<TileRows>);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    if (pdl)
    {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attr;
        config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, bf16Head<TileRows>, weightMap, xMap, keys, rows, validVocab, vocabOffset, pdl);
}

} // namespace
#endif

bool prepareBf16HeadSm103()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static auto const configure = [](auto kernel, int bytes)
    { return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); };
    if (configure(bf16Head<8>, sizeof(Shared<8>)) != cudaSuccess
        || configure(bf16Head<16>, sizeof(Shared<16>)) != cudaSuccess)
    {
        static_cast<void>(cudaGetLastError());
        return false;
    }
    return true;
#endif
}

cudaError_t launchBf16HeadSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, unsigned long long* keys, int rows,
    int weightRows, int validVocab, int vocabOffset, int smCount, bool pdl, cudaStream_t stream)
{
#if defined(PLACEHOLDER_KERNELS)
    return cudaErrorNotSupported;
#else
    if (rows <= 8)
    {
        return launch<8>(x, weight, keys, rows, weightRows, validVocab, vocabOffset, smCount, pdl, stream);
    }
    return launch<kSm103HeadMaxRows>(x, weight, keys, rows, weightRows, validVocab, vocabOffset, smCount, pdl, stream);
#endif
}

} // namespace kernels::lm_head_argmax

TRTLLM_NAMESPACE_END
