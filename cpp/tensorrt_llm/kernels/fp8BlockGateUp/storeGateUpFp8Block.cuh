/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <cute/atom/copy_traits_sm100.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>

namespace deep_gemm::epilogue
{
CUTLASS_DEVICE void storeSmemBf16x2(uint32_t volatile* p, nv_bfloat162 value)
{
    union
    {
        nv_bfloat162 b;
        uint32_t u;
    } bits;

    bits.b = value;
    *p = bits.u;
}

CUTLASS_DEVICE nv_bfloat162 loadSmemBf16x2(uint32_t volatile* p)
{
    union
    {
        nv_bfloat162 b;
        uint32_t u;
    } bits;

    bits.u = *p;
    return bits.b;
}

//! Each lane owns one row of a pair of 128-channel blocks in tensor memory.
//! Round products to BF16 before computing the per-row maximum for the FP8 scale.
CUTLASS_DEVICE void storeGateUpFp8Block(uint32_t tmem, uint32_t baseM, uint32_t baseN, uint32_t shapeM, uint32_t shapeN,
    uint32_t warp, uint32_t lane, uint8_t* y, uint32_t* sf, uint32_t ld, uint32_t* scratch, uint8_t* outputSmem,
    cute::TmaDescriptor const& tensorMapCd, bool reverse, cutlass::arch::ClusterTransactionBarrier const* overlap,
    cutlass::arch::ClusterTransactionBarrier const* empty)
{
    uint32_t const localRow = warp * 32 + lane;
    uint32_t volatile* const packedProducts = scratch;
    float amax = 0.0F;
#pragma unroll
    for (uint32_t iter = 0; iter < 4; ++iter)
    {
        uint32_t const chunk = reverse ? 3 - iter : iter;
        uint32_t g[32], u[32];
        [&]<size_t... I>(cute::index_sequence<I...>)
        {
            cute::SM100_TMEM_LOAD_32dp32b32x::copy(tmem + chunk * 32, g[I]...);
            cute::SM100_TMEM_LOAD_32dp32b32x::copy(tmem + 128 + chunk * 32, u[I]...);
        }(cute::make_index_sequence<32>{});
        cutlass::arch::fence_view_async_tmem_load();
        // The first pair covers the 12 overlapping columns in up[224:256] or gate[0:32].
        // Load both fragments before the next UMMA can overwrite them.
        if (iter == 0)
        {
            ptx::tcgen05_before_thread_sync();
            overlap->arrive(0U);
        }
        if (iter == 3)
        {
            ptx::tcgen05_before_thread_sync();
            empty->arrive(0U);
        }

#pragma unroll
        for (uint32_t pair = 0; pair < 16; ++pair)
        {
            auto const gb = math::cast_into_bf16x2(g[pair * 2], g[pair * 2 + 1]);
            auto const ub = math::cast_into_bf16x2(u[pair * 2], u[pair * 2 + 1]);
            float const g0 = __bfloat162float(gb.x), g1 = __bfloat162float(gb.y);
            float const u0 = __bfloat162float(ub.x), u1 = __bfloat162float(ub.y);
            auto const value
                = __floats2bfloat162_rn((g0 / (1.0F + __expf(-g0))) * u0, (g1 / (1.0F + __expf(-g1))) * u1);
            storeSmemBf16x2(packedProducts + (chunk * 16 + pair) * 128 + localRow, value);
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(value.x)), fabsf(__bfloat162float(value.y))));
        }
    }

    amax = fmaxf(amax, 1e-10F);
    uint32_t const exp = (__float_as_uint(amax * (1.0F / 448.0F)) + 0x7fffffU) >> 23;
    auto const inv = __bfloat162bfloat162(__ushort_as_bfloat16((254U - exp) << 7));
    uint32_t const row = baseM + localRow, outCol = baseN / 2;
    // One output stage. Drain it before rewriting, then issue coalesced TMA.
    if (warp == 0)
    {
        cute::tma_store_wait<0>();
    }
    cutlass::arch::NamedBarrier::sync(128, 0);
#pragma unroll
    for (uint32_t group16 = 0; group16 < 8; ++group16)
    {
        uint32_t words[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
        {
            uint32_t const pairIdx = group16 * 8 + j * 2;
            auto const p0 = loadSmemBf16x2(packedProducts + pairIdx * 128 + localRow);
            auto const p1 = loadSmemBf16x2(packedProducts + (pairIdx + 1) * 128 + localRow);
            words[j] = math::scale_bf16x2_into_fp8x4(p0, p1, inv, inv);
        }
        uint32_t const col = group16 ^ (lane % 8);
        auto* const address = outputSmem + warp * 4096 + lane * 128 + col * 16;
        ptx::st_shared(address, words[0], words[1], words[2], words[3]);
    }
    if (row < shapeM)
    {
        uint32_t const group = outCol / 128;
        reinterpret_cast<uint8_t*>(sf + (group / 4) * ld + row)[group % 4] = static_cast<uint8_t>(exp);
    }
    cute::tma_store_fence();
    cutlass::arch::NamedBarrier::sync(128, 0);
    if (warp == 0 && cute::elect_one_sync())
    {
        cute::SM90_TMA_STORE_2D::copy(&tensorMapCd, outputSmem, outCol, baseM);
        cute::tma_store_arrive();
    }
    __syncwarp();
    // All stores are complete before returning.
    if (warp == 0)
    {
        cute::tma_store_wait<0>();
    }
    cutlass::arch::NamedBarrier::sync(128, 0);
}
} // namespace deep_gemm::epilogue
