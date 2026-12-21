/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "../stream/refine.cuh"

namespace
{
// Invert the sample permutation and return the original logical key index.
__device__ __forceinline__ int keyIndex(int key)
{
    return key < 1024 ? key * 16 + 8 : key - 1024 + (static_cast<unsigned>(key - 1024) + 7U) / 15U;
}
} // namespace

// The build step inserts this kernel's PTX into the filter epilogue.
// Each group of 128 threads selects the top 512 candidates for one query.
extern "C" __global__ void finish(unsigned buf, unsigned temp, unsigned tmp, int* output, int* counts, int m, int qb)
{
    using namespace gvrV2Fused::detail;
    int const slot = threadIdx.x / 128, t = threadIdx.x % 128, lane = t % 32;
    int2 const* row = reinterpret_cast<int2 const*>(__cvta_shared_to_generic(buf)) + slot * 2056;
    RefineScratch& scratch = reinterpret_cast<RefineScratch*>(__cvta_shared_to_generic(temp))[slot];
    int* const scalar = reinterpret_cast<int*>(__cvta_shared_to_generic(tmp));
    int const r = qb * 4 + slot;
    int* const out = output + r * 512;
    static_assert(sizeof(RefineScratch) <= 640 * 4);
    syncRows<128>();
    int count = lane < 8 ? row[lane].x : 0;
    int total = __reduce_add_sync(~0U, count);
    int maxb = __reduce_max_sync(~0U, count);
    bool ok = total >= 512 && maxb <= 256;
    float const thresh = static_cast<float>(scalar[slot]) * (1.F / 256.F);
    if (t == 0)
    {
        scratch.cut = {0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        scratch.histogram[i * 128 + t] = 0;
    }
    syncRows<128>();
    int base = t / 16;
    int cnt = __shfl_sync(~0U, count, base);
    int2 x[16];
    int bin[16], ticket[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        int c = cnt;
        int j = i * 16 + t % 16;
        unsigned xp = __cvta_generic_to_shared(row + 8 + base * 256 + j);
        asm volatile(
            "{ .reg .pred pv; setp.lt.s32 pv,%2,%3; mov.b32 %0,0; mov.b32 %1,0; "
            "@pv ld.shared.v2.b32 {%0,%1},[%4]; }"
            : "=&r"(x[i].x), "=&r"(x[i].y)
            : "r"(j), "r"(c), "r"(xp)
            : "memory");
        float v = __int_as_float(x[i].y);
        bin[i] = __float2int_rz(__saturatef(1.F - 1.6F * (v - thresh)) * 511.F);
        unsigned ptr = __cvta_generic_to_shared(scratch.histogram + bin[i]);
        asm volatile("{ .reg .pred pv; setp.lt.s32 pv,%1,%2; mov.b32 %0,4096; @pv atom.shared.add.u32 %0,[%3],1; }"
                     : "=&r"(ticket[i])
                     : "r"(j), "r"(c), "r"(ptr)
                     : "memory");
    }
    syncRows<128>();
    auto cut = scan<128>(scratch, 512);
    int need = 512 - cut.above;
    bool all = need == cut.size;
    bool rank = !all && cut.size <= 32;
    ok = ok && (all || rank) && cut.size > 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        int order = scratch.histogram[bin[i]] + ticket[i];
        int pos = keyIndex(x[i].x);
        if (order < cut.above || (all && order < 512))
        {
            out[order] = pos;
        }
        if (rank && static_cast<unsigned>(order - cut.above) < static_cast<unsigned>(cut.size))
        {
            scratch.boundary[order - cut.above] = make_int2(x[i].y, pos);
        }
    }
    if (t == 0)
    {
        scalar[4 + slot] = !ok;
        counts[r] = ok ? 512 : 0;
    }
    syncRows<128>();
    if (rank)
    {
        rankBoundary<128>(scratch, cut.size, need, out + cut.above);
    }
    if (threadIdx.x == 0)
    {
        // If any row needs recovery, enqueue all four queries exactly once.
        int fail = scalar[4] | scalar[5] | scalar[6] | scalar[7];
        counts[m + m / 4 + 2 + qb] = fail;
        if (fail)
        {
            counts[m + atomicAdd(counts + m, 1) + 1] = qb;
        }
    }
    syncRows<128>();
}
