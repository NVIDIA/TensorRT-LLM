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

#include "../stream/launch.cuh"
#include <cmath>

using gvrV2Fused::detail::kThreads;
using gvrV2Fused::detail::launch;

namespace
{
// Move the 1024 samples to the front. Apply the same permutation to the packed scale factors.
__global__ void distribute(int n, int s, int m, int4 const* __restrict__ keys, int const* __restrict__ sf,
    int4* __restrict__ rem, int* __restrict__ rsf, int const* __restrict__ ends, int* __restrict__ ne,
    int const* __restrict__ layout, float2 const* __restrict__ weights, float2* __restrict__ prepared,
    float* __restrict__ tau, int* __restrict__ queue, int* __restrict__ counts, int* __restrict__ flags)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int t = blockIdx.x * kThreads + threadIdx.x;
    if (t < m * 16)
    {
        float2 w = weights[t];
        prepared[t] = make_float2(w.x * 0.5F, w.y * 0.5F);
    }
    if (t == 0)
    {
        queue[0] = 0;
    }
    // The launch covers exactly four int4 values per key.
    int x = t / 4;
    int z = n - s;
    int at = layout[x];
    int4 v = keys[at * 4 + t % 4];
    rem[x < z ? t + s * 4 : t - z * 4] = v;
    if (t < n)
    {
        int dst = t / 128 * 128 + t % 32 * 4 + t % 128 / 32;
        int f = sf[layout[t]];
        rsf[t < z ? dst + s : dst - z] = f;
    }
    if (t < m)
    {
        int const end = ends[t];
        tau[t] = -INFINITY;
        int const visibleSamples = (end * 2 * s + n - 1) / (2 * n);
        counts[t] = visibleSamples;
        if (t < m / 4)
        {
            flags[t] = 0;
        }
        ne[t] = s + end - visibleSamples;
    }
}
} // namespace

extern "C" int rat_gather(cudaStream_t stream, int n, int s, int m, int4* k, int* sf, int4* rem, int* rsf, int* ends,
    int* ne, int* layout, float2* weights, float2* prepared, float* tau, int* queue, int* counts, int* flags)
{
    return launch(n * 4 / kThreads, stream, distribute, n, s, m, k, sf, rem, rsf, ends, ne, layout, weights, prepared,
        tau, queue, counts, flags);
}
