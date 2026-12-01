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

// Decode-size FP32 TP all-reduce over CUDA IPC (PCIe P2P), one kernel per call, graph-capturable
// (cz-inference-engine recipes/deepseek_v41/kernels/ipc_ar.cu at 04989526, modes 0-2; the host-staged modes 3-8
// are not ported: this target runs on GPU P2P only).
//
// Push design (PCIe posted writes; peers never read remote memory). Each rank owns one slab:
//   [flags | parity 0 region | parity 1 region], a region = [W slots][slot float4].
//   two-shot (reduce-scatter + all-gather, 2 rounds):
//     1. rank r writes shard q of its x into rank q's region, slot r (q != r), then flags q;
//     2. once every peer's flag arrived, rank r sums shard r over slots 0..W-1 in FIXED rank order (its own slot
//        is x itself), writes the sum to out and into every peer's region (slot r of the second half), flags them;
//     3. once every peer's flag arrived, copies the other shards from its own region into out.
//   one-shot (1 round, small t): rank r writes all of x into every peer's slot r, flags; then every rank sums all
//     elements over slots 0..W-1 in fixed rank order.
// Push patterns (czie idea 315, S0 on RTX PRO 6000 PCIe):
//   flat:      every thread pushes its element to all W-1 peers. Best at small t (< 24 rows).
//   staggered: one destination at a time per block (pass p goes to peer r+1+((p-1+b) % (W-1))), block b starting
//              at its own offset, so the grid feeds all W-1 links while each CTA streams to one peer.
//              [32, 5120]: 29.9 vs flat 37.1 us aligned; [128, 5120] 107 vs 111 (NCCL 113).
// Every element's sum is the same FP32 adds in the same order ((x0 + x1) + x2) + x3 on whichever rank computes it,
// in every mode, so all ranks hold identical bits. Flags / epochs / parities / bounded waits: ipcProto.cuh.
// Compile WITHOUT --use_fast_math (flush-to-zero would change denormal sums).

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/ipcComm.h"
#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/ipcProto.cuh"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cstring>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::ipc_comm
{

namespace
{

constexpr int MAXR = kMaxRanks;
constexpr int NB_MAX = kF32MaxBlocks;
constexpr int KID = 315; // diagnostic kernel id (czie idea 315)

struct Ptrs
{
    float4* data[MAXR];    // parity-0 region of every rank (parity 1 follows at + region4)
    uint32_t* flags[MAXR]; // flags of every rank: [2 rounds][NB_MAX][MAXR]
};

__device__ __forceinline__ float4 add4(float4 a, float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ uint32_t* flag_at(uint32_t* base, int which, int b, int src)
{
    return base + (which * NB_MAX + b) * MAXR + src;
}

// After this block's pushes of round `which`: flag every peer, wait for every peer's flag.
template <int W>
__device__ __forceinline__ void signal_wait(
    Ptrs const& P, int rank, int which, int b, uint32_t epoch, unsigned long long timeoutNs)
{
    __syncthreads();
    int const t = static_cast<int>(threadIdx.x);
    if (t < W && t != rank)
    {
        int const q = t;
        ipc_proto::signal(flag_at(P.flags[q], which, b, rank), epoch);
        ipc_proto::wait(flag_at(P.flags[rank], which, b, q), epoch, timeoutNs, KID, rank, q, which * NB_MAX + b);
    }
    __syncthreads();
}

// Wait for every peer's flag of round `which` (this block's own flags were sent per pass).
template <int W>
__device__ __forceinline__ void wait_all(
    Ptrs const& P, int rank, int which, int b, uint32_t epoch, unsigned long long timeoutNs)
{
    int const t = static_cast<int>(threadIdx.x);
    if (t < W && t != rank)
        ipc_proto::wait(flag_at(P.flags[rank], which, b, t), epoch, timeoutNs, KID, rank, t, which * NB_MAX + b);
    __syncthreads();
}

// Fixed-order sum of slot q = 0..W-1 (own slot from x) at index i of a [W][stride] region.
template <int W>
__device__ __forceinline__ float4 sum_slots(
    float4 const* own, long long stride, int rank, float4 const* xr, long long i, long long xi)
{
    float4 v[W];
#pragma unroll
    for (int q = 0; q < W; ++q)
        v[q] = (q == rank) ? xr[xi] : __ldcg(own + static_cast<long long>(q) * stride + i);
    float4 acc = v[0];
#pragma unroll
    for (int q = 1; q < W; ++q)
        acc = add4(acc, v[q]);
    return acc;
}

// MODE 0: one-shot flat; 1: two-shot flat; 2: two-shot staggered (one destination per block pass).
template <int W, int MODE>
__global__ void __launch_bounds__(1024) ar_kernel(Ptrs P, float4 const* x, float4* out, uint32_t* cnt, int rank,
    int n4, long long region4, unsigned long long timeoutNs, bool triggerEarly)
{
    ipc_proto::pdlEntry(triggerEarly);
    __shared__ uint32_t s_epoch;
    int const b = blockIdx.x;
    if (threadIdx.x == 0)
        s_epoch = cnt[b] + 1u;
    __syncthreads();
    uint32_t const epoch = s_epoch;
    long long const off = ipc_proto::parity(epoch) ? region4 : 0;
    float4 const* own = P.data[rank] + off; // this rank's region (peers push into it)
    // Block b owns the contiguous float4 range [lo, hi) of the tensor (one-shot) or of every shard (two-shot), the
    // same range on every rank, so the per-block flags order exactly its data.
    int const stride = blockDim.x;
    int const len = MODE != 0 ? n4 / W : n4;
    int const per = (len + gridDim.x - 1) / gridDim.x;
    int const start = b * per + threadIdx.x;
    int const hi = min(len, (b + 1) * per);
    if (MODE == 0)
    {
        // slot size n4: slot r of every peer gets all of x
        for (int i = start; i < hi; i += stride)
        {
            float4 const v = x[i];
#pragma unroll
            for (int q = 0; q < W; ++q)
                if (q != rank)
                    P.data[q][off + static_cast<long long>(rank) * n4 + i] = v;
        }
        signal_wait<W>(P, rank, 0, b, epoch, timeoutNs);
        for (int i = start; i < hi; i += stride)
            out[i] = sum_slots<W>(own, n4, rank, x, i, i);
    }
    else
    {
        int const s4 = n4 / W; // shard; round-1 slots [W][s4], round-2 slots after
        long long const ag = static_cast<long long>(W) * s4;
        long long const base = static_cast<long long>(rank) * s4;
        if (MODE == 1)
        {
            for (int i = start; i < hi; i += stride)
            {
#pragma unroll
                for (int q = 0; q < W; ++q)
                    if (q != rank)
                        P.data[q][off + static_cast<long long>(rank) * s4 + i] = x[static_cast<long long>(q) * s4 + i];
            }
            signal_wait<W>(P, rank, 0, b, epoch, timeoutNs);
            for (int i = start; i < hi; i += stride)
            {
                float4 const acc = sum_slots<W>(own, s4, rank, x, i, base + i);
#pragma unroll
                for (int q = 0; q < W; ++q)
                    if (q != rank)
                        P.data[q][off + ag + static_cast<long long>(rank) * s4 + i] = acc;
                out[base + i] = acc;
            }
            signal_wait<W>(P, rank, 1, b, epoch, timeoutNs);
        }
        else
        {
#pragma unroll 1
            for (int p = 1; p < W; ++p)
            {
                int const q = (rank + 1 + (p - 1 + b) % (W - 1)) % W;
                float4* dst = P.data[q] + off + static_cast<long long>(rank) * s4;
                float4 const* src = x + static_cast<long long>(q) * s4;
                for (int i = start; i < hi; i += stride)
                    dst[i] = src[i];
                __syncthreads();
                if (threadIdx.x == 0)
                    ipc_proto::signal(flag_at(P.flags[q], 0, b, rank), epoch);
            }
            wait_all<W>(P, rank, 0, b, epoch, timeoutNs);
            for (int i = start; i < hi; i += stride)
                out[base + i] = sum_slots<W>(own, s4, rank, x, i, base + i);
            __syncthreads();
#pragma unroll 1
            for (int p = 1; p < W; ++p)
            {
                int const q = (rank + 1 + (p - 1 + b) % (W - 1)) % W;
                float4* dst = P.data[q] + off + ag + static_cast<long long>(rank) * s4;
                for (int i = start; i < hi; i += stride)
                    dst[i] = out[base + i];
                __syncthreads();
                if (threadIdx.x == 0)
                    ipc_proto::signal(flag_at(P.flags[q], 1, b, rank), epoch);
            }
            wait_all<W>(P, rank, 1, b, epoch, timeoutNs);
        }
#pragma unroll
        for (int q = 0; q < W; ++q)
        {
            if (q == rank)
                continue;
            for (int i = start; i < hi; i += stride)
                out[static_cast<long long>(q) * s4 + i] = __ldcg(own + ag + static_cast<long long>(q) * s4 + i);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        cnt[b] = epoch;
}

__global__ void fill_u32(uint32_t* p, long long n, uint32_t v)
{
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        p[i] = v;
}

Ptrs makePtrs(F32Workspace const& ws)
{
    Ptrs P{};
    for (int q = 0; q < ws.world; ++q)
    {
        P.flags[q] = reinterpret_cast<uint32_t*>(ws.slabs[q]);
        P.data[q] = reinterpret_cast<float4*>(ws.slabs[q] + kF32FlagsBytes);
    }
    return P;
}

template <int W>
void launchW(F32Workspace const& ws, float4 const* xp, float4* op, int n4, int32_t mode, bool pdl,
    bool triggerEarly, cudaStream_t stream)
{
    Ptrs const P = makePtrs(ws);
    dim3 const grid(ws.blocks), block(ws.threads);
    unsigned long long const t = ws.timeoutNs;
    cudaError_t err;
    if (mode == 0)
        err = ipc_proto::launch(ar_kernel<W, 0>, grid, block, stream, pdl, P, xp, op, ws.cnt, ws.rank, n4,
            static_cast<long long>(ws.region4), t, triggerEarly);
    else if (mode == 1)
        err = ipc_proto::launch(ar_kernel<W, 1>, grid, block, stream, pdl, P, xp, op, ws.cnt, ws.rank, n4,
            static_cast<long long>(ws.region4), t, triggerEarly);
    else
        err = ipc_proto::launch(ar_kernel<W, 2>, grid, block, stream, pdl, P, xp, op, ws.cnt, ws.rank, n4,
            static_cast<long long>(ws.region4), t, triggerEarly);
    TLLM_CUDA_CHECK(err);
}

template <int W>
void preloadW()
{
    cudaFuncAttributes a;
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, ar_kernel<W, 0>));
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, ar_kernel<W, 1>));
    TLLM_CUDA_CHECK(cudaFuncGetAttributes(&a, ar_kernel<W, 2>));
}

} // namespace

// ---- slabs ----------------------------------------------------------------------------------------------------

void* slabAlloc(int64_t bytes)
{
    TLLM_CHECK_WITH_INFO(bytes > 0, "ipc_comm: slab bytes %ld", static_cast<long>(bytes));
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&p, bytes));
    TLLM_CUDA_CHECK(cudaMemset(p, 0, bytes));
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    return p;
}

void slabFree(void* ptr)
{
    if (ptr != nullptr)
        TLLM_CUDA_CHECK(cudaFree(ptr));
}

void slabIpcHandle(void* ptr, uint8_t* out)
{
    cudaIpcMemHandle_t h;
    TLLM_CUDA_CHECK(cudaIpcGetMemHandle(&h, ptr));
    memcpy(out, &h, sizeof(h));
}

void* slabIpcOpen(uint8_t const* handle)
{
    cudaIpcMemHandle_t h;
    memcpy(&h, handle, sizeof(h));
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
    return p;
}

void slabIpcClose(void* ptr)
{
    if (ptr != nullptr)
        TLLM_CUDA_CHECK(cudaIpcCloseMemHandle(ptr));
}

uint32_t* counterAlloc(int64_t n)
{
    void* p = nullptr;
    TLLM_CUDA_CHECK(cudaMalloc(&p, n * sizeof(uint32_t)));
    TLLM_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(uint32_t)));
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
    return static_cast<uint32_t*>(p);
}

void counterFree(uint32_t* p)
{
    if (p != nullptr)
        TLLM_CUDA_CHECK(cudaFree(p));
}

// ---- FP32 all-reduce ------------------------------------------------------------------------------------------

void f32Capacity(F32Workspace const& ws, int64_t out[2])
{
    out[0] = ws.region4 * 4 / ws.world; // one-shot: W slots of n
    out[1] = ws.region4 * 4 / 2;        // two-shot: 2 W slots of n / W
}

void invokeAllReduceF32(F32Workspace const& ws, float const* x, float* out, int64_t numel, int32_t mode, bool pdl,
    bool triggerEarly, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(ws.world >= 2 && ws.cnt != nullptr, "ipc_comm f32: workspace not set up");
    TLLM_CHECK_WITH_INFO(mode >= 0 && mode <= 2, "ipc_comm f32: mode %d", mode);
    int64_t cap[2];
    f32Capacity(ws, cap);
    TLLM_CHECK_WITH_INFO(numel > 0 && numel % (4 * ws.world) == 0 && numel <= cap[mode != 0 ? 1 : 0],
        "ipc_comm f32: unsupported numel %ld (mode %d)", static_cast<long>(numel), mode);
    TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0,
        "ipc_comm f32: x / out must be 16-byte aligned");
    int const n4 = static_cast<int>(numel / 4);
    auto const* xp = reinterpret_cast<float4 const*>(x);
    auto* op = reinterpret_cast<float4*>(out);
    switch (ws.world)
    {
    case 2: launchW<2>(ws, xp, op, n4, mode, pdl, triggerEarly, stream); break;
    case 4: launchW<4>(ws, xp, op, n4, mode, pdl, triggerEarly, stream); break;
    case 8: launchW<8>(ws, xp, op, n4, mode, pdl, triggerEarly, stream); break;
    default: TLLM_CHECK_WITH_INFO(false, "ipc_comm f32: world size %d", ws.world);
    }
}

void f32SeedEpoch(F32Workspace const& ws, uint32_t value)
{
    TLLM_CHECK_WITH_INFO(ws.cnt != nullptr, "ipc_comm f32: workspace not set up");
    fill_u32<<<1, 256>>>(ws.cnt, NB_MAX, value);
    fill_u32<<<8, 256>>>(reinterpret_cast<uint32_t*>(ws.slabs[ws.rank]), 2LL * NB_MAX * MAXR, value);
    TLLM_CUDA_CHECK(cudaGetLastError());
    TLLM_CUDA_CHECK(cudaDeviceSynchronize());
}

void preloadF32Kernels(int32_t world)
{
    switch (world)
    {
    case 2: preloadW<2>(); break;
    case 4: preloadW<4>(); break;
    case 8: preloadW<8>(); break;
    default: TLLM_CHECK_WITH_INFO(false, "ipc_comm f32: world size %d", world);
    }
}

} // namespace kernels::ipc_comm

TRTLLM_MV2_NAMESPACE_END
