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

// Per-step placement of the selected experts over the owners and the online replicas
// (ops/moe/online_replica_assign.py, kernels/replicated_experts/online_replicas.py).
//
// TEP8: rank r owns experts [32 r, 32 r + 32) (the built-in order, never moved). Each expert
// may have one replica, on another rank, in one of that rank's R replica slots; the layer's
// table (identical on every rank) says where: table[e] = -1 (no replica) or
// (holder << 8) | slot. A step's selected expert then runs on its owner or its holder, and
// this kernel picks which, minimizing the busiest rank's count of distinct experts:
//
//  1. census: the selected experts (a 256-bin count of the step's ids);
//  2. T* = max over nonempty rank subsets U of ceil(N(U) / |U|), N(U) = selected experts
//     whose holders all lie in U (Hall's condition for this transportation problem: the
//     exact optimum; U = all ranks gives ceil(D / 8));
//  3. a start: owner-only experts on their owner; then in rounds, every owner's next two-holder
//     expert (id order) on its holder when the holder's load at the round's start is below the
//     owner's (ties: the owner);
//  4. repair: while a rank is above T*, push along a shortest path of the 8-rank residual
//     graph (edge g -> h while an expert on g may run on h) from a rank above T* to one
//     below it, by the path's bottleneck (level-synchronous bit-mask BFS in registers; a node's
//     predecessor is the lowest-index frontier node reaching it, the target the lowest-index
//     rank below T* of the first level that reaches one; bounded by MAX_AUG -- T* is always
//     reachable, so the bound only guards the kernel's run time);
//  5. which experts of a rank pair move: the pair's experts of each owner stay on it up to
//     the count the flow leaves there, lowest ids first;
//  6. opt-in tile pricing (cost_a > 0, ring_buddy_assign's TILE_PLACEMENT costs): an expert costs
//     cost_a + cost_b * (tiles - 1) at the call's token tile; while moving one two-holder expert off the
//     costliest rank (lowest index on ties) to its other holder lowers that rank's cost below its old
//     cost without raising the other above it, the move with the lowest resulting pair maximum (lowest
//     id on ties) is made, at most kMaxCostMoves times.
//
// Every step is an integer function of the step's ids and the table, so every rank derives
// the same placement and each (token, slot) runs on exactly one rank. The output ids address
// this rank's stack [own 32 | R replica slots]: own expert e -> e - 32 r, replica slot k ->
// 32 + k, anything else -> an id in [window, 256) (outside a local_expert_offset = 0,
// local_num_experts = window call). With a meta tile the kernel also writes the routing
// tables of TRT-LLM's prerouted expert op for that window (e2p, p2t, c2b, c2m, nnc, tnp),
// as ring_buddy_assign's META program does for the ring-buddy window. With counts it adds
// one to counts[e] for every selected expert (the controller's statistics).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include "place_online.cuh"

namespace
{

constexpr int kExperts = 256;
constexpr int kRanks = 8;
constexpr int kBlock = 32;
constexpr int kTopK = 8;
constexpr int kThreads = 256;
constexpr int kMaxWindow = 64;
constexpr int kMaxAug = 64;
constexpr int kMaxCostMoves = 16;
// Slots per thread: a call has at most 2048 slots (256 rows of top-8), each thread keeps its slots in registers.
constexpr int kMaxPerThread = 8;
// stats: [0, 8) loads with every expert on its owner, [8, 16) loads placed, 16 T*, 17 augmenting
// paths, 18 distinct experts, 19 the busiest placed load.
constexpr int kStats = 20;

__global__ void __launch_bounds__(kThreads) assignKernel(int const* __restrict__ selected,
    float const* __restrict__ weights, int const* __restrict__ table, int* __restrict__ counts,
    int* __restrict__ localIds, __nv_bfloat16* __restrict__ weightsBf16, int* __restrict__ stats, int* __restrict__ e2p,
    int* __restrict__ p2t, int* __restrict__ c2b, int* __restrict__ c2m, int* __restrict__ nnc, int* __restrict__ tnp,
    int numSlots, int rank, int window, int tile, int split, int member, int costA, int costB, bool trigger)
{
    __shared__ int cnt[kExperts];
    __shared__ int tableS[kExperts]; // the table, staged before the dependency wait
    __shared__ short dest[kExperts];
    __shared__ short lid[kExperts];  // every selected expert's id in this rank's stack id space
    __shared__ int stLoad[kRanks];
    __shared__ int placed[kRanks];
    __shared__ int warpMine[kRanks];
    __shared__ int costS[kRanks]; // tile pricing: per-rank cost of the placed experts
    __shared__ int wS[kExperts];  // and each present expert's cost
    __shared__ int tStar;
    __shared__ int augs;
    __shared__ int lcnt[kMaxWindow + 1];
    __shared__ int ctaOff[kMaxWindow + 1];
    __shared__ int pos[kMaxWindow + 1];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;

    // The table and the shared state before the dependency wait: the host writes the table between forwards,
    // long before the kernel this one may overlap (PDL) started.
    int const entry = table[tid];
    tableS[tid] = entry;
    cnt[tid] = 0;
    if (tid < kRanks)
    {
        costS[tid] = 0;
    }
    if (tid <= kMaxWindow)
    {
        lcnt[tid] = 0;
        pos[tid] = 0;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    int gs[kMaxPerThread];
    float ws[kMaxPerThread];
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        int const s = tid + k * kThreads;
        gs[k] = s < numSlots ? selected[s] : -1;
        ws[k] = s < numSlots ? weights[s] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        if (gs[k] >= 0 && gs[k] < kExperts)
        {
            atomicAdd(&cnt[gs[k]], 1); // slots per expert (the prerouted tables reuse them)
        }
    }
    __syncthreads();

    int const e = tid;
    bool const present = cnt[e] > 0;
    if (counts != nullptr && present)
    {
        atomicAdd(&counts[e], 1); // fire and forget
    }
    // Steps 2-5 in warp 0 (place_online.cuh, shared with the fused routing tail); lane l holds experts l + 32 q.
    if (warp == 0)
    {
        int c[8];
        int loc[8];
#pragma unroll
        for (int q = 0; q < 8; ++q)
        {
            c[q] = cnt[q * kBlock + lane];
        }
        int const ts = place_online(c, tableS, rank, window, loc, &stLoad[lane & 7], &placed[lane & 7], split, member,
            costA > 0 ? dest : nullptr);
#pragma unroll
        for (int q = 0; q < 8; ++q)
        {
            lid[q * kBlock + lane] = static_cast<short>(loc[q]);
            if (loc[q] < window)
            {
                lcnt[loc[q]] = c[q];
            }
        }
        if (lane == 0)
        {
            tStar = ts >> 8;
            augs = ts & 0xff;
        }
    }
    __syncthreads();
    if (costA > 0)
    {
        // Step 6 (opt-in tile pricing): single two-holder moves off the costliest rank while they lower it.
        int holder = entry < 0 ? -1 : ((entry >> 8) & 0xff);
        if (holder == warp || holder >= kRanks)
        {
            holder = -1;
        }
        short d = dest[e];
        int const tiles = (cnt[e] + tile - 1) >> (__ffs(tile) - 1);
        int const w = present ? costA + costB * (tiles - 1) : 0;
        wS[e] = w;
        if (present)
        {
            atomicAdd(&costS[d], w);
        }
        if (e < kMaxWindow + 1)
        {
            lcnt[e] = 0;
        }
        __syncthreads();
        if (warp == 0)
        {
            for (int it = 0; it < kMaxCostMoves; ++it)
            {
                // the costliest rank, lowest index on ties
                int const top
                    = __reduce_max_sync(0xffffffffu, lane < kRanks ? (costS[lane] << 3) | (kRanks - 1 - lane) : -1);
                int const m = kRanks - 1 - (top & 7);
                int const cm = top >> 3;
                unsigned best = 0xffffffffu;
#pragma unroll
                for (int j = 0; j < kExperts / 32; ++j)
                {
                    int const x = j * 32 + lane;
                    int const ex = tableS[x];
                    int hx = ex < 0 ? -1 : ((ex >> 8) & 0xff);
                    if (hx == j || hx >= kRanks)
                    {
                        hx = -1;
                    }
                    if (hx >= 0 && dest[x] == m)
                    {
                        int const o = j == m ? hx : j;
                        int const wx = wS[x];
                        int const v = max(cm - wx, costS[o] + wx);
                        if (v < cm)
                        {
                            best = min(best, (static_cast<unsigned>(v) << 8) | static_cast<unsigned>(x));
                        }
                    }
                }
                best = __reduce_min_sync(0xffffffffu, best);
                if (best == 0xffffffffu)
                {
                    break;
                }
                if (lane == 0)
                {
                    int const x = static_cast<int>(best & 0xffu);
                    int const ex = tableS[x];
                    int const o = (x >> 5) == m ? ((ex >> 8) & 0xff) : (x >> 5);
                    int const wx = wS[x];
                    dest[x] = static_cast<short>(o);
                    costS[m] -= wx;
                    costS[o] += wx;
                    placed[m] -= 1;
                    placed[o] += 1;
                }
                __syncwarp();
            }
        }
        __syncthreads();
        // This rank's experts again (EP16: dealt in id order).
        d = dest[e];
        bool const placedHere = d == rank;
        unsigned const hereMask = __ballot_sync(0xffffffffu, placedHere);
        if (lane == 0)
        {
            warpMine[warp] = __popc(hereMask);
        }
        __syncthreads();
        int before = 0;
#pragma unroll
        for (int w = 0; w < kRanks; ++w)
        {
            before += w < warp ? warpMine[w] : 0;
        }
        int const k = before + __popc(hereMask & ((1u << lane) - 1u));
        bool const runs = placedHere && (split <= 1 || k % split == member);
        int const here = warp == rank ? lane : kBlock + (entry & 0xff);
        lid[e] = static_cast<short>(runs ? here : window + e % (kExperts - window));
        if (runs)
        {
            lcnt[here] = cnt[e];
        }
        __syncthreads();
    }

    // The step's ids in this rank's stack id space.
    int ls[kMaxPerThread];
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        int const s = tid + k * kThreads;
        int const g = gs[k];
        int const local = (g >= 0 && g < kExperts) ? lid[g] : window;
        ls[k] = local;
        if (s < numSlots)
        {
            localIds[s] = local;
            weightsBf16[s] = __float2bfloat16(ws[k]);
        }
    }

    if (e2p != nullptr)
    {
        // The prerouted op's routing tables for the window, tile-token tiles: counts per local expert (filled
        // with the ids), a slot's position within its expert by arrival (atomics), CTA tables by local expert.
        int const tileShift = __ffs(tile) - 1;
        if (warp == 0)
        {
            // CTA offsets: an exclusive scan of the local experts' tile counts (two local experts per lane).
            int const t0 = lane < window ? (lcnt[lane] + tile - 1) >> tileShift : 0;
            int const t1 = lane + 32 < window ? (lcnt[lane + 32] + tile - 1) >> tileShift : 0;
            int s0 = t0;
            int s1 = t1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const a0 = __shfl_up_sync(0xffffffffu, s0, off);
                int const a1 = __shfl_up_sync(0xffffffffu, s1, off);
                if (lane >= off)
                {
                    s0 += a0;
                    s1 += a1;
                }
            }
            int const total0 = __shfl_sync(0xffffffffu, s0, 31);
            ctaOff[lane] = s0 - t0;
            ctaOff[lane + 32] = total0 + s1 - t1;
            if (lane == 31)
            {
                *nnc = total0 + s1;
                *tnp = (total0 + s1) * tile;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kMaxPerThread; ++k)
        {
            int const s = tid + k * kThreads;
            if (s < numSlots)
            {
                int const l = ls[k];
                int p = -1;
                if (l < window)
                {
                    p = ctaOff[l] * tile + atomicAdd(&pos[l], 1);
                    p2t[p] = s / kTopK;
                }
                e2p[s] = p;
            }
        }
        if (tid < window)
        {
            int const tiles = (lcnt[tid] + tile - 1) >> tileShift;
            int const end = ctaOff[tid] * tile + lcnt[tid];
            for (int k = 0; k < tiles; ++k)
            {
                int const cta = ctaOff[tid] + k;
                c2b[cta] = tid;
                c2m[cta] = min((cta + 1) * tile, end);
            }
        }
    }

    if (tid < kRanks)
    {
        stats[tid] = stLoad[tid];
        stats[kRanks + tid] = placed[tid];
    }
    if (tid == 0)
    {
        int d = 0;
        int busiest = 0;
        for (int g = 0; g < kRanks; ++g)
        {
            d += placed[g];
            busiest = max(busiest, placed[g]);
        }
        stats[16] = tStar;
        stats[17] = augs;
        stats[18] = d;
        stats[19] = busiest;
    }
    if (trigger)
    {
        __threadfence();
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

void checkInt32(at::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(), name,
        " must be a contiguous int32 CUDA tensor");
}

void assign(at::Tensor const& selected, at::Tensor const& weights, at::Tensor const& table,
    c10::optional<at::Tensor> const& counts, at::Tensor& localIds, at::Tensor& weightsBf16, at::Tensor& stats,
    c10::optional<at::Tensor> const& e2p, c10::optional<at::Tensor> const& p2t, c10::optional<at::Tensor> const& c2b,
    c10::optional<at::Tensor> const& c2m, c10::optional<at::Tensor> const& nnc, c10::optional<at::Tensor> const& tnp,
    int64_t rank, int64_t window, int64_t tile, int64_t split, int64_t member, int64_t costA, int64_t costB, bool pdl,
    bool trigger)
{
    checkInt32(selected, "selected");
    checkInt32(table, "table");
    checkInt32(localIds, "local_ids");
    checkInt32(stats, "stats");
    TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat && weights.is_contiguous(),
        "weights must be contiguous float32");
    TORCH_CHECK(weightsBf16.is_cuda() && weightsBf16.scalar_type() == at::kBFloat16 && weightsBf16.is_contiguous(),
        "weights_bf16 must be contiguous bfloat16");
    TORCH_CHECK(table.numel() == kExperts, "the table holds one word per expert");
    TORCH_CHECK(stats.numel() >= kStats, "stats needs ", kStats, " words");
    TORCH_CHECK(window > kBlock && window <= kMaxWindow, "the window is 32 own experts plus 1..32 replica slots");
    TORCH_CHECK(rank >= 0 && rank < kRanks, "rank in [0, 8)");
    TORCH_CHECK(split >= 1 && (split & (split - 1)) == 0 && member >= 0 && member < split,
        "split a power of two, member in [0, split)");
    TORCH_CHECK(costA >= 0 && costB >= 0 && costA < (1 << 12) && costB < (1 << 12), "tile costs in [0, 4096)");
    TORCH_CHECK(
        costA == 0 || tile == 8 || tile == 16 || tile == 32 || tile == 64, "tile pricing needs a tile of 8..64");
    int64_t const numSlots = selected.numel();
    TORCH_CHECK(numSlots <= kThreads * kMaxPerThread, "at most ", kThreads * kMaxPerThread, " slots (256 rows)");
    TORCH_CHECK(weights.numel() == numSlots && localIds.numel() == numSlots && weightsBf16.numel() == numSlots,
        "one slot shape");
    int* countsPtr = nullptr;
    if (counts.has_value())
    {
        checkInt32(*counts, "counts");
        TORCH_CHECK(counts->numel() == kExperts, "one count per expert");
        countsPtr = counts->data_ptr<int>();
    }
    bool const meta = e2p.has_value();
    int* metaPtr[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    if (meta)
    {
        TORCH_CHECK(p2t.has_value() && c2b.has_value() && c2m.has_value() && nnc.has_value() && tnp.has_value(),
            "the routing tables come together");
        TORCH_CHECK(tile == 8 || tile == 16 || tile == 32 || tile == 64, "tiles of 8..64 tokens");
        at::Tensor const* tensors[6] = {&*e2p, &*p2t, &*c2b, &*c2m, &*nnc, &*tnp};
        char const* names[6] = {"e2p", "p2t", "c2b", "c2m", "nnc", "tnp"};
        for (int k = 0; k < 6; ++k)
        {
            checkInt32(*tensors[k], names[k]);
            metaPtr[k] = tensors[k]->data_ptr<int>();
        }
        TORCH_CHECK(e2p->numel() == numSlots, "e2p holds one entry per slot");
    }
    if (numSlots == 0)
    {
        return;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = 0;
    config.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.attrs = attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, assignKernel, selected.data_ptr<int>(), weights.data_ptr<float>(),
        table.data_ptr<int>(), countsPtr, localIds.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(weightsBf16.data_ptr<at::BFloat16>()), stats.data_ptr<int>(), metaPtr[0],
        metaPtr[1], metaPtr[2], metaPtr[3], metaPtr[4], metaPtr[5], static_cast<int>(numSlots), static_cast<int>(rank),
        static_cast<int>(window), static_cast<int>(tile), static_cast<int>(split), static_cast<int>(member),
        static_cast<int>(costA), static_cast<int>(costB), trigger && meta));
}

} // namespace

TORCH_LIBRARY(musespark_open_online_replicas, m)
{
    m.def(
        "assign(Tensor selected, Tensor weights, Tensor table, Tensor(a!)? counts, Tensor(b!) local_ids, "
        "Tensor(c!) weights_bf16, Tensor(d!) stats, Tensor(e!)? e2p, Tensor(f!)? p2t, Tensor(g!)? c2b, "
        "Tensor(h!)? c2m, Tensor(i!)? nnc, Tensor(j!)? tnp, int rank, int window, int tile, int split, int member, "
        "int cost_a, int cost_b, bool pdl, bool trigger) -> ()");
}

TORCH_LIBRARY_IMPL(musespark_open_online_replicas, CUDA, m)
{
    m.impl("assign", &assign);
}
