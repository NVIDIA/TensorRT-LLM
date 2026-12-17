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

// NATIVE_ADD_RMSNORM (bitwise vs the served kernels): see addRmsNormSm107.h. The sum of squares keeps
// FlashInfer's FusedAddRMSNormKernel order for H 6144 (64 reference lanes per row; lane l owns vectors l + 64 b,
// b = 0..11; an in-thread fma chain over its 96 values, then a butterfly 1..16 per warp, then warp 0 + warp 1).
// Geometry: a cluster of C CTAs per row; CTA c owns the reference lanes [c L, (c + 1) L), L = 64 / C, and S threads per
// lane split its 12 vector blocks (S > 1 hands the h values to the lane's first thread through shared memory). The
// cross-CTA step of the butterfly goes through distributed shared memory (one cluster barrier).
// DEP_ROUTER_BOUNDARY: each CTA hands its experts' summed fold partials to the cluster's CTA 0 through the same
// barrier; CTA 0 routes the row (routeQuantDevice.cuh) and every thread writes the NVFP4 form of its normalized
// vectors.
// DEP_ROUTER_EMIT: the sums go to every CTA of the cluster, each CTA routes the row (warp 0, before its outputs), and
// the launch also runs the token communication's sends: CTA 0's warp 0 stores the row's tagged words in every rank's
// inbox and every thread stores its E2M1 word and block scale in the planes of the ranks the row's experts live on.
#include "minimax_m3/csrc/m31/addRmsNormSm107.h"
#include "minimax_m3/csrc/m31/routeQuantDevice.cuh"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdlib>
#include <type_traits>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{
namespace cg = cooperative_groups;

constexpr int kH = kAddRmsNormHidden;
constexpr int kVec = 8;
constexpr int kRefLanes = 64;
constexpr int kBlocks = kH / kVec / kRefLanes; // 12 vector blocks per reference lane
constexpr int kKTiles = (kH / 32 + 3) / 4;     // 48 scale words per row
constexpr uint32_t kPrefetchChunk = 16384;     // bytes per cp.async.bulk.prefetch.L2
constexpr int kMaxFoldExperts = 256;           // DEP_ROUTER_FOLD: the widest router a launch serves
// DEP_ROUTER_FOLD_ILP: the most fold partials a thread loads before it adds them (every launch cell of a router of
// up to 128 experts: 4 at the 4-CTA cluster, 4 at the 2-CTA cluster, 12 at one CTA per row).
constexpr int kFoldIlpLoads = 12;

// NORM_L2PF: CTA `issuer` of `issuers` pulls its 4 KiB-rounded share of [base, base + bytes) into L2, its
// threads striding over 16 KiB chunks (the prototype's split).
__device__ __forceinline__ void prefetchL2Slice(
    char const* base, uint64_t bytes, int issuer, int issuers, int tid, int threads)
{
    if (base == nullptr || bytes == 0)
    {
        return;
    }
    uint64_t const per = (bytes / issuers + 4095) & ~uint64_t(4095);
    uint64_t const beg = per * issuer;
    uint64_t const end = beg + per < bytes ? beg + per : bytes;
    for (uint64_t off = beg + uint64_t(tid) * kPrefetchChunk; off < end; off += uint64_t(threads) * kPrefetchChunk)
    {
        uint32_t const size = static_cast<uint32_t>((end - off) < kPrefetchChunk ? (end - off) : kPrefetchChunk) & ~15u;
        if (size != 0)
        {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + off), "r"(size) : "memory");
        }
    }
}

__device__ __forceinline__ float rsqrtApprox(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcpApproxFtz(float x)
{
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float divFull(float a, float b)
{
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

//! NORM_SUM_MBAR: st.async of one float into CTA `rank`'s copy of `dst`, completing 4 bytes on that CTA's `mbar`.
__device__ __forceinline__ void stAsyncCluster(float* dst, float value, uint64_t* mbar, int rank)
{
    uint32_t const d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t const m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t rd, rm;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(d), "r"(rank));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(m), "r"(rank));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(rd),
                 "r"(__float_as_uint(value)), "r"(rm)
                 : "memory");
}

//! NORM_SUM_MBAR: wait for phase 0 of this CTA's `mbar` (every expected transaction landed), acquiring at cluster
//! scope.
__device__ __forceinline__ void waitMbarCluster(uint64_t* mbar)
{
    uint32_t const m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n\t.reg .pred p;\n"
        "WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(m)
        : "memory");
}

//! A tagged word of the fenceless exchange: a relaxed system-scope 64-bit store (its reader polls the slot).
__device__ __forceinline__ void storeWord(uint64_t* address, uint64_t word)
{
    asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(address), "l"(word) : "memory");
}

template <typename T>
__device__ __forceinline__ T* peerAddress(T* local, int64_t offset)
{
    return reinterpret_cast<T*>(reinterpret_cast<char*>(local) + offset);
}

//! The emit operand of a launch without DEP_ROUTER_EMIT.
struct NoEmit
{
};

__device__ __forceinline__ uint32_t ue8m0Rp(float x)
{
    uint32_t r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1100)                                        \
    && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    asm("{\n\t.reg .b16 t;\n\tcvt.rp.satfinite.ue8m0x2.f32 t, 0f00000000, %1;\n\tcvt.u32.u16 %0, t;\n\t}\n"
        : "=r"(r)
        : "f"(x));
#else
    r = 0u;
    __trap(); // the host dispatches the MXFP8 forms only to sm_107a / sm_10xf builds
#endif
    return r & 0xFFu;
}

__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi)
{
    uint32_t r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\n\tcvt.u32.u16 %0, t;\n\t}\n"
        : "=r"(r)
        : "f"(hi), "f"(lo));
#else
    r = 0u;
    __trap();
#endif
    return r;
}

__device__ __forceinline__ void unpack(uint4 u, float f[8])
{
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        f[2 * i] = __low2float(p[i]);
        f[2 * i + 1] = __high2float(p[i]);
    }
}

__device__ __forceinline__ uint4 pack(float const f[8])
{
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        p[i] = __halves2bfloat162(__float2bfloat16_rn(f[2 * i]), __float2bfloat16_rn(f[2 * i + 1]));
    return u;
}

//! The in-thread sum of squares over the lane's 96 values in vector-block order (value e of block b = index 8 b + e):
//! FlashInfer's fma chain.
__device__ __forceinline__ float laneSumSq(float const (&x)[kBlocks * kVec])
{
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kBlocks * kVec; ++i)
        acc = __fmaf_rn(x[i], x[i], acc);
    return acc;
}

//! The MXFP8 form of one 8-element vector (vector v of row): mxfp8_rows.store_mxfp8_vector. Every lane of the warp
//! calls it for its vector of the same block slot.
__device__ __forceinline__ void storeMxfp8Vector(
    float const x[8], uint64_t* q, uint32_t* sfWords, int64_t row, int v, float rcp448, int lane)
{
    float amax = fabsf(x[0]);
#pragma unroll
    for (int j = 1; j < 8; ++j)
        amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
    for (int step = 0; step < 2; ++step)
        amax = fmaxf(__shfl_xor_sync(0xFFFFFFFFu, amax, 1 << step), amax);
    uint32_t const scale = ue8m0Rp(__fmul_rn(amax, rcp448));
    float const outScale = scale != 0u ? rcpApproxFtz(__uint_as_float(scale << 23)) : 0.0f;
    uint32_t const w0 = e4m3x2(__fmul_rn(x[0], outScale), __fmul_rn(x[1], outScale))
        | (e4m3x2(__fmul_rn(x[2], outScale), __fmul_rn(x[3], outScale)) << 16);
    uint32_t const w1 = e4m3x2(__fmul_rn(x[4], outScale), __fmul_rn(x[5], outScale))
        | (e4m3x2(__fmul_rn(x[6], outScale), __fmul_rn(x[7], outScale)) << 16);
    q[row * (kH / kVec) + v] = (static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0);
    uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, scale, 4);
    uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, scale, 8);
    uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, scale, 12);
    if ((lane & 15) == 0)
    {
        int const kTile = v / 16;
        int64_t const word = (row / 128) * (kKTiles * 128) + kTile * 128 + (row % 32) * 4 + (row % 128) / 32;
        sfWords[word] = scale | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

//! DEP_ROUTER_FOLD_ILP: the group sum of one thread (values j = g, g + G, ... < count of expert e of a row), its N
//! loads all in flight before its first add, then the adds in j order. Value j sits at split j / terms, term j % terms;
//! the next value's offset steps by G / terms splits and G % terms terms, with one carry when the term wraps.
template <int N>
__device__ __forceinline__ float foldGroupSum(
    AddRmsNormFold const& fold, int numRows, int64_t row, int e, int g, int groups, int count)
{
    int const width = fold.terms * fold.experts;
    int64_t const splitStride = static_cast<int64_t>(numRows) * width;
    int const tStep = groups % fold.terms;
    int64_t const step = (groups / fold.terms) * splitStride + tStep * fold.experts;
    int64_t const wrap = splitStride - static_cast<int64_t>(fold.terms) * fold.experts;
    int t = g % fold.terms;
    int64_t offset = (g / fold.terms) * splitStride + row * width + t * fold.experts + e;
    float v[N];
#pragma unroll
    for (int n = 0; n < N; ++n)
    {
        v[n] = g + n * groups < count ? fold.partials[offset] : 0.0f;
        offset += step;
        t += tStep;
        if (t >= fold.terms)
        {
            t -= fold.terms;
            offset += wrap;
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int n = 0; n < N; ++n)
    {
        if (g + n * groups < count)
            acc = __fadd_rn(acc, v[n]);
    }
    return acc;
}

//! DEP_ROUTER_BOUNDARY without the emit: the row's top-k ids and weights by warp 0 (-1 / 0 on a pad-mask row, by
//! every thread) from the CTA's scores (kMerge: NORM_TOPK_MERGE's selection, the same ids and weights).
template <int MaxE, bool Fp32W, bool kMerge>
__device__ __forceinline__ void routeRowNoEmit(AddRmsNormFold const& fold, AddRmsNormRouteQuant const& rq, int64_t row,
    int tid, int threads, float const* sig, float const* biased)
{
    int32_t* ids = rq.topkIndices + row * rq.indexStride;
    float* weights = rq.topkWeights + row * rq.weightStride;
    if (rq.padMask != nullptr && rq.padMask[row] != 0)
    {
        for (int k = tid; k < rq.topk; k += threads)
        {
            ids[k] = -1;
            weights[k] = 0.F;
        }
    }
    else if (tid < 32)
    {
        auto const warp = cg::tiled_partition<32>(cg::this_thread_block());
        if constexpr (kMerge)
            route_quant::topkWarp0Merge<MaxE, Fp32W>(
                warp, sig, biased, fold.experts, rq.topk, rq.routedScalingFactor, ids, weights);
        else
            route_quant::topkWarp0<MaxE, Fp32W>(
                warp, sig, biased, fold.experts, rq.topk, rq.routedScalingFactor, ids, weights);
    }
}

//! kMerge (NORM_TOPK_MERGE, the route launch without the emit, top-k <= 4): CTA 0's warp 0 routes the row with
//! route_quant::topkWarp0Merge before its normalized rows. A separate instance, so the other launches keep their
//! code.
template <int C, int S, bool kFold, bool kRoute = false, int MaxE = 1, bool Fp32W = false, bool kEmit = false,
    bool kMerge = false, bool kRouteWarp = false, bool kSumMbar = false, bool kEarlyCwait = false>
__global__ void __launch_bounds__(kRefLanes / C * S + (kRouteWarp ? 32 : 0), 1)
    addRmsNormKernel(AddRmsNormParams p, AddRmsNormFold fold, AddRmsNormRouteQuant rq,
        std::conditional_t<kEmit, AddRmsNormEmit, NoEmit> em, bool pdl, bool foldLate)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int L = kRefLanes / C;
    constexpr int T = L * S;
    constexpr int BPS = kBlocks / S; // vector blocks per thread
    static_assert(kBlocks % S == 0, "S must divide 12");
    static_assert(!kRoute || kFold, "the route-quant routes the fold's logits");
    static_assert(!kEmit || kRoute, "the emit sends the route-quant's stage");
    static_assert(!kMerge || (kRoute && !kEmit), "the merge selects the route launch's top-k without the emit");
    static_assert(!kRouteWarp || kMerge, "the route warp routes the merge instance's row");
    static_assert(
        !kSumMbar || (kMerge && C > 1), "the transaction barrier replaces the merge launch's cluster barrier");
    // NORM_SUM_MBAR: the row's lane sums (and, in CTA 0, the experts' fold sums) arrive as st.async transactions on
    // one mbarrier per CTA instead of a cluster barrier.
    __shared__ __align__(8) uint64_t sMbar;
    static_assert(L % 2 == 0, "an NVFP4 block's two vectors sit on adjacent lanes");
    __shared__ __align__(16) float sH[S > 1 ? kBlocks * L * kVec : 1];
    __shared__ float sPart[C > 1 ? C : 2];
    // DEP_ROUTER_FOLD: per-group partial sums (at most T or kMaxFoldExperts / C floats) and the experts' sums.
    __shared__ float sFoldPart[kFold ? (T > kMaxFoldExperts / C ? T : kMaxFoldExperts / C) : 1];
    __shared__ float sFold[kFold ? kMaxFoldExperts / C : 1];
    // DEP_ROUTER_BOUNDARY (CTA 0): every expert's summed partials, then its sigmoid score and its biased score.
    __shared__ float sSum[kRoute ? MaxE : 1];
    __shared__ float sSig[kRoute ? MaxE : 1];
    __shared__ float sBiased[kRoute ? MaxE : 1];
    // DEP_ROUTER_EMIT (every CTA): the row's top-k ids and weights.
    __shared__ int32_t sIds[kEmit ? 32 : 1];
    __shared__ float sWeights[kEmit ? 32 : 1];
    int const tid = threadIdx.x;
    int const s = tid / L, l = tid % L, lane = tid & 31;
    int const c = C > 1 ? static_cast<int>(cg::this_cluster().block_rank()) : 0;
    int64_t const row = blockIdx.y;
    int const refLane = c * L + l;
    // NORM_ROUTE_WARP: one more warp (threads T..T+31) that owns no vectors; in CTA 0 it routes the row while the
    // row's threads write their normalized vectors (it only joins the block and cluster barriers elsewhere).
    bool const rowThread = !kRouteWarp || tid < T;
    // DEP_ROUTER_BOUNDARY: the bias of the experts this thread scores (CTA 0) and the NVFP4 global scale are weights,
    // loaded first so their latency overlaps the work before the PDL wait.
    constexpr int kScored = kRoute ? (MaxE + T - 1) / T : 1;
    [[maybe_unused]] float biasReg[kScored];
    [[maybe_unused]] float sfScale = 0.0f;
    if constexpr (kRoute)
    {
        if ((kEmit || c == 0) && rowThread)
        {
#pragma unroll
            for (int k = 0; k < kScored; ++k)
                biasReg[k] = tid + k * T < fold.experts ? rq.bias[tid + k * T] : 0.0f;
        }
        sfScale = rq.globalScale[0];
        if constexpr (kSumMbar)
        {
            if (tid == 0)
            {
                // Expect the C lane sums (and in CTA 0 every expert's fold sum), before any peer may send them: the
                // initialization is released to the cluster by the arrive below.
                uint32_t const mb = static_cast<uint32_t>(__cvta_generic_to_shared(&sMbar));
                uint32_t const bytes = 4u * static_cast<uint32_t>(C + (c == 0 ? fold.experts : 0));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
                asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(bytes) : "memory");
            }
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        }
        // The CTAs hand CTA 0 their sums before the PDL wait, once all of them have started.
        else if constexpr (C > 1)
            asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    if ((p.prefetch0Bytes != 0 || p.prefetch1Bytes != 0) && rowThread)
    {
        int const cta = static_cast<int>(row) * C + c;
        int const ctas = p.numRows * C;
        prefetchL2Slice(p.prefetch0, p.prefetch0Bytes, cta, ctas, tid, T);
        prefetchL2Slice(p.prefetch1, p.prefetch1Bytes, cta, ctas, tid, T);
    }

    // NORM_RES_L2PF: each thread pulls its own residual vectors into L2 before the PDL wait. The residual comes from
    // work that completed long before this launch (it is not the PDL predecessor's output), and a prefetch to L2 never
    // changes what a later load reads (L2 is the point of coherence), so this only shortens the load after the wait.
    if (p.residual != nullptr && rowThread)
    {
        char const* resBase = reinterpret_cast<char const*>(p.residual + row * kH);
#pragma unroll
        for (int i = 0; i < BPS; ++i)
        {
            int const v = refLane + kRefLanes * (s * BPS + i);
            asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(resBase + v * kVec * 2) : "memory");
        }
    }
    uint4 wv[BPS];
#pragma unroll
    for (int i = 0; i < BPS; ++i)
        wv[i] = rowThread ? *reinterpret_cast<uint4 const*>(p.weight + (refLane + kRefLanes * (s * BPS + i)) * kVec)
                          : uint4{};
    // DEP_ROUTER_FOLD: the partials come from work this launch fully depends on (the fold GEMM's stream is joined
    // before the launch; never a PDL predecessor). CTA c of the row's cluster owns experts [c * per, (c + 1) * per);
    // its threads split each expert's splits x terms values into G strided groups (value j to group j % G), then thread
    // e adds the groups in order: a fixed order. Stage 1 sums the groups, stage 2 the experts. They run before the PDL
    // wait, or with DEP_ROUTER_FOLD_LATE after it: stage 1's loads beside the row's own loads, stage 2 behind the
    // block barrier that publishes the row's values (the same sums in the same order either way).
    int const per = kFold ? (fold.experts + C - 1) / C : 1;
    int const groups = per >= T ? 1 : T / per;
    [[maybe_unused]] auto const foldStage1 = [&]()
    {
        int const count = fold.splits * fold.terms;
        int const width = fold.terms * fold.experts;
        for (int i = tid; i < per * groups; i += T)
        {
            int const e = c * per + i % per, g = i / per;
            float acc = 0.0f;
            // DEP_ROUTER_FOLD_ILP (foldGroupSum): 4 loads cover the cluster cells of a router of up to 128 experts.
            if (e < fold.experts && count <= groups * 4)
                acc = foldGroupSum<4>(fold, p.numRows, row, e, g, groups, count);
            else if (e < fold.experts && count <= groups * kFoldIlpLoads)
                acc = foldGroupSum<kFoldIlpLoads>(fold, p.numRows, row, e, g, groups, count);
            else if (e < fold.experts)
                for (int j = g; j < count; j += groups)
                {
                    int const k = j / fold.terms, t = j % fold.terms;
                    acc = __fadd_rn(
                        acc, fold.partials[(static_cast<int64_t>(k) * p.numRows + row) * width + t * fold.experts + e]);
                }
            sFoldPart[i] = acc;
        }
    };
    [[maybe_unused]] auto const foldStage2 = [&]()
    {
        if constexpr (kRoute && C > 1 && !kEarlyCwait)
        {
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        }
        for (int e = tid; e < per; e += T)
        {
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g)
                acc = __fadd_rn(acc, sFoldPart[g * per + e]);
            sFold[e] = acc;
            if constexpr (kRoute)
            {
                // DEP_ROUTER_BOUNDARY: CTA 0 routes the row; the sum-of-squares barrier below publishes this store.
                if (c * per + e < fold.experts)
                {
                    if constexpr (kSumMbar)
                        stAsyncCluster(&sSum[c * per + e], acc, &sMbar, 0);
                    else if constexpr (C > 1)
                    {
                        // DEP_ROUTER_EMIT: every CTA of the cluster routes the row.
#pragma unroll
                        for (int r = 0; r < (kEmit ? C : 1); ++r)
                            *cg::this_cluster().map_shared_rank(&sSum[c * per + e], r) = acc;
                    }
                    else
                        sSum[e] = acc;
                }
            }
        }
    };
    // NORM_EARLY_CWAIT: the cluster wait that pairs with the arrive above, before the PDL wait (the CTAs of the cluster
    // arrive as they start, so it completes inside the pre-wait window) instead of in fold stage 2 after it.
    if constexpr (kEarlyCwait && kRoute && C > 1)
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if constexpr (kFold)
    {
        if (!foldLate)
        {
            foldStage1();
            __syncthreads();
            foldStage2();
        }
    }
    if (pdl)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (p.triggerAt == 0)
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if constexpr (kRoute)
    {
    }
    __nv_bfloat16* inRow = p.input + row * kH;
    // RMSNORM_MXFP8: no residual (h = input) and the normalized rows to `out`; input is only read.
    bool const hasRes = p.residual != nullptr;
    __nv_bfloat16* resRow = hasRes ? p.residual + row * kH : nullptr;
    __nv_bfloat16* outRow = hasRes ? inRow : p.out + row * kH;
    uint4 iv[BPS], rv[BPS];
#pragma unroll
    for (int i = 0; i < BPS; ++i)
    {
        int const v = refLane + kRefLanes * (s * BPS + i);
        iv[i] = rowThread ? *reinterpret_cast<uint4 const*>(inRow + v * kVec) : uint4{};
        if (hasRes)
            rv[i] = rowThread ? *reinterpret_cast<uint4 const*>(resRow + v * kVec) : uint4{};
    }
    if constexpr (kFold)
    {
        // DEP_ROUTER_FOLD_LATE: stage 1's loads in flight with the row's.
        if (foldLate)
            foldStage1();
    }
    float h[BPS][kVec];
#pragma unroll
    for (int i = 0; i < BPS; ++i)
    {
        int const v = refLane + kRefLanes * (s * BPS + i);
        float a[8], b[8];
        unpack(iv[i], a);
        if (hasRes)
        {
            unpack(rv[i], b);
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                h[i][e] = __fadd_rn(a[e], b[e]);
            if (rowThread)
                *reinterpret_cast<uint4*>(resRow + v * kVec) = pack(h[i]);
        }
        else
        {
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                h[i][e] = a[e];
        }
        if (S > 1 && s != 0 && rowThread)
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                sH[((s * BPS + i) * L + l) * kVec + e] = h[i][e];
    }
    if (S > 1 || (kFold && foldLate))
        __syncthreads();
    if constexpr (kFold)
    {
        // DEP_ROUTER_FOLD_LATE: stage 2 behind the barrier above; the sum-of-squares barrier below publishes its
        // stores.
        if (foldLate)
            foldStage2();
    }
    // The lane's sum of squares, by its first thread (s == 0), then the butterfly across the lanes of this CTA.
    float part = 0.0f;
    if (tid < (L < 32 ? 32 : L))
    {
        if (s == 0)
        {
            float x[kBlocks * kVec];
#pragma unroll
            for (int b = 0; b < kBlocks; ++b)
#pragma unroll
                for (int e = 0; e < kVec; ++e)
                    x[b * kVec + e] = b < BPS ? h[b % BPS][e] : sH[(b * L + l) * kVec + e];
            part = laneSumSq(x);
        }
#pragma unroll
        for (int o = 1; o < (L < 32 ? L : 32); o <<= 1)
            part = __fadd_rn(part, __shfl_xor_sync(0xFFFFFFFFu, part, o));
    }
    float sum;
    if constexpr (C == 1)
    {
        // Two reference warps in this CTA: warp 0 + warp 1.
        if (tid < 64 && lane == 0)
            sPart[tid / 32] = part;
        __syncthreads();
        sum = __fadd_rn(sPart[0], sPart[1]);
    }
    else
    {
        cg::cluster_group cluster = cg::this_cluster();
        if constexpr (kSumMbar)
        {
            if (tid == 0)
                for (int r = 0; r < C; ++r)
                    stAsyncCluster(&sPart[c], part, &sMbar, r);
            waitMbarCluster(&sMbar);
        }
        else
        {
            if (tid == 0)
                for (int r = 0; r < C; ++r)
                    *cluster.map_shared_rank(&sPart[c], r) = part;
            cluster.sync();
        }
        if constexpr (C == 2)
            sum = __fadd_rn(sPart[0], sPart[1]);
        else
            sum = __fadd_rn(__fadd_rn(sPart[0], sPart[1]), __fadd_rn(sPart[2], sPart[3]));
    }
    float const mean = __fdiv_rn(sum, static_cast<float>(kH));
    float const rstd = rsqrtApprox(__fadd_rn(mean, p.eps));
    float const rcp448 = rcpApproxFtz(448.0f);
    if constexpr (kRoute)
    {
        // DEP_ROUTER_BOUNDARY: the row's routing in CTA 0 (deepseek_v3_topk_block's non-group branch on the logits
        // this launch writes below, rstd times the summed partials): the scores here, the selection by warp 0 after
        // this CTA's normalized rows are out (DEP_ROUTER_EMIT: in every CTA, before its rows).
        if (kEmit || c == 0)
        {
#pragma unroll
            for (int k = 0; k < kScored; ++k)
            {
                int const j = tid + k * T;
                if (j < fold.experts && rowThread)
                {
                    float const sg = route_quant::sigmoidAccurate(__fmul_rn(rstd, sSum[j]));
                    sSig[j] = sg;
                    sBiased[j] = sg + biasReg[k];
                }
            }
            __syncthreads();
        }
        if constexpr (!kEmit)
        {
            // kMerge: CTA 0's warp 0 (or the route warp) routes the row before its own normalized rows (the other warps
            // write theirs meanwhile) instead of after every output: the same ids and weights, earlier in the launch.
            if constexpr (kRouteWarp)
            {
                if (c == 0 && !rowThread)
                    routeRowNoEmit<MaxE, Fp32W, kMerge>(fold, rq, row, tid - T, 32, sSig, sBiased);
            }
            else if (kMerge && c == 0)
                routeRowNoEmit<MaxE, Fp32W, kMerge>(fold, rq, row, tid, T, sSig, sBiased);
        }
    }
    if constexpr (kEmit)
    {
        // DEP_ROUTER_EMIT: warp 0 routes the row first (the other warps write their rows meanwhile), then CTA 0's
        // warp 0 sends the row's words (lane j to rank j) and writes the stage ids and weights.
        auto const warp = cg::tiled_partition<32>(cg::this_thread_block());
        if (tid < 32)
        {
            if (rq.padMask != nullptr && rq.padMask[row] != 0)
            {
                if (lane < rq.topk)
                {
                    sIds[lane] = -1;
                    sWeights[lane] = 0.F;
                }
            }
            else
            {
                route_quant::topkWarp0<MaxE, Fp32W>(
                    warp, sSig, sBiased, fold.experts, rq.topk, rq.routedScalingFactor, sIds, sWeights);
            }
            __syncwarp();
            if (c == 0)
            {
                for (int j = lane; j < em.world; j += 32)
                {
                    uint64_t* slot = peerAddress(em.inbox + row * rq.topk, em.peerOffset[j]);
                    for (int k = 0; k < rq.topk; ++k)
                    {
                        int32_t const id = sIds[k];
                        uint32_t const wire = static_cast<uint32_t>(id) < static_cast<uint32_t>(fold.experts)
                            ? static_cast<uint32_t>(id)
                            : static_cast<uint32_t>(fold.experts);
                        storeWord(slot + k, static_cast<uint64_t>(em.tagWord | wire));
                    }
                }
                if (lane < rq.topk)
                {
                    rq.topkIndices[row * rq.indexStride + lane] = sIds[lane];
                    rq.topkWeights[row * rq.weightStride + lane] = sWeights[lane];
                }
            }
        }
    }
    [[maybe_unused]] uint32_t fp4Word[kEmit ? BPS : 1];
    [[maybe_unused]] uint8_t sfByte[kEmit ? BPS : 1];
#pragma unroll
    for (int i = 0; i < (rowThread ? BPS : 0); ++i)
    {
        int const v = refLane + kRefLanes * (s * BPS + i);
        float w[8], y[8], yb[8];
        unpack(wv[i], w);
#pragma unroll
        for (int e = 0; e < kVec; ++e)
            y[e] = __fmul_rn(__fmul_rn(h[i][e], rstd), __fadd_rn(w[e], 0.0f));
        uint4 const out = pack(y);
        *reinterpret_cast<uint4*>(outRow + v * kVec) = out;
        if constexpr (kRoute)
        {
            // cvt_warp_fp16_to_fp4 of the normalized BF16 vector; vectors v and v ^ 1 (lanes l and l ^ 1) share a
            // 16-value block, whose scale the even one writes.
            uint8_t sf;
            uint32_t const word = route_quant::cvtBf16x8ToFp4Sf(out, sfScale, sf);
            rq.fp4[row * rq.fp4StrideWords + v] = word;
            if (l % 2 == 0)
                rq.sf[row * rq.sfStride + v / 2] = sf;
            if constexpr (kEmit)
            {
                fp4Word[i] = word;
                sfByte[i] = sf;
            }
        }
        for (int r = 0; r < p.numReplicas; ++r)
            *reinterpret_cast<uint4*>(p.replicas + (row * p.numReplicas + r) * kH + v * kVec) = out;
        if (p.q != nullptr)
        {
            unpack(out, yb);
            storeMxfp8Vector(yb, p.q, p.sfWords, row, v, rcp448, lane);
        }
    }
    if constexpr (kRoute && !kEmit)
    {
    }
    if (p.q != nullptr && rowThread)
    {
        // The scale words of the rows padding numRows to a multiple of 128 (all in the last tile) are zero.
        int const lastTile = p.numRows / 128, rowsInTile = p.numRows - lastTile * 128;
        if (rowsInTile != 0)
        {
            int64_t const base = static_cast<int64_t>(lastTile) * kKTiles * 128;
            int const total = p.numRows * C * T;
            for (int word = (static_cast<int>(row) * C + c) * T + tid; word < kKTiles * 128; word += total)
            {
                int const w = word % 128;
                if ((w % 4) * 32 + w / 4 >= rowsInTile)
                    p.sfWords[base + word] = 0u;
            }
        }
    }
    if constexpr (kFold)
    {
        // DEP_ROUTER_FOLD: the experts' summed partials (sFold) times the row's rstd.
        int const end = min((c + 1) * per, fold.experts);
        for (int e = c * per + tid; e < end; e += T)
            fold.logits[row * fold.experts + e] = __fmul_rn(rstd, sFold[e - c * per]);
    }
    if constexpr (kEmit)
    {
        // DEP_ROUTER_EMIT: the row's E2M1 words and block scales into the planes of every rank its experts live on
        // (row numRows .. are no rank's), then the words of the rows past numRows.
        __syncthreads();
        uint32_t ranks = 0;
        for (int k = 0; k < rq.topk; ++k)
        {
            int32_t const id = sIds[k];
            if (static_cast<uint32_t>(id) < static_cast<uint32_t>(fold.experts))
                ranks |= 1u << (id / em.expertsPerRank);
        }
        while (ranks != 0)
        {
            int const r = __ffs(static_cast<int>(ranks)) - 1;
            ranks &= ranks - 1;
            int64_t const offset = em.peerOffset[r];
#pragma unroll
            for (int i = 0; i < BPS; ++i)
            {
                int const v = refLane + kRefLanes * (s * BPS + i);
                *peerAddress(em.act + row * em.actRowWords + v, offset) = fp4Word[i];
                if (l % 2 == 0)
                    *peerAddress(em.sf + row * em.sfRowBytes + v / 2, offset) = sfByte[i];
            }
        }
        int64_t const total = static_cast<int64_t>(p.numRows) * C * T;
        int64_t const me = (row * C + c) * T + tid;
        int64_t const tailRoutes = static_cast<int64_t>(em.capRows - p.numRows) * rq.topk;
        uint64_t const invalidWord = static_cast<uint64_t>(em.tagWord | static_cast<uint32_t>(fold.experts));
        for (int64_t cell = me; cell < tailRoutes * em.world; cell += total)
        {
            int const r = static_cast<int>(cell % em.world);
            int64_t const route = static_cast<int64_t>(p.numRows) * rq.topk + cell / em.world;
            storeWord(peerAddress(em.inbox + route, em.peerOffset[r]), invalidWord);
        }
    }
    if constexpr (kRoute)
    {
        if (!kEmit && !kMerge && c == 0)
            routeRowNoEmit<MaxE, Fp32W, false>(fold, rq, row, tid, T, sSig, sBiased);
        // The stage rows past numRows: ids -1 and weights 0 in the first topk columns, over every thread of the launch.
        int64_t const total = static_cast<int64_t>(p.numRows) * C * T;
        // NORM_ROUTE_WARP: the route warp's threads take no cell (me past every cell).
        int64_t const me = rowThread ? (row * C + c) * T + tid : int64_t{0x7FFFFFFFFFFFFFFF};
        int64_t const idCells = static_cast<int64_t>(rq.indexCapRows - p.numRows) * rq.topk;
        for (int64_t cell = me; cell < idCells; cell += total)
            rq.topkIndices[(p.numRows + cell / rq.topk) * rq.indexStride + cell % rq.topk] = -1;
        int64_t const wCells = static_cast<int64_t>(rq.weightCapRows - p.numRows) * rq.topk;
        for (int64_t cell = me; cell < wCells; cell += total)
            rq.topkWeights[(p.numRows + cell / rq.topk) * rq.weightStride + cell % rq.topk] = 0.F;
    }
    if constexpr (kRoute)
    {
    }
    if (pdl && p.triggerAt == 1)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

//! NORM_LOCAL_SUM: the 4-CTA route launch without the emit (the kMerge form, 12 threads per reference lane) where
//! every CTA of the row's cluster sums the squares of the whole row itself, in the order of the cluster form (64
//! reference lanes in two warps of 32: the lane's fma chain, the butterfly 1..16, warp 0 + warp 1), so no lane sum
//! crosses the cluster. Each thread loads its vector block of the same lane in all four CTAs' lane ranges. A thread
//! writes the residual and the normalized row in place only past the cluster barrier every CTA arrives at once its
//! loads are consumed (and its fold sums are in CTA 0), so no CTA overwrites a vector another CTA has still to read.
//! The same outputs bit for bit as addRmsNormKernel<4, 12, true, true, MaxE, Fp32W, false, true, kRouteWarp>.
template <int MaxE, bool Fp32W, bool kRouteWarp>
__global__ void __launch_bounds__(kRefLanes / 4 * 12 + (kRouteWarp ? 32 : 0), 1)
    addRmsNormLocalSumKernel(AddRmsNormParams p, AddRmsNormFold fold, AddRmsNormRouteQuant rq, bool pdl, bool foldLate)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int C = 4;
    constexpr int L = kRefLanes / C; // 16 reference lanes per CTA
    constexpr int T = L * kBlocks;   // 192 row threads: thread (s, l) owns vector block s of lane l
    constexpr int kStage2First = 64; // fold stage 2 in warps 2.., beside the lane sums of warps 0 and 1
    static_assert(T >= kStage2First + kMaxFoldExperts / C, "fold stage 2 threads");
    // The row's h values, [block][element][reference lane] (conflict-free for the lane sums).
    __shared__ __align__(16) float sH[kBlocks * kVec * kRefLanes];
    __shared__ float sPart[2];
    __shared__ float sFoldPart[T > kMaxFoldExperts / C ? T : kMaxFoldExperts / C];
    __shared__ float sFold[kMaxFoldExperts / C];
    __shared__ float sSum[MaxE];
    __shared__ float sSig[MaxE];
    __shared__ float sBiased[MaxE];
    int const tid = threadIdx.x;
    int const s = tid / L, l = tid % L;
    int const c = static_cast<int>(cg::this_cluster().block_rank());
    int64_t const row = blockIdx.y;
    int const refLane = c * L + l;
    bool const rowThread = !kRouteWarp || tid < T;
    constexpr int kScored = (MaxE + T - 1) / T;
    float biasReg[kScored];
    if (c == 0 && rowThread)
    {
#pragma unroll
        for (int k = 0; k < kScored; ++k)
            biasReg[k] = tid + k * T < fold.experts ? rq.bias[tid + k * T] : 0.0f;
    }
    float const sfScale = rq.globalScale[0];
    // Phase 0 of the cluster barrier: every CTA has started before any fold sum goes to CTA 0's shared memory.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if ((p.prefetch0Bytes != 0 || p.prefetch1Bytes != 0) && rowThread)
    {
        int const cta = static_cast<int>(row) * C + c;
        int const ctas = p.numRows * C;
        prefetchL2Slice(p.prefetch0, p.prefetch0Bytes, cta, ctas, tid, T);
        prefetchL2Slice(p.prefetch1, p.prefetch1Bytes, cta, ctas, tid, T);
    }
    int const v = refLane + kRefLanes * s; // this thread's own vector
    if (p.residual != nullptr && rowThread)
    {
        char const* resBase = reinterpret_cast<char const*>(p.residual + row * kH);
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(resBase + v * kVec * 2) : "memory");
    }
    uint4 const wv = rowThread ? *reinterpret_cast<uint4 const*>(p.weight + v * kVec) : uint4{};
    // DEP_ROUTER_FOLD: as addRmsNormKernel (CTA c's experts, G groups, stage 1 then stage 2 in a fixed order).
    int const per = (fold.experts + C - 1) / C;
    int const groups = per >= T ? 1 : T / per;
    auto const foldStage1 = [&]()
    {
        int const count = fold.splits * fold.terms;
        int const width = fold.terms * fold.experts;
        for (int i = tid; i < per * groups; i += T)
        {
            int const e = c * per + i % per, g = i / per;
            float acc = 0.0f;
            if (e < fold.experts && count <= groups * 4)
                acc = foldGroupSum<4>(fold, p.numRows, row, e, g, groups, count);
            else if (e < fold.experts && count <= groups * kFoldIlpLoads)
                acc = foldGroupSum<kFoldIlpLoads>(fold, p.numRows, row, e, g, groups, count);
            else if (e < fold.experts)
                for (int j = g; j < count; j += groups)
                {
                    int const k = j / fold.terms, t = j % fold.terms;
                    acc = __fadd_rn(
                        acc, fold.partials[(static_cast<int64_t>(k) * p.numRows + row) * width + t * fold.experts + e]);
                }
            sFoldPart[i] = acc;
        }
    };
    auto const foldStage2 = [&](int first)
    {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        for (int e = tid - first; e >= 0 && e < per; e += T)
        {
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g)
                acc = __fadd_rn(acc, sFoldPart[g * per + e]);
            sFold[e] = acc;
            if (c * per + e < fold.experts)
                *cg::this_cluster().map_shared_rank(&sSum[c * per + e], 0) = acc;
        }
    };
    if (!foldLate)
    {
        foldStage1();
        __syncthreads();
        foldStage2(0);
    }
    if (pdl)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (p.triggerAt == 0)
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    __nv_bfloat16* inRow = p.input + row * kH;
    bool const hasRes = p.residual != nullptr;
    __nv_bfloat16* resRow = hasRes ? p.residual + row * kH : nullptr;
    __nv_bfloat16* outRow = hasRes ? inRow : p.out + row * kH;
    // Vector block s of lane l in every CTA's lane range (r == c is this thread's own vector).
    uint4 iv[C], rv[C];
#pragma unroll
    for (int r = 0; r < C; ++r)
    {
        int const u = r * L + l + kRefLanes * s;
        iv[r] = rowThread ? *reinterpret_cast<uint4 const*>(inRow + u * kVec) : uint4{};
        rv[r] = hasRes && rowThread ? *reinterpret_cast<uint4 const*>(resRow + u * kVec) : uint4{};
    }
    if (foldLate)
        foldStage1();
    float h[kVec] = {};
#pragma unroll
    for (int r = 0; r < C; ++r)
    {
        float a[8], b[8], x[8];
        unpack(iv[r], a);
        if (hasRes)
        {
            unpack(rv[r], b);
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                x[e] = __fadd_rn(a[e], b[e]);
        }
        else
        {
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                x[e] = a[e];
        }
        if (rowThread)
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                sH[(s * kVec + e) * kRefLanes + r * L + l] = x[e];
        if (r == c)
#pragma unroll
            for (int e = 0; e < kVec; ++e)
                h[e] = x[e];
    }
    __syncthreads();
    if (foldLate)
        foldStage2(kStage2First);
    // Phase 1: this CTA has read every vector it reads in place and handed CTA 0 its fold sums.
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    // The row's sum of squares: lane tid's fma chain over its 96 values (vector-block order), the butterfly 1..16 per
    // warp, then warp 0 + warp 1.
    if (tid < kRefLanes)
    {
        float part = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
#pragma unroll
            for (int e = 0; e < kVec; ++e)
            {
                float const x = sH[(b * kVec + e) * kRefLanes + tid];
                part = __fmaf_rn(x, x, part);
            }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
            part = __fadd_rn(part, __shfl_xor_sync(0xFFFFFFFFu, part, o));
        if ((tid & 31) == 0)
            sPart[tid / 32] = part;
    }
    __syncthreads();
    float const sum = __fadd_rn(sPart[0], sPart[1]);
    float const mean = __fdiv_rn(sum, static_cast<float>(kH));
    float const rstd = rsqrtApprox(__fadd_rn(mean, p.eps));
    float const rcp448 = rcpApproxFtz(448.0f);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (c == 0)
    {
#pragma unroll
        for (int k = 0; k < kScored; ++k)
        {
            int const j = tid + k * T;
            if (j < fold.experts && rowThread)
            {
                float const sg = route_quant::sigmoidAccurate(__fmul_rn(rstd, sSum[j]));
                sSig[j] = sg;
                sBiased[j] = sg + biasReg[k];
            }
        }
        __syncthreads();
        if constexpr (kRouteWarp)
        {
            if (!rowThread)
                routeRowNoEmit<MaxE, Fp32W, true>(fold, rq, row, tid - T, 32, sSig, sBiased);
        }
        else
            routeRowNoEmit<MaxE, Fp32W, true>(fold, rq, row, tid, T, sSig, sBiased);
    }
    if (rowThread)
    {
        if (hasRes)
            *reinterpret_cast<uint4*>(resRow + v * kVec) = pack(h);
        float w[8], y[8], yb[8];
        unpack(wv, w);
#pragma unroll
        for (int e = 0; e < kVec; ++e)
            y[e] = __fmul_rn(__fmul_rn(h[e], rstd), __fadd_rn(w[e], 0.0f));
        uint4 const out = pack(y);
        *reinterpret_cast<uint4*>(outRow + v * kVec) = out;
        uint8_t sf;
        uint32_t const word = route_quant::cvtBf16x8ToFp4Sf(out, sfScale, sf);
        rq.fp4[row * rq.fp4StrideWords + v] = word;
        if (l % 2 == 0)
            rq.sf[row * rq.sfStride + v / 2] = sf;
        for (int r = 0; r < p.numReplicas; ++r)
            *reinterpret_cast<uint4*>(p.replicas + (row * p.numReplicas + r) * kH + v * kVec) = out;
        if (p.q != nullptr)
        {
            unpack(out, yb);
            storeMxfp8Vector(yb, p.q, p.sfWords, row, v, rcp448, tid & 31);
        }
    }
    if (p.q != nullptr && rowThread)
    {
        int const lastTile = p.numRows / 128, rowsInTile = p.numRows - lastTile * 128;
        if (rowsInTile != 0)
        {
            int64_t const base = static_cast<int64_t>(lastTile) * kKTiles * 128;
            int const total = p.numRows * C * T;
            for (int word = (static_cast<int>(row) * C + c) * T + tid; word < kKTiles * 128; word += total)
            {
                int const w = word % 128;
                if ((w % 4) * 32 + w / 4 >= rowsInTile)
                    p.sfWords[base + word] = 0u;
            }
        }
    }
    {
        int const end = min((c + 1) * per, fold.experts);
        for (int e = c * per + tid; e < end; e += T)
            fold.logits[row * fold.experts + e] = __fmul_rn(rstd, sFold[e - c * per]);
    }
    {
        int64_t const total = static_cast<int64_t>(p.numRows) * C * T;
        int64_t const me = rowThread ? (row * C + c) * T + tid : int64_t{0x7FFFFFFFFFFFFFFF};
        int64_t const idCells = static_cast<int64_t>(rq.indexCapRows - p.numRows) * rq.topk;
        for (int64_t cell = me; cell < idCells; cell += total)
            rq.topkIndices[(p.numRows + cell / rq.topk) * rq.indexStride + cell % rq.topk] = -1;
        int64_t const wCells = static_cast<int64_t>(rq.weightCapRows - p.numRows) * rq.topk;
        for (int64_t cell = me; cell < wCells; cell += total)
            rq.topkWeights[(p.numRows + cell / rq.topk) * rq.weightStride + cell % rq.topk] = 0.F;
    }
    if (pdl && p.triggerAt == 1)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Row bands of the fold-route launches (each one measured in an o_proj -> route norm -> gate_up chain microbenchmark,
// one GPU, 8 cold layers, paired rounds; every path writes the same outputs bit for bit):
// - late fold sum (kFoldLateMid*): the route launch without the emit sums the fold partials after the PDL wait at
//   24..32 rows (-0.26 us a layer at 24 and 32 rows, +0.74 at 16).
// - top-k merge (kTopkMergeLastRow): the 4-CTA route launch without the emit at top-k <= 4 runs the kMerge instance
//   (route_quant::topkWarp0Merge in CTA 0's warp 0, before its rows); -0.14 / -0.15 / -0.24 us at 16 / 24 / 32 rows.
// - route warp (kRouteWarpLastRow): the kMerge launch runs one more warp per CTA that owns no vectors; CTA 0's extra
//   warp routes the row while the row's threads write their normalized vectors; -0.44 / -0.55 / -0.24 us at 8 / 16 /
//   24 rows, +0.18 at 32.
// - mbarrier sums (kSumMbar*): the route-warp launch hands the lane sums (and CTA 0 the experts' fold sums) over as
//   st.async transactions on one mbarrier per CTA instead of a cluster barrier, and waits on the cluster barrier paired
//   with its pre-wait arrive before its PDL wait; -0.16..-0.21 us at 16 rows, mixed at 8, slower at 24 / 32.
// - local sum (kLocalSum*): addRmsNormLocalSumKernel, each CTA sums the squares of the whole row itself, with the route
//   warp; -0.17 / -0.10 us at 32 / 24 rows, -0.25 / -0.11 at 40, slower at 8 / 16 and 48 / 64.
// Every launch with a residual pulls the row's residual into L2 before its PDL wait (-0.19..-0.29 us at 16..32 rows),
// and the fold launches load each thread's partials before adding them.
constexpr int kFoldLateMidFirstRow = 24;
constexpr int kFoldLateMidLastRow = 32;
//! FOLD_PLAIN_JOIN_HIGH's last row count (the model's router_fold.PLAIN_JOIN_HIGH_ROWS must match it).
constexpr int kFoldLateHighLastRow = 64;
constexpr int kTopkMergeLastRow = 64;
constexpr int kRouteWarpLastRow = 24;
constexpr int kSumMbarFirstRow = 9;
constexpr int kSumMbarLastRow = 16;
constexpr int kLocalSumFirstRow = 17;
constexpr int kLocalSumLastRow = 40;

//! Whether the route launch without the emit sums the fold partials after its PDL wait.
bool routeFoldLateMid(AddRmsNormParams const& p, AddRmsNormFold const& fold)
{
    return (p.numRows >= kFoldLateMidFirstRow && p.numRows <= kFoldLateMidLastRow)
        || (fold.lateLow && p.numRows >= 1 && p.numRows <= kAddRmsNormFoldLateLowLastRow)
        // FOLD_PLAIN_JOIN_HIGH: the same behind the plain join at 33..kFoldLateHighLastRow rows.
        || (fold.lateLow && p.numRows > kFoldLateMidLastRow && p.numRows <= kFoldLateHighLastRow);
}

template <int C, int S, bool kFold = false, bool kRoute = false, int MaxE = 1, bool Fp32W = false, bool kEmit = false,
    bool kMerge = false, bool kRouteWarp = false, bool kSumMbar = false, bool kEarlyCwait = false>
cudaError_t launch(AddRmsNormParams const& p, bool pdl, cudaStream_t stream, AddRmsNormFold const& fold = {},
    AddRmsNormRouteQuant const& rq = {}, AddRmsNormEmit const* emit = nullptr)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(C, static_cast<unsigned>(p.numRows));
    cfg.blockDim = dim3(kRefLanes / C * S + (kRouteWarp ? 32 : 0));
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int n = 0;
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    ++n;
    if (C > 1)
    {
        attr[n].id = cudaLaunchAttributeClusterDimension;
        attr[n].val.clusterDim.x = C;
        attr[n].val.clusterDim.y = 1;
        attr[n].val.clusterDim.z = 1;
        ++n;
    }
    cfg.attrs = attr;
    cfg.numAttrs = n;
    bool const foldLate = kFold && kRoute && !kEmit && routeFoldLateMid(p, fold);
    if constexpr (kEmit)
        return cudaLaunchKernelEx(
            &cfg, addRmsNormKernel<C, S, kFold, kRoute, MaxE, Fp32W, true>, p, fold, rq, *emit, pdl, foldLate);
    else
        return cudaLaunchKernelEx(&cfg,
            addRmsNormKernel<C, S, kFold, kRoute, MaxE, Fp32W, false, kMerge, kRouteWarp, kSumMbar, kEarlyCwait>, p,
            fold, rq, NoEmit{}, pdl, foldLate);
}

//! NORM_LOCAL_SUM's launch (cluster of 4 CTAs, 12 threads per reference lane, plus the route warp when asked).
template <int MaxE, bool Fp32W, bool kRouteWarp>
cudaError_t launchLocalSum(AddRmsNormParams const& p, bool pdl, cudaStream_t stream, AddRmsNormFold const& fold,
    AddRmsNormRouteQuant const& rq)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(4, static_cast<unsigned>(p.numRows));
    cfg.blockDim = dim3(kRefLanes / 4 * 12 + (kRouteWarp ? 32 : 0));
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = 4;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(
        &cfg, addRmsNormLocalSumKernel<MaxE, Fp32W, kRouteWarp>, p, fold, rq, pdl, routeFoldLateMid(p, fold));
}

//! DEP_ROUTER_BOUNDARY: the stock route-quant's expert tier (128 up to 128 experts, else 256) and weight form.
template <int C, int S, bool kEmit = false>
cudaError_t launchRoute(AddRmsNormParams const& p, AddRmsNormFold const& fold, AddRmsNormRouteQuant const& rq, bool pdl,
    cudaStream_t stream, AddRmsNormEmit const* emit = nullptr)
{
    if constexpr (!kEmit && C == 4)
    {
        if (rq.topk <= route_quant::kMergeTopK && p.numRows <= kTopkMergeLastRow)
        {
            if (p.numRows >= kLocalSumFirstRow && p.numRows <= kLocalSumLastRow && fold.experts <= 128)
            {
                return rq.fp32Weight ? launchLocalSum<128, true, true>(p, pdl, stream, fold, rq)
                                     : launchLocalSum<128, false, true>(p, pdl, stream, fold, rq);
            }
            if (p.numRows >= kSumMbarFirstRow && p.numRows <= kSumMbarLastRow && fold.experts <= 128)
            {
                return rq.fp32Weight
                    ? launch<C, S, true, true, 128, true, false, true, true, true, true>(p, pdl, stream, fold, rq)
                    : launch<C, S, true, true, 128, false, false, true, true, true, true>(p, pdl, stream, fold, rq);
            }
            if (p.numRows <= kRouteWarpLastRow)
            {
                if (fold.experts <= 128)
                {
                    return rq.fp32Weight
                        ? launch<C, S, true, true, 128, true, false, true, true>(p, pdl, stream, fold, rq)
                        : launch<C, S, true, true, 128, false, false, true, true>(p, pdl, stream, fold, rq);
                }
                return rq.fp32Weight
                    ? launch<C, S, true, true, 256, true, false, true, true>(p, pdl, stream, fold, rq)
                    : launch<C, S, true, true, 256, false, false, true, true>(p, pdl, stream, fold, rq);
            }
            if (fold.experts <= 128)
            {
                return rq.fp32Weight ? launch<C, S, true, true, 128, true, false, true>(p, pdl, stream, fold, rq)
                                     : launch<C, S, true, true, 128, false, false, true>(p, pdl, stream, fold, rq);
            }
            return rq.fp32Weight ? launch<C, S, true, true, 256, true, false, true>(p, pdl, stream, fold, rq)
                                 : launch<C, S, true, true, 256, false, false, true>(p, pdl, stream, fold, rq);
        }
    }
    if (fold.experts <= 128)
    {
        return rq.fp32Weight ? launch<C, S, true, true, 128, true, kEmit>(p, pdl, stream, fold, rq, emit)
                             : launch<C, S, true, true, 128, false, kEmit>(p, pdl, stream, fold, rq, emit);
    }
    return rq.fp32Weight ? launch<C, S, true, true, 256, true, kEmit>(p, pdl, stream, fold, rq, emit)
                         : launch<C, S, true, true, 256, false, kEmit>(p, pdl, stream, fold, rq, emit);
}

cudaError_t checkParams(AddRmsNormParams const& params)
{
    if (params.numRows > 65535 || (params.q == nullptr) != (params.sfWords == nullptr) || params.numReplicas < 0
        || ((params.residual == nullptr) && params.out == nullptr))
    {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

cudaError_t checkFold(AddRmsNormParams const& params, AddRmsNormFold const& fold)
{
    if (checkParams(params) != cudaSuccess || fold.partials == nullptr || fold.logits == nullptr || fold.splits <= 0
        || fold.terms <= 0 || fold.experts <= 0 || fold.experts > kMaxFoldExperts)
    {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

} // namespace

cudaError_t invokeAddRmsNorm(AddRmsNormParams const& params, bool pdl, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return cudaSuccess;
    }
    if (checkParams(params) != cudaSuccess)
    {
        return cudaErrorInvalidValue;
    }
    // Dispatch table (every (form, rows) cell faster than the served kernel): a 4-CTA cluster x 12 threads
    // per lane up to 92 rows, a 2-CTA cluster x 12 up to 106, then one CTA x 4 threads per lane (MXFP8 and plain
    // forms) or x 3 (BF16 replicas only).
    if (params.numRows <= 92)
    {
        return launch<4, 12>(params, pdl, stream);
    }
    if (params.numRows <= 106)
    {
        return launch<2, 12>(params, pdl, stream);
    }
    if (params.q == nullptr && params.numReplicas > 0)
    {
        return launch<1, 3>(params, pdl, stream);
    }
    return launch<1, 4>(params, pdl, stream);
}

cudaError_t invokeAddRmsNormFold(
    AddRmsNormParams const& params, AddRmsNormFold const& fold, bool pdl, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return cudaSuccess;
    }
    if (checkFold(params, fold) != cudaSuccess)
    {
        return cudaErrorInvalidValue;
    }
    // The plain launch table, each cell with the fold epilogue.
    if (params.numRows <= 92)
    {
        return launch<4, 12, true>(params, pdl, stream, fold);
    }
    if (params.numRows <= 106)
    {
        return launch<2, 12, true>(params, pdl, stream, fold);
    }
    if (params.q == nullptr && params.numReplicas > 0)
    {
        return launch<1, 3, true>(params, pdl, stream, fold);
    }
    return launch<1, 4, true>(params, pdl, stream, fold);
}

namespace
{

cudaError_t checkRoute(AddRmsNormParams const& params, AddRmsNormFold const& fold, AddRmsNormRouteQuant const& rq)
{
    if (checkFold(params, fold) != cudaSuccess || params.numReplicas != 0 || rq.bias == nullptr
        || rq.globalScale == nullptr || rq.topkIndices == nullptr || rq.topkWeights == nullptr || rq.fp4 == nullptr
        || rq.sf == nullptr || rq.topk < 1 || rq.topk > 32 || rq.topk > fold.experts || params.numRows > rq.indexCapRows
        || params.numRows > rq.weightCapRows)
    {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

} // namespace

cudaError_t invokeAddRmsNormFoldRoute(AddRmsNormParams const& params, AddRmsNormFold const& fold,
    AddRmsNormRouteQuant const& rq, bool pdl, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return cudaSuccess;
    }
    if (checkRoute(params, fold, rq) != cudaSuccess)
    {
        return cudaErrorInvalidValue;
    }
    // The fold's launch table (the replicas cell never routes).
    if (params.numRows <= 92)
    {
        return launchRoute<4, 12>(params, fold, rq, pdl, stream);
    }
    if (params.numRows <= 106)
    {
        return launchRoute<2, 12>(params, fold, rq, pdl, stream);
    }
    return launchRoute<1, 4>(params, fold, rq, pdl, stream);
}

cudaError_t invokeAddRmsNormFoldRouteEmit(AddRmsNormParams const& params, AddRmsNormFold const& fold,
    AddRmsNormRouteQuant const& rq, AddRmsNormEmit const& emit, bool pdl, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return cudaSuccess;
    }
    if (checkRoute(params, fold, rq) != cudaSuccess || emit.world < 1 || emit.world > kAddRmsNormEmitMaxWorld
        || emit.expertsPerRank < 1 || emit.expertsPerRank * emit.world != fold.experts || fold.experts > 0xFFFF
        || emit.capRows < params.numRows || emit.inbox == nullptr || emit.act == nullptr || emit.sf == nullptr
        || (emit.tagWord & 0xFFFFu) != 0 || emit.tagWord == 0)
    {
        return cudaErrorInvalidValue;
    }
    // The route-quant launch table.
    if (params.numRows <= 92)
    {
        return launchRoute<4, 12, true>(params, fold, rq, pdl, stream, &emit);
    }
    if (params.numRows <= 106)
    {
        return launchRoute<2, 12, true>(params, fold, rq, pdl, stream, &emit);
    }
    return launchRoute<1, 4, true>(params, fold, rq, pdl, stream, &emit);
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
