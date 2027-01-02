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
// One-shot all-reduce of a decode step's partial rows fused with the mHC boundary that follows it (GLM-5.3-Flash at
// tp4: hidden 4096, hc_mult 4, at most 128 rows). The grid is one cluster of 16 CTAs per group of 4, 8, 12, 16 or 20
// rows; CTA c of a cluster owns columns [256 c, 256 c + 256) of its group's rows. Its 512 column threads take a pair
// of columns and a quarter of the rows each; its aux warp loads the weights and the previous coefficients, and rotates
// the Lamport state.
//
// All-reduce: TensorRT-LLM's Lamport one-shot protocol on the all-reduce workspace (the LamportComm layout: three
// rotating receive buffers per rank, the flag, the counter and the clear size), so calls interleave with the
// library's one-shot all-reduce on the same workspace. Rank r's rows lie at rows [r M, (r + 1) M) of every receive
// buffer, as the library lays them out. Each CTA pushes its columns of its rows to every rank (-0.0 marks a word not
// yet arrived, so a -0.0 word is sent as +0.0), polls until the four ranks' slices are there and sums them in rank
// order in FP32, rounded to BF16: the library's one-shot result. The aux warp then clears the CTA's share of the
// previous call's buffer; the CTA that counts itself in last rotates the state (flag, clear size, counter).
// mHC boundary: every CTA computes the new streams of its columns in the unfused post-mapping's FMA order (the same
// BF16 streams), its partial mixer products on the BF16 tensor cores and the partial 4 x 4 Gram matrices of the BF16
// streams. The mixer splits each weight it loads into its BF16 rounding and the BF16 rounding of the remainder and
// multiplies the remainders only where a warp's fragment has one, so the checkpoint's BF16 weights are exact and
// others keep 16 significant bits. Below 32 rows the mixer also takes the streams' BF16 rounding remainders, so it
// multiplies the FP32 streams before their rounding, as the unfused CUDA-core mixer does. Each CTA sends its sums of
// row m to the row's owner, CTA m % 16 (asynchronous distributed shared memory stores); the owner adds the 16 CTAs'
// sums in CTA order, so every rank holds the same totals, and sends every CTA the row's pre_j and the RMSNorm scale of
// the collapsed row, which comes from the Gram matrix (pre^T G pre) instead of a second reduction. The coefficients
// follow the unfused BigFuse kernel's fast-math arithmetic: the mixer's RMS (the sum of squares is the Gram matrix's
// trace), the sigmoid gates, the Sinkhorn normalization (by the owner, or deferred to the next boundary, whose aux warp
// runs it while its all-reduce is in flight) and the collapsed row rounded to BF16 before its RMSNorm. A warp whose
// weights are all BF16 values multiplies their roundings alone, which is the same arithmetic.
//
// After the decode MoE engine the partial can come as the experts' FP32 slots (the engine then leaves its last sum to
// this kernel): each CTA first sums its columns of them in the engine's fixed order, rounded once to BF16, and pushes
// that.
#include "glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#if MHC_AR_BOUNDARY_PHASES
#include <cstdio>
#endif

// MHC_AR_BOUNDARY_PHASES=1 (a profiling build only) stamps the phases of one call in every
// kMhcArPhaseEvery with the global timer and prints them for a few CTAs of the first and the last cluster.
#ifndef MHC_AR_BOUNDARY_PHASES
#define MHC_AR_BOUNDARY_PHASES 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace
{

namespace cg = cooperative_groups;

#if MHC_AR_BOUNDARY_PHASES
constexpr unsigned kMhcArPhaseEvery = 61;
constexpr int kColPhases = 22;
constexpr int kAuxPhases = 6;
__device__ unsigned gMhcArPhaseCalls;

__device__ __forceinline__ unsigned long long globalNs()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

#define MHC_AR_COL_PHASE(i)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
        if (phaseOn && t == 0)                                                                                         \
        {                                                                                                              \
            colStamp[i] = globalNs();                                                                                  \
        }                                                                                                              \
    } while (0)
#define MHC_AR_AUX_PHASE(i)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
        if (phaseOn && t == kColThreads)                                                                               \
        {                                                                                                              \
            auxStamp[i] = globalNs();                                                                                  \
        }                                                                                                              \
    } while (0)
#else
#define MHC_AR_COL_PHASE(i)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
    } while (0)
#define MHC_AR_AUX_PHASE(i)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
    } while (0)
#endif

constexpr int kN = kMhcArBoundaryMult;
constexpr int kMix = kMhcArBoundaryMix;
constexpr int kGram = kN * (kN + 1) / 2;    // the Gram matrix's upper triangle
constexpr int kH = kMhcArBoundaryHidden, kNH = kN * kH, kRanks = kMhcArBoundaryRanks;
constexpr int kSlots = kMhcArBoundarySlots; // FP32 slots of a partial given before its last sum
constexpr int kCtas = 16;                   // CTAs per cluster
constexpr int kCols = kH / kCtas;           // columns per CTA
constexpr int kColThreads = 2 * kCols;      // two threads per column
constexpr int kColWarps = kColThreads / 32; // the column warps; the mixer splits its K slice over them
constexpr int kThreads = kColThreads + 32;  // + the aux warp
constexpr int kChunks = kCols / 8;          // 16-byte chunks of a row slice
constexpr int kSlice = kCols + 8;           // BF16 stream slice pitch (bank-conflict free fragment loads)
constexpr int kTok = kN * kSlice + 8;       // BF16 elements per row of the streams
constexpr int kFnRow = kN * kCols + 8;      // floats per mixer row of the weights
constexpr int kRec = 16;                    // a row's sums: 4 pre-mixes, 10 Gram entries, 2 zeros, then
constexpr int kPart = kRec + kMix - kN;     // 4 post-mixes and 16 comb-mixes
constexpr int kCoef = 8;                    // a row's coefficients sent to every CTA: pre_j, the RMSNorm scale, 3 zeros
constexpr int kColBarrier = 1;              // named barrier of the column warps
constexpr int kOwnerBarrier = 2;            // named barrier of the owner warps 0 and 1
constexpr int kConsts = kMix + 3;           // the mixer's base [24] and scale [3], read before the PDL wait

//! The Lamport state of TensorRT-LLM's all-reduce workspace, which this kernel shares with the library's one-shot
//! all-reduce. The library keeps the layout private: LamportComm in
//! cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu (and its copy in
//! MiniMaxReduceRMSKernel.cu) reads it, and allocate_allreduce_fusion_workspace in
//! tensorrt_llm/_torch/distributed/allreduce_helper.py builds it. Every value here is that code's; the source
//! test test_modeling_v2_glm53_fp8_lamport_layout.py checks them against that code, so changing one side fails CI.
namespace lamport
{
//! The pointer table: kRanks IPC buffers, kRanks barrier flags, kRanks Lamport buffers, then the two below.
constexpr int kBufferSlot = 2 * kRanks;     //!< ws[kBufferSlot + r]: rank r's Lamport buffers (kNumBuffers of them)
constexpr int kFlagSlot = 3 * kRanks;       //!< ws[kFlagSlot]: int32 words [counter, (non-Lamport flag), flag]
constexpr int kLayoutSlot = 3 * kRanks + 1; //!< ws[kLayoutSlot]: int64 words [clear size, buffer size], in bytes
constexpr int kTableSize = 3 * kRanks + 2;  //!< pointers in the table
constexpr int kCounterWord = 0;             //!< CTAs of the current call that have read the flag
constexpr int kFlagWord = 2;                //!< the call's flag; its receive buffer is flag % kNumBuffers
constexpr int kClearSizeWord = 0;           //!< bytes the previous call wrote, which this call clears
constexpr int kCommSizeWord = 1;            //!< bytes of one receive buffer
constexpr int kNumBuffers = 3;              //!< receive buffers per rank, rotated by the flag

//! The receive buffer of the call with flag `flag`.
__device__ __forceinline__ int dataBuffer(int flag)
{
    return flag % kNumBuffers;
}

//! The receive buffer of the call before the one with flag `flag`, which that call clears.
__device__ __forceinline__ int clearBuffer(int flag)
{
    return (flag + kNumBuffers - 1) % kNumBuffers;
}

//! The flag of the call after the one with flag `flag`.
__device__ __forceinline__ int nextFlag(int flag)
{
    return (flag + 1) % kNumBuffers;
}
} // namespace lamport

static_assert(lamport::kTableSize == kMhcArBoundaryWorkspacePointers, "the workspace pointer table the binding checks");

//! Byte offsets of one CTA's dynamic shared memory for groups of kRows rows.
template <int kRows, bool kUnrounded>
struct Layout
{
    static constexpr int kOwnRows = (kRows + kCtas - 1) / kCtas;         //!< rows a CTA owns at most
    static constexpr int kFn = 0;                                        //!< [24][kFnRow] fp32 mixer weights
    static constexpr int kRes = kFn + kMix * kFnRow * 4;                 //!< [rows][kTok] bf16 new streams
    static constexpr int kLo = kRes + kRows * kTok * 2;                  //!< [rows][kTok] bf16 rounding remainders
    static constexpr int kX = kLo + (kUnrounded ? kRows * kTok * 2 : 0); //!< [rows][256] bf16 all-reduced rows
    static constexpr int kPc = kX + kRows * kCols * 2;                   //!< post [rows][4], then comb [rows][16]
    static constexpr int kRed = kPc + kRows * (kN + kN * kN) * 4;        //!< [cta][kOwnRows][kPart] received sums
    static constexpr int kWarp = kRed + kCtas * kOwnRows * kPart * 4;    //!< [warp][rows][kPart] partial sums
    static constexpr int kBytes = kWarp + kColWarps * kRows * kPart * 4;
    static_assert(
        kRes % 16 == 0 && kX % 16 == 0 && kPc % 16 == 0 && kRed % 16 == 0 && kWarp % 16 == 0, "16-byte accesses");
};

//! The kernel's arguments (MhcArBoundaryArgs, typed).
struct Params
{
    void** workspace;             //!< TensorRT-LLM all-reduce workspace
    int rank;                     //!< this rank in the group
    __nv_bfloat16 const* partial; //!< [M, H] this rank's partial block output
    __nv_bfloat16 const* res;     //!< [M, N, H]
    float const* postPrev;        //!< [M, N]
    float const* combPrev;        //!< [M, N, N] normalized, or with combLogitsIn the Sinkhorn input
    float const* fn;              //!< [24, N * H]
    float const* scale;           //!< [3]
    float const* base;            //!< [24]
    __nv_bfloat16 const* w;       //!< [H]
    __nv_bfloat16* resOut;        //!< [M, N, H]
    float* postOut;               //!< [M, N]
    float* combOut;               //!< [M, N, N] normalized, or with combLogitsOut the Sinkhorn input
    __nv_bfloat16* liOut;         //!< [M, H]
    int numRows;                  //!< M
    int skIters;                  //!< Sinkhorn iterations
    float normEps;                //!< the mixer's RMS epsilon
    float hcEps;                  //!< added to pre
    float skEps;                  //!< the Sinkhorn epsilon
    float postMult;               //!< post's multiplier
    float liEps;                  //!< the layer input's RMSNorm epsilon
    int combLogitsIn;             //!< nonzero: normalize combPrev first
    int combLogitsOut;            //!< nonzero: write the Sinkhorn input to combOut
    float const* slots;           //!< [M, kSlots, H] the partial before its last sum (read instead of partial), or null
};

__device__ __forceinline__ constexpr int gramIdx(int j, int k)
{
    return j * kN - j * (j - 1) / 2 + (k - j);
}

//! The record index of mixer output n: pre-mixes first, the post and comb mixes after the Gram block.
__device__ __forceinline__ constexpr int mixSlot(int n)
{
    return n < kN ? n : n + kRec - kN;
}

__device__ __forceinline__ bool isNegZero(uint32_t v)
{
    return v == 0x80000000u;
}

//! 16-byte chunk `q` of this CTA's columns of row `m` of a partial given as its kSlots FP32 slots: slot kSlots - 1,
//! then slots 0 .. kSlots - 2 added in that order in FP32 (not fused), rounded once to BF16.
__device__ __forceinline__ uint4 sumSlots(float const* slots, int m, int c)
{
    float4 v[kSlots][2];
    float const* const row = slots + static_cast<size_t>(m) * kSlots * kH + c;
#pragma unroll
    for (int s = 0; s < kSlots; s++)
    {
        v[s][0] = __ldcg(reinterpret_cast<float4 const*>(row + static_cast<size_t>(s) * kH));
        v[s][1] = __ldcg(reinterpret_cast<float4 const*>(row + static_cast<size_t>(s) * kH + 4));
    }
    float acc[8] = {v[kSlots - 1][0].x, v[kSlots - 1][0].y, v[kSlots - 1][0].z, v[kSlots - 1][0].w, v[kSlots - 1][1].x,
        v[kSlots - 1][1].y, v[kSlots - 1][1].z, v[kSlots - 1][1].w};
#pragma unroll
    for (int s = 0; s < kSlots - 1; s++)
    {
        float const b[8] = {v[s][0].x, v[s][0].y, v[s][0].z, v[s][0].w, v[s][1].x, v[s][1].y, v[s][1].z, v[s][1].w};
#pragma unroll
        for (int e = 0; e < 8; e++)
        {
            acc[e] = __fadd_rn(acc[e], b[e]);
        }
    }
    uint4 o;
    uint32_t* const w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int e = 0; e < 4; e++)
    {
        __nv_bfloat162 const h = __floats2bfloat162_rn(acc[2 * e], acc[2 * e + 1]);
        w[e] = *reinterpret_cast<uint32_t const*>(&h);
    }
    return o;
}

__device__ __forceinline__ uint4 ldVolatile(uint4 const* p)
{
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// D += A (16 x 16, row) * B (16 x 8, col), BF16 inputs, FP32 accumulation
__device__ __forceinline__ void mmaBf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//! Two FP32 values as BF16 pairs: their rounding and the rounding of what is left.
__device__ __forceinline__ void splitBf16(float2 v, uint32_t& hi, uint32_t& lo)
{
    __nv_bfloat162 const h = __floats2bfloat162_rn(v.x, v.y);
    float2 const hf = __bfloat1622float2(h);
    __nv_bfloat162 const l = __floats2bfloat162_rn(v.x - hf.x, v.y - hf.y);
    hi = *reinterpret_cast<uint32_t const*>(&h);
    lo = *reinterpret_cast<uint32_t const*>(&l);
}

__device__ __forceinline__ uint32_t ld32(__nv_bfloat16 const* p)
{
    return *reinterpret_cast<uint32_t const*>(p);
}

__device__ __forceinline__ uint32_t smemU32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void waitParity0(uint64_t const* bar)
{
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra WAIT_%=;\n}" ::
            "r"(smemU32(bar))
        : "memory");
}

__device__ __forceinline__ void waitParity0Cluster(uint64_t const* bar)
{
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra "
        "WAIT_%=;\n}" ::"r"(smemU32(bar))
        : "memory");
}

__device__ __forceinline__ void mbarrierInit(uint64_t* bar)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smemU32(bar)));
}

__device__ __forceinline__ void mbarrierExpect(uint64_t* bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bar)), "r"(bytes) : "memory");
}

//! 16 bytes into CTA `cta`'s copy of `dst` (this CTA's shared address), completing that copy of `bar`'s transaction.
__device__ __forceinline__ void stAsync4(void* dst, int cta, uint64_t* bar, float4 v)
{
    uint32_t d, b;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(smemU32(dst)), "r"(cta));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(smemU32(bar)), "r"(cta));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(d),
                 "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b)
                 : "memory");
}

//! Send a pair of sums to the row owner and credit the eight bytes to its transaction.
__device__ __forceinline__ void stAsync2(void* dst, int cta, uint64_t* bar, float2 v)
{
    uint32_t d, b;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(smemU32(dst)), "r"(cta));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(smemU32(bar)), "r"(cta));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(d),
                 "f"(v.x), "f"(v.y), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void bulkCopy(void* dst, void const* src, uint32_t bytes, uint64_t* bar)
{
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smemU32(dst)),
        "l"(src), "r"(bytes), "r"(smemU32(bar))
        : "memory");
}

__device__ __forceinline__ void colBarrier()
{
    asm volatile("bar.sync %0, %1;" ::"r"(kColBarrier), "r"(kColThreads) : "memory");
}

//! A read-only global load issued where it stands (the asm keeps it before the PDL wait); its register is only
//! waited for where it is used.
__device__ __forceinline__ float ldConst(float const* p)
{
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// The unfused post-mapping and BigFuse kernels are compiled with --use_fast_math; these are the instructions it gives
// their arithmetic, so that equal sums give equal streams and coefficients.
__device__ __forceinline__ float mulFtz(float a, float b)
{
    float r;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float addFtz(float a, float b)
{
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float subFtz(float a, float b)
{
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fmaFtz(float a, float b, float c)
{
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float rcpFast(float a)
{
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float rsqrtFast(float a)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

//! expf under --use_fast_math: 2^(a log2 e).
__device__ __forceinline__ float expFast(float a)
{
    float r;
    asm("{\n .reg .f32 t;\n mul.ftz.f32 t, %1, 0f3FB8AA3B;\n ex2.approx.ftz.f32 %0, t;\n}" : "=f"(r) : "f"(a));
    return r;
}

//! 1 / (1 + expf(-v)) under --use_fast_math, as BigFuse writes its gates.
__device__ __forceinline__ float sigmoidFast(float v)
{
    float r;
    asm("{\n .reg .f32 t;\n mul.ftz.f32 t, %1, 0fBFB8AA3B;\n ex2.approx.ftz.f32 t, t;\n add.ftz.f32 t, t, 0f3F800000;\n"
        " rcp.approx.ftz.f32 %0, t;\n}"
        : "=f"(r)
        : "f"(v));
    return r;
}

//! The mixer's RMS scale of a row from its record (the sum of squares is the Gram matrix's trace).
__device__ __forceinline__ float mixerRstd(float const* rec, float normEps)
{
    float const* gram = rec + kN;
    float const sq
        = addFtz(addFtz(addFtz(gram[gramIdx(0, 0)], gram[gramIdx(1, 1)]), gram[gramIdx(2, 2)]), gram[gramIdx(3, 3)]);
    return rsqrtFast(addFtz(mulFtz(sq, 1.f / static_cast<float>(kNH)), normEps));
}

//! BigFuse's Sinkhorn normalization of one row's 4 x 4 logits, in its arithmetic (one comb row per lane there; its
//! column sums pair the rows as (0 + 1) + (2 + 3)).
__device__ __forceinline__ void sinkhorn(float (&c)[kN][kN], int iters, float eps)
{
#pragma unroll
    for (int i = 0; i < kN; i++)
    {
        float const mx = fmaxf(fmaxf(c[i][0], c[i][1]), fmaxf(c[i][2], c[i][3]));
#pragma unroll
        for (int j = 0; j < kN; j++)
        {
            c[i][j] = expFast(subFtz(c[i][j], mx));
        }
        float const inv = rcpFast(addFtz(addFtz(addFtz(c[i][0], c[i][1]), c[i][2]), c[i][3]));
#pragma unroll
        for (int j = 0; j < kN; j++)
        {
            c[i][j] = fmaFtz(c[i][j], inv, eps);
        }
    }
    auto normalizeColumns = [&]()
    {
#pragma unroll
        for (int j = 0; j < kN; j++)
        {
            float const inv = rcpFast(addFtz(addFtz(addFtz(c[0][j], c[1][j]), addFtz(c[2][j], c[3][j])), eps));
#pragma unroll
            for (int i = 0; i < kN; i++)
            {
                c[i][j] = mulFtz(c[i][j], inv);
            }
        }
    };
    normalizeColumns();
#pragma unroll 1
    for (int it = 1; it < iters; it++)
    {
#pragma unroll
        for (int i = 0; i < kN; i++)
        {
            float const inv = rcpFast(addFtz(addFtz(addFtz(addFtz(c[i][0], c[i][1]), c[i][2]), c[i][3]), eps));
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                c[i][j] = mulFtz(c[i][j], inv);
            }
        }
        normalizeColumns();
    }
}

//! Packed FP32 pairs (Blackwell's f32x2 instructions: per-lane IEEE arithmetic, as the scalar forms).
__device__ __forceinline__ unsigned long long pack2(float2 v)
{
    return *reinterpret_cast<unsigned long long const*>(&v);
}

__device__ __forceinline__ float2 unpack2(unsigned long long v)
{
    return *reinterpret_cast<float2 const*>(&v);
}

__device__ __forceinline__ float2 mulFtz2(float2 a, float2 b)
{
    unsigned long long d;
    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(d) : "l"(pack2(a)), "l"(pack2(b)));
    return unpack2(d);
}

__device__ __forceinline__ float2 fmaFtz2(float2 a, float2 b, float2 c)
{
    unsigned long long d;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(pack2(a)), "l"(pack2(b)), "l"(pack2(c)));
    return unpack2(d);
}

//! BigFuse's collapse FMA (fma.rn.f32x2 without flush-to-zero).
__device__ __forceinline__ float2 fma2(float2 a, float2 b, float2 c)
{
    unsigned long long d;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(pack2(a)), "l"(pack2(b)), "l"(pack2(c)));
    return unpack2(d);
}

__device__ __forceinline__ float2 bf2ToF2(uint32_t v)
{
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v));
}

__device__ __forceinline__ uint32_t f2ToBf2(float2 v)
{
    __nv_bfloat162 const h = __float22bfloat162_rn(v);
    return *reinterpret_cast<uint32_t const*>(&h);
}

//! kSlotted: the partial is given as FP32 slots (Params::slots), summed before the push.
template <int kRows, bool kUnrounded, bool kSlotted>
__global__ void __cluster_dims__(kCtas, 1, 1) __launch_bounds__(kThreads, 1) mhcArKernel(Params p)
{
    using L = Layout<kRows, kUnrounded>;
    constexpr int kQ = kRows / 4;             // rows per column thread: m = 4 k + quarter
    constexpr bool kTransposed = kRows <= 8;  // the mixer as weights x streams^T: outputs on M, rows on N
    constexpr int kTiles = (kRows + 15) / 16; // MMA row tiles of the other form
    static_assert(kRows % 4 == 0 && (!kUnrounded || kTransposed), "the configurations the host launches");
    extern __shared__ __align__(128) uint8_t smem[];
    // Separate storage lets each warp write its partial sums while others still read their weights.
    float* sFn = reinterpret_cast<float*>(smem + L::kFn);
    float* sWarp = reinterpret_cast<float*>(smem + L::kWarp);
    __nv_bfloat16* sRes = reinterpret_cast<__nv_bfloat16*>(smem + L::kRes);
    __nv_bfloat16* sLo = reinterpret_cast<__nv_bfloat16*>(smem + L::kLo);
    __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(smem + L::kX);
    float* sPost = reinterpret_cast<float*>(smem + L::kPc);
    float* sComb = sPost + kRows * kN;
    float* sRed = reinterpret_cast<float*>(smem + L::kRed);     // [sender][owned slot][kPart], DSMEM stores
    __shared__ __align__(16) float sOwnTot[L::kOwnRows][kPart]; // the owned rows' totals
    __shared__ __align__(16) float sCoef[kRows][kCoef];         // pre_j and the RMSNorm scale, DSMEM stores
    __shared__ float sConst[kConsts];                           // base [24], then scale [3]
    __shared__ __align__(8) uint64_t fnBar, redBar, coefBar;

    cg::cluster_group cluster = cg::this_cluster();
    int const cta = static_cast<int>(cluster.block_rank());
    int const row0 = static_cast<int>(blockIdx.x / kCtas) * kRows;
    int const numRows = p.numRows;
    int const rows = min(kRows, numRows - row0);
    int const owned = rows > cta ? (rows - cta + kCtas - 1) / kCtas : 0; // rows m < rows with m % 16 == cta
    int const t = threadIdx.x, warp = t / 32, lane = t % 32;
    int const c0 = cta * kCols;
    bool const colThread = t < kColThreads;
    int const cp = t % (kCols / 2), quarter = (t / (kCols / 2)) % 4; // columns 2 cp, 2 cp + 1; rows 4 k + quarter
    int const g = lane >> 2, tig = lane & 3;
#if MHC_AR_BOUNDARY_PHASES
    unsigned long long colStamp[kColPhases] = {};
    unsigned long long auxStamp[kAuxPhases] = {};
    unsigned long long const entryNs = globalNs();
    bool phaseOn = false;
    unsigned phaseCall = 0;
#endif

    // before the PDL wait: weights (this CTA's 96 KB slice of the mixer weights, the column pair's norm weights, the
    // mixer's base and scale) and the all-reduce workspace's pointer table and buffer size, which never change
    float2 const w2
        = colThread ? bf2ToF2(*reinterpret_cast<uint32_t const*>(p.w + c0 + 2 * cp)) : make_float2(0.f, 0.f);
    void** ws = p.workspace;
    int* const flagWords = static_cast<int*>(ws[lamport::kFlagSlot]);
    long long* const layoutWords = static_cast<long long*>(ws[lamport::kLayoutSlot]);
    long long const commSize = layoutWords[lamport::kCommSizeWord];
    uint8_t* bufs[kRanks];
#pragma unroll
    for (int r = 0; r < kRanks; r++)
    {
        bufs[r] = static_cast<uint8_t*>(ws[lamport::kBufferSlot + r]);
    }
    uint8_t* const ownBufs = static_cast<uint8_t*>(ws[lamport::kBufferSlot + p.rank]);
    // the mixer's base and scale, which the owners' coefficients need, into registers now and into shared memory once
    // the all-reduce has landed
    float const constVal = t < kMix ? ldConst(p.base + t) : (t < kConsts ? ldConst(p.scale + t - kMix) : 0.f);
    if (t == 0)
    {
        // the weights' copies, the owned rows' sums from the 16 CTAs and the coefficients of every row from its owner
        mbarrierInit(&fnBar);
        mbarrierInit(&redBar);
        mbarrierInit(&coefBar);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbarrierExpect(&fnBar, kMix * kN * kCols * 4);
        mbarrierExpect(&redBar, kCtas * owned * kPart * 4);
        mbarrierExpect(&coefBar, rows * kCoef * 4);
    }
    __syncthreads();
    if (!colThread)
    {
        for (int i = lane; i < kMix * kN; i += 32)
        {
            int const o = i / kN, j = i % kN;
            bulkCopy(
                sFn + o * kFnRow + j * kCols, p.fn + static_cast<size_t>(o) * kNH + j * kH + c0, kCols * 4, &fnBar);
        }
    }
    // started; its barriers are initialized (fence.mbarrier_init above orders the inits before this arrive)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#if MHC_AR_BOUNDARY_PHASES
    unsigned long long const preWaitNs = globalNs();
#endif

    // the producer of the partial rows (and the previous user of the Lamport state) has completed
    cudaGridDependencySynchronize();
#if MHC_AR_BOUNDARY_PHASES
    {
        unsigned long long const waitNs = globalNs();
        phaseCall = *static_cast<unsigned volatile*>(&gMhcArPhaseCalls);
        int const cluster0 = static_cast<int>(blockIdx.x / kCtas);
        int const lastCluster = static_cast<int>(gridDim.x / kCtas) - 1;
        phaseOn = phaseCall % kMhcArPhaseEvery == 0
            && ((cluster0 == 0 && (cta == 0 || cta == 7 || cta == kCtas - 1))
                || (cluster0 == lastCluster && cluster0 > 0 && cta == 0));
        colStamp[0] = entryNs;
        colStamp[1] = preWaitNs;
        colStamp[2] = waitNs;
        auxStamp[0] = entryNs;
        auxStamp[1] = waitNs;
    }
#endif

    // Lamport state (TensorRT-LLM LamportComm): the receive buffers rotate with the flag, and the previous call's is
    // cleared. The clear size is the bytes that call wrote, whatever kernel or dtype it was; it is cleared in whole
    // 16-byte stores, rounded up.
    int const flag = flagWords[lamport::kFlagWord];
    long long const clearSize = layoutWords[lamport::kClearSizeWord];
    int const tot = numRows * kH / 8; // 16-byte accesses in one rank's message
    int const mj = warp >> 2, kb = (warp & 3) * 64;
    // The smaller groups can hold all four BF16 weight fragments across the Lamport poll.
    constexpr bool kStageWeights = kRows <= 12;
    uint32_t packed[4][3][2];
    uint32_t low = 0u;
    auto hiPair = [&](int nt, int kc, int h)
    {
        float2 const v = *reinterpret_cast<float2 const*>(sFn + (nt * 8 + g) * kFnRow + mj * kCols + kc + 8 * h);
        low |= __float_as_uint(v.x) | __float_as_uint(v.y);
        return f2ToBf2(v);
    };
    uint32_t res2[kQ][kN]; // column threads: their column pair of their rows' streams
    if (colThread)
    {
        // push this CTA's columns of its rows to every rank (-0.0 words sent as +0.0); the rows are loaded first
        constexpr int kPush = (kRows * kChunks + kColThreads - 1) / kColThreads;
        uint4 v[kPush];
#pragma unroll
        for (int u = 0; u < kPush; u++)
        {
            int const i = t + u * kColThreads;
            if (i < rows * kChunks)
            {
                if constexpr (kSlotted)
                {
                    v[u] = sumSlots(p.slots, row0 + i / kChunks, c0 + 8 * (i % kChunks));
                }
                else
                {
                    v[u]
                        = reinterpret_cast<uint4 const*>(p.partial)[((row0 + i / kChunks) * kH + c0) / 8 + i % kChunks];
                }
            }
        }
        uint8_t* dataBufs[kRanks];
#pragma unroll
        for (int r = 0; r < kRanks; r++)
        {
            dataBufs[r] = bufs[r] + lamport::dataBuffer(flag) * commSize;
        }
#pragma unroll
        for (int u = 0; u < kPush; u++)
        {
            int const i = t + u * kColThreads;
            if (i < rows * kChunks)
            {
                int const idx = ((row0 + i / kChunks) * kH + c0) / 8 + i % kChunks;
                uint4 x = v[u];
                x.x = isNegZero(x.x) ? 0u : x.x;
                x.y = isNegZero(x.y) ? 0u : x.y;
                x.z = isNegZero(x.z) ? 0u : x.z;
                x.w = isNegZero(x.w) ? 0u : x.w;
#pragma unroll
                for (int r = 0; r < kRanks; r++)
                {
                    reinterpret_cast<uint4*>(dataBufs[r])[p.rank * tot + idx] = x;
                }
            }
        }
        MHC_AR_COL_PHASE(3);
        // this thread's column pair of its rows' streams, in flight during the exchange
#pragma unroll
        for (int k = 0; k < kQ; k++)
        {
            int const m = 4 * k + quarter;
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                res2[k][j] = m < rows ? *reinterpret_cast<uint32_t const*>(
                                 p.res + (static_cast<size_t>(row0 + m) * kN + j) * kH + c0 + 2 * cp)
                                      : 0u;
            }
        }
        if constexpr (kStageWeights)
        {
            waitParity0(&fnBar);
#pragma unroll
            for (int st = 0; st < 4; st++)
            {
#pragma unroll
                for (int nt = 0; nt < 3; nt++)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        int const kc = kb + 16 * st + 2 * tig;
                        packed[st][nt][h] = hiPair(nt, kc, h);
                    }
                }
            }
        }
        // poll and sum the four ranks' slices in rank order (FP32), rounded to BF16 like the library's all-reduce
        uint4 const* const ownData = reinterpret_cast<uint4 const*>(ownBufs + lamport::dataBuffer(flag) * commSize);
        for (int i = t; i < rows * kChunks; i += kColThreads)
        {
            int const m = i / kChunks, q = i % kChunks;
            int const idx = ((row0 + m) * kH + c0) / 8 + q;
            uint4 x[kRanks];
            bool done;
            MHC_AR_COL_PHASE(4);
            do
            {
                done = true;
#pragma unroll
                for (int r = 0; r < kRanks; r++)
                {
                    x[r] = ldVolatile(ownData + r * tot + idx);
                    done &= !(isNegZero(x[r].x) || isNegZero(x[r].y) || isNegZero(x[r].z) || isNegZero(x[r].w));
                }
            } while (!done);
            MHC_AR_COL_PHASE(5);
            float acc[8];
            __nv_bfloat16 const* b0 = reinterpret_cast<__nv_bfloat16 const*>(&x[0]);
#pragma unroll
            for (int e = 0; e < 8; e++)
            {
                acc[e] = __bfloat162float(b0[e]);
            }
#pragma unroll
            for (int r = 1; r < kRanks; r++)
            {
                __nv_bfloat16 const* bv = reinterpret_cast<__nv_bfloat16 const*>(&x[r]);
#pragma unroll
                for (int e = 0; e < 8; e++)
                {
                    acc[e] += __bfloat162float(bv[e]);
                }
            }
            uint4 o;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
            for (int e = 0; e < 8; e++)
            {
                ob[e] = __float2bfloat16(acc[e]);
            }
            reinterpret_cast<uint4*>(sX + m * kCols)[q] = o;
        }
    }
    else if (lane < rows)
    {
        // aux warp: row `lane`'s post and comb, the comb normalized first when it holds the previous boundary's
        // Sinkhorn input (this overlaps the all-reduce)
        int const m = lane;
        float4 const pv = reinterpret_cast<float4 const*>(p.postPrev)[row0 + m];
        float c[kN][kN];
#pragma unroll
        for (int i = 0; i < kN; i++)
        {
            float4 const x = reinterpret_cast<float4 const*>(p.combPrev)[(row0 + m) * kN + i];
            c[i][0] = x.x;
            c[i][1] = x.y;
            c[i][2] = x.z;
            c[i][3] = x.w;
        }
        if (p.combLogitsIn)
        {
            sinkhorn(c, p.skIters, p.skEps);
        }
        reinterpret_cast<float4*>(sPost)[m] = pv;
#pragma unroll
        for (int i = 0; i < kN; i++)
        {
            reinterpret_cast<float4*>(sComb)[m * kN + i] = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
        }
    }
    MHC_AR_AUX_PHASE(2);
    if (t < kConsts)
    {
        sConst[t] = constVal;
    }
    // every thread of this CTA has read the flag; the all-reduced rows, post and comb are in place
    __syncthreads();
    MHC_AR_COL_PHASE(6);
    // the next kernel may start its prologue; its PDL wait still waits for this grid to complete
    cudaTriggerProgrammaticLaunchCompletion();
    MHC_AR_COL_PHASE(19);
#if MHC_AR_BOUNDARY_PHASES
    if (phaseOn && t == 0)
    {
        // when thread 0's streams have arrived (its registers are waited for here)
        uint32_t sink = 0;
#pragma unroll
        for (int k = 0; k < kQ; k++)
        {
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                sink ^= res2[k][j];
            }
        }
        asm volatile("" ::"r"(sink) : "memory");
        colStamp[20] = globalNs();
        float4 const pv = reinterpret_cast<float4 const*>(sPost)[0];
        asm volatile("" ::"f"(pv.x) : "memory");
        colStamp[21] = globalNs();
    }
#endif
    if (!colThread)
    {
        // aux warp, off the column threads' path: the Lamport rotation (LamportComm::update) by the CTA that counts
        // itself in last (every CTA has read the flag), then this CTA's share of the previous call's buffer, which
        // nothing reads during this call
        if (lane == 0 && atomicAdd(flagWords + lamport::kCounterWord, 1) == static_cast<int>(gridDim.x) - 1)
        {
            long long* const clearPtr = layoutWords + lamport::kClearSizeWord;
            flagWords[lamport::kFlagWord] = lamport::nextFlag(flag);
            // bytes, as LamportComm
            *clearPtr = static_cast<long long>(numRows) * kH * kRanks * static_cast<long long>(sizeof(__nv_bfloat16));
            flagWords[lamport::kCounterWord] = 0;
#if MHC_AR_BOUNDARY_PHASES
            atomicAdd(&gMhcArPhaseCalls, 1u);
#endif
        }
        MHC_AR_AUX_PHASE(3);
        uint4* clearBuf = reinterpret_cast<uint4*>(ownBufs + lamport::clearBuffer(flag) * commSize);
        uint4 const sentinel = make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
        for (long long i = static_cast<long long>(blockIdx.x) * 32 + lane; i < (clearSize + 15) / 16;
             i += static_cast<long long>(gridDim.x) * 32)
        {
            clearBuf[i] = sentinel;
        }
        MHC_AR_AUX_PHASE(4);
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        MHC_AR_AUX_PHASE(5);
#if MHC_AR_BOUNDARY_PHASES
        if (phaseOn && t == kColThreads)
        {
            printf(
                "MHCPHA rank %d rows %d k %d cl %d cta %d call %u t0 %llu | wait %lld auxload %lld rot %lld clear %lld "
                "cwait %lld\n",
                p.rank, numRows, kRows, static_cast<int>(blockIdx.x / kCtas), cta, phaseCall, auxStamp[0],
                static_cast<long long>(auxStamp[1] - auxStamp[0]), static_cast<long long>(auxStamp[2] - auxStamp[0]),
                static_cast<long long>(auxStamp[3] - auxStamp[0]), static_cast<long long>(auxStamp[4] - auxStamp[0]),
                static_cast<long long>(auxStamp[5] - auxStamp[0]));
        }
#endif
        return;
    }
    // post-mapping of the column pair: new_j = post_j x + sum_i comb_ij r_i (the unfused kernels' order), stored at
    // once
#pragma unroll
    for (int k = 0; k < kQ; k++)
    {
        int const m = 4 * k + quarter;
        if (m < rows)
        {
            float2 const xv = bf2ToF2(*reinterpret_cast<uint32_t const*>(sX + m * kCols + 2 * cp));
            float4 const pv = reinterpret_cast<float4 const*>(sPost)[m];
            float const pm[kN] = {pv.x, pv.y, pv.z, pv.w};
            float cb[kN][kN];
#pragma unroll
            for (int i = 0; i < kN; i++)
            {
                float4 const x = reinterpret_cast<float4 const*>(sComb)[m * kN + i];
                cb[i][0] = x.x;
                cb[i][1] = x.y;
                cb[i][2] = x.z;
                cb[i][3] = x.w;
            }
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                float2 a = mulFtz2(make_float2(pm[j], pm[j]), xv);
#pragma unroll
                for (int i = 0; i < kN; i++)
                {
                    a = fmaFtz2(make_float2(cb[i][j], cb[i][j]), bf2ToF2(res2[k][i]), a);
                }
                uint32_t const nb = f2ToBf2(a);
                *reinterpret_cast<uint32_t*>(sRes + m * kTok + j * kSlice + 2 * cp) = nb;
                *reinterpret_cast<uint32_t*>(p.resOut + (static_cast<size_t>(row0 + m) * kN + j) * kH + c0 + 2 * cp)
                    = nb;
                if constexpr (kUnrounded)
                {
                    float2 const nf = bf2ToF2(nb);
                    *reinterpret_cast<uint32_t*>(sLo + m * kTok + j * kSlice + 2 * cp)
                        = f2ToBf2(make_float2(a.x - nf.x, a.y - nf.y));
                }
            }
        }
    }
    MHC_AR_COL_PHASE(16);
    colBarrier();
    MHC_AR_COL_PHASE(7);
    // Each warp multiplies 64 columns of stream mj in four K steps. hiPair checks for low bits while
    // packing the BF16 weights, either before the poll or here. Only warps that saw a non-BF16 value
    // rerun the product with split weights.
    if constexpr (!kStageWeights)
    {
        waitParity0(&fnBar);
    }
    MHC_AR_COL_PHASE(8);
    // the BF16 pair (x) and BF16 remainder pair (y) of the weights fn[o][kc], fn[o][kc + 1] of stream mj
    auto weightPair = [&](int o, int kc) -> uint2
    {
        uint2 w;
        splitBf16(*reinterpret_cast<float2 const*>(sFn + o * kFnRow + mj * kCols + kc), w.x, w.y);
        return w;
    };
    auto anyLo = [](uint32_t lo) { return __any_sync(0xffffffffu, lo != 0u); };
    float accT[2][4] = {};
    float acc[kTiles][3][4] = {};
    if constexpr (kTransposed)
    {
        static_assert(kStageWeights);
        // A: the weights, outputs 16 mt + g (+ 8); B: the streams of row g
        bool const rowOk = g < rows;
#pragma unroll
        for (int st = 0; st < 4; st++)
        {
            int const kc = kb + 16 * st + 2 * tig;
            __nv_bfloat16 const* sp = sRes + g * kTok + mj * kSlice + kc;
            uint32_t const b0 = rowOk ? ld32(sp) : 0u, b1 = rowOk ? ld32(sp + 8) : 0u;
            uint32_t bl0 = 0u, bl1 = 0u;
            if constexpr (kUnrounded)
            {
                __nv_bfloat16 const* lp = sLo + g * kTok + mj * kSlice + kc;
                bl0 = rowOk ? ld32(lp) : 0u;
                bl1 = rowOk ? ld32(lp + 8) : 0u;
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
            {
                uint32_t const w0 = packed[st][2 * mt][0], w2 = packed[st][2 * mt][1];
                uint32_t const w1 = mt == 0 ? packed[st][1][0] : 0u;
                uint32_t const w3 = mt == 0 ? packed[st][1][1] : 0u;
                mmaBf16(accT[mt], w0, w1, w2, w3, b0, b1);
                if constexpr (kUnrounded)
                {
                    mmaBf16(accT[mt], w0, w1, w2, w3, bl0, bl1);
                }
            }
        }
    }
    else
    {
        // A: the streams of rows 16 mt + g (+ 8); B: the weights, outputs 8 nt + g
#pragma unroll
        for (int st = 0; st < 4; st++)
        {
            int const kc = kb + 16 * st + 2 * tig;
            uint32_t a[kTiles][4];
#pragma unroll
            for (int mt = 0; mt < kTiles; mt++)
            {
                int const r0 = 16 * mt + g, r1 = r0 + 8;
                __nv_bfloat16 const* p0 = sRes + r0 * kTok + mj * kSlice + kc;
                __nv_bfloat16 const* p1 = sRes + r1 * kTok + mj * kSlice + kc;
                a[mt][0] = r0 < rows ? ld32(p0) : 0u;
                a[mt][2] = r0 < rows ? ld32(p0 + 8) : 0u;
                a[mt][1] = r1 < rows ? ld32(p1) : 0u;
                a[mt][3] = r1 < rows ? ld32(p1 + 8) : 0u;
            }
#pragma unroll
            for (int nt = 0; nt < 3; nt++)
            {
                auto getWeight = [&](int h)
                {
                    if constexpr (kStageWeights)
                    {
                        return packed[st][nt][h];
                    }
                    return hiPair(nt, kc, h);
                };
                uint32_t const w0 = getWeight(0), w1 = getWeight(1);
#pragma unroll
                for (int mt = 0; mt < kTiles; mt++)
                {
                    mmaBf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], w0, w1);
                }
            }
        }
    }
    // a warp that read a weight with low-order bits runs the split form from zero accumulators; the asm makes it
    // reload its operands, so nothing of the first pass stays live across it
    if (__any_sync(0xffffffffu, (low & 0xffffu) != 0u))
    {
        asm volatile("" ::: "memory");
        if constexpr (kTransposed)
        {
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
            {
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    accT[mt][e] = 0.f;
                }
            }
        }
        else
        {
#pragma unroll
            for (int mt = 0; mt < kTiles; mt++)
            {
#pragma unroll
                for (int nt = 0; nt < 3; nt++)
                {
#pragma unroll
                    for (int e = 0; e < 4; e++)
                    {
                        acc[mt][nt][e] = 0.f;
                    }
                }
            }
        }
        if constexpr (kTransposed)
        {
            // A: the weights, outputs 16 mt + g (+ 8); B: the streams of row g
            bool const rowOk = g < rows;
#pragma unroll 1
            for (int st = 0; st < 4; st++)
            {
                int const kc = kb + 16 * st + 2 * tig;
                __nv_bfloat16 const* sp = sRes + g * kTok + mj * kSlice + kc;
                uint32_t const b0 = rowOk ? ld32(sp) : 0u, b1 = rowOk ? ld32(sp + 8) : 0u;
                uint32_t bl0 = 0u, bl1 = 0u;
                if constexpr (kUnrounded)
                {
                    __nv_bfloat16 const* lp = sLo + g * kTok + mj * kSlice + kc;
                    bl0 = rowOk ? ld32(lp) : 0u;
                    bl1 = rowOk ? ld32(lp + 8) : 0u;
                }
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
                {
                    int const o = 16 * mt + g;
                    uint2 const w0 = weightPair(o, kc), w2 = weightPair(o, kc + 8);
                    uint2 w1 = make_uint2(0u, 0u), w3 = make_uint2(0u, 0u);
                    if (mt == 0)
                    {
                        w1 = weightPair(o + 8, kc);
                        w3 = weightPair(o + 8, kc + 8);
                    }
                    mmaBf16(accT[mt], w0.x, w1.x, w2.x, w3.x, b0, b1);
                    if (anyLo(w0.y | w1.y | w2.y | w3.y))
                    {
                        mmaBf16(accT[mt], w0.y, w1.y, w2.y, w3.y, b0, b1);
                    }
                    if constexpr (kUnrounded)
                    {
                        mmaBf16(accT[mt], w0.x, w1.x, w2.x, w3.x, bl0, bl1);
                    }
                }
            }
        }
        else
        {
            // A: the streams of rows 16 mt + g (+ 8); B: the weights, outputs 8 nt + g
#pragma unroll 1
            for (int st = 0; st < 4; st++)
            {
                int const kc = kb + 16 * st + 2 * tig;
                uint32_t a[kTiles][4];
#pragma unroll
                for (int mt = 0; mt < kTiles; mt++)
                {
                    int const r0 = 16 * mt + g, r1 = r0 + 8;
                    __nv_bfloat16 const* p0 = sRes + r0 * kTok + mj * kSlice + kc;
                    __nv_bfloat16 const* p1 = sRes + r1 * kTok + mj * kSlice + kc;
                    a[mt][0] = r0 < rows ? ld32(p0) : 0u;
                    a[mt][2] = r0 < rows ? ld32(p0 + 8) : 0u;
                    a[mt][1] = r1 < rows ? ld32(p1) : 0u;
                    a[mt][3] = r1 < rows ? ld32(p1 + 8) : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < 3; nt++)
                {
                    int const o = nt * 8 + g;
                    uint2 const w0 = weightPair(o, kc), w1 = weightPair(o, kc + 8);
                    bool const lo = anyLo(w0.y | w1.y);
#pragma unroll
                    for (int mt = 0; mt < kTiles; mt++)
                    {
                        mmaBf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], w0.x, w1.x);
                        if (lo)
                        {
                            mmaBf16(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], w0.y, w1.y);
                        }
                    }
                }
            }
        }
    }
    MHC_AR_COL_PHASE(9);
    float* const part = sWarp + warp * kRows * kPart;
    if constexpr (kTransposed)
    {
        // D[output n][row]: c0, c1 at n = 16 mt + g, rows 2 tig, 2 tig + 1; c2, c3 at n + 8
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                int const n = 16 * mt + g + 8 * h;
#pragma unroll
                for (int e = 0; e < 2; e++)
                {
                    int const row = 2 * tig + e;
                    if (n < kMix && row < rows)
                    {
                        part[row * kPart + mixSlot(n)] = accT[mt][2 * h + e];
                    }
                }
            }
        }
        if (g == 0)
        {
#pragma unroll
            for (int e = 0; e < 2; e++)
            {
                int const row = 2 * tig + e;
                if (row < rows)
                {
                    part[row * kPart + kN + kGram] = 0.f;
                    part[row * kPart + kN + kGram + 1] = 0.f;
                }
            }
        }
    }
    else
    {
#pragma unroll
        for (int mt = 0; mt < kTiles; mt++)
        {
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                int const row = 16 * mt + g + 8 * h;
                if (row < rows)
                {
#pragma unroll
                    for (int nt = 0; nt < 3; nt++)
                    {
                        int const n = nt * 8 + 2 * tig;
                        part[row * kPart + mixSlot(n)] = acc[mt][nt][2 * h];
                        part[row * kPart + mixSlot(n + 1)] = acc[mt][nt][2 * h + 1];
                    }
                    if (tig == 0)
                    {
                        part[row * kPart + kN + kGram] = 0.f;
                        part[row * kPart + kN + kGram + 1] = 0.f;
                    }
                }
            }
        }
    }
    // the Gram matrices of the BF16 streams over columns [16 w, 16 w + 16): rows (token 4 mg + r / 4, stream r % 4) x
    // columns (token 4 mg + 2 q + n / 4, stream n % 4)
    auto rv = [&](int m, int j, int c) -> uint32_t { return m < rows ? ld32(sRes + m * kTok + j * kSlice + c) : 0u; };
    int const gc = 16 * warp + 2 * tig;
#pragma unroll
    for (int mg = 0; mg < kRows / 4; mg++)
    {
        if (4 * mg < rows)
        {
            float ga[2][4] = {};
            int const ta0 = 4 * mg + (g >> 2), ta1 = ta0 + 2, sa = g & 3;
            uint32_t const a0 = rv(ta0, sa, gc), a1 = rv(ta1, sa, gc), a2 = rv(ta0, sa, gc + 8),
                           a3 = rv(ta1, sa, gc + 8);
#pragma unroll
            for (int q = 0; q < 2; q++)
            {
                mmaBf16(ga[q], a0, a1, a2, a3, q == 0 ? a0 : a1, q == 0 ? a2 : a3);
            }
#pragma unroll
            for (int q = 0; q < 2; q++)
            {
                // Only the diagonal token blocks of the MMA contribute. For operand q the matching
                // accumulator pair is 2*q, 2*q+1 and the two token bits must agree.
                int const kbc = 2 * (tig & 1);
                int const token = 4 * mg + 2 * q + (g >> 2);
                if ((g >> 2) == (tig >> 1) && token < rows)
                {
#pragma unroll
                    for (int h = 0; h < 2; h++)
                    {
                        if (sa <= kbc + h)
                        {
                            part[token * kPart + kN + gramIdx(sa, kbc + h)] = ga[q][q * 2 + h];
                        }
                    }
                }
            }
        }
    }
    colBarrier();
    MHC_AR_COL_PHASE(10);
    // Each thread sends its sum directly to the row owner. The receiver waits for all kPart floats
    // from every CTA, including its own, before reading any contribution.
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    MHC_AR_COL_PHASE(12);
    static_assert(kRows * (kPart / 2) <= kColThreads);
    if (t < rows * (kPart / 2))
    {
        int const m = t / (kPart / 2), off = 2 * (t % (kPart / 2));
        float2 s = *reinterpret_cast<float2 const*>(sWarp + m * kPart + off);
#pragma unroll
        for (int w = 1; w < kColWarps; w++)
        {
            float2 const x = *reinterpret_cast<float2 const*>(sWarp + (w * kRows + m) * kPart + off);
            s.x += x.x;
            s.y += x.y;
        }
        MHC_AR_COL_PHASE(11);
        stAsync2(sRed + (cta * L::kOwnRows + m / kCtas) * kPart + off, m % kCtas, &redBar, s);
    }
    MHC_AR_COL_PHASE(13);
    if (warp == 0 && owned > 0)
    {
        // owner: the owned rows' totals (the 16 CTAs' sums in CTA order, nine lanes per row), then their coefficients
        // to every CTA (pre_j and the RMSNorm scale of the collapsed row from the Gram matrix); warp 1 writes their
        // post and comb meanwhile
        waitParity0Cluster(&redBar);
        MHC_AR_COL_PHASE(14);
        int const s = lane / 16, piece = lane % 16;
        if (s < owned && piece < kPart / 4)
        {
            float4 v = reinterpret_cast<float4 const*>(sRed + s * kPart + 4 * piece)[0];
#pragma unroll
            for (int c = 1; c < kCtas; c++)
            {
                float4 const x = reinterpret_cast<float4 const*>(sRed + (c * L::kOwnRows + s) * kPart + 4 * piece)[0];
                v.x += x.x;
                v.y += x.y;
                v.z += x.z;
                v.w += x.w;
            }
            reinterpret_cast<float4*>(sOwnTot[s])[piece] = v;
        }
        __syncwarp();
        asm volatile("bar.arrive %0, %1;" ::"r"(kOwnerBarrier), "r"(64) : "memory"); // the totals, for warp 1
        // Each lane in this half-warp computes the same coefficients and sends them to its own destination.
        if (s < owned)
        {
            float const* a = sOwnTot[s];
            float gram[kN][kN];
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
#pragma unroll
                for (int i = j; i < kN; i++)
                {
                    float const entry = a[kN + gramIdx(j, i)];
                    gram[j][i] = entry;
                    gram[i][j] = entry;
                }
            }
            float const rstd = mixerRstd(a, p.normEps);
            float const s0 = sConst[kMix];
            float pre[kN];
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                pre[j] = addFtz(sigmoidFast(fmaFtz(mulFtz(a[j], rstd), s0, sConst[j])), p.hcEps);
            }
            float q = 0.f;
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
#pragma unroll
                for (int i = 0; i < kN; i++)
                {
                    q = fmaf(pre[j] * pre[i], gram[j][i], q);
                }
            }
            float const rs = rsqrtFast(addFtz(mulFtz(q, 1.f / static_cast<float>(kH)), p.liEps));
            int const m = cta + kCtas * s;
            stAsync4(&sCoef[m][0], piece, &coefBar, make_float4(pre[0], pre[1], pre[2], pre[3]));
            stAsync4(&sCoef[m][4], piece, &coefBar, make_float4(rs, 0.f, 0.f, 0.f));
        }
        MHC_AR_COL_PHASE(15);
    }
    else if (warp == 1 && owned > 0)
    {
        // the owned rows' post and comb, one lane per row, from warp 0's totals
        asm volatile("bar.sync %0, %1;" ::"r"(kOwnerBarrier), "r"(64) : "memory");
        int const s = lane;
        if (s < owned)
        {
            int const m = cta + kCtas * s;
            float const* a = sOwnTot[s];
            float const rstd = mixerRstd(a, p.normEps);
            float const s1 = sConst[kMix + 1], s2 = sConst[kMix + 2];
            float pv[kN];
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                pv[j] = mulFtz(sigmoidFast(fmaFtz(mulFtz(a[mixSlot(kN + j)], rstd), s1, sConst[kN + j])), p.postMult);
            }
            float c[kN][kN];
#pragma unroll
            for (int i = 0; i < kN; i++)
            {
#pragma unroll
                for (int j = 0; j < kN; j++)
                {
                    int const n = 2 * kN + i * kN + j;
                    c[i][j] = fmaFtz(mulFtz(a[mixSlot(n)], rstd), s2, sConst[n]);
                }
            }
            if (!p.combLogitsOut)
            {
                sinkhorn(c, p.skIters, p.skEps);
            }
            reinterpret_cast<float4*>(p.postOut)[row0 + m] = make_float4(pv[0], pv[1], pv[2], pv[3]);
#pragma unroll
            for (int i = 0; i < kN; i++)
            {
                reinterpret_cast<float4*>(p.combOut)[(row0 + m) * kN + i]
                    = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
            }
        }
    }
    // the layer input of the column pair: the collapsed row rounded to BF16 (BigFuse's FMA order), then its RMSNorm
    waitParity0Cluster(&coefBar);
    MHC_AR_COL_PHASE(17);
#pragma unroll
    for (int k = 0; k < kQ; k++)
    {
        int const m = 4 * k + quarter;
        if (m < rows)
        {
            float4 const pre = reinterpret_cast<float4 const*>(sCoef[m])[0];
            float const pc[kN] = {pre.x, pre.y, pre.z, pre.w};
            float2 y = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < kN; j++)
            {
                y = fma2(make_float2(pc[j], pc[j]),
                    bf2ToF2(*reinterpret_cast<uint32_t const*>(sRes + m * kTok + j * kSlice + 2 * cp)), y);
            }
            float const rs = sCoef[m][kN];
            float2 const yb = bf2ToF2(f2ToBf2(y));
            *reinterpret_cast<uint32_t*>(p.liOut + static_cast<size_t>(row0 + m) * kH + c0 + 2 * cp)
                = f2ToBf2(mulFtz2(mulFtz2(yb, make_float2(rs, rs)), w2));
        }
    }
    MHC_AR_COL_PHASE(18);
#if MHC_AR_BOUNDARY_PHASES
    if (phaseOn && t == 0)
    {
        long long d[kColPhases];
        for (int i = 0; i < kColPhases; i++)
        {
            d[i] = colStamp[i] ? static_cast<long long>(colStamp[i] - colStamp[0]) : -1;
        }
        printf(
            "MHCPHC rank %d rows %d k %d cl %d cta %d call %u t0 %llu | prewait %lld wait %lld push %lld poll0 %lld "
            "poll1 %lld ar %lld pmap %lld fn %lld mix %lld gram %lld csum %lld cwait %lld sent %lld own %lld "
            "coefs %lld pmap0 %lld coef %lld end %lld trig %lld resv %lld spost %lld\n",
            p.rank, numRows, kRows, static_cast<int>(blockIdx.x / kCtas), cta, phaseCall, colStamp[0], d[1], d[2], d[3],
            d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16], d[17], d[18], d[19],
            d[20], d[21]);
    }
#endif
}

//! How many clusters of the configuration `dev` holds at once, queried once per device.
template <int kRows, bool kUnrounded, bool kSlotted>
cudaError_t maxClustersOf(int dev, int& count)
{
    using L = Layout<kRows, kUnrounded>;
    constexpr int kMaxDevices = 64;
    static int cached[kMaxDevices] = {}; // 0: not queried yet, -1: none
    if (dev < 0 || dev >= kMaxDevices)
    {
        return cudaErrorNotSupported;
    }
    if (cached[dev] == 0)
    {
        auto* kernel = mhcArKernel<kRows, kUnrounded, kSlotted>;
        cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::kBytes);
        if (err == cudaSuccess)
        {
            err = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kCtas);
        cfg.blockDim = dim3(kThreads);
        cfg.dynamicSmemBytes = L::kBytes;
        int n = 0;
        if (err == cudaSuccess)
        {
            err = cudaOccupancyMaxActiveClusters(&n, kernel, &cfg);
        }
        if (err != cudaSuccess)
        {
            return err;
        }
        cached[dev] = n > 0 ? n : -1;
    }
    count = cached[dev] > 0 ? cached[dev] : 0;
    return cudaSuccess;
}

//! The clusters of the kRows-row configuration the device holds at once with either form of the partial.
template <int kRows, bool kUnrounded>
cudaError_t maxClusters(int dev, int& count)
{
    int slotted = 0;
    cudaError_t err = maxClustersOf<kRows, kUnrounded, false>(dev, count);
    if (err == cudaSuccess)
    {
        err = maxClustersOf<kRows, kUnrounded, true>(dev, slotted);
    }
    count = count < slotted ? count : slotted;
    return err;
}

//! Groups of 4 and 8 rows use unrounded streams. The larger steps use rounded streams in groups of 8 to 20.
constexpr int kConfigs = 6;
constexpr int kGroupRows[kConfigs] = {4, 8, 8, 12, 16, 20};

//! The clusters each configuration can hold at once on `dev`.
cudaError_t capacity(int dev, int (&clusters)[kConfigs])
{
    cudaError_t err = maxClusters<4, true>(dev, clusters[0]);
    if (err == cudaSuccess)
    {
        err = maxClusters<8, true>(dev, clusters[1]);
    }
    if (err == cudaSuccess)
    {
        err = maxClusters<8, false>(dev, clusters[2]);
    }
    if (err == cudaSuccess)
    {
        err = maxClusters<12, false>(dev, clusters[3]);
    }
    if (err == cudaSuccess)
    {
        err = maxClusters<16, false>(dev, clusters[4]);
    }
    if (err == cudaSuccess)
    {
        err = maxClusters<20, false>(dev, clusters[5]);
    }
    return err;
}

//! Select the smallest group that keeps all clusters resident for the required stream precision.
//! Return -1 when no configuration fits.
int configFor(int const (&clusters)[kConfigs], int rows)
{
    auto const fits = [&](int c) { return (rows + kGroupRows[c] - 1) / kGroupRows[c] <= clusters[c]; };
    constexpr int kFirstRounded = 2;
    bool const unrounded = rows < kMhcArBoundaryRoundedRows;
    int const end = unrounded ? kFirstRounded : kConfigs;
    for (int c = unrounded ? 0 : kFirstRounded; c < end; c++)
    {
        if (fits(c))
        {
            return c;
        }
    }
    return -1;
}

template <int kRows, bool kUnrounded, bool kSlotted>
cudaError_t launchOf(Params const& p, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((p.numRows + kRows - 1) / kRows * kCtas);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = Layout<kRows, kUnrounded>::kBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, mhcArKernel<kRows, kUnrounded, kSlotted>, p);
}

template <int kRows, bool kUnrounded>
cudaError_t launch(Params const& p, bool pdl, cudaStream_t stream)
{
    return p.slots != nullptr ? launchOf<kRows, kUnrounded, true>(p, pdl, stream)
                              : launchOf<kRows, kUnrounded, false>(p, pdl, stream);
}

} // namespace

cudaError_t mhcArBoundaryMaxRows(int device, int& maxRows)
{
    maxRows = 0;
    int clusters[kConfigs];
    cudaError_t const err = capacity(device, clusters);
    if (err != cudaSuccess)
    {
        return err;
    }
    while (maxRows < kMhcArBoundaryMaxRows && configFor(clusters, maxRows + 1) >= 0)
    {
        maxRows++;
    }
    return cudaSuccess;
}

cudaError_t mhcArBoundary(MhcArBoundaryArgs const& args, cudaStream_t stream)
{
    if (args.rows < 1 || args.rows > kMhcArBoundaryMaxRows)
    {
        return cudaErrorInvalidValue;
    }
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    int clusters[kConfigs];
    if (err == cudaSuccess)
    {
        err = capacity(dev, clusters);
    }
    if (err != cudaSuccess)
    {
        return err;
    }
    Params p{args.workspace, args.rank, static_cast<__nv_bfloat16 const*>(args.partial),
        static_cast<__nv_bfloat16 const*>(args.residual), args.postPrev, args.combPrev, args.fn, args.scale, args.base,
        static_cast<__nv_bfloat16 const*>(args.normWeight), static_cast<__nv_bfloat16*>(args.residualOut), args.postOut,
        args.combOut, static_cast<__nv_bfloat16*>(args.layerInput), args.rows, args.sinkhornIters, args.normEps,
        args.hcEps, args.sinkhornEps, args.postMult, args.layerInputEps, args.combLogitsIn ? 1 : 0,
        args.combLogitsOut ? 1 : 0, args.partialSlots};
    switch (configFor(clusters, args.rows))
    {
    case 0: return launch<4, true>(p, args.pdl, stream);
    case 1: return launch<8, true>(p, args.pdl, stream);
    case 2: return launch<8, false>(p, args.pdl, stream);
    case 3: return launch<12, false>(p, args.pdl, stream);
    case 4: return launch<16, false>(p, args.pdl, stream);
    case 5: return launch<20, false>(p, args.pdl, stream);
    default: return cudaErrorCooperativeLaunchTooLarge;
    }
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
